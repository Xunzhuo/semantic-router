package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/connector"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemonecodec"
)

// The decision models page connects a remote System One API: it lists the
// endpoint's models, asks one of them a choice and a noul question through
// the Router's own client for the chosen protocol, and saves a systemone
// deployment whose key the instance's key store holds.

const (
	systemOneConnectBodyLimit    = 64 << 10
	systemOneListingTimeout      = 10 * time.Second
	systemOneMinListingTimeoutMS = 5000
	systemOneListingLimit        = 1 << 20
	systemOneDefaultTimeoutMS    = 3000
	systemOneMinTimeoutMS        = 100
	systemOneResolveTimeout      = 5 * time.Second
	systemOneTestDeployment      = "connection-test"
	systemOneAuthKey             = "key"
	systemOneAuthStored          = "stored"
	systemOneAuthNone            = "none"
	systemOneMaxKeyBytes         = 4096
	systemOneMaxDetailRunes      = 200
	systemOneKeyEnvRestartCode   = "key_environment_restart_required"
	systemOneConnectTestState    = "The checkout service returns HTTP 500 since this morning's deploy. Find the cause and fix it."
	systemOneConnectChoiceName   = "task"
	systemOneConnectNoulName     = "needs_tools"
	systemOneConnectChoiceAsked  = "What kind of work does this request ask for?"
	systemOneConnectNoulAsked    = "Does answering it need to run code or read files?"
)

var (
	systemOneConnectSchemas = []string{string(systemonecodec.SchemaVLLMSR50), string(systemonecodec.SchemaSystemOne02)}
	systemOneDeploymentName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)
	systemOneHeaderName     = regexp.MustCompile("^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}$")
	systemOneReservedHeader = []string{"host", "content-length", "content-type", "connection", "transfer-encoding", "upgrade", "cookie", "accept"}
	systemOneTestChoices    = []map[string]string{
		{"key": "debug", "description": "Find and fix a bug"},
		{"key": "build", "description": "Build something new"},
		{"key": "explain", "description": "Explain or answer a question"},
	}
)

// SystemOneConnection is a remote System One API as the connect form gives it.
type SystemOneConnection struct {
	// Endpoint is the URL the Router posts questions to, such as
	// https://api.example.com/v1/systemone.
	Endpoint string `json:"endpoint"`
	// Schema is the protocol it speaks: vllm-sr/5.0 or systemone/0.2.
	Schema     string   `json:"schema"`
	Deviations []string `json:"deviations,omitempty"`
	// TimeoutMS bounds one call; zero keeps the default.
	TimeoutMS int                     `json:"timeout_ms,omitempty"`
	Auth      SystemOneConnectionAuth `json:"auth"`
	// Deployment names the saved deployment whose stored key a call takes
	// when Auth.Mode is stored.
	Deployment string `json:"deployment,omitempty"`
}

// SystemOneConnectionAuth is how a call carries the API's key.
type SystemOneConnectionAuth struct {
	// Mode is key (Key is sent with this call, or stored by a save), stored
	// (the saved deployment's key), or none.
	Mode string `json:"mode"`
	// Key is never logged, returned or written into the configuration.
	Key    string  `json:"key,omitempty"`
	Header string  `json:"header,omitempty"`
	Prefix *string `json:"prefix,omitempty"`
}

// SystemOneListedModel is one model an endpoint lists, with what its card
// says it answers when the listing carries one.
type SystemOneListedModel struct {
	ID             string   `json:"id"`
	Description    string   `json:"description,omitempty"`
	QuestionTypes  []string `json:"question_types,omitempty"`
	Presets        []string `json:"presets,omitempty"`
	Modalities     []string `json:"modalities,omitempty"`
	MaxInputTokens int      `json:"max_input_tokens,omitempty"`
	// Card reports whether the listing describes what the model answers;
	// without one, the deployment's declared capabilities apply.
	Card bool `json:"card"`
}

// SystemOneModelsResponse is an endpoint's models listing. Listed is false
// for an endpoint that lists none, whose model is typed in instead.
type SystemOneModelsResponse struct {
	Models    []SystemOneListedModel `json:"models"`
	Listed    bool                   `json:"listed"`
	Message   string                 `json:"message,omitempty"`
	LatencyMS int64                  `json:"latency_ms"`
}

// SystemOneTestRequest asks Model a choice and a noul question.
type SystemOneTestRequest struct {
	SystemOneConnection
	Model string `json:"model"`
	// QuestionTypes are what the model answers, from its card or as declared;
	// a test asks only the ones among choice and noul it answers.
	QuestionTypes []string `json:"question_types,omitempty"`
}

// SystemOneTestAnswer is one test question and the API's answer to it.
type SystemOneTestAnswer struct {
	Name          string             `json:"name"`
	Type          string             `json:"type"`
	Question      string             `json:"question"`
	Choice        string             `json:"choice,omitempty"`
	Noul          *float64           `json:"noul,omitempty"`
	Confidence    *float64           `json:"confidence,omitempty"`
	Probabilities map[string]float64 `json:"probabilities,omitempty"`
	Skipped       string             `json:"skipped,omitempty"`
	Error         string             `json:"error,omitempty"`
}

// SystemOneTestResponse is a test's answers and the time the API took.
type SystemOneTestResponse struct {
	Model     string                `json:"model"`
	Schema    string                `json:"schema"`
	State     string                `json:"state"`
	Answers   []SystemOneTestAnswer `json:"answers"`
	LatencyMS int64                 `json:"latency_ms"`
	Passed    bool                  `json:"passed"`
}

// SystemOneSaveRequest saves a connection as the systemone deployment Name.
type SystemOneSaveRequest struct {
	SystemOneConnection
	Name  string `json:"name"`
	Model string `json:"model"`
	// Capabilities declare what the model answers and reads, which apply
	// when the endpoint's listing describes none.
	Capabilities *routerconfig.DeploymentCapabilities `json:"capabilities,omitempty"`
	// Replace overwrites a systemone deployment of the same name.
	Replace bool `json:"replace,omitempty"`
}

type systemOneConnectError struct {
	status  int
	code    string
	message string
}

func (e *systemOneConnectError) Error() string { return e.message }

func connectError(status int, code, message string) *systemOneConnectError {
	return &systemOneConnectError{status: status, code: code, message: message}
}

func writeSystemOneConnectError(w http.ResponseWriter, err *systemOneConnectError) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(err.status)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": err.code, "message": err.message})
}

func writeSystemOneConnectJSON(w http.ResponseWriter, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	_ = json.NewEncoder(w).Encode(value)
}

func decodeSystemOneConnect(w http.ResponseWriter, r *http.Request, into any) bool {
	if r.Method != http.MethodPost {
		writeSystemOneConnectError(w, connectError(http.StatusMethodNotAllowed, "method_not_allowed", "Use POST."))
		return false
	}
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, systemOneConnectBodyLimit))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(into); err != nil || decoder.Decode(new(any)) != io.EOF {
		writeSystemOneConnectError(w, connectError(http.StatusBadRequest, "invalid_request", "Send one JSON object with the connection's fields."))
		return false
	}
	return true
}

// normalize checks the connection's fields and fills its defaults.
func (c *SystemOneConnection) normalize() *systemOneConnectError {
	c.Endpoint = strings.TrimRight(strings.TrimSpace(c.Endpoint), "/")
	parsed, err := url.Parse(c.Endpoint)
	switch {
	case c.Endpoint == "":
		return connectError(http.StatusBadRequest, "invalid_endpoint", "Enter the endpoint the Router sends questions to, such as https://api.example.com/v1/systemone.")
	case err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "":
		return connectError(http.StatusBadRequest, "invalid_endpoint", "The endpoint must be an http:// or https:// URL, such as https://api.example.com/v1/systemone.")
	case parsed.User != nil:
		return connectError(http.StatusBadRequest, "invalid_endpoint", "Leave credentials out of the URL: enter the key under Authentication.")
	case parsed.Fragment != "":
		return connectError(http.StatusBadRequest, "invalid_endpoint", "The endpoint cannot have a #fragment.")
	}
	if !slices.Contains(systemOneConnectSchemas, c.Schema) {
		return connectError(http.StatusBadRequest, "invalid_schema", "Choose the protocol the API speaks: vllm-sr/5.0 or systemone/0.2.")
	}
	if _, _, err := systemonecodec.Builtin().Resolve(systemonecodec.SchemaID(c.Schema), c.Deviations); err != nil {
		return connectError(http.StatusBadRequest, "invalid_deviation", fmt.Sprintf("These protocol deviations don't apply to %s: %v.", c.Schema, err))
	}
	if c.TimeoutMS == 0 {
		c.TimeoutMS = systemOneDefaultTimeoutMS
	}
	if c.TimeoutMS < systemOneMinTimeoutMS || c.TimeoutMS > routerconfig.MaxSystemOneTimeoutMs {
		return connectError(http.StatusBadRequest, "invalid_timeout", fmt.Sprintf("Choose a timeout between %d ms and %d s.", systemOneMinTimeoutMS, routerconfig.MaxSystemOneTimeoutMs/1000))
	}
	return c.Auth.normalize(c.Deployment)
}

func (a *SystemOneConnectionAuth) normalize(deployment string) *systemOneConnectError {
	if a.Mode == "" {
		a.Mode = systemOneAuthNone
		if a.Key != "" {
			a.Mode = systemOneAuthKey
		}
	}
	a.Key = strings.TrimSpace(a.Key)
	a.Header = strings.TrimSpace(a.Header)
	switch a.Mode {
	case systemOneAuthKey:
		if a.Key == "" {
			return connectError(http.StatusBadRequest, "key_required", "Enter the API key, or choose no authentication.")
		}
		if len(a.Key) > systemOneMaxKeyBytes || strings.ContainsAny(a.Key, "\r\n") {
			return connectError(http.StatusBadRequest, "invalid_key", "The key must be one line of at most 4096 characters.")
		}
	case systemOneAuthStored:
		if strings.TrimSpace(deployment) == "" {
			return connectError(http.StatusBadRequest, "key_required", "Enter the API key: no saved deployment holds one for this connection.")
		}
		a.Key = ""
	case systemOneAuthNone:
		a.Key, a.Header, a.Prefix = "", "", nil
		return nil
	default:
		return connectError(http.StatusBadRequest, "invalid_auth", "Choose an API key, the saved key, or no authentication.")
	}
	if a.Header != "" && (!systemOneHeaderName.MatchString(a.Header) || slices.Contains(systemOneReservedHeader, strings.ToLower(a.Header))) {
		return connectError(http.StatusBadRequest, "invalid_header", "Use a header name such as Ocp-Apim-Subscription-Key; Host, Content-Type and the like are reserved.")
	}
	if a.Prefix != nil {
		prefix := strings.TrimSpace(*a.Prefix)
		if len(prefix) > 32 || strings.ContainsAny(prefix, "\r\n") {
			return connectError(http.StatusBadRequest, "invalid_prefix", "The prefix must be one short word, such as Bearer, or empty.")
		}
		a.Prefix = &prefix
	}
	return nil
}

// checkSystemOneHost refuses an endpoint whose host resolves to an address
// no API is served from: link-local (cloud metadata), multicast and reserved
// ranges. Private and loopback addresses stay reachable, as a self-hosted
// model runtime's are.
func checkSystemOneHost(ctx context.Context, endpoint string) *systemOneConnectError {
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return connectError(http.StatusBadRequest, "invalid_endpoint", "The endpoint is not a URL.")
	}
	policy := modelDiscoveryNetworkPolicy{allowPrivate: true}
	restricted := connectError(http.StatusBadRequest, "restricted_endpoint", "The endpoint points at a reserved or link-local network address, which no System One API is served from.")
	host := parsed.Hostname()
	if literal, parseErr := netip.ParseAddr(host); parseErr == nil {
		if !modelDiscoveryAddressAllowed(literal, policy) {
			return restricted
		}
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, systemOneResolveTimeout)
	defer cancel()
	addresses, err := net.DefaultResolver.LookupNetIP(ctx, "ip", host)
	if err != nil || len(addresses) == 0 {
		return connectError(http.StatusBadGateway, "unresolved_endpoint", fmt.Sprintf("%s doesn't resolve from the Dashboard's host; check the endpoint's address.", host))
	}
	for _, address := range addresses {
		if !modelDiscoveryAddressAllowed(address, policy) {
			return restricted
		}
	}
	return nil
}

// savedSystemOneDeployment is the saved systemone deployment name, as the
// persisted configuration declares it.
func savedSystemOneDeployment(configPath, name string) (routerconfig.ModelDeployment, bool) {
	data, err := readPersistedDashboardConfig(configPath)
	if err != nil {
		return routerconfig.ModelDeployment{}, false
	}
	readable, _ := readableRouterConfig(data)
	cfg, err := routerconfig.ParseGlobalYAMLBytesWithoutEnvExpansion(readable)
	if err != nil {
		return routerconfig.ModelDeployment{}, false
	}
	deployment, ok := cfg.ModelDeployments[name]
	return deployment, ok && deployment.IsSystemOne()
}

func sameSystemOneEndpoint(left, right string) bool {
	return strings.TrimRight(strings.TrimSpace(left), "/") == strings.TrimRight(strings.TrimSpace(right), "/")
}

// deployment is the systemone deployment a call to model goes to, and the
// context that carries a typed key. A typed key travels as the call's
// delegated credential, so it is sent once and never written anywhere.
func (c SystemOneConnection) deployment(ctx context.Context, configPath, model string, questionTypes []string) (routerconfig.ModelDeployment, context.Context, *systemOneConnectError) {
	deployment := routerconfig.ModelDeployment{
		Provider: routerconfig.SystemOneProvider, Endpoint: c.Endpoint, Model: model,
		Schema: c.Schema, Deviations: slices.Clone(c.Deviations), TimeoutMs: c.TimeoutMS,
	}
	if len(questionTypes) > 0 {
		deployment.Capabilities = &routerconfig.DeploymentCapabilities{QuestionTypes: slices.Clone(questionTypes)}
	}
	switch c.Auth.Mode {
	case systemOneAuthKey:
		deployment.Auth = &routerconfig.DeploymentAuth{Credential: routerconfig.CredentialDelegated, Header: c.Auth.Header, Prefix: c.Auth.Prefix}
		return deployment, principal.ForRequest(ctx, c.Auth.Key), nil
	case systemOneAuthStored:
		saved, ok := savedSystemOneDeployment(configPath, c.Deployment)
		switch {
		case !ok:
			return deployment, ctx, connectError(http.StatusNotFound, "deployment_not_found", fmt.Sprintf("No saved System One API is named %s any more; enter its key again.", c.Deployment))
		case !sameSystemOneEndpoint(saved.Endpoint, c.Endpoint):
			return deployment, ctx, connectError(http.StatusBadRequest, "key_required", "The endpoint changed, so the saved key isn't sent to it: enter the key again.")
		case saved.Auth.Delegated():
			return deployment, ctx, connectError(http.StatusBadRequest, "delegated_credential", "This API answers with each user's own credential; test it from the Playground, which asks for one.")
		case saved.Auth == nil:
			return deployment, ctx, nil
		}
		stored := *saved.Auth
		if c.Auth.Header != "" {
			stored.Header = c.Auth.Header
		}
		if c.Auth.Prefix != nil {
			stored.Prefix = c.Auth.Prefix
		}
		deployment.Auth = &stored
	}
	return deployment, ctx, nil
}

// systemOneListingURL is where a schema lists its models: a relative listing
// path replaces the endpoint's last segment (POST /v1/systemone lists at
// GET /v1/models), an absolute one follows the endpoint.
func systemOneListingURL(endpoint, path string) string {
	if strings.HasPrefix(path, "/") {
		return strings.TrimRight(endpoint, "/") + path
	}
	base, err := url.Parse(endpoint)
	if err != nil {
		return endpoint
	}
	return base.ResolveReference(&url.URL{Path: path, RawQuery: base.RawQuery}).String()
}

// redactKey removes a typed key from text an API sent back.
func (c SystemOneConnection) redactKey(text string) string {
	if c.Auth.Key != "" {
		text = strings.ReplaceAll(text, c.Auth.Key, "•••")
	}
	text = strings.Join(strings.Fields(text), " ")
	if runes := []rune(text); len(runes) > systemOneMaxDetailRunes {
		text = string(runes[:systemOneMaxDetailRunes]) + "…"
	}
	return text
}

// callFailure explains a call that brought no usable answer.
func (c SystemOneConnection) callFailure(err error, status int, detail string) *systemOneConnectError {
	host := c.Endpoint
	if parsed, parseErr := url.Parse(c.Endpoint); parseErr == nil && parsed.Host != "" {
		host = parsed.Host
	}
	detail = c.redactKey(detail)
	withDetail := func(message string) string {
		if detail == "" {
			return message
		}
		return message + " It said: " + detail
	}
	var dnsError *net.DNSError
	var opError *net.OpError
	switch {
	case errors.Is(err, context.DeadlineExceeded) || status == http.StatusGatewayTimeout || status == http.StatusRequestTimeout:
		return connectError(http.StatusGatewayTimeout, "deadline_exceeded", fmt.Sprintf("%s didn't answer within the %s timeout. Raise the timeout, or check that the endpoint is up.", host, formatTimeout(c.TimeoutMS)))
	case errors.As(err, &dnsError), errors.As(err, &opError):
		return connectError(http.StatusBadGateway, "external_unreachable", fmt.Sprintf("The Dashboard can't reach %s. Check the endpoint, and that this host may connect to it.", host))
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		message := fmt.Sprintf("%s refused the key (HTTP %d). Check the key", host, status)
		if c.Auth.Header != "" {
			message += fmt.Sprintf(", and that it goes in the %s header", c.Auth.Header)
		}
		return connectError(http.StatusBadGateway, "credential_refused", message+".")
	case status == http.StatusNotFound:
		return connectError(http.StatusBadGateway, "not_found", withDetail(fmt.Sprintf("%s has no such endpoint or model (HTTP 404). Check the URL and the model name.", host)))
	case status == http.StatusTooManyRequests || status == 529:
		return connectError(http.StatusBadGateway, "rate_limited", fmt.Sprintf("%s is rate limiting this key (HTTP %d). Try again shortly.", host, status))
	case status >= 400 && status < 500:
		return connectError(http.StatusBadGateway, "rejected", withDetail(fmt.Sprintf("%s rejected the request (HTTP %d). It may speak the other protocol.", host, status)))
	case status >= 500:
		return connectError(http.StatusBadGateway, "external_failed", withDetail(fmt.Sprintf("%s failed to answer (HTTP %d).", host, status)))
	case err != nil:
		return connectError(http.StatusBadGateway, "external_unavailable", fmt.Sprintf("%s returned no answer.", host))
	}
	return connectError(http.StatusBadGateway, "invalid_answer", withDetail(fmt.Sprintf("%s answered with something that isn't a System One answer.", host)))
}

func formatTimeout(ms int) string {
	if ms%1000 == 0 {
		return fmt.Sprintf("%d s", ms/1000)
	}
	return fmt.Sprintf("%d ms", ms)
}

// listModels reads the endpoint's listing through the schema's own codec.
func (c SystemOneConnection) listModels(ctx context.Context, deployment routerconfig.ModelDeployment) (SystemOneModelsResponse, *systemOneConnectError) {
	codec, _, err := systemonecodec.Builtin().Resolve(systemonecodec.SchemaID(c.Schema), c.Deviations)
	if err != nil {
		return SystemOneModelsResponse{}, connectError(http.StatusBadRequest, "invalid_schema", err.Error())
	}
	lister := deployment
	lister.Endpoint = systemOneListingURL(deployment.Endpoint, codec.ListingPath())
	lister.TimeoutMs = max(c.TimeoutMS, systemOneMinListingTimeoutMS)
	client, err := connector.ForDeployment(lister, connector.Options{
		AttemptTimeout: systemOneListingTimeout, MaxRetries: 0, MaxRequestBytes: systemOneConnectBodyLimit,
		MaxResponseBytes: systemOneListingLimit, MaxErrorBytes: systemOneConnectBodyLimit,
	})
	if err != nil {
		return SystemOneModelsResponse{}, connectError(http.StatusBadRequest, "invalid_endpoint", "The endpoint can't be called: "+err.Error())
	}
	defer func() { _ = client.Close() }()
	started := time.Now()
	result, err := client.DoRequest(ctx, connector.Operation{Name: "systemone_listing", Method: http.MethodGet, RetrySafe: true}, connector.Request{})
	elapsed := time.Since(started).Milliseconds()
	status, body := result.StatusCode, result.Body
	var remote *connector.Error
	if errors.As(err, &remote) && remote.Kind == connector.KindStatus {
		status, err = remote.StatusCode, nil
		body, _ = remote.ResponseBody()
	}
	if err != nil {
		cause := err
		if remote != nil && remote.Cause != nil {
			cause = remote.Cause
		}
		return SystemOneModelsResponse{}, c.callFailure(cause, 0, "")
	}
	unlisted := SystemOneModelsResponse{Models: []SystemOneListedModel{}, LatencyMS: elapsed}
	switch {
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		return SystemOneModelsResponse{}, c.callFailure(nil, status, "")
	case status == http.StatusNotFound || status == http.StatusMethodNotAllowed:
		unlisted.Message = "The endpoint lists no models. Type the model's name, and declare what it answers."
		return unlisted, nil
	case status != http.StatusOK:
		return SystemOneModelsResponse{}, c.callFailure(nil, status, string(body))
	}
	listing, err := codec.DecodeListing(status, body)
	if err != nil {
		unlisted.Message = "The endpoint's model list isn't in the form this protocol reads. Check the protocol, or type the model's name."
		return unlisted, nil
	}
	response := SystemOneModelsResponse{Models: make([]SystemOneListedModel, 0, len(listing.Models)), Listed: true, LatencyMS: elapsed}
	for _, model := range listing.Models {
		if strings.TrimSpace(model.Name) == "" {
			continue
		}
		entry := SystemOneListedModel{ID: model.Name, Description: model.Description}
		if data, ok := systemonecodec.ListedCardJSON(model); ok {
			var card struct {
				QuestionTypes []string `json:"question_types"`
				Presets       []string `json:"presets"`
				Modalities    []string `json:"modalities"`
				Limits        struct {
					MaxInputTokens int `json:"max_input_tokens"`
				} `json:"limits"`
			}
			if json.Unmarshal(data, &card) == nil && len(card.QuestionTypes) > 0 {
				entry.Card = true
				entry.QuestionTypes, entry.Presets, entry.Modalities = card.QuestionTypes, card.Presets, card.Modalities
				entry.MaxInputTokens = card.Limits.MaxInputTokens
			}
		}
		response.Models = append(response.Models, entry)
	}
	if len(response.Models) == 0 {
		response.Message = "The endpoint lists no models. Type the model's name, and declare what it answers."
	}
	return response, nil
}

// systemOneTestBody is the native request a test sends: the questions among
// choice and noul the model answers.
func systemOneTestBody(questionTypes []string) (json.RawMessage, []SystemOneTestAnswer) {
	asks := func(kind string) bool { return len(questionTypes) == 0 || slices.Contains(questionTypes, kind) }
	questions := map[string]any{}
	answers := []SystemOneTestAnswer{
		{Name: systemOneConnectChoiceName, Type: "choice", Question: systemOneConnectChoiceAsked},
		{Name: systemOneConnectNoulName, Type: "noul", Question: systemOneConnectNoulAsked},
	}
	for index := range answers {
		if !asks(answers[index].Type) {
			answers[index].Skipped = fmt.Sprintf("The model doesn't answer %s questions.", answers[index].Type)
			continue
		}
		question := map[string]any{"type": answers[index].Type, "instructions": answers[index].Question}
		if answers[index].Type == "choice" {
			question["choices"] = systemOneTestChoices
		}
		questions[answers[index].Name] = question
	}
	body, _ := json.Marshal(map[string]any{"state": systemOneConnectTestState, "questions": questions})
	return body, answers
}

// test asks the model the test questions through the Router's client for
// the connection's schema, as a signal would ask it.
func (c SystemOneConnection) test(ctx context.Context, deployment routerconfig.ModelDeployment, questionTypes []string) (SystemOneTestResponse, *systemOneConnectError) {
	body, answers := systemOneTestBody(questionTypes)
	response := SystemOneTestResponse{Model: deployment.Model, Schema: c.Schema, State: systemOneConnectTestState, Answers: answers}
	if !slices.ContainsFunc(answers, func(answer SystemOneTestAnswer) bool { return answer.Skipped == "" }) {
		return response, connectError(http.StatusBadRequest, "unsupported_questions", "The model answers neither choice nor noul questions, so the Router's signals can't use it.")
	}
	remote, err := modelservice.NewRemoteSystemOne(&routerconfig.RouterConfig{InlineModels: routerconfig.InlineModels{
		ModelDeployments: map[string]routerconfig.ModelDeployment{systemOneTestDeployment: deployment},
	}})
	if err != nil {
		return response, connectError(http.StatusBadRequest, "invalid_connection", "The connection can't be used: "+c.redactKey(err.Error()))
	}
	defer func() { _ = remote.Close() }()
	callCtx, cancel := context.WithTimeout(ctx, time.Duration(c.TimeoutMS)*time.Millisecond)
	defer cancel()
	started := time.Now()
	result, err := remote.Forward(callCtx, systemOneTestDeployment, body)
	response.LatencyMS = time.Since(started).Milliseconds()
	if err != nil {
		if callCtx.Err() != nil {
			err = context.DeadlineExceeded
		}
		return response, c.callFailure(err, 0, "")
	}
	var native struct {
		Model   string                     `json:"model"`
		Answers map[string]json.RawMessage `json:"answers"`
		Error   *struct {
			Code    string `json:"code"`
			Message string `json:"message"`
			Status  int    `json:"status"`
		} `json:"error"`
	}
	if json.Unmarshal(result.Body, &native) != nil {
		return response, c.callFailure(nil, 0, "")
	}
	if result.Status >= 400 || native.Error != nil {
		status := result.Status
		detail := ""
		if native.Error != nil {
			detail = strings.TrimSpace(native.Error.Code + ": " + native.Error.Message)
			if native.Error.Status != 0 {
				status = native.Error.Status
			}
		}
		if status < 400 {
			status = http.StatusBadGateway
		}
		return response, c.callFailure(nil, status, detail)
	}
	if native.Model != "" {
		response.Model = native.Model
	}
	response.Passed = true
	for index := range response.Answers {
		answer := &response.Answers[index]
		if answer.Skipped != "" {
			continue
		}
		raw, ok := native.Answers[answer.Name]
		if !ok {
			answer.Error = "The API sent no answer to this question."
			response.Passed = false
			continue
		}
		var parsed struct {
			Type          string             `json:"type"`
			Choice        string             `json:"choice"`
			Noul          *float64           `json:"noul"`
			Confidence    *float64           `json:"confidence"`
			Probabilities map[string]float64 `json:"probabilities"`
			Error         string             `json:"error"`
			Message       string             `json:"message"`
		}
		if json.Unmarshal(raw, &parsed) != nil {
			answer.Error = "The answer isn't one a System One question takes."
			response.Passed = false
			continue
		}
		switch {
		case parsed.Error != "" || parsed.Message != "":
			answer.Error = c.redactKey(strings.TrimSpace(parsed.Error + " " + parsed.Message))
		case answer.Type == "choice" && parsed.Choice != "":
			answer.Choice, answer.Confidence, answer.Probabilities = parsed.Choice, parsed.Confidence, parsed.Probabilities
		case answer.Type == "noul" && parsed.Noul != nil:
			answer.Noul = parsed.Noul
		default:
			answer.Error = "The answer is missing its value."
		}
		if answer.Error != "" {
			response.Passed = false
		}
	}
	return response, nil
}

// SystemOneModelsHandler lists a remote System One API's models.
func SystemOneModelsHandler(configPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var request SystemOneConnection
		if !decodeSystemOneConnect(w, r, &request) {
			return
		}
		if err := request.normalize(); err != nil {
			writeSystemOneConnectError(w, err)
			return
		}
		if err := checkSystemOneHost(r.Context(), request.Endpoint); err != nil {
			writeSystemOneConnectError(w, err)
			return
		}
		deployment, ctx, connErr := request.deployment(r.Context(), configPath, "", nil)
		if connErr != nil {
			writeSystemOneConnectError(w, connErr)
			return
		}
		listing, connErr := request.listModels(ctx, deployment)
		if connErr != nil {
			writeSystemOneConnectError(w, connErr)
			return
		}
		writeSystemOneConnectJSON(w, listing)
	}
}

// SystemOneTestHandler asks one model of a remote System One API a choice
// and a noul question, and reports its answers and latency.
func SystemOneTestHandler(configPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var request SystemOneTestRequest
		if !decodeSystemOneConnect(w, r, &request) {
			return
		}
		request.Model = strings.TrimSpace(request.Model)
		if request.Model == "" {
			writeSystemOneConnectError(w, connectError(http.StatusBadRequest, "model_required", "Pick the model to test, or type its name."))
			return
		}
		if err := request.normalize(); err != nil {
			writeSystemOneConnectError(w, err)
			return
		}
		if err := checkSystemOneHost(r.Context(), request.Endpoint); err != nil {
			writeSystemOneConnectError(w, err)
			return
		}
		deployment, ctx, connErr := request.deployment(r.Context(), configPath, request.Model, request.QuestionTypes)
		if connErr != nil {
			writeSystemOneConnectError(w, connErr)
			return
		}
		result, connErr := request.test(ctx, deployment, request.QuestionTypes)
		if connErr != nil {
			writeSystemOneConnectError(w, connErr)
			return
		}
		writeSystemOneConnectJSON(w, result)
	}
}

// systemOneDeploymentPatch is the global merge patch that declares the
// deployment, with auth naming where its key is stored.
func (s SystemOneSaveRequest) systemOneDeploymentPatch(auth map[string]any) ([]byte, error) {
	node := map[string]any{
		"provider": routerconfig.SystemOneProvider, "endpoint": s.Endpoint, "model": s.Model,
		"schema": s.Schema, "timeout_ms": s.TimeoutMS,
	}
	if len(s.Deviations) > 0 {
		node["deviations"] = s.Deviations
	}
	if len(auth) > 0 {
		node["auth"] = auth
	}
	if caps := s.Capabilities; caps != nil && len(caps.QuestionTypes)+len(caps.Presets)+len(caps.Modalities) > 0 {
		declared := map[string]any{}
		if len(caps.QuestionTypes) > 0 {
			declared["question_types"] = caps.QuestionTypes
		}
		if len(caps.Presets) > 0 {
			declared["presets"] = caps.Presets
		}
		if len(caps.Modalities) > 0 {
			declared["modalities"] = caps.Modalities
		}
		node["capabilities"] = declared
	}
	return json.Marshal(map[string]any{"model_catalog": map[string]any{"deployments": map[string]any{s.Name: node}}})
}

// systemOneAuthNode is the deployment's auth block: the stored key's
// reference, the header and the prefix. created reports a key the store took
// for this save, which a failed save removes.
func (s SystemOneSaveRequest) systemOneAuthNode(configPath string) (node map[string]any, store routerconfig.KeyStore, ref routerconfig.KeyRef, created bool, connErr *systemOneConnectError) {
	node = map[string]any{}
	switch s.Auth.Mode {
	case systemOneAuthNone:
		return nil, nil, ref, false, nil
	case systemOneAuthStored:
		saved, ok := savedSystemOneDeployment(configPath, s.Deployment)
		switch {
		case !ok || s.Deployment != s.Name:
			return nil, nil, ref, false, connectError(http.StatusBadRequest, "key_required", "Enter the API key: the saved key belongs to another deployment.")
		case !sameSystemOneEndpoint(saved.Endpoint, s.Endpoint):
			return nil, nil, ref, false, connectError(http.StatusBadRequest, "key_required", "The endpoint changed, so the saved key isn't sent to it: enter the key again.")
		case saved.Auth == nil || saved.Auth.Delegated() || (saved.Auth.APIKeyFile == "" && saved.Auth.APIKeyEnv == ""):
			return nil, nil, ref, false, connectError(http.StatusBadRequest, "key_required", "The saved deployment holds no key: enter one.")
		case saved.Auth.APIKeyFile != "":
			node["api_key_file"] = saved.Auth.APIKeyFile
		default:
			node["api_key_env"] = saved.Auth.APIKeyEnv
		}
	case systemOneAuthKey:
		var err error
		store, err = configwriter.KeyStore(configPath, routerconfig.ProviderKeyDir, resolvedConfigMapWriter)
		if err == nil {
			ref, created, err = store.Ref(s.Auth.Key, true)
		}
		if err != nil || ref == (routerconfig.KeyRef{}) {
			if err != nil {
				log.Printf("System One connection: the key store did not take the key: %v", err)
			}
			return nil, nil, ref, false, connectError(http.StatusServiceUnavailable, "key_store_unavailable", "This instance has no key store it can write, so the key can't be saved. Keep it in a secret and reference it in the configuration with auth.api_key_env.")
		}
		if ref.File != "" {
			node["api_key_file"] = ref.File
		} else {
			node["api_key_env"] = ref.Env
		}
	}
	if s.Auth.Header != "" {
		node["header"] = s.Auth.Header
	}
	if s.Auth.Prefix != nil {
		node["prefix"] = *s.Auth.Prefix
	}
	return node, store, ref, created, nil
}

// SystemOneSaveHandler saves a connection as a systemone deployment: the key
// into the instance's key store, the deployment into the configuration once
// the Router's validator accepts it, then applied as any save is. Nothing
// consumes the deployment until the default or a signal is bound to it.
func SystemOneSaveHandler(configPath string, readonlyMode bool, configDir string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if readonlyMode {
			writeSystemOneConnectError(w, connectError(http.StatusForbidden, "readonly_mode", "Dashboard is in read-only mode. Configuration editing is disabled."))
			return
		}
		var request SystemOneSaveRequest
		if !decodeSystemOneConnect(w, r, &request) {
			return
		}
		request.Name, request.Model = strings.TrimSpace(request.Name), strings.TrimSpace(request.Model)
		switch {
		case !systemOneDeploymentName.MatchString(request.Name):
			writeSystemOneConnectError(w, connectError(http.StatusBadRequest, "invalid_name", "Name the deployment with letters, digits, dots, dashes or underscores, such as remote-decider."))
			return
		case request.Model == "":
			writeSystemOneConnectError(w, connectError(http.StatusBadRequest, "model_required", "Pick the model the API answers with."))
			return
		}
		if err := request.normalize(); err != nil {
			writeSystemOneConnectError(w, err)
			return
		}
		if err := checkSystemOneHost(r.Context(), request.Endpoint); err != nil {
			writeSystemOneConnectError(w, err)
			return
		}
		release, lockErr := beginOrdinaryRuntimeConfigMutation(configDir)
		if lockErr != nil {
			writeRuntimeConfigMutationError(w, lockErr)
			return
		}
		defer release()
		existingData, err := readPersistedDashboardConfig(configPath)
		if err != nil {
			log.Printf("System One connection: failed to read config: %v", err)
			writeSystemOneConnectError(w, connectError(http.StatusInternalServerError, "config_unreadable", "The configuration can't be read."))
			return
		}
		readable, _ := readableRouterConfig(existingData)
		if current, parseErr := routerconfig.ParseGlobalYAMLBytesWithoutEnvExpansion(readable); parseErr == nil {
			if existing, taken := current.ModelDeployments[request.Name]; taken {
				switch {
				case !existing.IsSystemOne():
					writeSystemOneConnectError(w, connectError(http.StatusConflict, "name_taken", fmt.Sprintf("%s is already a model runtime deployment. Pick another name.", request.Name)))
					return
				case !request.Replace:
					writeSystemOneConnectError(w, connectError(http.StatusConflict, "name_taken", fmt.Sprintf("%s already exists. Pick another name, or replace it.", request.Name)))
					return
				}
			}
		}
		authNode, store, ref, created, connErr := request.systemOneAuthNode(configPath)
		if connErr != nil {
			writeSystemOneConnectError(w, connErr)
			return
		}
		discard := func() {
			if created {
				_ = store.Remove(ref)
			}
		}
		yamlData, connErr := request.mergedConfig(existingData, authNode)
		if connErr != nil {
			discard()
			writeSystemOneConnectError(w, connErr)
			return
		}
		parsed, err := routerconfig.ParseYAMLBytes(yamlData)
		if err != nil {
			discard()
			writeSystemOneConnectError(w, connectError(http.StatusBadRequest, "invalid_config", fmt.Sprintf("The Router would refuse this deployment: %v", err)))
			return
		}
		warnings := savedConfigWarnings(existingData, parsed)
		if created && ref.Env != "" {
			warnings = append(warnings, routerconfig.ConfigWarning{
				Code:  systemOneKeyEnvRestartCode,
				Field: "global.model_catalog.deployments." + request.Name + ".auth",
				Message: "the key moved to a new environment entry that the running Router and Dashboard loaded when " +
					"they started; restart or roll them out before binding this deployment",
			})
		}
		if auth.RejectRevokedMutation(w, r) {
			discard()
			return
		}
		_, keptKeys, err := persistConfig(configPath, yamlData)
		if err != nil {
			discard()
			writeConfigPersistenceError(w, err)
			return
		}
		warnings = append(warnings, keptKeys...)
		if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
			return
		}
		pending, applyErr := applyWrittenConfig(configPath, configDir, existingData, true)
		if applyErr != nil {
			http.Error(w, formatRuntimeApplyError("Failed to apply config to runtime", applyErr), http.StatusInternalServerError)
			return
		}
		if rejectRevokedConfigAndRestore(w, r, configPath, configDir, existingData) {
			return
		}
		switch {
		case configActivationDeferred():
			writeDeferredConfigResponse(w, warnings)
		case pending.status != "":
			writePendingResponse(w, "", pending, warnings)
		default:
			writeConfigSavedResponse(w, warnings)
		}
	}
}

// mergedConfig is the configuration with the deployment declared, replacing
// one of the same name.
func (s SystemOneSaveRequest) mergedConfig(existingData []byte, authNode map[string]any) ([]byte, *systemOneConnectError) {
	data := existingData
	if s.Replace {
		removal, _ := json.Marshal(map[string]any{"model_catalog": map[string]any{"deployments": map[string]any{s.Name: nil}}})
		merged, err := mergeGlobalOverridePatchYAML(data, removal)
		if err != nil {
			return nil, connectError(http.StatusInternalServerError, "config_unreadable", "The configuration can't be read.")
		}
		data = merged
	}
	patch, err := s.systemOneDeploymentPatch(authNode)
	if err == nil {
		data, err = mergeGlobalOverridePatchYAML(data, patch)
	}
	if err != nil {
		return nil, connectError(http.StatusInternalServerError, "config_unreadable", "The configuration can't be read.")
	}
	return data, nil
}
