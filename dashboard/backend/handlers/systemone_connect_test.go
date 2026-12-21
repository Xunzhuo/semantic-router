package handlers

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const systemOneMockKey = "sk-connect-test-0123456789"

// systemOneMock is a System One API speaking one protocol: the models
// listing beside the endpoint, single requests, and for vllm-sr/5.0 batches.
type systemOneMock struct {
	schema string
	header string
	prefix string
	mu     sync.Mutex
	bodies []map[string]any
}

func (m *systemOneMock) authorized(r *http.Request) bool {
	value := m.prefix + systemOneMockKey
	if m.prefix != "" {
		value = m.prefix + " " + systemOneMockKey
	}
	return r.Header.Get(m.header) == value
}

func (m *systemOneMock) answer(request map[string]any) map[string]any {
	answers := map[string]any{}
	questions, _ := request["questions"].(map[string]any)
	for name, raw := range questions {
		question, _ := raw.(map[string]any)
		switch question["type"] {
		case "choice":
			criteria, _ := question["criteria"].(map[string]any)
			keys := make([]string, 0, len(criteria))
			for key := range criteria {
				keys = append(keys, key)
			}
			slices.Sort(keys)
			probabilities := map[string]float64{}
			for _, key := range keys {
				probabilities[key] = 0.05
			}
			probabilities[keys[0]] = 0.9
			answers[name] = map[string]any{"type": "choice", "choice": keys[0], "confidence": 0.9, "probabilities": probabilities}
		case "noul":
			answers[name] = map[string]any{"type": "noul", "noul": 0.81}
		}
	}
	return map[string]any{"model": request["model"], "answers": answers, "usage": map[string]int{"input_tokens": 40, "output_tokens": 2}}
}

func (m *systemOneMock) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !m.authorized(r) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"detail":"invalid key"}`))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/v1/models":
		entry := map[string]any{"name": "acme/decider-1", "description": "A decider"}
		if m.schema == "vllm-sr/5.0" {
			entry = map[string]any{
				"name": "vllm-sr/vela3-mini", "description": "Vela 3 mini",
				"card": map[string]any{
					"question_types": []string{"choice", "noul", "score", "span", "set"}, "presets": []string{"pii"},
					"modalities": []string{"text", "image", "video"}, "limits": map[string]int{"max_input_tokens": 32768},
				},
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"models": []any{entry}})
	case r.Method == http.MethodPost && r.URL.Path == "/v1/systemone":
		var request map[string]any
		data, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(data, &request)
		m.mu.Lock()
		m.bodies = append(m.bodies, request)
		m.mu.Unlock()
		for field := range request {
			if m.schema == "systemone/0.2" && !slices.Contains([]string{"model", "state", "questions", "assets"}, field) {
				w.WriteHeader(http.StatusUnprocessableEntity)
				_, _ = w.Write([]byte(`{"detail":[{"loc":["body","` + field + `"],"msg":"extra fields not permitted","type":"extra"}]}`))
				return
			}
		}
		_ = json.NewEncoder(w).Encode(m.answer(request))
	default:
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"detail":"Not Found"}`))
	}
}

func newSystemOneMock(t *testing.T, schema, header, prefix string) (*systemOneMock, string) {
	t.Helper()
	mock := &systemOneMock{schema: schema, header: header, prefix: prefix}
	server := httptest.NewServer(mock)
	t.Cleanup(server.Close)
	return mock, server.URL + "/v1/systemone"
}

func postSystemOneConnect(t *testing.T, handler http.HandlerFunc, body any) *httptest.ResponseRecorder {
	t.Helper()
	data, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	request := httptest.NewRequest(http.MethodPost, "/", bytes.NewReader(data))
	request = request.WithContext(requestAs("/", "config.read", "config.write").Context())
	response := httptest.NewRecorder()
	handler(response, request)
	if strings.Contains(response.Body.String(), systemOneMockKey) {
		t.Fatalf("the response carries the key: %s", response.Body.String())
	}
	return response
}

func keyedConnection(endpoint, schema string) map[string]any {
	return map[string]any{"endpoint": endpoint, "schema": schema, "auth": map[string]any{"mode": "key", "key": systemOneMockKey}}
}

func TestSystemOneConnectListsEachProtocolsModels(t *testing.T) {
	for _, tc := range []struct {
		schema string
		model  string
		card   bool
	}{
		{"vllm-sr/5.0", "vllm-sr/vela3-mini", true},
		{"systemone/0.2", "acme/decider-1", false},
	} {
		t.Run(tc.schema, func(t *testing.T) {
			_, endpoint := newSystemOneMock(t, tc.schema, "Authorization", "Bearer")
			response := postSystemOneConnect(t, SystemOneModelsHandler(""), keyedConnection(endpoint, tc.schema))
			if response.Code != http.StatusOK {
				t.Fatalf("status = %d: %s", response.Code, response.Body.String())
			}
			var listing SystemOneModelsResponse
			if err := json.Unmarshal(response.Body.Bytes(), &listing); err != nil {
				t.Fatal(err)
			}
			if !listing.Listed || len(listing.Models) != 1 || listing.Models[0].ID != tc.model || listing.Models[0].Card != tc.card {
				t.Fatalf("listing = %+v", listing)
			}
			if tc.card && (!slices.Contains(listing.Models[0].QuestionTypes, "span") || listing.Models[0].MaxInputTokens != 32768) {
				t.Fatalf("card not read: %+v", listing.Models[0])
			}
		})
	}
}

func TestSystemOneConnectTestAsksAChoiceAndANoulInTheChosenProtocol(t *testing.T) {
	for _, schema := range []string{"vllm-sr/5.0", "systemone/0.2"} {
		t.Run(schema, func(t *testing.T) {
			mock, endpoint := newSystemOneMock(t, schema, "Authorization", "Bearer")
			body := keyedConnection(endpoint, schema)
			body["model"] = "acme/decider-1"
			response := postSystemOneConnect(t, SystemOneTestHandler(""), body)
			if response.Code != http.StatusOK {
				t.Fatalf("status = %d: %s", response.Code, response.Body.String())
			}
			var result SystemOneTestResponse
			if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
				t.Fatal(err)
			}
			if !result.Passed || len(result.Answers) != 2 || result.Schema != schema {
				t.Fatalf("result = %+v", result)
			}
			if result.Answers[0].Choice != "build" || result.Answers[0].Probabilities["build"] != 0.9 {
				t.Fatalf("choice answer = %+v", result.Answers[0])
			}
			if result.Answers[1].Noul == nil || *result.Answers[1].Noul != 0.81 {
				t.Fatalf("noul answer = %+v", result.Answers[1])
			}
			if len(mock.bodies) != 1 || mock.bodies[0]["model"] != "acme/decider-1" {
				t.Fatalf("the API got %+v", mock.bodies)
			}
			question := mock.bodies[0]["questions"].(map[string]any)[systemOneConnectChoiceName].(map[string]any)
			if _, ok := question["criteria"].(map[string]any)["debug"]; !ok {
				t.Fatalf("the choice went without its criteria: %+v", question)
			}
		})
	}
}

func TestSystemOneConnectTestSkipsWhatTheModelDoesNotAnswer(t *testing.T) {
	mock, endpoint := newSystemOneMock(t, "systemone/0.2", "Authorization", "Bearer")
	body := keyedConnection(endpoint, "systemone/0.2")
	body["model"], body["question_types"] = "acme/decider-1", []string{"noul", "score"}
	response := postSystemOneConnect(t, SystemOneTestHandler(""), body)
	var result SystemOneTestResponse
	if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil || response.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", response.Code, response.Body.String())
	}
	if result.Answers[0].Skipped == "" || result.Answers[1].Noul == nil || !result.Passed {
		t.Fatalf("result = %+v", result)
	}
	if _, asked := mock.bodies[0]["questions"].(map[string]any)[systemOneConnectChoiceName]; asked {
		t.Fatal("asked a choice the model does not answer")
	}
}

func TestSystemOneConnectSendsTheKeyInTheGatewaysHeader(t *testing.T) {
	_, endpoint := newSystemOneMock(t, "vllm-sr/5.0", "X-Gateway-Key", "")
	body := keyedConnection(endpoint, "vllm-sr/5.0")
	body["auth"] = map[string]any{"mode": "key", "key": systemOneMockKey, "header": "X-Gateway-Key", "prefix": ""}
	if response := postSystemOneConnect(t, SystemOneModelsHandler(""), body); response.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", response.Code, response.Body.String())
	}
	refused := postSystemOneConnect(t, SystemOneModelsHandler(""), keyedConnection(endpoint, "vllm-sr/5.0"))
	if refused.Code != http.StatusBadGateway || !strings.Contains(refused.Body.String(), "credential_refused") {
		t.Fatalf("status = %d: %s", refused.Code, refused.Body.String())
	}
}

func TestSystemOneConnectRefusesRestrictedEndpointsAndBadFields(t *testing.T) {
	for name, tc := range map[string]struct {
		body map[string]any
		code string
	}{
		"metadata address": {keyedConnection("http://169.254.169.254/v1/systemone", "vllm-sr/5.0"), "restricted_endpoint"},
		"unspecified":      {keyedConnection("http://0.0.0.0:8000/v1/systemone", "vllm-sr/5.0"), "restricted_endpoint"},
		"credentials":      {keyedConnection("https://user:pass@example.com/v1/systemone", "vllm-sr/5.0"), "invalid_endpoint"},
		"scheme":           {keyedConnection("ftp://example.com/v1/systemone", "vllm-sr/5.0"), "invalid_endpoint"},
		"protocol":         {keyedConnection("https://example.com/v1/systemone", "vllm-sr/4.0"), "invalid_schema"},
		"missing key":      {map[string]any{"endpoint": "https://example.com/v1/systemone", "schema": "vllm-sr/5.0", "auth": map[string]any{"mode": "key"}}, "key_required"},
		"reserved header":  {map[string]any{"endpoint": "https://example.com/v1/systemone", "schema": "vllm-sr/5.0", "auth": map[string]any{"mode": "key", "key": "k", "header": "Host"}}, "invalid_header"},
		"timeout":          {map[string]any{"endpoint": "https://example.com/v1/systemone", "schema": "vllm-sr/5.0", "timeout_ms": 120000, "auth": map[string]any{"mode": "none"}}, "invalid_timeout"},
	} {
		t.Run(name, func(t *testing.T) {
			response := postSystemOneConnect(t, SystemOneModelsHandler(""), tc.body)
			if response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), `"error":"`+tc.code+`"`) {
				t.Fatalf("status = %d: %s", response.Code, response.Body.String())
			}
		})
	}
}

func saveSystemOneConnection(t *testing.T, configPath string, body map[string]any) *httptest.ResponseRecorder {
	t.Helper()
	previous := propagateConfig
	propagateConfig = func(string, string) error { return nil }
	t.Cleanup(func() { propagateConfig = previous })
	return postSystemOneConnect(t, SystemOneSaveHandler(configPath, false, filepath.Dir(configPath)), body)
}

func providerKeyFiles(t *testing.T, configPath string) []string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Join(filepath.Dir(configPath), routerconfig.ProviderKeyDir))
	if err != nil && !os.IsNotExist(err) {
		t.Fatal(err)
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names
}

func TestSystemOneConnectSavesTheKeyInTheKeyStoreAndValidates(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	_, endpoint := newSystemOneMock(t, "systemone/0.2", "Authorization", "Bearer")
	body := keyedConnection(endpoint, "systemone/0.2")
	body["name"], body["model"], body["timeout_ms"], body["deviations"] = "remote-decider", "acme/decider-1", 6000, []string{"state_text"}
	body["capabilities"] = map[string]any{"question_types": []string{"choice", "noul", "score"}, "modalities": []string{"text"}}
	response := saveSystemOneConnection(t, configPath, body)
	if response.Code != http.StatusOK || !strings.Contains(response.Body.String(), `"status":"success"`) {
		t.Fatalf("status = %d: %s", response.Code, response.Body.String())
	}
	data, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), systemOneMockKey) {
		t.Fatal("the key was written into the configuration")
	}
	cfg, err := routerconfig.ParseYAMLBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	saved := cfg.ModelDeployments["remote-decider"]
	if !saved.IsSystemOne() || saved.Model != "acme/decider-1" || saved.Schema != "systemone/0.2" || saved.TimeoutMs != 6000 ||
		!slices.Equal(saved.Deviations, []string{"state_text"}) || !slices.Equal(saved.DeclaredQuestionTypes(), []string{"choice", "noul", "score"}) {
		t.Fatalf("saved deployment = %+v", saved)
	}
	if saved.Auth == nil || filepath.Dir(saved.Auth.APIKeyFile) != filepath.Join(filepath.Dir(configPath), routerconfig.ProviderKeyDir) {
		t.Fatalf("auth = %+v", saved.Auth)
	}
	if key, readErr := saved.Auth.Key(); readErr != nil || key != systemOneMockKey {
		t.Fatal("the stored key is not the one entered")
	}

	// The saved key is sent again only to the endpoint it was saved with.
	stored := map[string]any{"endpoint": endpoint, "schema": "systemone/0.2", "deployment": "remote-decider", "auth": map[string]any{"mode": "stored"}, "model": "acme/decider-1"}
	if again := postSystemOneConnect(t, SystemOneTestHandler(configPath), stored); again.Code != http.StatusOK {
		t.Fatalf("stored key test status = %d: %s", again.Code, again.Body.String())
	}
	stored["endpoint"] = "http://127.0.0.1:1/v1/systemone"
	if moved := postSystemOneConnect(t, SystemOneTestHandler(configPath), stored); moved.Code != http.StatusBadRequest || !strings.Contains(moved.Body.String(), "key_required") {
		t.Fatalf("moved endpoint status = %d: %s", moved.Code, moved.Body.String())
	}

	if taken := saveSystemOneConnection(t, configPath, body); taken.Code != http.StatusConflict {
		t.Fatalf("a second save of the same name = %d: %s", taken.Code, taken.Body.String())
	}
	body["replace"] = true
	if replaced := saveSystemOneConnection(t, configPath, body); replaced.Code != http.StatusOK {
		t.Fatalf("replace status = %d: %s", replaced.Code, replaced.Body.String())
	}
	if files := providerKeyFiles(t, configPath); len(files) != 1 {
		t.Fatalf("one key saved twice left %d key files", len(files))
	}
}

func TestSystemOneConnectSaveLeavesNoKeyWhenTheRouterRefuses(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	before, _ := os.ReadFile(configPath)
	body := keyedConnection("http://127.0.0.1:9/v1/systemone", "vllm-sr/5.0")
	body["name"], body["model"] = "remote-decider", "vllm-sr/vela3-mini"
	body["capabilities"] = map[string]any{"question_types": []string{"banana"}}
	response := saveSystemOneConnection(t, configPath, body)
	if response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), "invalid_config") {
		t.Fatalf("status = %d: %s", response.Code, response.Body.String())
	}
	if files := providerKeyFiles(t, configPath); len(files) != 0 {
		t.Fatalf("a refused save left key files: %v", files)
	}
	if after, _ := os.ReadFile(configPath); !bytes.Equal(before, after) {
		t.Fatal("a refused save changed the configuration")
	}
}

func TestSystemOneConnectSaveRefusesARuntimeDeploymentsName(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	body := keyedConnection("http://127.0.0.1:9/v1/systemone", "vllm-sr/5.0")
	body["name"], body["model"], body["replace"] = "primary", "vllm-sr/vela3-mini", true
	response := saveSystemOneConnection(t, configPath, body)
	if response.Code != http.StatusConflict || !strings.Contains(response.Body.String(), "name_taken") {
		t.Fatalf("status = %d: %s", response.Code, response.Body.String())
	}
	if files := providerKeyFiles(t, configPath); len(files) != 0 {
		t.Fatalf("a refused save left key files: %v", files)
	}
}
