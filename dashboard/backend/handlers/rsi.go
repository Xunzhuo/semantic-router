package handlers

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The Self-Evolution page tunes the active recipe from the graded answers in
// Router Replay. recipe-lab's Dashboard RSI (recipe_lab.rsi.dashboard) reads a
// snapshot of the recipes and the replay records and proposes where each
// decision should start on the recipe's ladder. It never writes the
// configuration: a proposal is checked by the Router's validator, and applied
// only when someone accepts it, as every other save is.

const (
	rsiEngineModule      = "recipe_lab.rsi.dashboard"
	rsiRunTimeout        = 3 * time.Minute
	rsiCheckTimeout      = 30 * time.Second
	rsiCheckRetry        = 30 * time.Second
	rsiReplayPage        = 100
	rsiReplayMaxRecords  = 20000
	rsiReplayTimeout     = 15 * time.Second
	rsiMaxHistory        = 50
	rsiDefaultGoal       = "balanced"
	rsiDefaultMinAnswers = 8
	rsiMaxMinAnswers     = 1000
	rsiBodyLimit         = 64 << 10
	rsiRunIdle           = "idle"
	rsiRunRunning        = "running"
	rsiRunDone           = "done"
	rsiRunFailed         = "failed"
	rsiProposed          = "proposed"
	rsiAccepted          = "accepted"
	rsiRejected          = "rejected"
)

// RSIGoal is a tuning goal the page offers.
type RSIGoal struct {
	ID      string `json:"id"`
	Title   string `json:"title"`
	Summary string `json:"summary"`
}

var rsiGoals = []RSIGoal{
	{ID: "balanced", Title: "Balanced", Summary: "Moves a decision up or down when its graded answers clearly ask for it."},
	{ID: "quality_first", Title: "Quality first", Summary: "Moves up sooner, and down only when answers are clearly more than needed."},
	{ID: "cost_saver", Title: "Cost saver", Summary: "Moves down sooner, and up only when answers clearly fall short."},
}

// RSIEngine says whether the engine can run here, and if not, why.
type RSIEngine struct {
	Ready   bool   `json:"ready"`
	Message string `json:"message,omitempty"`
}

// RSIRun is the latest run's progress.
type RSIRun struct {
	State      string `json:"state"`
	Phase      string `json:"phase,omitempty"`
	Goal       string `json:"goal,omitempty"`
	StartedAt  string `json:"started_at,omitempty"`
	FinishedAt string `json:"finished_at,omitempty"`
	Records    int    `json:"records,omitempty"`
	Error      string `json:"error,omitempty"`
}

// RSIProposal is a run's result: the engine's proposal, whether the Router
// would take it, and what became of it.
type RSIProposal struct {
	ID        string          `json:"id"`
	CreatedAt string          `json:"created_at"`
	Goal      string          `json:"goal"`
	Result    json.RawMessage `json:"result"`
	// Invalid is why the Router would refuse the proposed change; a proposal
	// with a reason can't be accepted.
	Invalid   string `json:"invalid,omitempty"`
	Decided   string `json:"decided,omitempty"`
	DecidedAt string `json:"decided_at,omitempty"`
}

// RSIHistoryEntry is one event in the page's history.
type RSIHistoryEntry struct {
	At         string `json:"at"`
	Event      string `json:"event"`
	Goal       string `json:"goal,omitempty"`
	Summary    string `json:"summary,omitempty"`
	Changes    int    `json:"changes,omitempty"`
	ProposalID string `json:"proposal_id,omitempty"`
}

// RSIRecipe is the recipe a run tunes.
type RSIRecipe struct {
	Name      string `json:"name"`
	Title     string `json:"title"`
	Decisions int    `json:"decisions"`
}

// RSIStatusResponse is returned by GET /api/rsi/status.
type RSIStatusResponse struct {
	Engine   RSIEngine         `json:"engine"`
	Recipe   *RSIRecipe        `json:"recipe,omitempty"`
	Run      RSIRun            `json:"run"`
	Proposal *RSIProposal      `json:"proposal,omitempty"`
	History  []RSIHistoryEntry `json:"history"`
	Goals    []RSIGoal         `json:"goals"`
	Readonly bool              `json:"readonly"`
}

// RSIRunRequest starts a run.
type RSIRunRequest struct {
	Goal       string `json:"goal,omitempty"`
	MinAnswers int    `json:"min_answers,omitempty"`
}

// RSIDecisionRequest accepts or rejects a proposal.
type RSIDecisionRequest struct {
	ID string `json:"id"`
}

// RSIOptions configures RSIHandler.
type RSIOptions struct {
	// Workdir keeps proposals and history; it is never shown.
	Workdir      string
	ConfigPath   string
	ConfigDir    string
	RouterAPIURL string
	PythonBin    string
	RecipeLabDir string
	Readonly     bool
	Credentials  routerauth.CredentialProvider
	// CommandRunner runs the engine; tests replace it. It returns stdout and
	// stderr separately.
	CommandRunner func(ctx context.Context, name string, args []string, env []string) ([]byte, []byte, error)
}

type rsiState struct {
	Proposal *RSIProposal      `json:"proposal,omitempty"`
	History  []RSIHistoryEntry `json:"history"`
}

// RSIHandler serves the Self-Evolution page.
type RSIHandler struct {
	opts RSIOptions

	mu          sync.Mutex
	run         RSIRun
	cancel      context.CancelFunc
	engine      *RSIEngine
	engineAt    time.Time
	engineCheck sync.Mutex
}

// NewRSIHandler creates a new RSIHandler with sensible defaults.
func NewRSIHandler(opts RSIOptions) *RSIHandler {
	if strings.TrimSpace(opts.Workdir) == "" {
		switch {
		case strings.TrimSpace(os.Getenv("DASHBOARD_RSI_WORKDIR")) != "":
			opts.Workdir = strings.TrimSpace(os.Getenv("DASHBOARD_RSI_WORKDIR"))
		case opts.ConfigPath != "":
			opts.Workdir = filepath.Join(filepath.Dir(opts.ConfigPath), "rsi")
		default:
			opts.Workdir = "./data/rsi"
		}
	}
	if strings.TrimSpace(opts.PythonBin) == "" {
		opts.PythonBin = strings.TrimSpace(os.Getenv("DASHBOARD_RSI_PYTHON"))
		if opts.PythonBin == "" {
			opts.PythonBin = "python3"
		}
	}
	if strings.TrimSpace(opts.RecipeLabDir) == "" {
		opts.RecipeLabDir = detectRecipeLabDir()
	}
	return &RSIHandler{opts: opts, run: RSIRun{State: rsiRunIdle}}
}

func detectRecipeLabDir() string {
	if envDir := strings.TrimSpace(os.Getenv("DASHBOARD_RSI_RECIPE_LAB_DIR")); envDir != "" {
		return envDir
	}
	for _, candidate := range []string{"tools/recipe-lab", "../tools/recipe-lab", "../../tools/recipe-lab"} {
		if info, err := os.Stat(filepath.Join(candidate, "recipe_lab", "rsi", "dashboard.py")); err == nil && !info.IsDir() {
			if abs, absErr := filepath.Abs(candidate); absErr == nil {
				return abs
			}
			return candidate
		}
	}
	return ""
}

// Close stops a run in progress.
func (h *RSIHandler) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.cancel != nil {
		h.cancel()
	}
	return nil
}

func writeRSIJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func writeRSIError(w http.ResponseWriter, status int, code, message string) {
	writeRSIJSON(w, status, map[string]string{"error": code, "message": message})
}

func (h *RSIHandler) statePath() string { return filepath.Join(h.opts.Workdir, "state.json") }

func (h *RSIHandler) readState() rsiState {
	state := rsiState{History: []RSIHistoryEntry{}}
	data, err := os.ReadFile(h.statePath())
	if err != nil || json.Unmarshal(data, &state) != nil {
		return rsiState{History: []RSIHistoryEntry{}}
	}
	if state.History == nil {
		state.History = []RSIHistoryEntry{}
	}
	return state
}

func (h *RSIHandler) writeState(state rsiState) error {
	if len(state.History) > rsiMaxHistory {
		state.History = state.History[:rsiMaxHistory]
	}
	if err := os.MkdirAll(h.opts.Workdir, 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(state, "", " ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(h.opts.Workdir, "state-*.json")
	if err != nil {
		return err
	}
	if _, err = tmp.Write(data); err == nil {
		err = tmp.Close()
	} else {
		_ = tmp.Close()
	}
	if err != nil {
		_ = os.Remove(tmp.Name())
		return err
	}
	return os.Rename(tmp.Name(), h.statePath())
}

func (h *RSIHandler) record(entry RSIHistoryEntry, proposal *RSIProposal) {
	state := h.readState()
	if proposal != nil {
		state.Proposal = proposal
	}
	state.History = append([]RSIHistoryEntry{entry}, state.History...)
	if err := h.writeState(state); err != nil {
		log.Printf("Self-Evolution: could not save its history: %v", err)
	}
}

func (h *RSIHandler) env() []string {
	env := os.Environ()
	if h.opts.RecipeLabDir == "" {
		return env
	}
	joined := h.opts.RecipeLabDir
	if existing := os.Getenv("PYTHONPATH"); existing != "" {
		joined += string(os.PathListSeparator) + existing
	}
	out := make([]string, 0, len(env)+1)
	for _, kv := range env {
		if !strings.HasPrefix(kv, "PYTHONPATH=") {
			out = append(out, kv)
		}
	}
	return append(out, "PYTHONPATH="+joined)
}

func (h *RSIHandler) exec(ctx context.Context, args []string) ([]byte, []byte, error) {
	args = append([]string{"-m", rsiEngineModule}, args...)
	if h.opts.CommandRunner != nil {
		return h.opts.CommandRunner(ctx, h.opts.PythonBin, args, h.env())
	}
	// #nosec G204 -- the interpreter is configured at startup and the module and flags are fixed.
	cmd := exec.CommandContext(ctx, h.opts.PythonBin, args...) //nolint:gosec
	cmd.Env = h.env()
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	return stdout.Bytes(), stderr.Bytes(), err
}

var rsiMissingModule = regexp.MustCompile(`No module named '([^']+)'`)

// rsiMessage is an error whose text the page shows as it is.
type rsiMessage string

func (m rsiMessage) Error() string { return string(m) }

func rsiMessagef(format string, args ...any) error { return rsiMessage(fmt.Sprintf(format, args...)) }

// rsiEngineMessage explains an engine failure in one sentence, without the
// traceback.
func rsiEngineMessage(stderr []byte, err error) string {
	if match := rsiMissingModule.FindSubmatch(stderr); match != nil {
		module := string(match[1])
		if strings.HasPrefix(module, "recipe_lab") {
			return "This Dashboard doesn't include the Self-Evolution engine (recipe-lab). Install it into the Dashboard's Python with pip install \"recipe-lab[rsi-live]\", or use a Dashboard image that includes it."
		}
		return fmt.Sprintf("The Self-Evolution engine needs the Python package %s, which the Dashboard's Python doesn't have. Install it with pip install \"recipe-lab[rsi-live]\".", strings.Split(module, ".")[0])
	}
	switch {
	case errors.Is(err, exec.ErrNotFound):
		return "The Dashboard can't find the Python it runs the Self-Evolution engine with. Set DASHBOARD_RSI_PYTHON to a Python that has recipe-lab."
	case errors.Is(err, context.DeadlineExceeded):
		return "The Self-Evolution engine took longer than three minutes and was stopped."
	}
	lines := strings.Split(strings.TrimSpace(string(stderr)), "\n")
	for index := len(lines) - 1; index >= 0; index-- {
		line := strings.TrimSpace(lines[index])
		if line != "" && !strings.HasPrefix(line, "{") {
			if len(line) > 240 {
				line = line[:240] + "…"
			}
			return "The Self-Evolution engine stopped with an error: " + line
		}
	}
	return "The Self-Evolution engine stopped with an error."
}

// engineStatus checks the engine once, and again after rsiCheckRetry while it
// isn't ready.
func (h *RSIHandler) engineStatus(ctx context.Context) RSIEngine {
	h.engineCheck.Lock()
	defer h.engineCheck.Unlock()
	if h.engine != nil && (h.engine.Ready || time.Since(h.engineAt) < rsiCheckRetry) {
		return *h.engine
	}
	ctx, cancel := context.WithTimeout(ctx, rsiCheckTimeout)
	defer cancel()
	stdout, stderr, err := h.exec(ctx, []string{"check"})
	var check struct {
		OK bool `json:"ok"`
	}
	engine := RSIEngine{Ready: err == nil && json.Unmarshal(bytes.TrimSpace(stdout), &check) == nil && check.OK}
	if !engine.Ready {
		engine.Message = rsiEngineMessage(stderr, err)
	}
	h.engine, h.engineAt = &engine, time.Now()
	return engine
}

// rsiConfigRecipes is the part of the configuration a run reads: the
// entrypoints and the recipes, nothing that names a key or a host.
type rsiConfigRecipes struct {
	Entrypoints []map[string]any `yaml:"entrypoints,omitempty"`
	Recipes     []map[string]any `yaml:"recipes,omitempty"`
}

func readRSIRecipes(configPath string) (rsiConfigRecipes, error) {
	var recipes rsiConfigRecipes
	data, err := readPersistedDashboardConfig(configPath)
	if err != nil {
		return recipes, err
	}
	return recipes, yaml.Unmarshal(data, &recipes)
}

func (r rsiConfigRecipes) active() *RSIRecipe {
	name := ""
	for _, entry := range r.Entrypoints {
		if isDefault, _ := entry["default"].(bool); isDefault {
			name, _ = entry["recipe"].(string)
		}
	}
	if name == "" && len(r.Recipes) == 1 {
		name, _ = r.Recipes[0]["name"].(string)
	}
	for _, recipe := range r.Recipes {
		if recipe["name"] == name {
			decisions, _ := recipe["decisions"].([]any)
			return &RSIRecipe{Name: name, Title: rsiTitle(name), Decisions: len(decisions)}
		}
	}
	return nil
}

func rsiTitle(name string) string {
	words := strings.FieldsFunc(name, func(r rune) bool { return r == '-' || r == '_' })
	for index, word := range words {
		if word != "" {
			words[index] = strings.ToUpper(word[:1]) + word[1:]
		}
	}
	return strings.Join(words, " ")
}

// StatusHandler handles GET /api/rsi/status.
func (h *RSIHandler) StatusHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeRSIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "Use GET.")
		return
	}
	state := h.readState()
	h.mu.Lock()
	run := h.run
	h.mu.Unlock()
	response := RSIStatusResponse{
		Engine:   h.engineStatus(r.Context()),
		Run:      run,
		Proposal: state.Proposal,
		History:  state.History,
		Goals:    rsiGoals,
		Readonly: h.opts.Readonly,
	}
	if recipes, err := readRSIRecipes(h.opts.ConfigPath); err == nil {
		response.Recipe = recipes.active()
	}
	writeRSIJSON(w, http.StatusOK, response)
}

// RunHandler handles POST /api/rsi/run: it starts one run in the background.
func (h *RSIHandler) RunHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeRSIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "Use POST.")
		return
	}
	if h.opts.Readonly {
		writeRSIError(w, http.StatusForbidden, "readonly_mode", "Dashboard is in read-only mode.")
		return
	}
	var request RSIRunRequest
	if r.ContentLength != 0 {
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, rsiBodyLimit)).Decode(&request); err != nil && !errors.Is(err, io.EOF) {
			writeRSIError(w, http.StatusBadRequest, "invalid_request", "Send the goal and the graded answers a decision needs.")
			return
		}
	}
	if request.Goal == "" {
		request.Goal = rsiDefaultGoal
	}
	if !rsiKnownGoal(request.Goal) {
		writeRSIError(w, http.StatusBadRequest, "invalid_goal", "Choose Balanced, Quality first or Cost saver.")
		return
	}
	if request.MinAnswers == 0 {
		request.MinAnswers = rsiDefaultMinAnswers
	}
	if request.MinAnswers < 1 || request.MinAnswers > rsiMaxMinAnswers {
		writeRSIError(w, http.StatusBadRequest, "invalid_min_answers", "A decision needs between 1 and 1000 graded answers to move.")
		return
	}
	if engine := h.engineStatus(r.Context()); !engine.Ready {
		writeRSIError(w, http.StatusServiceUnavailable, "engine_unavailable", engine.Message)
		return
	}
	h.mu.Lock()
	if h.run.State == rsiRunRunning {
		run := h.run
		h.mu.Unlock()
		writeRSIJSON(w, http.StatusConflict, map[string]any{"error": "run_in_progress", "message": "A run is already in progress.", "run": run})
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), rsiRunTimeout)
	h.cancel = cancel
	h.run = RSIRun{State: rsiRunRunning, Phase: "reading_replay", Goal: request.Goal, StartedAt: time.Now().UTC().Format(time.RFC3339)}
	run := h.run
	h.mu.Unlock()
	go h.runOnce(ctx, cancel, request)
	writeRSIJSON(w, http.StatusAccepted, map[string]any{"run": run})
}

func rsiKnownGoal(goal string) bool {
	for _, known := range rsiGoals {
		if known.ID == goal {
			return true
		}
	}
	return false
}

func (h *RSIHandler) phase(phase string, records int) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.run.Phase = phase
	if records > 0 {
		h.run.Records = records
	}
}

func (h *RSIHandler) finish(state, message string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.run.State, h.run.Error = state, message
	h.run.Phase = ""
	h.run.FinishedAt = time.Now().UTC().Format(time.RFC3339)
	h.cancel = nil
}

func (h *RSIHandler) runOnce(ctx context.Context, cancel context.CancelFunc, request RSIRunRequest) {
	defer cancel()
	fail := func(message string) {
		h.finish(rsiRunFailed, message)
		h.record(RSIHistoryEntry{At: time.Now().UTC().Format(time.RFC3339), Event: "failed", Goal: request.Goal, Summary: message}, nil)
	}
	runDir, err := os.MkdirTemp(h.workdir(), "run-")
	if err != nil {
		fail("The Dashboard can't write the run's working files.")
		return
	}
	defer func() { _ = os.RemoveAll(runDir) }()
	records, err := h.fetchReplay(ctx)
	if err != nil {
		fail(err.Error())
		return
	}
	h.phase("weighing", len(records))
	replayPath := filepath.Join(runDir, "replay.jsonl")
	configPath := filepath.Join(runDir, "recipes.yaml")
	if err = writeRSIReplay(replayPath, records); err == nil {
		err = h.writeRecipes(configPath)
	}
	if err != nil {
		fail("The Dashboard can't read the configuration's recipes.")
		return
	}
	stdout, stderr, err := h.exec(ctx, []string{
		"propose", "--config", configPath, "--records", replayPath,
		"--goal", request.Goal, "--min-answers", strconv.Itoa(request.MinAnswers),
	})
	if err != nil {
		fail(rsiEngineMessage(stderr, err))
		return
	}
	var result rsiResult
	trimmed := bytes.TrimSpace(stdout)
	if json.Unmarshal(trimmed, &result) != nil || result.Status == "" {
		fail("The Self-Evolution engine returned no proposal.")
		return
	}
	h.phase("validating", 0)
	proposal := &RSIProposal{ID: rsiID(), CreatedAt: time.Now().UTC().Format(time.RFC3339), Goal: request.Goal, Result: json.RawMessage(trimmed)}
	if result.Status == rsiProposed {
		if _, invalid := h.applyChanges(result.Changes); invalid != nil {
			proposal.Invalid = invalid.Error()
		}
	}
	h.record(RSIHistoryEntry{
		At: proposal.CreatedAt, Event: result.Status, Goal: request.Goal, Summary: result.Summary,
		Changes: len(result.Changes), ProposalID: proposal.ID,
	}, proposal)
	h.finish(rsiRunDone, "")
}

func (h *RSIHandler) workdir() string {
	if err := os.MkdirAll(h.opts.Workdir, 0o700); err != nil {
		log.Printf("Self-Evolution: %v", err)
	}
	return h.opts.Workdir
}

func rsiID() string {
	raw := make([]byte, 6)
	_, _ = rand.Read(raw)
	return "rsi-" + hex.EncodeToString(raw)
}

// fetchReplay reads Router Replay's records through the management API,
// keeping only what a run weighs: never a request's content.
func (h *RSIHandler) fetchReplay(ctx context.Context) ([]map[string]any, error) {
	base := strings.TrimRight(h.opts.RouterAPIURL, "/")
	if base == "" {
		return nil, rsiMessage("The Dashboard has no Router management address, so it can't read Router Replay.")
	}
	var records []map[string]any
	for offset := 0; len(records) < rsiReplayMaxRecords; {
		query := url.Values{"limit": {strconv.Itoa(rsiReplayPage)}, "offset": {strconv.Itoa(offset)}}
		response, err := routerManagementGET(ctx, base+routerReplayListPath+"?"+query.Encode(), rsiReplayTimeout, h.opts.Credentials)
		if err != nil {
			return nil, rsiMessage("The Dashboard can't reach the Router to read Router Replay. Check that the Router is running.")
		}
		var page struct {
			Data       []map[string]any `json:"data"`
			HasMore    bool             `json:"has_more"`
			NextOffset int              `json:"next_offset"`
		}
		decodeErr := json.NewDecoder(io.LimitReader(response.Body, 64<<20)).Decode(&page)
		_ = response.Body.Close()
		if response.StatusCode != http.StatusOK || decodeErr != nil {
			return nil, rsiMessagef("The Router didn't list Router Replay (HTTP %d). Check that Router Replay is on.", response.StatusCode)
		}
		for _, record := range page.Data {
			records = append(records, rsiReplayFields(record))
		}
		if !page.HasMore || len(page.Data) == 0 {
			break
		}
		offset = max(page.NextOffset, offset+len(page.Data))
	}
	return records, nil
}

func rsiReplayFields(record map[string]any) map[string]any {
	kept := map[string]any{}
	for _, field := range []string{"id", "timestamp", "recipe", "decision", "selected_model", "outcomes"} {
		if value, ok := record[field]; ok {
			kept[field] = value
		}
	}
	if _, ok := kept["decision"]; !ok {
		if diagnostics, _ := record["route_diagnostics"].(map[string]any); diagnostics != nil {
			kept["decision"] = diagnostics["decision"]
		}
	}
	return kept
}

func writeRSIReplay(path string, records []map[string]any) error {
	file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(file)
	for _, record := range records {
		if err = encoder.Encode(record); err != nil {
			_ = file.Close()
			return err
		}
	}
	return file.Close()
}

func (h *RSIHandler) writeRecipes(path string) error {
	recipes, err := readRSIRecipes(h.opts.ConfigPath)
	if err != nil {
		return err
	}
	data, err := yaml.Marshal(recipes)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o600)
}

type rsiChange struct {
	Decision string           `json:"decision"`
	From     []map[string]any `json:"from"`
	To       []map[string]any `json:"to"`
	// NoReadingStart moves the recipe's no_reading start with the decision
	// it starts unread instructions on.
	NoReadingStart *struct {
		From map[string]any `json:"from"`
		To   map[string]any `json:"to"`
	} `json:"no_reading_start,omitempty"`
}

type rsiResult struct {
	Status  string `json:"status"`
	Summary string `json:"summary"`
	Recipe  struct {
		Name string `json:"name"`
	} `json:"recipe"`
	Changes []rsiChange `json:"changes"`
}

var errRSIRecipeChanged error = rsiMessage("The recipe changed since this proposal was made. Run Self-Evolution again.")

// applyChanges is the persisted configuration with each change's decision
// starting on its new rung, once the Router's validator accepts it. A
// decision that no longer starts where the proposal found it refuses the
// whole proposal.
func (h *RSIHandler) applyChanges(changes []rsiChange) ([]byte, error) {
	data, err := readPersistedDashboardConfig(h.opts.ConfigPath)
	if err != nil {
		return nil, rsiMessage("The configuration can't be read.")
	}
	recipes, err := readRSIRecipes(h.opts.ConfigPath)
	if err != nil {
		return nil, rsiMessage("The configuration can't be read.")
	}
	active := recipes.active()
	if active == nil {
		return nil, errRSIRecipeChanged
	}
	var document yaml.Node
	if err = yaml.Unmarshal(data, &document); err != nil || len(document.Content) == 0 {
		return nil, rsiMessage("The configuration can't be read.")
	}
	for _, change := range changes {
		refs := rsiDecisionRefs(document.Content[0], active.Name, change.Decision)
		if refs == nil {
			return nil, errRSIRecipeChanged
		}
		var current []map[string]any
		if refs.Decode(&current) != nil || !rsiSameRefs(current, change.From) {
			return nil, errRSIRecipeChanged
		}
		var replacement yaml.Node
		if err = replacement.Encode(change.To); err != nil {
			return nil, err
		}
		*refs = replacement
		if change.NoReadingStart != nil {
			if err = rsiMoveNoReadingStart(document.Content[0], active.Name, change.NoReadingStart.From, change.NoReadingStart.To); err != nil {
				return nil, err
			}
		}
	}
	updated, err := yaml.Marshal(&document)
	if err != nil {
		return nil, err
	}
	if _, err = routerconfig.ParseYAMLBytes(updated); err != nil {
		return nil, rsiMessagef("The Router would refuse this change: %v", err)
	}
	return updated, nil
}

// rsiSameRefs compares model refs as JSON values, so 1 and 1.0 agree.
func rsiSameRefs(left, right []map[string]any) bool {
	normalize := func(refs []map[string]any) any {
		data, _ := json.Marshal(refs)
		var value any
		_ = json.Unmarshal(data, &value)
		return value
	}
	return reflect.DeepEqual(normalize(left), normalize(right))
}

// rsiMoveNoReadingStart points a recipe's no_reading start at to, when it
// still names from.
func rsiMoveNoReadingStart(root *yaml.Node, recipe string, from, to map[string]any) error {
	start := rsiRecipeNode(root, recipe)
	if start != nil {
		start = mappingValueNode(start, "no_reading")
	}
	if start != nil {
		start = mappingValueNode(start, "start")
	}
	var current map[string]any
	if start == nil || start.Decode(&current) != nil || !rsiSameRefs([]map[string]any{current}, []map[string]any{from}) {
		return errRSIRecipeChanged
	}
	var replacement yaml.Node
	if err := replacement.Encode(to); err != nil {
		return err
	}
	*start = replacement
	return nil
}

// rsiRecipeNode is the mapping of a recipe in the configuration.
func rsiRecipeNode(root *yaml.Node, recipe string) *yaml.Node {
	recipes := mappingValueNode(root, "recipes")
	if recipes == nil || recipes.Kind != yaml.SequenceNode {
		return nil
	}
	for _, item := range recipes.Content {
		if name := mappingValueNode(item, "name"); name != nil && name.Value == recipe {
			return item
		}
	}
	return nil
}

// rsiDecisionRefs is the modelRefs node of a decision of a recipe.
func rsiDecisionRefs(root *yaml.Node, recipe, decision string) *yaml.Node {
	decisions := rsiRecipeNode(root, recipe)
	if decisions != nil {
		decisions = mappingValueNode(decisions, "decisions")
	}
	if decisions == nil || decisions.Kind != yaml.SequenceNode {
		return nil
	}
	for _, entry := range decisions.Content {
		if name := mappingValueNode(entry, "name"); name != nil && name.Value == decision {
			return mappingValueNode(entry, "modelRefs")
		}
	}
	return nil
}

func (h *RSIHandler) decide(w http.ResponseWriter, r *http.Request) (RSIDecisionRequest, *RSIProposal, rsiResult, bool) {
	var request RSIDecisionRequest
	var result rsiResult
	if r.Method != http.MethodPost {
		writeRSIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "Use POST.")
		return request, nil, result, false
	}
	if h.opts.Readonly {
		writeRSIError(w, http.StatusForbidden, "readonly_mode", "Dashboard is in read-only mode.")
		return request, nil, result, false
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, rsiBodyLimit)).Decode(&request); err != nil || request.ID == "" {
		writeRSIError(w, http.StatusBadRequest, "invalid_request", "Name the proposal.")
		return request, nil, result, false
	}
	state := h.readState()
	proposal := state.Proposal
	if proposal == nil || proposal.ID != request.ID {
		writeRSIError(w, http.StatusNotFound, "proposal_not_found", "This proposal is no longer the latest. Run Self-Evolution again.")
		return request, nil, result, false
	}
	if proposal.Decided != "" {
		writeRSIError(w, http.StatusConflict, "proposal_decided", fmt.Sprintf("This proposal was already %s.", proposal.Decided))
		return request, nil, result, false
	}
	if json.Unmarshal(proposal.Result, &result) != nil || result.Status != rsiProposed {
		writeRSIError(w, http.StatusConflict, "nothing_to_decide", "This run proposed no change.")
		return request, nil, result, false
	}
	return request, proposal, result, true
}

func (h *RSIHandler) markDecided(proposal *RSIProposal, decision string, result rsiResult) {
	state := h.readState()
	if state.Proposal != nil && state.Proposal.ID == proposal.ID {
		state.Proposal.Decided, state.Proposal.DecidedAt = decision, time.Now().UTC().Format(time.RFC3339)
	}
	state.History = append([]RSIHistoryEntry{{
		At: time.Now().UTC().Format(time.RFC3339), Event: decision, Goal: proposal.Goal,
		Summary: result.Summary, Changes: len(result.Changes), ProposalID: proposal.ID,
	}}, state.History...)
	if err := h.writeState(state); err != nil {
		log.Printf("Self-Evolution: could not save its history: %v", err)
	}
}

// AcceptHandler handles POST /api/rsi/accept: it applies the proposal through
// the Router's validator, as any save is applied.
func (h *RSIHandler) AcceptHandler(w http.ResponseWriter, r *http.Request) {
	_, proposal, result, ok := h.decide(w, r)
	if !ok {
		return
	}
	release, lockErr := beginOrdinaryRuntimeConfigMutation(h.opts.ConfigDir)
	if lockErr != nil {
		writeRuntimeConfigMutationError(w, lockErr)
		return
	}
	defer release()
	existingData, err := readPersistedDashboardConfig(h.opts.ConfigPath)
	if err != nil {
		writeRSIError(w, http.StatusInternalServerError, "config_unreadable", "The configuration can't be read.")
		return
	}
	updated, err := h.applyChanges(result.Changes)
	if err != nil {
		status := http.StatusBadRequest
		if errors.Is(err, errRSIRecipeChanged) {
			status = http.StatusConflict
		}
		writeRSIError(w, status, "proposal_refused", err.Error())
		return
	}
	parsed, err := routerconfig.ParseYAMLBytes(updated)
	if err != nil {
		writeRSIError(w, http.StatusBadRequest, "proposal_refused", fmt.Sprintf("The Router would refuse this change: %v", err))
		return
	}
	warnings := savedConfigWarnings(existingData, parsed)
	if auth.RejectRevokedMutation(w, r) {
		return
	}
	_, keptKeys, err := persistConfig(h.opts.ConfigPath, updated)
	if err != nil {
		writeConfigPersistenceError(w, err)
		return
	}
	warnings = append(warnings, keptKeys...)
	if rejectRevokedConfigAndRestore(w, r, h.opts.ConfigPath, h.opts.ConfigDir, existingData) {
		return
	}
	pending, applyErr := applyWrittenConfig(h.opts.ConfigPath, h.opts.ConfigDir, existingData, true)
	if applyErr != nil {
		http.Error(w, formatRuntimeApplyError("Failed to apply config to runtime", applyErr), http.StatusInternalServerError)
		return
	}
	if rejectRevokedConfigAndRestore(w, r, h.opts.ConfigPath, h.opts.ConfigDir, existingData) {
		return
	}
	h.markDecided(proposal, rsiAccepted, result)
	switch {
	case configActivationDeferred():
		writeDeferredConfigResponse(w, warnings)
	case pending.status != "":
		writePendingResponse(w, "", pending, warnings)
	default:
		writeConfigSavedResponse(w, warnings)
	}
}

// RejectHandler handles POST /api/rsi/reject.
func (h *RSIHandler) RejectHandler(w http.ResponseWriter, r *http.Request) {
	_, proposal, result, ok := h.decide(w, r)
	if !ok {
		return
	}
	h.markDecided(proposal, rsiRejected, result)
	writeRSIJSON(w, http.StatusOK, map[string]string{"status": rsiRejected})
}
