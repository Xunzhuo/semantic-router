package handlers

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

const rsiTraceback = `Traceback (most recent call last):
  File "/usr/lib/python3.11/runpy.py", line 198, in _run_module_as_main
  File "/app/recipe_lab/rsi/live/records_universe.py", line 19, in <module>
    import numpy as np
ModuleNotFoundError: No module named 'numpy'`

// rsiEngine fakes the engine: check answers ok, and propose answers proposal
// after handing its records file to inspect.
type rsiEngine struct {
	proposal string
	records  []map[string]any
	args     []string
}

func (e *rsiEngine) run(_ context.Context, _ string, args []string, _ []string) ([]byte, []byte, error) {
	if slices.Contains(args, "check") {
		return []byte(`{"ok": true}`), nil, nil
	}
	e.args = args
	index := slices.Index(args, "--records")
	data, err := os.ReadFile(args[index+1])
	if err != nil {
		return nil, nil, err
	}
	for _, line := range bytes.Split(bytes.TrimSpace(data), []byte("\n")) {
		var record map[string]any
		if json.Unmarshal(line, &record) == nil {
			e.records = append(e.records, record)
		}
	}
	return []byte(e.proposal), []byte(`{"phase": "done"}`), nil
}

func rsiReplayServer(t *testing.T, records []map[string]any) string {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != routerReplayListPath {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": records, "has_more": false})
	}))
	t.Cleanup(server.Close)
	return server.URL
}

func rsiStatus(t *testing.T, h *RSIHandler) RSIStatusResponse {
	t.Helper()
	response := httptest.NewRecorder()
	h.StatusHandler(response, httptest.NewRequest(http.MethodGet, "/api/rsi/status", nil))
	var status RSIStatusResponse
	if err := json.Unmarshal(response.Body.Bytes(), &status); err != nil || response.Code != http.StatusOK {
		t.Fatalf("status = %d: %s", response.Code, response.Body.String())
	}
	return status
}

func rsiPost(h http.HandlerFunc, body string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(body))
	request = request.WithContext(requestAs("/", "config.read", "config.write", "config.deploy").Context())
	response := httptest.NewRecorder()
	h(response, request)
	return response
}

func waitRSIRun(t *testing.T, h *RSIHandler) RSIStatusResponse {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if status := rsiStatus(t, h); status.Run.State != rsiRunRunning {
			return status
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("the run did not finish")
	return RSIStatusResponse{}
}

const rsiProposalJSON = `{"status": "proposed", "summary": "1 change proposed: default-business up.",
 "recipe": {"name": "default"}, "changes": [{"decision": "default-business", "move": "up",
 "from": [{"model": "test-model", "use_reasoning": false}], "to": [{"model": "test-model", "use_reasoning": true}]}]}`

func newRSITestHandler(t *testing.T, engine *rsiEngine, routerURL string) (*RSIHandler, string) {
	t.Helper()
	dir := t.TempDir()
	configPath := createValidTestConfig(t, dir)
	previous := propagateConfig
	propagateConfig = func(string, string) error { return nil }
	t.Cleanup(func() { propagateConfig = previous })
	h := NewRSIHandler(RSIOptions{
		Workdir: filepath.Join(dir, "rsi"), ConfigPath: configPath, ConfigDir: dir,
		RouterAPIURL: routerURL, PythonBin: "python3", CommandRunner: engine.run,
	})
	t.Cleanup(func() { _ = h.Close() })
	return h, configPath
}

func TestRSIExplainsAMissingDependencyInOneSentence(t *testing.T) {
	for module, want := range map[string]string{"numpy": "Python package numpy", "recipe_lab": "doesn't include the Self-Evolution engine (recipe-lab)"} {
		t.Run(module, func(t *testing.T) {
			stderr := strings.ReplaceAll(rsiTraceback, "'numpy'", "'"+module+"'")
			h := NewRSIHandler(RSIOptions{
				Workdir: t.TempDir(), PythonBin: "python3",
				CommandRunner: func(context.Context, string, []string, []string) ([]byte, []byte, error) {
					return nil, []byte(stderr), errors.New("exit status 1")
				},
			})
			engine := rsiStatus(t, h).Engine
			if engine.Ready || !strings.Contains(engine.Message, want) || !strings.Contains(engine.Message, "pip install") ||
				strings.Contains(engine.Message, "Traceback") || strings.Contains(engine.Message, "\n") {
				t.Fatalf("engine = %+v", engine)
			}
			run := rsiPost(h.RunHandler, `{"goal": "balanced"}`)
			if run.Code != http.StatusServiceUnavailable || !strings.Contains(run.Body.String(), "engine_unavailable") {
				t.Fatalf("run = %d: %s", run.Code, run.Body.String())
			}
		})
	}
}

func TestRSIRunProposesAndAcceptAppliesTheValidatedChange(t *testing.T) {
	engine := &rsiEngine{proposal: rsiProposalJSON}
	routerURL := rsiReplayServer(t, []map[string]any{{
		"id":                "r1",
		"recipe":            "default",
		"decision":          "default-business",
		"selected_model":    "test-model",
		"outcomes":          []any{map[string]any{"target": "model", "verdict": "underpowered"}},
		"request_body":      "a user's words",
		"route_diagnostics": map[string]any{"decision": "default-business"},
	}})
	h, configPath := newRSITestHandler(t, engine, routerURL)
	status := rsiStatus(t, h)
	if !status.Engine.Ready || status.Recipe == nil || status.Recipe.Name != "default" || len(status.Goals) != 3 {
		t.Fatalf("status = %+v", status)
	}
	if body, _ := json.Marshal(status); strings.Contains(string(body), filepath.Dir(configPath)) {
		t.Fatal("the status names a path")
	}
	if run := rsiPost(h.RunHandler, `{"goal": "quality_first", "min_answers": 12}`); run.Code != http.StatusAccepted {
		t.Fatalf("run = %d: %s", run.Code, run.Body.String())
	}
	status = waitRSIRun(t, h)
	if status.Run.State != rsiRunDone || status.Run.Records != 1 || status.Proposal == nil || status.Proposal.Invalid != "" {
		t.Fatalf("after the run: %+v", status)
	}
	if len(engine.records) != 1 || engine.records[0]["request_body"] != nil || engine.records[0]["decision"] != "default-business" {
		t.Fatalf("the engine got %+v", engine.records)
	}
	if !slices.Contains(engine.args, "quality_first") || !slices.Contains(engine.args, "12") {
		t.Fatalf("the engine was asked %v", engine.args)
	}
	accept := rsiPost(h.AcceptHandler, `{"id": "`+status.Proposal.ID+`"}`)
	if accept.Code != http.StatusOK {
		t.Fatalf("accept = %d: %s", accept.Code, accept.Body.String())
	}
	data, err := os.ReadFile(configPath)
	if err != nil || !strings.Contains(string(data), "use_reasoning: true") {
		t.Fatalf("the change is not in the configuration:\n%s", data)
	}
	status = rsiStatus(t, h)
	if status.Proposal.Decided != rsiAccepted || status.History[0].Event != rsiAccepted || status.History[1].Event != rsiProposed {
		t.Fatalf("history = %+v", status.History)
	}
	if again := rsiPost(h.AcceptHandler, `{"id": "`+status.Proposal.ID+`"}`); again.Code != http.StatusConflict {
		t.Fatalf("a second accept = %d", again.Code)
	}
}

func TestRSIAcceptRefusesARecipeThatChangedSince(t *testing.T) {
	engine := &rsiEngine{proposal: strings.ReplaceAll(rsiProposalJSON, `"use_reasoning": false}], "to"`, `"use_reasoning": true}], "to"`)}
	h, configPath := newRSITestHandler(t, engine, rsiReplayServer(t, nil))
	before, _ := os.ReadFile(configPath)
	rsiPost(h.RunHandler, `{}`)
	status := waitRSIRun(t, h)
	if status.Proposal == nil || !strings.Contains(status.Proposal.Invalid, "changed since") {
		t.Fatalf("proposal = %+v", status.Proposal)
	}
	accept := rsiPost(h.AcceptHandler, `{"id": "`+status.Proposal.ID+`"}`)
	if accept.Code != http.StatusConflict || !strings.Contains(accept.Body.String(), "Run Self-Evolution again") {
		t.Fatalf("accept = %d: %s", accept.Code, accept.Body.String())
	}
	if after, _ := os.ReadFile(configPath); !bytes.Equal(before, after) {
		t.Fatal("a refused proposal changed the configuration")
	}
}

func TestRSIRejectIsRecorded(t *testing.T) {
	h, configPath := newRSITestHandler(t, &rsiEngine{proposal: rsiProposalJSON}, rsiReplayServer(t, nil))
	before, _ := os.ReadFile(configPath)
	rsiPost(h.RunHandler, `{}`)
	status := waitRSIRun(t, h)
	if reject := rsiPost(h.RejectHandler, `{"id": "`+status.Proposal.ID+`"}`); reject.Code != http.StatusOK {
		t.Fatalf("reject = %d: %s", reject.Code, reject.Body.String())
	}
	if after, _ := os.ReadFile(configPath); !bytes.Equal(before, after) {
		t.Fatal("a rejected proposal changed the configuration")
	}
	if status = rsiStatus(t, h); status.Proposal.Decided != rsiRejected || status.History[0].Event != rsiRejected {
		t.Fatalf("status = %+v", status)
	}
}

func TestRSIRunWithoutARouterFailsInPlainWords(t *testing.T) {
	h, _ := newRSITestHandler(t, &rsiEngine{proposal: rsiProposalJSON}, "http://127.0.0.1:1")
	rsiPost(h.RunHandler, `{}`)
	status := waitRSIRun(t, h)
	if status.Run.State != rsiRunFailed || !strings.Contains(status.Run.Error, "can't reach the Router") {
		t.Fatalf("run = %+v", status.Run)
	}
	if status.History[0].Event != "failed" {
		t.Fatalf("history = %+v", status.History)
	}
}

func TestRSIRefusesBadRunsAndReadonly(t *testing.T) {
	h, _ := newRSITestHandler(t, &rsiEngine{proposal: rsiProposalJSON}, rsiReplayServer(t, nil))
	if bad := rsiPost(h.RunHandler, `{"goal": "fastest"}`); bad.Code != http.StatusBadRequest {
		t.Fatalf("unknown goal = %d", bad.Code)
	}
	if bad := rsiPost(h.RunHandler, `{"min_answers": 5000}`); bad.Code != http.StatusBadRequest {
		t.Fatalf("too many answers = %d", bad.Code)
	}
	readonly := NewRSIHandler(RSIOptions{Workdir: t.TempDir(), Readonly: true, CommandRunner: (&rsiEngine{}).run})
	if denied := rsiPost(readonly.RunHandler, `{}`); denied.Code != http.StatusForbidden {
		t.Fatalf("read-only run = %d", denied.Code)
	}
}

func TestRSIMovesTheNoReadingStartWithItsDecision(t *testing.T) {
	for name, tc := range map[string]struct {
		from    string
		invalid bool
	}{
		"names the decision's model": {from: "test-model"},
		"changed since":              {from: "another-model", invalid: true},
	} {
		t.Run(name, func(t *testing.T) {
			proposal := strings.Replace(rsiProposalJSON, `"to": [{"model": "test-model", "use_reasoning": true}]}`,
				`"to": [{"model": "test-model", "use_reasoning": true}], "no_reading_start": {"from": {"decision": "default-business", "model": "`+tc.from+`"}, "to": {"decision": "default-business", "model": "test-model"}}}`, 1)
			h, configPath := newRSITestHandler(t, &rsiEngine{proposal: proposal}, rsiReplayServer(t, nil))
			data, _ := os.ReadFile(configPath)
			held := strings.Replace(string(data), "  - name: default\n    signals:",
				"  - name: default\n    no_reading:\n      action: hold\n      start:\n        decision: default-business\n        model: test-model\n    signals:", 1)
			if err := os.WriteFile(configPath, []byte(held), 0o644); err != nil {
				t.Fatal(err)
			}
			rsiPost(h.RunHandler, `{}`)
			status := waitRSIRun(t, h)
			if got := status.Proposal.Invalid != ""; got != tc.invalid {
				t.Fatalf("invalid = %q", status.Proposal.Invalid)
			}
			if tc.invalid {
				return
			}
			if accept := rsiPost(h.AcceptHandler, `{"id": "`+status.Proposal.ID+`"}`); accept.Code != http.StatusOK {
				t.Fatalf("accept = %d: %s", accept.Code, accept.Body.String())
			}
			after, _ := os.ReadFile(configPath)
			if !strings.Contains(string(after), "use_reasoning: true") || !strings.Contains(string(after), "decision: default-business") {
				t.Fatalf("configuration after accept:\n%s", after)
			}
		})
	}
}
