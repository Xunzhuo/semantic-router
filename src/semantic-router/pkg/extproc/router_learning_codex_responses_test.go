package extproc

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// codexSessionID is the session and root thread of the captured Codex CLI
// 0.156.1 requests.
const codexSessionID = "00000000-0000-4000-8000-000000000004"

// codexLadderConfig is ladderConfig with protection as an agent gateway runs
// it: scope conversation, tool turns held, and Codex's session-id header
// among the session headers.
func codexLadderConfig() string {
	return strings.Replace(ladderConfig("{enabled: true, scope: conversation, hold_decision_on_tool_turns: true}"),
		"global:\n  router:\n",
		"global:\n  router:\n    headers: {session_id_headers: [x-session-id, x-claude-code-session-id, session-id]}\n", 1)
}

// codexSession is a Codex CLI session through /v1/responses: the captured
// requests of its first instruction and tool turn, then the items Codex adds
// on later turns. Every request carries the whole conversation, store: false
// and no previous_response_id, as Codex sends it.
type codexSession struct {
	t       *testing.T
	router  *OpenAIRouter
	turns   []map[string]any
	body    map[string]any
	headers map[string]string
}

func newCodexSession(t *testing.T, router *OpenAIRouter) *codexSession {
	t.Helper()
	var turns []map[string]any
	readCodexCapture(t, "../protocolcodec/testdata/clients/codex-cli-0.156.1-tool-loop.json", &turns)
	return &codexSession{
		t: t, router: router, turns: turns, body: turns[0],
		headers: map[string]string{"session-id": codexSessionID, "thread-id": codexSessionID},
	}
}

func readCodexCapture(t *testing.T, path string, into any) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, into); err != nil {
		t.Fatal(err)
	}
}

// capturedToolTurn moves the session to the captured request of its first
// tool turn.
func (s *codexSession) capturedToolTurn() { s.body = s.turns[1] }

// compaction routes the call Codex compacts the session with, a tool-less
// request whose last user message is its checkpoint prompt, beside the
// session's own requests.
func (s *codexSession) compaction() agentTurn {
	s.t.Helper()
	main := s.body
	side := make(map[string]any, len(main))
	for key, value := range main {
		side[key] = value
	}
	input := append([]any(nil), main["input"].([]any)...)
	side["input"] = append(input, codexMessage("user", codexCompactionPrompt+" Create a handoff summary for another LLM that will resume the task."))
	side["tools"] = []any{}
	s.body = side
	defer func() { s.body = main }()
	return s.route()
}

func (s *codexSession) add(items ...map[string]any) {
	input, _ := s.body["input"].([]any)
	for _, item := range items {
		input = append(input, item)
	}
	s.body["input"] = input
}

// route sends the session's current request through ingress and decision
// evaluation as live routing does, then commits its session decision.
func (s *codexSession) route() agentTurn {
	s.t.Helper()
	raw, err := json.Marshal(s.body)
	if err != nil {
		s.t.Fatal(err)
	}
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIResponsesV1,
		RequestID:    "request_codex_session",
		TraceContext: context.Background(),
		Headers:      map[string]string{},
	}
	for name, value := range s.headers {
		ctx.Headers[name] = value
	}
	ctx.sessionIDHeaders = s.router.Config.Headers.SessionIDHeaderNames()
	request, immediate := s.router.prepareProtocolRequest(raw, ctx)
	if immediate != nil || request == nil {
		s.t.Fatalf("rejected at ingress: %+v", ctx.ImmediateProtocolError)
	}
	decision, _, _, model, err := s.router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(request), ctx)
	if err != nil {
		s.t.Fatalf("performDecisionEvaluation() error = %v", err)
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		s.t.Fatal(err)
	}
	return agentTurn{decision: decision, model: model, ctx: ctx}
}

func codexMessage(role, text string) map[string]any {
	kind := "input_text"
	if role == "assistant" {
		kind = "output_text"
	}
	return map[string]any{"type": "message", "role": role, "content": []map[string]any{{"type": kind, "text": text}}}
}

func codexReasoning(id string) map[string]any {
	return map[string]any{"type": "reasoning", "id": id, "summary": []any{}, "encrypted_content": "gAAAAB-sanitised-" + id}
}

func codexShell(callID, command, output string) []map[string]any {
	return []map[string]any{
		{"type": "function_call", "name": "exec_command", "arguments": `{"cmd": "` + command + `"}`, "call_id": callID},
		{"type": "function_call_output", "call_id": callID, "output": "Process exited with code 0\nOutput:\n" + output + "\n"},
	}
}

// codexPatchCall is Codex's apply_patch tool, a custom tool with a grammar,
// its call and its output.
func codexPatchCall(callID string) (map[string]any, []map[string]any) {
	tool := map[string]any{
		"type": "custom", "name": "apply_patch", "description": "Use the apply_patch tool to edit files.",
		"format": map[string]any{"type": "grammar", "syntax": "lark", "definition": "start: /(.|\\n)+/"},
	}
	patch := "*** Begin Patch\n*** Update File: hello.sh\n@@\n-echo hi\n+echo HI\n*** End Patch"
	return tool, []map[string]any{
		{"type": "custom_tool_call", "name": "apply_patch", "input": patch, "call_id": callID},
		{"type": "custom_tool_call_output", "call_id": callID, "output": "Success. Updated the following files:\nM hello.sh\n"},
	}
}

// codexMCPCall is a call to an MCP server's tool, which Codex CLI 0.166.0
// declares in a namespace, and its output as Codex sends it, in parts.
func codexMCPCall(callID string) (map[string]any, []map[string]any) {
	tool := map[string]any{
		"type": "namespace", "name": "mcp__echo", "description": "Tools in the mcp__echo namespace.",
		"tools": []any{map[string]any{
			"type": "function", "name": "echo", "description": "Echo the given text.", "strict": false,
			"parameters": map[string]any{
				"type": "object", "properties": map[string]any{"text": map[string]any{"type": "string"}},
				"required": []string{"text"}, "additionalProperties": false,
			},
		}},
	}
	return tool, []map[string]any{
		{"type": "function_call", "status": "completed", "name": "echo", "namespace": "mcp__echo", "arguments": `{"text":"hi"}`, "call_id": callID},
		{"type": "function_call_output", "call_id": callID, "output": []map[string]any{{"type": "input_text", "text": "echo: hi"}}},
	}
}

func (turn agentTurn) protectionReason() string {
	if policy, ok := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection); ok {
		return policy.Reason
	}
	return ""
}

// A Codex session decides each instruction once: its function, MCP and
// apply_patch tool turns, with reasoning items between them, are held on the
// model the instruction chose, a rejected answer moves one rung up, and a
// continuation keeps the model, all keyed on Codex's session-id and
// thread-id. A compaction in between is decided under a key of its own and
// moves nothing.
func TestCodexResponsesToolTurnsAreHeldAndInstructionsMove(t *testing.T) {
	router, decider := agentSessionRouter(t, codexLadderConfig(), "start", "up", "start", "keep")
	session := newCodexSession(t, router)
	steps := []struct {
		name, decision, model string
		calls                 int
		action                routerLearningAction
		prepare               func()
		side                  bool
	}{
		{name: "instruction", decision: "start", model: "mid-b", calls: 1, prepare: func() {}},
		{
			name: "captured tool turn", decision: "start", model: "mid-b", calls: 1, action: routerLearningActionHoldDecision,
			prepare: session.capturedToolTurn,
		},
		{
			name: "reasoning and apply_patch", decision: "start", model: "mid-b", calls: 1, action: routerLearningActionHoldDecision,
			prepare: func() {
				tool, items := codexPatchCall("call_2")
				session.body["tools"] = append(session.body["tools"].([]any), tool)
				session.add(codexReasoning("rs_1"))
				session.add(items...)
			},
		},
		{
			name: "rejected answer", decision: "up", model: "top", calls: 2, action: routerLearningActionMoveUp,
			prepare: func() {
				session.add(codexMessage("assistant", "Done: hello.sh prints HI."), codexMessage("user", "That is wrong, it must print hi twice."))
			},
		},
		{name: "compaction", decision: "start", model: "mid-b", calls: 3, side: true, prepare: func() {}},
		{
			name: "tool turn on the new rung", decision: "up", model: "top", calls: 3, action: routerLearningActionHoldDecision,
			prepare: func() {
				session.add(codexReasoning("rs_2"))
				session.add(codexShell("call_3", "sh hello.sh", "hi\nhi")...)
			},
		},
		{
			name: "MCP tool turn", decision: "up", model: "top", calls: 3, action: routerLearningActionHoldDecision,
			prepare: func() {
				tool, items := codexMCPCall("call_4")
				session.body["tools"] = append(session.body["tools"].([]any), tool)
				session.add(items...)
			},
		},
		{
			name: "continuation", decision: "keep", model: "top", calls: 4, action: routerLearningActionHoldCurrent,
			prepare: func() {
				session.add(codexMessage("assistant", "It prints hi twice now."), codexMessage("user", "Good, continue."))
			},
		},
	}
	for _, step := range steps {
		step.prepare()
		route := session.route
		if step.side {
			route = session.compaction
		}
		turn := route()
		if turn.decision != step.decision || turn.model != step.model || decider.calls() != step.calls {
			t.Fatalf("%s: %s on %s after %d decision calls, want %s on %s after %d (protection %s/%s)", step.name,
				turn.decision, turn.model, decider.calls(), step.decision, step.model, step.calls, turn.protectionAction(), turn.protectionReason())
		}
		if step.action != "" && turn.protectionAction() != string(step.action) {
			t.Fatalf("%s: protection %s/%s, want %s", step.name, turn.protectionAction(), turn.protectionReason(), step.action)
		}
		if turn.protectionReason() == "missing_identity" {
			t.Fatalf("%s: protection found no identity", step.name)
		}
		assistants := 0
		for _, message := range turn.ctx.SemanticRequest.Messages {
			if message.Role == llmprotocol.RoleAssistant {
				assistants++
			}
		}
		if turn.ctx.TurnIndex != assistants || (step.name != "instruction" && turn.ctx.TurnIndex == 0) {
			t.Fatalf("%s: session turn %d, want the request's %d assistant messages, as a Chat request counts", step.name, turn.ctx.TurnIndex, assistants)
		}
	}
	if want := "Previous instruction:\nThat is wrong, it must print hi twice.\n\nPrevious answer:\nIt prints hi twice now.\n\nCurrent instruction:\nGood, continue."; decider.states[3] != want {
		t.Fatalf("the continuation's state = %q, want %q", decider.states[3], want)
	}
}

// Codex keys protection on its thread, from its headers or, when it sends
// none, from the turn metadata in client_metadata: a sub-agent thread, such
// as the approval reviewer's, is held apart from the root thread of its
// session. Without a thread, a stateless request is keyed on its
// conversation start, as a Chat request is.
func TestCodexResponsesProtectionIdentity(t *testing.T) {
	router, _ := agentSessionRouter(t, codexLadderConfig(), "start", "start", "start", "start", "start")
	cfg := router.Config.RouterLearning.Protection
	root := newCodexSession(t, router).route()
	identity, ok := router.protectionIdentity(root.ctx, cfg)
	if !ok || identity.conversationID != codexSessionID || identity.conversationHeader != "thread-id" || identity.agentID != "" {
		t.Fatalf("root thread identity = %+v, %v", identity, ok)
	}

	child := newCodexSession(t, router)
	child.headers["thread-id"] = "00000000-0000-4000-8000-0000000000aa"
	childTurn := child.route()
	childIdentity, ok := router.protectionIdentity(childTurn.ctx, cfg)
	if !ok || childIdentity.memoryKey == identity.memoryKey || childIdentity.agentID != "00000000-0000-4000-8000-0000000000aa" {
		t.Fatalf("a sub-agent thread shares the root's key: %+v", childIdentity)
	}

	bare := newCodexSession(t, router)
	bare.headers = map[string]string{}
	bareIdentity, ok := router.protectionIdentity(bare.route().ctx, cfg)
	if !ok || bareIdentity.memoryKey != identity.memoryKey || bareIdentity.conversationHeader != headers.XCodexTurnMetadata {
		t.Fatalf("a request with its ids only in client_metadata: identity %+v, %v", bareIdentity, ok)
	}

	reviewer := &codexSession{t: t, router: router, headers: map[string]string{}}
	readCodexCapture(t, "../codexreview/testdata/codex-cli-0.166.0-approval-review.json", &reviewer.body)
	reviewIdentity, ok := router.protectionIdentity(reviewer.route().ctx, cfg)
	const reviewSession, reviewThread = "00000000-0000-4000-8000-000000000005", "00000000-0000-4000-8000-000000000007"
	if !ok || reviewIdentity.sessionID != reviewSession || reviewIdentity.conversationID != reviewThread || reviewIdentity.agentID != reviewThread {
		t.Fatalf("the approval reviewer is not keyed on its own thread: identity %+v, %v", reviewIdentity, ok)
	}

	unthreaded := newCodexSession(t, router)
	delete(unthreaded.headers, "thread-id")
	delete(unthreaded.body, "client_metadata")
	plain := unthreaded.route()
	plainIdentity, ok := router.protectionIdentity(plain.ctx, cfg)
	if !ok || !strings.HasPrefix(plainIdentity.conversationID, "cc-start-") || !plainIdentity.conversationDerived {
		t.Fatalf("a stateless request without thread-id: identity %+v, %v", plainIdentity, ok)
	}
}

// Codex sends local_shell_call items only with the built-in local_shell tool,
// which the Router does not carry: such a request is refused at ingress and
// never reaches the tool-loop check. Codex's shell through a gateway is a
// function tool (exec_command), whose calls are held above.
func TestCodexLocalShellItemsAreRefusedAtIngress(t *testing.T) {
	router, _ := agentSessionRouter(t, codexLadderConfig(), "start")
	session := newCodexSession(t, router)
	session.add(
		map[string]any{
			"type": "local_shell_call", "call_id": "call_9", "status": "completed",
			"action": map[string]any{"type": "exec", "command": []string{"bash", "-lc", "ls"}},
		},
		map[string]any{"type": "local_shell_call_output", "call_id": "call_9", "output": "hello.sh\n"},
	)
	raw, err := json.Marshal(session.body)
	if err != nil {
		t.Fatal(err)
	}
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, TraceContext: context.Background(), Headers: map[string]string{}}
	if request, immediate := router.prepareProtocolRequest(raw, ctx); immediate == nil || request != nil ||
		ctx.ImmediateProtocolError == nil || ctx.ImmediateProtocolError.Code != "invalid_input_item_variant" && ctx.ImmediateProtocolError.Code != "unsupported_input_item" {
		t.Fatalf("a local_shell_call reached routing: %+v", ctx.ImmediateProtocolError)
	}
}

// A Responses request that continues stored state, by previous_response_id,
// or that asks the Router to store its response keeps today's identity: no
// conversation from the thread or the request, so scope conversation holds
// nothing unless a conversation header is configured.
func TestCodexResponsesContinuationsKeepTheirIdentity(t *testing.T) {
	router, _ := agentSessionRouter(t, codexLadderConfig(), "start")
	cfg := router.Config.RouterLearning.Protection
	for name, state := range map[string]*ResponseObjectState{
		"previous_response_id": {PreviousResponseID: "resp_previous"},
		"store true":           {ShouldStore: true},
	} {
		turn := newCodexSession(t, router).route()
		turn.ctx.ResponseObjectState = state
		turn.ctx.conversationStartTaken, turn.ctx.conversationStartID = false, ""
		if conversation, _, _ := protectionConversationID(turn.ctx, cfg, codexSessionID); conversation != "" {
			t.Fatalf("%s: conversation %q", name, conversation)
		}
		if _, ok := router.protectionIdentity(turn.ctx, cfg); ok {
			t.Fatalf("%s: protection found an identity", name)
		}
	}
	if !(&ResponseObjectState{}).CarriesWholeConversation() || (&ResponseObjectState{ShouldStore: true}).CarriesWholeConversation() ||
		(&ResponseObjectState{PreviousResponseID: "resp_previous"}).CarriesWholeConversation() {
		t.Fatal("CarriesWholeConversation")
	}
}
