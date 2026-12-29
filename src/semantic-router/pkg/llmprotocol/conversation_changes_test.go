package llmprotocol

import (
	"encoding/json"
	"reflect"
	"testing"
)

func changedRequest() Request {
	text := func(said string) []Content { return []Content{{Kind: ContentText, Text: said}} }
	return Request{
		Generation: 1, Trusted: TrustedMetadata{SourceFormat: AnthropicMessagesV1},
		Tools: []Tool{{Name: "read"}, {Name: "clock", DeferLoading: true}, {Name: "docs", DeferLoading: true}},
		ToolChanges: &ToolChanges{
			Declared: []Tool{{Name: "read"}, {Name: "clock", DeferLoading: true}, {Name: "docs", DeferLoading: true}},
			Offered:  []string{"docs"}, Names: []string{"read", "clock", "docs"}, Blocks: 1,
		},
		Messages: []Message{
			{Role: RoleUser, Content: text("Hi."), ToolChanges: []json.RawMessage{json.RawMessage(`{}`)}},
			{Role: RoleSystem, Content: text("Be brief."), ClearAt: "next_user_message"},
			{Role: RoleSystem, Content: text("Be exact.")},
		},
	}
}

func waiting(tools []Tool) []string {
	var names []string
	for _, tool := range tools {
		if tool.DeferLoading {
			names = append(names, tool.Name)
		}
	}
	return names
}

// A backend that takes the changes gets the request as it is. One that doesn't
// gets no tool that waits, and the client's own request stays what it was.
func TestProjectConversationChangesByWhatTheBackendTakes(t *testing.T) {
	request, untouched := changedRequest(), changedRequest()
	kept, diagnostics, err := ProjectConversationChanges(request, AnthropicMessagesV1, true, nil)
	if err != nil || len(diagnostics) != 0 || !kept.KeepConversationChanges || kept.Generation != request.Generation || kept.ToolChanges == nil {
		t.Fatalf("kept = %+v, %v, %v", kept, diagnostics, err)
	}
	accepted := []string{LossyFieldToolDeferLoading}
	for _, target := range []WireFormat{AnthropicMessagesV1, OpenAIChatV1, OpenAIResponsesV1} {
		if _, _, err := ProjectConversationChanges(request, target, false, nil); err == nil {
			t.Fatalf("%s: tools in full, though nobody accepted that", target)
		}
		// Only Messages has the forms, whatever is said of the model.
		projected, diagnostics, err := ProjectConversationChanges(request, target, target != AnthropicMessagesV1, accepted)
		if err != nil || len(diagnostics) != 2 {
			t.Fatalf("%s: %+v, %v", target, diagnostics, err)
		}
		if waiting(projected.Tools) != nil || projected.ToolChanges != nil || projected.Messages[0].ToolChanges != nil || projected.Messages[1].ClearAt != "" ||
			projected.KeepConversationChanges || projected.Generation == request.Generation {
			t.Fatalf("%s: projected = %+v", target, projected)
		}
	}
	if !reflect.DeepEqual(request, untouched) {
		t.Fatalf("the client's request changed: %+v", request)
	}
	plain := Request{Generation: 1, Tools: []Tool{{Name: "read"}}}
	if projected, _, err := ProjectConversationChanges(plain, OpenAIChatV1, false, nil); err != nil || projected.Generation != 1 {
		t.Fatalf("a request without changes: %+v, %v", projected, err)
	}
}

// A block that went with its message, or a tool that a filter took out, leaves
// the client's form untrue. A tool that a block had offered then waits no more.
func TestWithoutBrokenToolChanges(t *testing.T) {
	if whole := WithoutBrokenToolChanges(changedRequest()); whole.ToolChanges == nil || whole.Generation != 1 {
		t.Fatalf("whole changes were given up: %+v", whole)
	}
	for name, breaks := range map[string]func(*Request){
		"a lost block":  func(request *Request) { request.Messages = request.Messages[1:] },
		"a lost tool":   func(request *Request) { request.Tools = request.Tools[1:] },
		"another order": func(request *Request) { request.Tools[0], request.Tools[1] = request.Tools[1], request.Tools[0] },
	} {
		request := changedRequest()
		breaks(&request)
		broken := WithoutBrokenToolChanges(request)
		if broken.ToolChanges != nil || broken.Generation == request.Generation || !reflect.DeepEqual(waiting(broken.Tools), []string{"clock"}) {
			t.Errorf("%s: %+v", name, broken)
		}
	}
}

// Where Anthropic takes instructions in a row, one that changes something about
// the conversation keeps to itself.
func TestMessagesThatChangeTheConversationAreNotJoined(t *testing.T) {
	projected, diagnostics := ProjectSystemMessages(changedRequest(), AnthropicMessagesV1)
	if len(projected.Messages) != 3 || projected.Messages[1].ClearAt == "" || projected.Messages[2].ClearAt != "" || len(diagnostics) != 0 {
		t.Fatalf("messages = %+v, %+v", projected.Messages, diagnostics)
	}
}
