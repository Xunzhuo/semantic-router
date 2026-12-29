package llmprotocol

import (
	"slices"
	"strconv"
)

// An Anthropic client changes its request in the middle of a conversation
// without touching its start, since the prompt cache and the model's earlier
// thinking hold only as long as everything before them does:
//
//   - It declares a tool that the model doesn't see yet (Tool.DeferLoading) and
//     names it later, in the result of a tool search (Content.ToolReference) or
//     in a system message.
//   - It defines a tool in a system message, or takes one back
//     (Message.ToolChanges).
//   - It sends a system message that ends with the user's next message
//     (Message.ClearAt).
//
// https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
//
// Request.Tools always holds what the model can call now, for routing and for
// every backend without these forms.

// ToolChanges is how a request's tools became what they are.
type ToolChanges struct {
	// Declared are the tools in the client's own list, before the changes.
	Declared []Tool
	// Offered are the declared tools that a block names, which wait no longer.
	Offered []string `json:",omitempty"`
	// Names are those of Request.Tools after the changes, and Blocks how many
	// blocks made them. A request in which a filter or a projection changed
	// either no longer goes out in the client's form.
	Names  []string
	Blocks int
}

// ProjectConversationChanges sends a backend the changes of the conversation in
// the form it takes. A Messages backend that takes them as the client sent them
// (takes) gets them in place. Any other gets the tools the model can call now,
// each in full, a referenced tool as its name, and a system message that stays.
// Tools in full are what the client asked not to send, so the operator has to
// accept that loss (LossyFieldToolDeferLoading). The caller must report the
// returned diagnostics.
func ProjectConversationChanges(request Request, target WireFormat, takes bool, accepted []string) (Request, Diagnostics, error) {
	flagged, referenced := defersTools(request)
	clears := slices.ContainsFunc(request.Messages, func(message Message) bool { return message.ClearAt != "" })
	if !flagged && !referenced && !clears && request.ToolChanges == nil {
		return request, nil, nil
	}
	if takes && target == AnthropicMessagesV1 {
		projected := WithoutBrokenToolChanges(request)
		projected.KeepConversationChanges = true
		return projected, nil, nil
	}
	var diagnostics Diagnostics
	lost := func(field string, action DiagnosticAction, reason string) {
		diagnostics = append(diagnostics, Diagnostic{Source: request.Trusted.SourceFormat, Target: target, Field: field, Action: action, Reason: reason})
	}
	if flagged || referenced {
		if !slices.Contains(accepted, LossyFieldToolDeferLoading) {
			return request, nil, refuseDeferredTools(referenced)
		}
		lost(LossyFieldToolDeferLoading, DiagnosticDropped,
			"tools are sent in full instead of loading on demand and tool references reach the backend as the tool name")
	}
	if clears {
		lost("messages[].clear_at", DiagnosticApproximated, "the backend can't end a system message, so it stays in force")
	}
	projected := withoutToolChanges(request)
	for index := range projected.Tools {
		projected.Tools[index].DeferLoading = false
	}
	for index := range projected.Messages {
		message := &projected.Messages[index]
		message.ClearAt = ""
		message.Content = withoutToolReferences(message.Content)
	}
	projected.KeepConversationChanges = false
	projected.Generation++ // The source envelope still has the client's forms.
	return projected, diagnostics, nil
}

func refuseDeferredTools(referenced bool) error {
	if referenced {
		return NewError(ErrorUnsupportedFeature, "unsupported_content", "Anthropic content type "+strconv.Quote("tool_reference")+" is unsupported", nil)
	}
	return NewError(ErrorUnsupportedFeature, "unsupported_tools_defer_loading",
		LossyFieldToolDeferLoading+" is not supported by the Router"+OptInHint(LossyFieldToolDeferLoading), nil)
}

// defersTools reports whether the client declared tools for later, and whether
// it named any since.
func defersTools(request Request) (flagged, referenced bool) {
	flagged = slices.ContainsFunc(request.Tools, func(tool Tool) bool { return tool.DeferLoading })
	if changes := request.ToolChanges; changes != nil {
		flagged = flagged || slices.ContainsFunc(changes.Declared, func(tool Tool) bool { return tool.DeferLoading })
	}
	return flagged, slices.ContainsFunc(request.Messages, func(message Message) bool { return refersToTools(message.Content) })
}

func refersToTools(contents []Content) bool {
	return slices.ContainsFunc(contents, func(content Content) bool {
		return content.ToolReference != "" || content.ToolResult != nil && refersToTools(content.ToolResult.Content)
	})
}

func withoutToolReferences(contents []Content) []Content {
	if !refersToTools(contents) {
		return contents
	}
	plain := slices.Clone(contents)
	for index := range plain {
		plain[index].ToolReference = ""
		if result := plain[index].ToolResult; result != nil {
			copied := *result
			copied.Content = withoutToolReferences(result.Content)
			plain[index].ToolResult = &copied
		}
	}
	return plain
}

// WithoutBrokenToolChanges gives up the client's form of its tool changes once
// it no longer says what the model can call: a filter took a tool out, or a
// block went with a message that was left out. The tools then go out as they
// are now, and those a block offered by name no longer wait for one.
func WithoutBrokenToolChanges(request Request) Request {
	changes := request.ToolChanges
	if changes == nil {
		return request
	}
	blocks := 0
	for _, message := range request.Messages {
		blocks += len(message.ToolChanges)
	}
	if blocks == changes.Blocks && slices.EqualFunc(request.Tools, changes.Names, func(tool Tool, name string) bool { return tool.Name == name }) {
		return request
	}
	projected := withoutToolChanges(request)
	projected.Generation++ // The source envelope still has the blocks.
	return projected
}

// withoutToolChanges never edits the caller's tools or messages.
func withoutToolChanges(request Request) Request {
	request.Tools = slices.Clone(request.Tools)
	if request.ToolChanges != nil {
		for index := range request.Tools {
			request.Tools[index].DeferLoading = request.Tools[index].DeferLoading && !slices.Contains(request.ToolChanges.Offered, request.Tools[index].Name)
		}
	}
	request.ToolChanges = nil
	request.Messages = slices.Clone(request.Messages)
	for index := range request.Messages {
		request.Messages[index].ToolChanges = nil
	}
	return request
}
