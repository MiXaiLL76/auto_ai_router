package anthropic

import (
	"bytes"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// MessagesToolFields identifies fields that a round trip through Chat would lose.
type MessagesToolFields struct {
	Async        bool
	HasErrorFlag bool
}

// InspectMessagesTools reads only tool definitions and top-level tool results.
// The same words inside a schema, a tool input or a quoted transcript do not count.
func InspectMessagesTools(top *jsonscan.Top) (MessagesToolFields, error) {
	var fields MessagesToolFields
	tools, _ := top.Raw("tools")
	if top.EscapedASCII() || bytes.Contains(tools, []byte("wait_20261101")) {
		_, types, _ := jsonscan.ScanArrayMembers(tools, "type")
		for _, raw := range types {
			if kind, _ := rawJSONStringValue(raw); kind == "wait_20261101" {
				fields.Async = true
				break
			}
		}
	}

	messages, _ := top.Raw("messages")
	if !top.EscapedASCII() && !mayHaveToolResultFields(messages) {
		return fields, nil
	}
	_, contents, _ := jsonscan.ScanArrayMembers(messages, "content")
	for _, content := range contents {
		if !top.EscapedASCII() && !mayHaveToolResultFields(content) {
			continue
		}
		blocks, types, _ := jsonscan.ScanArrayMembers(content, "type")
		for i, raw := range types {
			if kind, _ := rawJSONStringValue(raw); kind != "tool_result" {
				continue
			}
			block, _ := jsonscan.ScanTop(blocks[i])
			if block.Has("is_error") {
				fields.HasErrorFlag = true
				if block.Has("status") {
					return fields, converterutil.NewRequestValidationError("messages", "tool_result cannot contain both status and is_error")
				}
			}
			if value, ok := block.Raw("status"); ok {
				status, _ := rawJSONStringValue(value)
				if status != "running" && status != "completed" && status != "failed" {
					return fields, converterutil.NewRequestValidationError("messages", "tool_result.status must be running, completed or failed")
				}
				fields.Async = true
			}
		}
	}
	return fields, nil
}

func mayHaveToolResultFields(body []byte) bool {
	return bytes.Contains(body, []byte("tool_result")) &&
		(bytes.Contains(body, []byte(`"status"`)) || bytes.Contains(body, []byte(`"is_error"`)))
}
