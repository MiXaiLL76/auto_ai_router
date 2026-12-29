package anthropic

import (
	"bytes"
	"slices"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// MessagesToolFields identifies fields that a round trip through Chat would lose.
type MessagesToolFields struct {
	Async        bool
	HasErrorFlag bool
}

// InspectMessagesTools reads only tool definitions and top-level tool results.
// The same words inside a schema, a tool input or a quoted transcript do not count.
func InspectMessagesTools(body *reqbody.Body) (MessagesToolFields, error) {
	var fields MessagesToolFields
	if body.Contains("wait_20261101") {
		tools, _ := body.Items("tools")
		fields.Async = slices.ContainsFunc(tools, func(tool jsonscan.Item) bool {
			kind, _ := jsonscan.String(tool.Type())
			return kind == "wait_20261101"
		})
	}

	if !body.Contains("tool_result") || !body.Contains(`"status"`) && !body.Contains(`"is_error"`) {
		return fields, nil
	}
	messages, _ := body.Items("messages")
	for _, message := range messages {
		content := message.Content()
		if !mayHaveToolResultFields(content) {
			continue
		}
		blocks, types, _ := jsonscan.ScanArrayMembers(content, "type")
		for i, raw := range types {
			if kind, _ := jsonscan.String(raw); kind != "tool_result" {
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
				status, _ := jsonscan.String(value)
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
