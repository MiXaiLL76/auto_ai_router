package openai

import (
	"bytes"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

var (
	userRole              = []byte(`"user"`)
	assistantRole         = []byte(`"assistant"`)
	emptyReasoningContent = []byte(`""`)
)

// FillMissingReasoningContent gives the assistant messages after the last user
// message the string reasoning_content DeepSeek's thinking mode requires: their
// "reasoning" text, else "" (null is refused).
func FillMissingReasoningContent(body []byte) []byte {
	if !bytes.Contains(body, assistantRole) {
		return body
	}
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body
	}
	raw, offset, ok := top.RawSpan("messages")
	if !ok {
		return body
	}
	messages, roles, ok := jsonscan.ScanArrayMembers(raw, "role")
	if !ok {
		return body
	}
	loopStart := 0
	for i, role := range roles {
		if bytes.Equal(role, userRole) {
			loopStart = i + 1
		}
	}
	changed := false
	for i := loopStart; i < len(messages); i++ {
		if !bytes.Equal(roles[i], assistantRole) {
			continue
		}
		msg, ok := jsonscan.ScanTop(messages[i])
		if !ok {
			continue
		}
		if value, has := msg.Raw("reasoning_content"); has && value[0] == '"' {
			continue
		}
		reasoning := emptyReasoningContent
		if value, has := msg.Raw("reasoning"); has && value[0] == '"' {
			reasoning = value
		}
		messages[i] = msg.Rewrite(jsonscan.Edit{Name: "reasoning_content", Raw: reasoning})
		changed = true
	}
	if !changed {
		return body
	}
	return jsonscan.SpliceArray(body, offset, len(raw), messages)
}
