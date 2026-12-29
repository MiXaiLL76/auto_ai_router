package openai

import (
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// FillMissingReasoningContent gives the assistant messages after the last user
// message the string reasoning_content DeepSeek's thinking mode requires: the
// text a client kept under "reasoning", else "" (null is refused).
func FillMissingReasoningContent(body *reqbody.Body) *reqbody.Body {
	items, _ := body.Items("messages")
	loopStart := 0
	for i, item := range items {
		if role, _ := jsonscan.String(item.Role()); role == "user" {
			loopStart = i + 1
		}
	}
	i := -1
	return body.EditItems("messages", func(item jsonscan.Item) []byte {
		i++
		if role, _ := jsonscan.String(item.Role()); i < loopStart || role != "assistant" {
			return item.Raw
		}
		msg, _ := jsonscan.ScanTop(item.Raw)
		if value, has := msg.Raw("reasoning_content"); has && value[0] == '"' {
			return item.Raw
		}
		reasoning := []byte(`""`)
		if value, has := msg.Raw("reasoning"); has && value[0] == '"' {
			reasoning = value
		}
		return msg.Rewrite(jsonscan.Edit{Name: "reasoning_content", Raw: reasoning})
	})
}
