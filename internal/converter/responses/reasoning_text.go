package responses

import (
	"encoding/json"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

var placeholderReasoning = []byte(`{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":" "}]}`)

// FillReasoningText gives every group of tool calls after the last user
// message the non-empty reasoning_text DeepSeek's thinking mode requires of an
// account that did not make the calls: the reasoning's summary text, else " ".
func FillReasoningText(body []byte) []byte {
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body
	}
	inputRaw, offset, ok := top.RawSpan("input")
	if !ok || len(inputRaw) == 0 || inputRaw[0] != '[' {
		return body
	}
	items, types, ok := jsonscan.ScanArrayMembers(inputRaw, "type")
	if !ok {
		return body
	}
	kinds := make([]string, len(items))
	loopStart := 0
	for i := range items {
		if kinds[i], ok = codexItemType(types[i]); !ok {
			return body
		}
		if kinds[i] != "message" && kinds[i] != "" {
			continue
		}
		if itemTop, scanned := jsonscan.ScanTop(items[i]); scanned {
			raw, _ := itemTop.Raw("role")
			if role, _ := jsonscan.String(raw); role == "user" {
				loopStart = i + 1
			}
		}
	}
	out := make([][]byte, 0, len(items)+1)
	out = append(out, items[:loopStart]...)
	changed, covered, pending, turnStart := false, false, -1, loopStart
	for i := loopStart; i < len(items); i++ {
		switch kinds[i] {
		case "reasoning":
			covered = hasReasoningText(items[i])
			pending = len(out)
		case "function_call", "custom_tool_call":
			if !covered {
				if pending >= 0 {
					out[pending] = withReasoningText(out[pending])
				} else {
					out = append(out, nil)
					copy(out[turnStart+1:], out[turnStart:])
					out[turnStart] = placeholderReasoning
				}
				changed, covered = true, true
			}
			pending = -1
		case "message", "":
		default:
			covered, pending, turnStart = false, -1, len(out)+1
		}
		out = append(out, items[i])
	}
	if !changed {
		return body
	}
	return jsonscan.SpliceArray(body, offset, len(inputRaw), out)
}

type reasoningTexts struct {
	Summary []reasoningPart `json:"summary"`
	Content []reasoningPart `json:"content"`
}

type reasoningPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

func hasReasoningText(item []byte) bool {
	top, ok := jsonscan.ScanTop(item)
	if !ok {
		return false
	}
	content, ok := top.Raw("content")
	if !ok || content[0] != '[' {
		return false
	}
	parts, types, ok := jsonscan.ScanArrayMembers(content, "type")
	if !ok {
		return false
	}
	for i, part := range parts {
		if partType, _ := codexItemType(types[i]); partType != "reasoning_text" {
			continue
		}
		if partTop, ok := jsonscan.ScanTop(part); ok {
			if text, _ := partTop.Raw("text"); len(text) > 2 && text[0] == '"' {
				return true
			}
		}
	}
	return false
}

// withReasoningText sets the reasoning item's content to its summary text, else " ".
func withReasoningText(item []byte) []byte {
	top, ok := jsonscan.ScanTop(item)
	if !ok {
		return placeholderReasoning
	}
	var texts reasoningTexts
	_ = json.Unmarshal(item, &texts)
	var text strings.Builder
	for _, part := range texts.Summary {
		text.WriteString(part.Text)
	}
	if text.Len() == 0 {
		text.WriteByte(' ')
	}
	content, _ := json.Marshal([]reasoningPart{{Type: "reasoning_text", Text: text.String()}})
	return top.Rewrite(jsonscan.Edit{Name: "content", Raw: content})
}
