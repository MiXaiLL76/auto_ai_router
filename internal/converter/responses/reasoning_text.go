package responses

import (
	"encoding/json"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

var placeholderReasoning = []byte(`{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":" "}]}`)

// FillReasoningText opens every assistant turn that calls a tool after the last user message with the non-empty
// reasoning_text DeepSeek's thinking mode requires of an account that did not make the calls: the summary text, else " ".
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
	assistant := make([]bool, len(items))
	loopStart := 0
	for i := range items {
		if kinds[i], ok = codexItemType(types[i]); !ok {
			return body
		}
		switch kinds[i] {
		case "reasoning", "function_call", "custom_tool_call":
			assistant[i] = true
		case "message", "":
			if itemTop, scanned := jsonscan.ScanTop(items[i]); scanned {
				raw, _ := itemTop.Raw("role")
				switch role, _ := jsonscan.String(raw); role {
				case "user":
					loopStart = i + 1
				case "assistant":
					assistant[i] = true
				}
			}
		}
	}
	out := make([][]byte, 0, len(items)+1)
	out = append(out, items[:loopStart]...)
	changed, covered, leading, opensWithReasoning, turnStart := false, false, false, false, -1
	for i := loopStart; i < len(items); i++ {
		if !assistant[i] {
			turnStart = -1
			out = append(out, items[i])
			continue
		}
		if turnStart < 0 {
			turnStart, covered, leading, opensWithReasoning = len(out), false, true, kinds[i] == "reasoning"
		}
		switch kinds[i] {
		case "reasoning":
			covered = covered || leading && hasReasoningText(items[i])
		case "function_call", "custom_tool_call":
			if !covered {
				if opensWithReasoning {
					out[turnStart] = withReasoningText(out[turnStart])
				} else {
					out = append(out, nil)
					copy(out[turnStart+1:], out[turnStart:])
					out[turnStart] = placeholderReasoning
				}
				changed, covered, opensWithReasoning = true, true, true
			}
			leading = false
		default:
			leading = false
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
