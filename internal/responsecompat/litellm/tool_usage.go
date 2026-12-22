package litellm

import (
	"bytes"
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// hostedToolUsage is a Responses upstream's hosted tool usage (tool_usage, at
// the top level or in a stream event's response), taken out of a payload
// before it is decoded into a map: a generic decode turns its counts into
// float64, which rounds or rejects some of them, while the hop that bills the
// tools validates the counts as the provider sent them.
type hostedToolUsage struct {
	top, nested json.RawMessage
}

var toolUsageName = []byte("tool_usage")

// cutHostedToolUsage returns payload without its tool_usage members, and the
// members it removed. A payload that is not a JSON object, or cannot name the
// member (no plain or escaped tool_usage key), is returned as is.
func cutHostedToolUsage(payload []byte) ([]byte, hostedToolUsage) {
	if !bytes.Contains(payload, toolUsageName) && !jsonscan.HasEscapedASCII(payload) {
		return payload, hostedToolUsage{}
	}
	top, ok := jsonscan.ScanTop(payload)
	if !ok {
		return payload, hostedToolUsage{}
	}
	var cut hostedToolUsage
	var edits []jsonscan.Edit
	if raw, ok := top.Raw("tool_usage"); ok {
		cut.top = raw
		edits = append(edits, jsonscan.Edit{Name: "tool_usage"})
	}
	if response, ok := top.Raw("response"); ok {
		if nested, ok := jsonscan.ScanTop(response); ok {
			if raw, ok := nested.Raw("tool_usage"); ok {
				cut.nested = raw
				edits = append(edits, jsonscan.Edit{Name: "response", Raw: nested.Rewrite(jsonscan.Edit{Name: "tool_usage"})})
			}
		}
	}
	if len(edits) == 0 {
		return payload, cut
	}
	return top.Rewrite(edits...), cut
}

// restore puts the members back into the decoded body with their numbers as
// sent (json.Number), before the body is normalized like the rest of it. A
// null member stays absent.
func (u hostedToolUsage) restore(body map[string]any) {
	if value := decodeKeepingNumbers(u.top); value != nil {
		body["tool_usage"] = value
	}
	if response, ok := body["response"].(map[string]any); ok {
		if value := decodeKeepingNumbers(u.nested); value != nil {
			response["tool_usage"] = value
		}
	}
}

func decodeKeepingNumbers(raw json.RawMessage) any {
	if len(raw) == 0 {
		return nil
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	var value any
	if decoder.Decode(&value) != nil {
		return nil
	}
	return value
}
