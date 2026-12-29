package converterutil

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// StripThoughtSignaturesFromToolIDs removes Gemini-only call ID suffixes before
// sending a conversation to a different provider. It also removes the matching
// Gemini metadata from Chat tool calls. Everything else keeps its bytes.
func StripThoughtSignaturesFromToolIDs(body []byte) []byte {
	return stripThoughtSignatures(body, false)
}

// StripHistoryThoughtSignatures also removes signatures attached to assistant text.
func StripHistoryThoughtSignatures(body []byte) []byte {
	return stripThoughtSignatures(body, true)
}

func stripThoughtSignatures(body []byte, stripText bool) []byte {
	if !bytes.Contains(body, []byte(ThoughtSignatureSeparator)) &&
		!bytes.Contains(body, []byte("thought_signature")) {
		return body
	}
	cleaned, ok := jsonscan.EditObjects(body, holdsNoHistory, func(parent []byte, members []jsonscan.Member) {
		stripObjectThoughtSignatures(string(parent), members, stripText)
	})
	if !ok {
		return body
	}
	return cleaned
}

// holdsNoHistory names the members whose values are ids, metadata or a tool's own data.
func holdsNoHistory(name []byte) bool {
	switch string(name) {
	case "id", "tool_call_id", "call_id", "tool_use_id", "provider_specific_fields", "arguments", "output":
		return true
	}
	return false
}

func stripObjectThoughtSignatures(parent string, members []jsonscan.Member, stripText bool) {
	itemType := ""
	if m := jsonscan.LastMember(members, "type"); m != nil {
		itemType, _ = jsonscan.String(m.Value)
	}
	isToolCall := parent == "tool_calls" || itemType == "function_call" || itemType == "tool_use"
	isMessage := stripText && parent == "messages"
	for i := range members {
		m := &members[i]
		switch string(m.Name) {
		case "id":
			if isToolCall {
				stripCallIDSignature(m)
			}
		case "tool_call_id", "call_id", "tool_use_id":
			stripCallIDSignature(m)
		case "thought_signature":
			if stripText && parent == "content" && itemType == "output_text" {
				m.Remove()
			}
		case "provider_specific_fields":
			if isToolCall || isMessage {
				stripMetadataSignatures(m, isToolCall, isMessage)
			}
		}
	}
}

func stripCallIDSignature(m *jsonscan.Member) {
	if m.Value[0] != '"' || !bytes.Contains(m.Value, []byte(ThoughtSignatureSeparator)) && bytes.IndexByte(m.Value, '\\') < 0 {
		return
	}
	id, ok := jsonscan.String(m.Value)
	if !ok {
		return
	}
	if base, _, found := strings.Cut(id, ThoughtSignatureSeparator); found {
		if raw, err := json.Marshal(base); err == nil {
			m.Replace(raw)
		}
	}
}

func stripMetadataSignatures(m *jsonscan.Member, toolCall, message bool) {
	metadata, ok := jsonscan.ScanTop(m.Value)
	if !ok {
		return
	}
	var removed []jsonscan.Edit
	kept := false
	metadata.Range(func(name string, _ []byte) {
		if toolCall && (name == "thought_signature" || name == "skip_thought_signature_validator") ||
			message && name == "thought_signatures" {
			removed = append(removed, jsonscan.Edit{Name: name})
			return
		}
		kept = true
	})
	switch {
	case len(removed) == 0:
	case kept:
		m.Replace(metadata.Rewrite(removed...))
	default:
		m.Remove()
	}
}
