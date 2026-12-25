// Package deepseeknative holds the wire shapes of DeepSeek's native server
// tools (deepseek_web_search, deepseek_read_url), shared by the request and
// response converters.
//
// The shapes follow DeepSeek's Web Tools guide (api-docs.deepseek.com/guides/
// web_tools, read 2026-12-16): Chat Completions carries message.server_tool_calls
// (steps of {index, reasoning_content, calls}) and message.annotations, Responses
// carries web_search_call items and output_text url_citation annotations.
package deepseeknative

import (
	"encoding/json"
)

// The tool type names DeepSeek declares natively. They are also exposed on a
// DeepSeek credential (deepseek_tools: true) for the flash model only.
const (
	WebSearchTool = "deepseek_web_search"
	ReadURLTool   = "deepseek_read_url"
)

// IsNativeTool reports whether a tool type/name is one of DeepSeek's native
// server tools.
func IsNativeTool(name string) bool {
	return name == WebSearchTool || name == ReadURLTool
}

// ChatServerToolCall is one call inside a Chat Completions
// message.server_tool_calls step. Raw fields are kept as JSON so a multi-turn
// reply can be passed back unchanged (the signature restores the page in
// DeepSeek's context).
type ChatServerToolCall struct {
	Index     int             `json:"index"`
	ID        string          `json:"id,omitempty"`
	Type      string          `json:"type,omitempty"`
	Kind      string          `json:"kind,omitempty"`
	Action    json.RawMessage `json:"action,omitempty"`
	Status    string          `json:"status,omitempty"`
	Sources   json.RawMessage `json:"sources,omitempty"`
	Page      json.RawMessage `json:"page,omitempty"`
	Signature string          `json:"signature,omitempty"`
	Error     json.RawMessage `json:"error,omitempty"`
}

// ChatServerToolCallStep is one step of Chat Completions
// message.server_tool_calls: the thinking of the step and the calls it made.
type ChatServerToolCallStep struct {
	Index            int                  `json:"index"`
	ReasoningContent string               `json:"reasoning_content,omitempty"`
	Calls            []ChatServerToolCall `json:"calls,omitempty"`
}

// ChatServerToolCallFromMap converts a decoded call map (from
// server_tool_event.call or a parsed server_tool_calls step) back to the typed
// ChatServerToolCall.
func ChatServerToolCallFromMap(fields map[string]any) ChatServerToolCall {
	encoded, err := json.Marshal(fields)
	if err != nil {
		return ChatServerToolCall{}
	}
	var call ChatServerToolCall
	if json.Unmarshal(encoded, &call) != nil {
		return ChatServerToolCall{}
	}
	return call
}

// ParseChatServerToolCalls decodes a raw message.server_tool_calls value. An
// absent, null or malformed value yields nil.
func ParseChatServerToolCalls(raw json.RawMessage) []ChatServerToolCallStep {
	var steps []ChatServerToolCallStep
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}
	if err := json.Unmarshal(raw, &steps); err != nil {
		return nil
	}
	return steps
}

// MarshalChatServerToolCalls encodes steps for a Chat message. nil yields nil
// (the field is omitted by the caller).
func MarshalChatServerToolCalls(steps []ChatServerToolCallStep) json.RawMessage {
	if len(steps) == 0 {
		return nil
	}
	encoded, err := json.Marshal(steps)
	if err != nil {
		return nil
	}
	return encoded
}

// ChatCallToResponseItem converts one Chat call to a Responses web_search_call
// item map. The action keeps its shape; search sources travel inside the
// action, a read_link's action becomes open_page (Responses' action type), and
// page/signature/error are carried as top-level item fields.
func ChatCallToResponseItem(call ChatServerToolCall) map[string]any {
	item := map[string]any{
		"type": "web_search_call",
	}
	if call.ID != "" {
		item["id"] = call.ID
	}
	status := call.Status
	if status == "" {
		status = "completed"
	}
	item["status"] = status
	if call.Kind != "" {
		item["kind"] = call.Kind
	}
	var action map[string]any
	if len(call.Action) > 0 && string(call.Action) != "null" {
		_ = json.Unmarshal(call.Action, &action)
		if len(action) == 0 {
			action = nil
		}
	}
	if call.Kind == "read_link" {
		if action == nil {
			action = map[string]any{"type": "open_page"}
		} else if action["type"] == "read_link" {
			action["type"] = "open_page"
		}
	}
	if action != nil {
		if call.Kind != "" && call.Kind != "read_link" && action["type"] == "search" {
			if len(call.Sources) > 0 && string(call.Sources) != "null" {
				var sources any
				if err := json.Unmarshal(call.Sources, &sources); err == nil {
					action["sources"] = sources
				}
			}
		}
		item["action"] = action
	}
	if len(call.Sources) > 0 && string(call.Sources) != "null" && (action == nil || action["type"] != "search") {
		var sources any
		if err := json.Unmarshal(call.Sources, &sources); err == nil {
			item["sources"] = sources
		}
	}
	if len(call.Page) > 0 && string(call.Page) != "null" {
		var page any
		if err := json.Unmarshal(call.Page, &page); err == nil {
			item["page"] = page
		}
	}
	if call.Signature != "" {
		item["signature"] = call.Signature
	}
	if len(call.Error) > 0 && string(call.Error) != "null" {
		var errValue any
		if err := json.Unmarshal(call.Error, &errValue); err == nil {
			item["error"] = errValue
		}
	}
	return item
}

// ResponseWebSearchCallToChatCall converts a Responses web_search_call input
// item back to a Chat server_tool_call entry. This is what lets a second turn
// pass the previous reply back with its kind and signature, so DeepSeek can
// restore a page read from a link.
func ResponseWebSearchCallToChatCall(item map[string]any) map[string]any {
	call := map[string]any{}
	if id, _ := item["id"].(string); id != "" {
		call["id"] = id
	}
	kind, _ := item["kind"].(string)
	call["kind"] = kind
	status, _ := item["status"].(string)
	if status == "" {
		status = "completed"
	}
	call["status"] = status
	if kind == "read_link" {
		call["type"] = ReadURLTool
	} else {
		call["type"] = WebSearchTool
	}

	action := map[string]any{}
	if raw, ok := item["action"].(map[string]any); ok {
		for k, v := range raw {
			action[k] = v
		}
	}
	if kind == "read_link" {
		if action["type"] == "open_page" || action["type"] == nil {
			action["type"] = "read_link"
		}
	} else if action["type"] == "search" {
		if sources, ok := action["sources"]; ok {
			call["sources"] = sources
			delete(action, "sources")
		}
	}
	if len(action) > 0 {
		call["action"] = action
	}
	if sources, ok := item["sources"]; ok {
		if _, exists := call["sources"]; !exists {
			call["sources"] = sources
		}
	}
	for _, key := range []string{"page", "signature", "error"} {
		if v, ok := item[key]; ok && v != nil {
			call[key] = v
		}
	}
	return call
}

// URLAnnotation is one url_citation annotation in either wire shape. Chat
// nests {url, title, start_index, end_index} under "url_citation"; Responses
// keeps them flat beside type.
type URLAnnotation struct {
	Type       string `json:"type"`
	URL        string `json:"url,omitempty"`
	Title      string `json:"title,omitempty"`
	StartIndex int    `json:"start_index,omitempty"`
	EndIndex   int    `json:"end_index,omitempty"`
}

type chatURLAnnotation struct {
	Type        string `json:"type"`
	URLCitation *struct {
		URL        string `json:"url"`
		Title      string `json:"title"`
		StartIndex int    `json:"start_index"`
		EndIndex   int    `json:"end_index"`
	} `json:"url_citation,omitempty"`
	URL        string `json:"url,omitempty"`
	Title      string `json:"title,omitempty"`
	StartIndex int    `json:"start_index,omitempty"`
	EndIndex   int    `json:"end_index,omitempty"`
}

// ParseChatAnnotations decodes a Chat message/delta annotations array into
// flat Responses url_citation annotations. Other annotation types are dropped
// by the conversion (the Responses annotation union carries citations only).
func ParseChatAnnotations(raws []json.RawMessage) []map[string]any {
	var out []map[string]any
	for _, raw := range raws {
		var ann chatURLAnnotation
		if err := json.Unmarshal(raw, &ann); err != nil {
			continue
		}
		if ann.Type != "url_citation" {
			continue
		}
		flat := URLAnnotation{Type: "url_citation", URL: ann.URL, Title: ann.Title, StartIndex: ann.StartIndex, EndIndex: ann.EndIndex}
		if ann.URLCitation != nil {
			flat.URL = ann.URLCitation.URL
			flat.Title = ann.URLCitation.Title
			flat.StartIndex = ann.URLCitation.StartIndex
			flat.EndIndex = ann.URLCitation.EndIndex
		}
		if flat.URL == "" {
			continue
		}
		entry := map[string]any{"type": "url_citation", "url": flat.URL}
		if flat.Title != "" {
			entry["title"] = flat.Title
		}
		entry["start_index"] = flat.StartIndex
		entry["end_index"] = flat.EndIndex
		out = append(out, entry)
	}
	return out
}
