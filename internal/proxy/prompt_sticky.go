package proxy

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"slices"

	goccyjson "github.com/goccy/go-json"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// bindPromptSession sets a prompt-hash session ID on a cache_control request without one.
func (p *Proxy) bindPromptSession(logCtx *RequestLogContext, body *reqbody.Body) {
	if !p.stickyPromptHash || p.sessionStore == nil || logCtx.SessionID != "" ||
		!body.Contains(`"cache_control"`) {
		return
	}
	member := func(name string) (value any) {
		if raw := body.Top().RawFold(name); raw != nil && goccyjson.Unmarshal(raw, &value) != nil {
			return nil
		}
		return value
	}
	if logCtx.CacheMarkersIn.Total() == 0 {
		if cacheControl, _ := member("cache_control").(map[string]any); cacheControl["type"] != "ephemeral" {
			return
		}
	}
	turn := append(firstUserTurn(body.Top().RawFold("messages"), false), firstUserTurn(body.Top().RawFold("input"), true)...)
	if len(turn) == 0 {
		return
	}
	prefix, _ := json.Marshal(normalizePrompt([]any{
		logCtx.Token, member("tools"),
		map[string]any{"role": "system", "content": member("system")},
		map[string]any{"role": "system", "content": member("instructions")},
		turn,
	}))
	sum := sha256.Sum256(prefix)
	logCtx.SessionID = "p:" + hex.EncodeToString(sum[:16])
	logCtx.CacheEligibilitySource = "prompt_hash"
}

// firstUserTurn decodes conversation items up to and including the first user message.
func firstUserTurn(raw []byte, responsesInput bool) []any {
	if len(raw) > 0 && raw[0] == '"' {
		raw = slices.Concat([]byte(`[{"role":"user","content":`), raw, []byte(`}]`))
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('[') {
		return nil
	}
	var items []any
	for dec.More() {
		var item map[string]any
		if dec.Decode(&item) != nil {
			return nil
		}
		// Responses accepts message items with or without an explicit type.
		if responsesInput && item["type"] == "message" {
			delete(item, "type")
		}
		items = append(items, item)
		if item["role"] == "user" {
			return items
		}
	}
	return nil
}

// normalizePrompt drops cache_control markers and spells text content one way, in place.
func normalizePrompt(v any) any {
	switch t := v.(type) {
	case map[string]any:
		if cc, ok := t["cache_control"].(map[string]any); ok && cc["type"] == "ephemeral" {
			delete(t, "cache_control")
		}
		if t["type"] == "input_text" {
			t["type"] = "text"
		}
		if text, ok := t["content"].(string); ok {
			t["content"] = []any{map[string]any{"type": "text", "text": text}}
		}
		for _, val := range t {
			normalizePrompt(val)
		}
	case []any:
		for _, item := range t {
			normalizePrompt(item)
		}
	}
	return v
}
