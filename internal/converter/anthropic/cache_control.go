package anthropic

import (
	"bytes"
	"encoding/json"
	"slices"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

var cacheEphemeral = map[string]interface{}{"type": "ephemeral"}

// CacheControlOutcome reports what InjectCacheControl found/did, so
// callers can tell a client's own cache_control usage apart from the
// router's automatic injection when logging cache-eligibility signals.
type CacheControlOutcome string

const (
	// CacheControlNone means neither the client nor the router placed any
	// cache_control marker (body had no messages/system, or malformed JSON).
	CacheControlNone CacheControlOutcome = "none"
	// CacheControlClientSupplied means the body already carried a
	// cache_control marker before this call; it was left untouched.
	CacheControlClientSupplied CacheControlOutcome = "client_supplied"
	// CacheControlRouterInjected means this call added the marker(s) itself.
	CacheControlRouterInjected CacheControlOutcome = "router_injected"
)

// InjectCacheControl adds Anthropic prompt-caching markers to a request body,
// in either OpenAI-format (system prompt is a message with role "system"/"developer")
// or native Anthropic Messages API format (system prompt is a top-level "system" field).
//
// It marks two cache breakpoints (standard Anthropic multi-turn caching pattern):
//  1. Last content block of the system prompt (stable across turns)
//  2. Last content block of the second-to-last user message (history boundary)
//
// If the body already contains any cache_control field, it is returned unchanged.
// Non-JSON or structurally unexpected bodies are also returned unchanged.
//
// The outcome distinguishes "the client already sent its own cache_control" from
// "the router added it" from "neither", so a caller can log which signal, if any,
// drove this request's caching.
func InjectCacheControl(body *reqbody.Body) (*reqbody.Body, CacheControlOutcome) {
	system := body.Raw("system")
	messages, _ := body.Items("messages")
	if len(messages) == 0 && (system == nil || jsonscan.IsNull(system)) {
		return body, CacheControlNone
	}
	if body.Contains(cacheControlKey) && (hasMarkedBlock(system) || slices.ContainsFunc(messages, messageHasCacheControl)) {
		return body, CacheControlClientSupplied
	}

	roles := make([]string, len(messages))
	var userIdxs []int
	for i, message := range messages {
		roles[i], _ = jsonscan.String(message.Role())
		if roles[i] == "user" {
			userIdxs = append(userIdxs, i)
		}
	}
	history := -1 // the second-to-last user message
	if len(userIdxs) >= 2 {
		history = userIdxs[len(userIdxs)-2]
	}
	i := -1
	marked := body.EditItems("messages", func(message jsonscan.Item) []byte {
		i++
		if i != history && roles[i] != "system" && roles[i] != "developer" {
			return message.Raw
		}
		content, ok := markLastBlock(message.Content())
		if !ok {
			return message.Raw
		}
		top, _ := jsonscan.ScanTop(message.Raw)
		return top.Rewrite(jsonscan.Edit{Name: "content", Raw: content})
	})
	if blocks, ok := markLastBlock(system); ok {
		marked = marked.Set("system", blocks)
	}
	if marked == body {
		return body, CacheControlNone
	}
	return marked, CacheControlRouterInjected
}

// messageHasCacheControl reports whether a message already carries a cache
// marker: a tool message itself, or any message on one of its content blocks.
func messageHasCacheControl(message jsonscan.Item) bool {
	if role, _ := jsonscan.String(message.Role()); role == "tool" {
		top, _ := jsonscan.ScanTop(message.Raw)
		if marker, _ := top.Raw(cacheControlKey); isCacheMarker(marker) {
			return true
		}
	}
	return hasMarkedBlock(message.Content())
}

// hasMarkedBlock reports whether content is an array with a cache marker on one
// of its blocks.
func hasMarkedBlock(content []byte) bool {
	if !bytes.Contains(content, cacheControlKeyBytes) {
		return false
	}
	_, markers, _ := jsonscan.ScanArrayMembers(content, cacheControlKey)
	return slices.ContainsFunc(markers, isCacheMarker)
}

// isCacheMarker is asEphemeralCacheControl for a raw value.
func isCacheMarker(raw []byte) bool {
	var marker interface{}
	if len(raw) == 0 || json.Unmarshal(raw, &marker) != nil {
		return false
	}
	_, ok := asEphemeralCacheControl(marker)
	return ok
}

// markLastBlock is markLastBlockValue for a raw value.
func markLastBlock(raw []byte) ([]byte, bool) {
	var value interface{}
	if len(raw) == 0 || json.Unmarshal(raw, &value) != nil {
		return nil, false
	}
	marked, ok := markLastBlockValue(value)
	if !ok {
		return nil, false
	}
	encoded, err := json.Marshal(marked)
	return encoded, err == nil
}

// asEphemeralCacheControl reports whether v is a well-formed Anthropic
// cache_control marker -- a map with "type":"ephemeral" -- and returns it as
// a map if so. A field literally named "cache_control" is not on its own
// proof of a marker: a tool's JSON Schema can freely declare a parameter
// called "cache_control" (e.g. {"properties":{"cache_control":{"type":
// "string"}}}), and some clients round-trip an empty "{}" placeholder, or an
// explicit "cache_control": null, on every block regardless of whether
// caching was actually requested. Treating either as "the client already
// supplied a marker" would make InjectCacheControl silently skip injecting
// its own marker for a request that never asked for one. Anthropic's
// cache_control object always has "type":"ephemeral" (its only documented
// value, the same one InjectCacheControl itself always writes); requiring
// that match rules out both false-positive shapes. Shared with
// cache_markers.go's countCacheControlMarkers so the two can't drift apart
// on what counts as a marker, which is exactly how this was found: that
// diagnostic's stricter check kept disagreeing with this one's "none" in
// production.
func asEphemeralCacheControl(v interface{}) (map[string]interface{}, bool) {
	cc, ok := v.(map[string]interface{})
	if !ok || cc["type"] != "ephemeral" {
		return nil, false
	}
	return cc, true
}

// markLastBlockValue promotes a string content/system value to a single-element
// text block array carrying cache_control, or marks the last block of an
// existing content-block array. Returns the (possibly new) value and whether
// it was modified.
func markLastBlockValue(value interface{}) (interface{}, bool) {
	switch c := value.(type) {
	case string:
		if c == "" {
			return value, false
		}
		return []interface{}{
			map[string]interface{}{
				"type":          "text",
				"text":          c,
				"cache_control": cacheEphemeral,
			},
		}, true
	case []interface{}:
		if len(c) == 0 {
			return value, false
		}
		last, ok := c[len(c)-1].(map[string]interface{})
		if !ok {
			return value, false
		}
		last["cache_control"] = cacheEphemeral
		return value, true
	}
	return value, false
}
