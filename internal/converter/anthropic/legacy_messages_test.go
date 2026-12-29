package anthropic

import (
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// Previous, whole-body implementations of the rules: the reference in tests.

// injectCacheControlDecode is injectCacheControl by decoding the whole body
// and encoding it again.
func injectCacheControlDecode(body []byte) ([]byte, CacheControlOutcome) {
	var req map[string]interface{}
	if err := json.Unmarshal(body, &req); err != nil {
		return body, CacheControlNone
	}

	messages, _ := req["messages"].([]interface{})
	hasSystemField := req["system"] != nil
	if len(messages) == 0 && !hasSystemField {
		return body, CacheControlNone
	}

	if hasAnyCacheControl(messages) || contentHasCacheControl(req["system"]) {
		return body, CacheControlClientSupplied
	}

	modified := hasSystemField && markSystemField(req)

	for _, msg := range messages {
		m, ok := msg.(map[string]interface{})
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		if role == "system" || role == "developer" {
			if markLastContentBlock(m) {
				modified = true
			}
		}
	}

	// Collect user message indices; mark the second-to-last one (history boundary).
	var userIdxs []int
	for i, msg := range messages {
		m, ok := msg.(map[string]interface{})
		if !ok {
			continue
		}
		if role, _ := m["role"].(string); role == "user" {
			userIdxs = append(userIdxs, i)
		}
	}
	if len(userIdxs) >= 2 {
		histMsg, ok := messages[userIdxs[len(userIdxs)-2]].(map[string]interface{})
		if ok && markLastContentBlock(histMsg) {
			modified = true
		}
	}

	if !modified {
		return body, CacheControlNone
	}

	result, err := json.Marshal(req)
	if err != nil {
		return body, CacheControlNone
	}
	return result, CacheControlRouterInjected
}

// countCacheMarkersFullDecode is the reference implementation: decode the
// whole body and walk the decoded value.
func countCacheMarkersFullDecode(body []byte) CacheMarkerCounts {
	var req map[string]interface{}
	if err := json.Unmarshal(body, &req); err != nil {
		return CacheMarkerCounts{}
	}

	systemSrc := req["system"]
	if systemSrc == nil {
		systemSrc = req["instructions"] // Responses API's equivalent field
	}
	messagesSrc := req["messages"]
	if messagesSrc == nil {
		messagesSrc = req["input"] // Responses API's equivalent field
	}

	sysCount, sysTTL1h := countCacheControlMarkers(systemSrc)
	msgCount, msgTTL1h := countCacheControlMarkers(messagesSrc)
	toolsCount, toolsTTL1h := countCacheControlMarkers(req["tools"])

	return CacheMarkerCounts{
		System:   sysCount,
		Messages: msgCount,
		Tools:    toolsCount,
		TTL1h:    sysTTL1h + msgTTL1h + toolsTTL1h,
	}
}

// normalizeMessagesForPassthroughDecode applies the same rules by decoding
// the whole body and encoding it again.
func normalizeMessagesForPassthroughDecode(body []byte, model string, isRealAnthropicBackend bool, profile *config.MessagesReasoning) ([]byte, error) {
	var request map[string]interface{}
	if err := json.Unmarshal(body, &request); err != nil {
		return nil, converterutil.RequestJSONValidationError(err)
	}
	if err := normalizePassthroughFields(request, model, isRealAnthropicBackend, profile); err != nil {
		return nil, err
	}
	return json.Marshal(request)
}

// hasAnyCacheControl reports whether a message's content or a tool result
// message already carries a cache marker.
func hasAnyCacheControl(messages []interface{}) bool {
	for _, msg := range messages {
		m, ok := msg.(map[string]interface{})
		if !ok {
			continue
		}
		if m["role"] == "tool" {
			if _, ok := asEphemeralCacheControl(m["cache_control"]); ok {
				return true
			}
		}
		if contentHasCacheControl(m["content"]) {
			return true
		}
	}
	return false
}

func contentHasCacheControl(content interface{}) bool {
	blocks, ok := content.([]interface{})
	if !ok {
		return false
	}
	for _, block := range blocks {
		b, ok := block.(map[string]interface{})
		if ok {
			if _, isMarker := asEphemeralCacheControl(b["cache_control"]); isMarker {
				return true
			}
		}
	}
	return false
}

// markSystemField adds cache_control to the last block of a native Anthropic
// Messages API request's top-level "system" field (string or content-block array).
func markSystemField(req map[string]interface{}) bool {
	newSystem, ok := markLastBlockValue(req["system"])
	if ok {
		req["system"] = newSystem
	}
	return ok
}

// markLastContentBlock adds cache_control to the last block of a message's content.
// String content is promoted to a single-element text block array so the marker
// survives the OpenAI→Anthropic conversion.
func markLastContentBlock(msg map[string]interface{}) bool {
	newContent, ok := markLastBlockValue(msg["content"])
	if ok {
		msg["content"] = newContent
	}
	return ok
}

// countCacheControlMarkers walks v (expected to be a map or slice, or
// nil/anything else for an absent section) depth-first, counting every
// "cache_control" key it finds and, among those, how many carry "ttl":"1h".
// It does not recurse into a cache_control value's own fields -- that object
// (e.g. {"type":"ephemeral","ttl":"1h"}) never contains a nested marker, so
// skipping it is a pure (tiny) efficiency, not a correctness requirement.
func countCacheControlMarkers(v interface{}) (count, ttl1h int) {
	switch t := v.(type) {
	case map[string]interface{}:
		// See asEphemeralCacheControl (cache_control.go) for why a field
		// literally named "cache_control" isn't on its own proof of a
		// marker, and why this same check is shared with InjectCacheControl's
		// own client-supplied detection.
		if cc, ok := asEphemeralCacheControl(t["cache_control"]); ok {
			count++
			if ttl, _ := cc["ttl"].(string); ttl == "1h" {
				ttl1h++
			}
		}
		for key, val := range t {
			if key == "cache_control" {
				continue
			}
			c, h := countCacheControlMarkers(val)
			count += c
			ttl1h += h
		}
	case []interface{}:
		for _, item := range t {
			c, h := countCacheControlMarkers(item)
			count += c
			ttl1h += h
		}
	}
	return count, ttl1h
}
