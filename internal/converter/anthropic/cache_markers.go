package anthropic

import (
	"bytes"
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// CacheMarkerCounts is how many cache_control markers a request body carries,
// broken down by where they sit -- system/instructions, messages/input, or
// tool definitions -- plus how many specify the 1h extended TTL rather than
// the 5m default. Counts only: no request content is captured.
//
// This exists because CacheControlOutcome (cache_control.go) only ever looks
// at messages/system: a marker on a tool definition (Anthropic supports
// cache_control there too, and the router's own OpenAI->Anthropic tool
// converter already carries one through verbatim, see tools.go's
// convertOpenAIToolsToAnthropic/applyWebSearchOptions) reaches the provider
// and can produce real cache reads/writes while CacheControlOutcome still
// reports "none" -- "none" therefore means "nothing in messages/system", not
// "the client sent nothing at all". CountCacheMarkers answers that more
// precisely by scanning every location cache_control can legally appear in,
// independent of InjectCacheControl's own decision logic.
type CacheMarkerCounts struct {
	System   int
	Messages int
	Tools    int
	// TTL1h is how many of the markers above (across all three locations)
	// specify "ttl":"1h"; the rest are the 5m default (either "ttl":"5m"
	// explicitly, or no ttl field at all).
	TTL1h int
}

// Total is the marker count across all three locations.
func (c CacheMarkerCounts) Total() int {
	return c.System + c.Messages + c.Tools
}

// CountCacheMarkers scans a request body -- Chat Completions, native
// Anthropic Messages, or Responses API shape, whichever it turns out to be
// -- for cache_control markers. It does not need to know which shape it got:
// system prompt and messages travel under different keys per shape
// ("system"/"instructions", "messages"/"input"), so both are checked, and
// within each of the three sections it walks every nested object/array
// looking for a "cache_control" key, which finds a marker regardless of how
// deeply nested the content block, tool definition, or image/file part
// holding it is for that shape. Malformed JSON reports all-zero counts.
//
// Only the three sections are walked, and the only values ever decoded are the
// cache_control objects themselves.
func CountCacheMarkers(body *reqbody.Body) CacheMarkerCounts {
	top := body.Top()
	if top == nil || !body.Contains(cacheControlKey) {
		return CacheMarkerCounts{}
	}
	sysCount, sysTTL1h := countSectionMarkers(firstNonNull(top, "system", "instructions"))
	msgCount, msgTTL1h := countSectionMarkers(firstNonNull(top, "messages", "input"))
	toolsCount, toolsTTL1h := countSectionMarkers(body.Raw("tools"))
	return CacheMarkerCounts{
		System:   sysCount,
		Messages: msgCount,
		Tools:    toolsCount,
		TTL1h:    sysTTL1h + msgTTL1h + toolsTTL1h,
	}
}

const cacheControlKey = "cache_control"

var cacheControlKeyBytes = []byte(cacheControlKey)

// firstNonNull returns the value of top-level key primary, or of fallback
// when primary is absent or null -- the same choice the full decode makes
// with `v := req[primary]; if v == nil { v = req[fallback] }`.
func firstNonNull(top *jsonscan.Top, primary, fallback string) []byte {
	if raw, ok := top.Raw(primary); ok && !jsonscan.IsNull(raw) {
		return raw
	}
	raw, _ := top.Raw(fallback)
	return raw
}

// countSectionMarkers counts the markers in one section (the raw JSON of
// "messages", "system" or "tools"; empty for an absent section). It does not look
// into a cache_control value: such an object never contains another marker.
func countSectionMarkers(section []byte) (count, ttl1h int) {
	if !bytes.Contains(section, cacheControlKeyBytes) {
		return 0, 0
	}
	markers, _ := jsonscan.FindKey(section, cacheControlKey)
	for _, raw := range markers {
		var marker interface{}
		if json.Unmarshal(raw, &marker) != nil {
			continue
		}
		if cc, isMarker := asEphemeralCacheControl(marker); isMarker {
			count++
			if ttl, _ := cc["ttl"].(string); ttl == "1h" {
				ttl1h++
			}
		}
	}
	return count, ttl1h
}
