package anthropic

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

const cacheControlNeedle = `"cache_control"`

// CountCacheMarkersBody is CountCacheMarkers of b.
func CountCacheMarkersBody(b *reqbody.Body) CacheMarkerCounts {
	if !b.Valid() || !b.Contains(cacheControlNeedle) {
		return CacheMarkerCounts{}
	}
	sysCount, sysTTL1h, err := countMarkersInValue(sectionValue(b, "system", "instructions"))
	if err != nil {
		return CacheMarkerCounts{}
	}
	msgCount, msgTTL1h, err := countMarkersInValue(sectionValue(b, "messages", "input"))
	if err != nil {
		return CacheMarkerCounts{}
	}
	tools, _ := b.Field("tools")
	toolsCount, toolsTTL1h, err := countMarkersInValue(tools)
	if err != nil {
		return CacheMarkerCounts{}
	}
	return CacheMarkerCounts{
		System:   sysCount,
		Messages: msgCount,
		Tools:    toolsCount,
		TTL1h:    sysTTL1h + msgTTL1h + toolsTTL1h,
	}
}

// sectionValue returns the member name of b, or fallback when name is absent or null.
func sectionValue(b *reqbody.Body, name, fallback string) jsontext.Value {
	if v, ok := b.Field(name); ok && v.Kind() != 'n' {
		return v
	}
	v, _ := b.Field(fallback)
	return v
}

// countMarkersInValue is countCacheControlMarkers over the raw value v.
func countMarkersInValue(v jsontext.Value) (count, ttl1h int, err error) {
	if len(v) == 0 || !bytes.Contains(v, []byte(cacheControlNeedle)) {
		return 0, 0, nil
	}
	return walkCacheMarkers(newMarkerDecoder(v))
}

func walkCacheMarkers(dec *jsontext.Decoder) (count, ttl1h int, err error) {
	switch dec.PeekKind() {
	case '{':
		if _, err := dec.ReadToken(); err != nil {
			return 0, 0, err
		}
		var marker jsontext.Value
		for dec.PeekKind() != '}' {
			name, err := dec.ReadToken()
			if err != nil {
				return 0, 0, err
			}
			if name.String() == "cache_control" {
				value, err := dec.ReadValue()
				if err != nil {
					return 0, 0, err
				}
				marker = bytes.Clone(value)
				continue
			}
			c, h, err := walkCacheMarkers(dec)
			if err != nil {
				return 0, 0, err
			}
			count += c
			ttl1h += h
		}
		if _, err := dec.ReadToken(); err != nil {
			return 0, 0, err
		}
		if cc, ok := ephemeralMarker(marker); ok {
			count++
			if ttl, _ := cc["ttl"].(string); ttl == "1h" {
				ttl1h++
			}
		}
		return count, ttl1h, nil
	case '[':
		if _, err := dec.ReadToken(); err != nil {
			return 0, 0, err
		}
		for dec.PeekKind() != ']' {
			c, h, err := walkCacheMarkers(dec)
			if err != nil {
				return 0, 0, err
			}
			count += c
			ttl1h += h
		}
		if _, err := dec.ReadToken(); err != nil {
			return 0, 0, err
		}
		return count, ttl1h, nil
	default:
		return 0, 0, dec.SkipValue()
	}
}

// ephemeralMarker is asEphemeralCacheControl of the raw value v.
func ephemeralMarker(v jsontext.Value) (map[string]interface{}, bool) {
	if len(v) == 0 || v.Kind() != '{' {
		return nil, false
	}
	var cc interface{}
	if err := json.Unmarshal(v, &cc); err != nil {
		return nil, false
	}
	return asEphemeralCacheControl(cc)
}

// ClientSuppliedCacheControlBody reports whether b already carries a cache_control marker that InjectCacheControlOutcome would keep.
func ClientSuppliedCacheControlBody(b *reqbody.Body) bool {
	if !b.Valid() || !b.Contains(cacheControlNeedle) {
		return false
	}
	if messages, ok := b.Field("messages"); ok && messages.Kind() == '[' && messagesHaveCacheControl(messages) {
		return true
	}
	system, ok := b.Field("system")
	return ok && system.Kind() == '[' && blocksHaveCacheControl(system)
}

// messagesHaveCacheControl is hasAnyCacheControl over a raw message array.
func messagesHaveCacheControl(messages jsontext.Value) bool {
	if !bytes.Contains(messages, []byte(cacheControlNeedle)) {
		return false
	}
	dec := newMarkerDecoder(messages)
	if tok, err := dec.ReadToken(); err != nil || tok.Kind() != '[' {
		return false
	}
	for dec.PeekKind() != ']' {
		if dec.PeekKind() != '{' {
			if dec.SkipValue() != nil {
				return false
			}
			continue
		}
		fields, err := readMembers(dec, "role", "cache_control", "content")
		if err != nil {
			return false
		}
		if role := fields[0]; role.Kind() == '"' && jsonString(role) == "tool" {
			if _, ok := ephemeralMarker(fields[1]); ok {
				return true
			}
		}
		if content := fields[2]; len(content) > 0 && content.Kind() == '[' && blocksHaveCacheControl(content) {
			return true
		}
	}
	return false
}

// blocksHaveCacheControl is contentHasCacheControl over a raw content block array.
func blocksHaveCacheControl(content jsontext.Value) bool {
	if !bytes.Contains(content, []byte(cacheControlNeedle)) {
		return false
	}
	dec := newMarkerDecoder(content)
	if tok, err := dec.ReadToken(); err != nil || tok.Kind() != '[' {
		return false
	}
	for dec.PeekKind() != ']' {
		if dec.PeekKind() != '{' {
			if dec.SkipValue() != nil {
				return false
			}
			continue
		}
		fields, err := readMembers(dec, "cache_control")
		if err != nil {
			return false
		}
		if _, ok := ephemeralMarker(fields[0]); ok {
			return true
		}
	}
	return false
}

func newMarkerDecoder(v jsontext.Value) *jsontext.Decoder {
	return jsontext.NewDecoder(bytes.NewBuffer(v), jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true))
}

// readMembers reads the object at dec and returns copies of the last values of names: nil when absent, or large without a marker.
func readMembers(dec *jsontext.Decoder, names ...string) ([]jsontext.Value, error) {
	out := make([]jsontext.Value, len(names))
	if _, err := dec.ReadToken(); err != nil {
		return nil, err
	}
	for dec.PeekKind() != '}' {
		tok, err := dec.ReadToken()
		if err != nil {
			return nil, err
		}
		name := tok.String()
		value, err := dec.ReadValue()
		if err != nil {
			return nil, err
		}
		for i, want := range names {
			if name == want {
				out[i] = nil
				if len(value) <= 256 || bytes.Contains(value, []byte(cacheControlNeedle)) {
					out[i] = bytes.Clone(value)
				}
			}
		}
	}
	if _, err := dec.ReadToken(); err != nil {
		return nil, err
	}
	return out, nil
}

// jsonString returns the unquoted JSON string v, "" when it is not one.
func jsonString(v jsontext.Value) string {
	var s string
	if json.Unmarshal(v, &s) != nil {
		return ""
	}
	return s
}
