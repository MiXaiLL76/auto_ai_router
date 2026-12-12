package anthropic

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

var markerBodies = []string{
	`{"model":"test-claude","messages":[{"role":"user","content":"hi"}]}`,
	`{"model":"test-claude","system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral","ttl":"1h"}}]}]}`,
	`{"model":"test-claude","system":null,"instructions":[{"cache_control":{"type":"ephemeral"}}],"messages":null,"input":[{"content":[{"cache_control":{"type":"ephemeral","ttl":"1h"}}]}]}`,
	`{"model":"test-claude","messages":[{"role":"tool","tool_call_id":"t","content":"x","cache_control":{"type":"ephemeral"}}]}`,
	`{"model":"test-claude","messages":[{"role":"user","cache_control":{"type":"ephemeral"},"content":"x"}]}`,
	`{"model":"test-claude","messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{}}]},{"role":"user","content":[{"type":"text","cache_control":null}]}]}`,
	`{"model":"test-claude","tools":[{"type":"function","function":{"name":"f","parameters":{"properties":{"cache_control":{"type":"string"}}}},"cache_control":{"type":"ephemeral","ttl":"1h"}}],"messages":[]}`,
	`{"model":"test-claude","messages":[{"role":"user","content":[{"type":"tool_result","content":[{"type":"text","text":"x","cache_control":{"type":"ephemeral"}}]}]}]}`,
	`{"model":"test-claude","messages":["text",1,{"role":"user","content":[1,"a",{"cache_control":{"type":"ephemeral"}}]}]}`,
	`{"model":"test-claude","system":"plain \"cache_control\" text","messages":[{"role":"assistant","content":"y"}]}`,
	`{"model":"test-claude","messages":[{"role":"user","content":[{"cache_control":{"type":"ephemeral","cache_control":{"type":"ephemeral"}}}]}]}`,
	`{"model":"test-claude","messages":[{"role":"user","content":[{"cache_control":{"type":"ephemeral"},"cache_control":{"type":"other"}}]}]}`,
	`{"model":"test-claude","messages":[{"role":"user","content":[{"cache_control":{"type":"ephemeral"}}]}]}`,
	`{"model":"test-claude","messages":[{"role":"user","content":"x"}],"system":[{"text":"s","cache_control":{"type":"ephemeral"}}]}`,
	`{"messages":[{"role":"user","content":[{"cache_control":{"type":"ephemeral"}}]}],"x":1e999}`,
	`[{"cache_control":{"type":"ephemeral"}}]`,
	`{"messages":[{"cache_control":{"type":"ephemeral"}}]`,
	``,
	`null`,
}

var markerEdgeSeeds = []string{
	``, `null`, `[]`, `{`, `{"messages":[}`, `{} trailing`,
	`{}`,
	`{"messages":[{"role":"user","content":"hi"}]}`,
	`{"messages":[{"role":"user","content":"the text cache_control is not a key"}]}`,
	`{"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}}]}]}`,
	`{"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral","ttl":"1h"}}]}]}`,
	`{"messages":[{"content":[{"cache_control":{"type":"ephemeral","ttl":"5m"}},{"cache_control":{"type":"ephemeral","ttl":"1h"}}]}]}`,
	`{"system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}],"messages":[],"tools":[{"name":"t","cache_control":{"type":"ephemeral","ttl":"1h"}}]}`,
	`{"system":"plain","instructions":[{"cache_control":{"type":"ephemeral"}}]}`,
	`{"system":null,"instructions":[{"cache_control":{"type":"ephemeral"}}]}`,
	`{"instructions":[{"cache_control":{"type":"ephemeral"}}],"input":[{"content":[{"cache_control":{"type":"ephemeral"}}]}]}`,
	`{"messages":null,"input":[{"cache_control":{"type":"ephemeral"}}]}`,
	`{"messages":[],"input":[{"cache_control":{"type":"ephemeral"}}]}`,
	`{"messages":[{"cache_control":{"type":"persistent"}},{"cache_control":"ephemeral"},{"cache_control":null},{"cache_control":[{"type":"ephemeral"}]}]}`,
	`{"tools":[{"function":{"parameters":{"properties":{"cache_control":{"type":"string"}}}}}]}`,
	`{"tools":[{"function":{"parameters":{"properties":{"cache_control":{"type":"ephemeral"}}}}}]}`,
	`{"messages":[{"cache_control":{"type":"ephemeral","cache_control":{"type":"ephemeral"},"x":[{"cache_control":{"type":"ephemeral"}}]}}]}`,
	`{"metadata":{"cache_control":{"type":"ephemeral"}},"cache_control":{"type":"ephemeral"},"messages":[]}`,
	`{"messages":[{"cache_control":{"type":"ephemeral"}}]}`,
	`{"messages":[{"cache_control":{"type":"ephemeral","ttl":"1h"}}]}`,
	`{"messages":[{"cache_control":{"type":"ephemeral"}}]}`,
	`{"messages":[{"cache_control":{"type":"ephemeral"},"cache_control":{"type":"other"}}]}`,
	`{"messages":[{"cache_control":{"type":"other"},"cache_control":{"type":"ephemeral","ttl":"1h"}}]}`,
	`{"messages":[{"a":{"cache_control":{"type":"ephemeral"}},"a":{"x":1}}]}`,
	`{"messages":[{"cache_control":{"type":"ephemeral"}}],"messages":[]}`,
	`{"messages":[],"messages":[{"cache_control":{"type":"ephemeral"}}]}`,
	`{"messages":"cache_control","system":7,"tools":true}`,
	`{"messages":{"cache_control":{"type":"ephemeral"},"nested":{"cache_control":{"type":"ephemeral"}}}}`,
	`{"messages":[{"n":1e999,"cache_control":{"type":"ephemeral"}}]}`,
	`{"messages":[{"cache_control":{"type":"ephemeral","n":1e999}}]}`,
	`{"messages":[{"n":1e308,"m":-0.0e-400,"cache_control":{"type":"ephemeral"}}]}`,
	"{\"messages\":[{\"text\":\"\xff\xfe\",\"cache_control\":{\"type\":\"ephemeral\"}}]}",
	`{"messages":[{"cache_control":{"type":"ephemeral"}}` + strings.Repeat(`,{"content":"x"}`, 50) + `]}`,
}

func TestCountCacheMarkersBodyMatchesCountCacheMarkers(t *testing.T) {
	for _, body := range append(slices.Clone(markerBodies), markerEdgeSeeds...) {
		checkMarkerBody(t, []byte(body))
	}
}

func FuzzCacheMarkersBody(f *testing.F) {
	for _, body := range append(slices.Clone(markerBodies), markerEdgeSeeds...) {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		checkMarkerBody(t, body)
	})
}

// checkMarkerBody compares the Body marker functions on a view of body with their []byte counterparts on the bytes the view holds.
func checkMarkerBody(t *testing.T, body []byte) {
	t.Helper()
	b := reqbody.FromBytes(bytes.Clone(body), nil)
	view := b.Bytes()
	var probe any
	if b.Valid() && json.Unmarshal(view, &probe) != nil {
		return
	}
	if got, want := CountCacheMarkersBody(b), CountCacheMarkers(view); got != want {
		t.Fatalf("CountCacheMarkersBody(%s) = %+v, want %+v", body, got, want)
	}
	_, outcome := InjectCacheControlOutcome(view)
	if got, want := ClientSuppliedCacheControlBody(b), outcome == CacheControlClientSupplied; got != want {
		t.Fatalf("ClientSuppliedCacheControlBody(%s) = %v, want %v", body, got, want)
	}
}
