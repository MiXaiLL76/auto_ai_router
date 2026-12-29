package converterutil

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/mixaill76/auto_ai_router/internal/reqbody/bodytest"
)

var signedHistories = []string{
	`{"messages":[{"role":"assistant","content":"a","provider_specific_fields":{"thought_signatures":[{"signature":"c2ln"}]},"tool_calls":[{"id":"c1__thought__c2ln","type":"function","function":{"name":"f","arguments":"{}"},"provider_specific_fields":{"thought_signature":"c2ln"}}]},{"role":"tool","tool_call_id":"c1__thought__c2ln","content":"ok"}]}`,
	`{"messages":[{"provider_specific_fields":{"thought_signatures":[],"other":1},"role":"assistant"},{"role":"assistant","tool_calls":[{"provider_specific_fields":{"skip_thought_signature_validator":true,"x":[1]},"id":"c1"}]}]}`,
	`{"input":[{"type":"message","role":"assistant","content":[{"thought_signature":"c2ln","type":"output_text","text":"t"},{"type":"output_text","text":"t","thought_signature":"c2ln"}]},{"call_id":"c1__thought__x","type":"function_call","id":"fc_1"},{"type":"function_call_output","call_id":"c1__thought__x","output":"thought_signature"}]}`,
	`{"messages":[{"content":[{"id":"c1__thought__x","type":"tool_use","input":{"id":"a__thought__b","call_id":"a__thought__b"}},{"tool_use_id":"c1__thought__x","type":"tool_result"}]}],"max_tokens":9007199254740993,"id":"a__thought__b"}`,
	` { "tool_call_id" : "a<b>__thought__x" , "content" : [ { "thought_signature" : 1 , "type" : "output_text" } ] } `,
	`{"tool_calls":{"id":{"call_id":"c1__thought__x"},"provider_specific_fields":"thought_signature"}}`,
	`{"messages":[{"thought_signature":}]}`,
}

func TestThoughtSignatureStripMatchesDecoding(t *testing.T) {
	for _, body := range signedHistories {
		requireSameStrip(t, []byte(body))
	}
}

func TestThoughtSignatureStripKeepsOtherBytes(t *testing.T) {
	body := `{ "z":1.50, "messages":[{"role":"tool","tool_call_id":"c1__thought__x","content":"<\u003e>"}],"a":2 }`
	want := `{ "z":1.50, "messages":[{"role":"tool","tool_call_id":"c1","content":"<\u003e>"}],"a":2 }`
	assert.Equal(t, want, string(bodytest.OnBytes(StripHistoryThoughtSignatures)([]byte(body))))
}

func TestThoughtSignatureStripKeepsToolData(t *testing.T) {
	body := `{"input":[{"type":"function_call_output","call_id":"c1__thought__x","output":{"call_id":"ticket__thought__archive"}}]}`
	want := `{"input":[{"type":"function_call_output","call_id":"c1","output":{"call_id":"ticket__thought__archive"}}]}`
	assert.Equal(t, want, string(bodytest.OnBytes(StripHistoryThoughtSignatures)([]byte(body))))
}

func TestThoughtSignatureStripNestedMetadataIsLinear(t *testing.T) {
	nested := `"` + strings.Repeat("x", 1<<20) + `"`
	for range 1000 {
		nested = `{"type":"function_call","provider_specific_fields":{"thought_signature":"x","extra":` + nested + `}}`
	}
	body := []byte(nested)
	allocated := testing.Benchmark(func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			bodytest.OnBytes(StripHistoryThoughtSignatures)(body)
		}
	}).AllocedBytesPerOp()
	assert.Less(t, allocated, int64(4*len(body)))
}

func FuzzThoughtSignatureStrip(f *testing.F) {
	for _, body := range signedHistories {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		if bytes.IndexByte(body, '\\') >= 0 {
			t.Skip("the reference looks for the markers in the escaped text")
		}
		requireSameStrip(t, body)
	})
}

func requireSameStrip(t *testing.T, body []byte) {
	t.Helper()
	for _, stripText := range []bool{false, true} {
		want := body
		if cleaned, changed, err := stripThoughtSignaturesByDecoding(body, "", stripText); err == nil && changed {
			want = cleaned
		}
		got := stripThoughtSignatures(reqbody.Parse(body), stripText).Bytes()
		if !json.Valid(body) {
			require.Equal(t, string(body), string(got))
			continue
		}
		require.Equal(t, decodeWithNumbers(t, want), decodeWithNumbers(t, got), "%s", body)
	}
}

func decodeWithNumbers(t *testing.T, body []byte) any {
	t.Helper()
	decoder := json.NewDecoder(bytes.NewReader(body))
	decoder.UseNumber()
	var value any
	require.NoError(t, decoder.Decode(&value), "%s", body)
	return value
}

// stripThoughtSignaturesByDecoding is the reference: the same edits made on decoded objects.
func stripThoughtSignaturesByDecoding(raw []byte, parent string, stripText bool) ([]byte, bool, error) {
	if !bytes.Contains(raw, []byte(ThoughtSignatureSeparator)) &&
		!bytes.Contains(raw, []byte("thought_signature")) {
		return raw, false, nil
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return raw, false, nil
	}
	switch trimmed[0] {
	case '{':
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(raw, &fields); err != nil {
			return nil, false, err
		}
		var itemType string
		_ = json.Unmarshal(fields["type"], &itemType)
		isToolCall := parent == "tool_calls" || itemType == "function_call" || itemType == "tool_use"
		changed := false
		for key, value := range fields {
			if stripText && parent == "content" && itemType == "output_text" && key == "thought_signature" {
				delete(fields, key)
				changed = true
				continue
			}
			isCallID := key == "tool_call_id" || key == "call_id" || key == "tool_use_id" || (key == "id" && isToolCall)
			if isCallID {
				var id string
				if json.Unmarshal(value, &id) == nil {
					if base, _, found := strings.Cut(id, ThoughtSignatureSeparator); found {
						fields[key], _ = json.Marshal(base)
						changed = true
					}
				}
				continue
			}
			if key == "provider_specific_fields" && (isToolCall || (stripText && parent == "messages")) {
				var metadata map[string]json.RawMessage
				if json.Unmarshal(value, &metadata) == nil {
					originalSize := len(metadata)
					_, signature := metadata["thought_signature"]
					_, skip := metadata["skip_thought_signature_validator"]
					_, textSignatures := metadata["thought_signatures"]
					if isToolCall && (signature || skip) {
						delete(metadata, "thought_signature")
						delete(metadata, "skip_thought_signature_validator")
					}
					if stripText && parent == "messages" && textSignatures {
						delete(metadata, "thought_signatures")
					}
					if len(metadata) != originalSize {
						if len(metadata) == 0 {
							delete(fields, key)
						} else {
							fields[key], _ = json.Marshal(metadata)
						}
						changed = true
					}
				}
				continue
			}
			if holdsNoHistory([]byte(key)) {
				continue
			}
			cleaned, childChanged, err := stripThoughtSignaturesByDecoding(value, key, stripText)
			if err != nil {
				return nil, false, err
			}
			if childChanged {
				fields[key] = cleaned
				changed = true
			}
		}
		if !changed {
			return raw, false, nil
		}
		cleaned, err := json.Marshal(fields)
		return cleaned, true, err
	case '[':
		var items []json.RawMessage
		if err := json.Unmarshal(raw, &items); err != nil {
			return nil, false, err
		}
		changed := false
		for i, item := range items {
			cleaned, childChanged, err := stripThoughtSignaturesByDecoding(item, parent, stripText)
			if err != nil {
				return nil, false, err
			}
			if childChanged {
				items[i] = cleaned
				changed = true
			}
		}
		if !changed {
			return raw, false, nil
		}
		cleaned, err := json.Marshal(items)
		return cleaned, true, err
	default:
		return raw, false, nil
	}
}
