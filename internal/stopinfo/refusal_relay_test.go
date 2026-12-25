package stopinfo

import (
	"encoding/json"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter/publicrefusal"
	"github.com/stretchr/testify/assert"
)

// chatRefusalChunk is the chunk AIR's Chat adapter sends for an Anthropic
// refusal; another AIR in front of it only ever sees this text.
func chatRefusalChunk(t *testing.T, text string) []byte {
	t.Helper()
	b, err := json.Marshal(map[string]any{
		"object":  "chat.completion.chunk",
		"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"refusal": text}, "finish_reason": nil}},
	})
	assert.NoError(t, err)
	return b
}

const chatContentFilterFinish = `{"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"content_filter"}]}`

func TestObservePayload_RelayedAnthropicRefusal(t *testing.T) {
	for _, tc := range []struct {
		name, text, wantReason, wantCategory string
	}{
		{"cyber", publicrefusal.Message("cyber"), "refusal", "cyber"},
		{"bio", publicrefusal.Message("bio"), "refusal", "bio"},
		{"null category", publicrefusal.Unknown, "refusal", ""},
		{"cryptanalysis", publicrefusal.Message("cryptanalysis"), "refusal", "cryptanalysis"},
		{"unpublished category", publicrefusal.Message("chem"), "refusal", publicrefusal.UnrecognizedCategory},
		// An OpenAI model's own refusal is not an Anthropic refusal.
		{"foreign refusal text", "I'm sorry, I can't help with that.", "content_filter", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sink := New()
			sink.ObservePayload(chatRefusalChunk(t, tc.text))
			sink.ObservePayload([]byte(chatContentFilterFinish))
			info := sink.Snapshot()
			assert.Equal(t, "content_filter", info.FinishReason)
			assert.Equal(t, tc.wantReason, info.ProviderStopReason)
			assert.Equal(t, tc.wantCategory, info.StopCategory)
		})
	}
}

func TestObservePayload_NullRefusalIsIgnored(t *testing.T) {
	sink := New()
	sink.ObservePayload([]byte(`{"choices":[{"index":0,"delta":{"content":"hi","refusal":null},"finish_reason":null}]}`))
	assert.Equal(t, Info{}, sink.Snapshot())
}

func TestObserveBody_RelayedAnthropicRefusal(t *testing.T) {
	refusal := `"refusal":` + mustJSON(t, publicrefusal.Message("general_harms"))
	for name, field := range map[string]string{
		"native":         refusal,
		"litellm compat": `"provider_specific_fields":{` + refusal + `}`,
	} {
		t.Run(name, func(t *testing.T) {
			sink := New()
			sink.ObserveBody([]byte(`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":null,` +
				field + `},"finish_reason":"content_filter"}]}`))
			info := sink.Snapshot()
			assert.Equal(t, "refusal", info.ProviderStopReason)
			assert.Equal(t, "general_harms", info.StopCategory)
		})
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	assert.NoError(t, err)
	return string(b)
}

// AIR's Responses adapter relays a refusal as a refusal content part of an
// incomplete response.
func TestObservePayload_RelayedResponsesRefusal(t *testing.T) {
	for _, tc := range []struct{ text, wantReason, wantCategory string }{
		{publicrefusal.Message("cyber"), "refusal", "cyber"},
		{publicrefusal.Unknown, "refusal", ""},
		{publicrefusal.Message("chem"), "refusal", publicrefusal.UnrecognizedCategory},
		{"I can't help with that.", "incomplete", "content_filter"},
	} {
		sink := New()
		sink.ObservePayload([]byte(`{"type":"response.incomplete","response":{"id":"resp_1","status":"incomplete",` +
			`"incomplete_details":{"reason":"content_filter"},"output":[{"type":"message","role":"assistant",` +
			`"content":[{"type":"refusal","refusal":` + mustJSON(t, tc.text) + `}]}]}}`))
		info := sink.Snapshot()
		assert.Equal(t, tc.wantReason, info.ProviderStopReason, tc.text)
		assert.Equal(t, tc.wantCategory, info.StopCategory, tc.text)
	}
}

// AIR's Messages adapter relays an unpublished category as null details with
// the Unrecognized explanation; it must not read as a null category.
func TestObservePayload_RelayedMessagesUnrecognizedCategory(t *testing.T) {
	sink := New()
	sink.ObservePayload([]byte(`{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":` +
		mustJSON(t, publicrefusal.Details("chem")) + `},"usage":{"output_tokens":0}}`))
	assert.Equal(t, publicrefusal.UnrecognizedCategory, sink.Snapshot().StopCategory)

	sink = New()
	sink.ObservePayload([]byte(`{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":` +
		mustJSON(t, publicrefusal.Details("")) + `},"usage":{"output_tokens":0}}`))
	assert.Equal(t, "", sink.Snapshot().StopCategory)
	assert.Equal(t, "refusal", sink.Snapshot().ProviderStopReason)
}
