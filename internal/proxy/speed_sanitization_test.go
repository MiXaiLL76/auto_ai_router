package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSanitizeJSONRequestBodyStripsSpeedMode(t *testing.T) {
	tests := []struct {
		name          string
		body          string
		messagesAPI   bool
		wantStream    bool
		wantTopSpeed  string // top-level value left in the body, "" when absent
		wantExtraBody string // extra_body left in the body, "" when absent
	}{
		{
			name:        "messages",
			body:        `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"speed":"fast"}`,
			messagesAPI: true,
		},
		{
			name:        "streaming messages",
			body:        `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"stream":true,"speed":"fast"}`,
			messagesAPI: true,
			wantStream:  true,
		},
		{
			name: "chat completions",
			body: `{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"}],"speed":"fast"}`,
		},
		{
			name:        "a speed other than standard",
			body:        `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"speed":"turbo"}`,
			messagesAPI: true,
		},
		{
			name:          "extra body",
			body:          `{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"}],"extra_body":{"speed":"fast","keep":1}}`,
			wantExtraBody: `{"keep":1}`,
		},
		{
			name:          "standard at the top level does not hide fast in extra body",
			body:          `{"model":"claude-opus-5-5","messages":[{"role":"user","content":"hello"}],"speed":"standard","extra_body":{"speed":"fast","keep":1}}`,
			wantTopSpeed:  `"standard"`,
			wantExtraBody: `{"keep":1}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := sanitizeAndExtractRequestBody([]byte(tt.body), "application/json", tt.messagesAPI)
			require.NoError(t, err)
			assert.True(t, result.Changed)
			assert.Equal(t, "claude-opus-5-5", result.ModelID)
			assert.Equal(t, tt.wantStream, result.Streaming)

			var body map[string]json.RawMessage
			require.NoError(t, json.Unmarshal(result.Body.Bytes(), &body))
			assert.Equal(t, tt.wantTopSpeed, string(body["speed"]))
			if tt.wantExtraBody == "" {
				assert.NotContains(t, body, "extra_body")
			} else {
				assert.JSONEq(t, tt.wantExtraBody, string(body["extra_body"]))
			}
		})
	}
}

func TestSpeedModeSanitizationKeepsOtherValues(t *testing.T) {
	// 1.25 is OpenAI text-to-speech playback speed.
	values := []string{`"standard"`, `1.25`, `null`, `true`, `{}`}
	for _, value := range values {
		t.Run(value, func(t *testing.T) {
			body := []byte(`{"model":"tts-1","input":"hello","speed":` + value + `,"extra_body":{"speed":` + value + `}}`)
			result, err := sanitizeAndExtractRequestBody(body, "application/json", false)
			require.NoError(t, err)
			assert.False(t, result.Changed)
			assert.Equal(t, body, result.Body.Bytes())
		})
	}
}

func TestSpeedModeSanitizationKeepsNestedSpeed(t *testing.T) {
	body := []byte(`{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"metadata":{"speed":"fast"}}`)
	result, err := sanitizeAndExtractRequestBody(body, "application/json", true)
	require.NoError(t, err)
	assert.False(t, result.Changed)
	assert.Equal(t, body, result.Body.Bytes())
}

func TestProxyRequestNeverForwardsSpeedMode(t *testing.T) {
	const message = `{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"hi"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}`
	const stream = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-opus-5-5\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":1}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"

	tests := []struct {
		name      string
		provider  config.ProviderType
		body      string
		stream    bool
		wantExtra string // extra_body that must reach the upstream, "" when none
	}{
		{name: "Anthropic messages passthrough", provider: config.ProviderTypeAnthropic, body: `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"speed":"fast"}`},
		{name: "Anthropic streaming messages passthrough", provider: config.ProviderTypeAnthropic, body: `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"stream":true,"speed":"fast"}`, stream: true},
		{name: "AIR messages", provider: config.ProviderTypeAIR, body: `{"model":"claude-opus-5-5","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"extra_body":{"speed":"fast","keep":"yes"}}`, wantExtra: `{"keep":"yes"}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var outbound map[string]json.RawMessage
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				// assert, not require: FailNow must not run on the server's goroutine.
				assert.Equal(t, "/v1/messages", r.URL.Path)
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&outbound))
				if tt.stream {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, stream)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, message)
			}))
			defer upstream.Close()

			prx := NewTestProxyBuilder().
				WithSingleCredential("upstream", tt.provider, upstream.URL, "upstream-key").
				WithMasterKey("master-key").
				Build()
			req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(tt.body))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			recorder := httptest.NewRecorder()

			prx.ProxyRequest(recorder, req)

			require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
			require.NotNil(t, outbound, "upstream was not called")
			if tt.stream {
				assert.Contains(t, recorder.Body.String(), "event: message_stop")
			}
			assert.NotContains(t, outbound, "speed")
			if tt.wantExtra == "" {
				assert.NotContains(t, outbound, "extra_body")
			} else {
				require.Contains(t, outbound, "extra_body")
				assert.JSONEq(t, tt.wantExtra, string(outbound["extra_body"]))
			}
		})
	}
}
