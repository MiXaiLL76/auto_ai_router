package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// An Anthropic client replays its earlier thinking on every turn, an older
// one and the one of an active tool call; Mistral rejects it in
// thinking_blocks, so each turn's reasoning reaches it in reasoning_content.
func TestProxyRequest_MessagesHistoryReasoningReachesMistralAsReasoningContent(t *testing.T) {
	sent := make(chan []byte, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/openai/v1/chat/completions", r.URL.Path)
		body, _ := io.ReadAll(r.Body)
		sent <- body
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c1","object":"chat.completion","created":1,"model":"mistral-large-4-0",` +
			`"choices":[{"index":0,"message":{"role":"assistant","content":"1173","reasoning_content":"391*3"},"finish_reason":"stop"}],` +
			`"usage":{"prompt_tokens":40,"completion_tokens":5,"total_tokens":45}}`))
	}))
	defer upstream.Close()
	target, err := url.Parse(upstream.URL)
	require.NoError(t, err)

	prx := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{
			Name: "mistral", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.mistral.ai/openai",
			APIKey: "upstream-key", RPM: 100, TPM: -1,
		}).
		WithMasterKey("master-key").
		Build()
	prx.client = &http.Client{Transport: rewriteHostTransport{target: target}}

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, forcedStreamRequest("/v1/messages", `{"model":"mistral-large-4-0","max_tokens":300,`+
		`"tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],"messages":[`+
		`{"role":"user","content":"17*23?"},`+
		`{"role":"assistant","content":[{"type":"thinking","thinking":"17*23=391","signature":""},{"type":"text","text":"391"}]},`+
		`{"role":"user","content":"Weather in Paris?"},`+
		`{"role":"assistant","content":[{"type":"thinking","thinking":"Ask the tool.","signature":""},`+
		`{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},`+
		`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"sunny"}]}]}`))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	var body struct {
		Messages []map[string]any `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(<-sent, &body))
	require.Len(t, body.Messages, 5)
	older, active, toolResult := body.Messages[1], body.Messages[3], body.Messages[4]
	for _, assistant := range []map[string]any{older, active} {
		assert.NotContains(t, assistant, "thinking_blocks")
	}
	assert.Equal(t, "17*23=391", older["reasoning_content"])
	assert.Equal(t, "391", older["content"])
	assert.Equal(t, "Ask the tool.", active["reasoning_content"])
	toolCalls := active["tool_calls"].([]any)
	require.Len(t, toolCalls, 1)
	assert.Equal(t, toolCalls[0].(map[string]any)["id"], toolResult["tool_call_id"])
}
