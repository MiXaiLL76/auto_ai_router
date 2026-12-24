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

// claudeCodeTurn is the shape Claude Code sends in the middle of a tool loop:
// markers on the system prompt and the last block, and context_management.
const claudeCodeTurn = `{"model":"shared","max_tokens":300,` +
	`"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},` +
	`"system":[{"type":"text","text":"You are Claude Code."},{"type":"text","text":"Be brief.","cache_control":{"type":"ephemeral"}}],` +
	`"tools":[{"name":"set_header","input_schema":{"type":"object","properties":{"cache_control":{"type":"string"}}}}],` +
	`"messages":[{"role":"user","content":[{"type":"text","text":"Set it"}]},` +
	`{"role":"assistant","content":[{"type":"text","text":"Setting"},{"type":"tool_use","id":"toolu_1","name":"set_header","input":{"cache_control":"no-store"}}]},` +
	`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"done","cache_control":{"type":"ephemeral"}}]}]}`

func TestProxyRequest_ClaudeCodeTurnReachesMistralWithoutMarkers(t *testing.T) {
	sent := make(chan []byte, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/openai/v1/chat/completions", r.URL.Path)
		body, _ := io.ReadAll(r.Body)
		sent <- body
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","created":1,"model":"shared",`+
			`"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":40,"completion_tokens":5,"total_tokens":45,"prompt_tokens_details":{"cached_tokens":32}}}`)
	}))
	defer upstream.Close()
	target, err := url.Parse(upstream.URL)
	require.NoError(t, err)
	prx := NewTestProxyBuilder().
		WithSingleCredential("mistral", config.ProviderTypeOpenAI, "https://api.mistral.ai/openai", "upstream-key").
		WithMasterKey("master-key").
		Build()
	prx.client = &http.Client{Transport: rewriteHostTransport{target: target}}

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, forcedStreamRequest("/v1/messages", claudeCodeTurn))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.Len(t, sent, 1)
	assert.Contains(t, w.Body.String(), `"cache_read_input_tokens":32`)
	assert.JSONEq(t, `{"model":"shared","max_tokens":300,`+
		`"tools":[{"type":"function","function":{"name":"set_header","parameters":{"type":"object","properties":{"cache_control":{"type":"string"}}}}}],`+
		`"messages":[{"role":"system","content":[{"type":"text","text":"You are Claude Code."},{"type":"text","text":"Be brief."}]},`+
		`{"role":"user","content":[{"type":"text","text":"Set it"}]},`+
		`{"role":"assistant","content":"Setting","tool_calls":[{"id":"toolu_1","type":"function","function":{"name":"set_header","arguments":"{\"cache_control\":\"no-store\"}"}}]},`+
		`{"role":"tool","tool_call_id":"toolu_1","content":"done"}]}`, string(<-sent))
}

// Mistral's clean-up belongs to its own attempt: when Mistral fails, the
// Anthropic credential that takes over gets what the client sent.
func TestProxyRequest_RetryAfterMistralKeepsClientMarkers(t *testing.T) {
	sent := make(chan []byte, 4)
	paths := make(chan string, 4)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths <- r.URL.Path
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/openai/v1/chat/completions" {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"message":"unavailable","type":"server_error"}}`)
			return
		}
		body, _ := io.ReadAll(r.Body)
		sent <- body
		_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":3}}`)
	}))
	defer upstream.Close()
	target, err := url.Parse(upstream.URL)
	require.NoError(t, err)
	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "mistral", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.mistral.ai/openai", APIKey: "k1", RPM: 100, TPM: -1},
		config.CredentialConfig{Name: "claude", Type: config.ProviderTypeAnthropic, BaseURL: "https://api.anthropic.com", APIKey: "k2", Priority: 1, RPM: 100, TPM: -1},
	).WithMasterKey("master-key").WithMaxProviderRetries(2).Build()
	prx.client = &http.Client{Transport: rewriteHostTransport{target: target}}

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, forcedStreamRequest("/v1/messages", claudeCodeTurn))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.Len(t, paths, 2)
	assert.Equal(t, "/openai/v1/chat/completions", <-paths)
	assert.Equal(t, "/v1/messages", <-paths)
	var got, want map[string]any
	require.NoError(t, json.Unmarshal(<-sent, &got))
	require.NoError(t, json.Unmarshal([]byte(claudeCodeTurn), &want))
	for _, field := range []string{"system", "messages", "tools", "context_management"} {
		assert.Equal(t, want[field], got[field], field)
	}
}
