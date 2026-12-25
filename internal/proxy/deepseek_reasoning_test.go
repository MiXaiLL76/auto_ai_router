package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
)

func TestDeepSeekToolLoopGetsReasoningContent(t *testing.T) {
	cases := []struct {
		name, path, body string
	}{
		{"chat", "/v1/chat/completions", `{"model":"deepseek-chat","messages":[` +
			`{"role":"user","content":"hi"},` +
			`{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
			`{"role":"tool","tool_call_id":"call_1","content":"ok"}]}`},
		{"messages", "/v1/messages", `{"model":"deepseek-chat","max_tokens":64,"messages":[` +
			`{"role":"user","content":"hi"},` +
			`{"role":"assistant","content":[{"type":"tool_use","id":"call_1","name":"f","input":{}}]},` +
			`{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"ok"}]}]}`},
		{"responses", "/v1/responses", `{"model":"deepseek-chat","input":[` +
			`{"role":"user","content":"hi"},` +
			`{"type":"function_call","call_id":"call_1","name":"f","arguments":"{}"},` +
			`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			upstream := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","model":"deepseek-chat","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
			}}
			server := upstream.server(t)
			defer server.Close()

			cred := config.CredentialConfig{
				Name: "deepseek", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "ds-key",
				RPM: 100, TPM: 100000,
			}
			prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").Build()
			noPassthrough := false
			prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
				Name: "deepseek-chat", Model: "deepseek-chat", Credential: "deepseek", PassthroughResponses: &noPassthrough,
			}})
			prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest(tc.path, tc.body))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			bodies := upstream.received()
			require.Len(t, bodies, 1)
			assert.Contains(t, bodies[0], `"reasoning_content":""`)
		})
	}
}

func TestDeepSeekReasoningContentFilledForProxyLikeUpstream(t *testing.T) {
	const chatBody = `{"model":"deepseek-chat","messages":[` +
		`{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"call_1","content":"ok"}]}`
	for _, tc := range []struct {
		name string
		kind config.ProviderType
	}{
		{"generic proxy", config.ProviderTypeProxy},
		{"AIR peer", config.ProviderTypeAIR},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","model":"deepseek-chat","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
			}}
			server := upstream.server(t)
			defer server.Close()

			cred := config.CredentialConfig{
				Name: "upstream", Type: tc.kind, BaseURL: server.URL, APIKey: "key",
				RPM: 100, TPM: 100000,
			}
			prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").Build()
			prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
				Name: "deepseek-chat", Model: "deepseek-chat", Credential: "upstream",
			}})
			prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", chatBody))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			bodies := upstream.received()
			require.Len(t, bodies, 1)
			assert.Contains(t, bodies[0], `"reasoning_content":""`)
		})
	}
}
