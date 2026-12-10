package proxy

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	pricing "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProxyRequest_QwenReasoningOffFallback(t *testing.T) {
	for _, tc := range []struct {
		name, path, fields string
		native             bool
	}{
		{"chat", "/v1/chat/completions", `"messages":[{"role":"user","content":"OK"}],"reasoning_effort":"none"`, false},
		{"messages", "/v1/messages", `"messages":[{"role":"user","content":"OK"}],"max_tokens":128,"thinking":{"type":"disabled"}`, false},
		{"responses native", "/v1/responses", `"input":"OK","reasoning":{"effort":"none"}`, true},
		{"responses converted", "/v1/responses", `"input":"OK","reasoning":{"effort":"none"}`, false},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tc.name, stream), func(t *testing.T) {
				var primaryCalls, fallbackCalls atomic.Int32
				handler := func(fail bool) http.HandlerFunc {
					return func(w http.ResponseWriter, r *http.Request) {
						var body map[string]interface{}
						if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&body)) {
							w.WriteHeader(400)
							return
						}
						assert.Equal(t, "qwen4-35b-a3b", body["model"])
						assert.Equal(t, stream, body["stream"] == true)
						if tc.native {
							assert.Equal(t, "/v1/responses", r.URL.Path)
							assert.Equal(t, map[string]interface{}{"effort": "none"}, body["reasoning"])
						} else {
							assert.Equal(t, "/v1/chat/completions", r.URL.Path)
							assert.Equal(t, "none", body["reasoning_effort"])
						}
						w.Header().Set("Content-Type", "application/json")
						if fail {
							primaryCalls.Add(1)
							w.WriteHeader(http.StatusServiceUnavailable)
							_, _ = w.Write([]byte(`{"error":{"message":"temporarily unavailable","type":"server_error"}}`))
							return
						}
						fallbackCalls.Add(1)
						response := `{"id":"c1","object":"chat.completion","model":"qwen4-35b-a3b","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}`
						if tc.native {
							response = `{"id":"resp_1","object":"response","status":"completed","model":"qwen4-35b-a3b","output":[{"type":"message","id":"m1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"OK","annotations":[]}]}],"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}`
						}
						if stream {
							w.Header().Set("Content-Type", "text/event-stream")
							if tc.native {
								response = "event: response.completed\ndata: " + `{"type":"response.completed","response":` + response + "}\n\n"
							} else {
								response = "data: " + strings.ReplaceAll(strings.ReplaceAll(response, `"message":`, `"delta":`), `"chat.completion"`, `"chat.completion.chunk"`) + "\n\ndata: [DONE]\n\n"
							}
						}
						_, _ = w.Write([]byte(response))
					}
				}
				primary := newIPv4Server(t, handler(true))
				defer primary.Close()
				fallback := newIPv4Server(t, handler(false))
				defer fallback.Close()
				builder := NewTestProxyBuilder().WithCredentials(
					config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL + "/v1", APIKey: "test", RPM: -1, TPM: -1, Priority: 1},
					config.CredentialConfig{Name: "fallback", Type: config.ProviderTypeOpenAI, BaseURL: fallback.URL + "/v1", APIKey: "test", RPM: -1, TPM: -1, Priority: 2},
				).WithMasterKey("master-key").WithMaxProviderRetries(1)
				builder.config.ModelManager = pricing.New(builder.config.Logger, 50, []config.ModelRPMConfig{
					{Name: "public-alias", Model: "qwen4-35b-a3b", Credential: "primary", PassthroughResponses: &tc.native},
					{Name: "public-alias", Model: "qwen4-35b-a3b", Credential: "fallback", PassthroughResponses: &tc.native},
				})
				builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
				prx := builder.Build()
				req := httptest.NewRequest("POST", tc.path, strings.NewReader(fmt.Sprintf(`{"model":"public-alias","stream":%t,%s}`, stream, tc.fields)))
				req.Header.Set("Authorization", "Bearer master-key")
				req.Header.Set("Content-Type", "application/json")
				w := httptest.NewRecorder()
				prx.ProxyRequest(w, req)
				require.Equal(t, http.StatusOK, w.Code, w.Body.String())
				assert.EqualValues(t, 1, primaryCalls.Load())
				assert.EqualValues(t, 1, fallbackCalls.Load())
				assert.Contains(t, w.Body.String(), "OK")
			})
		}
	}
}
