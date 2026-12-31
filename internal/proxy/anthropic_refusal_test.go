package proxy

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	pricing "github.com/mixaill76/auto_ai_router/internal/models"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Exercise the real proxy response/stream dispatch, including native Messages
// passthrough. A refusal after output (refusal_error_test.go covers one before
// any output) is terminal model output, not a transport
// failure to retry or a reason to ban the credential.
func TestProxyRequest_AnthropicRefusal(t *testing.T) {
	for _, compatible := range []bool{false, true} {
		t.Run(fmt.Sprintf("litellm_compat=%t", compatible), func(t *testing.T) {
			testProxyAnthropicRefusal(t, compatible)
		})
	}
}

func testProxyAnthropicRefusal(t *testing.T, compatible bool) {
	t.Helper()
	for _, provider := range []config.ProviderType{config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeBedrock} {
		for _, endpoint := range []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"} {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s%s/stream=%t", provider, endpoint, stream), func(t *testing.T) {
					var attempts atomic.Int64
					upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						attempts.Add(1)
						if provider != config.ProviderTypeBedrock {
							assert.Equal(t, "/v1/messages", r.URL.Path)
						}
						const details = `{"type":"refusal","category":"reasoning_extraction","explanation":"cometapi api_key=fixture-secret https://internal.invalid/private","fallback_credit_token":"fixture-credit","provider":"private-provider"}`
						if stream {
							w.Header().Set("Content-Type", "text/event-stream")
							if provider == config.ProviderTypeBedrock {
								w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
							}
							for _, event := range []string{
								`{"type":"message_start","message":{"id":"msg_fixture","type":"message","role":"assistant","content":[],"usage":{"input_tokens":17,"output_tokens":0}}}`,
								`{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":` + details + `},"usage":{"output_tokens":3}}`,
								`{"type":"message_stop"}`,
							} {
								if provider == config.ProviderTypeBedrock {
									_, _ = w.Write(refusalBedrockFrame(event))
								} else {
									_, _ = fmt.Fprintf(w, "data: %s\n\n", event)
								}
							}
							return
						}
						w.Header().Set("Content-Type", "application/json")
						_, _ = fmt.Fprint(w, `{"id":"msg_fixture","type":"message","role":"assistant","content":[],"stop_reason":"refusal","stop_details":`+details+`,"usage":{"input_tokens":17,"output_tokens":3}}`)
					}))
					defer upstream.Close()
					builder := NewTestProxyBuilder().WithSingleCredential("refusal-fixture", provider, upstream.URL, "fixture-key")
					if provider == config.ProviderTypeBedrock {
						builder.config.ModelManager = pricing.New(builder.config.Logger, 50, []config.ModelRPMConfig{
							{Name: "claude-sonnet-4.5", Model: "anthropic.claude-sonnet-4-5-test", Credential: "refusal-fixture"},
						})
						builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
					}
					prx := builder.Build()
					if compatible {
						prx.responseCompat = compatlitellm.New()
					}
					db := &stubLiteLLMManager{}
					prx.LiteLLMDB = db
					setTestModelPrice(prx, "claude-sonnet-4.5", &pricing.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 2})
					input := `"messages":[{"role":"user","content":"hi"}],"max_tokens":100`
					if endpoint == "/v1/responses" {
						input = `"input":"hi","max_output_tokens":100`
					}
					body := fmt.Sprintf(`{"model":"claude-sonnet-4.5",%s,"stream":%t}`, input, stream)
					req := httptest.NewRequest(http.MethodPost, endpoint, strings.NewReader(body))
					req.Header.Set("Authorization", "Bearer master-key")
					req.Header.Set("Content-Type", "application/json")
					w := httptest.NewRecorder()
					prx.ProxyRequest(w, req)
					require.Equal(t, http.StatusOK, w.Code, w.Body.String())
					assert.Equal(t, int64(1), attempts.Load(), "refusals must not be retried")
					assert.Contains(t, w.Body.String(), "The safety classifier identified a request to reproduce internal reasoning.")
					assert.Contains(t, w.Body.String(), "reasoning_extraction")
					for _, private := range []string{"fixture-secret", "internal.invalid", "fixture-credit", "private-provider", "fallback_credit_token"} {
						assert.NotContains(t, w.Body.String(), private)
					}
					switch endpoint {
					case "/v1/chat/completions":
						assert.Contains(t, w.Body.String(), `"finish_reason":"content_filter"`)
						assert.Contains(t, w.Body.String(), `"refusal":"The safety classifier identified a request to reproduce internal reasoning.`)
						if !stream {
							var response struct {
								Choices []struct {
									Message map[string]interface{} `json:"message"`
								} `json:"choices"`
							}
							require.NoError(t, json.Unmarshal(w.Body.Bytes(), &response))
							require.Len(t, response.Choices, 1)
							message := response.Choices[0].Message
							if compatible {
								// LiteLLM's non-streaming contract nests refusal here.
								assert.NotContains(t, message, "refusal")
								message = message["provider_specific_fields"].(map[string]interface{})
							}
							assert.Equal(t, "The safety classifier identified a request to reproduce internal reasoning. (category: reasoning_extraction)", message["refusal"])
						}
					case "/v1/responses":
						assert.Contains(t, w.Body.String(), `"type":"refusal"`)
						assert.Contains(t, w.Body.String(), `"status":"incomplete"`)
						if stream {
							assert.Contains(t, w.Body.String(), `"type":"response.refusal.delta"`)
							assert.Contains(t, w.Body.String(), `"type":"response.incomplete"`)
						}
					case "/v1/messages":
						assert.Contains(t, w.Body.String(), `"stop_reason":"refusal"`)
						assert.Contains(t, w.Body.String(), `"stop_details"`)
					}
					require.Len(t, db.loggedEntries, 1)
					assert.Equal(t, 17, db.loggedEntries[0].PromptTokens)
					if endpoint != "/v1/messages" {
						assert.Equal(t, 3, db.loggedEntries[0].CompletionTokens)
					}
				})
			}
		}
	}
}

func refusalBedrockFrame(event string) []byte {
	payload := []byte(`{"bytes":"` + base64.StdEncoding.EncodeToString([]byte(event)) + `"}`)
	frame := make([]byte, 16+len(payload))
	binary.BigEndian.PutUint32(frame[:4], uint32(len(frame))) //nolint:gosec // small test fixture
	copy(frame[12:], payload)
	return frame
}
