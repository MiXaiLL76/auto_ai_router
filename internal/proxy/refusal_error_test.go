package proxy

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"

	"github.com/google/uuid"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/imagepolicycache"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	pricing "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const refusalTestModel = "claude-sonnet-4.5"

// refusingClaude answers like Claude declining a request before any output.
func refusingClaude(t *testing.T, bedrock bool) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		// Anthropic bills this category even before output.
		const details = `"stop_reason":"refusal","stop_details":{"type":"refusal","category":"bio"}`
		if !strings.Contains(string(body), `"stream":true`) && !strings.Contains(r.URL.Path, "stream") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, `{"id":"msg_1","type":"message","role":"assistant","content":[],`+details+`,"usage":{"input_tokens":17,"output_tokens":0}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if bedrock {
			w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
		}
		for _, event := range []string{
			`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"usage":{"input_tokens":17,"output_tokens":0}}}`,
			`{"type":"ping"}`,
			`{"type":"message_delta","delta":{` + details + `},"usage":{"output_tokens":0}}`,
			`{"type":"message_stop"}`,
		} {
			if bedrock {
				_, _ = w.Write(refusalBedrockFrame(event))
			} else {
				_, _ = fmt.Fprintf(w, "data: %s\n\n", event)
			}
			w.(http.Flusher).Flush()
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func refusalTestProxy(builder *TestProxyBuilder) (*Proxy, *stubLiteLLMManager) {
	prx := builder.Build()
	db := &stubLiteLLMManager{}
	prx.LiteLLMDB = db
	setTestModelPrice(prx, refusalTestModel, &pricing.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 2})
	return prx, db
}

func sendRefusedRequest(prx *Proxy, endpoint string, stream bool) *httptest.ResponseRecorder {
	input := `"messages":[{"role":"user","content":"hi"}],"max_tokens":100`
	if endpoint == "/v1/responses" {
		input = `"input":"hi","max_output_tokens":100`
	}
	req := httptest.NewRequest(http.MethodPost, endpoint,
		strings.NewReader(fmt.Sprintf(`{"model":%q,%s,"stream":%t}`, refusalTestModel, input, stream)))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	return w
}

func assertRefusalError(t *testing.T, w *httptest.ResponseRecorder) {
	t.Helper()
	require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
	assert.Contains(t, w.Header().Get("Content-Type"), "application/json")
	assert.Empty(t, w.Header().Get(HeaderAIRRefusalBeforeOutput), "router-internal header")
	var reply struct {
		Error APIError `json:"error"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &reply), w.Body.String())
	assert.Equal(t, "invalid_request_error", reply.Error.Type)
	assert.Contains(t, w.Body.String(), `"code":"content_policy_violation"`)
	assert.Equal(t, "The prompt was blocked by the provider's content policy", reply.Error.Message)
}

// The row keeps the refusal's tokens and price although the client got an error.
func assertRefusalRow(t *testing.T, entries []*dbmodels.SpendLogEntry) {
	t.Helper()
	require.Len(t, entries, 1)
	assert.Equal(t, "failure", entries[0].Status)
	assert.Equal(t, 17, entries[0].PromptTokens)
	assert.Zero(t, entries[0].CompletionTokens)
	assert.InDelta(t, 17, entries[0].Spend, 1e-9)
}

func TestPreOutputRefusalIsAnError(t *testing.T) {
	for _, provider := range []config.ProviderType{config.ProviderTypeAnthropic, config.ProviderTypeBedrock} {
		for _, endpoint := range []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"} {
			for _, mode := range []string{"buffered", "stream", "forced_stream"} {
				t.Run(fmt.Sprintf("%s%s/%s", provider, endpoint, mode), func(t *testing.T) {
					upstream := refusingClaude(t, provider == config.ProviderTypeBedrock)
					builder := NewTestProxyBuilder().
						WithSingleCredential("claude", provider, upstream.URL, "key").
						WithForceStreamForTTFT(mode == "forced_stream").
						WithResponseCostInBody(true)
					if provider == config.ProviderTypeBedrock {
						builder.config.ModelManager = pricing.New(builder.config.Logger, 50, []config.ModelRPMConfig{
							{Name: refusalTestModel, Model: "anthropic.claude-sonnet-4-5-test", Credential: "claude"},
						})
						builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
					}
					prx, db := refusalTestProxy(builder)
					w := sendRefusedRequest(prx, endpoint, mode == "stream")
					if endpoint == "/v1/messages" {
						require.Equal(t, http.StatusOK, w.Code, w.Body.String())
						assert.Contains(t, w.Body.String(), `"stop_reason":"refusal"`)
						return
					}
					assertRefusalError(t, w)
					assertRefusalRow(t, db.loggedEntries)
				})
			}
		}
	}
}

// The AIR next to Claude answers a calling AIR 200, so the AIR in front keeps
// the usage it bills by, and answers the client 400 itself.
func TestPreOutputRefusalIsAnErrorBehindAnotherAIR(t *testing.T) {
	for _, route := range []string{"primary", "fallback", "litellm_compat"} {
		for _, endpoint := range []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"} {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s%s/stream=%t", route, endpoint, stream), func(t *testing.T) {
					claude := refusingClaude(t, false)
					// An allowlisting next hop must still name the refusal to its caller.
					next, nextDB := refusalTestProxy(NewTestProxyBuilder().
						WithSingleCredential("claude", config.ProviderTypeAnthropic, claude.URL, "key").
						WithResponseHeaderMode(config.ResponseHeaderModeAllowlist))
					if route == "litellm_compat" {
						next.responseCompat = compatlitellm.New()
					}
					nextStatus := 0
					nextServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						recorder := httptest.NewRecorder()
						next.ProxyRequest(recorder, r)
						nextStatus = recorder.Code
						for key, values := range recorder.Header() {
							w.Header()[key] = values
						}
						w.WriteHeader(recorder.Code)
						_, _ = w.Write(recorder.Body.Bytes())
					}))
					defer nextServer.Close()

					creds := []config.CredentialConfig{{Name: "next-air", Type: config.ProviderTypeAIR, BaseURL: nextServer.URL, APIKey: "master-key", RPM: 100, TPM: 100000}}
					if route == "fallback" {
						broken := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
							w.WriteHeader(http.StatusInternalServerError)
						}))
						defer broken.Close()
						creds[0].IsFallback = true
						creds = append(creds, config.CredentialConfig{Name: "broken", Type: config.ProviderTypeProxy, BaseURL: broken.URL, APIKey: "key", RPM: 100, TPM: 100000})
					}
					front, frontDB := refusalTestProxy(NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(0))
					front.metrics = monitoring.New(true)
					refusals := monitoring.RequestsTotal.WithLabelValues("next-air", refusalTestModel, endpoint, "400")
					before := testutil.ToFloat64(refusals)
					w := sendRefusedRequest(front, endpoint, stream)
					nextServer.Close()

					assert.Equal(t, http.StatusOK, nextStatus, "a calling AIR gets the answer, not the error")
					if endpoint == "/v1/messages" {
						require.Equal(t, http.StatusOK, w.Code, w.Body.String())
						assert.Empty(t, w.Header().Get(HeaderAIRRefusalBeforeOutput))
						return
					}
					assertRefusalError(t, w)
					assertRefusalRow(t, frontDB.loggedEntries)
					assert.InDelta(t, 1, testutil.ToFloat64(refusals)-before, 0, "the metric has the client's status")
					require.Len(t, nextDB.loggedEntries, 1)
					assert.InDelta(t, 17, nextDB.loggedEntries[0].Spend, 1e-9)
				})
			}
		}
	}
}

func TestNoteStreamRefusal(t *testing.T) {
	const start = "event: message_start\ndata: {\"type\":\"message_start\"}\n\n"
	for name, tc := range map[string]struct {
		stream  string
		refused bool
	}{
		"refusal first":           {start + "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":0}}\n\n", true},
		"output tokens reported":  {start + "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":5}}\n\n", false},
		"refusal after a block":   {start + "data: {\"type\":\"content_block_start\"}\n\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":0}}\n\n", false},
		"empty ordinary answer":   {start + "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":0}}\n\n", false},
		"cut after message_start": {start, false},
		"provider error":          {"data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\"}}\n\n", false},
	} {
		t.Run(name, func(t *testing.T) {
			logCtx := &RequestLogContext{refusalIsError: true}
			resp := &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(iotest.OneByteReader(strings.NewReader(tc.stream)))}
			logCtx.noteStreamRefusal(resp, &config.CredentialConfig{Type: config.ProviderTypeAnthropic}, refusalTestModel, 0)
			assert.Equal(t, tc.refused, logCtx.refusedBeforeOutput)
			replayed, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			want := tc.stream
			if tc.refused {
				want = strings.TrimSuffix(want, "\n") // ends at the refusal's own line
			}
			assert.Equal(t, want, string(replayed), "the stream is forwarded as received")
		})
	}
}

// Claude stalling after message_start must not hang a client that has no headers yet.
func TestStalledStreamBeforeOutputTimesOut(t *testing.T) {
	for _, endpoint := range []string{"/v1/chat/completions", "/v1/responses"} {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/stream=%t", endpoint, stream), func(t *testing.T) {
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n")
					w.(http.Flusher).Flush()
					<-r.Context().Done()
				}))
				defer upstream.Close()
				prx, db := refusalTestProxy(NewTestProxyBuilder().
					WithSingleCredential("claude", config.ProviderTypeAnthropic, upstream.URL, "key").
					WithForceStreamForTTFT(!stream).
					WithRequestTimeout(200 * time.Millisecond).
					WithMaxProviderRetries(0))
				w := sendRefusedRequest(prx, endpoint, stream)
				assert.Equal(t, http.StatusGatewayTimeout, w.Code, w.Body.String())
				require.Len(t, db.loggedEntries, 1)
				assert.Equal(t, "failure", db.loggedEntries[0].Status)
			})
		}
	}
}

// The refusal is known and billed from its own event, so an upstream that never
// closes the stream after it must not delay the 400, wherever a read cut it.
func TestRefusalDoesNotWaitForStreamEnd(t *testing.T) {
	const start = `{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"usage":{"input_tokens":17,"output_tokens":0}}}`
	// Anthropic bills this category even before output.
	const refusal = `{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"bio"}},"usage":{"output_tokens":0}}`
	const stop = `{"type":"message_stop"}`
	bedrockStop := string(refusalBedrockFrame(stop))
	sse := "data: " + start + "\n\ndata: " + refusal + "\n"
	bedrock := string(refusalBedrockFrame(start)) + string(refusalBedrockFrame(refusal))
	for name, tc := range map[string]struct {
		provider config.ProviderType
		stream   string
	}{
		"anthropic/refusal line":  {config.ProviderTypeAnthropic, sse},
		"anthropic/cut next line": {config.ProviderTypeAnthropic, sse + "\ndata: {\"type\":\"mess"},
		"anthropic/message_stop":  {config.ProviderTypeAnthropic, sse + "\ndata: " + stop + "\n\n"},
		"bedrock/refusal frame":   {config.ProviderTypeBedrock, bedrock},
		"bedrock/cut next frame":  {config.ProviderTypeBedrock, bedrock + bedrockStop[:len(bedrockStop)/2]},
	} {
		for _, endpoint := range []string{"/v1/chat/completions", "/v1/responses"} {
			for _, stream := range []bool{true, false} {
				for _, relayed := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s%s/stream=%t/relayed=%t", name, endpoint, stream, relayed), func(t *testing.T) {
						release := make(chan struct{})
						upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
							_, _ = io.Copy(io.Discard, r.Body)
							w.Header().Set("Content-Type", "text/event-stream")
							if tc.provider == config.ProviderTypeBedrock {
								w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
							}
							_, _ = io.WriteString(w, tc.stream)
							w.(http.Flusher).Flush()
							select {
							case <-release:
							case <-r.Context().Done():
							}
						}))
						t.Cleanup(upstream.Close)
						defer close(release) // before the servers close, which wait for their requests
						builder := NewTestProxyBuilder().
							WithSingleCredential("claude", tc.provider, upstream.URL, "key").
							WithForceStreamForTTFT(!stream).
							WithRequestTimeout(5 * time.Second).
							WithMaxProviderRetries(0)
						if tc.provider == config.ProviderTypeBedrock {
							builder.config.ModelManager = pricing.New(builder.config.Logger, 50, []config.ModelRPMConfig{
								{Name: refusalTestModel, Model: "anthropic.claude-sonnet-4-5-test", Credential: "claude"},
							})
							builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
						}
						prx, db := refusalTestProxy(builder)
						if relayed {
							next := httptest.NewServer(http.HandlerFunc(prx.ProxyRequest))
							t.Cleanup(next.Close)
							prx, db = refusalTestProxy(NewTestProxyBuilder().
								WithSingleCredential("next-air", config.ProviderTypeAIR, next.URL, "master-key").
								WithRequestTimeout(5 * time.Second).
								WithMaxProviderRetries(0))
						}
						done := make(chan *httptest.ResponseRecorder, 1)
						go func() { done <- sendRefusedRequest(prx, endpoint, stream) }()
						select {
						case w := <-done:
							assertRefusalError(t, w)
							assertRefusalRow(t, db.loggedEntries)
						case <-time.After(3 * time.Second):
							t.Fatal("the 400 waits for the upstream to close the stream")
						}
					})
				}
			}
		}
	}
}

// A retry of a forced stream may get plain JSON instead of the SSE asked for.
func TestPreOutputRefusalInBufferedRetryIsAnError(t *testing.T) {
	for _, endpoint := range []string{"/v1/chat/completions", "/v1/responses"} {
		t.Run(endpoint, func(t *testing.T) {
			var calls atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if calls.Add(1) == 1 {
					w.Header().Set("Content-Type", "text/event-stream") // an empty stream is retried
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","content":[],"stop_reason":"refusal","stop_details":{"type":"refusal","category":"bio"},"usage":{"input_tokens":17,"output_tokens":0}}`)
			}))
			defer upstream.Close()
			prx, db := refusalTestProxy(NewTestProxyBuilder().
				WithCredentials(
					config.CredentialConfig{Name: "claude-1", Type: config.ProviderTypeAnthropic, BaseURL: upstream.URL, APIKey: "key", RPM: 100, TPM: 100000},
					config.CredentialConfig{Name: "claude-2", Type: config.ProviderTypeAnthropic, BaseURL: upstream.URL, APIKey: "key", RPM: 100, TPM: 100000},
				).
				WithForceStreamForTTFT(true).
				WithMaxProviderRetries(1))
			w := sendRefusedRequest(prx, endpoint, false)
			require.EqualValues(t, 2, calls.Load())
			assertRefusalError(t, w)
			assertRefusalRow(t, db.loggedEntries)
		})
	}
}

// The text may be what Claude declined, so the image is not blocked for later requests.
func TestPreOutputRefusalIsNotCachedForTheImage(t *testing.T) {
	client := imagePolicyRedisTestClient(t)
	for _, mode := range []string{"buffered", "stream", "forced_stream"} {
		t.Run(mode, func(t *testing.T) {
			upstream := refusingClaude(t, false)
			prx, _ := refusalTestProxy(NewTestProxyBuilder().
				WithSingleCredential("claude", config.ProviderTypeAnthropic, upstream.URL, "key").
				WithForceStreamForTTFT(mode == "forced_stream"))
			prx.imagePolicyCache = imagepolicycache.NewRedis(client, "test:"+uuid.NewString()+":")
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(fmt.Sprintf(
				`{"model":%q,"max_tokens":10,"stream":%t,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}`,
				refusalTestModel, mode == "stream")))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, req)
			assertRefusalError(t, w)

			hash := sha256.Sum256([]byte("master-key"))
			cached, err := prx.imagePolicyCache.Contains(t.Context(),
				imagepolicycache.NewImageKey(hex.EncodeToString(hash[:]), refusalTestModel, []byte{0}))
			require.NoError(t, err)
			assert.False(t, cached)
		})
	}
}
