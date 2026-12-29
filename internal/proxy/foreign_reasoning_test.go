package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	foreignReasoningRequest = `{"model":"gpt-4","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"AAA"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	foreignReasoningRejection = `{"error":{"message":"The encrypted content for item rs_1 could not be verified.","type":"invalid_request_error","param":null,"code":"invalid_encrypted_content"}}`
	responsesCompletedStream  = "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_2\",\"status\":\"in_progress\",\"output\":[]}}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":1,\"response\":{\"id\":\"resp_2\",\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n"
)

type recordingUpstream struct {
	mu     sync.Mutex
	bodies []string
	answer func(body string, w http.ResponseWriter)
}

func (u *recordingUpstream) server(t *testing.T) *httptest.Server {
	return newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		u.mu.Lock()
		u.bodies = append(u.bodies, string(raw))
		u.mu.Unlock()
		u.answer(string(raw), w)
	}))
}

func (u *recordingUpstream) received() []string {
	u.mu.Lock()
	defer u.mu.Unlock()
	return append([]string(nil), u.bodies...)
}

func answerCompleted(_ string, w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, responsesCompletedStream)
}

func rejectReasoning(body string, w http.ResponseWriter) {
	if strings.Contains(body, `"reasoning"`) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, foreignReasoningRejection)
		return
	}
	answerCompleted(body, w)
}

func twoAccountProxy(firstURL, secondURL string, secondPriority int) *Proxy {
	return NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: firstURL, APIKey: "primary-key",
			Priority: 1, RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondURL, APIKey: "secondary-key",
			Priority: secondPriority, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).Build()
}

func tieredProxy(primaryURL, secondaryURL string) *Proxy {
	return twoAccountProxy(primaryURL, secondaryURL, 3)
}

func assertNoReasoningHistory(t *testing.T, body string) {
	t.Helper()
	assert.NotContains(t, body, `"reasoning"`)
	assert.NotContains(t, body, "encrypted_content")
	assert.NotContains(t, body, "fc_1")
	assert.Contains(t, body, `"call_id":"call_1"`)
}

func TestForeignReasoningRetriesSameCredentialWithoutReasoning(t *testing.T) {
	primary := &recordingUpstream{answer: rejectReasoning}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), "response.completed")
	got := primary.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], "encrypted_content")
	assertNoReasoningHistory(t, got[1])
	assert.Empty(t, secondary.received())
}

func TestForeignReasoningRejectedTwiceGoesToNextCredential(t *testing.T) {
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, foreignReasoningRejection)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Len(t, primary.received(), 2)
	got := secondary.received()
	require.Len(t, got, 1)
	assertNoReasoningHistory(t, got[0])
}

func TestRetryOnAnotherCredentialDropsReasoning(t *testing.T) {
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"message":"boom","type":"server_error"}}`)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	primaryGot := primary.received()
	require.Len(t, primaryGot, 1)
	assert.Contains(t, primaryGot[0], "encrypted_content")
	got := secondary.received()
	require.Len(t, got, 1)
	assertNoReasoningHistory(t, got[0])
}

func TestReasoningKeptWhenCredentialServesIt(t *testing.T) {
	primary := &recordingUpstream{answer: answerCompleted}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := primary.received()
	require.Len(t, got, 1)
	assert.Contains(t, got[0], "encrypted_content")
	assert.Contains(t, got[0], "fc_1")
}

func TestPlainReasoningKeptOnAnotherCredential(t *testing.T) {
	const request = `{"model":"gpt-4","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think"}]},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.WriteHeader(http.StatusInternalServerError)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", request))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := secondary.received()
	require.Len(t, got, 1)
	assert.Contains(t, got[0], `"think"`)
	assert.NotContains(t, got[0], "fc_1")
	assert.NotContains(t, got[0], "rs_1")
}

func TestForeignItemIDRefusalRetriesWithoutIDs(t *testing.T) {
	const request = `{"model":"gpt-4","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"message","id":"item_1","role":"assistant","content":"m"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	for name, message := range map[string]string{
		"id of another provider":     `Invalid 'input[1].id': 'item_1'. Expected an ID that begins with 'msg'.`,
		"item of another resource":   `The requested item was created under a different Azure OpenAI resource. Use the same resource that created the item to access it.`,
		"reasoning stored elsewhere": `Item with id 'rs_1' not found.`,
		"call without its reasoning": `Item 'fc_1' of type 'function_call' was provided without its required 'reasoning' item: 'rs_1'.`,
	} {
		t.Run(name, func(t *testing.T) {
			refusal, _ := json.Marshal(map[string]any{"error": map[string]any{"message": message, "type": "invalid_request_error"}})
			primary := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
				if strings.Contains(body, "fc_1") {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusBadRequest)
					_, _ = w.Write(refusal)
					return
				}
				answerCompleted(body, w)
			}}
			primaryServer := primary.server(t)
			defer primaryServer.Close()
			secondary := &recordingUpstream{answer: answerCompleted}
			secondaryServer := secondary.server(t)
			defer secondaryServer.Close()

			prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", request))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			got := primary.received()
			require.Len(t, got, 2)
			assert.Contains(t, got[0], "item_1")
			assert.NotContains(t, got[1], "item_1")
			assert.NotContains(t, got[1], "fc_1")
			assert.Contains(t, got[1], `"call_id":"call_1"`)
			assert.Empty(t, secondary.received())
		})
	}
}

func TestForeignFileIDRefusalIsNotRetried(t *testing.T) {
	upstream := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"message":"Invalid 'input[1].content[0].file_id': 'file-1'. Expected an ID that begins with 'assistant'.","type":"invalid_request_error"}}`)
	}}
	server := upstream.server(t)
	defer server.Close()

	prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "key", RPM: 100, TPM: 100000,
	}).WithMaxProviderRetries(3).Build()
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	assert.Equal(t, http.StatusBadRequest, w.Code)
	assert.Len(t, upstream.received(), 1)
}

func TestChatConvertedToResponsesRetriesWithoutForeignReasoning(t *testing.T) {
	const request = `{"model":"gpt-5-pro","messages":[` +
		`{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":null,"thinking_blocks":[{"type":"responses_reasoning","id":"rs_1","encrypted_content":"AAA"}],` +
		`"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"call_1","content":"ok"}]}`
	upstream := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		if strings.Contains(body, `"reasoning"`) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, foreignReasoningRejection)
			return
		}
		_, _ = io.WriteString(w, `{"id":"resp_2","object":"response","status":"completed","model":"gpt-5-pro",`+
			`"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]}],`+
			`"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`)
	}}
	server := upstream.server(t)
	defer server.Close()

	credential := config.CredentialConfig{Name: "provider", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "key", RPM: -1, TPM: -1}
	prx := NewTestProxyBuilder().WithCredentials(credential).WithMaxProviderRetries(3).Build()
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-5-pro", ResponsesOnly: true, Credential: credential.Name, RPM: -1, TPM: -1},
	})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", request))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := upstream.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], `"encrypted_content":"AAA"`)
	assert.NotContains(t, got[1], "AAA")
	assert.NotContains(t, got[1], "rs_1")
	assert.Contains(t, got[1], `"call_id":"call_1"`)
}

func TestForeignReasoningRetryAmongSameTierPeers(t *testing.T) {
	first := &recordingUpstream{answer: rejectReasoning}
	firstServer := first.server(t)
	defer firstServer.Close()
	second := &recordingUpstream{answer: rejectReasoning}
	secondServer := second.server(t)
	defer secondServer.Close()

	prx := twoAccountProxy(firstServer.URL, secondServer.URL, 1)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := append(first.received(), second.received()...)
	require.Len(t, got, 2)
	withReasoning := 0
	for _, body := range got {
		if strings.Contains(body, "encrypted_content") {
			withReasoning++
			continue
		}
		assertNoReasoningHistory(t, body)
	}
	assert.Equal(t, 1, withReasoning)
}

func TestCleanForeignHistoryByAccountKind(t *testing.T) {
	direct := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	proxy := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeProxy}
	peer := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeAIR}
	cases := []struct {
		name                      string
		owner                     string
		chat                      bool // the client sent a chat body
		refused                   bool
		cred                      *config.CredentialConfig
		passthrough, converted    bool
		dropsBody, dropsProxyBody bool
	}{
		{"conversation's account", "a", false, false, direct, true, false, false, false},
		{"another account", "x", false, false, direct, true, false, true, false},
		{"conversation's account after a refusal", "a", false, true, direct, true, false, true, false},
		{"request converted for the provider", "x", false, false, direct, false, false, false, false},
		{"conversation's proxy", "a", false, false, proxy, true, false, false, false},
		{"another proxy", "x", false, false, proxy, false, false, false, true},
		{"conversation's proxy after a refusal", "a", false, true, proxy, false, false, false, true},
		{"AIR peer", "x", false, true, peer, true, false, false, false},
		{"chat converted to Responses, conversation's account", "a", true, false, direct, false, true, false, false},
		{"chat converted to Responses, another account", "x", true, false, direct, false, true, true, false},
		{"chat converted to Responses, after a refusal", "a", true, true, direct, false, true, true, false},
		{"chat sent to a proxy", "x", true, false, proxy, false, false, false, false},
		{"chat sent to a provider", "x", true, false, direct, false, false, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
			r = withReasoningRoute(r, tc.owner, !tc.chat)
			reasoningRouteFrom(r.Context()).refused = tc.refused
			req := credentialPreparedRequest{
				body:                 reqbody.New([]byte(foreignReasoningRequest)),
				proxyBody:            reqbody.New([]byte(foreignReasoningRequest)),
				passthroughResponses: tc.passthrough,
				convertedToResponses: tc.converted,
			}
			req.cleanForeignHistory(r.Context(), tc.cred, false)
			for _, got := range []struct {
				body  []byte
				drops bool
			}{{req.body.Bytes(), tc.dropsBody}, {req.proxyBody.Bytes(), tc.dropsProxyBody}} {
				if got.drops {
					assertNoReasoningHistory(t, string(got.body))
					continue
				}
				assert.Equal(t, foreignReasoningRequest, string(got.body))
			}
		})
	}
}

func TestForeignReasoningRefusedByProxyRetriesWithoutReasoning(t *testing.T) {
	upstream := &recordingUpstream{answer: rejectReasoning}
	server := upstream.server(t)
	defer server.Close()

	prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "upstream", Type: config.ProviderTypeProxy, BaseURL: server.URL, APIKey: "key",
		RPM: 100, TPM: 100000,
	}).WithMaxProviderRetries(3).Build()
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := upstream.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], "encrypted_content")
	assertNoReasoningHistory(t, got[1])
}

func TestFallbackProxyGetsNoForeignReasoning(t *testing.T) {
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"message":"boom","type":"server_error"}}`)
	}}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	fallback := &recordingUpstream{answer: answerCompleted}
	fallbackServer := fallback.server(t)
	defer fallbackServer.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primaryServer.URL, APIKey: "primary-key",
			RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "fallback", Type: config.ProviderTypeProxy, BaseURL: fallbackServer.URL, APIKey: "fallback-key",
			IsFallback: true, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).Build()
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.NotEmpty(t, primary.received())
	assert.Contains(t, primary.received()[0], "encrypted_content")
	got := fallback.received()
	require.Len(t, got, 1)
	assertNoReasoningHistory(t, got[0])
}

func TestForeignReasoningRefusedInStreamRetriesWithoutReasoning(t *testing.T) {
	for name, event := range map[string]string{
		"error event":          foreignReasoningRejection,
		"response.failed":      `{"type":"response.failed","sequence_number":0,"response":{"id":"resp_1","status":"failed","output":[],"error":{"code":"invalid_encrypted_content","message":"The encrypted content for item rs_1 could not be verified."}}}`,
		"long response.failed": `{"type":"response.failed","sequence_number":0,"response":{"id":"resp_1","status":"failed","output":[],"instructions":"` + strings.Repeat("x", 9000) + `","error":{"code":"invalid_encrypted_content","message":"The encrypted content for item rs_1 could not be verified."}}}`,
	} {
		t.Run(name, func(t *testing.T) {
			only := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
				if strings.Contains(body, `"reasoning"`) {
					w.Header().Set("Content-Type", "text/event-stream")
					w.WriteHeader(http.StatusOK)
					_, _ = io.WriteString(w, "data: "+event+"\n\n")
					return
				}
				answerCompleted(body, w)
			}}
			server := only.server(t)
			defer server.Close()

			prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
				Name: "only", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "only-key",
				Priority: 1, RPM: 100, TPM: 100000,
			}).WithMaxProviderRetries(3).Build()
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			assert.Contains(t, w.Body.String(), "response.completed")
			assert.NotContains(t, w.Body.String(), "invalid_encrypted_content")
			bodies := only.received()
			require.Len(t, bodies, 2)
			assert.Contains(t, bodies[0], "encrypted_content")
			assertNoReasoningHistory(t, bodies[1])
		})
	}
}

func TestForeignReasoningRefusedInProxyStreamRetriesWithoutReasoning(t *testing.T) {
	upstream := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
		if strings.Contains(body, "encrypted_content") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: "+foreignReasoningRejection+"\n\n")
			return
		}
		answerCompleted(body, w)
	}}
	server := upstream.server(t)
	defer server.Close()
	prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "upstream", Type: config.ProviderTypeProxy, BaseURL: server.URL, APIKey: "key", RPM: 100, TPM: 100000,
	}).WithMaxProviderRetries(3).Build()
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	got := upstream.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], "encrypted_content")
	assertNoReasoningHistory(t, got[1])
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), "response.completed")
	assert.NotContains(t, w.Body.String(), "invalid_encrypted_content")
}

func TestForeignRefusalInProxyStreamCountsOneAttemptError(t *testing.T) {
	for _, status := range []int{http.StatusOK, http.StatusBadRequest} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			upstream := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
				if strings.Contains(body, "encrypted_content") {
					w.Header().Set("Content-Type", "text/event-stream")
					w.WriteHeader(status)
					_, _ = io.WriteString(w, "data: "+foreignReasoningRejection+"\n\n")
					return
				}
				answerCompleted(body, w)
			}}
			server := upstream.server(t)
			defer server.Close()
			name := "refusing-proxy-" + strconv.Itoa(status)
			prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
				Name: name, Type: config.ProviderTypeProxy, BaseURL: server.URL, APIKey: "key", RPM: 100, TPM: 100000,
			}).WithMaxProviderRetries(3).Build()
			prx.metrics = monitoring.New(true)
			attemptErrors := monitoring.CredentialErrorsTotal.WithLabelValues(name)
			before := testutil.ToFloat64(attemptErrors)

			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			require.Len(t, upstream.received(), 2)
			assert.InDelta(t, 1, testutil.ToFloat64(attemptErrors)-before, 0)
		})
	}
}

func TestSlowProxyStreamOutlivesRequestTimeout(t *testing.T) {
	upstream := &recordingUpstream{answer: func(body string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_ = http.NewResponseController(w).Flush()
		time.Sleep(300 * time.Millisecond)
		answerCompleted(body, w)
	}}
	server := upstream.server(t)
	defer server.Close()
	prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "upstream", Type: config.ProviderTypeProxy, BaseURL: server.URL, APIKey: "key", RPM: 100, TPM: 100000,
	}).WithMaxProviderRetries(3).Build()
	prx.requestTimeout = 100 * time.Millisecond
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Len(t, upstream.received(), 1)
	assert.Contains(t, w.Body.String(), "response.completed")
}

func TestReleasedBodiesAreNotKeptForCleanup(t *testing.T) {
	r := withReasoningRoute(httptest.NewRequest(http.MethodPost, "/v1/responses", nil), "a", true)
	route := reasoningRouteFrom(r.Context())
	route.bodyForAccount(&config.CredentialConfig{Name: "a"}, reqbody.New([]byte("body")), func(body *reqbody.Body) *reqbody.Body { return body })
	require.NotNil(t, route.cleanable)
	(&orchestratedRequest{request: r}).releaseBodies()
	assert.Nil(t, route.cleanable)
}

func TestConversationAccountBodyIsNotCleanedBeforeRefusal(t *testing.T) {
	account := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	route := &reasoningRoute{owner: "a"}
	cleanings := 0
	clean := func(*reqbody.Body) *reqbody.Body { cleanings++; return reqbody.New([]byte("cleaned")) }

	assert.Equal(t, "body", string(route.bodyForAccount(account, reqbody.Parse([]byte("body")), clean).Bytes()))
	assert.Zero(t, cleanings)
	assert.True(t, route.cleanable())

	route.refused = true
	assert.Equal(t, "cleaned", string(route.bodyForAccount(account, reqbody.Parse([]byte("body")), clean).Bytes()))
}

const (
	deepSeekResponsesRequest = `{"model":"deepseek-chat","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"r_1","summary":[],"encrypted_content":"3f2c0a5e-ref"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"}]}`
	deepSeekReasoningRejection = "{\"error\":{\"message\":\"The `reasoning_text` in the thinking mode must be passed back to the API.\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_request_error\"}}"
)

func requireReasoningText(body string, w http.ResponseWriter) {
	if !strings.Contains(body, `"reasoning_text"`) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, deepSeekReasoningRejection)
		return
	}
	answerCompleted(body, w)
}

func TestDeepSeekMissingReasoningTextRetriesWithIt(t *testing.T) {
	primary := &recordingUpstream{answer: requireReasoningText}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerCompleted}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := tieredProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", deepSeekResponsesRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := primary.received()
	require.Len(t, got, 2)
	assert.NotContains(t, got[0], "reasoning_text")
	assert.Contains(t, got[1], `{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":" "}]}`)
	assert.NotContains(t, got[1], "encrypted_content")
	assert.Empty(t, secondary.received())
}

func TestOpenAIForeignReasoningGetsNoPlaceholder(t *testing.T) {
	primary := &recordingUpstream{answer: rejectReasoning}
	primaryServer := primary.server(t)
	defer primaryServer.Close()

	prx := tieredProxy(primaryServer.URL, primaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", foreignReasoningRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := primary.received()
	require.Len(t, got, 2)
	assert.NotContains(t, got[1], "reasoning_text")
}

const (
	signedToolCallRequest = `{"model":"gemini-3-flash","messages":[{"role":"user","content":"hi"},` +
		`{"role":"assistant","tool_calls":[{"id":"call_1__thought__c2ln","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"call_1__thought__c2ln","content":"ok"}]}`
	realThoughtSignature        = `"thoughtSignature":"c2ln"`
	placeholderThoughtSignature = `"thoughtSignature":"c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="`
)

func answerGemini(_ string, w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, `{"candidates":[{"content":{"parts":[{"text":"hi"}],"role":"model"},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2,"totalTokenCount":7}}`)
}

func rejectThoughtSignature(body string, w http.ResponseWriter) {
	if strings.Contains(body, realThoughtSignature) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"code":400,"message":"Corrupted thought signature.","status":"INVALID_ARGUMENT"}}`)
		return
	}
	answerGemini(body, w)
}

func twoGeminiAccountProxy(firstURL, secondURL string) *Proxy {
	return NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeGemini, BaseURL: firstURL, APIKey: "primary-key",
			Priority: 1, RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "secondary", Type: config.ProviderTypeGemini, BaseURL: secondURL, APIKey: "secondary-key",
			Priority: 3, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).Build()
}

func TestForeignThoughtSignatureRetriesSameCredentialWithPlaceholder(t *testing.T) {
	primary := &recordingUpstream{answer: rejectThoughtSignature}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerGemini}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := twoGeminiAccountProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", signedToolCallRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	got := primary.received()
	require.Len(t, got, 2)
	assert.Contains(t, got[0], realThoughtSignature)
	assert.Contains(t, got[1], placeholderThoughtSignature)
	assert.Empty(t, secondary.received())
}

func TestRetryOnAnotherGeminiAccountDropsThoughtSignature(t *testing.T) {
	primary := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) { w.WriteHeader(http.StatusServiceUnavailable) }}
	primaryServer := primary.server(t)
	defer primaryServer.Close()
	secondary := &recordingUpstream{answer: answerGemini}
	secondaryServer := secondary.server(t)
	defer secondaryServer.Close()

	prx := twoGeminiAccountProxy(primaryServer.URL, secondaryServer.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", signedToolCallRequest))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.Len(t, primary.received(), 1)
	assert.Contains(t, primary.received()[0], realThoughtSignature)
	got := secondary.received()
	require.Len(t, got, 1)
	assert.Contains(t, got[0], placeholderThoughtSignature)
}

func TestForeignRefusalRetryFollowsTheBodySent(t *testing.T) {
	r := withReasoningRoute(httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil), "a", false)
	route := reasoningRouteFrom(r.Context())
	provider := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	converted := credentialPreparedRequest{body: reqbody.New([]byte(foreignReasoningRequest)), convertedToResponses: true}
	converted.cleanForeignHistory(r.Context(), provider, false)
	require.NotNil(t, route.cleanable)
	assert.True(t, route.cleanable())

	chat := credentialPreparedRequest{body: reqbody.New([]byte(`{"messages":[]}`)), proxyBody: reqbody.New([]byte(`{"messages":[]}`))}
	chat.cleanForeignHistory(r.Context(), &config.CredentialConfig{Name: "b", Type: config.ProviderTypeProxy}, false)
	assert.Nil(t, route.cleanable)
	assert.False(t, retryAfterForeignReasoning(r, provider, http.StatusBadRequest, []byte(foreignReasoningRejection), map[string]bool{}))
}

func TestWithoutForeignSignaturesByAccount(t *testing.T) {
	cases := []struct {
		name    string
		kind    config.ProviderType
		owner   string
		refused bool
		keeps   bool
	}{
		{"conversation's Gemini account", config.ProviderTypeGemini, "a", false, true},
		{"conversation's Vertex account", config.ProviderTypeVertexAI, "a", false, true},
		{"another Gemini account", config.ProviderTypeGemini, "x", false, false},
		{"conversation's Gemini account after a refusal", config.ProviderTypeGemini, "a", true, false},
		{"AIR peer", config.ProviderTypeAIR, "x", true, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := withReasoningRoute(httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil), tc.owner, false)
			reasoningRouteFrom(r.Context()).refused = tc.refused
			got := withoutForeignSignatures(r.Context(), &config.CredentialConfig{Name: "a", Type: tc.kind}, reqbody.Parse([]byte(signedToolCallRequest))).Bytes()
			if tc.keeps {
				assert.Equal(t, signedToolCallRequest, string(got))
				return
			}
			assert.NotContains(t, string(got), "__thought__")
			assert.Contains(t, string(got), `"tool_call_id":"call_1"`)
		})
	}
	gemini := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeGemini}
	assert.Equal(t, signedToolCallRequest, string(withoutForeignSignatures(httptest.NewRequest(http.MethodPost, "/", nil).Context(), gemini, reqbody.Parse([]byte(signedToolCallRequest))).Bytes()))
}

func TestForeignTextThoughtSignatureRetry(t *testing.T) {
	for _, tc := range []struct {
		name, path, body string
	}{
		{"Chat", "/v1/chat/completions", `{"model":"gemini-4-hydrogen","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"previous answer","provider_specific_fields":{"thought_signatures":[{"start":0,"end":15,"signature":"c2ln"}]}},{"role":"user","content":"continue"}]}`},
		{"Responses", "/v1/responses", `{"model":"gemini-4-hydrogen","input":[{"role":"user","content":"hi"},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"previous answer","thought_signature":"c2ln"}]},{"role":"user","content":"continue"}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := &recordingUpstream{answer: rejectThoughtSignature}
			server := upstream.server(t)
			defer server.Close()
			prx := twoGeminiAccountProxy(server.URL, server.URL)
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest(tc.path, tc.body))
			got := upstream.received()
			require.Len(t, got, 2)
			assert.Contains(t, got[0], realThoughtSignature)
			assert.NotContains(t, got[1], realThoughtSignature)
			assert.Contains(t, got[1], "previous answer")
			assert.Equal(t, http.StatusOK, w.Code, w.Body.String())
		})
	}
}

func TestForeignHistoryRefusalWithoutRepairIsNotRetried(t *testing.T) {
	for _, tc := range []struct {
		name, body, refusal string
	}{
		{"nested ID type", foreignReasoningRequest, `{"error":{"message":"Invalid type for 'input[1].content[0].id': expected a string."}}`},
		{"no removable history", `{"model":"gpt-4","input":[{"role":"user","content":"hi"}]}`, foreignReasoningRejection},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, tc.refusal)
			}}
			server := upstream.server(t)
			defer server.Close()
			prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
				Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "key", RPM: 100, TPM: 100000,
			}).WithMaxProviderRetries(3).Build()
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/responses", tc.body))
			assert.Equal(t, http.StatusBadRequest, w.Code)
			assert.Len(t, upstream.received(), 1)
		})
	}
}
