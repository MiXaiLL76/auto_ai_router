package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	pricingmodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// recordClientSpans returns a context with a recording span in it, as the
// server span is in production, and a function that ends it and returns the
// aar.* attributes of the client spans beneath it (one per upstream
// request), in the order they began.
func recordClientSpans(t *testing.T) (context.Context, func() []map[string]any) {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { _ = provider.Shutdown(context.Background()) })
	ctx, root := provider.Tracer("test").Start(context.Background(), "POST /v1/chat/completions")
	return ctx, func() []map[string]any {
		root.End()
		var clients []sdktrace.ReadOnlySpan
		for _, span := range recorder.Ended() {
			if span.SpanKind() == trace.SpanKindClient {
				clients = append(clients, span)
			}
		}
		sort.Slice(clients, func(i, j int) bool { return clients[i].StartTime().Before(clients[j].StartTime()) })
		attempts := make([]map[string]any, 0, len(clients))
		for _, span := range clients {
			attrs := map[string]any{}
			for _, kv := range span.Attributes() {
				if strings.HasPrefix(string(kv.Key), "aar.") {
					attrs[string(kv.Key)] = kv.Value.AsInterface()
				}
			}
			attempts = append(attempts, attrs)
		}
		return attempts
	}
}

// tracedChatRequest sends one chat request through prx and returns the
// response and its upstream requests' attributes.
func tracedChatRequest(t *testing.T, prx *Proxy) (*httptest.ResponseRecorder, []map[string]any) {
	t.Helper()
	ctx, clientSpans := recordClientSpans(t)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	return w, clientSpans()
}

func statusServer(t *testing.T, status int) *httptest.Server {
	t.Helper()
	server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		if status != http.StatusOK {
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "failed"})
			return
		}
		_ = json.NewEncoder(w).Encode(createMockChatCompletionResponse("chatcmpl-123", "gpt-4", "Hello"))
	}))
	t.Cleanup(server.Close)
	return server
}

// A rate-limited credential, then the fallback: each upstream request's span
// says which attempt of the request it is, to which credential, and why.
func TestProxyRequest_AttemptsOnTheTrace_Fallback(t *testing.T) {
	primary := statusServer(t, http.StatusTooManyRequests)
	fallback := statusServer(t, http.StatusOK)
	prx := NewTestProxyBuilder().WithPrimaryAndFallback(primary.URL, fallback.URL).Build()

	w, attempts := tracedChatRequest(t, prx)

	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, attempts, 2)
	assert.Equal(t, map[string]any{
		"aar.credential": "primary", "aar.attempt.number": int64(1), "aar.attempt.kind": httputil.AttemptFirst,
		"aar.connection.reused": false, "aar.error.message": "failed",
	}, attempts[0], "the refused attempt, with what the provider said")
	assert.Equal(t, map[string]any{
		"aar.credential": "fallback", "aar.attempt.number": int64(2), "aar.attempt.kind": httputil.AttemptFallback,
		"aar.attempt.reason": string(RetryReasonRateLimit), "aar.connection.reused": false,
	}, attempts[1])
}

// The spend event of a request that was answered by its second attempt says
// how its time divided: what the first attempt cost, and the serving
// attempt's waits for a connection and for the first byte.
func TestProxyRequest_SpendEventStages(t *testing.T) {
	const refusalTakes, answerTakes = 60 * time.Millisecond, 40 * time.Millisecond
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(refusalTakes)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_ = json.NewEncoder(w).Encode(map[string]string{"error": "failed"})
	}))
	defer primary.Close()
	fallback := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(answerTakes)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(createMockChatCompletionResponse("chatcmpl-123", "gpt-4", "Hello"))
	}))
	defer fallback.Close()
	prx := NewTestProxyBuilder().WithPrimaryAndFallback(primary.URL, fallback.URL).Build()
	events := &stubKafkaManager{enabled: true}
	prx.kafkaLog = events
	setTestModelPrice(prx, "gpt-4", &pricingmodels.ModelPrice{})

	w, _ := tracedChatRequest(t, prx)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.Len(t, events.events, 1)
	event := events.events[0]
	assert.Equal(t, "fallback", event.CredentialName)
	assert.Equal(t, 2, event.UpstreamAttempts)
	assert.Len(t, event.TraceID, 32)
	require.NotNil(t, event.RetryMs)
	require.NotNil(t, event.ConnWaitMs)
	require.NotNil(t, event.TTFBMs)
	require.NotNil(t, event.ConnReused)
	assert.False(t, *event.ConnReused, "the serving attempt had its connection opened")
	assert.Nil(t, event.ExitRTTMs, "no proxy on the way")
	assert.Nil(t, event.ExitConnectMs)
	assert.GreaterOrEqual(t, *event.RetryMs, refusalTakes.Milliseconds(), "the refused attempt")
	assert.GreaterOrEqual(t, *event.TTFBMs, answerTakes.Milliseconds()-1, "the serving attempt's wait for the first byte")
	assert.Less(t, *event.TTFBMs, refusalTakes.Milliseconds()+answerTakes.Milliseconds(), "and not the refused attempt's")
	require.NotNil(t, event.UpstreamSendMs)
	assert.LessOrEqual(t, *event.UpstreamSendMs+*event.RetryMs+*event.ConnWaitMs+*event.TTFBMs, event.DurationMs,
		"the stages are parts of the request's duration")

	require.Len(t, event.Attempts, 2, "and it carries both attempts")
	refused, final := event.Attempts[0], event.Attempts[1]
	assert.Equal(t, "primary", refused.Credential)
	assert.Equal(t, httputil.AttemptFirst, refused.Kind)
	assert.Equal(t, http.StatusTooManyRequests, refused.HTTPStatus, "what the provider answered")
	assert.Equal(t, string(RetryReasonRateLimit), refused.RetryReason)
	assert.False(t, refused.IsFinal)
	assert.GreaterOrEqual(t, refused.DurationMs, refusalTakes.Milliseconds())
	assert.Equal(t, "fallback", final.Credential)
	assert.Equal(t, httputil.AttemptFallback, final.Kind)
	assert.Equal(t, http.StatusOK, final.HTTPStatus)
	assert.Empty(t, final.RetryReason)
	assert.True(t, final.IsFinal)
	assert.Equal(t, event.TTFBMs, final.TTFBMs, "the event's own stages are the final attempt's")
	assert.Equal(t, event.ConnReused, final.ConnReused)
}

// A request no provider answered: its one attempt is the final one, with
// no status and the error that left it without one.
func TestProxyRequest_SpendEventAttemptWithoutAResponse(t *testing.T) {
	gone := newIPv4Server(t, http.NotFoundHandler())
	gone.Close()
	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: gone.URL, APIKey: "key", RPM: 100, TPM: 10000},
	).Build()
	events := &stubKafkaManager{enabled: true}
	prx.kafkaLog = events
	setTestModelPrice(prx, "gpt-4", &pricingmodels.ModelPrice{})

	w, _ := tracedChatRequest(t, prx)

	require.GreaterOrEqual(t, w.Code, http.StatusInternalServerError, w.Body.String())
	require.Len(t, events.events, 1)
	event := events.events[0]
	assert.Equal(t, "failure", event.Status)
	require.Len(t, event.Attempts, 1)
	attempt := event.Attempts[0]
	assert.Equal(t, "primary", attempt.Credential)
	assert.Zero(t, attempt.HTTPStatus, "no response")
	assert.Equal(t, "*net.OpError", attempt.ErrorType)
	assert.Contains(t, attempt.ErrorMessage, "connection refused")
	assert.True(t, attempt.IsFinal, "its outcome is the request's")
}

// A failing credential, then the next one of the same pool: a retry, for
// the reason the first failed.
func TestProxyRequest_AttemptsOnTheTrace_Retry(t *testing.T) {
	broken := statusServer(t, http.StatusInternalServerError)
	working := statusServer(t, http.StatusOK)
	credential := func(name, baseURL string) config.CredentialConfig {
		return config.CredentialConfig{Name: name, Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: baseURL, RPM: 100, TPM: 10000}
	}
	prx := NewTestProxyBuilder().
		WithCredentials(credential("broken", broken.URL), credential("working", working.URL)).
		WithMaxProviderRetries(1).
		Build()

	// The balancer may start from either credential: ask until a request met
	// the broken one first.
	for range 4 {
		w, attempts := tracedChatRequest(t, prx)
		require.Equal(t, http.StatusOK, w.Code)
		if len(attempts) == 1 {
			assert.Equal(t, "working", attempts[0]["aar.credential"])
			assert.Equal(t, httputil.AttemptFirst, attempts[0]["aar.attempt.kind"])
			continue
		}
		require.Len(t, attempts, 2)
		assert.Equal(t, "broken", attempts[0]["aar.credential"])
		assert.Equal(t, int64(1), attempts[0]["aar.attempt.number"])
		assert.Equal(t, httputil.AttemptFirst, attempts[0]["aar.attempt.kind"])
		assert.NotContains(t, attempts[0], "aar.attempt.reason")
		assert.Equal(t, "working", attempts[1]["aar.credential"])
		assert.Equal(t, int64(2), attempts[1]["aar.attempt.number"])
		assert.Equal(t, httputil.AttemptRetry, attempts[1]["aar.attempt.kind"])
		assert.Equal(t, string(RetryReasonServerErr), attempts[1]["aar.attempt.reason"])
		return
	}
	t.Fatal("no request met the broken credential first")
}

// force_stream_for_ttft reads the stream itself, and when the stream breaks
// it sends the request to the next credential: that send is the request's
// second attempt, after the one whose stream broke.
func TestHandleSimulatedNonStream_RetryIsTheNextAttempt(t *testing.T) {
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"answer"},"finish_reason":"stop"}]}`,
		))
	}))
	defer secondary.Close()
	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).Build()

	ctx, clientSpans := recordClientSpans(t)
	ctx = httputil.WithAttempts(ctx)
	attempts := httputil.AttemptsFrom(ctx)
	attempts.Begin("primary") // the send whose response is read below
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body: io.NopCloser(&errReader{data: []byte(openAIChatSSE(
			`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`,
		)), err: io.ErrUnexpectedEOF}),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-req", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid"}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, &orchestratedRequest{streaming: false}, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, 2, attempts.Count(), "the first send is counted once, by the loop that sent it")
	list := attempts.List("secondary", time.Now())
	require.Len(t, list, 2)
	assert.Equal(t, string(RetryReasonNetErr), list[0].RetryReason, "why the first attempt was left")
	assert.False(t, list[0].IsFinal)
	assert.Equal(t, http.StatusOK, list[1].Status)
	assert.True(t, list[1].IsFinal)
	assert.Equal(t, []map[string]any{{
		"aar.credential": "secondary", "aar.attempt.number": int64(2), "aar.attempt.kind": httputil.AttemptRetry,
		"aar.attempt.reason": string(RetryReasonNetErr), "aar.connection.reused": false,
	}}, clientSpans())
}

// recordSpans returns a context with a recording span in it, as the
// server span is in production, and a function that ends it and returns it
// with the client spans beneath it.
func recordSpans(t *testing.T) (context.Context, func() (sdktrace.ReadOnlySpan, []sdktrace.ReadOnlySpan)) {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { _ = provider.Shutdown(context.Background()) })
	ctx, root := provider.Tracer("test").Start(context.Background(), "POST /v1/chat/completions")
	return ctx, func() (sdktrace.ReadOnlySpan, []sdktrace.ReadOnlySpan) {
		root.End()
		var request sdktrace.ReadOnlySpan
		var clients []sdktrace.ReadOnlySpan
		for _, span := range recorder.Ended() {
			switch {
			case span.SpanContext().SpanID() == root.SpanContext().SpanID():
				request = span
			case span.SpanKind() == trace.SpanKindClient:
				clients = append(clients, span)
			}
		}
		return request, clients
	}
}

// failedAttempts are the attributes of a span's attempt_failed events.
func failedAttempts(span sdktrace.ReadOnlySpan) []map[string]any {
	var failed []map[string]any
	for _, event := range span.Events() {
		if event.Name != markFailedAttempt {
			continue
		}
		attrs := map[string]any{}
		for _, kv := range event.Attributes {
			attrs[string(kv.Key)] = kv.Value.AsInterface()
		}
		failed = append(failed, attrs)
	}
	return failed
}

// An aggregator's error event at the end of a 2xx stream, as OpenRouter sends it.
const upstreamErrorEvent = `{"id":"gen-1","object":"chat.completion.chunk","model":"gpt-4o","provider":"Acme","choices":[],"error":{"code":502,"message":"Upstream error from Acme: the model broke","metadata":{"error_type":"provider_unavailable"}}}`

// A 2xx stream that ends in a provider's error event is retried for that
// error, not for a broken connection, and the request's span keeps what the
// provider said: the attempt's own span ended with the stream.
func TestHandleSimulatedNonStream_StreamErrorEventIsTheRetryReason(t *testing.T) {
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"answer"},"finish_reason":"stop"}]}`,
		))
	}))
	defer secondary.Close()
	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).Build()

	ctx, spans := recordSpans(t)
	ctx = httputil.WithAttempts(ctx)
	httputil.AttemptsFrom(ctx).Begin("primary") // the send whose response is read below
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body: io.NopCloser(strings.NewReader(openAIChatSSE(
			`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`,
			upstreamErrorEvent,
		))),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-req", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid"}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, &orchestratedRequest{streaming: false}, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	request, clients := spans()
	require.Len(t, clients, 1)
	var reason string
	for _, kv := range clients[0].Attributes() {
		if kv.Key == "aar.attempt.reason" {
			reason = kv.Value.AsString()
		}
	}
	assert.Equal(t, string(RetryReasonServerErr), reason)
	assert.Equal(t, []map[string]any{{
		"aar.credential": "primary", "aar.attempt.number": int64(1),
		"aar.error.message": "Upstream error from Acme: the model broke", "aar.error.code": "502",
	}}, failedAttempts(request))
}

// With no credential left, the last attempt's stream error is the request's
// outcome, and the request's span says what each provider answered.
func TestHandleSimulatedNonStream_LastStreamErrorIsTheOutcome(t *testing.T) {
	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).Build()

	ctx, spans := recordSpans(t)
	ctx = httputil.WithAttempts(ctx)
	httputil.AttemptsFrom(ctx).Begin("primary")
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(openAIChatSSE(upstreamErrorEvent))),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-req", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid"}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, &orchestratedRequest{streaming: false}, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{"primary": true}, map[string]bool{"primary": true}, 0)

	require.GreaterOrEqual(t, w.Code, http.StatusInternalServerError, w.Body.String())
	assert.Equal(t, "failure", logCtx.Status)
	assert.Equal(t, "stream_error", logCtx.StreamOutcome)
	request, _ := spans()
	assert.Equal(t, []map[string]any{{
		"aar.credential": "primary", "aar.attempt.number": int64(1),
		"aar.error.message": "Upstream error from Acme: the model broke", "aar.error.code": "502",
	}}, failedAttempts(request))
}
