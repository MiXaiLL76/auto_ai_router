package proxy

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/textproto"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/balancer"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/fail2ban"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNew(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithMasterKey("test-master-key").
		WithSingleCredential("test", config.ProviderTypeProxy, "http://test.com", "upstream-key-1").
		Build()

	assert.NotNil(t, prx)
	assert.Equal(t, "test-master-key", prx.masterKey)
	assert.Equal(t, 10, prx.maxBodySizeMB)
	assert.Equal(t, 30*time.Second, prx.requestTimeout)
	assert.NotNil(t, prx.client)
}

func TestProxyRequest_MissingAuthorization(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithSingleCredential("test", config.ProviderTypeProxy, "http://test.com", "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusUnauthorized, w.Code)
	assert.Contains(t, w.Body.String(), "Missing Authorization header")
}

func TestProxyRequest_InvalidAuthorizationFormat(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithSingleCredential("test", config.ProviderTypeProxy, "http://test.com", "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.Header.Set("Authorization", "InvalidFormat")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusUnauthorized, w.Code)
	assert.Contains(t, w.Body.String(), "Invalid Authorization header format")
}

func TestProxyRequest_InvalidMasterKey(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithMasterKey("correct-key").
		WithSingleCredential("test", config.ProviderTypeProxy, "http://test.com", "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	req.Header.Set("Authorization", "Bearer wrong-key")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusUnauthorized, w.Code)
	assert.Contains(t, w.Body.String(), "Invalid master key")
}

func TestProxyRequest_ValidRequest(t *testing.T) {
	// Create mock upstream server
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Verify upstream receives correct Authorization header
		assert.Contains(t, r.Header.Get("Authorization"), "Bearer upstream-key-")

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{"result": "success"})
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	reqBody := `{"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
	assert.Contains(t, w.Body.String(), "success")
}

func TestProxyRequest_StreamingImmediateRateLimitEventReturns429(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `data: {"type":"response.failed","response":{"id":"resp_1","status":"failed","error":{"code":"rate_limit_exceeded","message":"Request failed"}}}`+"\n\n")
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	reqBody := `{"model":"gpt-4","stream":true,"messages":[{"role":"user","content":"Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusTooManyRequests, w.Code)
	assert.Contains(t, w.Header().Get("Content-Type"), "application/json")
	assert.Contains(t, w.Body.String(), "rate_limit_error")
	assert.NotContains(t, w.Body.String(), "response.failed")
}

func TestProxyRequest_NonStreamingRateLimitBodyReturns429(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"error":{"code":"rate_limit_exceeded","message":"Request failed"}}`)
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	reqBody := `{"model":"gpt-4","messages":[{"role":"user","content":"Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusTooManyRequests, w.Code)
	id := w.Header().Get(requestid.Header)
	assert.NotEmpty(t, id)
	assert.Contains(t, w.Body.String(), "rate_limit_error")
	assert.Contains(t, w.Body.String(), `"request_id":"`+id+`"`)
	assert.NotContains(t, w.Body.String(), "rate_limit_exceeded")
}

func TestProxyRequest_NonStreamingBadRequestRateLimitBodyReturns429(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"code":"rate_limit_exceeded","message":"Request failed"}}`)
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	reqBody := `{"model":"gpt-4","messages":[{"role":"user","content":"Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusTooManyRequests, w.Code)
	assert.Contains(t, w.Body.String(), "rate_limit_error")
	assert.NotContains(t, w.Body.String(), "rate_limit_exceeded")
}

func TestProxyRequest_NonStreamingFailedResponseBodyReturns500(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"id":"resp_1","object":"response","status":"failed","error":{"code":"server_error","message":"Request failed"}}`)
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("openai", config.ProviderTypeOpenAI, mockServer.URL, "upstream-key-1").
		Build()

	reqBody := `{"model":"gpt-4","messages":[{"role":"user","content":"Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusInternalServerError, w.Code)
	assert.Contains(t, w.Body.String(), "server_error")
	assert.NotContains(t, w.Body.String(), "resp_1")
}

func TestProxyRequest_WithModel(t *testing.T) {
	// Create mock upstream server
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{"result": "ok"})
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	reqBody := `{"model": "gpt-4", "messages": [{"role": "user", "content": "Test"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
}

func TestProxyRequest_NoCredentialsAvailable(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	f2b := fail2ban.New(1, 0, []int{500})
	rl := ratelimit.New()

	credentials := []config.CredentialConfig{
		{Name: "test1", APIKey: "key1", BaseURL: "http://test.com", RPM: 100},
	}

	for _, cred := range credentials {
		rl.AddCredential(cred.Name, cred.RPM)
	}

	bal := balancer.New(credentials, f2b, rl)

	// Ban the only credential for the model used in the request
	f2b.RecordResponse("test1", "gpt-4", 500)

	metrics := monitoring.New(false)
	tm := createTestTokenManager(logger)
	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "master-key", rl, tm, createTestModelManager(logger), "test-version", "test-commit")

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"test"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusTooManyRequests, w.Code)
}

func TestProxyRequest_RateLimitExceeded(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	f2b := fail2ban.New(3, 0, []int{500})
	rl := ratelimit.New()

	credentials := []config.CredentialConfig{
		{Name: "test1", APIKey: "key1", BaseURL: "http://test.com", RPM: 1}, // Very low RPM
	}

	for _, cred := range credentials {
		rl.AddCredential(cred.Name, cred.RPM)
	}

	bal := balancer.New(credentials, f2b, rl)
	metrics := monitoring.New(false)
	tm := createTestTokenManager(logger)
	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "master-key", rl, tm, createTestModelManager(logger), "test-version", "test-commit")

	// Manually trigger rate limiter to exhaust the limit
	rl.Allow("test1")

	// Next request should fail due to rate limit
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"test"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusTooManyRequests, w.Code)
}

func TestProxyRequest_UpstreamError(t *testing.T) {
	// Create mock server that returns error
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error": "upstream error"}`))
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"test"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusInternalServerError, w.Code)
}

// TestProxyRequest_SingleCredentialNoFallback_Real429SetsRetryAfter reproduces
// the exact production scenario reported for deepseek-v4-flash-0731: a model
// with a single direct-provider credential and zero fallback credentials
// configured. TryFallbackProxy has nothing to even attempt (NextFallbackProxy...
// finds no candidate), so it returns early without ever calling
// writeFallbackResponse — the real upstream 429 falls straight through to the
// normal response-writing path instead. That path must still guarantee
// Retry-After via ensureRetryAfterOn429.
func TestProxyRequest_SingleCredentialNoFallback_Real429SetsRetryAfter(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"code":"429","message":"Rate limit exceeded","param":null,"type":"rate_limit_error"}}`)
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("alibabacloud-ru-international", config.ProviderTypeOpenAI, mockServer.URL, "upstream-key-1").
		Build()

	reqBody := `{"model":"deepseek-v4-flash-0731","messages":[{"role":"user","content":"Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusTooManyRequests, w.Code)
	retryAfter := w.Header().Get("Retry-After")
	require.NotEmpty(t, retryAfter, "a model with a single credential and no fallback must still get Retry-After on a real relayed 429")
	seconds, err := strconv.Atoi(retryAfter)
	require.NoError(t, err)
	assert.GreaterOrEqual(t, seconds, 1)
}

// TestProxyRequest_SingleCredentialNoFallback_PublishesRawErrorBody is a
// regression test for a gap found via an actual end-to-end run against
// docker-compose.kafka.yml (unit tests alone missed it): this is the same
// "real 429 falls straight through to the normal response-writing path"
// scenario as the Real429SetsRetryAfter test above, but that code path
// (proxy.go, the non-streaming "Upstream request completed with error
// status" branch) turned out to be the one real gap among ~40 call sites
// that set logCtx.Status = "failure" -- it classified logCtx.ErrorMsg but
// never set logCtx.ErrorBodyRaw, so air.raw_bodies.response_body came
// back NULL for what is likely the single most common failure shape (a
// direct, non-retried provider error).
func TestProxyRequest_SingleCredentialNoFallback_PublishesRawErrorBody(t *testing.T) {
	rawBody := `{"error":{"code":"429","message":"Rate limit exceeded","param":null,"type":"rate_limit_error"}}`
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, rawBody)
	}))
	defer mockServer.Close()

	stub := &stubKafkaRawBodyManager{enabled: true}
	prx := NewTestProxyBuilder().
		WithSingleCredential("alibabacloud-ru-international", config.ProviderTypeOpenAI, mockServer.URL, "upstream-key-1").
		Build()
	prx.rawBodyLog = stub
	// logSpendToLiteLLMDB early-returns unless at least one of Postgres or the
	// spend Kafka topic is enabled (rawBodyLogEnabled alone doesn't keep it
	// from bailing out) -- in real deployments kafka.raw_bodies.enabled
	// requires kafka.enabled=true anyway (see Config.Validate()), so this
	// mirrors that, it isn't a workaround for a real gap.
	prx.kafkaLog = &stubKafkaManager{enabled: true}
	// With kafkaLog enabled, logSpendToLiteLLMDB now actually runs (unlike in
	// Real429SetsRetryAfter above, where it silently no-ops) and needs a
	// resolvable price even for this zero-token rejected request.
	setTestModelPrice(prx, "deepseek-v4-flash-0731", &models.ModelPrice{})

	reqBody := `{"model":"deepseek-v4-flash-0731","messages":[{"role":"user","content":"Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusTooManyRequests, w.Code)
	require.Len(t, stub.events, 1, "the real upstream error must publish an raw-body event")
	assert.Equal(t, rawBody, stub.events[0].ResponseBody)
	// maskedUpstreamErrorBody replaces the provider's own text unconditionally
	// for any 4xx/5xx (see internal/proxy/errors.go) -- ClientResponseBody
	// must reflect what the client actually got, which is NOT rawBody, and
	// must match w.Body byte-for-byte (the actual client response).
	assert.NotEqual(t, rawBody, stub.events[0].ClientResponseBody, "the client-facing body must be the masked one, not the raw provider text")
	assert.JSONEq(t, w.Body.String(), stub.events[0].ClientResponseBody)
	assert.Contains(t, stub.events[0].ClientResponseBody, "Rate limit exceeded")
}

func TestProxyRequest_Streaming(t *testing.T) {
	// Create mock server that returns streaming response
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)

		flusher, _ := w.(http.Flusher)
		_, _ = w.Write([]byte("data: {\"chunk\": 1}\n\n"))
		flusher.Flush()
		_, _ = w.Write([]byte("data: {\"chunk\": 2}\n\n"))
		flusher.Flush()
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"test"}],"stream":true}`))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "text/event-stream", w.Header().Get("Content-Type"))
	assert.Contains(t, w.Body.String(), "chunk")
}

func TestHealthCheck_Healthy(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(
			config.CredentialConfig{Name: "test", Type: config.ProviderTypeProxy, BaseURL: "http://test.com", APIKey: "upstream-key-1", RPM: 100, TPM: 10000},
			config.CredentialConfig{Name: "test2", Type: config.ProviderTypeProxy, BaseURL: "http://test.com", APIKey: "upstream-key-2", RPM: 100, TPM: 10000},
		).
		Build()

	healthy, status := prx.HealthCheck()

	assert.True(t, healthy)
	assert.Equal(t, "healthy", status.Status)
	assert.Equal(t, 2, status.TotalCredentials)
	assert.Equal(t, 2, status.CredentialsAvailable)
	assert.Equal(t, 0, status.CredentialsBanned)

	// Check credentials info is present
	assert.NotNil(t, status.Credentials)
	assert.Len(t, status.Credentials, 2)

	// Check models info is present (even if empty)
	assert.NotNil(t, status.Models)
}

func TestHealthCheck_Unhealthy(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	f2b := fail2ban.New(1, 0, []int{500})
	rl := ratelimit.New()

	credentials := []config.CredentialConfig{
		{Name: "test1", APIKey: "key1", BaseURL: "http://test.com", RPM: 100},
		{Name: "test2", APIKey: "key2", BaseURL: "http://test.com", RPM: 100},
	}

	for _, cred := range credentials {
		rl.AddCredential(cred.Name, cred.RPM)
	}

	bal := balancer.New(credentials, f2b, rl)

	// Ban all credentials
	f2b.RecordResponse("test1", "", 500)
	f2b.RecordResponse("test2", "", 500)

	metrics := monitoring.New(false)
	tm := createTestTokenManager(logger)
	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "master-key", rl, tm, createTestModelManager(logger), "test-version", "test-commit")

	healthy, status := prx.HealthCheck()

	assert.False(t, healthy)
	assert.Equal(t, "unhealthy", status.Status)
	assert.Equal(t, 2, status.TotalCredentials)
	assert.Equal(t, 0, status.CredentialsAvailable)
	assert.Equal(t, 2, status.CredentialsBanned)

	// Check credentials info is present even when unhealthy
	assert.NotNil(t, status.Credentials)
	assert.Len(t, status.Credentials, 2)

	// Check models info is present
	assert.NotNil(t, status.Models)
}

func TestHealthCheck_WithModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	f2b := fail2ban.New(3, 0, []int{500})
	rl := ratelimit.New()

	credentials := []config.CredentialConfig{
		{Name: "test1", APIKey: "key1", BaseURL: "http://test.com", RPM: 100, TPM: 100000},
		{Name: "test2", APIKey: "key2", BaseURL: "http://test.com", RPM: 50, TPM: 50000},
	}

	// Create balancer (it will add credentials to rate limiter)
	bal := balancer.New(credentials, f2b, rl)

	// Create model manager with test models
	testModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 10, TPM: 30000},
		{Name: "gpt-3.5-turbo", RPM: 20, TPM: 40000},
	}
	mm := models.New(logger, 50, testModels)
	mm.LoadModelsFromConfig(credentials)

	// Add models to rate limiter
	rl.AddModelWithTPM("test1", "gpt-4", 10, 30000)
	rl.AddModelWithTPM("test1", "gpt-3.5-turbo", 20, 40000)
	rl.AddModelWithTPM("test2", "gpt-4", 5, 15000)
	rl.AddModelWithTPM("test2", "gpt-3.5-turbo", 15, 35000)

	// Simulate some usage
	rl.Allow("test1")
	rl.Allow("test1")
	rl.ConsumeTokens("test1", 5000)

	rl.AllowModel("test1", "gpt-4")
	rl.ConsumeModelTokens("test1", "gpt-4", 2000)

	metrics := monitoring.New(false)
	tm := createTestTokenManager(logger)
	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "master-key", rl, tm, mm, "test-version", "test-commit")

	healthy, status := prx.HealthCheck()

	assert.True(t, healthy)
	assert.Equal(t, "healthy", status.Status)

	// Check credentials info
	assert.NotNil(t, status.Credentials)
	assert.Len(t, status.Credentials, 2)

	// Check test1 credential details
	test1Info, ok := status.Credentials["test1"]
	assert.True(t, ok)
	assert.Equal(t, 2, test1Info.CurrentRPM)
	assert.Equal(t, 5000, test1Info.CurrentTPM)
	assert.Equal(t, 100, test1Info.LimitRPM)
	assert.Equal(t, 100000, test1Info.LimitTPM)

	// Check models info
	assert.NotNil(t, status.Models)
	assert.Len(t, status.Models, 4) // 2 models × 2 credentials = 4 entries

	// Check test1:gpt-4 model details
	gpt4Info, ok := status.Models["test1:gpt-4"]
	assert.True(t, ok)
	assert.Equal(t, "test1", gpt4Info.Credential)
	assert.Equal(t, "gpt-4", gpt4Info.Model)
	assert.Equal(t, 1, gpt4Info.CurrentRPM)    // 1 request made
	assert.Equal(t, 2000, gpt4Info.CurrentTPM) // 2000 tokens consumed
	assert.Equal(t, 10, gpt4Info.LimitRPM)     // RPM limit
	assert.Equal(t, 30000, gpt4Info.LimitTPM)  // TPM limit

	// Check test1:gpt-3.5-turbo model details
	gpt35Info, ok := status.Models["test1:gpt-3.5-turbo"]
	assert.True(t, ok)
	assert.Equal(t, "test1", gpt35Info.Credential)
	assert.Equal(t, "gpt-3.5-turbo", gpt35Info.Model)
	assert.Equal(t, 20, gpt35Info.LimitRPM)    // RPM limit
	assert.Equal(t, 40000, gpt35Info.LimitTPM) // TPM limit
}

func TestExtractModelFromBody(t *testing.T) {
	tests := []struct {
		name              string
		body              string
		expectedModel     string
		expectedStream    bool
		checkModifiedBody bool
	}{
		{
			name:              "valid json with model",
			body:              `{"model": "gpt-4", "messages": []}`,
			expectedModel:     "gpt-4",
			expectedStream:    false,
			checkModifiedBody: false,
		},
		{
			name:              "valid json without model",
			body:              `{"messages": []}`,
			expectedModel:     "",
			expectedStream:    false,
			checkModifiedBody: false,
		},
		{
			name:              "empty body",
			body:              "",
			expectedModel:     "",
			expectedStream:    false,
			checkModifiedBody: false,
		},
		{
			name:              "invalid json",
			body:              `{invalid json}`,
			expectedModel:     "",
			expectedStream:    false,
			checkModifiedBody: false,
		},
		{
			name:              "model is empty string",
			body:              `{"model": "", "messages": []}`,
			expectedModel:     "",
			expectedStream:    false,
			checkModifiedBody: false,
		},
		{
			name:              "streaming request without stream_options",
			body:              `{"model": "gpt-4", "stream": true, "messages": []}`,
			expectedModel:     "gpt-4",
			expectedStream:    true,
			checkModifiedBody: true,
		},
		{
			name:              "streaming request with empty stream_options",
			body:              `{"model": "gpt-4", "stream": true, "stream_options": {}, "messages": []}`,
			expectedModel:     "gpt-4",
			expectedStream:    true,
			checkModifiedBody: true,
		},
		{
			name:              "streaming request with include_usage false",
			body:              `{"model": "gpt-4", "stream": true, "stream_options": {"include_usage": false}, "messages": []}`,
			expectedModel:     "gpt-4",
			expectedStream:    true,
			checkModifiedBody: true,
		},
		{
			name:              "non-streaming request",
			body:              `{"model": "gpt-4", "stream": false, "messages": []}`,
			expectedModel:     "gpt-4",
			expectedStream:    false,
			checkModifiedBody: false,
		},
		{
			name:              "responses API streaming - no stream_options injected",
			body:              `{"model": "gpt-5", "stream": true, "input": "Hello"}`,
			expectedModel:     "gpt-5",
			expectedStream:    true,
			checkModifiedBody: false, // special check below
		},
		{
			name:              "responses API non-streaming",
			body:              `{"model": "gpt-5", "input": "Hello"}`,
			expectedModel:     "gpt-5",
			expectedStream:    false,
			checkModifiedBody: false,
		},
	}

	// Additional check: Responses API streaming must NOT have stream_options
	t.Run("responses API streaming must not inject stream_options", func(t *testing.T) {
		body := `{"model": "gpt-5", "stream": true, "input": "Hello"}`
		result, err := sanitizeAndExtractRequestBody([]byte(body), "application/json", false)
		assert.NoError(t, err)
		assert.True(t, result.Streaming)

		var bodyMap map[string]interface{}
		err = json.Unmarshal(result.Body.Bytes(), &bodyMap)
		assert.NoError(t, err)

		_, hasStreamOptions := bodyMap["stream_options"]
		assert.False(t, hasStreamOptions, "Responses API must not have stream_options injected")
	})

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := sanitizeAndExtractRequestBody([]byte(tt.body), "application/json", false)
			assert.NoError(t, err)
			assert.Equal(t, tt.expectedModel, result.ModelID)
			assert.Equal(t, tt.expectedStream, result.Streaming)

			if tt.checkModifiedBody && result.Streaming {
				// For streaming requests, verify stream_options.include_usage is set to true
				var bodyMap map[string]interface{}
				err := json.Unmarshal(result.Body.Bytes(), &bodyMap)
				assert.NoError(t, err)

				streamOptions, ok := bodyMap["stream_options"].(map[string]interface{})
				assert.True(t, ok, "stream_options should be present")
				assert.Equal(t, true, streamOptions["include_usage"], "include_usage should be true")
			}
		})
	}

	t.Run("multipart image edit extracts model", func(t *testing.T) {
		var buf bytes.Buffer
		writer := multipart.NewWriter(&buf)
		assert.NoError(t, writer.WriteField("model", "gemini-2.5-flash-image-preview"))
		assert.NoError(t, writer.WriteField("prompt", "Edit this"))
		part, err := writer.CreatePart(textproto.MIMEHeader{
			"Content-Disposition": []string{`form-data; name="image"; filename="input.png"`},
			"Content-Type":        []string{"image/png"},
		})
		assert.NoError(t, err)
		_, err = part.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
		assert.NoError(t, err)
		assert.NoError(t, writer.Close())

		result, err := sanitizeAndExtractRequestBody(buf.Bytes(), writer.FormDataContentType(), false)
		assert.NoError(t, err)
		assert.Equal(t, "gemini-2.5-flash-image-preview", result.ModelID)
		assert.False(t, result.Streaming)
		assert.Equal(t, buf.Bytes(), result.Body.Bytes())
	})
}

func TestIsStreamingResponse(t *testing.T) {
	tests := []struct {
		name        string
		contentType string
		expected    bool
	}{
		{
			name:        "text/event-stream",
			contentType: "text/event-stream",
			expected:    true,
		},
		{
			name:        "application/stream+json",
			contentType: "application/stream+json",
			expected:    true,
		},
		{
			name:        "text/event-stream with charset",
			contentType: "text/event-stream; charset=utf-8",
			expected:    true,
		},
		{
			name:        "application/json",
			contentType: "application/json",
			expected:    false,
		},
		{
			name:        "text/plain",
			contentType: "text/plain",
			expected:    false,
		},
		{
			name:        "empty content type",
			contentType: "",
			expected:    false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resp := &http.Response{
				Header: http.Header{},
			}
			resp.Header.Set("Content-Type", tt.contentType)

			result := IsStreamingResponse(resp)
			assert.Equal(t, tt.expected, result)
		})
	}
}

func TestDecodeResponseBody(t *testing.T) {
	tests := []struct {
		name        string
		body        []byte
		encoding    string
		expected    string
		shouldMatch bool
	}{
		{
			name:        "plain text",
			body:        []byte("plain text response"),
			encoding:    "",
			expected:    "plain text response",
			shouldMatch: true,
		},
		{
			name:        "gzip encoded",
			body:        createGzipBody("gzip compressed text"),
			encoding:    "gzip",
			expected:    "gzip compressed text",
			shouldMatch: true,
		},
		{
			name:        "gzip in content-encoding with case",
			body:        createGzipBody("test data"),
			encoding:    "Gzip",
			expected:    "test data",
			shouldMatch: true,
		},
		{
			name:        "non-gzip encoding",
			body:        []byte("test"),
			encoding:    "deflate",
			expected:    "test",
			shouldMatch: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := decodeResponseBody(tt.body, tt.encoding)
			if tt.shouldMatch {
				assert.Equal(t, tt.expected, result)
			}
		})
	}
}

func TestProxyRequest_HeadersForwarding(t *testing.T) {
	// Create mock server to verify headers
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Verify custom headers are forwarded
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))
		assert.Equal(t, "custom-value", r.Header.Get("X-Custom-Header"))

		// Verify Authorization is replaced with upstream key
		assert.Contains(t, r.Header.Get("Authorization"), "Bearer upstream-key-")
		assert.NotContains(t, r.Header.Get("Authorization"), "master-key")

		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(map[string]string{"result": "ok"})
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"test"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Custom-Header", "custom-value")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
}

func TestProxyRequest_MultipartImageEditConvertedToJSON(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		var bodyMap map[string]interface{}
		err := json.NewDecoder(r.Body).Decode(&bodyMap)
		assert.NoError(t, err)
		assert.NotNil(t, bodyMap["contents"])
		generationConfig, ok := bodyMap["generationConfig"].(map[string]interface{})
		assert.True(t, ok)
		assert.Equal(t, float64(42), generationConfig["seed"])
		assert.InDelta(t, 0.7, generationConfig["temperature"], 1e-6)
		assert.InDelta(t, 0.9, generationConfig["topP"], 1e-6)

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"data":"aW1n","mimeType":"image/png"}}],"role":"model"}}]}`))
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeGemini, mockServer.URL, "upstream-key-1").
		Build()

	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	assert.NoError(t, writer.WriteField("model", "gemini-2.5-flash-image-preview"))
	assert.NoError(t, writer.WriteField("prompt", "Edit this image"))
	assert.NoError(t, writer.WriteField("seed", "42"))
	assert.NoError(t, writer.WriteField("temperature", "0.7"))
	assert.NoError(t, writer.WriteField("top_p", "0.9"))
	part, err := writer.CreatePart(textproto.MIMEHeader{
		"Content-Disposition": []string{`form-data; name="image"; filename="input.png"`},
		"Content-Type":        []string{"image/png"},
	})
	assert.NoError(t, err)
	_, err = part.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'})
	assert.NoError(t, err)
	assert.NoError(t, writer.Close())

	req := httptest.NewRequest("POST", "/v1/images/edits", &buf)
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", writer.FormDataContentType())
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
}

func TestProxyRequest_MultipartImageEditWithFourImagesAndImageConfig(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		var bodyMap map[string]interface{}
		err := json.NewDecoder(r.Body).Decode(&bodyMap)
		assert.NoError(t, err)

		contents, ok := bodyMap["contents"].([]interface{})
		assert.True(t, ok)
		assert.Len(t, contents, 1)
		content, ok := contents[0].(map[string]interface{})
		assert.True(t, ok)
		parts, ok := content["parts"].([]interface{})
		assert.True(t, ok)
		assert.Len(t, parts, 5)

		inlineDataCount := 0
		for _, partValue := range parts {
			part, ok := partValue.(map[string]interface{})
			assert.True(t, ok)
			if _, exists := part["inlineData"]; exists {
				inlineDataCount++
			}
		}
		assert.Equal(t, 4, inlineDataCount)

		generationConfig, ok := bodyMap["generationConfig"].(map[string]interface{})
		assert.True(t, ok)
		assert.Equal(t, float64(42), generationConfig["seed"])
		assert.InDelta(t, 0.0, generationConfig["temperature"], 1e-6)
		assert.InDelta(t, 0.0, generationConfig["topP"], 1e-6)

		imageConfig, ok := generationConfig["imageConfig"].(map[string]interface{})
		assert.True(t, ok)
		assert.Equal(t, "3:4", imageConfig["aspectRatio"])
		assert.Equal(t, "2K", imageConfig["imageSize"])

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"data":"aW1n","mimeType":"image/png"}}],"role":"model"}}]}`))
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeGemini, mockServer.URL, "upstream-key-1").
		Build()

	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	assert.NoError(t, writer.WriteField("model", "gemini-3.1-flash-image-preview"))
	assert.NoError(t, writer.WriteField("prompt", "Edit these images"))
	assert.NoError(t, writer.WriteField("seed", "42"))
	assert.NoError(t, writer.WriteField("temperature", "0"))
	assert.NoError(t, writer.WriteField("top_p", "0"))
	assert.NoError(t, writer.WriteField("image_config", `{"aspect_ratio":"3:4","image_size":"2K"}`))
	for i := 0; i < 4; i++ {
		part, err := writer.CreatePart(textproto.MIMEHeader{
			"Content-Disposition": []string{`form-data; name="image[]"; filename="input.png"`},
			"Content-Type":        []string{"image/png"},
		})
		assert.NoError(t, err)
		_, err = part.Write([]byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', byte(i)})
		assert.NoError(t, err)
	}
	assert.NoError(t, writer.Close())

	req := httptest.NewRequest("POST", "/v1/images/edits", &buf)
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", writer.FormDataContentType())
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
}

func TestProxyRequest_ImageGenerationSamplingParametersConvertedToJSON(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))

		var bodyMap map[string]interface{}
		err := json.NewDecoder(r.Body).Decode(&bodyMap)
		assert.NoError(t, err)
		assert.NotNil(t, bodyMap["contents"])
		generationConfig, ok := bodyMap["generationConfig"].(map[string]interface{})
		assert.True(t, ok)
		assert.Equal(t, float64(42), generationConfig["seed"])
		assert.InDelta(t, 0.7, generationConfig["temperature"], 1e-6)
		assert.InDelta(t, 0.9, generationConfig["topP"], 1e-6)

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"parts":[{"inlineData":{"data":"aW1n","mimeType":"image/png"}}],"role":"model"}}]}`))
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeGemini, mockServer.URL, "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(
		`{"model":"gemini-3.1-flash-image-preview","prompt":"Generate an image","seed":42,"temperature":0.7,"top_p":0.9}`,
	))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
}

func TestProxyRequest_QueryParameters(t *testing.T) {
	// Create mock server to verify query params
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "value1", r.URL.Query().Get("param1"))
		assert.Equal(t, "value2", r.URL.Query().Get("param2"))

		w.WriteHeader(http.StatusOK)
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions?param1=value1&param2=value2", strings.NewReader(`{"model":"gpt-4","messages":[{"role":"user","content":"test"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
}

func TestVisualHealthCheck(t *testing.T) {
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer mockServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, mockServer.URL, "upstream-key-1").
		Build()

	req := httptest.NewRequest("GET", "/vhealth", nil)
	w := httptest.NewRecorder()

	prx.VisualHealthCheck(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "text/html; charset=utf-8", w.Header().Get("Content-Type"))
	assert.NotEmpty(t, w.Body.String())
	assert.Contains(t, w.Body.String(), "html")
}

// Helper function to create gzip-compressed body
func createGzipBody(content string) []byte {
	var buf bytes.Buffer
	gzipWriter := gzip.NewWriter(&buf)
	_, _ = gzipWriter.Write([]byte(content))
	_ = gzipWriter.Close()
	return buf.Bytes()
}

func TestExtractTokensFromResponse(t *testing.T) {
	tests := []struct {
		name     string
		body     string
		credType config.ProviderType
		expected int
	}{
		{
			name:     "OpenAI format with tokens",
			body:     `{"usage": {"total_tokens": 150}}`,
			credType: config.ProviderTypeOpenAI,
			expected: 150,
		},
		{
			name:     "Vertex AI format with tokens",
			body:     `{"usageMetadata": {"totalTokenCount": 200}}`,
			credType: config.ProviderTypeVertexAI,
			expected: 200,
		},
		{
			name:     "empty body",
			body:     "",
			credType: config.ProviderTypeOpenAI,
			expected: 0,
		},
		{
			name:     "invalid json",
			body:     `{invalid}`,
			credType: config.ProviderTypeOpenAI,
			expected: 0,
		},
		{
			name:     "no usage field",
			body:     `{"result": "ok"}`,
			credType: config.ProviderTypeOpenAI,
			expected: 0,
		},
		{
			name:     "Responses API format with tokens",
			body:     `{"id":"resp_123","usage":{"input_tokens":100,"output_tokens":50,"total_tokens":150}}`,
			credType: config.ProviderTypeOpenAI,
			expected: 150,
		},
		{
			name:     "Responses API format without total_tokens but with input/output",
			body:     `{"usage":{"input_tokens":100,"output_tokens":50}}`,
			credType: config.ProviderTypeOpenAI,
			expected: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tokens := extractTokensFromResponse([]byte(tt.body), tt.credType)
			assert.Equal(t, tt.expected, tokens)
		})
	}
}

func TestReplaceModelInBody(t *testing.T) {
	tests := []struct {
		name     string
		body     string
		oldModel string
		newModel string
		expected string
	}{
		{
			name:     "simple replacement",
			body:     `{"model":"gpt-4","messages":[]}`,
			oldModel: "gpt-4",
			newModel: "gpt-4o",
			expected: `{"model":"gpt-4o","messages":[]}`,
		},
		{
			name:     "replacement with space after colon",
			body:     `{"model": "gpt-4", "messages": []}`,
			oldModel: "gpt-4",
			newModel: "gpt-4o",
			expected: `{"model": "gpt-4o", "messages": []}`,
		},
		{
			name:     "no match (model not found)",
			body:     `{"model":"gpt-4o","messages":[]}`,
			oldModel: "gpt-4",
			newModel: "gpt-4o",
			expected: `{"model":"gpt-4o","messages":[]}`,
		},
		{
			name:     "longer alias name",
			body:     `{"model":"claude","messages":[]}`,
			oldModel: "claude",
			newModel: "claude-sonnet-4-20250514",
			expected: `{"model":"claude-sonnet-4-20250514","messages":[]}`,
		},
		{
			name:     "shorter replacement",
			body:     `{"model":"gemini-2.5-flash","messages":[]}`,
			oldModel: "gemini-2.5-flash",
			newModel: "gemini",
			expected: `{"model":"gemini","messages":[]}`,
		},
		{
			name:     "model with special chars in name",
			body:     `{"model":"my/custom-model:v1","messages":[]}`,
			oldModel: "my/custom-model:v1",
			newModel: "real-model",
			expected: `{"model":"real-model","messages":[]}`,
		},
		{
			name:     "does not replace model in messages content",
			body:     `{"model":"gpt-4","messages":[{"content":"use gpt-4 model"}]}`,
			oldModel: "gpt-4",
			newModel: "gpt-4o",
			expected: `{"model":"gpt-4o","messages":[{"content":"use gpt-4 model"}]}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := openai.ReplaceModelInBody([]byte(tt.body), tt.oldModel, tt.newModel)
			assert.Equal(t, tt.expected, string(result))
		})
	}
}

func TestExtractTokensFromStreamingChunk(t *testing.T) {
	tests := []struct {
		name     string
		chunk    string
		expected int
	}{
		{
			name:     "chunk with usage",
			chunk:    "data: {\"usage\": {\"total_tokens\": 100}}\n\n",
			expected: 100,
		},
		{
			name:     "chunk without usage",
			chunk:    "data: {\"choices\": [{\"delta\": {\"content\": \"test\"}}]}\n\n",
			expected: 0,
		},
		{
			name:     "done chunk",
			chunk:    "data: [DONE]\n\n",
			expected: 0,
		},
		{
			name:     "multiple chunks",
			chunk:    "data: {\"choices\": []}\n\ndata: {\"usage\": {\"total_tokens\": 50}}\n\n",
			expected: 50,
		},
		{
			name:     "invalid json",
			chunk:    "data: {invalid}\n\n",
			expected: 0,
		},
		{
			name:     "responses API response.completed event",
			chunk:    "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":200,\"output_tokens\":80,\"total_tokens\":280}}}\n\n",
			expected: 280,
		},
		{
			name:     "responses API top-level usage with total_tokens",
			chunk:    "data: {\"usage\":{\"input_tokens\":100,\"output_tokens\":50,\"total_tokens\":150}}\n\n",
			expected: 150,
		},
		{
			name:     "messages API flat usage",
			chunk:    "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"input_tokens\":70,\"output_tokens\":20,\"cache_read_input_tokens\":25,\"cache_creation_input_tokens\":5}}\n\n",
			expected: 120,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tokens := extractTokensFromStreamingChunk([]byte(tt.chunk))
			assert.Equal(t, tt.expected, tokens)
		})
	}
}
