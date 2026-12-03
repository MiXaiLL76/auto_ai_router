package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const nonStreamChatRequestBody = `{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}`

const nonStreamChatResponseBody = `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gpt-4","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`

// TestAttemptPeekBudget pins the per-attempt cap derived from the model's
// commit_deadline: it must never let an attempt run past the deadline, must
// keep attempt_reserve for a following attempt, and must ignore the reserve on
// the last attempt.
func TestAttemptPeekBudget(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := &config.CredentialConfig{Name: "ali"}

	t.Run("no commit deadline keeps the caller budget", func(t *testing.T) {
		budget, ok := prx.attemptPeekBudget(time.Now(), cred, "m", 900*time.Millisecond, false)
		assert.True(t, ok)
		assert.Equal(t, 900*time.Millisecond, budget)
	})

	t.Run("caps at remaining budget", func(t *testing.T) {
		prx := NewTestProxyBuilder().WithCommitDeadline(10 * time.Second).Build()
		start := time.Now().Add(-2 * time.Second)
		budget, ok := prx.attemptPeekBudget(start, cred, "m", 0, true)
		require.True(t, ok)
		assert.InDelta(t, (8 * time.Second).Seconds(), budget.Seconds(), 0.05)
	})

	t.Run("reserve is held back for a following attempt", func(t *testing.T) {
		prx := NewTestProxyBuilder().
			WithCommitDeadline(10 * time.Second).
			WithAttemptReserve(3 * time.Second).
			Build()
		start := time.Now().Add(-2 * time.Second)
		budget, ok := prx.attemptPeekBudget(start, cred, "m", 0, false)
		require.True(t, ok)
		assert.InDelta(t, (5 * time.Second).Seconds(), budget.Seconds(), 0.05,
			"10s - 2s elapsed - 3s reserve")
	})

	t.Run("last attempt ignores the reserve", func(t *testing.T) {
		prx := NewTestProxyBuilder().
			WithCommitDeadline(10 * time.Second).
			WithAttemptReserve(3 * time.Second).
			Build()
		start := time.Now().Add(-2 * time.Second)
		budget, ok := prx.attemptPeekBudget(start, cred, "m", 0, true)
		require.True(t, ok)
		assert.InDelta(t, (8 * time.Second).Seconds(), budget.Seconds(), 0.05)
	})

	t.Run("reserve above the remaining budget never aborts a runnable attempt", func(t *testing.T) {
		// reserve >= commit can only be configured across levels (validation
		// rejects it at one level). It must not make a first attempt look
		// exhausted: that used to close an already-answered upstream without
		// reading a byte.
		prx := NewTestProxyBuilder().
			WithCommitDeadline(2 * time.Second).
			WithAttemptReserve(5 * time.Second).
			Build()
		budget, ok := prx.attemptPeekBudget(time.Now(), cred, "m", 0, false)
		require.True(t, ok, "reserve arithmetic must never report a fresh attempt as exhausted")
		assert.Greater(t, budget, time.Duration(0))
	})

	t.Run("exhausted budget is not ok", func(t *testing.T) {
		prx := NewTestProxyBuilder().WithCommitDeadline(20 * time.Millisecond).Build()
		start := time.Now().Add(-time.Second)
		_, ok := prx.attemptPeekBudget(start, cred, "m", 0, false)
		assert.False(t, ok)
	})

	t.Run("smaller first_token_timeout still wins", func(t *testing.T) {
		prx := NewTestProxyBuilder().WithCommitDeadline(10 * time.Second).Build()
		budget, ok := prx.attemptPeekBudget(time.Now(), cred, "m", 500*time.Millisecond, true)
		require.True(t, ok)
		assert.Equal(t, 500*time.Millisecond, budget)
	})
}

// TestEffectiveLatencyDeadline_ModelOverrideWins covers the model -> credential
// -> server chain for the commit budget knobs.
func TestEffectiveLatencyDeadline_ModelOverrideWins(t *testing.T) {
	manager := models.New(testhelpers.NewTestLogger(), 50, []config.ModelRPMConfig{
		{Name: "fast", Credential: "ali", CommitDeadline: 2 * time.Second, AttemptReserve: 500 * time.Millisecond},
		{Name: "opted-out", Credential: "ali", CommitDeadline: -time.Second},
	})
	prx := NewTestProxyBuilder().
		WithModelManager(manager).
		WithCommitDeadline(6 * time.Second).
		WithAttemptReserve(2 * time.Second).
		Build()
	cred := &config.CredentialConfig{Name: "ali"}

	assert.Equal(t, 2*time.Second, prx.effectiveCommitDeadline(cred, "fast"))
	assert.Equal(t, 500*time.Millisecond, prx.effectiveAttemptReserve(cred, "fast"))

	assert.Equal(t, 6*time.Second, prx.effectiveCommitDeadline(cred, "other"),
		"a model without an override inherits the server value")
	assert.Equal(t, -time.Second, prx.effectiveCommitDeadline(cred, "opted-out"),
		"a negative model value is a real opt-out")
}

// TestCommitDeadline_StreamingReturns408: when every streaming attempt stalls
// past the commit deadline, the miss is reported as the timeout it is -- never
// a fabricated empty 200.
func TestCommitDeadline_StreamingReturns408(t *testing.T) {
	var hits atomic.Int32
	stalling := stallingSSEServer(t, &hits)
	defer stalling.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("only", config.ProviderTypeOpenAI, stalling.URL, "only-key").
		WithCommitDeadline(150 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	start := time.Now()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", streamChatRequestBody))
	elapsed := time.Since(start)

	assert.Equal(t, http.StatusRequestTimeout, w.Code, w.Body.String())
	assert.Less(t, elapsed, 2*time.Second)
}

// TestCommitDeadline_StopsCascadeBeforeReserve: attempt_reserve keeps a miss
// from burning the last of the commit budget on another doomed attempt, so the
// second credential is never contacted.
func TestCommitDeadline_StopsCascadeBeforeReserve(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := stallingSSEServer(t, &primaryHits)
	defer primary.Close()
	secondary := sseServer(t, &secondaryHits, streamOKChunks)
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key",
			RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key",
			Priority: 1, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).
		WithCommitDeadline(300 * time.Millisecond).
		WithAttemptReserve(280 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", streamChatRequestBody))

	assert.Equal(t, http.StatusRequestTimeout, w.Code, w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(0), secondaryHits.Load(),
		"the reserve must stop the cascade before the second credential is tried")
}

// TestCommitDeadline_ServesCascadeWhenBudgetRemains: with enough budget the
// same stall is retried on the next credential and served normally.
func TestCommitDeadline_ServesCascadeWhenBudgetRemains(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := stallingSSEServer(t, &primaryHits)
	defer primary.Close()
	secondary := sseServer(t, &secondaryHits, streamOKChunks)
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key",
			RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key",
			Priority: 1, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).
		WithFirstTokenTimeout(150 * time.Millisecond).
		WithCommitDeadline(3 * time.Second).
		WithAttemptReserve(300 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", streamChatRequestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(1), secondaryHits.Load())
	assert.Contains(t, w.Body.String(), "hello")
}

// TestCommitDeadline_AppliesToPlainNonStream: a plain stream:false request gets
// the commit budget too. The client sees nothing until the whole buffered
// response is read, so the budget bounds the attempt end to end and a stalled
// upstream is reported as a timeout instead of hanging for request_timeout.
func TestCommitDeadline_AppliesToPlainNonStream(t *testing.T) {
	var hits atomic.Int32
	stalling := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		// Hold the response headers past the commit deadline, then answer so
		// the test server can shut down even if the client already gave up.
		select {
		case <-r.Context().Done():
		case <-time.After(500 * time.Millisecond):
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, nonStreamChatResponseBody)
	}))
	defer stalling.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("only", config.ProviderTypeOpenAI, stalling.URL, "only-key").
		WithCommitDeadline(150 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	start := time.Now()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", nonStreamChatRequestBody))
	elapsed := time.Since(start)

	assert.Equal(t, http.StatusRequestTimeout, w.Code, w.Body.String())
	assert.Less(t, elapsed, 2*time.Second, "the commit deadline, not request_timeout, must bound a buffered attempt")
	assert.Equal(t, int32(1), hits.Load())
}

// TestCommitDeadline_AppliesToPlainNonStream_Succeeds: the same buffered path
// must not cut a healthy, fast upstream that answers inside the budget.
func TestCommitDeadline_AppliesToPlainNonStream_Succeeds(t *testing.T) {
	var hits atomic.Int32
	healthy := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, nonStreamChatResponseBody)
	}))
	defer healthy.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("only", config.ProviderTypeOpenAI, healthy.URL, "only-key").
		WithCommitDeadline(5 * time.Second).
		Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", nonStreamChatRequestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), "hello")
	assert.Equal(t, int32(1), hits.Load())
}

// TestCommitDeadline_ProxyLikeCascadeStops: the proxy-like dispatch loop must
// not start another peer-router attempt once the commit budget has run out,
// even though it cannot cap an individual proxy-like call mid-flight.
func TestCommitDeadline_ProxyLikeCascadeStops(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		time.Sleep(150 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":"rate_limit_exceeded"}`)
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, nonStreamChatResponseBody)
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeProxy, BaseURL: primary.URL, APIKey: "primary-key",
			RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "secondary", Type: config.ProviderTypeProxy, BaseURL: secondary.URL, APIKey: "secondary-key",
			Priority: 1, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).
		WithCommitDeadline(80 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", nonStreamChatRequestBody))

	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(0), secondaryHits.Load(),
		"the exhausted commit budget must stop the proxy-like cascade before the next peer")
	assert.NotEqual(t, http.StatusOK, w.Code, "the earlier 429 must not be turned into a success")
}

// TestCommitDeadline_SkipsFallbackProxy: the fallback proxy is one more upstream
// call with no budget cap of its own; once the commit deadline is spent it must
// not run, or the SLA is defeated by a late fallback answer.
func TestCommitDeadline_SkipsFallbackProxy(t *testing.T) {
	var primaryHits, fallbackHits atomic.Int32
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		select {
		case <-r.Context().Done():
		case <-time.After(500 * time.Millisecond):
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, nonStreamChatResponseBody)
	}))
	defer primary.Close()
	fallback := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fallbackHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, nonStreamChatResponseBody)
	}))
	defer fallback.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key",
			RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "fallback", Type: config.ProviderTypeProxy, BaseURL: fallback.URL, APIKey: "fallback-key",
			RPM: 100, TPM: 100000, IsFallback: true,
		},
	).WithMaxProviderRetries(0).
		WithCommitDeadline(120 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	start := time.Now()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", nonStreamChatRequestBody))
	elapsed := time.Since(start)

	assert.Equal(t, http.StatusRequestTimeout, w.Code, w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(0), fallbackHits.Load(),
		"the fallback proxy must be skipped once the commit deadline is exhausted")
	assert.Less(t, elapsed, 2*time.Second)
}

// TestCommitDeadline_SimulatedNonStreamStops: force_stream_for_ttft reassembles
// a streaming upstream into a buffered answer; its own retry loop must respect
// the commit budget instead of running across every credential unbounded.
func TestCommitDeadline_SimulatedNonStreamStops(t *testing.T) {
	var hits atomic.Int32
	stalling := stallingSSEServer(t, &hits)
	defer stalling.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("only", config.ProviderTypeOpenAI, stalling.URL, "only-key").
		WithForceStreamForTTFT(true).
		WithMaxProviderRetries(2).
		WithCommitDeadline(150 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	start := time.Now()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", nonStreamChatRequestBody))
	elapsed := time.Since(start)

	assert.Contains(t, []int{http.StatusRequestTimeout, http.StatusGatewayTimeout, http.StatusBadGateway}, w.Code,
		w.Body.String())
	assert.Less(t, elapsed, 2*time.Second, "the commit deadline must bound the simulated non-stream reassembly")
	assert.Equal(t, int32(1), hits.Load(), "the budget must stop the simulated retry loop after the first attempt")
}
