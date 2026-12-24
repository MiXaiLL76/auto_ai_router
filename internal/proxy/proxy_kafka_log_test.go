package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	pricingmodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/trace"
)

// stubKafkaManager is a minimal kafkalog.Manager test double that records
// every event passed to LogSpend, optionally failing with a fixed error.
type stubKafkaManager struct {
	events  []*kafkalog.SpendEvent
	err     error
	enabled bool
}

func (s *stubKafkaManager) LogSpend(event *kafkalog.SpendEvent) error {
	s.events = append(s.events, event)
	return s.err
}
func (s *stubKafkaManager) IsEnabled() bool       { return s.enabled }
func (s *stubKafkaManager) IsHealthy() bool       { return true }
func (s *stubKafkaManager) Stats() kafkalog.Stats { return kafkalog.Stats{} }
func (s *stubKafkaManager) Shutdown(context.Context) error {
	return nil
}

var _ kafkalog.Manager = (*stubKafkaManager)(nil)

// stubKafkaRawBodyManager mirrors stubKafkaManager for the separate
// raw-bodies write-path (kafkalog.RawBodyManager).
type stubKafkaRawBodyManager struct {
	events  []*kafkalog.RawBodyEvent
	err     error
	enabled bool
}

func (s *stubKafkaRawBodyManager) LogRawBody(event *kafkalog.RawBodyEvent) error {
	s.events = append(s.events, event)
	return s.err
}
func (s *stubKafkaRawBodyManager) IsEnabled() bool       { return s.enabled }
func (s *stubKafkaRawBodyManager) IsHealthy() bool       { return true }
func (s *stubKafkaRawBodyManager) Stats() kafkalog.Stats { return kafkalog.Stats{} }
func (s *stubKafkaRawBodyManager) Shutdown(context.Context) error {
	return nil
}

var _ kafkalog.RawBodyManager = (*stubKafkaRawBodyManager)(nil)

func testLogCtx(t testing.TB) *RequestLogContext {
	t.Helper()
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	startTime := time.Date(2026, 7, 15, 10, 0, 0, 0, time.UTC)
	return &RequestLogContext{
		RequestID: "req-123",
		EventID:   "evt-123",
		StartTime: startTime,
		Request:   req,
		Token:     "sk-test",
		ModelID:   "gpt-4o-mini",
		Credential: &config.CredentialConfig{
			Name:    "openai_primary",
			Type:    config.ProviderTypeOpenAI,
			BaseURL: "https://api.openai.com/v1",
		},
		TokenUsage: &converter.TokenUsage{
			PromptTokens:         100,
			CompletionTokens:     50,
			WebSearchRequests:    2,
			WebSearchContextSize: "high",
		},
		UpstreamSendTime: startTime.Add(500 * time.Millisecond),
		SessionID:        "session-1",
	}
}

func setTestModelPrice(prx *Proxy, modelID string, price *pricingmodels.ModelPrice) {
	registry := pricingmodels.NewModelPriceRegistry()
	registry.Update(map[string]*pricingmodels.ModelPrice{modelID: price})
	prx.priceRegistry = registry
}

func TestBuildKafkaSpendEvent_BasicMapping(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.Request.Header.Set("User-Agent", "OpenAI/Python 1.99.0")
	endTime := logCtx.StartTime.Add(1230 * time.Millisecond)

	event := prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
		"user-1", "team-1", "org-1", "end-user@example.com", "api.openai.com", testOutcome(logCtx, "success"),
		0.00057, nil, 4.2, endTime)

	require.NotNil(t, event)
	assert.Equal(t, "req-123", event.RequestID)
	assert.Equal(t, logCtx.StartTime, event.StartTime)
	assert.Equal(t, endTime, event.EndTime)
	assert.Equal(t, int64(1230), event.DurationMs)
	require.NotNil(t, event.UpstreamSendMs, "testLogCtx sets UpstreamSendTime, so upstream_send_ms must be present")
	assert.Equal(t, int64(500), *event.UpstreamSendMs, "upstream_send_ms should be StartTime→UpstreamSendTime (500ms in testLogCtx)")
	assert.Equal(t, "acompletion", event.CallType)
	assert.Equal(t, "api.openai.com", event.APIBase)
	assert.Equal(t, "success", event.Status)
	assert.Equal(t, "gpt-4o-mini", event.Model)
	assert.Equal(t, "gpt-4o-mini", event.RealModel, "RealModel should fall back to ModelID when RealModelID is empty")
	assert.Equal(t, "openai_primary:gpt-4o-mini", event.ModelID)
	assert.Equal(t, "openai_primary", event.CredentialName)
	assert.Equal(t, string(config.ProviderTypeOpenAI), event.CredentialType)
	assert.Equal(t, "https://api.openai.com/v1", event.CredentialBaseURL)
	assert.Equal(t, "test-version", event.ServerVersion)
	assert.Equal(t, "test-commit", event.ServerCommit)
	assert.Equal(t, 100, event.PromptTokens)
	assert.Equal(t, 50, event.CompletionTokens)
	assert.Equal(t, 150, event.TotalTokens)
	assert.Equal(t, 2, event.WebSearchRequests)
	assert.Equal(t, "high", event.WebSearchContextSize)
	assert.Equal(t, 0.00057, event.TotalCost)
	assert.Equal(t, "hashed-token", event.APIKeyHash)
	assert.Equal(t, "user-1", event.UserID)
	assert.Equal(t, "OpenAI/Python 1.99.0", event.UserAgent)
	assert.Equal(t, "session-1", event.SessionID)
	assert.Equal(t, 4.2, event.OverheadMs)

	// Not streamed: TTFT fields must stay nil.
	assert.Nil(t, event.CompletionStartTime)
	assert.Nil(t, event.TTFTMs)

	// Body capture is explicitly out of scope: always the zero-value placeholder.
	assert.False(t, event.BodyCaptured)
	assert.Equal(t, 0, event.BodyRequestBytes)
	assert.Equal(t, 0, event.BodyResponseBytes)
}

// TestBuildKafkaSpendEvent_RecordsBillingPriceSource mirrors
// TestAddOrganizationPolicySpendMetadata_RecordsPriceSource for the Kafka
// event: a request billed from the default price list (no organization
// policy, or one without custom pricing) must carry none of the four
// billing_* fields, one with custom pricing must carry the tariff it was
// actually billed from -- file or db, with the DB payload's own
// version/digest when the DB source won, not the file profile's.
func TestBuildKafkaSpendEvent_RecordsBillingPriceSource(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	t.Run("no organization policy: every billing_* field empty", func(t *testing.T) {
		logCtx := testLogCtx(t)
		event := prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
			"user-1", "team-1", "org-1", "end-user@example.com", "api.openai.com", testOutcome(logCtx, "success"),
			0.00057, nil, 4.2, logCtx.StartTime)

		assert.Empty(t, event.BillingPriceSource)
		assert.Empty(t, event.BillingProfileID)
		assert.Empty(t, event.BillingProfileSHA256)
		assert.Empty(t, event.BillingProfileVersion)
	})

	t.Run("file source: profile id and SHA recorded, no version", func(t *testing.T) {
		logCtx := testLogCtx(t)
		logCtx.OrganizationPolicy = &pricingmodels.OrganizationPolicy{PriceProfileID: "profile-1", ProfileSHA256: "file-sha"}
		logCtx.BillingProfileID = "profile-1"
		logCtx.BillingProfileSHA256 = "file-sha"
		logCtx.BillingPriceSource = "file"

		event := prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
			"user-1", "team-1", "org-1", "end-user@example.com", "api.openai.com", testOutcome(logCtx, "success"),
			0.00057, nil, 4.2, logCtx.StartTime)

		assert.Equal(t, "file", event.BillingPriceSource)
		assert.Equal(t, "profile-1", event.BillingProfileID)
		assert.Equal(t, "file-sha", event.BillingProfileSHA256)
		assert.Empty(t, event.BillingProfileVersion)
	})

	t.Run("db source: sha256 and version reflect the DB payload actually billed", func(t *testing.T) {
		logCtx := testLogCtx(t)
		// policy.ProfileSHA256 is the file profile's digest; BillingProfileSHA256
		// is overwritten by applyPriceSourceToLogCtx once the DB source wins
		// (simulated directly here, same as that function does).
		logCtx.OrganizationPolicy = &pricingmodels.OrganizationPolicy{PriceProfileID: "profile-1", ProfileSHA256: "file-sha"}
		logCtx.BillingProfileID = "profile-1"
		logCtx.BillingProfileSHA256 = "db-sha"
		logCtx.BillingProfileVersion = "v3"
		logCtx.BillingPriceSource = "db"

		event := prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
			"user-1", "team-1", "org-1", "end-user@example.com", "api.openai.com", testOutcome(logCtx, "success"),
			0.00057, nil, 4.2, logCtx.StartTime)

		assert.Equal(t, "db", event.BillingPriceSource)
		assert.Equal(t, "profile-1", event.BillingProfileID)
		assert.Equal(t, "db-sha", event.BillingProfileSHA256, "must be the DB payload's digest, not the file profile's")
		assert.Equal(t, "v3", event.BillingProfileVersion)
	})

	t.Run("organization policy without custom pricing: still empty", func(t *testing.T) {
		logCtx := testLogCtx(t)
		// A policy that only sets, say, response_cost_in_body has no
		// price_profile_id, so HasCustomPricing() is false: none of the
		// billing_* fields apply even though OrganizationPolicy is non-nil.
		logCtx.OrganizationPolicy = &pricingmodels.OrganizationPolicy{ReturnResponseCostInBody: true}
		require.False(t, logCtx.OrganizationPolicy.HasCustomPricing())

		event := prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
			"user-1", "team-1", "org-1", "end-user@example.com", "api.openai.com", testOutcome(logCtx, "success"),
			0.00057, nil, 4.2, logCtx.StartTime)

		assert.Empty(t, event.BillingPriceSource)
		assert.Empty(t, event.BillingProfileID)
		assert.Empty(t, event.BillingProfileSHA256)
	})
}

// TestBuildKafkaSpendEvent_RecordsVATIncluded: vat_included is the
// organization's own tax treatment, read via OrganizationPolicy.IncludesVAT()
// -- unlike the billing_* tariff fields, it applies regardless of
// HasCustomPricing(), and is never omitted (always present, true or false).
func TestBuildKafkaSpendEvent_RecordsVATIncluded(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	for _, tc := range []struct {
		name   string
		policy *pricingmodels.OrganizationPolicy
		want   bool
	}{
		{"no organization policy", nil, false},
		{"policy without custom pricing, VAT on", &pricingmodels.OrganizationPolicy{ReturnResponseCostInBody: true, VATIncluded: true}, true},
		{"policy with custom pricing, VAT on", &pricingmodels.OrganizationPolicy{PriceProfileID: "profile-1", VATIncluded: true}, true},
		{"policy with custom pricing, VAT off", &pricingmodels.OrganizationPolicy{PriceProfileID: "profile-1", VATIncluded: false}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logCtx := testLogCtx(t)
			logCtx.OrganizationPolicy = tc.policy

			event := prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
				"user-1", "team-1", "org-1", "end-user@example.com", "api.openai.com", testOutcome(logCtx, "success"),
				0.00057, nil, 4.2, logCtx.StartTime)

			assert.Equal(t, tc.want, event.VATIncluded)
		})
	}
}

func TestBuildKafkaSpendEvent_UsesClientResponseID(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.ClientResponseID = "chatcmpl-client-123"

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, "chatcmpl-client-123", event.RequestID)
}

func TestBuildKafkaSpendEvent_TraceID(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	endTime := logCtx.StartTime.Add(time.Second)
	build := func() *kafkalog.SpendEvent {
		return prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
			"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, endTime)
	}

	event := build()
	assert.Empty(t, event.TraceID, "no span on the request, no trace id")
	payload, err := json.Marshal(event)
	require.NoError(t, err)
	assert.NotContains(t, string(payload), "trace_id")

	sc := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID: trace.TraceID{0x4b, 0xf9, 0x2f, 0x35, 0x77, 0xb3, 0x4d, 0xa6, 0xa3, 0xce, 0x92, 0x9d, 0x0e, 0x0e, 0x47, 0x36},
		SpanID:  trace.SpanID{0x00, 0xf0, 0x67, 0xaa, 0x0b, 0xa9, 0x02, 0xb7},
	})
	logCtx.Request = logCtx.Request.WithContext(trace.ContextWithSpanContext(logCtx.Request.Context(), sc))
	assert.Equal(t, "4bf92f3577b34da6a3ce929d0e0e4736", build().TraceID,
		"the request's span names the trace, sampled or not")
}

func TestBuildKafkaSpendEvent_UpstreamAttemptsAndExit(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	endTime := logCtx.StartTime.Add(time.Second)
	build := func() *kafkalog.SpendEvent {
		return prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
			"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, endTime)
	}

	event := build()
	assert.Zero(t, event.UpstreamAttempts, "a request that was never sent upstream")
	assert.Empty(t, event.Exit)
	payload, err := json.Marshal(event)
	require.NoError(t, err)
	assert.Contains(t, string(payload), `"upstream_attempts":0`)
	assert.NotContains(t, string(payload), `"exit"`)
	assert.NotContains(t, string(payload), `"attempts"`)
	for _, stage := range []string{"retry_ms", "conn_wait_ms", "ttfb_ms"} {
		assert.NotContains(t, string(payload), stage, "no attempt, no stages")
	}

	logCtx.Request = logCtx.Request.WithContext(httputil.WithAttempts(logCtx.Request.Context()))
	attempts := httputil.AttemptsFrom(logCtx.Request.Context())
	attempts.Begin("azure_first")
	time.Sleep(15 * time.Millisecond)
	attempts.Next(httputil.AttemptRetry, string(RetryReasonRateLimit))
	attempts.Begin("openai_primary")
	event = build()
	assert.Equal(t, 2, event.UpstreamAttempts)
	assert.Empty(t, event.Exit, "the serving credential's attempt named no exit")
	require.NotNil(t, event.RetryMs)
	assert.GreaterOrEqual(t, *event.RetryMs, int64(15), "what the attempt before the serving one cost")
	assert.Nil(t, event.ConnWaitMs, "no round trip measured a wait")
	assert.Nil(t, event.ConnReused)
	assert.Nil(t, event.TTFBMs)
	assert.Nil(t, event.ExitRTTMs)

	require.Len(t, event.Attempts, 2)
	first, final := event.Attempts[0], event.Attempts[1]
	assert.GreaterOrEqual(t, first.DurationMs, int64(15), "until the next attempt was sent")
	assert.Equal(t, final.StartTime.Sub(first.StartTime).Milliseconds(), *event.RetryMs)
	first.StartTime, first.DurationMs, final.StartTime, final.DurationMs = time.Time{}, 0, time.Time{}, 0
	assert.Equal(t, kafkalog.Attempt{Credential: "azure_first", Kind: httputil.AttemptFirst, RetryReason: string(RetryReasonRateLimit)}, first)
	assert.Equal(t, kafkalog.Attempt{Credential: "openai_primary", Kind: httputil.AttemptRetry, IsFinal: true}, final)
	payload, err = json.Marshal(event)
	require.NoError(t, err)
	assert.Contains(t, string(payload), `"attempts":[{"credential":"azure_first","kind":"first","retry_reason":"rate_limit","http_status":0,"start_time":"`)
	assert.Contains(t, string(payload), `"is_final":false},{"credential":"openai_primary","kind":"retry","http_status":0,"start_time":"`)
}

// The attempt's kind travels in the spend event: air.attempts is the history
// of what the provider said, and a 429 there cannot be told from another 429
// without its subtype -- a per-minute window and a daily quota need opposite
// reactions, and the history is where that is looked up.
func TestSpendAttemptsCarryTheThrottleKind(t *testing.T) {
	out := spendAttempts([]httputil.Attempt{{
		Credential: "azure_first", Kind: httputil.AttemptFirst,
		Status: http.StatusTooManyRequests, ThrottleKind: "per_minute",
	}})
	require.Len(t, out, 1)
	assert.Equal(t, "per_minute", out[0].ThrottleKind)

	payload, err := json.Marshal(out[0])
	require.NoError(t, err)
	assert.Contains(t, string(payload), `"throttle_kind":"per_minute"`)

	// An attempt that ended on anything else carries no kind at all: the
	// field is left out rather than written empty, so an absent kind cannot
	// be mistaken for the classifier's "unknown".
	out = spendAttempts([]httputil.Attempt{{Credential: "azure_first", Status: http.StatusOK}})
	payload, err = json.Marshal(out[0])
	require.NoError(t, err)
	assert.NotContains(t, string(payload), "throttle_kind")
}

// TestBuildKafkaSpendEvent_AirEventIDIsServerEventID guards the dedup key:
// request_id follows the provider's response id, which two calls can share,
// while air_event_id must be the server-minted EventID of this call.
func TestBuildKafkaSpendEvent_AirEventIDIsServerEventID(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.EventID = "evt-456"
	logCtx.ClientResponseID = "chatcmpl-shared"

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, "chatcmpl-shared", event.RequestID)
	assert.Equal(t, "evt-456", event.AirEventID)
}

func TestBuildKafkaSpendEvent_NilTokenUsage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.TokenUsage = nil

	assert.NotPanics(t, func() {
		event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
			"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)
		assert.Equal(t, 0, event.PromptTokens)
		assert.Equal(t, 0, event.TotalTokens)
	})
}

func TestBuildKafkaSpendEvent_NormalizesTokenUsage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.TokenUsage = &converter.TokenUsage{
		PromptTokens:           -100,
		CompletionTokens:       50,
		AudioInputTokens:       -10,
		CachedInputTokens:      -80,
		CachedAudioInputTokens: 40,
		CacheCreationTokens:    10,
		CacheCreation5mTokens:  8,
		CacheCreation1hTokens:  8,
	}

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, 0, event.PromptTokens)
	assert.Equal(t, 50, event.CompletionTokens)
	assert.Equal(t, 50, event.TotalTokens)
	assert.Equal(t, 0, event.AudioInputTokens)
	assert.Equal(t, 0, event.CachedInputTokens)
	assert.Equal(t, 0, event.CachedAudioInputTokens)
	assert.Equal(t, 10, event.CacheCreationTokens)
	assert.Equal(t, 8, event.CacheCreation5mTokens)
	assert.Equal(t, 2, event.CacheCreation1hTokens)
}

func TestBuildKafkaSpendEvent_CacheBreakdownMapped(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.TokenUsage = &converter.TokenUsage{
		PromptTokens:           200,
		CompletionTokens:       50,
		CachedInputTokens:      80,
		CachedAudioInputTokens: 40,
		CacheCreationTokens:    30,
		CacheCreation5mTokens:  10,
		CacheCreation1hTokens:  20,
	}

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, 80, event.CachedInputTokens)
	assert.Equal(t, 40, event.CachedAudioInputTokens)
	assert.Equal(t, 30, event.CacheCreationTokens)
	assert.Equal(t, 10, event.CacheCreation5mTokens)
	assert.Equal(t, 20, event.CacheCreation1hTokens)
	assert.Empty(t, event.CacheType)
}

func TestBuildKafkaSpendEvent_CacheTypeVisibleEvenAtZeroCost(t *testing.T) {
	// CacheType must reach the Kafka event even when the explicit-cache
	// tariff isn't configured and ExplicitCachedInputCost/CachedInputCost
	// both end up zero — the cache mode should still be visible for spend
	// analysis, not only when it produced a non-zero cost.
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.TokenUsage = &converter.TokenUsage{
		PromptTokens:      200,
		CompletionTokens:  50,
		CachedInputTokens: 80,
		CacheType:         converter.CacheTypeExplicit,
	}

	tokenCosts := &converter.TokenCosts{} // no explicit tariff configured -> zero cache cost
	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, tokenCosts, 0, logCtx.StartTime)

	assert.Equal(t, converter.CacheTypeExplicit, event.CacheType)
	assert.Zero(t, event.ExplicitCacheReadCost)
	assert.Zero(t, event.CachedInputCost)
}

func TestBuildKafkaSpendEvent_TTFTComputedWhenStreamed(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.CompletionStartTime = logCtx.StartTime.Add(310 * time.Millisecond)
	endTime := logCtx.StartTime.Add(1230 * time.Millisecond)

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, endTime)

	require.NotNil(t, event.CompletionStartTime)
	assert.Equal(t, logCtx.CompletionStartTime, *event.CompletionStartTime)
	require.NotNil(t, event.TTFTMs)
	assert.Equal(t, int64(310), *event.TTFTMs)
}

func TestBuildKafkaSpendEvent_TokenCostsMapped(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	costs := &converter.TokenCosts{
		InputCost:     0.0003,
		OutputCost:    0.00027,
		WebSearchCost: 0.00011,
		TotalCost:     0.00068,
	}

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), costs.TotalCost, costs, 0, logCtx.StartTime)

	assert.Equal(t, 0.0003, event.InputCost)
	assert.Equal(t, 0.00027, event.OutputCost)
	assert.Equal(t, 0.00011, event.WebSearchCost)
	assert.Equal(t, 0.00068, event.TotalCost)
}

func TestBuildKafkaSpendEvent_ErrorClassOnlyOnFailure(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 429
	// The class is the caller's input now (logSpendToLiteLLMDB derives it once
	// and hands it to every sink), so the test supplies it the same way.
	eventFail := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "failure"), 0, nil, 0, logCtx.StartTime)
	assert.Equal(t, "RateLimitError", eventFail.ErrorClass)

	logCtx2 := testLogCtx(t)
	logCtx2.HTTPStatus = 200
	eventOK := prx.buildKafkaSpendEvent(logCtx2, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx2, "success"), 0, nil, 0, logCtx2.StartTime)
	assert.Empty(t, eventOK.ErrorClass)
}

// TestBuildRawBodyEvent_MapsRawBodies checks that buildRawBodyEvent (the
// separate raw-bodies write-path, see kafkalog.RawBodyEvent) carries the
// raw response body through untouched, keyed on the same
// request_id/server_router_id a matching air.errors row would have so the
// two can be joined. RequestBody stays empty here since
// rawBodyStoreRawBody defaults to false on a bare NewTestProxyBuilder --
// see TestBuildRawBodyEvent_RequestBody{Included,Omitted} for that toggle.
func TestBuildRawBodyEvent_MapsRawBodies(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	rawResponse := `{"error":{"message":"the model produced invalid content","type":"invalid_request_error"}}`

	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 400
	logCtx.ErrorBodyRaw = rawResponse
	logCtx.RequestBodyRaw = "some prompt that should not leak out by default"
	endTime := logCtx.StartTime.Add(250 * time.Millisecond)

	event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), endTime)

	assert.Equal(t, logCtx.spendRequestID(), event.RequestID)
	assert.Equal(t, prx.routerID, event.ServerRouterID)
	assert.Equal(t, logCtx.StartTime, event.StartTime)
	assert.Equal(t, endTime, event.EndTime, "EndTime must be the same value passed in, matching SpendEvent.EndTime for the same request")
	assert.Equal(t, "BadRequestError", event.ErrorClass)
	assert.Equal(t, rawResponse, event.ResponseBody)
	assert.Empty(t, event.RequestBody, "RequestBody must stay empty when rawBodyStoreRawBody is off, even if logCtx captured one")
}

func TestBuildRawBodyEventPublishesProviderErrorTextVerbatim(t *testing.T) {
	// The provider's own error text is what says WHY a request failed, so
	// raw_bodies publishes it as it is -- reducing it to a byte count makes
	// the topic useless for its stated purpose. The client's own request
	// body stays redacted (that one carries the prompt).
	prx := NewTestProxyBuilder().Build()
	prx.rawBodyRedactSensitiveFields = true
	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 400
	logCtx.ErrorBodyRaw = `{"error":{"message":"synthetic-provider-text"}}`
	logCtx.ClientResponseBody = `{"error":{"message":"Invalid request","code":"invalid_request"}}`
	prx.rawBodyStoreRawBody = true
	logCtx.RequestBodyRaw = `{"messages":"[REDACTED]"}`

	event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
	assert.Equal(t, logCtx.ErrorBodyRaw, event.ResponseBody,
		"the provider's own error text is published verbatim")
	assert.Equal(t, logCtx.ClientResponseBody, event.ClientResponseBody,
		"what the client received is published verbatim too -- the router already masked it")
	assert.Equal(t, logCtx.RequestBodyRaw, event.RequestBody)
	assert.Equal(t, "BadRequestError", event.ErrorClass)
}

func TestBuildRawBodyEventKeepsProviderTextWhenRedactionIsOff(t *testing.T) {
	// Both bodies are published verbatim either way; the toggle only governs
	// the client's own REQUEST body.
	prx := NewTestProxyBuilder().Build()
	prx.rawBodyRedactSensitiveFields = false
	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 400
	logCtx.ErrorBodyRaw = `{"error":{"message":"synthetic-provider-text"}}`
	logCtx.ClientResponseBody = `{"error":{"message":"Invalid request","code":"invalid_request"}}`

	event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
	assert.Equal(t, logCtx.ErrorBodyRaw, event.ResponseBody)
	assert.Equal(t, logCtx.ClientResponseBody, event.ClientResponseBody)
}

func TestBuildRawBodyEventMasksProviderTextThatEchoesTheCredential(t *testing.T) {
	// CometAPI and ProMan have been seen to echo the caller's own credential
	// back in their error text, so their provider body is masked even though
	// every other provider's is published verbatim -- and even with the
	// redaction toggle turned OFF: that toggle is a debugging override for
	// the client's own bodies, never a licence to publish a credential.
	for _, cred := range []*config.CredentialConfig{
		{Name: "cometapi-01", Type: config.ProviderTypeCometAPI},
		{Name: "proman-01", Type: config.ProviderTypeProMan},
	} {
		for _, redact := range []bool{true, false} {
			t.Run(cred.Name, func(t *testing.T) {
				prx := NewTestProxyBuilder().Build()
				prx.rawBodyRedactSensitiveFields = redact
				logCtx := testLogCtx(t)
				logCtx.HTTPStatus = 400
				logCtx.Credential = cred
				logCtx.ErrorBodyRaw = `{"error":{"message":"synthetic-oauth-secret"}}`
				logCtx.ClientResponseBody = "synthetic-oauth-secret in provider text"

				event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
				assert.NotContains(t, event.ResponseBody, "synthetic-oauth-secret",
					"a credential echoed back by the provider must not be published")
				assert.Contains(t, event.ResponseBody, "REDACTED")
				// The client-facing body needs the same treatment: on a
				// mid-stream failure it IS the provider's raw text (the router
				// had already relayed those bytes before it could mask them),
				// so publishing it verbatim would publish the credential too.
				assert.NotContains(t, event.ClientResponseBody, "synthetic-oauth-secret",
					"the client-facing body must not carry the credential either")
				assert.Contains(t, event.ClientResponseBody, "REDACTED")
			})
		}
	}
}

// TestProxyRequest_PublishesBothBodiesVerbatim is the end-to-end version of
// the two "published verbatim" rules: through a real request against a mock
// upstream, the raw-body event must carry the provider's own error text AND
// the body the client actually received -- byte for byte what the client
// got. Both were previously reduced to "[REDACTED body bytes=N]", which made
// the topic unable to answer "what did the provider say, and what did the
// client get instead?".
func TestProxyRequest_PublishesBothBodiesVerbatim(t *testing.T) {
	providerBody := `{"error":{"code":"invalid_request_error","message":"The tool_choice parameter does not support being set to required or object in thinking mode","type":"invalid_request_error"}}`
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, providerBody)
	}))
	defer mockServer.Close()

	stub := &stubKafkaRawBodyManager{enabled: true}
	prx := NewTestProxyBuilder().
		WithSingleCredential("openai-main", config.ProviderTypeOpenAI, mockServer.URL, "upstream-key-1").
		Build()
	prx.rawBodyLog = stub
	prx.kafkaLog = &stubKafkaManager{enabled: true}
	prx.rawBodyStoreRawBody = true
	// The production default (kafka.raw_bodies.redact_sensitive_fields:
	// true): the client's own request body keeps its shape but loses its
	// content, while both response bodies are published verbatim.
	prx.rawBodyRedactSensitiveFields = true
	setTestModelPrice(prx, "deepseek-v4-flash-0731", &pricingmodels.ModelPrice{})

	reqBody := `{"model":"deepseek-v4-flash-0731","messages":[{"role":"user","content":"Hello"}]}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadRequest, w.Code)
	require.Len(t, stub.events, 1)
	// The provider's own text, verbatim.
	assert.Equal(t, providerBody, stub.events[0].ResponseBody)
	// What the client actually received, verbatim -- and the router's own
	// masked body, so the provider's free text did NOT reach the client.
	assert.JSONEq(t, w.Body.String(), stub.events[0].ClientResponseBody)
	assert.NotContains(t, stub.events[0].ClientResponseBody, "thinking mode",
		"the client's own body must be the router's masked one, not the provider's text")
	assert.Contains(t, stub.events[0].ClientResponseBody, "Invalid tool_choice")
	// The client's request body is the one that stays redacted.
	assert.Contains(t, stub.events[0].RequestBody, "[REDACTED]")
}

// TestProxyRequest_ForceStreamTerminalErrorPublishesMaskedBody reproduces the
// production leak: force_stream_for_ttft sends a non-streaming request
// upstream as "stream": true, and the provider (Alibaba DashScope's
// compatible-mode, serving qwen/deepseek) answers 2xx but ends the stream
// with a terminal "data_inspection_failed" error event instead of content.
//
// resolveCapturedProviderStreamError/markProxyProviderStreamError stamp
// logCtx.ClientResponseBody with the provider's raw payload under the
// assumption that those bytes were already relayed live to the client -- true
// for a genuinely streaming client, false here: the response is still being
// buffered for reassembly, so nothing has reached the client yet. Before this
// fix, finishSimulatedNonStream published the spend/raw-body row via
// finalizeStreamingLog BEFORE recomputing ClientResponseBody as the masked
// body, so the raw provider text (and its internal completion id) reached
// Kafka/ClickHouse verbatim even though the HTTP response to the client was
// correctly masked.
func TestProxyRequest_ForceStreamTerminalErrorPublishesMaskedBody(t *testing.T) {
	terminalError := `data: {"error":{"code":"data_inspection_failed","param":null,"message":"Output data may contain inappropriate content.","type":"data_inspection_failed"},"id":"chatcmpl-0cb313ad-33cf-9e44-8446-957c0e7f2939"}` + "\n\n"
	mockServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, terminalError+"data: [DONE]\n\n")
	}))
	defer mockServer.Close()

	stub := &stubKafkaRawBodyManager{enabled: true}
	prx := NewTestProxyBuilder().
		WithSingleCredential("alibaba-main", config.ProviderTypeOpenAI, mockServer.URL, "upstream-key-1").
		WithForceStreamForTTFT(true).
		Build()
	prx.rawBodyLog = stub
	prx.kafkaLog = &stubKafkaManager{enabled: true}
	setTestModelPrice(prx, "deepseek-v4.1-flash", &pricingmodels.ModelPrice{})

	reqBody := `{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello"}],"stream":false}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadRequest, w.Code, "body: %s", w.Body.String())
	require.Len(t, stub.events, 1)
	// The client's HTTP response was always masked -- the regression is in
	// what got published alongside it.
	assert.NotContains(t, w.Body.String(), "data_inspection_failed")
	assert.NotContains(t, stub.events[0].ClientResponseBody, "data_inspection_failed",
		"the published ClientResponseBody must be the router's masked body, not the provider's raw terminal-stream-error payload")
	assert.NotContains(t, stub.events[0].ClientResponseBody, "chatcmpl-0cb313ad-33cf-9e44-8446-957c0e7f2939",
		"the provider's internal completion id must not leak into the published client-response body")
	assert.JSONEq(t, w.Body.String(), stub.events[0].ClientResponseBody)
}

func TestProviderBodyCannotEscapeViaSpendErrorMessage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 400
	logCtx.ErrorMsg = "synthetic-provider-secret"
	logCtx.ErrorBodyRaw = `{"error":"synthetic-provider-secret"}`
	event := prx.buildKafkaSpendEvent(logCtx, "cred", "model", "hash", "user", "team", "org", "", "", testOutcome(logCtx, "failure"), 0, nil, 0, logCtx.StartTime)
	assert.NotContains(t, event.ErrorMessage, "synthetic-provider-secret")
	assert.Equal(t, classifiedErrorMessage(400, nil), errorMessageForLog(logCtx))
	assert.Equal(t, "synthetic-provider-secret", logCtx.ErrorMsg, "do not mutate response-path state")
	logCtx.ErrorBodyRaw = ""
	logCtx.ErrorMsg = "LiteLLM DB unavailable"
	assert.Equal(t, "LiteLLM DB unavailable", errorMessageForLog(logCtx))
}

func TestSpendErrorMessageKeepsSafeBadRequestClassification(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{"context window", `{"error":{"message":"This model's maximum context length is exceeded by the request. secret-suffix"}}`, "This model's maximum context length is exceeded by the request"},
		{"required parameter", `{"error":{"message":"Missing required parameter 'prompt'. secret-suffix","param":"prompt"}}`, "Missing required parameter"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logCtx := testLogCtx(t)
			logCtx.HTTPStatus = http.StatusBadRequest
			logCtx.ErrorBodyRaw = tc.body
			logCtx.ErrorMsg = tc.body
			message := errorMessageForLog(logCtx)
			assert.Contains(t, message, tc.want)
			assert.NotContains(t, message, "secret-suffix")
			event := prx.buildKafkaSpendEvent(logCtx, "cred", "model", "hash", "user", "team", "org", "", "", testOutcome(logCtx, "failure"), 0, nil, 0, logCtx.StartTime)
			assert.Equal(t, message, event.ErrorMessage)
		})
	}
}

// TestBuildRawBodyEvent_ErrorOriginSetWhenResponseBodyEmpty reproduces the
// exact motivating case for ErrorOrigin: a 502 with no upstream response at
// all (ResponseBody empty because nothing ever answered), where ErrorOrigin
// is the only field left that says why.
func TestBuildRawBodyEvent_ErrorOriginSetWhenResponseBodyEmpty(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = http.StatusBadGateway
	logCtx.ErrorOrigin = ErrorOriginProxyForwardError
	endTime := logCtx.StartTime.Add(250 * time.Millisecond)

	event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), endTime)

	assert.Empty(t, event.ResponseBody, "no upstream response was ever received for this origin")
	assert.Equal(t, "proxy_forward_error", event.ErrorOrigin)
}

// TestBuildRawBodyEvent_RequestBodyIncludedWhenStoreRawBodyEnabled verifies
// the opt-in: kafka.raw_bodies.store_raw_body=true is the only thing that
// lets RequestBody reach the event.
func TestBuildRawBodyEvent_RequestBodyIncludedWhenStoreRawBodyEnabled(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.rawBodyStoreRawBody = true

	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 400
	logCtx.RequestBodyRaw = `{"messages":[{"role":"user","content":"hello"}]}`

	event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
	assert.Equal(t, logCtx.RequestBodyRaw, event.RequestBody)
}

// TestBuildRawBodyEvent_NoErrorClassOnSuccess guards the store_only_errors
// gating (proxy_log.go): once that toggle is disabled, buildRawBodyEvent
// also runs for successful (2xx) requests, and a "success" status must not
// get a misleading ErrorClass derived from mapHTTPStatusToErrorClass.
func TestBuildRawBodyEvent_NoErrorClassOnSuccess(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 200

	event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "success"), logCtx.StartTime)
	assert.Empty(t, event.ErrorClass)
}

// TestBuildRawBodyEvent_ErrorClassSetOnMidStreamFailureWithHTTP2xx guards a
// real bug: a mid-stream SSE error (provider returns HTTP 200, then sends an
// error event inside the stream -- see stream.go's finalizeStreamingLog)
// sets logCtx.Status = "failure" without touching HTTPStatus, which stays
// 2xx. Gating ErrorClass on a raw "HTTPStatus >= 400" check (instead of the
// canonical status, like buildKafkaSpendEvent does) left this row's
// ErrorClass empty despite ResponseBody/ClientResponseBody being populated
// and the row actually getting published -- so air.raw_bodies.error_class
// silently disagreed with air.spend_logs.error_class for the exact same
// request.
func TestBuildRawBodyEvent_ErrorClassSetOnMidStreamFailureWithHTTP2xx(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 200 // never updated by the mid-stream-error branch in stream.go
	logCtx.ErrorBodyRaw = `{"error":{"message":"content filtered"}}`
	logCtx.ClientResponseBody = logCtx.ErrorBodyRaw

	event := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
	assert.NotEmpty(t, event.ErrorClass, "a canonical-failure row must get a non-empty ErrorClass even with a 2xx HTTPStatus")
}

// TestLogRawBodyToKafka_OnlyCalledOnFailure guards the gate in
// logSpendToLiteLLMDB: the raw-bodies write-path must never publish for a
// successful request, even when logCtx.ErrorBodyRaw is a non-empty leftover
// from an earlier failed attempt on a retried request that ultimately
// succeeded (mirrors TestBuildKafkaSpendEvent_ErrorClassOnlyOnFailure's
// stale-retry concern, but at the call-site gate instead of inside the
// builder, since RawBodyEvent has no "status" field of its own to gate on).
func TestLogRawBodyToKafka_OnlyCalledOnFailure(t *testing.T) {
	stub := &stubKafkaRawBodyManager{enabled: true}
	prx := NewTestProxyBuilder().Build()
	prx.rawBodyLog = stub

	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 400
	logCtx.ErrorBodyRaw = `{"error":"bad request"}`

	prx.logRawBodyToKafka(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime) // simulates what logSpendToLiteLLMDB does when status == "failure"
	require.Len(t, stub.events, 1)
	assert.Equal(t, `{"error":"bad request"}`, stub.events[0].ResponseBody)
}

func TestBuildKafkaSpendEvent_RealModelIDPreserved(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.RealModelID = "gpt-4o-mini-2024-07-18"

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, "gpt-4o-mini-2024-07-18", event.RealModel)
}

func TestBuildKafkaSpendEvent_KeyAliasesFromTokenInfo(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &litellmdb.TokenInfo{
		KeyAlias:          "my-key",
		UserAlias:         "my-user",
		TeamAlias:         "my-team",
		OrganizationAlias: "my-org",
	}

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, "my-key", event.KeyAlias)
	assert.Equal(t, "my-user", event.UserAlias)
	assert.Equal(t, "my-team", event.TeamAlias)
	assert.Equal(t, "my-org", event.OrganizationAlias)
}

// Without a token (the master key, a failed authentication) the organization
// alias stays empty and is left out of the JSON, as the other aliases are;
// service_name names the deployment on every event, beside the process's
// server_router_id.
func TestBuildKafkaSpendEvent_ServiceNameAndNoOrganization(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.TokenInfo = nil

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, "test-service", event.ServiceName)
	assert.Equal(t, "test-version", event.ServerVersion)
	assert.Empty(t, event.OrganizationAlias)

	raw, err := json.Marshal(event)
	require.NoError(t, err)
	assert.Contains(t, string(raw), `"service_name":"test-service"`)
	assert.NotContains(t, string(raw), `"organization_alias"`)
}

func TestLogSpendToKafka_PublishesBuiltEvent(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	stub := &stubKafkaManager{enabled: true}
	prx.kafkaLog = stub

	logCtx := testLogCtx(t)
	err := prx.logSpendToKafka(logCtx, "cred", "cred:model", "hash",
		"user-1", "team-1", "org-1", "end-user", "api.openai.com", testOutcome(logCtx, "success"),
		0.001, nil, 1.0, logCtx.StartTime.Add(time.Second))

	require.NoError(t, err)
	require.Len(t, stub.events, 1)
	assert.Equal(t, "req-123", stub.events[0].RequestID)
}

func TestLogSpendToKafka_PublishFailureDoesNotPanic(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	stub := &stubKafkaManager{enabled: true, err: assert.AnError}
	prx.kafkaLog = stub

	logCtx := testLogCtx(t)
	var err error
	assert.NotPanics(t, func() {
		err = prx.logSpendToKafka(logCtx, "cred", "cred:model", "hash",
			"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"),
			0, nil, 0, logCtx.StartTime)
	})
	assert.ErrorIs(t, err, assert.AnError, "the manager's error should be surfaced to the caller")
	assert.Len(t, stub.events, 1, "event should still be attempted even though the manager returns an error")
}

// TestBuildKafkaSpendEvent_NoUpstreamSend verifies that a request which never
// reached any provider (UpstreamSendTime left zero) omits upstream_send_ms
// entirely rather than emitting a bogus 0 — consumers can distinguish "the
// router never got to send" from "took zero milliseconds to send".
func TestBuildKafkaSpendEvent_NoUpstreamSend(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.UpstreamSendTime = time.Time{} // cleared: request never reached a provider

	event := prx.buildKafkaSpendEvent(logCtx, "openai_primary", "openai_primary:gpt-4o-mini", "hashed-token",
		"user-1", "team-1", "org-1", "end-user@example.com", "api.openai.com", testOutcome(logCtx, "failure"),
		0.0, nil, 4.2, logCtx.StartTime.Add(1000*time.Millisecond))

	require.NotNil(t, event)
	assert.Nil(t, event.UpstreamSendMs, "upstream_send_ms must be omitted when the request never reached a provider")
	assert.Equal(t, int64(1000), event.DurationMs, "duration_ms is still reported for the failed request")
}

// TestStampFirstUpstreamSend_Idempotent verifies the stamp is anchored to the
// first upstream attempt: retries/fallbacks reuse the same logCtx and must not
// move UpstreamSendTime forward, otherwise upstream_send_ms would silently
// include the time spent waiting on the failed first attempt.
func TestStampFirstUpstreamSend_Idempotent(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.metrics = monitoring.New(false)
	logCtx := testLogCtx(t)
	logCtx.UpstreamSendTime = time.Time{}

	prx.stampFirstUpstreamSend(logCtx)
	first := logCtx.UpstreamSendTime
	assert.False(t, first.IsZero(), "stamp must be set on the first send")

	// Simulate a retry a few milliseconds later on the same logCtx.
	time.Sleep(5 * time.Millisecond)
	prx.stampFirstUpstreamSend(logCtx)
	assert.Equal(t, first, logCtx.UpstreamSendTime, "retries must not overwrite the first-send timestamp")
}

// TestStampFirstUpstreamSend_NilCtx verifies the helper is safe on a nil
// logCtx (tests call executeProxyRequest/forwardToProxy with nil).
func TestStampFirstUpstreamSend_NilCtx(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	assert.NotPanics(t, func() { prx.stampFirstUpstreamSend(nil) })
}

// testOutcome builds the spendOutcome a sink receives for a given canonical
// status string, reading http_status from the logCtx exactly as
// logSpendToLiteLLMDB does. Tests go through it so no call site can pass a
// status string that disagrees with the logCtx the class is derived from.
// testOutcome is newSpendOutcome with the caller's status, so the fields
// derived from the request (error class and code, usage source) come from the
// same place production fills them.
func testOutcome(logCtx *RequestLogContext, status string) spendOutcome {
	outcome := logCtx.newSpendOutcome()
	outcome.status = status
	if status == "failure" {
		// The class is a function of the status alone, so a caller that names the
		// failure (a mid-stream error the HTTP status never shows) still gets one.
		outcome.errorClass = mapHTTPStatusToErrorClass(outcome.httpStatus)
		outcome.errorCode = logErrorCode(logCtx)
	} else {
		outcome.errorClass = ""
		outcome.errorCode = ""
	}
	return outcome
}

// TestBuildKafkaSpendEvent_StopAndMediaFields is the new part of the row: what
// ended the answer, the classifier's own code, where the usage came from, and
// the client's media without the media.
func TestBuildKafkaSpendEvent_StopAndMediaFields(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.TokenUsage = nil
	logCtx.stops().Observe("content_filter", "refusal", "cyber")
	logCtx.outputChars = 42
	logCtx.inputMedia = &inputMediaInfo{
		images:    []inputImagePart{{mediaType: "image/png", data: []byte("AAAA"), decodedLen: 3}},
		imageURLs: 2,
	}

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "api.openai.com", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, "content_filter", event.FinishReason)
	assert.Equal(t, "refusal", event.ProviderStopReason)
	assert.Equal(t, "cyber", event.StopCategory)
	assert.Equal(t, "refusal", event.Outcome)
	assert.Equal(t, 42, event.OutputChars)
	assert.Equal(t, 3, event.InputImageCount)
	assert.Equal(t, 2, event.InputImageURLCount)
	assert.Equal(t, int64(3), event.InputImageBytes)
	assert.Equal(t, []string{"image/png"}, event.InputImageFormats)
	assert.Equal(t, "missing", event.UsageSource, "no usage and no estimate: missing, not a zero")
}

// TestBuildKafkaSpendEvent_ErrorCodeAndGuardrail pins the two fields the
// failure rows were missing: a content-policy violation is a BadRequestError to
// error_class, and only error_code tells it apart.
func TestBuildKafkaSpendEvent_ErrorCodeAndGuardrail(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = 400
	logCtx.ErrorBodyRaw = `{"error":{"message":"Output data may contain inappropriate content.","code":"data_inspection_failed"}}`
	logCtx.stops().ObserveGuardrail("INTERVENED")

	event := prx.buildKafkaSpendEvent(logCtx, "cred", "cred:model", "hash",
		"", "", "", "", "ai.example", testOutcome(logCtx, "failure"), 0, nil, 0, logCtx.StartTime)

	assert.Equal(t, "BadRequestError", event.ErrorClass)
	assert.Equal(t, "content_policy_violation", event.ErrorCode)
	assert.Equal(t, "INTERVENED", event.GuardrailAction)
	assert.Equal(t, "guardrail", event.Outcome)
}

// TestUsageSourceForLog covers the three values the field may take.
func TestUsageSourceForLog(t *testing.T) {
	assert.Equal(t, "provider", usageSourceForLog(&RequestLogContext{UsageSource: "provider"}))
	assert.Equal(t, "missing", usageSourceForLog(&RequestLogContext{UsageSource: "estimated"}),
		"an estimated source with no counts at all means nothing was estimated")
	assert.Equal(t, "estimated", usageSourceForLog(&RequestLogContext{
		UsageSource: "estimated", TokenUsage: &converter.TokenUsage{CompletionTokens: 2},
	}))
	assert.Equal(t, "missing", usageSourceForLog(&RequestLogContext{}))
	assert.Equal(t, "missing", usageSourceForLog(&RequestLogContext{TokenUsage: &converter.TokenUsage{}}))
	assert.Equal(t, "provider", usageSourceForLog(&RequestLogContext{TokenUsage: &converter.TokenUsage{PromptTokens: 3}}),
		"a buffered response's counts were read out of the provider's body")
}
