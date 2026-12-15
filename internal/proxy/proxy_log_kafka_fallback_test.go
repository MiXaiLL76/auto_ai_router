package proxy

import (
	"encoding/json"
	"net/http"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// stubLiteLLMManager is a minimal litellmdb.Manager test double that records
// every entry passed to LogSpend. Embeds NoopManager so it only needs to
// override what these tests actually exercise.
type stubLiteLLMManager struct {
	litellmdb.NoopManager
	loggedEntries []*dbmodels.SpendLogEntry
}

func (s *stubLiteLLMManager) IsEnabled() bool { return true }

func (s *stubLiteLLMManager) SpendLoggingEnabled() bool { return true }

func (s *stubLiteLLMManager) LogSpend(entry *dbmodels.SpendLogEntry) error {
	s.loggedEntries = append(s.loggedEntries, entry)
	return nil
}

var _ litellmdb.Manager = (*stubLiteLLMManager)(nil)

// TestLogSpendToLiteLLMDB_FlagsKafkaFallbackOnQueueFull verifies the review
// fix for the Kafka queue-overflow finding: when publishing to Kafka fails
// (kafkalog.ErrQueueFull, i.e. the queue was full and the 5s backpressure
// wait timed out), the row that's about to be written to LiteLLM_SpendLogs
// anyway gets flagged in its metadata so a background job can find it later
// and re-publish it, instead of the event being lost entirely.
func TestLogSpendToLiteLLMDB_FlagsKafkaFallbackOnQueueFull(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	kafkaStub := &stubKafkaManager{enabled: true, err: kafkalog.ErrQueueFull}
	prx.kafkaLog = kafkaStub

	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
		InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
	})

	logCtx := testLogCtx(t)

	err := prx.logSpendToLiteLLMDB(logCtx)
	require.NoError(t, err)

	require.Len(t, dbStub.loggedEntries, 1)
	var metadata map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(dbStub.loggedEntries[0].Metadata), &metadata))

	assert.Equal(t, true, metadata["kafka_fallback"])
	assert.Equal(t, "queue_full", metadata["kafka_fallback_reason"])
}

// TestLogSpendToLiteLLMDB_NoKafkaFallbackFlagOnSuccess verifies the flag is
// absent when Kafka publishing succeeds, so successful rows aren't picked up
// by the resend job.
func TestLogSpendToLiteLLMDB_NoKafkaFallbackFlagOnSuccess(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	kafkaStub := &stubKafkaManager{enabled: true}
	prx.kafkaLog = kafkaStub

	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
		InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
	})

	logCtx := testLogCtx(t)

	err := prx.logSpendToLiteLLMDB(logCtx)
	require.NoError(t, err)

	require.Len(t, dbStub.loggedEntries, 1)
	var metadata map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(dbStub.loggedEntries[0].Metadata), &metadata))

	_, hasFlag := metadata["kafka_fallback"]
	assert.False(t, hasFlag)
}

func TestLogSpendToLiteLLMDB_NormalizesTokenUsageBeforePersisting(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
		InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
	})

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

	err := prx.logSpendToLiteLLMDB(logCtx)
	require.NoError(t, err)

	require.Len(t, dbStub.loggedEntries, 1)
	entry := dbStub.loggedEntries[0]
	assert.Equal(t, 0, entry.PromptTokens)
	assert.Equal(t, 50, entry.CompletionTokens)
	assert.Equal(t, 50, entry.TotalTokens)

	var metadata map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &metadata))
	usageObject := metadata["usage_object"].(map[string]interface{})
	promptDetails := usageObject["prompt_tokens_details"].(map[string]interface{})
	assert.Equal(t, float64(0), promptDetails["audio_tokens"])
	assert.Equal(t, float64(0), promptDetails["cached_tokens"])
	assert.Equal(t, float64(0), promptDetails["cached_audio_tokens"])
	ttlDetails := promptDetails["cache_creation_token_details"].(map[string]interface{})
	assert.Equal(t, float64(8), ttlDetails["ephemeral_5m_input_tokens"])
	assert.Equal(t, float64(2), ttlDetails["ephemeral_1h_input_tokens"])
}

func TestLogSpendToLiteLLMDB_CarriesThePayer(t *testing.T) {
	for _, payer := range []dbmodels.Payer{"", dbmodels.PayerOwner, dbmodels.PayerOrganization} {
		prx := NewTestProxyBuilder().Build()
		dbStub := &stubLiteLLMManager{}
		prx.LiteLLMDB = dbStub
		setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
			InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
		})

		logCtx := testLogCtx(t)
		logCtx.TokenInfo = &litellmdb.TokenInfo{UserID: "user-1", OrganizationID: "org-1", Payer: payer}

		require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
		require.Len(t, dbStub.loggedEntries, 1)
		assert.Equal(t, payer, dbStub.loggedEntries[0].Payer)
		assert.Equal(t, "user-1", dbStub.loggedEntries[0].UserID)
	}
}

// The user an identity header names for an ownerless key is marked as such:
// under a payer it is reported, never charged. A key's owner is never replaced.
func TestLogSpendToLiteLLMDB_MarksAUserNamedByAHeader(t *testing.T) {
	for _, owner := range []string{"", "user-1"} {
		prx := NewTestProxyBuilder().Build()
		dbStub := &stubLiteLLMManager{}
		prx.LiteLLMDB = dbStub
		setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
			InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
		})

		logCtx := testLogCtx(t)
		logCtx.Request.Header.Set("X-AIR-User-Id", "named-user")
		logCtx.TokenInfo = &litellmdb.TokenInfo{UserID: owner, TeamID: "team-1", Payer: dbmodels.PayerOwner}

		require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
		require.Len(t, dbStub.loggedEntries, 1)
		entry := dbStub.loggedEntries[0]
		if owner == "" {
			assert.Equal(t, "named-user", entry.UserID)
			assert.True(t, entry.UserIDFromHeader)
		} else {
			assert.Equal(t, owner, entry.UserID)
			assert.False(t, entry.UserIDFromHeader)
		}
	}
}

// TestLogSpendToLiteLLMDB_PreservesTeamID also asserts BillingTeamID: it must
// hold the token's real team only, never the credential-name substitution
// used for log/DailyTeamSpend attribution — see BillingTeamID's doc comment
// in models.SpendLogEntry for why aggregateSpendUpdates depends on that split.
func TestLogSpendToLiteLLMDB_PreservesTeamID(t *testing.T) {
	tests := []struct {
		name                  string
		teamID                string
		actualCredential      string
		credentialFallback    bool
		expectedID            string
		expectedBillingTeamID string
	}{
		{name: "no team, fallback disabled", expectedID: "", expectedBillingTeamID: ""},
		{name: "no team, fallback enabled: credential name attributes the log, billing stays personal", credentialFallback: true, expectedID: "openai_primary", expectedBillingTeamID: ""},
		{name: "no team, fallback enabled, actual credential name differs from key alias", actualCredential: "provider-1", credentialFallback: true, expectedID: "provider-1", expectedBillingTeamID: ""},
		{name: "real team, fallback enabled: real team wins on both fields", teamID: "team-1", credentialFallback: true, expectedID: "team-1", expectedBillingTeamID: "team-1"},
		{name: "real team, fallback disabled: unaffected either way", teamID: "team-1", credentialFallback: false, expectedID: "team-1", expectedBillingTeamID: "team-1"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prx := NewTestProxyBuilder().WithCredentialNameAsTeamID(tt.credentialFallback).Build()
			dbStub := &stubLiteLLMManager{}
			prx.LiteLLMDB = dbStub
			setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
				InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
			})

			logCtx := testLogCtx(t)
			logCtx.TokenInfo = &litellmdb.TokenInfo{TeamID: tt.teamID}
			logCtx.ActualCredentialName = tt.actualCredential

			require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
			require.Len(t, dbStub.loggedEntries, 1)
			assert.Equal(t, tt.expectedID, dbStub.loggedEntries[0].TeamID)
			assert.Equal(t, tt.expectedBillingTeamID, dbStub.loggedEntries[0].BillingTeamID)
		})
	}
}

func TestLogSpendToLiteLLMDB_UsesClientResponseID(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
		InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
	})

	logCtx := testLogCtx(t)
	logCtx.ClientResponseID = "chatcmpl-client-123"
	logCtx.ReasoningRequested = true
	logCtx.ReasoningSource = "thinking"
	logCtx.ThinkingMode = thinkingModeAdaptive
	logCtx.RequestEndpoint = "/v1/messages"

	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	require.Len(t, dbStub.loggedEntries, 1)
	entry := dbStub.loggedEntries[0]
	assert.Equal(t, "chatcmpl-client-123", entry.RequestID)
	assert.Equal(t, "evt-123", entry.AirEventID)
	assert.False(t, entry.SkipAccounting)

	var metadata map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &metadata))
	spendMetadata := metadata["spend_logs_metadata"].(map[string]interface{})
	assert.Equal(t, "evt-123", spendMetadata["air_event_id"])
	assert.Equal(t, "chatcmpl-client-123", spendMetadata["provider_response_id"])
	assert.Equal(t, true, spendMetadata["accounting_eligible"])
	assert.Equal(t, true, spendMetadata["reasoning_requested"])
	assert.Equal(t, "thinking", spendMetadata["reasoning_source"])
	assert.Equal(t, thinkingModeAdaptive, spendMetadata["thinking_mode"])
	assert.Equal(t, "/v1/messages", spendMetadata["request_endpoint"])
}

func TestLogSpendToLiteLLMDB_PreservesMessagesCallType(t *testing.T) {
	for _, status := range []string{"success", "failure"} {
		t.Run(status, func(t *testing.T) {
			prx := NewTestProxyBuilder().Build()
			dbStub := &stubLiteLLMManager{}
			prx.LiteLLMDB = dbStub
			setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
				InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
			})
			logCtx := testLogCtx(t)
			logCtx.Request.URL.Path = "/v1/messages"
			logCtx.Status = status

			require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
			require.Len(t, dbStub.loggedEntries, 1)
			entry := dbStub.loggedEntries[0]
			assert.Equal(t, "anthropic_messages", entry.CallType)
			assert.Equal(t, status, entry.Status)
			assert.Positive(t, entry.Spend)
			assert.False(t, entry.SkipAccounting)
		})
	}
}

func TestLogSpendToLiteLLMDB_PersistsInternalAIRRequestWithoutKafkaAccounting(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	kafkaStub := &stubKafkaManager{enabled: true}
	dbStub := &stubLiteLLMManager{}
	prx.kafkaLog = kafkaStub
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
		InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
	})

	logCtx := testLogCtx(t)
	logCtx.IsProxyRequest = true

	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	assert.Empty(t, kafkaStub.events)
	require.Len(t, dbStub.loggedEntries, 1)
	entry := dbStub.loggedEntries[0]
	assert.Equal(t, "evt-123", entry.AirEventID)
	assert.True(t, entry.SkipAccounting)

	var metadata map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &metadata))
	spendMetadata := metadata["spend_logs_metadata"].(map[string]interface{})
	assert.Equal(t, "evt-123", spendMetadata["air_event_id"])
	assert.Equal(t, false, spendMetadata["accounting_eligible"])
	assert.Equal(t, true, spendMetadata["is_proxy_request"])
}

func TestLogSpendToLiteLLMDB_BillsAliasPriceBeforeRealModelPrice(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	registry := routermodels.NewModelPriceRegistry()
	registry.Update(map[string]*routermodels.ModelPrice{
		"gpt-5.2-chat": {
			InputCostPerToken:       0.000001575,
			OutputCostPerToken:      0.0000126,
			CacheReadInputTokenCost: 0.0000001575,
		},
		"gpt-chat-latest": {
			InputCostPerToken:  0.0000045,
			OutputCostPerToken: 0.000027,
		},
	})
	prx.priceRegistry = registry

	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub

	logCtx := testLogCtx(t)
	logCtx.ModelID = "gpt-5.2-chat"
	logCtx.RealModelID = "gpt-chat-latest"
	logCtx.TokenUsage.PromptTokens = 25869
	logCtx.TokenUsage.CompletionTokens = 318
	logCtx.TokenUsage.ReasoningTokens = 64

	err := prx.logSpendToLiteLLMDB(logCtx)
	require.NoError(t, err)

	require.Len(t, dbStub.loggedEntries, 1)
	entry := dbStub.loggedEntries[0]
	assert.InDelta(t, 0.044750475, entry.Spend, 0.000000001)

	var metadata map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &metadata))
	costBreakdown, ok := metadata["cost_breakdown"].(map[string]interface{})
	require.True(t, ok)
	assert.InDelta(t, 0.040743675, costBreakdown["input_cost"].(float64), 0.000000001)
	assert.InDelta(t, 0.0032004, costBreakdown["output_cost"].(float64), 0.000000001)
	assert.InDelta(t, 0.0008064, costBreakdown["reasoning_cost"].(float64), 0.000000001)
	assert.InDelta(t, entry.Spend, costBreakdown["total_cost"].(float64), 0.000000001)
}

func TestLogSpendToLiteLLMDB_RejectsUnknownPrice(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub

	err := prx.logSpendToLiteLLMDB(testLogCtx(t))

	require.ErrorContains(t, err, "model price unavailable")
	assert.Empty(t, dbStub.loggedEntries)
}

// TestLogSpendToLiteLLMDB_WritesZeroCostRowWhenNoUsageAndPriceUnavailable
// guards against a regression of PR #96/#115 follow-up review TODO 2: rows
// for requests rejected before any provider was contacted (e.g. the
// "no credentials available" 429 path, which never resolves ModelPrice) used
// to be silently dropped once price-lookup failure became a hard error. Since
// no usage was ever incurred, a $0 row must still be written — this is
// distinct from TestLogSpendToLiteLLMDB_RejectsUnknownPrice, which covers the
// case where real, non-zero usage exists and pricing is genuinely missing.
func TestLogSpendToLiteLLMDB_WritesZeroCostRowWhenNoUsageAndPriceUnavailable(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub

	logCtx := testLogCtx(t)
	logCtx.TokenUsage = nil
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusTooManyRequests

	err := prx.logSpendToLiteLLMDB(logCtx)
	require.NoError(t, err)

	require.Len(t, dbStub.loggedEntries, 1)
	assert.Zero(t, dbStub.loggedEntries[0].Spend)
}

func TestLogSpendToLiteLLMDB_ChargesImagesWithoutProviderUsage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{OutputCostPerImage: 0.04})
	logCtx := testLogCtx(t)
	logCtx.IsImageGeneration = true
	logCtx.ImageCount = 2
	logCtx.TokenUsage = nil

	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))

	require.Len(t, dbStub.loggedEntries, 1)
	assert.InDelta(t, 0.08, dbStub.loggedEntries[0].Spend, 1e-12)
}

// TestLogSpendToLiteLLMDB_RawBodyStoreOnlyErrorsGate covers the two new
// kafka.raw_bodies toggles end to end through the real call site (not a
// direct buildRawBodyEvent call): with the default StoreOnlyErrors=true a
// successful request must not publish an raw-body event, but flipping it
// to false must publish one for every request regardless of outcome.
func TestLogSpendToLiteLLMDB_RawBodyStoreOnlyErrorsGate(t *testing.T) {
	for _, tt := range []struct {
		name            string
		storeOnlyErrors bool
		wantPublished   bool
	}{
		{name: "default (errors only) skips a successful request", storeOnlyErrors: true, wantPublished: false},
		{name: "store_only_errors=false publishes a successful request too", storeOnlyErrors: false, wantPublished: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			prx := NewTestProxyBuilder().Build()
			stub := &stubKafkaRawBodyManager{enabled: true}
			prx.rawBodyLog = stub
			prx.rawBodyStoreOnlyErrors = tt.storeOnlyErrors
			prx.LiteLLMDB = &stubLiteLLMManager{}
			setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
				InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
			})

			logCtx := testLogCtx(t)
			logCtx.HTTPStatus = http.StatusOK

			require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))

			if tt.wantPublished {
				require.Len(t, stub.events, 1)
				assert.Empty(t, stub.events[0].ErrorClass, "a 2xx row must not get a misleading ErrorClass")
			} else {
				assert.Empty(t, stub.events)
			}
		})
	}
}

func TestLogSpendToLiteLLMDB_DoesNotChargeFailedImageRequest(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{OutputCostPerImage: 0.04})
	logCtx := testLogCtx(t)
	logCtx.IsImageGeneration = true
	logCtx.ImageCount = 2
	logCtx.TokenUsage = nil
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusBadRequest

	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))

	require.Len(t, dbStub.loggedEntries, 1)
	assert.Zero(t, dbStub.loggedEntries[0].Spend)
}

// TestLogSpendToLiteLLMDB_TTFTBackfillGuard verifies the definitional TTFT
// fill (CompletionStartTime = endTime for never-streamed responses) does not
// leak into real streaming requests: a stream that errored before its first
// token, or a keep-alive-only stream whose TTFT detector gave up, must keep
// its honest null instead of a fake ttft_ms = duration_ms in the same column
// as real TTFT measurements.
func TestLogSpendToLiteLLMDB_TTFTBackfillGuard(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "gpt-4o-mini", &routermodels.ModelPrice{
		InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002,
	})

	// Never streamed (plain non-streaming response): the definitional fill
	// applies and TTFT = total latency.
	logCtx := testLogCtx(t)
	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	require.Len(t, dbStub.loggedEntries, 1)
	require.NotNil(t, dbStub.loggedEntries[0].CompletionStartTime)
	assert.Equal(t, logCtx.CompletionStartTime, *dbStub.loggedEntries[0].CompletionStartTime)

	// Stream that errored before the first content delta: no fill, honest null.
	logCtx = testLogCtx(t)
	logCtx.StreamOutcome = "stream_error"
	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	require.Len(t, dbStub.loggedEntries, 2)
	assert.Nil(t, dbStub.loggedEntries[1].CompletionStartTime)

	// Keep-alive-only stream that completed without ever carrying content
	// (TTFT detector gave up): no fill, honest null.
	logCtx = testLogCtx(t)
	logCtx.StreamOutcome = "completed"
	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	require.Len(t, dbStub.loggedEntries, 3)
	assert.Nil(t, dbStub.loggedEntries[2].CompletionStartTime)

	// Real TTFT already stamped by a streaming path: never overwritten.
	logCtx = testLogCtx(t)
	logCtx.StreamOutcome = "completed"
	logCtx.CompletionStartTime = logCtx.StartTime.Add(time.Second)
	require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
	require.Len(t, dbStub.loggedEntries, 4)
	require.NotNil(t, dbStub.loggedEntries[3].CompletionStartTime)
	assert.Equal(t, logCtx.CompletionStartTime, *dbStub.loggedEntries[3].CompletionStartTime)
	logCtx.CompletionStartTime = time.Time{}
	assert.Equal(t, logCtx.StartTime.Add(time.Second), *dbStub.loggedEntries[3].CompletionStartTime)
}
