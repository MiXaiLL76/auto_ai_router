package modeltable

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A deployment's catalog fields live in litellm_params as `air_*`; each must land where the router reads it.
func TestApplyAirModelParams(t *testing.T) {
	weight := 70
	priority := 20
	tier := "priority"
	header, first, commit, reserve, drain, ban := queries.DurationField("2.5s"), queries.DurationField("5s"),
		queries.DurationField("30s"), queries.DurationField("1s"), queries.DurationField("450s"), queries.DurationField("30s")
	yes, no := true, false

	cfg := config.ModelRPMConfig{}
	require.NoError(t, applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{
		AirWeight:                &weight,
		AirPriority:              &priority,
		AirServiceTier:           &tier,
		AirResponseHeaderTimeout: &header,
		AirFirstTokenTimeout:     &first,
		AirCommitDeadline:        &commit,
		AirAttemptReserve:        &reserve,
		AirDrainTimeout:          &drain,
		AirAttemptTimeoutBan:     &ban,
		AirPassthroughResponses:  &no,
		AirPassthroughMessages:   &yes,
		AirWebSocketResponses:    &yes,
		AirSupportsVision:        &no,
		AirSupportsAudioInput:    &yes,
		AirSupportsVideoClient:   &no,
		AirSupportsVideoServer:   &yes,
		AirDrainOnAbort:          &yes,
		AirReasoningEffortMap:    map[string]string{"high": "medium", "default": "low"},
	}))

	assert.Equal(t, weight, cfg.Weight)
	if assert.NotNil(t, cfg.Priority) {
		assert.Equal(t, priority, *cfg.Priority)
	}
	assert.Equal(t, tier, cfg.ServiceTier)
	assert.Equal(t, 2500*time.Millisecond, cfg.ResponseHeaderTimeout)
	assert.Equal(t, 5*time.Second, cfg.FirstTokenTimeout)
	assert.Equal(t, 30*time.Second, cfg.CommitDeadline)
	assert.Equal(t, time.Second, cfg.AttemptReserve)
	assert.Equal(t, 450*time.Second, cfg.DrainTimeout)
	assert.Equal(t, 30*time.Second, cfg.AttemptTimeoutBan)
	// Pointers keep the tri-state: a stated false must not read as "inherit".
	if assert.NotNil(t, cfg.PassthroughResponses) {
		assert.False(t, *cfg.PassthroughResponses)
	}
	if assert.NotNil(t, cfg.PassthroughMessages) {
		assert.True(t, *cfg.PassthroughMessages)
	}
	assert.True(t, cfg.WebSocketResponses)
	if assert.NotNil(t, cfg.SupportsVision) {
		assert.False(t, *cfg.SupportsVision)
	}
	if assert.NotNil(t, cfg.SupportsAudioInput) {
		assert.True(t, *cfg.SupportsAudioInput)
	}
	if assert.NotNil(t, cfg.SupportsVideoClient) {
		assert.False(t, *cfg.SupportsVideoClient)
	}
	if assert.NotNil(t, cfg.SupportsVideoServer) {
		assert.True(t, *cfg.SupportsVideoServer)
	}
	assert.True(t, cfg.DrainUpstreamOnAbort)
	assert.True(t, cfg.DrainUpstreamOnAbortSet)
	if assert.NotNil(t, cfg.ReasoningEffortMap) {
		got, _ := cfg.ReasoningEffortMap.Resolve("high")
		assert.Equal(t, "medium", got)
	}
}

func TestMessagesReasoningCatalogJSON(t *testing.T) {
	var params queries.GenericLiteLLMParams
	assert.NoError(t, json.Unmarshal([]byte(`{
		"air_messages_reasoning":{
			"adaptive_effort":"provider_default",
			"allow_disabled":false,
			"budget_tiers":[{"min_tokens":0,"effort":"low"},{"min_tokens":4096,"effort":"high"}]
		},
		"air_reasoning_effort_map":{"medium":"low"}
	}`), &params))

	var deployment config.ModelRPMConfig
	require.NoError(t, applyAirModelParams(&deployment, &params))
	if assert.NotNil(t, deployment.MessagesReasoning) {
		assert.Equal(t, config.MessagesAdaptiveProviderDefault, deployment.MessagesReasoning.AdaptiveEffort)
		assert.Equal(t, new(false), deployment.MessagesReasoning.AllowDisabled)
		assert.Equal(t, []config.MessagesBudgetTier{{MinTokens: 0, Effort: "low"}, {MinTokens: 4096, Effort: "high"}}, deployment.MessagesReasoning.BudgetTiers)
	}
	if assert.NotNil(t, deployment.ReasoningEffortMap) {
		effort, changed := deployment.ReasoningEffortMap.Resolve("medium")
		assert.True(t, changed)
		assert.Equal(t, "low", effort)
	}
}

func TestInvalidMessagesReasoningCatalogJSONLeavesRouteDefaults(t *testing.T) {
	for _, raw := range []string{
		`null`,
		`"broken"`,
		`{"adaptive_effort":"unsupported"}`,
		`{"budget_tier":[]}`,
		`{"budget_tiers":[{"min_tokens":0,"effort":"low","extra":true}]}`,
		`{"budget_tiers":[{"effort":"max"}]}`,
		`{"budget_tiers":[{"min_tokens":null,"effort":"max"}]}`,
		`{"budget_tiers":[{"min_tokens":1,"effort":"low"}]}`,
		`{"budget_tiers":[{"min_tokens":0,"effort":"low"},{"min_tokens":0,"effort":"high"}]}`,
		`{"budget_tiers":[{"min_tokens":0,"effort":"unsupported"}]}`,
	} {
		var deployment config.ModelRPMConfig
		assert.Error(t, applyAirModelParams(&deployment, &queries.GenericLiteLLMParams{AirMessagesReasoning: json.RawMessage(raw)}), raw)
		assert.Nil(t, deployment.MessagesReasoning, raw)
	}
}

func TestMessagesReasoningEmptyBudgetTiersKeepDisabledPolicy(t *testing.T) {
	var deployment config.ModelRPMConfig
	require.NoError(t, applyAirModelParams(&deployment, &queries.GenericLiteLLMParams{
		AirMessagesReasoning: json.RawMessage(`{"allow_disabled":false,"budget_tiers":[]}`),
	}))
	require.NotNil(t, deployment.MessagesReasoning)
	assert.Equal(t, new(false), deployment.MessagesReasoning.AllowDisabled)
	assert.Empty(t, deployment.MessagesReasoning.BudgetTiers)
}

func TestCatalogWarnsOnInvalidMessagesReasoningAndKeepsDisabledPolicy(t *testing.T) {
	for _, invalid := range []struct {
		field string
		value any
	}{
		{"budget_tier", []any{}},
		{"budget_tiers", []map[string]any{{"min_tokens": 1, "effort": "low"}}},
	} {
		t.Run(invalid.field, func(t *testing.T) {
			params := catalogParams(t, "openai", "glm-5.4", "zai-route")
			params["air_messages_reasoning"] = map[string]any{"allow_disabled": false, invalid.field: invalid.value}
			row := modelRow(t, "model-id", "z-ai/glm-5.4", params, chatInfo(), false)
			var logs bytes.Buffer
			logger := slog.New(slog.NewTextHandler(&logs, nil))

			creds := []queries.CredentialTable{catalogCredential(t, "zai-route",
				map[string]any{"api_key": "test-key", "api_base": "https://example.test/v1"},
				map[string]any{"custom_llm_provider": "openai"})}
			_, deployments, _, _ := buildAIRModels(logger, creds, []queries.ModelTable{row}, queries.RouterSettings{}, fixtureSigningKey)
			require.Len(t, deployments, 1)
			require.NotNil(t, deployments[0].MessagesReasoning)
			assert.Equal(t, new(false), deployments[0].MessagesReasoning.AllowDisabled)
			assert.Empty(t, deployments[0].MessagesReasoning.BudgetTiers)
			assert.Contains(t, logs.String(), "level=WARN")
			assert.Contains(t, logs.String(), "Invalid air_messages_reasoning")
			assert.Contains(t, logs.String(), "model=z-ai/glm-5.4")
			assert.Contains(t, logs.String(), "credential=zai-route")
			assert.Contains(t, logs.String(), invalid.field)
		})
	}
}

// Absent air model params leave the router's defaults alone.
func TestApplyAirModelParamsLeavesAbsentAtDefaults(t *testing.T) {
	cfg := config.ModelRPMConfig{}
	require.NoError(t, applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{}))
	assert.Zero(t, cfg.Weight)
	assert.Nil(t, cfg.Priority, "absent air_priority inherits the credential's priority")
	assert.Zero(t, cfg.ServiceTier)
	assert.Nil(t, cfg.PassthroughResponses)
	assert.Zero(t, cfg.ResponseHeaderTimeout)
	assert.False(t, cfg.DrainUpstreamOnAbortSet)
	assert.Nil(t, cfg.ReasoningEffortMap)
}

// A stated air_priority of 0 is the default group, not "unset"; a negative one is rejected as invalid.
func TestApplyAirModelParamsPriority(t *testing.T) {
	zero := 0
	cfg := config.ModelRPMConfig{}
	require.NoError(t, applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{AirPriority: &zero}))
	if assert.NotNil(t, cfg.Priority) {
		assert.Equal(t, 0, *cfg.Priority)
	}

	negative := -1
	cfg = config.ModelRPMConfig{}
	require.NoError(t, applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{AirPriority: &negative}))
	assert.Nil(t, cfg.Priority)
}
