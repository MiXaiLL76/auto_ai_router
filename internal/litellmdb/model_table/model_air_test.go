package modeltable

import (
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/stretchr/testify/assert"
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
	applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{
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
		AirDrainOnAbort:          &yes,
		AirReasoningEffortMap:    map[string]string{"high": "medium", "default": "low"},
	})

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
	assert.True(t, cfg.DrainUpstreamOnAbort)
	assert.True(t, cfg.DrainUpstreamOnAbortSet)
	if assert.NotNil(t, cfg.ReasoningEffortMap) {
		got, _ := cfg.ReasoningEffortMap.Resolve("high")
		assert.Equal(t, "medium", got)
	}
}

// Absent air model params leave the router's defaults alone.
func TestApplyAirModelParamsLeavesAbsentAtDefaults(t *testing.T) {
	cfg := config.ModelRPMConfig{}
	applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{})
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
	applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{AirPriority: &zero})
	if assert.NotNil(t, cfg.Priority) {
		assert.Equal(t, 0, *cfg.Priority)
	}

	negative := -1
	cfg = config.ModelRPMConfig{}
	applyAirModelParams(&cfg, &queries.GenericLiteLLMParams{AirPriority: &negative})
	assert.Nil(t, cfg.Priority)
}
