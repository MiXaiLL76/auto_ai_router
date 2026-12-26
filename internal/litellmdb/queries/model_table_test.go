package queries

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDefaultRequestParams(t *testing.T) {
	decode := func(t *testing.T, raw string) *GenericLiteLLMParams {
		t.Helper()
		var p GenericLiteLLMParams
		require.NoError(t, json.Unmarshal([]byte(raw), &p))
		return &p
	}

	t.Run("collects only the keys that are set", func(t *testing.T) {
		p := decode(t, `{"model":"m","temperature":0.7,"top_k":20,"frequency_penalty":0.5,"chat_template_kwargs":{"enable_thinking":false}}`)
		assert.Equal(t, map[string]any{
			"temperature":          0.7,
			"top_k":                20.0,
			"frequency_penalty":    0.5,
			"chat_template_kwargs": map[string]any{"enable_thinking": false},
		}, p.DefaultRequestParams())
	})

	t.Run("integer params keep their literal", func(t *testing.T) {
		p := decode(t, `{"max_tokens":4096,"seed":9007199254740993}`)
		got := p.DefaultRequestParams()
		encoded, err := json.Marshal(got)
		require.NoError(t, err)
		assert.JSONEq(t, `{"max_tokens":4096,"seed":9007199254740993}`, string(encoded))
		assert.Contains(t, string(encoded), "9007199254740993", "a float64 round trip would print 9007199254740992")
	})

	t.Run("a quoted integer is sent as a number", func(t *testing.T) {
		encoded, err := json.Marshal(decode(t, `{"max_tokens":"512"}`).DefaultRequestParams())
		require.NoError(t, err)
		assert.JSONEq(t, `{"max_tokens":512}`, string(encoded))
	})

	t.Run("nothing set", func(t *testing.T) {
		assert.Nil(t, decode(t, `{"model":"m"}`).DefaultRequestParams())
		var nilParams *GenericLiteLLMParams
		assert.Nil(t, nilParams.DefaultRequestParams())
	})
}

// TestGenericLiteLLMParams_MalformedRouteFieldsStayUnset covers the lenient decode of the
// air_* route fields: one bad value must not fail the whole deployment (which, through
// pgx's strict JSON decoding, would abort the entire catalog query and drop every model).
func TestGenericLiteLLMParams_MalformedRouteFieldsStayUnset(t *testing.T) {
	var p GenericLiteLLMParams
	err := json.Unmarshal([]byte(`{
		"model": "gpt-4o",
		"rpm": 100,
		"air_priority": "high",
		"air_weight": {},
		"air_service_tier": 7,
		"air_supports_vision": "yes",
		"air_supports_audio_input": "yes",
		"air_supports_video_client": 1,
		"air_supports_video_server": [],
		"air_websocket_responses": [],
		"air_drain_upstream_on_abort": "sometimes"
	}`), &p)
	require.NoError(t, err, "a malformed optional route field must not fail the deployment")

	assert.Nil(t, p.AirPriority)
	assert.Nil(t, p.AirWeight)
	assert.Nil(t, p.AirServiceTier)
	assert.Nil(t, p.AirSupportsVision)
	assert.Nil(t, p.AirSupportsAudioInput)
	assert.Nil(t, p.AirSupportsVideoClient)
	assert.Nil(t, p.AirSupportsVideoServer)
	assert.Nil(t, p.AirWebSocketResponses)
	assert.Nil(t, p.AirDrainOnAbort)
	if assert.NotNil(t, p.RPM) {
		assert.Equal(t, 100, *p.RPM, "the rest of the deployment still decodes")
	}
}

// TestGenericLiteLLMParams_FractionalRouteFieldsStayUnset guards qodo finding 2 on #488:
// a fractional catalog value must be judged on the literal, not on its float64 rounding.
// 20.0000000000000001 rounds to 20.0 and must still stay unset.
func TestGenericLiteLLMParams_FractionalRouteFieldsStayUnset(t *testing.T) {
	var p GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{
		"air_priority": 20.0000000000000001,
		"air_weight": 9007199254740993.5,
		"air_tpm": 1e-1
	}`), &p))
	assert.Nil(t, p.AirPriority)
	assert.Nil(t, p.AirWeight)
	assert.Nil(t, p.TPM)

	var q GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{"air_priority": 2e1, "air_weight": -0.0}`), &q))
	if assert.NotNil(t, q.AirPriority) {
		assert.Equal(t, 20, *q.AirPriority)
	}
	if assert.NotNil(t, q.AirWeight) {
		assert.Equal(t, 0, *q.AirWeight)
	}
}

// TestGenericLiteLLMParams_QuotedNumericRouteFieldsStayUnset guards the third-round qodo
// finding: json.Number has an underlying string kind and the decoder fills it from a JSON
// string too, so "0" / "500" used to become real overrides while "high" was ignored.
func TestGenericLiteLLMParams_QuotedNumericRouteFieldsStayUnset(t *testing.T) {
	var p GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{
		"air_priority": "0",
		"air_weight": "500",
		"rpm": 100
	}`), &p))
	assert.Nil(t, p.AirPriority)
	assert.Nil(t, p.AirWeight)
	if assert.NotNil(t, p.RPM) {
		assert.Equal(t, 100, *p.RPM)
	}
}

// TestGenericLiteLLMParams_RouteFieldShapes pins the accepted shapes and the
// absent/zero/null distinction the pointer fields exist for.
func TestGenericLiteLLMParams_RouteFieldShapes(t *testing.T) {
	var p GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(`{
		"air_priority": 0,
		"air_weight": 20.0,
		"air_service_tier": "priority",
		"air_supports_vision": false,
		"air_supports_audio_input": true,
		"air_supports_video_client": false,
		"air_supports_video_server": true,
		"air_websocket_responses": null
	}`), &p))

	require.NotNil(t, p.AirPriority, "a stated 0 must not read as absent")
	assert.Equal(t, 0, *p.AirPriority)
	require.NotNil(t, p.AirWeight, "an integral float is the same stated weight")
	assert.Equal(t, 20, *p.AirWeight)
	require.NotNil(t, p.AirServiceTier)
	assert.Equal(t, "priority", *p.AirServiceTier)
	require.NotNil(t, p.AirSupportsVision)
	assert.False(t, *p.AirSupportsVision)
	require.NotNil(t, p.AirSupportsAudioInput)
	assert.True(t, *p.AirSupportsAudioInput)
	require.NotNil(t, p.AirSupportsVideoClient)
	assert.False(t, *p.AirSupportsVideoClient)
	require.NotNil(t, p.AirSupportsVideoServer)
	assert.True(t, *p.AirSupportsVideoServer)
	assert.Nil(t, p.AirWebSocketResponses, "null stays unset")
}
