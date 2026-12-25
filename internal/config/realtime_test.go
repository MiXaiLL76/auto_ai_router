package config

// Tests of the realtime session configuration: the model's protocol, the
// cap on one session and the credential's realtime endpoint and session
// limit.

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestModelRPMConfigParsesRealtimeProtocol(t *testing.T) {
	var model ModelRPMConfig
	err := yaml.Unmarshal([]byte(`
name: live-translate
model: qwen3.8-livetranslate-flash-realtime
realtime: qwen-livetranslate
max_session_duration: 10m
`), &model)

	require.NoError(t, err)
	assert.Equal(t, RealtimeProtocolQwen, model.Realtime)
	assert.Equal(t, 10*time.Minute, model.MaxSessionDuration)
}

func TestModelRPMConfigRejectsUnknownRealtimeProtocol(t *testing.T) {
	var model ModelRPMConfig
	err := yaml.Unmarshal([]byte(`
name: live-translate
realtime: openai-realtime
`), &model)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "openai-realtime")
}

func TestModelRPMConfigRejectsNegativeMaxSessionDuration(t *testing.T) {
	var model ModelRPMConfig
	err := yaml.Unmarshal([]byte(`
name: live-translate
realtime: gemini-live
max_session_duration: -5m
`), &model)

	require.Error(t, err)
}

func TestCredentialConfigParsesRealtimeFields(t *testing.T) {
	var credential CredentialConfig
	err := yaml.Unmarshal([]byte(`
name: alibaba
type: openai
api_key: key
base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
realtime_base_url: https://dashscope-ws.cn-beijing.aliyuncs.com/api-ws/v1/realtime
realtime_session_limit: 10
`), &credential)

	require.NoError(t, err)
	assert.Equal(t, "https://dashscope-ws.cn-beijing.aliyuncs.com/api-ws/v1/realtime", credential.RealtimeBaseURL)
	assert.Equal(t, 10, credential.RealtimeSessionLimit)
}

func TestCredentialConfigRejectsNegativeRealtimeSessionLimit(t *testing.T) {
	var credential CredentialConfig
	err := yaml.Unmarshal([]byte(`
name: alibaba
type: openai
api_key: key
realtime_session_limit: -1
`), &credential)

	require.Error(t, err)
}

func TestCredentialConfigRealtimeSessionLimitDefaultsToUnlimited(t *testing.T) {
	var credential CredentialConfig
	err := yaml.Unmarshal([]byte(`
name: alibaba
type: openai
api_key: key
`), &credential)

	require.NoError(t, err)
	assert.Equal(t, 0, credential.RealtimeSessionLimit)
}
