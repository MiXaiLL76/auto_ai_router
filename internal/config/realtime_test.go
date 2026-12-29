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

func TestCredentialConfigRejectsRealtimeSessionLimitBelowUnlimited(t *testing.T) {
	var credential CredentialConfig
	err := yaml.Unmarshal([]byte(`
name: alibaba
type: openai
api_key: key
realtime_session_limit: -2
`), &credential)

	require.Error(t, err)
	assert.Contains(t, err.Error(), "realtime_session_limit")
}

func TestCredentialConfigRealtimeSessionLimitAcceptsUnlimited(t *testing.T) {
	var credential CredentialConfig
	err := yaml.Unmarshal([]byte(`
name: alibaba
type: openai
api_key: key
realtime_session_limit: -1
`), &credential)

	require.NoError(t, err)
	assert.Equal(t, -1, credential.RealtimeSessionLimit)
	assert.Equal(t, -1, credential.EffectiveRealtimeSessionLimit())
}

func TestCredentialConfigRealtimeSessionLimitDefaultsToFiniteCap(t *testing.T) {
	var credential CredentialConfig
	err := yaml.Unmarshal([]byte(`
name: alibaba
type: openai
api_key: key
`), &credential)

	require.NoError(t, err)
	assert.Equal(t, DefaultRealtimeSessionLimit, credential.RealtimeSessionLimit)
	assert.Equal(t, DefaultRealtimeSessionLimit, credential.EffectiveRealtimeSessionLimit())

	// An explicit 0 means "use the default", not "unlimited": -1 is the
	// explicit unlimited opt-out.
	var zero CredentialConfig
	err = yaml.Unmarshal([]byte(`
name: alibaba
type: openai
api_key: key
realtime_session_limit: 0
`), &zero)

	require.NoError(t, err)
	assert.Zero(t, zero.RealtimeSessionLimit)
	assert.Equal(t, DefaultRealtimeSessionLimit, zero.EffectiveRealtimeSessionLimit())
}

func TestServerConfigRealtimeLimitsDefaultsAndOverrides(t *testing.T) {
	var defaults ServerConfig
	require.NoError(t, yaml.Unmarshal([]byte("port: 8080\n"), &defaults))
	assert.Equal(t, DefaultMaxConcurrentRealtimeSessions, defaults.MaxConcurrentRealtimeSessions)
	assert.Equal(t, DefaultRealtimeKeySessionLimit, defaults.RealtimeKeySessionLimit)
	assert.Equal(t, DefaultRealtimeMaxFrameMB, defaults.RealtimeMaxFrameMB)
	assert.Equal(t, DefaultRealtimeMaxMessagesPerSecond, defaults.RealtimeMaxMessagesPerSecond)
	assert.Equal(t, DefaultRealtimeMaxMBPerSecond, defaults.RealtimeMaxMBPerSecond)
	assert.Equal(t, DefaultRealtimeMaxSessionDuration, defaults.RealtimeMaxSessionDuration)
	assert.Equal(t, DefaultRealtimeShutdownGrace, defaults.RealtimeShutdownGrace)

	var overridden ServerConfig
	require.NoError(t, yaml.Unmarshal([]byte(`
port: 8080
max_concurrent_realtime_sessions: 12
realtime_key_session_limit: 3
realtime_max_frame_mb: 8
realtime_max_messages_per_second: 40
realtime_max_mb_per_second: 2
realtime_max_session_duration: 10m
realtime_shutdown_grace: 45s
`), &overridden))
	assert.Equal(t, 12, overridden.MaxConcurrentRealtimeSessions)
	assert.Equal(t, 3, overridden.RealtimeKeySessionLimit)
	assert.Equal(t, 8, overridden.RealtimeMaxFrameMB)
	assert.Equal(t, 40, overridden.RealtimeMaxMessagesPerSecond)
	assert.Equal(t, 2, overridden.RealtimeMaxMBPerSecond)
	assert.Equal(t, 10*time.Minute, overridden.RealtimeMaxSessionDuration)
	assert.Equal(t, 45*time.Second, overridden.RealtimeShutdownGrace)

	var explicitZero ServerConfig
	require.NoError(t, yaml.Unmarshal([]byte(`
port: 8080
max_concurrent_realtime_sessions: 0
realtime_key_session_limit: 0
realtime_max_frame_mb: 0
realtime_max_messages_per_second: 0
realtime_max_mb_per_second: 0
realtime_max_session_duration: 0s
realtime_shutdown_grace: 0s
`), &explicitZero))
	assert.Zero(t, explicitZero.MaxConcurrentRealtimeSessions)
	assert.Zero(t, explicitZero.RealtimeKeySessionLimit)
	assert.Zero(t, explicitZero.RealtimeMaxFrameMB)
	assert.Zero(t, explicitZero.RealtimeMaxMessagesPerSecond)
	assert.Zero(t, explicitZero.RealtimeMaxMBPerSecond)
	assert.Zero(t, explicitZero.RealtimeMaxSessionDuration)
	assert.Zero(t, explicitZero.RealtimeShutdownGrace)

	c := baseValidConfigForKafkaTests()
	require.NoError(t, c.Validate())
	assert.Equal(t, DefaultMaxConcurrentRealtimeSessions, c.Server.MaxConcurrentRealtimeSessions, "0 normalizes to the default")
	assert.Equal(t, DefaultRealtimeKeySessionLimit, c.Server.RealtimeKeySessionLimit)
	assert.Equal(t, DefaultRealtimeMaxFrameMB, c.Server.RealtimeMaxFrameMB)
	assert.Equal(t, DefaultRealtimeMaxMessagesPerSecond, c.Server.RealtimeMaxMessagesPerSecond)
	assert.Equal(t, DefaultRealtimeMaxMBPerSecond, c.Server.RealtimeMaxMBPerSecond)
	assert.Equal(t, DefaultRealtimeMaxSessionDuration, c.Server.RealtimeMaxSessionDuration)
	assert.Equal(t, DefaultRealtimeShutdownGrace, c.Server.RealtimeShutdownGrace)
}

func TestServerConfigRealtimeLimitsValidation(t *testing.T) {
	// -1 is the explicit unlimited opt-out for the two session counters.
	c := baseValidConfigForKafkaTests()
	c.Server.MaxConcurrentRealtimeSessions = -1
	c.Server.RealtimeKeySessionLimit = -1
	c.Server.RealtimeMaxMessagesPerSecond = -1
	c.Server.RealtimeMaxMBPerSecond = -1
	require.NoError(t, c.Validate())

	tests := []struct {
		name    string
		mutate  func(*ServerConfig)
		wantErr string
	}{
		{
			name:    "global cap below unlimited",
			mutate:  func(s *ServerConfig) { s.MaxConcurrentRealtimeSessions = -2 },
			wantErr: "max_concurrent_realtime_sessions",
		},
		{
			name:    "key cap below unlimited",
			mutate:  func(s *ServerConfig) { s.RealtimeKeySessionLimit = -2 },
			wantErr: "realtime_key_session_limit",
		},
		{
			name:    "negative frame limit",
			mutate:  func(s *ServerConfig) { s.RealtimeMaxFrameMB = -1 },
			wantErr: "realtime_max_frame_mb",
		},
		{
			name:    "frame limit above the maximum",
			mutate:  func(s *ServerConfig) { s.RealtimeMaxFrameMB = MaxRealtimeMaxFrameMB + 1 },
			wantErr: "realtime_max_frame_mb",
		},
		{
			name:    "message rate below unlimited",
			mutate:  func(s *ServerConfig) { s.RealtimeMaxMessagesPerSecond = -2 },
			wantErr: "realtime_max_messages_per_second",
		},
		{
			name:    "message rate above the maximum",
			mutate:  func(s *ServerConfig) { s.RealtimeMaxMessagesPerSecond = MaxRealtimeMaxMessagesPerSecond + 1 },
			wantErr: "realtime_max_messages_per_second",
		},
		{
			name:    "byte rate below unlimited",
			mutate:  func(s *ServerConfig) { s.RealtimeMaxMBPerSecond = -2 },
			wantErr: "realtime_max_mb_per_second",
		},
		{
			name:    "byte rate above the maximum",
			mutate:  func(s *ServerConfig) { s.RealtimeMaxMBPerSecond = MaxRealtimeMaxMBPerSecond + 1 },
			wantErr: "realtime_max_mb_per_second",
		},
		{
			name:    "negative session duration",
			mutate:  func(s *ServerConfig) { s.RealtimeMaxSessionDuration = -time.Minute },
			wantErr: "realtime_max_session_duration",
		},
		{
			name:    "negative shutdown grace",
			mutate:  func(s *ServerConfig) { s.RealtimeShutdownGrace = -time.Second },
			wantErr: "realtime_shutdown_grace",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := baseValidConfigForKafkaTests()
			tt.mutate(&cfg.Server)
			err := cfg.Validate()
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}

	cfg := baseValidConfigForKafkaTests()
	cfg.Credentials[0].RealtimeSessionLimit = -2
	err := cfg.Validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "realtime_session_limit")
}
