package config

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// TestModelRPMConfig_ResponseHeaderTimeout_Fractional pins the parsing rules of
// the per-model budget: a Go duration, a bare number of seconds (the case the
// whole feature exists for -- "2.5"), and a negative opt-out.
func TestModelRPMConfig_ResponseHeaderTimeout_Fractional(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		want time.Duration
	}{
		{"duration with fraction", "name: ds\nresponse_header_timeout: 2.5s\n", 2500 * time.Millisecond},
		{"bare fractional seconds", "name: ds\nresponse_header_timeout: 2.5\n", 2500 * time.Millisecond},
		{"bare whole seconds", "name: ds\nresponse_header_timeout: 8\n", 8 * time.Second},
		{"milliseconds", "name: ds\nresponse_header_timeout: 900ms\n", 900 * time.Millisecond},
		{"negative opt-out", "name: ds\nresponse_header_timeout: -1s\n", -time.Second},
		{"unset inherits", "name: ds\n", 0},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var model ModelRPMConfig
			require.NoError(t, yaml.Unmarshal([]byte(tc.yaml), &model))
			assert.Equal(t, tc.want, model.ResponseHeaderTimeout)
		})
	}
}

func TestModelRPMConfig_ResponseHeaderTimeout_Invalid(t *testing.T) {
	var model ModelRPMConfig
	err := yaml.Unmarshal([]byte("name: ds\nresponse_header_timeout: soon\n"), &model)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "response_header_timeout for model 'ds'")
}

// TestParseDurationOrSeconds pins the shared parser used by the server,
// credential and model levels, so all three accept the same spellings.
func TestParseDurationOrSeconds(t *testing.T) {
	cases := []struct {
		in   string
		want time.Duration
	}{
		{"2.5s", 2500 * time.Millisecond},
		{"2.5", 2500 * time.Millisecond},
		{"8", 8 * time.Second},
		{"900ms", 900 * time.Millisecond},
		{"-1s", -time.Second},
		{"-1", -time.Second},
	}
	for _, tc := range cases {
		t.Run(tc.in, func(t *testing.T) {
			got, err := parseDurationOrSeconds(tc.in)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}

	_, err := parseDurationOrSeconds("soon")
	require.Error(t, err)
}

// TestModelRPMConfig_AttemptTimeoutBan covers the second per-model knob: how
// long the credential is banned after a response_header_timeout miss.
func TestModelRPMConfig_AttemptTimeoutBan(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		want time.Duration
	}{
		{"duration", "name: ds\nattempt_timeout_ban: 90s\n", 90 * time.Second},
		{"bare seconds", "name: ds\nattempt_timeout_ban: 45\n", 45 * time.Second},
		{"fractional seconds", "name: ds\nattempt_timeout_ban: 1.5\n", 1500 * time.Millisecond},
		{"disable", "name: ds\nattempt_timeout_ban: -1s\n", -time.Second},
		{"unset inherits", "name: ds\n", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var model ModelRPMConfig
			require.NoError(t, yaml.Unmarshal([]byte(tc.yaml), &model))
			assert.Equal(t, tc.want, model.AttemptTimeoutBan)
		})
	}
}

// TestLoad_AttemptTimeoutBan_Levels checks both requested places: on a model
// nested under a credential and on the credential itself.
func TestLoad_AttemptTimeoutBan_Levels(t *testing.T) {
	var cfg Config
	require.NoError(t, yaml.Unmarshal([]byte(`
server:
  port: 8080
  master_key: test-key
credentials:
  - name: ali
    type: openai
    base_url: https://api.example.com
    api_key: test-key
    rpm: 100
    attempt_timeout_ban: 2m
    models:
      - name: deepseek-flash
        rpm: 100
        attempt_timeout_ban: 45
`), &cfg))

	assert.Equal(t, 2*time.Minute, cfg.Credentials[0].AttemptTimeoutBan)

	cfg.expandCredentialModels()
	require.Len(t, cfg.Models, 1)
	assert.Equal(t, "ali", cfg.Models[0].Credential)
	assert.Equal(t, 45*time.Second, cfg.Models[0].AttemptTimeoutBan)
}

// baseConfigForTimeoutValidation is the minimal Config that passes every
// unrelated Validate() check, so each case only varies a timeout field.
func baseConfigForTimeoutValidation() *Config {
	return &Config{
		Server: ServerConfig{
			Port:           8080,
			MaxBodySizeMB:  10,
			MasterKey:      "test-key",
			RequestTimeout: 5 * time.Second,
		},
		Credentials: []CredentialConfig{
			{Name: "ali", Type: "openai", APIKey: "key", BaseURL: "https://example.com", RPM: 10},
		},
		Fail2Ban: Fail2BanConfig{MaxAttempts: 3},
	}
}

// TestValidate_TimeoutOverrides pins the two startup checks added for the
// layered timeout fields: only the canonical -1s opt-out is accepted, and a
// positive response_header_timeout above request_timeout is rejected because
// it could never fire.
func TestValidate_TimeoutOverrides(t *testing.T) {
	tests := []struct {
		name        string
		mutate      func(*Config)
		errContains string
	}{
		{
			name:        "server header above request_timeout",
			mutate:      func(c *Config) { c.Server.ResponseHeaderTimeout = 10 * time.Second },
			errContains: "server.response_header_timeout: 10s exceeds request_timeout 5s",
		},
		{
			name:        "credential header above request_timeout",
			mutate:      func(c *Config) { c.Credentials[0].ResponseHeaderTimeout = 10 * time.Second },
			errContains: "credential ali response_header_timeout: 10s exceeds request_timeout 5s",
		},
		{
			name: "model header above request_timeout",
			mutate: func(c *Config) {
				c.Models = []ModelRPMConfig{{Name: "ds", Credential: "ali", ResponseHeaderTimeout: 10 * time.Second}}
			},
			errContains: "model ds on credential ali response_header_timeout: 10s exceeds request_timeout 5s",
		},
		{
			name:        "server header negative but not canonical",
			mutate:      func(c *Config) { c.Server.ResponseHeaderTimeout = -2 * time.Second },
			errContains: "server.response_header_timeout: -2s is invalid",
		},
		{
			name:        "credential header negative but not canonical",
			mutate:      func(c *Config) { c.Credentials[0].ResponseHeaderTimeout = -2 * time.Second },
			errContains: "credential ali response_header_timeout: -2s is invalid",
		},
		{
			name: "model ban negative but not canonical",
			mutate: func(c *Config) {
				c.Models = []ModelRPMConfig{{Name: "ds", Credential: "ali", AttemptTimeoutBan: -2 * time.Second}}
			},
			errContains: "model ds on credential ali attempt_timeout_ban: -2s is invalid",
		},
		{
			name: "canonical opt-outs and equal budget are accepted",
			mutate: func(c *Config) {
				c.Server.ResponseHeaderTimeout = -time.Second
				c.Credentials[0].AttemptTimeoutBan = -time.Second
				c.Models = []ModelRPMConfig{
					{Name: "ds", Credential: "ali", ResponseHeaderTimeout: 5 * time.Second, AttemptTimeoutBan: -time.Second},
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := baseConfigForTimeoutValidation()
			tc.mutate(cfg)
			err := cfg.Validate()
			if tc.errContains == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.errContains)
		})
	}
}

// TestLoad_ModelResponseHeaderTimeout_InsideCredential covers the requested
// shape end to end: a timeout declared on a model nested under a credential,
// plus one on a top-level model entry bound to that credential. Both must
// survive expansion into Config.Models, carrying the credential that serves
// them, so the proxy can resolve model -> credential -> server.
func TestLoad_ModelResponseHeaderTimeout_InsideCredential(t *testing.T) {
	var cfg Config
	require.NoError(t, yaml.Unmarshal([]byte(`
server:
  port: 8080
  master_key: test-key
credentials:
  - name: ali
    type: openai
    base_url: https://api.example.com
    api_key: test-key
    rpm: 100
    models:
      - name: deepseek-flash
        rpm: 100
        response_header_timeout: 2.5s
models:
  - name: sibling
    credential: ali
    rpm: 100
    response_header_timeout: 3
`), &cfg))
	cfg.expandCredentialModels()

	byName := make(map[string]ModelRPMConfig, len(cfg.Models))
	for _, model := range cfg.Models {
		byName[model.Name] = model
	}

	nested, ok := byName["deepseek-flash"]
	require.True(t, ok, "the model nested under the credential must be expanded into Config.Models")
	assert.Equal(t, "ali", nested.Credential)
	assert.Equal(t, 2500*time.Millisecond, nested.ResponseHeaderTimeout)

	sibling, ok := byName["sibling"]
	require.True(t, ok)
	assert.Equal(t, "ali", sibling.Credential)
	assert.Equal(t, 3*time.Second, sibling.ResponseHeaderTimeout)
}
