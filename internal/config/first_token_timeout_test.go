package config

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// TestModelRPMConfig_FirstTokenTimeout pins the parsing rules of the per-model
// first-token budget: a Go duration, a bare number of seconds (the form the
// feature is configured with in production), a fractional value, and the
// canonical opt-out.
func TestModelRPMConfig_FirstTokenTimeout(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		want time.Duration
	}{
		{"duration", "name: ds\nfirst_token_timeout: 5s\n", 5 * time.Second},
		{"bare seconds", "name: ds\nfirst_token_timeout: 5\n", 5 * time.Second},
		{"fractional seconds", "name: ds\nfirst_token_timeout: 2.5\n", 2500 * time.Millisecond},
		{"milliseconds", "name: ds\nfirst_token_timeout: 900ms\n", 900 * time.Millisecond},
		{"negative opt-out", "name: ds\nfirst_token_timeout: -1s\n", -time.Second},
		{"unset inherits", "name: ds\n", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var model ModelRPMConfig
			require.NoError(t, yaml.Unmarshal([]byte(tc.yaml), &model))
			assert.Equal(t, tc.want, model.FirstTokenTimeout)
		})
	}
}

func TestModelRPMConfig_FirstTokenTimeout_Invalid(t *testing.T) {
	var model ModelRPMConfig
	err := yaml.Unmarshal([]byte("name: ds\nfirst_token_timeout: soon\n"), &model)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "first_token_timeout for model 'ds'")
}

// TestLoad_FirstTokenTimeout_Levels covers all three layers in one document:
// the server default, a credential override, and a model override nested under
// the credential. Expansion must carry the model value into Config.Models with
// the serving credential attached, so the proxy can resolve model -> credential
// -> server.
func TestLoad_FirstTokenTimeout_Levels(t *testing.T) {
	var cfg Config
	require.NoError(t, yaml.Unmarshal([]byte(`
server:
  port: 8080
  master_key: test-key
  first_token_timeout: 8
credentials:
  - name: ali
    type: openai
    base_url: https://api.example.com
    api_key: test-key
    rpm: 100
    first_token_timeout: 6s
    models:
      - name: deepseek-flash
        rpm: 100
        first_token_timeout: 5
models:
  - name: sibling
    credential: ali
    rpm: 100
    first_token_timeout: 4.5
`), &cfg))

	assert.Equal(t, 8*time.Second, cfg.Server.FirstTokenTimeout)
	assert.Equal(t, 6*time.Second, cfg.Credentials[0].FirstTokenTimeout)

	cfg.expandCredentialModels()
	byName := make(map[string]ModelRPMConfig, len(cfg.Models))
	for _, model := range cfg.Models {
		byName[model.Name] = model
	}

	nested, ok := byName["deepseek-flash"]
	require.True(t, ok, "the model nested under the credential must be expanded into Config.Models")
	assert.Equal(t, "ali", nested.Credential)
	assert.Equal(t, 5*time.Second, nested.FirstTokenTimeout)

	sibling, ok := byName["sibling"]
	require.True(t, ok)
	assert.Equal(t, "ali", sibling.Credential)
	assert.Equal(t, 4500*time.Millisecond, sibling.FirstTokenTimeout)
}

// TestValidate_FirstTokenTimeout pins the startup checks shared with
// response_header_timeout: only the canonical -1s opt-out is accepted, and a
// positive budget above request_timeout is rejected because it could never
// fire.
func TestValidate_FirstTokenTimeout(t *testing.T) {
	tests := []struct {
		name        string
		mutate      func(*Config)
		errContains string
	}{
		{
			name:        "server above request_timeout",
			mutate:      func(c *Config) { c.Server.FirstTokenTimeout = 10 * time.Second },
			errContains: "server.first_token_timeout: 10s exceeds request_timeout 5s",
		},
		{
			name:        "credential above request_timeout",
			mutate:      func(c *Config) { c.Credentials[0].FirstTokenTimeout = 10 * time.Second },
			errContains: "credential ali first_token_timeout: 10s exceeds request_timeout 5s",
		},
		{
			name: "model above request_timeout",
			mutate: func(c *Config) {
				c.Models = []ModelRPMConfig{{Name: "ds", Credential: "ali", FirstTokenTimeout: 10 * time.Second}}
			},
			errContains: "model ds on credential ali first_token_timeout: 10s exceeds request_timeout 5s",
		},
		{
			name: "server header plus first-token exceeds request_timeout",
			mutate: func(c *Config) {
				c.Server.ResponseHeaderTimeout = 3 * time.Second
				c.Server.FirstTokenTimeout = 3 * time.Second
			},
			errContains: "server: response_header_timeout 3s + first_token_timeout 3s exceeds request_timeout 5s",
		},
		{
			name: "credential header plus first-token exceeds request_timeout",
			mutate: func(c *Config) {
				c.Credentials[0].ResponseHeaderTimeout = 3 * time.Second
				c.Credentials[0].FirstTokenTimeout = 3 * time.Second
			},
			errContains: "credential ali: response_header_timeout 3s + first_token_timeout 3s exceeds request_timeout 5s",
		},
		{
			name: "model header plus first-token exceeds request_timeout",
			mutate: func(c *Config) {
				c.Models = []ModelRPMConfig{{
					Name: "ds", Credential: "ali",
					ResponseHeaderTimeout: 3 * time.Second,
					FirstTokenTimeout:     3 * time.Second,
				}}
			},
			errContains: "model ds on credential ali: response_header_timeout 3s + first_token_timeout 3s exceeds request_timeout 5s",
		},
		{
			name: "header plus first-token equal to request_timeout is accepted",
			mutate: func(c *Config) {
				c.Server.ResponseHeaderTimeout = 2 * time.Second
				c.Server.FirstTokenTimeout = 3 * time.Second
			},
		},
		{
			name:        "server negative but not canonical",
			mutate:      func(c *Config) { c.Server.FirstTokenTimeout = -2 * time.Second },
			errContains: "server.first_token_timeout: -2s is invalid",
		},
		{
			name:        "credential negative but not canonical",
			mutate:      func(c *Config) { c.Credentials[0].FirstTokenTimeout = -2 * time.Second },
			errContains: "credential ali first_token_timeout: -2s is invalid",
		},
		{
			name: "model negative but not canonical",
			mutate: func(c *Config) {
				c.Models = []ModelRPMConfig{{Name: "ds", Credential: "ali", FirstTokenTimeout: -2 * time.Second}}
			},
			errContains: "model ds on credential ali first_token_timeout: -2s is invalid",
		},
		{
			name: "canonical opt-outs and equal budget are accepted",
			mutate: func(c *Config) {
				c.Server.FirstTokenTimeout = -time.Second
				c.Credentials[0].FirstTokenTimeout = -time.Second
				c.Models = []ModelRPMConfig{
					{Name: "ds", Credential: "ali", FirstTokenTimeout: 5 * time.Second},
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
