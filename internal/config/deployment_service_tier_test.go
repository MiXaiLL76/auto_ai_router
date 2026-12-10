package config

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLoadDeploymentServiceTier(t *testing.T) {
	const baseConfig = `
server:
  master_key: test-key
credentials:
  - name: fireworks
    type: openai
    api_key: provider-key
    base_url: https://example.com/v1
    rpm: 100
    models:
      - name: flash-priority
        service_tier: priority
      - name: flash-standard
`
	cfg, err := Load(writeTempConfig(t, baseConfig))
	require.NoError(t, err)
	require.Len(t, cfg.Models, 2)
	require.Equal(t, "fireworks", cfg.Models[0].Credential)
	require.Equal(t, "priority", cfg.Models[0].ServiceTier)
	require.Empty(t, cfg.Models[1].ServiceTier)

	const unscopedTier = `
models:
  - name: flash-priority
    service_tier: priority
`
	_, err = Load(writeTempConfig(t, baseConfig+unscopedTier))
	require.ErrorContains(t, err, "service_tier requires a credential")
}

func TestDeploymentServiceTierValidation(t *testing.T) {
	const base = `
server:
  master_key: test-key
credentials:
  - name: primary
    type: openai
    api_key: provider-key
    base_url: https://example.com/v1
    rpm: 100
models:
  - name: priority-model
    model: upstream-model
    credential: primary
    service_tier: priority
`
	for _, tt := range []struct {
		name, config, wantError string
	}{
		{"valid", base, ""},
		{"unknown credential", strings.Replace(base, "credential: primary", "credential: typo", 1), "unknown credential"},
		{"unsupported provider", strings.Replace(base, "type: openai", "type: anthropic", 1), "OpenAI-compatible"},
		{"proxy hop", strings.Replace(base, "type: openai", "type: proxy", 1), "OpenAI-compatible"},
		{"comet openai protocol", strings.Replace(base, "type: openai", "type: cometapi\n    openai_proto: true", 1), ""},
		{"system one", strings.Replace(base, "type: openai", "type: openai\n    system_one: true", 1), "OpenAI-compatible"},
		{"messages passthrough", base + "    passthrough_messages: true\n", "passthrough_messages"},
		{"messages on sibling entry", base + "  - name: priority-model\n    passthrough_messages: true\n", "passthrough_messages"},
		{"messages override disabled", base + "    passthrough_messages: true\n  - name: priority-model\n    passthrough_messages: false\n", ""},
		{"minimax real model", strings.Replace(base, "upstream-model", "MiniMaxAI/MiniMax-M3.1-Flash", 1), "no service tiers"},
		{"minimax without mapping", strings.Replace(strings.Replace(base, "    model: upstream-model\n", "", 1), "priority-model", "MiniMax-M3.1-Flash", 1), "no service tiers"},
		{"minimax standard", strings.Replace(strings.Replace(base, "upstream-model", "MiniMax-M3.1-Flash", 1), "service_tier: priority", "service_tier: auto", 1), ""},
		{"vllm compatible", strings.Replace(base, "type: openai", "type: vllm", 1), ""},
		{"no tier retains existing behavior", strings.Replace(strings.Replace(base, "credential: primary", "credential: typo", 1), "    service_tier: priority\n", "", 1), ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Load(writeTempConfig(t, tt.config))
			if tt.wantError == "" {
				require.NoError(t, err)
			} else {
				require.ErrorContains(t, err, tt.wantError)
			}
		})
	}
}

func TestDeploymentServiceTierDBCredentialDiscovery(t *testing.T) {
	cfg := Config{Models: []ModelRPMConfig{{Name: "alias", Credential: "db-credential", ServiceTier: "priority"}}}
	cfg.LiteLLMDB.Enabled = true
	require.NoError(t, cfg.validateServiceTiers(), "DB credentials are checked at request preparation, not before discovery")
}
