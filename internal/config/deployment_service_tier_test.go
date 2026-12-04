package config

import (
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
