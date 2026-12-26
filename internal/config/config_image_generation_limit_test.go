package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestServerMaxConcurrentImageGenerations(t *testing.T) {
	var cfg ServerConfig
	require.NoError(t, yaml.Unmarshal([]byte("port: 8080\n"), &cfg))
	assert.Equal(t, 1, cfg.MaxConcurrentImageGenerations, "starts at 1 pending a load test to size it")
	require.NoError(t, yaml.Unmarshal([]byte("max_concurrent_image_generations: 5\n"), &cfg))
	assert.Equal(t, 5, cfg.MaxConcurrentImageGenerations)
	require.NoError(t, yaml.Unmarshal([]byte("max_concurrent_image_generations: 0\n"), &cfg))
	assert.Zero(t, cfg.MaxConcurrentImageGenerations, "0 is an explicit no-cap, not the default")
	assert.Error(t, yaml.Unmarshal([]byte("max_concurrent_image_generations: many\n"), &cfg))

	c := baseValidConfigForKafkaTests()
	c.Server.MaxConcurrentImageGenerations = 5
	require.NoError(t, c.Validate())
	c.Server.MaxConcurrentImageGenerations = -1
	err := c.Validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "max_concurrent_image_generations")
}
