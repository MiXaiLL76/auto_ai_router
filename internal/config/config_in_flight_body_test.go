package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestServerMaxInFlightBodyMB(t *testing.T) {
	var cfg ServerConfig
	require.NoError(t, yaml.Unmarshal([]byte("port: 8080\n"), &cfg))
	assert.Zero(t, cfg.MaxInFlightBodyMB, "counted only by default")
	require.NoError(t, yaml.Unmarshal([]byte("max_in_flight_body_mb: 2048\n"), &cfg))
	assert.Equal(t, 2048, cfg.MaxInFlightBodyMB)
	assert.Error(t, yaml.Unmarshal([]byte("max_in_flight_body_mb: lots\n"), &cfg))

	c := baseValidConfigForKafkaTests()
	c.Server.MaxInFlightBodyMB = c.Server.MaxBodySizeMB
	require.NoError(t, c.Validate())
	c.Server.MaxInFlightBodyMB = 0
	require.NoError(t, c.Validate())
	for _, bad := range []int{-1, c.Server.MaxBodySizeMB - 1} {
		c.Server.MaxInFlightBodyMB = bad
		err := c.Validate()
		require.Error(t, err, bad)
		assert.Contains(t, err.Error(), "max_in_flight_body_mb")
	}
}
