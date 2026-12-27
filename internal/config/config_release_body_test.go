package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestServerReleaseRequestBody(t *testing.T) {
	var cfg ServerConfig
	require.NoError(t, yaml.Unmarshal([]byte("port: 8080\n"), &cfg))
	assert.False(t, cfg.ReleaseRequestBody, "off by default")
	require.NoError(t, yaml.Unmarshal([]byte("release_request_body: true\n"), &cfg))
	assert.True(t, cfg.ReleaseRequestBody)
	assert.Error(t, yaml.Unmarshal([]byte("release_request_body: maybe\n"), &cfg))
}
