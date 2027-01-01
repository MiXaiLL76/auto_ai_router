package config

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoad_WebUIEnabled(t *testing.T) {
	t.Setenv("TEST_WEBUI_ENABLED", "false")

	for name, tc := range map[string]struct {
		monitoring string
		want       bool
	}{
		"no section":    {"", true},
		"empty section": {"monitoring:\n", true},
		"not set":       {"monitoring:\n  log_errors: false\n", true},
		"on":            {"monitoring:\n  webui_enabled: true\n", true},
		"off":           {"monitoring:\n  webui_enabled: false\n", false},
		"off from env":  {"monitoring:\n  webui_enabled: os.environ/TEST_WEBUI_ENABLED\n", false},
	} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "config.yaml")
			content := `
server:
  port: 8080
  master_key: "sk-test"
credentials:
  - name: "c1"
    type: "openai"
    api_key: "sk-1"
    base_url: "https://api.openai.com"
    rpm: 10
` + tc.monitoring
			require.NoError(t, os.WriteFile(path, []byte(content), 0o600))

			cfg, err := Load(path)
			require.NoError(t, err)
			assert.Equal(t, tc.want, cfg.Monitoring.WebUIEnabled)
		})
	}
}
