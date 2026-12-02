package models

import (
	"log/slog"
	"os"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
)

// TestGetFirstTokenTimeout covers the lookup the proxy relies on for the
// per-model first-token budget: a credential-specific entry wins over the
// credential-less one, the credential-less one serves every other credential,
// and an unknown model has no override (0, meaning "inherit credential/server").
func TestGetFirstTokenTimeout(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, []config.ModelRPMConfig{
		{Name: "deepseek", FirstTokenTimeout: 8 * time.Second},
		{Name: "deepseek", Credential: "ali", FirstTokenTimeout: 5 * time.Second},
		{Name: "opted-out", Credential: "ali", FirstTokenTimeout: -time.Second},
	})

	assert.Equal(t, 5*time.Second, manager.GetFirstTokenTimeout("deepseek", "ali"),
		"the entry bound to the serving credential must win")
	assert.Equal(t, 8*time.Second, manager.GetFirstTokenTimeout("deepseek", "other"),
		"a credential-less entry must serve every other credential")
	assert.Equal(t, -time.Second, manager.GetFirstTokenTimeout("opted-out", "ali"),
		"a negative override is a real value, not 'unset'")
	assert.Equal(t, time.Duration(0), manager.GetFirstTokenTimeout("unknown", "ali"),
		"an unknown model has no per-model override")
}
