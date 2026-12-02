package models

import (
	"log/slog"
	"os"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
)

// TestGetResponseHeaderTimeout covers the lookup the proxy relies on for the
// per-model budget: a credential-specific entry wins over the credential-less
// one, the credential-less one serves every other credential, and an unknown
// model has no override (0, meaning "inherit credential/server").
func TestGetResponseHeaderTimeout(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, []config.ModelRPMConfig{
		{Name: "deepseek", ResponseHeaderTimeout: 5 * time.Second},
		{Name: "deepseek", Credential: "ali", ResponseHeaderTimeout: 2500 * time.Millisecond},
		{Name: "opted-out", Credential: "ali", ResponseHeaderTimeout: -time.Second},
	})

	assert.Equal(t, 2500*time.Millisecond, manager.GetResponseHeaderTimeout("deepseek", "ali"),
		"the entry bound to the serving credential must win")
	assert.Equal(t, 5*time.Second, manager.GetResponseHeaderTimeout("deepseek", "other"),
		"a credential-less entry must serve every other credential")
	assert.Equal(t, -time.Second, manager.GetResponseHeaderTimeout("opted-out", "ali"),
		"a negative override is a real value, not 'unset'")
	assert.Equal(t, time.Duration(0), manager.GetResponseHeaderTimeout("unknown", "ali"),
		"an unknown model has no per-model override")
}

// TestGetAttemptTimeoutBan mirrors TestGetResponseHeaderTimeout for the ban
// duration: credential-specific entry wins, credential-less entry is the
// fallback, and an unknown model has no override.
func TestGetAttemptTimeoutBan(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, []config.ModelRPMConfig{
		{Name: "deepseek", AttemptTimeoutBan: 2 * time.Minute},
		{Name: "deepseek", Credential: "ali", AttemptTimeoutBan: 45 * time.Second},
		{Name: "no-ban", Credential: "ali", AttemptTimeoutBan: -time.Second},
	})

	assert.Equal(t, 45*time.Second, manager.GetAttemptTimeoutBan("deepseek", "ali"))
	assert.Equal(t, 2*time.Minute, manager.GetAttemptTimeoutBan("deepseek", "other"))
	assert.Equal(t, -time.Second, manager.GetAttemptTimeoutBan("no-ban", "ali"))
	assert.Equal(t, time.Duration(0), manager.GetAttemptTimeoutBan("unknown", "ali"))
}
