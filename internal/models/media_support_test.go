package models

import (
	"log/slog"
	"os"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func boolPtr(b bool) *bool { return &b }

// Media capability flags are per (alias, credential): one credential of an
// alias may support audio or video while another does not, so the lookup must
// not fold the flags onto the model name.
func TestMediaCapabilityFlags_ScopedPerCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "openai", SupportsAudioInput: boolPtr(true), SupportsVideoClient: boolPtr(true), SupportsVideoServer: boolPtr(true)},
		{Name: "gpt-6.3-astra", Credential: "azure", SupportsAudioInput: boolPtr(false), SupportsVideoClient: boolPtr(false), SupportsVideoServer: boolPtr(false)},
		{Name: "plain", Credential: "openai"},
	})

	require.NotNil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "openai"))
	assert.True(t, *manager.GetSupportsAudioInput("gpt-6.3-astra", "openai"))
	require.NotNil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "azure"))
	assert.False(t, *manager.GetSupportsAudioInput("gpt-6.3-astra", "azure"))
	require.NotNil(t, manager.GetSupportsVideoClient("gpt-6.3-astra", "azure"))
	assert.False(t, *manager.GetSupportsVideoClient("gpt-6.3-astra", "azure"))
	require.NotNil(t, manager.GetSupportsVideoServer("gpt-6.3-astra", "openai"))
	assert.True(t, *manager.GetSupportsVideoServer("gpt-6.3-astra", "openai"))

	// Unset stays nil (the credential is routed as before).
	assert.Nil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "missing"))
	assert.Nil(t, manager.GetSupportsVideoClient("gpt-6.3-astra", "missing"))
	assert.Nil(t, manager.GetSupportsVideoServer("gpt-6.3-astra", "missing"))
	assert.Nil(t, manager.GetSupportsAudioInput("plain", "openai"))
	assert.Nil(t, manager.GetSupportsVideoClient("unknown-model", "openai"))
}

// A credential-less entry (config.yaml models[] without credential) applies to
// every credential of the alias; a credential-bound entry wins over it.
func TestMediaCapabilityFlags_CredentialLessFallback(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", SupportsAudioInput: boolPtr(false)},
		{Name: "gpt-6.3-astra", Credential: "openai", SupportsAudioInput: boolPtr(true)},
	})

	require.NotNil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "openai"))
	assert.True(t, *manager.GetSupportsAudioInput("gpt-6.3-astra", "openai"))
	require.NotNil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "azure"))
	assert.False(t, *manager.GetSupportsAudioInput("gpt-6.3-astra", "azure"))
}

func TestMediaCapabilityFlags_DBSyncRebuild(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, nil)
	creds := []config.CredentialConfig{{Name: "openai"}, {Name: "azure"}}

	manager.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-6.3-astra", Credential: "openai", SupportsAudioInput: boolPtr(true), SupportsVideoClient: boolPtr(true), SupportsVideoServer: boolPtr(true)},
		{Name: "gpt-6.3-astra", Credential: "azure", SupportsAudioInput: boolPtr(false), SupportsVideoClient: boolPtr(false), SupportsVideoServer: boolPtr(false)},
	}, creds, creds)

	require.NotNil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "openai"))
	assert.True(t, *manager.GetSupportsAudioInput("gpt-6.3-astra", "openai"))
	require.NotNil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "azure"))
	assert.False(t, *manager.GetSupportsAudioInput("gpt-6.3-astra", "azure"))
	require.NotNil(t, manager.GetSupportsVideoClient("gpt-6.3-astra", "azure"))
	assert.False(t, *manager.GetSupportsVideoClient("gpt-6.3-astra", "azure"))
	require.NotNil(t, manager.GetSupportsVideoServer("gpt-6.3-astra", "openai"))
	assert.True(t, *manager.GetSupportsVideoServer("gpt-6.3-astra", "openai"))

	// The row goes away: the flags go with it.
	manager.UpdateDBModels(nil, creds, creds)
	assert.Nil(t, manager.GetSupportsAudioInput("gpt-6.3-astra", "openai"))
	assert.Nil(t, manager.GetSupportsVideoClient("gpt-6.3-astra", "openai"))
	assert.Nil(t, manager.GetSupportsVideoServer("gpt-6.3-astra", "openai"))
}
