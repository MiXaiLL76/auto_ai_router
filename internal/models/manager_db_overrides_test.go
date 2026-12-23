package models

import (
	"log/slog"
	"os"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A DB-sourced model's per-model settings must reach the proxy, and a DB row that goes away must
// take its settings with it.
//
// These are the fields modeltable.applyAirModelParams fills from a row's air_* keys. Before
// UpdateDBModels rebuilt them, only the config.yaml loop in New() ever set the maps the proxy's
// Get* methods read, so every one of them was silently dropped for a DB model: the row could say
// drain_upstream_on_abort: true or service_tier: priority and the router would never act on it.
func TestUpdateDBModelsCarriesPerModelOverrides(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, nil)
	creds := []config.CredentialConfig{{Name: "ms"}}

	dbModel := config.ModelRPMConfig{
		Name:                    "kimi-k3",
		Credential:              "ms",
		ServiceTier:             "priority",
		ResponseHeaderTimeout:   15 * time.Second,
		FirstTokenTimeout:       20 * time.Second,
		CommitDeadline:          30 * time.Second,
		AttemptReserve:          5 * time.Second,
		DrainTimeout:            450 * time.Second,
		DrainUpstreamOnAbort:    true,
		DrainUpstreamOnAbortSet: true,
	}
	manager.UpdateDBModels([]config.ModelRPMConfig{dbModel}, creds, creds)

	assert.Equal(t, "priority", manager.GetServiceTier("kimi-k3", "ms"))
	assert.Equal(t, 15*time.Second, manager.GetResponseHeaderTimeout("kimi-k3", "ms"))
	assert.Equal(t, 20*time.Second, manager.GetFirstTokenTimeout("kimi-k3", "ms"))
	assert.Equal(t, 30*time.Second, manager.GetCommitDeadline("kimi-k3", "ms"))
	assert.Equal(t, 5*time.Second, manager.GetAttemptReserve("kimi-k3", "ms"))
	assert.Equal(t, 450*time.Second, manager.GetDrainTimeout("kimi-k3", "ms"))

	drain, set := manager.GetDrainUpstreamOnAbort("kimi-k3", "ms")
	assert.True(t, set, "the DB row set the flag explicitly, so it must read as set")
	assert.True(t, drain)
}

func TestMessagesReasoningReloadIsScopedToTheRoute(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, nil)
	creds := []config.CredentialConfig{{Name: "first"}, {Name: "second"}}
	profile := &config.MessagesReasoning{AdaptiveEffort: config.MessagesAdaptiveProviderDefault}
	first := config.ModelRPMConfig{Name: "m", Credential: "first", MessagesReasoning: profile}
	second := config.ModelRPMConfig{Name: "m", Credential: "second"}
	manager.UpdateDBModels([]config.ModelRPMConfig{first, second}, creds, creds)

	assert.Equal(t, profile, manager.GetMessagesReasoning("m", "first"))
	assert.Nil(t, manager.GetMessagesReasoning("m", "second"))

	first.MessagesReasoning = nil
	manager.UpdateDBModels([]config.ModelRPMConfig{first, second}, creds, creds)
	assert.Nil(t, manager.GetMessagesReasoning("m", "first"))
}

// The rebuild starts from the config.yaml snapshot rather than adding on top, so a DB row that is
// removed goes back to what the file says -- and never leaves its own value behind.
func TestUpdateDBModelsRestoresStaticOverridesWhenTheRowGoes(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	static := []config.ModelRPMConfig{{
		Name:                    "kimi-k3",
		Credential:              "ms",
		DrainTimeout:            100 * time.Second,
		DrainUpstreamOnAbort:    false,
		DrainUpstreamOnAbortSet: true,
	}}
	manager := New(logger, 50, static)
	creds := []config.CredentialConfig{{Name: "ms"}}

	// The DB row states something else for the same alias and credential.
	manager.UpdateDBModels([]config.ModelRPMConfig{{
		Name:                    "kimi-k3",
		Credential:              "ms",
		DrainTimeout:            450 * time.Second,
		DrainUpstreamOnAbort:    true,
		DrainUpstreamOnAbortSet: true,
	}}, creds, creds)
	require.Equal(t, 450*time.Second, manager.GetDrainTimeout("kimi-k3", "ms"),
		"the DB row must win over config.yaml while it exists")

	// It goes away.
	manager.UpdateDBModels(nil, creds, creds)

	assert.Equal(t, 100*time.Second, manager.GetDrainTimeout("kimi-k3", "ms"),
		"after the DB row is gone, config.yaml's budget must come back")
	drain, set := manager.GetDrainUpstreamOnAbort("kimi-k3", "ms")
	assert.True(t, set)
	assert.False(t, drain, "config.yaml's explicit false must come back, not the DB row's true")
}

// A field the row leaves unset must stay unset, so the credential and server levels still apply.
func TestUpdateDBModelsLeavesAbsentOverridesUnset(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, nil)
	creds := []config.CredentialConfig{{Name: "ms"}}

	manager.UpdateDBModels([]config.ModelRPMConfig{{Name: "plain", Credential: "ms"}}, creds, creds)

	assert.Empty(t, manager.GetServiceTier("plain", "ms"))
	assert.Zero(t, manager.GetDrainTimeout("plain", "ms"))
	_, set := manager.GetDrainUpstreamOnAbort("plain", "ms")
	assert.False(t, set, "an absent flag is not a statement, so the credential's value must apply")
	assert.False(t, manager.HasPassthroughResponsesOverride("plain", "ms"))
}

// Code review (2026-12-10): two credentials under one alias with different passthrough_responses /
// passthrough_messages must each keep their own answer, not whichever row a sync happened to read last
// (the SQL carries no ORDER BY, so "last one wins" used to depend on an unspecified read order).
func TestUpdateDBModelsScopesPassthroughOverridesPerCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, nil)
	creds := []config.CredentialConfig{{Name: "openai-native", Type: config.ProviderTypeOpenAI}, {Name: "proxy-a"}}

	yes, no := true, false
	manager.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-5", Credential: "openai-native", PassthroughResponses: &yes, PassthroughMessages: &no},
		{Name: "gpt-5", Credential: "proxy-a", PassthroughResponses: &no, PassthroughMessages: &yes},
	}, creds, creds)

	assert.True(t, manager.IsPassthroughResponsesForProvider("gpt-5", "openai-native", config.ProviderTypeOpenAI),
		"openai-native's own true must not be lost")
	assert.False(t, manager.IsPassthroughResponsesForProvider("gpt-5", "proxy-a", config.ProviderTypeOpenAI),
		"proxy-a's own false must not be overridden by openai-native's true under the same alias")
	assert.False(t, manager.IsPassthroughMessagesForProvider("gpt-5", "openai-native", config.ProviderTypeOpenAI))
	assert.True(t, manager.IsPassthroughMessagesForProvider("gpt-5", "proxy-a", config.ProviderTypeOpenAI))

	// A credential the alias also serves but that stated no override of its own falls back to the
	// provider default/auto-detect, not to either of the other two credentials' explicit values.
	assert.False(t, manager.HasPassthroughResponsesOverride("gpt-5", "a-third-credential"))
}

// A row's explicit override still applies when credential is passed as "" by a caller that has not
// picked one yet (IsPassthroughResponses itself, never credential-aware) - it reads the credential-less
// entry alone, the same as before credential scoping existed.
func TestUpdateDBModelsCredentiallessPassthroughStillWorks(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 50, nil)
	creds := []config.CredentialConfig{{Name: "c"}}

	yes := true
	manager.UpdateDBModels([]config.ModelRPMConfig{{Name: "m", PassthroughResponses: &yes}}, creds, creds)

	assert.True(t, manager.IsPassthroughResponses("m"))
	assert.True(t, manager.IsPassthroughResponsesForProvider("m", "any-credential-at-all", config.ProviderTypeOpenAI),
		"a credential-less override still applies to every credential of the alias")
}
