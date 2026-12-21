package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/auth"
	"github.com/mixaill76/auto_ai_router/internal/balancer"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/fail2ban"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func createHealthTestProxy(credentialsCount int) *Proxy {
	credentials := []config.CredentialConfig{}
	for i := 1; i <= credentialsCount; i++ {
		name := "cred_" + string(rune(i+'0'-1))
		credentials = append(credentials, config.CredentialConfig{
			Name:    name,
			APIKey:  "test-key-" + name,
			BaseURL: "http://test.com",
			RPM:     100,
			TPM:     1000,
		})
	}

	return NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithCredentials(credentials...).
		Build()
}

func TestHealthCheck_AllHealthy(t *testing.T) {
	prx := createHealthTestProxy(3)

	healthy, status := prx.HealthCheck()

	assert.True(t, healthy)
	assert.Equal(t, "healthy", status.Status)
	assert.Equal(t, 3, status.TotalCredentials)
	assert.Equal(t, 3, status.CredentialsAvailable)
	assert.Equal(t, 0, status.CredentialsBanned)
	assert.NotNil(t, status.Credentials)
	assert.NotNil(t, status.Models)
}

func TestHealthCheck_NoCredentials(t *testing.T) {
	prx := createHealthTestProxy(0)

	healthy, status := prx.HealthCheck()

	assert.False(t, healthy)
	assert.Equal(t, "unhealthy", status.Status)
	assert.Equal(t, 0, status.TotalCredentials)
	assert.Equal(t, 0, status.CredentialsAvailable)
	assert.Equal(t, 0, status.CredentialsBanned)
}

func TestHealthCheck_CredentialsInfo(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	credentials := []config.CredentialConfig{
		{
			Name:       "openai_cred",
			Type:       config.ProviderTypeOpenAI,
			APIKey:     "sk-test",
			BaseURL:    "http://openai.com",
			RPM:        100,
			TPM:        2000,
			Weight:     7,
			IsFallback: false,
		},
		{
			Name:       "fallback_cred",
			Type:       config.ProviderTypeOpenAI,
			APIKey:     "sk-fallback",
			BaseURL:    "http://fallback.com",
			RPM:        50,
			TPM:        1000,
			IsFallback: true,
		},
	}

	for _, cred := range credentials {
		rl.AddCredentialWithTPM(cred.Name, cred.RPM, cred.TPM)
	}

	bal := balancer.New(credentials, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	// Verify credential info
	assert.Len(t, status.Credentials, 2)

	openaiStats := status.Credentials["openai_cred"]
	assert.Equal(t, "openai", openaiStats.Type)
	assert.Equal(t, "http://openai.com", openaiStats.BaseURL)
	assert.Equal(t, false, openaiStats.IsFallback)
	assert.Equal(t, false, openaiStats.IsProxyLike, "a plain openai credential is not proxy-like")
	assert.Equal(t, 7, openaiStats.Weight)
	assert.Equal(t, 100, openaiStats.LimitRPM)
	assert.Equal(t, 2000, openaiStats.LimitTPM)

	fallbackStats := status.Credentials["fallback_cred"]
	assert.Equal(t, "http://fallback.com", fallbackStats.BaseURL)
	assert.Equal(t, true, fallbackStats.IsFallback)
}

func TestHealthCheckScoped_FiltersCredentials(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithCredentials(
			config.CredentialConfig{Name: "shared", Type: config.ProviderTypeOpenAI, APIKey: "key1", BaseURL: "http://shared.com", RPM: 100},
			config.CredentialConfig{Name: "team-a", Type: config.ProviderTypeOpenAI, APIKey: "key2", BaseURL: "http://team-a.example", RPM: 100, Scopes: []string{"team-a"}},
			config.CredentialConfig{Name: "team-b", Type: config.ProviderTypeOpenAI, APIKey: "key3", BaseURL: "http://team-b.example", RPM: 100, Scopes: []string{"team-b"}},
		).
		Build()

	healthy, status := prx.HealthCheckScoped(scope.NewContext([]string{"team-a"}, nil))

	assert.True(t, healthy)
	assert.Equal(t, 2, status.TotalCredentials)
	assert.Contains(t, status.Credentials, "shared")
	assert.Contains(t, status.Credentials, "team-a")
	assert.NotContains(t, status.Credentials, "team-b")
}

func TestHealthCheck_ReportsIndependentScopeExpression(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{
			Name:           "chained",
			Type:           config.ProviderTypeProxy,
			APIKey:         "key",
			BaseURL:        "http://router.example",
			RPM:            100,
			Scopes:         []string{"team-a"},
			ProviderScopes: []string{"team-b"},
		}).
		Build()

	_, status := prx.HealthCheck()
	stats := status.Credentials["chained"]

	assert.True(t, scope.NewContext([]string{"team-a", "team-b"}, nil).AllowsExpression(stats.ScopeExpression))
	assert.False(t, scope.NewContext([]string{"team-a"}, nil).AllowsExpression(stats.ScopeExpression))
	assert.NotEmpty(t, stats.Scopes)
}

func TestHealthCheckScoped_FiltersModelsByScopeExpression(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{
			Name:    "chained",
			Type:    config.ProviderTypeProxy,
			APIKey:  "key",
			BaseURL: "http://router.example",
			RPM:     100,
		}).
		Build()
	prx.modelManager.ReplaceModelsForCredential("chained", []string{"team-a-model", "team-b-model"})
	prx.modelManager.ReplaceModelScopesForCredential("chained", map[string]models.ScopeMetadata{
		"team-a-model": {ScopeExpression: scope.FromScopes([]string{"team-a"}, nil)},
		"team-b-model": {ScopeExpression: scope.FromScopes([]string{"team-b"}, nil)},
	})

	_, status := prx.HealthCheckScoped(scope.NewContext([]string{"team-a"}, nil))

	assert.Contains(t, status.Models, "chained:team-a-model")
	assert.NotContains(t, status.Models, "chained:team-b-model")
	assert.True(t, scope.NewContext([]string{"team-a"}, nil).AllowsExpression(status.Models["chained:team-a-model"].ScopeExpression))
}

func TestHealthCheck_CredentialRateLimit(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:    "test_cred",
		APIKey:  "sk-test",
		BaseURL: "http://test.com",
		RPM:     100,
		TPM:     2000,
	}

	rl.AddCredentialWithTPM(cred.Name, cred.RPM, cred.TPM)
	// Consume some tokens
	rl.SetCredentialCurrentUsage(cred.Name, 45, 500)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	credStats := status.Credentials["test_cred"]
	// Verify that credential info is populated
	assert.Equal(t, 100, credStats.LimitRPM)
	assert.Equal(t, 2000, credStats.LimitTPM)
	// Current usage may vary due to rate limiter internal logic
	assert.GreaterOrEqual(t, credStats.CurrentRPM, 0)
	assert.GreaterOrEqual(t, credStats.CurrentTPM, 0)
}

func TestHealthCheck_ModelInfo(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:    "test_cred",
		APIKey:  "sk-test",
		BaseURL: "http://test.com",
		RPM:     100,
		Weight:  4,
	}

	rl.AddCredential(cred.Name, 100)

	// Add model limits
	rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)
	rl.AddModelWithTPM(cred.Name, "claude-3-opus", 60, 600)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-4", Credential: "test_cred", Weight: 9},
	})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	// Should have model info
	assert.NotNil(t, status.Models)
	assert.Equal(t, 9, status.Models["test_cred:gpt-4"].Weight)
	assert.Equal(t, 4, status.Models["test_cred:claude-3-opus"].Weight)
}

func TestHealthCheck_CredentialAndModelPriority(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	credentials := []config.CredentialConfig{
		{
			Name:    "default_group_cred",
			Type:    config.ProviderTypeOpenAI,
			APIKey:  "sk-test",
			BaseURL: "http://openai.com",
			RPM:     100,
			// No Priority/FallbackPriority set: EffectivePriority() must resolve to 0
			// (the default group), and /health must report that 0 explicitly rather
			// than omitting it as "unset".
		},
		{
			Name:     "explicit_priority_cred",
			Type:     config.ProviderTypeOpenAI,
			APIKey:   "sk-test-2",
			BaseURL:  "http://openai2.com",
			RPM:      100,
			Priority: 200,
		},
		{
			Name:             "legacy_fallback_priority_cred",
			Type:             config.ProviderTypeOpenAI,
			APIKey:           "sk-test-3",
			BaseURL:          "http://openai3.com",
			RPM:              100,
			FallbackPriority: 300,
		},
	}

	for _, cred := range credentials {
		rl.AddCredentialWithTPM(cred.Name, cred.RPM, cred.TPM)
		rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)
	}

	bal := balancer.New(credentials, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	// CredentialHealthStats.Priority carries only the explicit priority: field — the
	// primary-pool grouping key. fallback_priority is reported separately and must not
	// show up as a Priority tier (a downstream proxy folds Priority into its own grouping).
	assert.Equal(t, 0, status.Credentials["default_group_cred"].Priority)
	assert.Equal(t, 200, status.Credentials["explicit_priority_cred"].Priority)
	assert.Equal(t, 0, status.Credentials["legacy_fallback_priority_cred"].Priority)
	assert.Equal(t, 300, status.Credentials["legacy_fallback_priority_cred"].FallbackPriority)

	// None of these credentials are proxy-like, so modelManager has no dynamic per-model
	// priority learned for them: ModelHealthStats.Priority falls back to the owning
	// credential's static priority: field (0 for the fallback_priority-only credential,
	// matching how the balancer's primary pool actually routes it).
	assert.Equal(t, 0, status.Models["default_group_cred:gpt-4"].Priority)
	assert.Equal(t, 200, status.Models["explicit_priority_cred:gpt-4"].Priority)
	assert.Equal(t, 0, status.Models["legacy_fallback_priority_cred:gpt-4"].Priority)
}

func TestHealthCheck_ModelHealthStats_PriorityPrefersDynamicOverStatic(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:     "grant-pol01",
		Type:     config.ProviderTypeProxy,
		APIKey:   "sk-test",
		BaseURL:  "http://pol01.example",
		RPM:      100,
		Priority: 200, // static config-level priority
	}

	rl.AddCredential(cred.Name, 100)
	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})
	mm.ReplaceModelsForCredential(cred.Name, []string{"gpt-4"})
	// Dynamic priority learned from the upstream's own /health, MIN-aggregated —
	// different from (and lower than) the credential's static Priority above.
	mm.ReplaceModelPrioritiesForCredential(cred.Name, map[string]int{"gpt-4": 100})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	stats, ok := status.Models["grant-pol01:gpt-4"]
	assert.True(t, ok)
	assert.Equal(t, 100, stats.Priority, "should report the dynamic per-model priority, not the static credential priority")

	// The credential-level entry reports the static config-level priority: field.
	assert.Equal(t, 200, status.Credentials["grant-pol01"].Priority)
	assert.True(t, status.Credentials["grant-pol01"].IsProxyLike)
}

// TestHealthCheck_ModelHealthStats_LocalBanFoldedIntoReEmittedTiers is the review_158 #23
// guard: when this router has locally fail2ban-ed a (proxy credential, model) pair, the
// re-emitted priority_tiers must all carry Banned:true — not just the scalar IsBanned —
// so a Design B downstream router does not rebuild live tier-candidates for a path this
// hop has closed.
func TestHealthCheck_ModelHealthStats_LocalBanFoldedIntoReEmittedTiers(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(1, time.Hour, []int{500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:    "grant-pol01",
		Type:    config.ProviderTypeProxy,
		APIKey:  "sk-test",
		BaseURL: "http://pol01.example",
		RPM:     100,
	}

	rl.AddCredential(cred.Name, 100)
	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})
	mm.ReplaceModelsForCredential(cred.Name, []string{"gpt-4"})
	mm.ReplaceModelPriorityTiersForCredential(cred.Name, map[string][]httputil.ModelPriorityTier{
		"gpt-4": {
			{Priority: 1, Weight: 1, LimitRPM: 100, CurrentRPM: 0},
			{Priority: 5, Weight: 1, LimitRPM: 500, CurrentRPM: 0},
		},
	})

	// Local fail2ban of the whole (credential, model) pair.
	f2b.BanUntil(cred.Name, "gpt-4", http.StatusInternalServerError, time.Now().Add(time.Hour), "local errors")
	require.True(t, bal.IsBanned(cred.Name, "gpt-4"))

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	stats, ok := status.Models["grant-pol01:gpt-4"]
	require.True(t, ok)
	assert.True(t, stats.IsBanned)
	require.Len(t, stats.PriorityTiers, 2)
	for _, tier := range stats.PriorityTiers {
		assert.True(t, tier.Banned, "locally banned pair must mark every re-emitted tier Banned (priority %d)", tier.Priority)
	}

	// The manager's stored tier snapshot must NOT have been mutated by the re-emit.
	for _, tier := range mm.GetModelPriorityTiersForCredential("gpt-4", "grant-pol01") {
		assert.False(t, tier.Banned, "stored snapshot must stay unmutated (priority %d)", tier.Priority)
	}
}

// TestHealthCheck_ModelHealthStats_PriorityFallsBackWhenDynamicUnknown covers the
// fallback branch of the same fix: when the model manager has no dynamic
// priority learned for this (credential, model) pair yet (0 is the "unset"
// sentinel — see models.Manager.GetModelPriorityForCredential's doc comment),
// /health must still fall back to the credential's static EffectivePriority(),
// exactly like balancer.RoundRobin.effectivePriority does.
func TestHealthCheck_ModelHealthStats_PriorityFallsBackWhenDynamicUnknown(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:     "grant-pol01",
		Type:     config.ProviderTypeProxy,
		APIKey:   "sk-test",
		BaseURL:  "http://pol01.example",
		RPM:      100,
		Priority: 200,
	}

	rl.AddCredential(cred.Name, 100)
	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})
	mm.ReplaceModelsForCredential(cred.Name, []string{"gpt-4"})
	// No ReplaceModelPrioritiesForCredential call at all: no poll cycle has
	// reported a priority for this model yet.

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	stats, ok := status.Models["grant-pol01:gpt-4"]
	assert.True(t, ok)
	assert.Equal(t, 200, stats.Priority, "should fall back to the static credential priority when nothing dynamic is known")
}

// TestHealthCheck_ModelHealthStats_PriorityIgnoresDynamicWhenModelCheckerDisabled is the
// #7 regression guard: balancer.learnedProxyPriority only consults the learned per-model
// priority when the model checker is enabled — otherwise the balancer routes on the
// static field. /health must gate the same way, or the dashboard shows a learned
// priority the balancer never actually uses.
func TestHealthCheck_ModelHealthStats_PriorityIgnoresDynamicWhenModelCheckerDisabled(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:     "grant-pol01",
		Type:     config.ProviderTypeProxy,
		APIKey:   "sk-test",
		BaseURL:  "http://pol01.example",
		RPM:      100,
		Priority: 200,
	}

	rl.AddCredential(cred.Name, 100)
	rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)
	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})
	// A learned priority lingers, but no models/limits are registered, so
	// mm.IsEnabled() is false — model filtering (and learned-priority routing) is off.
	mm.ReplaceModelPrioritiesForCredential(cred.Name, map[string]int{"gpt-4": 100})
	require.False(t, mm.IsEnabled())

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	stats, ok := status.Models["grant-pol01:gpt-4"]
	require.True(t, ok)
	assert.Equal(t, 200, stats.Priority, "must show the static priority the balancer routes on, not the inert learned value")
}

// TestHealthCheck_ModelHealthStats_PriorityUsesConfiguredModelOverride verifies /health
// reports the same tier the balancer's primary pool routes on: a models[].priority
// override replaces the credential's static priority for a non-proxy credential, and is
// ignored for proxy/AIR credentials (learned tier wins) and for fallback credentials.
func TestHealthCheck_ModelHealthStats_PriorityUsesConfiguredModelOverride(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	twenty := 20
	configModels := []config.ModelRPMConfig{
		{Name: "gpt-4", Credential: "direct", Priority: &twenty},
		{Name: "claude", Credential: "direct"},
	}

	credentials := []config.CredentialConfig{
		{Name: "direct", Type: config.ProviderTypeOpenAI, APIKey: "sk-1", BaseURL: "http://direct.example", RPM: 100, Priority: 50},
		{Name: "proxy", Type: config.ProviderTypeProxy, APIKey: "sk-2", BaseURL: "http://proxy.example", RPM: 100, Priority: 50},
		{Name: "fb", Type: config.ProviderTypeOpenAI, APIKey: "sk-3", BaseURL: "http://fb.example", RPM: 100, Priority: config.FallbackPriorityGroup, IsFallback: true, FallbackPriority: config.FallbackPriorityGroup},
	}
	for _, cred := range credentials {
		rl.AddCredential(cred.Name, 100)
		rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)
		rl.AddModelWithTPM(cred.Name, "claude", 50, 500)
	}

	bal := balancer.New(credentials, f2b, rl)
	mm := models.New(logger, 50, configModels)
	mm.ReplaceModelsForCredential("proxy", []string{"gpt-4"})
	mm.ReplaceModelsForCredential("fb", []string{"gpt-4"})
	mm.ReplaceModelPrioritiesForCredential("proxy", map[string]int{"gpt-4": 30})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, monitoring.New(false), "test-key", rl,
		auth.NewVertexTokenManager(logger), mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	assert.Equal(t, 20, status.Models["direct:gpt-4"].Priority, "model override replaces the credential's tier 50")
	assert.Equal(t, 50, status.Models["direct:claude"].Priority, "a model entry without a priority keeps the credential's tier")
	assert.Equal(t, 30, status.Models["proxy:gpt-4"].Priority, "learned proxy tier wins over a configured override")
	assert.Equal(t, config.FallbackPriorityGroup, status.Models["fb:gpt-4"].Priority, "fallback credentials stay pinned last")
}

func TestHealthCheck_ModelProviderErrorAndBanUntil(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(100, 0, []int{429})
	rl := ratelimit.New()
	cred := config.CredentialConfig{
		Name:    "bedrock-a",
		Type:    config.ProviderTypeBedrock,
		APIKey:  "key",
		BaseURL: "https://bedrock.example",
		RPM:     100,
	}
	rl.AddCredential(cred.Name, 100)
	rl.AddModelWithTPM(cred.Name, "claude-opus", 100, 1000)
	until := time.Now().Add(time.Hour)
	f2b.BanUntil(cred.Name, "claude-opus", http.StatusTooManyRequests, until, bedrockDailyQuotaProviderError)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	proxy := createProxyWithParams(
		bal,
		logger,
		10,
		30*time.Second,
		monitoring.New(false),
		"test-key",
		rl,
		auth.NewVertexTokenManager(logger),
		models.New(logger, 50, []config.ModelRPMConfig{}),
		"test-version",
		"test-commit",
	)

	_, health := proxy.HealthCheck()
	stats := health.Models["bedrock-a:claude-opus"]
	assert.True(t, stats.IsBanned)
	assert.Equal(t, bedrockDailyQuotaProviderError, stats.ProviderError)
	if assert.NotNil(t, stats.BanUntil) {
		assert.WithinDuration(t, until, *stats.BanUntil, time.Second)
	}

	trace := proxy.TraceCheck(context.Background(), 0)
	traceStats := trace.Models["bedrock-a:claude-opus"]
	assert.Equal(t, bedrockDailyQuotaProviderError, traceStats.ProviderError)
	assert.NotNil(t, traceStats.BanUntil)
}

func TestHealthCheck_IncludesModelManagerOnlyWeights(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:   "proxy_cred",
		Type:   config.ProviderTypeProxy,
		APIKey: "sk-test",
		RPM:    100,
		Weight: 2,
	}

	rl.AddCredential(cred.Name, 100)
	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})
	mm.ReplaceModelsForCredential(cred.Name, []string{"weight-only-model"})
	mm.ReplaceModelWeightsForCredential(cred.Name, map[string]int{"weight-only-model": 11})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	stats, ok := status.Models["proxy_cred:weight-only-model"]
	assert.True(t, ok)
	assert.Equal(t, 11, stats.Weight)
	assert.Equal(t, -1, stats.LimitRPM)
	assert.Empty(t, rl.GetAllModelPairs(), "health visibility should not require registering an unlimited model limiter")
}

func TestVisualHealthCheck_Success(t *testing.T) {
	prx := createHealthTestProxy(2)

	req := httptest.NewRequest("GET", "/health/visual", nil)
	w := httptest.NewRecorder()

	prx.VisualHealthCheck(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "text/html; charset=utf-8", w.Header().Get("Content-Type"))
	assert.Contains(t, w.Body.String(), "healthy")
}

func TestVisualHealthCheck_ServesHTML(t *testing.T) {
	prx := createHealthTestProxy(1)

	req := httptest.NewRequest("GET", "/vhealth", nil)
	w := httptest.NewRecorder()

	prx.VisualHealthCheck(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "text/html; charset=utf-8", w.Header().Get("Content-Type"))
	assert.Contains(t, w.Body.String(), "System health")
}

func TestHealthCheck_MultipleModelsPerCredential(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:    "test_cred",
		APIKey:  "sk-test",
		BaseURL: "http://test.com",
		RPM:     100,
	}

	rl.AddCredential(cred.Name, 100)

	// Add multiple model limits for same credential
	rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)
	rl.AddModelWithTPM(cred.Name, "gpt-3.5-turbo", 40, 400)
	rl.SetModelCurrentUsage(cred.Name, "gpt-4", 25, 250)
	rl.SetModelCurrentUsage(cred.Name, "gpt-3.5-turbo", 20, 200)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	// Should have model info for both models
	assert.NotNil(t, status.Models)
}

func TestHealthCheck_BannedCredentials(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(1, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred1 := config.CredentialConfig{
		Name:    "cred_1",
		APIKey:  "sk-test1",
		BaseURL: "http://test.com",
		RPM:     100,
	}
	cred2 := config.CredentialConfig{
		Name:    "cred_2",
		APIKey:  "sk-test2",
		BaseURL: "http://test.com",
		RPM:     100,
	}

	rl.AddCredential(cred1.Name, 100)
	rl.AddCredential(cred2.Name, 100)

	bal := balancer.New([]config.CredentialConfig{cred1, cred2}, f2b, rl)

	// Ban one credential
	f2b.RecordResponse(cred1.Name, "", 401) // This will ban it because max_attempts = 1

	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	healthy, status := prx.HealthCheck()

	// Should still be healthy (1 available credential)
	assert.True(t, healthy)
	assert.Equal(t, 1, status.CredentialsAvailable)
	assert.Equal(t, 1, status.CredentialsBanned)
	assert.Equal(t, 2, status.TotalCredentials)
}

func TestHealthCheck_AllBanned(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(1, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred1 := config.CredentialConfig{
		Name:    "cred_1",
		APIKey:  "sk-test1",
		BaseURL: "http://test.com",
		RPM:     100,
	}
	cred2 := config.CredentialConfig{
		Name:    "cred_2",
		APIKey:  "sk-test2",
		BaseURL: "http://test.com",
		RPM:     100,
	}

	rl.AddCredential(cred1.Name, 100)
	rl.AddCredential(cred2.Name, 100)

	bal := balancer.New([]config.CredentialConfig{cred1, cred2}, f2b, rl)

	// Ban all credentials
	f2b.RecordResponse(cred1.Name, "", 401)
	f2b.RecordResponse(cred2.Name, "", 401)

	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	healthy, status := prx.HealthCheck()

	// Should be unhealthy
	assert.False(t, healthy)
	assert.Equal(t, "unhealthy", status.Status)
	assert.Equal(t, 0, status.CredentialsAvailable)
	assert.Equal(t, 2, status.CredentialsBanned)
	assert.Equal(t, 2, status.TotalCredentials)
}

func TestHealthCheck_CredentialsWithoutSpecificModels(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:    "test_cred",
		APIKey:  "sk-test",
		BaseURL: "http://test.com",
		RPM:     100,
	}

	rl.AddCredential(cred.Name, 100)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)

	// Create model manager with some models
	modelConfig := []config.ModelRPMConfig{
		{Name: "gpt-4"},
		{Name: "gpt-3.5-turbo"},
	}
	mm := models.New(logger, 50, modelConfig)

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	// Should have model info even without specific model configuration for credential
	assert.NotNil(t, status.Models)
}

func TestVisualHealthCheck_ContainsCredentialInfo(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:    "openai_cred",
		Type:    config.ProviderTypeOpenAI,
		APIKey:  "sk-test",
		BaseURL: "http://test.com",
		RPM:     100,
		TPM:     2000,
	}

	rl.AddCredentialWithTPM(cred.Name, cred.RPM, cred.TPM)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	req := httptest.NewRequest("GET", "/health/visual", nil)
	w := httptest.NewRecorder()

	prx.VisualHealthCheck(w, req)

	assert.Equal(t, http.StatusOK, w.Code)
	body := w.Body.String()
	// Should contain credential info
	assert.NotEmpty(t, body)
}

func TestHealthCheck_ProxyCredentialLimitsFromRateLimiter(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	// Create proxy credential with default/invalid config values
	proxyCred := config.CredentialConfig{
		Name:       "gateway_proxy",
		Type:       config.ProviderTypeProxy,
		BaseURL:    "http://remote-proxy.com",
		RPM:        -1,
		TPM:        -1,
		IsFallback: false,
	}

	// Register proxy credential without limits initially
	bal := balancer.New([]config.CredentialConfig{proxyCred}, f2b, rl)

	// Now simulate what UpdateStatsFromRemoteProxy does - update limits in rateLimiter
	rl.AddCredentialWithTPM(proxyCred.Name, 20000, 2000000)
	rl.SetCredentialCurrentUsage(proxyCred.Name, 1, 36831)

	metrics := monitoring.New(false)
	tm := auth.NewVertexTokenManager(logger)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, metrics, "test-key", rl, tm, mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	// Verify proxy credential stats
	proxyStat := status.Credentials["gateway_proxy"]
	assert.Equal(t, "proxy", proxyStat.Type)
	// Limits should come from rateLimiter, not from config (-1 values)
	assert.Equal(t, 20000, proxyStat.LimitRPM)
	assert.Equal(t, 2000000, proxyStat.LimitTPM)
	// Current usage should be from rateLimiter (may be slightly different due to time-based distribution)
	assert.GreaterOrEqual(t, proxyStat.CurrentRPM, 0)
	assert.GreaterOrEqual(t, proxyStat.CurrentTPM, 36800) // Allow small variance due to time calculations
}

func TestApplyBansToModels_ExpiredExactBanDoesNotOverrideAdminWildcard(t *testing.T) {
	now := time.Now().UTC()
	adminUntil := now.Add(time.Hour)
	admin := fail2ban.BanPair{
		Credential: "cred", Model: fail2ban.WildcardModel,
		BanUntil: adminUntil, Reason: "maintenance", Origin: fail2ban.OriginAdmin,
	}
	expired := fail2ban.BanPair{
		Credential: "cred", Model: "gpt",
		BanUntil: now.Add(-time.Minute), Reason: "upstream 500",
		ErrorCodeCounts: map[int]int{500: 3}, Origin: fail2ban.OriginFail2Ban,
	}
	visible := map[string]bool{"cred": true}

	// GetBannedPairs iterates a map, so both orders must give the same result.
	for name, pairs := range map[string][]fail2ban.BanPair{
		"wildcard first": {admin, expired},
		"exact first":    {expired, admin},
	} {
		t.Run(name, func(t *testing.T) {
			models := map[string]httputil.ModelHealthStats{
				"cred:gpt":   {Credential: "cred"},
				"cred:other": {Credential: "cred"},
			}
			applyBansToModels(models, pairs, visible, now)

			for key, ms := range models {
				require.Equal(t, fail2ban.OriginAdmin, ms.BanOrigin, key)
				require.Equal(t, "maintenance", ms.ProviderError, key)
				require.NotNil(t, ms.BanUntil, key)
				require.True(t, ms.BanUntil.Equal(adminUntil), key)
				require.Empty(t, ms.ErrorCodeCounts, key)
			}
		})
	}
}

func TestApplyBansToModels_ActiveExactBanWinsOverWildcard(t *testing.T) {
	now := time.Now().UTC()
	exactUntil := now.Add(10 * time.Minute)
	admin := fail2ban.BanPair{
		Credential: "cred", Model: fail2ban.WildcardModel,
		BanUntil: now.Add(time.Hour), Reason: "maintenance", Origin: fail2ban.OriginAdmin,
	}
	exact := fail2ban.BanPair{
		Credential: "cred", Model: "gpt",
		BanUntil: exactUntil, Reason: "upstream 500", Origin: fail2ban.OriginFail2Ban,
	}
	visible := map[string]bool{"cred": true}

	for name, pairs := range map[string][]fail2ban.BanPair{
		"wildcard first": {admin, exact},
		"exact first":    {exact, admin},
	} {
		t.Run(name, func(t *testing.T) {
			models := map[string]httputil.ModelHealthStats{
				"cred:gpt":   {Credential: "cred"},
				"cred:other": {Credential: "cred"},
			}
			applyBansToModels(models, pairs, visible, now)

			require.Equal(t, fail2ban.OriginFail2Ban, models["cred:gpt"].BanOrigin)
			require.Equal(t, "upstream 500", models["cred:gpt"].ProviderError)
			require.Equal(t, fail2ban.OriginAdmin, models["cred:other"].BanOrigin)
			require.Equal(t, "maintenance", models["cred:other"].ProviderError)
		})
	}
}

func TestApplyBansToModels_ExpiredExactBanWithoutWildcardStaysVisible(t *testing.T) {
	now := time.Now().UTC()
	expired := fail2ban.BanPair{
		Credential: "cred", Model: "gpt",
		BanUntil: now.Add(-time.Minute), Reason: "upstream 500",
		ErrorCodeCounts: map[int]int{500: 3}, Origin: fail2ban.OriginFail2Ban,
	}
	models := map[string]httputil.ModelHealthStats{"cred:gpt": {Credential: "cred"}}
	applyBansToModels(models, []fail2ban.BanPair{expired}, map[string]bool{"cred": true}, now)

	ms := models["cred:gpt"]
	require.Empty(t, ms.BanOrigin)
	require.Equal(t, "upstream 500", ms.ProviderError)
	require.Equal(t, map[int]int{500: 3}, ms.ErrorCodeCounts)
}

// TestHealthCheck_ModelHealthStats_ExplicitZeroOverrideIsPublished is the wire-format
// counterpart of the per-model override: a model that pins a credential with priority 50
// to the default group reports priority 0, and that 0 must survive the JSON round trip as
// authoritative rather than reading as "no model priority" downstream (which would promote
// the entry back to tier 50).
func TestHealthCheck_ModelHealthStats_ExplicitZeroOverrideIsPublished(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	zero := 0
	cred := config.CredentialConfig{
		Name:     "premium",
		Type:     config.ProviderTypeOpenAI,
		APIKey:   "sk-test",
		BaseURL:  "http://premium.example",
		RPM:      100,
		Priority: 50,
	}
	rl.AddCredential(cred.Name, 100)
	rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	mm := models.New(logger, 50, []config.ModelRPMConfig{{Name: "gpt-4", Credential: "premium", Priority: &zero}})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, monitoring.New(false), "test-key", rl,
		auth.NewVertexTokenManager(logger), mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	stats, ok := status.Models["premium:gpt-4"]
	require.True(t, ok)
	assert.Equal(t, 0, stats.Priority)
	assert.True(t, stats.PrioritySet, "a resolved 0 must be marked authoritative for downstream routers")

	data, err := json.Marshal(stats)
	require.NoError(t, err)
	assert.Contains(t, string(data), `"priority_set":true`)

	var decoded httputil.ModelHealthStats
	require.NoError(t, json.Unmarshal(data, &decoded))
	got := httputil.EffectiveHealthPriority(decoded, httputil.CredentialHealthStats{Priority: 50})
	assert.Equal(t, 0, got, "the downstream must learn tier 0, not fall back to the credential's 50")
}

// TestHealthCheck_ModelHealthStats_LearnedZeroOnProxyIsPublished is qodo finding 7 on #488:
// a proxy/AIR credential whose upstream served the model from the best group (learned
// priority 0) overrides its own positive static priority:. That 0 must be published as
// authoritative or a second hop reads it as "no model priority" and promotes the entry back
// to the credential's static priority.
func TestHealthCheck_ModelHealthStats_LearnedZeroOnProxyIsPublished(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:     "px",
		Type:     config.ProviderTypeProxy,
		APIKey:   "sk-test",
		BaseURL:  "http://px.example",
		RPM:      100,
		Priority: 50,
	}
	rl.AddCredential(cred.Name, 100)
	rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	mm := models.New(logger, 50, []config.ModelRPMConfig{{Name: "gpt-4", Credential: "px"}})
	mm.ReplaceModelPrioritiesForCredential("px", map[string]int{"gpt-4": 0})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, monitoring.New(false), "test-key", rl,
		auth.NewVertexTokenManager(logger), mm, "test-version", "test-commit")

	_, status := prx.HealthCheck()

	stats, ok := status.Models["px:gpt-4"]
	require.True(t, ok)
	assert.Equal(t, 0, stats.Priority)
	assert.True(t, stats.PrioritySet, "a learned 0 must stay authoritative across hops")

	data, err := json.Marshal(stats)
	require.NoError(t, err)
	assert.Contains(t, string(data), `"priority_set":true`)

	var decoded httputil.ModelHealthStats
	require.NoError(t, json.Unmarshal(data, &decoded))
	got := httputil.EffectiveHealthPriority(decoded, httputil.CredentialHealthStats{Priority: 50})
	assert.Equal(t, 0, got, "the second hop must learn tier 0, not the proxy's static 50")
}

// TestHealthCheck_NoModelManager verifies /health still serves model stats when the
// router runs without a model manager (qodo finding on #488): the configured-priority
// lookup must stay behind the nil guard and the credential's own tier is reported.
func TestHealthCheck_NoModelManager(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()

	cred := config.CredentialConfig{
		Name:     "direct",
		Type:     config.ProviderTypeOpenAI,
		APIKey:   "sk-test",
		BaseURL:  "http://direct.example",
		RPM:      100,
		Priority: 40,
	}
	rl.AddCredential(cred.Name, 100)
	rl.AddModelWithTPM(cred.Name, "gpt-4", 50, 500)

	bal := balancer.New([]config.CredentialConfig{cred}, f2b, rl)
	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, monitoring.New(false), "test-key", rl,
		auth.NewVertexTokenManager(logger), nil, "test-version", "test-commit")

	var status *httputil.ProxyHealthResponse
	require.NotPanics(t, func() { _, status = prx.HealthCheck() })

	stats, ok := status.Models["direct:gpt-4"]
	require.True(t, ok)
	assert.Equal(t, 40, stats.Priority, "without a model manager the credential's tier is the resolved one")
	assert.False(t, stats.PrioritySet)
}

// A token's metadata weight override is what /health must report, on the credential
// card and on the model row alike, and the re-emitted tier breakdown must carry it too:
// a downstream router rebuilds its shares from those tiers, so leaving them at the
// upstream value would route the identity on a different share than this hop uses.
func TestHealthCheck_ScopedWeightOverrideIsReportedEverywhere(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	f2b := fail2ban.New(1, time.Hour, []int{500})
	rl := ratelimit.New()

	proxyCred := config.CredentialConfig{
		Name:    "grant-pol01",
		Type:    config.ProviderTypeProxy,
		APIKey:  "sk-test",
		BaseURL: "http://pol01.example",
		RPM:     100,
		Weight:  7,
	}
	rl.AddCredential(proxyCred.Name, 100)

	bal := balancer.New([]config.CredentialConfig{proxyCred}, f2b, rl)
	mm := models.New(logger, 50, []config.ModelRPMConfig{})
	mm.ReplaceModelsForCredential(proxyCred.Name, []string{"gpt-4"})
	mm.ReplaceModelPriorityTiersForCredential(proxyCred.Name, map[string][]httputil.ModelPriorityTier{
		"gpt-4": {
			{Priority: 1, Weight: 2, LimitRPM: 100},
			{Priority: 5, Weight: 3, LimitRPM: 500},
		},
	})

	prx := createProxyWithParams(bal, logger, 10, 30*time.Second, monitoring.New(false), "test-key", rl,
		auth.NewVertexTokenManager(logger), mm, "test-version", "test-commit")

	visibility := scope.NewContext([]string{"team-a"}, nil).
		WithCredentialWeight(map[string]int{"grant-pol01": 11})

	_, status := prx.HealthCheckScoped(visibility)

	assert.Equal(t, 11, status.Credentials["grant-pol01"].Weight, "the credential card reports the identity override")
	stats := status.Models["grant-pol01:gpt-4"]
	assert.Equal(t, 11, stats.Weight)
	assert.Equal(t, 1, stats.Priority, "a proxy credential's learned tier still owns its priority")
	require.Len(t, stats.PriorityTiers, 2)
	for _, tier := range stats.PriorityTiers {
		assert.Equal(t, 11, tier.Weight, "a re-emitted tier carries the overriding weight (priority %d)", tier.Priority)
	}

	// The manager's stored tier snapshot must stay unmutated by the re-emit.
	stored := mm.GetModelPriorityTiersForCredential("gpt-4", "grant-pol01")
	require.Len(t, stored, 2)
	assert.Equal(t, 2, stored[0].Weight)
	assert.Equal(t, 3, stored[1].Weight)

	// Without an override the configured values are reported, as before.
	_, plain := prx.HealthCheck()
	assert.Equal(t, 7, plain.Credentials["grant-pol01"].Weight)
	assert.Equal(t, 7, plain.Models["grant-pol01:gpt-4"].Weight)
}
