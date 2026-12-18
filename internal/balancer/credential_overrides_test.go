package balancer

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/fail2ban"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func overrideBalancer(t *testing.T, credentials ...config.CredentialConfig) *RoundRobin {
	t.Helper()
	f2b := fail2ban.New(3, 0, []int{401, 403, 500})
	rl := ratelimit.New()
	return New(credentials, f2b, rl)
}

func TestCredentialPriorityOverride_OrdersPrimaryCascade(t *testing.T) {
	bal := overrideBalancer(t,
		config.CredentialConfig{Name: "cheap", Type: config.ProviderTypeOpenAI, APIKey: "k1", BaseURL: "http://a", RPM: -1},
		config.CredentialConfig{Name: "premium", Type: config.ProviderTypeOpenAI, APIKey: "k2", BaseURL: "http://b", RPM: -1},
	)

	// Without overrides both share group 0 and alternate.
	first, err := bal.NextForModelScoped("", scope.PublicContext())
	require.NoError(t, err)
	second, err := bal.NextForModelScoped("", scope.PublicContext())
	require.NoError(t, err)
	assert.NotEqual(t, first.Name, second.Name, "equal priority alternates")

	// The identity's priority override gives "premium" a lower group (1) than
	// the default group 0? 0 is tried first, so put "cheap" into group 1: the
	// default group (premium at 0) is tried first.
	cheapLate := scope.PublicContext().WithCredentialPriority(map[string]int{"cheap": 1})
	for range 5 {
		cred, err := bal.NextForModelScoped("", cheapLate)
		require.NoError(t, err)
		assert.Equal(t, "premium", cred.Name, "the identity's override puts cheap into a later group")
	}

	// Conversely, giving "cheap" the default group (0) and "premium" group 1
	// (with cheap's own static priority 5) flips the cascade for that identity.
	bal2 := overrideBalancer(t,
		config.CredentialConfig{Name: "cheap", Type: config.ProviderTypeOpenAI, APIKey: "k1", BaseURL: "http://a", RPM: -1, Priority: 5},
		config.CredentialConfig{Name: "premium", Type: config.ProviderTypeOpenAI, APIKey: "k2", BaseURL: "http://b", RPM: -1},
	)
	// Without overrides: premium (0) wins over cheap (5).
	cred, err := bal2.NextForModelScoped("", scope.PublicContext())
	require.NoError(t, err)
	assert.Equal(t, "premium", cred.Name)
	// The identity's override puts cheap at 0 and premium at 2: cheap wins.
	override := scope.PublicContext().WithCredentialPriority(map[string]int{"cheap": 0, "premium": 2})
	cred, err = bal2.NextForModelScoped("", override)
	require.NoError(t, err)
	assert.Equal(t, "cheap", cred.Name)
}

func TestCredentialWeightOverride_ChangesShare(t *testing.T) {
	bal := overrideBalancer(t,
		config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI, APIKey: "k1", BaseURL: "http://a", RPM: -1},
		config.CredentialConfig{Name: "b", Type: config.ProviderTypeOpenAI, APIKey: "k2", BaseURL: "http://b", RPM: -1},
	)

	heavyA := scope.PublicContext().WithCredentialWeight(map[string]int{"a": 3})
	counts := map[string]int{}
	for range 40 {
		cred, err := bal.NextForModelScoped("", heavyA)
		require.NoError(t, err)
		counts[cred.Name]++
	}
	assert.Equal(t, 30, counts["a"], "weight 3 of 4")
	assert.Equal(t, 10, counts["b"])

	// Another identity without the override still alternates evenly (a separate
	// rotation cycle, not the overridden one).
	even := map[string]int{}
	for range 40 {
		cred, err := bal.NextForModelScoped("", scope.PublicContext())
		require.NoError(t, err)
		even[cred.Name]++
	}
	assert.Equal(t, 20, even["a"])
	assert.Equal(t, 20, even["b"])
}

func TestCredentialOverrides_DoNotNarrowVisibility(t *testing.T) {
	bal := overrideBalancer(t,
		config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI, APIKey: "k1", BaseURL: "http://a", RPM: -1},
	)
	override := scope.PublicContext().WithCredentialPriority(map[string]int{"missing": 1}).WithCredentialWeight(map[string]int{"missing": 2})
	cred, err := bal.NextForModelScoped("", override)
	require.NoError(t, err)
	assert.Equal(t, "a", cred.Name, "an override naming another credential changes nothing and hides nothing")
}

func TestCredentialPriorityOverride_IgnoredForFallbackAndProxy(t *testing.T) {
	fallback := config.CredentialConfig{Name: "fallback", Type: config.ProviderTypeOpenAI, APIKey: "k1", BaseURL: "http://f", RPM: -1, IsFallback: true}
	bal := overrideBalancer(t, fallback)
	override := scope.PublicContext().WithCredentialPriority(map[string]int{"fallback": 0})
	cred, err := bal.NextFallbackForModelScoped("", override)
	require.NoError(t, err)
	assert.Equal(t, fallback.Name, cred.Name)
	assert.False(t, bal.IsTopPriorityForModel("fallback", "", nil, override), "fallback stays out of the primary cascade")
}
