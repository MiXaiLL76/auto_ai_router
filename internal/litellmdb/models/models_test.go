package models

import (
	"errors"
	"log/slog"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// ==================== TokenInfo Clone Tests ====================

func TestTokenInfo_Clone_DeepCopiesTeamAndOrganizationMetadata(t *testing.T) {
	original := &TokenInfo{
		TeamMetadata:         map[string]interface{}{"air_scopes": []interface{}{"team-scope"}},
		OrganizationMetadata: map[string]interface{}{"air_scopes": []interface{}{"org-scope"}},
	}

	clone := original.Clone()
	require.NotNil(t, clone)
	assert.Equal(t, original.TeamMetadata, clone.TeamMetadata)
	assert.Equal(t, original.OrganizationMetadata, clone.OrganizationMetadata)

	// Mutating the clone's maps must not affect the original.
	clone.TeamMetadata["air_scopes"] = []interface{}{"mutated"}
	clone.OrganizationMetadata["air_scopes"] = []interface{}{"mutated"}
	assert.Equal(t, []interface{}{"team-scope"}, original.TeamMetadata["air_scopes"])
	assert.Equal(t, []interface{}{"org-scope"}, original.OrganizationMetadata["air_scopes"])
}

func TestTokenInfo_Clone_NilTeamAndOrganizationMetadata(t *testing.T) {
	clone := (&TokenInfo{}).Clone()
	require.NotNil(t, clone)
	assert.Nil(t, clone.TeamMetadata)
	assert.Nil(t, clone.OrganizationMetadata)
}

// ==================== DefaultConfig Tests ====================

func TestDefaultConfig(t *testing.T) {
	cfg := DefaultConfig()

	assert.NotNil(t, cfg)
	assert.Equal(t, int32(10), cfg.MaxConns)
	assert.Equal(t, int32(2), cfg.MinConns)
	assert.Equal(t, 10*time.Second, cfg.HealthCheckInterval)
	assert.Equal(t, 5*time.Second, cfg.ConnectTimeout)
	assert.Equal(t, 5*time.Second, cfg.AuthCacheTTL)
	assert.Equal(t, 10000, cfg.AuthCacheSize)
	assert.Equal(t, 10000, cfg.LogQueueSize)
	assert.Equal(t, 100, cfg.LogBatchSize)
	assert.Equal(t, 5*time.Second, cfg.LogFlushInterval)
	assert.True(t, cfg.TeamSpendUpdatesUserSpend())
}

// ==================== Config.ApplyDefaults Tests ====================

func TestConfig_ApplyDefaults_AllZero(t *testing.T) {
	cfg := &Config{}
	cfg.ApplyDefaults()

	defaults := DefaultConfig()
	assert.Equal(t, defaults.MaxConns, cfg.MaxConns)
	assert.Equal(t, defaults.MinConns, cfg.MinConns)
	assert.Equal(t, defaults.HealthCheckInterval, cfg.HealthCheckInterval)
	assert.Equal(t, defaults.ConnectTimeout, cfg.ConnectTimeout)
	assert.Equal(t, defaults.AuthCacheTTL, cfg.AuthCacheTTL)
	assert.Equal(t, defaults.AuthCacheSize, cfg.AuthCacheSize)
	assert.Equal(t, defaults.LogQueueSize, cfg.LogQueueSize)
	assert.Equal(t, defaults.LogBatchSize, cfg.LogBatchSize)
	assert.Equal(t, defaults.LogFlushInterval, cfg.LogFlushInterval)
	assert.True(t, cfg.TeamSpendUpdatesUserSpend())
	assert.NotNil(t, cfg.Logger)
}

func TestConfig_ApplyDefaults_PreservesDisabledTeamSpendProjection(t *testing.T) {
	disabled := false
	cfg := &Config{IncludeTeamSpendInUserSpend: &disabled}

	cfg.ApplyDefaults()

	assert.False(t, cfg.TeamSpendUpdatesUserSpend())
}

func TestConfig_NilDefaultsTeamSpendProjectionToEnabled(t *testing.T) {
	var cfg *Config
	assert.True(t, cfg.TeamSpendUpdatesUserSpend())
}

func TestConfig_ApplyDefaults_KeepNonZero(t *testing.T) {
	cfg := &Config{
		MaxConns:            20,
		AuthCacheSize:       5000,
		LogQueueSize:        50000,
		HealthCheckInterval: 30 * time.Second,
	}
	cfg.ApplyDefaults()

	assert.Equal(t, int32(20), cfg.MaxConns)
	assert.Equal(t, 5000, cfg.AuthCacheSize)
	assert.Equal(t, 50000, cfg.LogQueueSize)
	assert.Equal(t, 30*time.Second, cfg.HealthCheckInterval)
}

func TestConfig_ApplyDefaults_MinConnsGreaterThanMax(t *testing.T) {
	cfg := &Config{
		MaxConns: 5,
		MinConns: 10,
	}
	cfg.ApplyDefaults()

	// MinConns should be capped to MaxConns
	assert.Equal(t, cfg.MaxConns, cfg.MinConns)
	assert.Equal(t, int32(5), cfg.MinConns)
}

func TestConfig_ApplyDefaults_CustomLogger(t *testing.T) {
	customLogger := slog.New(slog.NewTextHandler(nil, nil))
	cfg := &Config{
		Logger: customLogger,
	}
	cfg.ApplyDefaults()

	assert.Equal(t, customLogger, cfg.Logger)
}

func TestConfig_ApplyDefaults_NilLogger(t *testing.T) {
	cfg := &Config{}
	cfg.ApplyDefaults()

	assert.NotNil(t, cfg.Logger)
}

// ==================== Config.Validate Tests ====================

func TestConfig_Validate_Success(t *testing.T) {
	cfg := &Config{
		DatabaseURL: "postgresql://localhost/test",
	}

	err := cfg.Validate()
	assert.NoError(t, err)
}

func TestConfig_Validate_EmptyDatabaseURL(t *testing.T) {
	cfg := &Config{
		DatabaseURL: "",
	}

	err := cfg.Validate()
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "database_url")
}

// ==================== TokenInfo Tests ====================

func TestTokenInfo_IsExpired_NilExpires(t *testing.T) {
	token := &TokenInfo{
		Expires: nil,
	}

	assert.False(t, token.IsExpired())
}

func TestTokenInfo_IsExpired_FutureExpires(t *testing.T) {
	future := time.Now().Add(time.Hour)
	token := &TokenInfo{
		Expires: &future,
	}

	assert.False(t, token.IsExpired())
}

func TestTokenInfo_IsExpired_PastExpires(t *testing.T) {
	past := time.Now().Add(-time.Hour)
	token := &TokenInfo{
		Expires: &past,
	}

	assert.True(t, token.IsExpired())
}

func TestTokenInfo_IsBudgetExceeded_NilMaxBudget(t *testing.T) {
	token := &TokenInfo{
		Spend:     1000,
		MaxBudget: nil,
	}

	assert.False(t, token.IsBudgetExceeded())
}

func TestTokenInfo_IsBudgetExceeded_SpendLessThanMax(t *testing.T) {
	maxBudget := 100.0
	token := &TokenInfo{
		Spend:     50,
		MaxBudget: &maxBudget,
	}

	assert.False(t, token.IsBudgetExceeded())
}

func TestTokenInfo_IsBudgetExceeded_SpendEqualToMax(t *testing.T) {
	maxBudget := 100.0
	token := &TokenInfo{
		Spend:     100,
		MaxBudget: &maxBudget,
	}

	assert.True(t, token.IsBudgetExceeded())
}

// A max_budget of 0 must allow no spend at all; unlimited is a nil MaxBudget.
func TestTokenInfo_IsBudgetExceeded_ZeroBudget(t *testing.T) {
	maxBudget := 0.0
	token := &TokenInfo{
		Spend:     0,
		MaxBudget: &maxBudget,
	}

	assert.True(t, token.IsBudgetExceeded())
}

func TestTokenInfo_IsBudgetExceeded_SpendGreaterThanMax(t *testing.T) {
	maxBudget := 100.0
	token := &TokenInfo{
		Spend:     150,
		MaxBudget: &maxBudget,
	}

	assert.True(t, token.IsBudgetExceeded())
}

func TestTokenInfo_IsModelAllowed_EmptyModelsList(t *testing.T) {
	token := &TokenInfo{
		Models: nil,
	}

	assert.True(t, token.IsModelAllowed("gpt-4"))
	assert.True(t, token.IsModelAllowed("claude-3"))
}

func TestTokenInfo_IsModelAllowed_ModelInList(t *testing.T) {
	token := &TokenInfo{
		Models: []string{"gpt-4", "gpt-3.5-turbo"},
	}

	assert.True(t, token.IsModelAllowed("gpt-4"))
}

func TestTokenInfo_IsModelAllowed_ModelNotInList(t *testing.T) {
	token := &TokenInfo{
		Models: []string{"gpt-4", "gpt-3.5-turbo"},
	}

	assert.False(t, token.IsModelAllowed("claude-3"))
}

func TestTokenInfo_IsModelAllowed_RegexPattern(t *testing.T) {
	token := &TokenInfo{
		Models: []string{`anthropic/.*`, `.*claude-haiku.*`},
	}

	assert.True(t, token.IsModelAllowed("anthropic/claude-haiku-4.5"))
	assert.True(t, token.IsModelAllowed("claude-haiku-4-5-20251001"))
	assert.False(t, token.IsModelAllowed("gpt-4o"))
	assert.False(t, token.IsModelAllowed("anthropic"), "the anchored pattern must cover the full name")
}

func TestTokenInfo_IsModelAllowed_LiteralEntriesKeepExactSemantics(t *testing.T) {
	token := &TokenInfo{
		Models: []string{"gpt-4"},
	}

	assert.True(t, token.IsModelAllowed("gpt-4"))
	assert.False(t, token.IsModelAllowed("gpt-4o"), "a literal entry must not widen into a prefix match")
}

func TestTokenInfo_IsModelAllowed_InvalidRegexTreatedAsNoMatch(t *testing.T) {
	token := &TokenInfo{
		Models: []string{"gpt-4("},
	}

	// The entry still matches its own literal spelling via the exact comparison,
	// but the broken pattern must not crash or match anything else.
	assert.True(t, token.IsModelAllowed("gpt-4("))
	assert.False(t, token.IsModelAllowed("gpt-4"))
	assert.False(t, token.IsModelAllowed("gpt-4(x"))
}

func TestTokenInfo_IsModelAllowed_WildcardStillMatchesEverything(t *testing.T) {
	token := &TokenInfo{
		Models: []string{"*"},
	}

	assert.True(t, token.IsModelAllowed("gpt-4o"))
	assert.True(t, token.IsModelAllowed("anthropic/claude-haiku-4.5"))
}

func TestTokenInfo_IsModelAllowed_IntersectsApplicableHierarchy(t *testing.T) {
	token := &TokenInfo{
		Models:     []string{"openai/gpt-4o-mini", "gpt-4o-mini"},
		UserID:     "user-alt",
		TeamID:     "team-alt",
		TeamModels: []string{"openai/gpt-4o-mini"},
	}

	assert.True(t, token.IsModelAllowed("openai/gpt-4o-mini"))
	assert.False(t, token.IsModelAllowed("gpt-4o-mini"), "a child key cannot widen its parent scopes")
}

func TestTokenInfo_IsModelAllowed_EmptyParentScopeIsUnrestricted(t *testing.T) {
	token := &TokenInfo{
		Models:     []string{"public/chat"},
		TeamID:     "team",
		TeamModels: nil,
	}

	assert.True(t, token.IsModelAllowed("public/chat"))
}

func TestTokenInfo_IsModelAllowed_AllTeamModelsInheritsTeamScope(t *testing.T) {
	token := &TokenInfo{
		Models:     []string{AllTeamModels},
		TeamID:     "team",
		TeamModels: []string{"public/chat"},
	}

	assert.True(t, token.IsModelAllowed("public/chat"))
	assert.False(t, token.IsModelAllowed("public/embed"))

	orphan := &TokenInfo{Models: []string{AllTeamModels}}
	assert.True(t, orphan.IsModelAllowed("public/chat"))
	assert.False(t, orphan.IsModelAllowedByPolicy(
		"public/chat",
		nil,
		ModelAccessPolicy{StrictAllTeamModelsACL: true},
	))
}

// A token whose team_id references a deleted LiteLLM_TeamTable row gets an
// empty team scope from the LEFT JOIN. That scope must deny, not degrade to
// unrestricted — otherwise all-team-models keys would silently gain access
// to every model.
func TestTokenInfo_IsModelAllowed_DanglingTeamFailsClosed(t *testing.T) {
	token := &TokenInfo{
		Models:       []string{AllTeamModels},
		TeamID:       "deleted-team",
		TeamModels:   nil, // LEFT JOIN found no team row
		TeamDangling: true,
	}

	assert.False(t, token.IsModelAllowed("public/chat"))
	assert.False(t, token.IsModelAllowed("any-model"))

	explicit := &TokenInfo{
		Models:       []string{"public/chat"},
		TeamID:       "deleted-team",
		TeamDangling: true,
	}
	assert.False(t, explicit.IsModelAllowed("public/chat"),
		"even a key-allowed model must be denied while the team scope is unresolvable")
}

func TestTokenInfo_IsModelAllowed_ResolvedEmptyTeamScopeStaysUnrestricted(t *testing.T) {
	token := &TokenInfo{
		Models:     []string{"public/chat"},
		TeamID:     "team",
		TeamModels: nil,
	}

	assert.True(t, token.IsModelAllowed("public/chat"))
}

// ==================== Cost Margin Tests ====================

func TestParseCostMarginConfig(t *testing.T) {
	cfg, err := ParseCostMarginConfig([]byte(`{"global": 0.05, "anthropic": {"percentage": 0.08, "fixed_amount": 0.001}}`))
	require.NoError(t, err)
	assert.Equal(t, CostMarginConfig{
		"global":    {Percentage: 0.05},
		"anthropic": {Percentage: 0.08, FixedAmount: 0.001},
	}, cfg)

	cfg, err = ParseCostMarginConfig(nil)
	assert.NoError(t, err)
	assert.Nil(t, cfg)
}

func TestParseCostMarginConfig_IgnoresInvalidEntries(t *testing.T) {
	cfg, err := ParseCostMarginConfig([]byte(`{"openai": -0.1, "gemini": "10%", "global": 0.05}`))
	assert.Error(t, err)
	assert.Equal(t, CostMarginConfig{"global": {Percentage: 0.05}}, cfg)

	_, err = ParseCostMarginConfig([]byte(`[0.1]`))
	assert.Error(t, err)
}

func TestParseModelCostMarginConfig(t *testing.T) {
	cfg, err := ParseModelCostMarginConfig([]byte(`{
		" OpenAI/GPT-4o ": 0.05,
		"Anthropic/shared": 0.1,
		"OpenAI/shared": 0.15,
		"global": 0.3,
		"unconfigured": null,
		"duplicate": 0.1,
		"Duplicate": 0.2,
		"free": 0
	}`))
	require.Error(t, err)
	token := &TokenInfo{CostMarginLayers: []CostMarginLayer{{
		Models: cfg, Providers: CostMarginConfig{"global": {Percentage: 0.2}},
	}}}
	for model, want := range map[string]float64{
		"gpt-4o": 0.05, " OPENAI/GPT-4o ": 0.05, "vendor/gpt-4o": 0.05,
		"openai/shared": 0.15, "anthropic/shared": 0.1, "shared": 0.2,
		"global": 0.2, "unconfigured": 0.2, "duplicate": 0.2, "free": 0,
	} {
		got, ok := token.CostMargin("openai", model)
		assert.True(t, ok, model)
		assert.Equal(t, want, got.Percentage, model)
	}

	legacy, err := ParseCostMarginConfig([]byte(`{"global": null, "OpenAI": 0.1}`))
	require.NoError(t, err)
	assert.Equal(t, CostMarginConfig{"global": {}, "OpenAI": {Percentage: 0.1}}, legacy)
}

func TestTokenInfo_CostMargin(t *testing.T) {
	token := &TokenInfo{CostMarginLayers: []CostMarginLayer{
		{Providers: CostMarginConfig{"anthropic": {FixedAmount: 0.001}}},                         // key
		{Providers: CostMarginConfig{"openai": {Percentage: 0.2}}},                               // team
		{Providers: CostMarginConfig{"global": {Percentage: 0.05}, "openai": {Percentage: 0.1}}}, // organization
	}}

	tests := []struct {
		name     string
		provider string
		want     CostMargin
	}{
		{"key provider", "anthropic", CostMargin{FixedAmount: 0.001}},
		{"team beats organization provider", "openai", CostMargin{Percentage: 0.2}},
		{"falls through to organization global", "gemini", CostMargin{Percentage: 0.05}},
		{"unknown provider uses global", "", CostMargin{Percentage: 0.05}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := token.CostMargin(tt.provider)
			assert.True(t, ok)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestTokenInfo_CostMargin_Model(t *testing.T) {
	token := &TokenInfo{CostMarginLayers: []CostMarginLayer{
		{Providers: CostMarginConfig{"anthropic": {Percentage: 0.3}}}, // key
		{ // team
			Providers: CostMarginConfig{"global": {Percentage: 0.2}, "openai": {Percentage: 0.25}},
			Models:    CostMarginConfig{"m1": {Percentage: 0.05}, "alias": {Percentage: 0.1}},
		},
	}}

	tests := []struct {
		name     string
		provider string
		models   []string
		want     CostMargin
	}{
		{"model beats provider and global of its layer", "openai", []string{"m1"}, CostMargin{Percentage: 0.05}},
		{"names are tried in order", "openai", []string{"alias", "m1"}, CostMargin{Percentage: 0.1}},
		{"a later name still matches", "openai", []string{"other", "m1"}, CostMargin{Percentage: 0.05}},
		{"no model entry uses the layer's provider", "openai", []string{"", "m2"}, CostMargin{Percentage: 0.25}},
		{"no model entry or provider uses the layer's global", "", []string{"m2"}, CostMargin{Percentage: 0.2}},
		{"earlier layer provider beats later layer model", "anthropic", []string{"m1"}, CostMargin{Percentage: 0.3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := token.CostMargin(tt.provider, tt.models...)
			assert.True(t, ok)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestTokenInfo_CostMargin_GlobalZeroOverrides(t *testing.T) {
	token := &TokenInfo{CostMarginLayers: []CostMarginLayer{
		{Providers: CostMarginConfig{"global": {}}},
		{Providers: CostMarginConfig{"openai": {Percentage: 0.2}}},
	}}

	got, ok := token.CostMargin("openai")
	assert.True(t, ok)
	assert.Equal(t, CostMargin{}, got)
}

func TestTokenInfo_CostMargin_None(t *testing.T) {
	_, ok := (&TokenInfo{}).CostMargin("openai")
	assert.False(t, ok)

	var token *TokenInfo
	_, ok = token.CostMargin("openai")
	assert.False(t, ok)
}

// ==================== Budget Check Helper Tests ====================

func TestTokenInfo_checkUserBudget_PersonalKey(t *testing.T) {
	userBudget := 100.0
	userSpend := 150.0
	token := &TokenInfo{
		UserID:        "user1",
		TeamID:        "",
		UserMaxBudget: &userBudget,
		UserSpend:     &userSpend,
	}

	assert.True(t, token.checkUserBudget())
}

func TestTokenInfo_checkUserBudget_NotPersonalKey(t *testing.T) {
	userBudget := 100.0
	userSpend := 150.0
	token := &TokenInfo{
		UserID:        "user1",
		TeamID:        "team1",
		UserMaxBudget: &userBudget,
		UserSpend:     &userSpend,
	}

	assert.False(t, token.checkUserBudget())
}

func TestTokenInfo_checkUserBudget_NilBudget(t *testing.T) {
	token := &TokenInfo{
		UserID:        "user1",
		TeamID:        "",
		UserMaxBudget: nil,
		UserSpend:     nil,
	}

	assert.False(t, token.checkUserBudget())
}

func TestTokenInfo_checkUserBudget_ZeroBudget(t *testing.T) {
	userBudget := 0.0
	userSpend := 0.0
	token := &TokenInfo{
		UserID:        "user1",
		TeamID:        "",
		UserMaxBudget: &userBudget,
		UserSpend:     &userSpend,
	}

	assert.True(t, token.checkUserBudget())
}

func TestTokenInfo_checkTeamBudget_ExceededEmbedded(t *testing.T) {
	teamBudget := 100.0
	teamSpend := 150.0
	token := &TokenInfo{
		TeamMaxBudget: &teamBudget,
		TeamSpend:     &teamSpend,
	}

	assert.True(t, token.checkTeamBudget())
}

func TestTokenInfo_checkTeamBudget_NotExceeded(t *testing.T) {
	teamBudget := 100.0
	teamSpend := 50.0
	token := &TokenInfo{
		TeamMaxBudget: &teamBudget,
		TeamSpend:     &teamSpend,
	}

	assert.False(t, token.checkTeamBudget())
}

func TestTokenInfo_checkTeamBudget_ZeroBudget(t *testing.T) {
	teamBudget := 0.0
	teamSpend := 0.0
	token := &TokenInfo{
		TeamMaxBudget: &teamBudget,
		TeamSpend:     &teamSpend,
	}

	assert.True(t, token.checkTeamBudget())
}

func TestTokenInfo_checkTeamMemberBudget_ExceededExternal(t *testing.T) {
	memberBudget := 100.0
	memberSpend := 100.0 // >= triggers
	token := &TokenInfo{
		UserID:              "user1",
		TeamID:              "team1",
		TeamMemberMaxBudget: &memberBudget,
		TeamMemberSpend:     &memberSpend,
	}

	assert.True(t, token.checkTeamMemberBudget())
}

func TestTokenInfo_checkTeamMemberBudget_JustBelowLimit(t *testing.T) {
	memberBudget := 100.0
	memberSpend := 99.99
	token := &TokenInfo{
		UserID:              "user1",
		TeamID:              "team1",
		TeamMemberMaxBudget: &memberBudget,
		TeamMemberSpend:     &memberSpend,
	}

	assert.False(t, token.checkTeamMemberBudget())
}

func TestTokenInfo_checkOrganizationBudget_Exceeded(t *testing.T) {
	orgBudget := 100.0
	orgSpend := 100.0 // >= triggers
	token := &TokenInfo{
		OrganizationID: "org1",
		OrgMaxBudget:   &orgBudget,
		OrgSpend:       &orgSpend,
	}

	assert.True(t, token.checkOrganizationBudget())
}

// A 0 max_budget is an explicit limit; unlimited is a missing budget row (nil).
func TestTokenInfo_checkOrganizationBudget_ZeroMaxBudget(t *testing.T) {
	orgBudget := 0.0
	orgSpend := 50.0
	token := &TokenInfo{
		OrganizationID: "org1",
		OrgMaxBudget:   &orgBudget,
		OrgSpend:       &orgSpend,
	}

	assert.True(t, token.checkOrganizationBudget())
}

func TestTokenInfo_checkOrganizationBudget_NilMaxBudget(t *testing.T) {
	orgSpend := 50.0
	token := &TokenInfo{
		OrganizationID: "org1",
		OrgMaxBudget:   nil,
		OrgSpend:       &orgSpend,
	}

	assert.False(t, token.checkOrganizationBudget())
}

func TestTokenInfo_checkOrganizationMemberBudget_Exceeded(t *testing.T) {
	memberBudget := 100.0
	memberSpend := 100.0 // >= triggers
	token := &TokenInfo{
		UserID:             "user1",
		OrganizationID:     "org1",
		OrgMemberMaxBudget: &memberBudget,
		OrgMemberSpend:     &memberSpend,
	}

	assert.True(t, token.checkOrganizationMemberBudget())
}

// ==================== Validate Tests ====================

func TestTokenInfo_Validate_ValidToken(t *testing.T) {
	token := &TokenInfo{
		Token:   "test",
		Blocked: false,
	}

	err := token.Validate("")
	assert.NoError(t, err)
}

func TestTokenInfo_Validate_BlockedToken(t *testing.T) {
	token := &TokenInfo{
		Blocked: true,
	}

	err := token.Validate("")
	assert.ErrorIs(t, err, ErrTokenBlocked)
}

func TestTokenInfo_Validate_ExpiredToken(t *testing.T) {
	past := time.Now().Add(-time.Hour)
	token := &TokenInfo{
		Expires: &past,
	}

	err := token.Validate("")
	assert.ErrorIs(t, err, ErrTokenExpired)
}

func TestTokenInfo_Validate_TokenBudgetExceeded(t *testing.T) {
	maxBudget := 100.0
	token := &TokenInfo{
		Spend:     150,
		MaxBudget: &maxBudget,
	}

	err := token.Validate("")
	assert.ErrorIs(t, err, ErrBudgetExceeded)
}

func TestTokenInfo_Validate_TeamBudgetExceeded(t *testing.T) {
	teamBudget := 100.0
	teamSpend := 150.0
	token := &TokenInfo{
		TeamMaxBudget: &teamBudget,
		TeamSpend:     &teamSpend,
	}

	err := token.Validate("")
	assert.ErrorIs(t, err, ErrBudgetExceeded)
}

func TestTokenInfo_Validate_BudgetRefusalNamesItsLevel(t *testing.T) {
	under, over := 50.0, 150.0
	limit := 100.0
	start := time.Date(2026, 3, 9, 21, 0, 0, 0, time.UTC)
	dayWindow := func(spend float64) BudgetWindow {
		return BudgetWindow{BudgetLimit: BudgetLimit{Duration: "1d", MaxBudget: limit}, Start: start, Spend: spend}
	}
	monthWindow := func(spend float64) BudgetWindow {
		return BudgetWindow{BudgetLimit: BudgetLimit{Duration: "1mo", MaxBudget: limit}, Start: start, Spend: spend}
	}
	tests := []struct {
		name  string
		token TokenInfo
		want  BudgetExceededError
	}{
		{"key", TokenInfo{Spend: over, MaxBudget: &limit}, BudgetExceededError{Level: BudgetLevelKey}},
		{"key window", TokenInfo{BudgetWindows: []BudgetWindow{dayWindow(over)}}, BudgetExceededError{Level: BudgetLevelKey, Window: "1d"}},
		{"key window at its limit", TokenInfo{BudgetWindows: []BudgetWindow{dayWindow(limit)}}, BudgetExceededError{Level: BudgetLevelKey, Window: "1d"}},
		{"second key window", TokenInfo{BudgetWindows: []BudgetWindow{dayWindow(under), monthWindow(over)}}, BudgetExceededError{Level: BudgetLevelKey, Window: "1mo"}},
		{"team", TokenInfo{TeamID: "t", TeamMaxBudget: &limit, TeamSpend: &over}, BudgetExceededError{Level: BudgetLevelTeam}},
		{"team member", TokenInfo{TeamID: "t", UserID: "u", TeamMemberMaxBudget: &limit, TeamMemberSpend: &over}, BudgetExceededError{Level: BudgetLevelTeamMember}},
		{"organization", TokenInfo{OrgMaxBudget: &limit, OrgSpend: &over}, BudgetExceededError{Level: BudgetLevelOrganization}},
		{"user", TokenInfo{UserID: "u", UserMaxBudget: &limit, UserSpend: &over}, BudgetExceededError{Level: BudgetLevelUser}},
		{"organization member", TokenInfo{OrgMemberMaxBudget: &limit, OrgMemberSpend: &over}, BudgetExceededError{Level: BudgetLevelOrganizationMember}},
		// The key is checked first: with the holder's budget exhausted too,
		// the refusal still names the key's own limit, as LiteLLM's auth does.
		{"key before user", TokenInfo{Spend: over, MaxBudget: &limit, UserID: "u", UserMaxBudget: &limit, UserSpend: &over}, BudgetExceededError{Level: BudgetLevelKey}},
		{"key before its window", TokenInfo{Spend: over, MaxBudget: &limit, BudgetWindows: []BudgetWindow{dayWindow(over)}}, BudgetExceededError{Level: BudgetLevelKey}},
		{"key window before team", TokenInfo{BudgetWindows: []BudgetWindow{dayWindow(over)}, TeamID: "t", TeamMaxBudget: &limit, TeamSpend: &over}, BudgetExceededError{Level: BudgetLevelKey, Window: "1d"}},
		{"user when key has room", TokenInfo{Spend: under, MaxBudget: &limit, UserID: "u", UserMaxBudget: &limit, UserSpend: &over}, BudgetExceededError{Level: BudgetLevelUser}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.token.Validate("")
			require.ErrorIs(t, err, ErrBudgetExceeded)
			refusal, ok := AsBudgetExceeded(err)
			require.True(t, ok)
			assert.Equal(t, tt.want, *refusal)
		})
	}
}

// A key its owner pays for is checked against the owner's budget, team or no
// team; with no payer (personal_organization_id unset) only a key without a
// team, as LiteLLM; a key its organization pays for never.
func TestTokenInfo_Validate_UserBudgetFollowsThePayer(t *testing.T) {
	limit, spend := 18.0, 19.0
	tests := []struct {
		name    string
		payer   Payer
		teamID  string
		refused bool
	}{
		{"no payer, no team", "", "", true},
		{"no payer, a team", "", "team-1", false},
		{"owner, no team", PayerOwner, "", true},
		{"owner, a team", PayerOwner, "team-1", true},
		{"organization, no team", PayerOrganization, "", false},
		{"organization, a team", PayerOrganization, "team-1", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			token := TokenInfo{UserID: "u", TeamID: tt.teamID, Payer: tt.payer, UserMaxBudget: &limit, UserSpend: &spend}
			err := token.Validate("")
			if tt.refused {
				assert.Equal(t, &BudgetExceededError{Level: BudgetLevelUser}, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestAsBudgetExceeded_NotABudgetRefusal(t *testing.T) {
	for _, err := range []error{nil, ErrTokenBlocked, ErrBudgetExceeded, &BudgetExceededError{}} {
		_, ok := AsBudgetExceeded(err)
		assert.False(t, ok)
	}
	assert.Equal(t, "litellmdb: budget exceeded (key)", (&BudgetExceededError{Level: BudgetLevelKey}).Error())
	assert.Equal(t, "litellmdb: budget exceeded (key 1d)", (&BudgetExceededError{Level: BudgetLevelKey, Window: "1d"}).Error())
	assert.Equal(t, "litellmdb: budget exceeded", (&BudgetExceededError{}).Error())
	assert.Equal(t, ErrBudgetExceeded, errors.Unwrap(&BudgetExceededError{Level: BudgetLevelUser}))
}

func TestTokenInfo_Validate_ModelNotAllowed(t *testing.T) {
	token := &TokenInfo{
		Models: []string{"gpt-4"},
	}

	err := token.Validate("claude-3")
	assert.ErrorIs(t, err, ErrModelNotAllowed)
}

func TestTokenInfo_Validate_ModelAllowedWithEmptyCheck(t *testing.T) {
	token := &TokenInfo{
		Models: []string{"gpt-4"},
	}

	err := token.Validate("")
	assert.NoError(t, err)
}

func TestTokenInfo_Validate_BlockedParentScopes(t *testing.T) {
	teamBlocked := true

	token := &TokenInfo{TeamID: "team", TeamBlocked: &teamBlocked}
	assert.ErrorIs(t, token.Validate(""), ErrTeamBlocked)
}

func TestTokenInfo_Validate_ValidationOrder(t *testing.T) {
	// When multiple issues exist, blocked check should come first
	blockedToken := true
	pastExpires := time.Now().Add(-time.Hour)
	maxBudget := 100.0

	token := &TokenInfo{
		Blocked:   blockedToken,
		Expires:   &pastExpires,
		MaxBudget: &maxBudget,
		Spend:     150,
	}

	err := token.Validate("")
	assert.ErrorIs(t, err, ErrTokenBlocked)
}

// ==================== Integration Tests ====================

func TestConfig_FullWorkflow(t *testing.T) {
	// Create config with custom values
	cfg := &Config{
		DatabaseURL:      "postgresql://localhost/test",
		MaxConns:         20,
		LogQueueSize:     50000,
		LogFlushInterval: 10 * time.Second,
	}

	// Apply defaults for zero values
	cfg.ApplyDefaults()

	// Verify defaults are applied
	assert.Equal(t, int32(2), cfg.MinConns)
	assert.Equal(t, 100, cfg.LogBatchSize) // Default

	// Verify custom values are kept
	assert.Equal(t, int32(20), cfg.MaxConns)
	assert.Equal(t, 50000, cfg.LogQueueSize)

	// Validate configuration
	err := cfg.Validate()
	assert.NoError(t, err)
}

func TestTokenInfo_ComplexValidation(t *testing.T) {
	// Create a complex token with multiple budget levels
	now := time.Now()
	future := now.Add(time.Hour)

	teamBudget := 1000.0
	teamSpend := 500.0
	memberBudget := 200.0
	memberSpend := 150.0

	token := &TokenInfo{
		Token:               "test-token",
		Blocked:             false,
		Expires:             &future,
		TeamMaxBudget:       &teamBudget,
		TeamSpend:           &teamSpend,
		TeamMemberMaxBudget: &memberBudget,
		TeamMemberSpend:     &memberSpend,
		UserID:              "user1",
		TeamID:              "team1",
		Models:              []string{"gpt-4", "gpt-3.5-turbo"},
	}

	// Should pass validation
	err := token.Validate("gpt-4")
	assert.NoError(t, err)

	// Should fail for disallowed model
	err = token.Validate("claude-3")
	assert.ErrorIs(t, err, ErrModelNotAllowed)

	// Should fail if team member spend reaches budget
	newMemberSpend := 200.0
	token.TeamMemberSpend = &newMemberSpend
	err = token.Validate("gpt-4")
	assert.ErrorIs(t, err, ErrBudgetExceeded)
}

func TestTokenInfo_Validate_AllTeamModelsSentinel_ResolvedThroughFullValidate(t *testing.T) {
	token := &TokenInfo{
		Token:      "test-token",
		UserID:     "user1",
		TeamID:     "team1",
		Models:     []string{"all-team-models"},
		TeamModels: []string{"gpt-4"},
	}

	assert.NoError(t, token.Validate("gpt-4"))
	assert.ErrorIs(t, token.Validate("claude-3"), ErrModelNotAllowed)
}
