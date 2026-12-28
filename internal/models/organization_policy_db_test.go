package models

import (
	"log/slog"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// metOrgPolicyPrereqs is the litellm_db prerequisite set
// BuildDBOrganizationPolicies requires before it will build anything --
// every test in this file wants that path exercised, not the prerequisite
// gate itself (see TestBuildDBOrganizationPolicies_SkipsEverythingWhenPrerequisitesUnmet
// for that).
func metOrgPolicyPrereqs() OrganizationPolicyLoadOptions {
	return OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true}
}

func newTestManagerWithRoutableModel(t *testing.T, modelID string) *Manager {
	t.Helper()
	m := New(slog.New(slog.DiscardHandler), 0, nil)
	creds := []config.CredentialConfig{{Name: "c1"}}
	m.UpdateDBModels([]config.ModelRPMConfig{{Name: modelID, Credential: "c1"}}, creds, creds)
	m.SetCredentials(creds)
	return m
}

// TestBuildDBOrganizationPolicies_NoPriceProfileIsASimplePolicy: an
// air_org_policy row with no price_profile_id is a policy with no custom
// pricing (response_cost_mode / credential_denylist only) -- the same shape
// LoadOrganizationPolicies builds for a config.yaml entry with no
// price_profile_id.
func TestBuildDBOrganizationPolicies_NoPriceProfileIsASimplePolicy(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	rows := map[string]queries.AirOrgPolicy{
		"org-1": {ResponseCostMode: "total", CredentialDenylist: []string{"banned-cred", ""}, VATIncluded: true},
	}

	result := BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(), metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	policy, ok := result["org-1"]
	require.True(t, ok)
	assert.False(t, policy.HasCustomPricing())
	assert.Equal(t, config.ResponseCostModeTotal, policy.ResponseCostMode)
	assert.Equal(t, []string{"banned-cred"}, policy.CredentialDenylist(), "an empty credential_denylist entry must be dropped, not reject the row")
	assert.True(t, policy.IncludesVAT(), "vat_included must apply even with no price_profile_id at all")
}

// TestBuildDBOrganizationPolicies_VATIncludedIndependentOfPricing: vat_included
// is the organization's own tax treatment, not a property of the price
// profile, so it must read the same way whether or not the row has one.
func TestBuildDBOrganizationPolicies_VATIncludedIndependentOfPricing(t *testing.T) {
	manager := newTestManagerWithRoutableModel(t, "public/a")
	store := NewPriceProfileStore()
	store.Replace(map[string]PriceProfileVersion{
		"profile-vat": {Version: "v1", SHA256: "sha", Prices: map[string]*ModelPrice{"public/a": {InputCostPerToken: 0.001}}},
	})
	rows := map[string]queries.AirOrgPolicy{
		"org-priced": {PriceProfileID: "profile-vat", VATIncluded: true},
		"org-off":    {PriceProfileID: "profile-vat", VATIncluded: false},
	}

	result := BuildDBOrganizationPolicies(rows, manager, store, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	priced, ok := result["org-priced"]
	require.True(t, ok)
	assert.True(t, priced.IncludesVAT())

	off, ok := result["org-off"]
	require.True(t, ok)
	assert.False(t, off.IncludesVAT())
}

// TestBuildDBOrganizationPolicies_PopulatesPricesFromPriceProfileStore: a
// DB organization's prices come from priceProfileStore, not a
// model_prices_link file -- it has none.
func TestBuildDBOrganizationPolicies_PopulatesPricesFromPriceProfileStore(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	priceProfileStore := NewPriceProfileStore()
	price := &ModelPrice{InputCostPerToken: 1}
	priceProfileStore.Replace(map[string]PriceProfileVersion{
		"profile-1": {Version: "v1", SHA256: "abc", Prices: map[string]*ModelPrice{"openai/gpt-5": price}},
	})
	rows := map[string]queries.AirOrgPolicy{"org-1": {PriceProfileID: "profile-1"}}

	result := BuildDBOrganizationPolicies(rows, manager, priceProfileStore, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	policy, ok := result["org-1"]
	require.True(t, ok)
	assert.True(t, policy.HasCustomPricing())
	assert.Equal(t, "abc", policy.ProfileSHA256)
	got, ok := policy.Price("openai/gpt-5")
	require.True(t, ok)
	assert.Same(t, price, got)
}

// TestBuildDBOrganizationPolicies_SkipsRowWithUnresolvedPriceProfile: a row
// whose price_profile_id has no entry in priceProfileStore yet (the price
// profile sync hasn't caught up, or the id is simply wrong) must be skipped
// this cycle rather than installed with no prices at all.
func TestBuildDBOrganizationPolicies_SkipsRowWithUnresolvedPriceProfile(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	rows := map[string]queries.AirOrgPolicy{"org-1": {PriceProfileID: "missing-profile"}}

	result := BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(), metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	_, ok := result["org-1"]
	assert.False(t, ok)
}

// TestBuildDBOrganizationPolicies_RejectsInvalidMappingTarget: a
// model_mappings target that isn't an active direct route or model_alias
// must reject the whole row, same as LoadOrganizationPolicies does for
// config.yaml.
func TestBuildDBOrganizationPolicies_RejectsInvalidMappingTarget(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	priceProfileStore := NewPriceProfileStore()
	priceProfileStore.Replace(map[string]PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*ModelPrice{"alias": {}}},
	})
	rows := map[string]queries.AirOrgPolicy{
		"org-1": {PriceProfileID: "profile-1", ModelMappings: map[string]string{"alias": "not-a-real-model"}},
	}

	result := BuildDBOrganizationPolicies(rows, manager, priceProfileStore, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	_, ok := result["org-1"]
	assert.False(t, ok)
}

// TestBuildDBOrganizationPolicies_RejectsAllowlistedModelWithoutPrice:
// allowlist_set with a model that has no profile price must reject
// the row, same as LoadOrganizationPolicies' config.yaml validation.
func TestBuildDBOrganizationPolicies_RejectsAllowlistedModelWithoutPrice(t *testing.T) {
	manager := newTestManagerWithRoutableModel(t, "gpt-5")
	priceProfileStore := NewPriceProfileStore()
	priceProfileStore.Replace(map[string]PriceProfileVersion{"profile-1": {Version: "v1", Prices: map[string]*ModelPrice{}}})
	rows := map[string]queries.AirOrgPolicy{
		"org-1": {PriceProfileID: "profile-1", AllowlistSet: true, ModelAllowlist: []string{"gpt-5"}},
	}

	result := BuildDBOrganizationPolicies(rows, manager, priceProfileStore, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	_, ok := result["org-1"]
	assert.False(t, ok)
}

// TestBuildDBOrganizationPolicies_AcceptsAllowlistedModelPricedByNormalizedKey:
// an allowlisted provider-prefixed public model is priced by a bare profile
// key via the normalized lookup, matching the default price registry.
func TestBuildDBOrganizationPolicies_AcceptsAllowlistedModelPricedByNormalizedKey(t *testing.T) {
	manager := newTestManagerWithRoutableModel(t, "openai/gpt-5")
	priceProfileStore := NewPriceProfileStore()
	priceProfileStore.Replace(map[string]PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*ModelPrice{"gpt-5": {InputCostPerToken: 1}}},
	})
	rows := map[string]queries.AirOrgPolicy{
		"org-1": {PriceProfileID: "profile-1", AllowlistSet: true, ModelAllowlist: []string{"openai/gpt-5"}},
	}

	result := BuildDBOrganizationPolicies(rows, manager, priceProfileStore, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	policy, ok := result["org-1"]
	require.True(t, ok)
	got, ok := policy.Price("openai/gpt-5")
	require.True(t, ok)
	assert.Equal(t, 1.0, got.InputCostPerToken)
}

// TestBuildDBOrganizationPolicies_AcceptsValidAllowlistedModel is the
// positive counterpart: a routable, priced allowlisted model must produce a
// usable policy.
func TestBuildDBOrganizationPolicies_AcceptsValidAllowlistedModel(t *testing.T) {
	manager := newTestManagerWithRoutableModel(t, "gpt-5")
	priceProfileStore := NewPriceProfileStore()
	priceProfileStore.Replace(map[string]PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*ModelPrice{"gpt-5": {InputCostPerToken: 1}}},
	})
	rows := map[string]queries.AirOrgPolicy{
		"org-1": {PriceProfileID: "profile-1", AllowlistSet: true, ModelAllowlist: []string{"gpt-5"}},
	}

	result := BuildDBOrganizationPolicies(rows, manager, priceProfileStore, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	policy, ok := result["org-1"]
	require.True(t, ok)
	assert.True(t, policy.AllowlistSet)
}

// TestBuildDBOrganizationPolicies_RejectsInvalidResponseCostMode: an
// unrecognised response_cost_mode must reject the row rather than silently
// defaulting to off.
func TestBuildDBOrganizationPolicies_RejectsInvalidResponseCostMode(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	rows := map[string]queries.AirOrgPolicy{"org-1": {ResponseCostMode: "not-a-real-mode"}}

	result := BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(), metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	_, ok := result["org-1"]
	assert.False(t, ok)
}

// TestBuildDBOrganizationPolicies_OneBadRowDoesNotBlockOthers: per-row fault
// isolation -- the whole point of building a map of successfully-resolved
// organizations rather than failing the sync cycle outright.
func TestBuildDBOrganizationPolicies_OneBadRowDoesNotBlockOthers(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	rows := map[string]queries.AirOrgPolicy{
		"org-good": {ResponseCostMode: "total"},
		"org-bad":  {ResponseCostMode: "not-a-real-mode"},
	}

	result := BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(), metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	_, ok := result["org-good"]
	assert.True(t, ok)
	_, ok = result["org-bad"]
	assert.False(t, ok)
}

// TestBuildDBOrganizationPolicies_LogsFailureOncePerDistinctError: a row
// stuck failing the same way across sync cycles must log once, not spam --
// the same dedup reasoning as internal/proxy's missingPriceReferenceWarnings.
func TestBuildDBOrganizationPolicies_LogsFailureOncePerDistinctError(t *testing.T) {
	handler := &recordingHandler{}
	logger := slog.New(handler)
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	rows := map[string]queries.AirOrgPolicy{"org-logs-once-test": {ResponseCostMode: "not-a-real-mode"}}

	BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(), metOrgPolicyPrereqs(), logger)
	BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(), metOrgPolicyPrereqs(), logger)

	var warnings int
	for _, r := range handler.records {
		if r.Level == slog.LevelWarn {
			warnings++
		}
	}
	assert.Equal(t, 1, warnings, "the same failure must be logged exactly once")
}

// TestBuildDBOrganizationPolicies_RejectsRestrictionsWithNoPriceProfile is a
// Qodo-flagged regression: a row that sets allowlist_set/model_allowlist/
// model_mappings but no price_profile_id must be rejected, the same way
// config.ValidateOrganizationPolicies rejects the equivalent config.yaml
// entry -- not silently installed as an unrestricted simple policy (whose
// HasCustomPricing() is false, so request admission skips every
// organization model check for it).
func TestBuildDBOrganizationPolicies_RejectsRestrictionsWithNoPriceProfile(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	rows := map[string]queries.AirOrgPolicy{
		"org-allowlist": {AllowlistSet: true, ModelAllowlist: []string{"gpt-5"}},
		"org-mapping":   {ModelMappings: map[string]string{"alias": "gpt-5"}},
	}

	result := BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(), metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	_, ok := result["org-allowlist"]
	assert.False(t, ok, "allowlist_set with no price_profile_id must be rejected")
	_, ok = result["org-mapping"]
	assert.False(t, ok, "model_mappings with no price_profile_id must be rejected")
}

// TestBuildDBOrganizationPolicies_RejectsStalePriceProfile is a
// Qodo-flagged regression: a Stale price profile (the latest sync could not
// refresh it) must not be baked into a "freshly confirmed" organization
// policy -- building one would let OrganizationPolicyStore.Replace mark
// this organization fresh even though its prices are a cycle behind,
// defeating the Stale signal PriceProfileStore exists to carry. Treating
// it as unresolved (same as "profile not loaded yet") instead leaves
// OrganizationPolicyStore holding whatever this organization last
// resolved to.
func TestBuildDBOrganizationPolicies_RejectsStalePriceProfile(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	priceProfileStore := NewPriceProfileStore()
	priceProfileStore.Replace(map[string]PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*ModelPrice{"gpt-5": {InputCostPerToken: 1}}},
	})
	priceProfileStore.Replace(map[string]PriceProfileVersion{}) // profile-1 is now Stale
	rows := map[string]queries.AirOrgPolicy{"org-1": {PriceProfileID: "profile-1"}}

	result := BuildDBOrganizationPolicies(rows, manager, priceProfileStore, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	_, ok := result["org-1"]
	assert.False(t, ok, "a Stale price profile must not be read as this cycle's confirmed-fresh organization policy")
}

// TestBuildDBOrganizationPolicies_SkipsEverythingWhenPrerequisitesUnmet is a
// Qodo-flagged regression: LoadOrganizationPolicies refuses any
// config.yaml organization policy unless litellm_db is enabled, required,
// and spend-logs writing isn't disabled (custom pricing depends on spend
// logs being written); BuildDBOrganizationPolicies must enforce the exact
// same gate for air_org_policy rows, logging once rather than installing
// enforced-but-unaudited DB organizations.
func TestBuildDBOrganizationPolicies_SkipsEverythingWhenPrerequisitesUnmet(t *testing.T) {
	handler := &recordingHandler{}
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	rows := map[string]queries.AirOrgPolicy{"org-1": {ResponseCostMode: "total"}}

	result := BuildDBOrganizationPolicies(rows, manager, NewPriceProfileStore(),
		OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true, DisableSpendLogsWrite: true},
		slog.New(handler))

	assert.Empty(t, result)
	var warnings int
	for _, r := range handler.records {
		if r.Level == slog.LevelWarn {
			warnings++
		}
	}
	assert.Equal(t, 1, warnings, "the unmet prerequisite must be logged")
}

// TestBuildDBOrganizationPolicies_SetsProfileVersionForDBSourcedPolicy
// confirms the groundwork effectiveOrganizationPrice (internal/proxy)
// relies on to label a DB-only organization's baseline price "db" instead
// of "file": ProfileVersion must be set, and DBSourced() must be true,
// for a policy built from an air_org_policy row.
func TestBuildDBOrganizationPolicies_SetsProfileVersionForDBSourcedPolicy(t *testing.T) {
	manager := New(slog.New(slog.DiscardHandler), 0, nil)
	priceProfileStore := NewPriceProfileStore()
	priceProfileStore.Replace(map[string]PriceProfileVersion{
		"profile-1": {Version: "v3", SHA256: "abc", Prices: map[string]*ModelPrice{}},
	})
	rows := map[string]queries.AirOrgPolicy{"org-1": {PriceProfileID: "profile-1"}}

	result := BuildDBOrganizationPolicies(rows, manager, priceProfileStore, metOrgPolicyPrereqs(), slog.New(slog.DiscardHandler))

	policy, ok := result["org-1"]
	require.True(t, ok)
	assert.Equal(t, "v3", policy.ProfileVersion)
	assert.True(t, policy.DBSourced())
}
