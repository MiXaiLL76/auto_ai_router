package models

import (
	"log/slog"
	"os"
	"path/filepath"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func writePolicyPrices(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "prices.json")
	require.NoError(t, os.WriteFile(path, []byte(body), 0600))
	return path
}

func testPolicyManager() *Manager {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "provider", Type: config.ProviderTypeOpenAI}
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "route-a", Credential: credential.Name},
		{Name: "route-b", Credential: credential.Name},
	})
	manager.SetModelAliases(map[string]string{"public/a": "route-a"})
	manager.SetPublicModelAliases(map[string]string{"alias/a": "public/a"})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	manager.SetCredentials([]config.CredentialConfig{credential})
	return manager
}

func testPolicyManagerWithModels(modelIDs ...string) *Manager {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "provider", Type: config.ProviderTypeOpenAI}
	models := make([]config.ModelRPMConfig, 0, len(modelIDs))
	for _, modelID := range modelIDs {
		models = append(models, config.ModelRPMConfig{Name: modelID, Credential: credential.Name})
	}
	manager := New(logger, 100, models)
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	manager.SetCredentials([]config.CredentialConfig{credential})
	return manager
}

func validPolicyOptions() OrganizationPolicyLoadOptions {
	return OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled:      true,
		LiteLLMDBRequired:     true,
		DisableSpendLogsWrite: false,
	}
}

func TestOrganizationPolicy_DefaultCatalog(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:     "org-default",
		CredentialDenylist: []string{"provider"},
	}, {
		OrganizationID:  "org-custom",
		PriceProfileID:  "custom",
		ModelPricesLink: writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0.001}}`),
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-default")
	require.True(t, ok)
	assert.False(t, policy.HasCustomPricing())
	assert.Empty(t, policy.ProfileSHA256)
	assert.Equal(t, []string{"provider"}, policy.CredentialDenylist())
	visibility := scope.PublicContext()
	assert.Equal(t, manager.GetAllModelsScoped(visibility), manager.GetAllModelsScopedForOrganization(visibility, policy))
	assert.Equal(t, manager.GetAllModelsWithAccessGroupsScoped(visibility), manager.GetAllModelsWithAccessGroupsScopedForOrganization(visibility, policy))
	manager.SetClientModelIDs([]string{"public/a"})
	assert.Equal(t, manager.GetAllModelsScoped(visibility), manager.GetAllModelsScopedForOrganization(visibility, policy))
	custom, ok := registry.Policy("org-custom")
	require.True(t, ok)
	assert.True(t, custom.HasCustomPricing())
	assert.Equal(t, []string{"alias/a", "public/a"}, responseModelIDs(manager.GetAllModelsScopedForOrganization(visibility, custom)),
		"the public alias is priced through its canonical target and stays in the catalog")
}

func TestOrganizationPolicy_ReturnsCostInBody(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:           "org-body-cost",
		ReturnResponseCostInBody: true,
	}, {
		OrganizationID:  "org-custom-no-body-cost",
		PriceProfileID:  "custom",
		ModelPricesLink: writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0.001}}`),
	}}, manager, validPolicyOptions())
	require.NoError(t, err)

	withBodyCost, ok := registry.Policy("org-body-cost")
	require.True(t, ok)
	assert.True(t, withBodyCost.ReturnsCostInBody())
	// Independent of the header form, which this policy never set.
	assert.False(t, withBodyCost.ReturnsResponseCost())

	withoutBodyCost, ok := registry.Policy("org-custom-no-body-cost")
	require.True(t, ok)
	assert.False(t, withoutBodyCost.ReturnsCostInBody())

	assert.False(t, (*OrganizationPolicy)(nil).ReturnsCostInBody())
}

// TestResolveOrganizationModel_PublicAlias covers the bug where a request through a
// public model alias (router_settings.model_group_alias, testPolicyManager's
// "alias/a" -> "public/a") under a custom-pricing organization recorded the alias's
// target as the spend model group instead of the alias the client actually asked
// for. The caller (proxy.admitOrganizationModel) relies on IsPublicAlias to fix that.
func TestResolveOrganizationModel_PublicAlias(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-custom",
		PriceProfileID:  "custom",
		ModelPricesLink: writePolicyPrices(t, `{"alias/a":{"input_cost_per_token":0.001}}`),
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-custom")
	require.True(t, ok)

	resolution, err := manager.ResolveOrganizationModel(policy, "alias/a")
	require.NoError(t, err)
	assert.True(t, resolution.IsPublicAlias, "alias/a is resolved through a public model alias")
	assert.Equal(t, "alias/a", resolution.PublicModelID, "the client's own request name, for spend's model group")
	assert.Equal(t, "route-a", resolution.ModelID, "the alias's routing target")

	// A directly-requested (non-alias) model must not be flagged as one.
	direct, err := manager.ResolveOrganizationModel(policy, "public/a")
	require.NoError(t, err)
	assert.False(t, direct.IsPublicAlias)
}

func TestLoadOrganizationPolicies_RequiresPostgresWriter(t *testing.T) {
	_, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0}}`),
	}}, testPolicyManager(), OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled:      true,
		LiteLLMDBRequired:     true,
		DisableSpendLogsWrite: true,
	})

	require.Error(t, err)
	assert.Contains(t, err.Error(), "disable_spend_logs_write=false")
}

func TestLoadOrganizationPolicies_StrictTariffJSON(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{name: "duplicate key", body: `{"public/a":{"input_cost_per_token":0},"public/a":{"output_cost_per_token":0}}`, want: "duplicate JSON key"},
		{name: "unknown field", body: `{"public/a":{"unexpected":1}}`, want: "unknown price field"},
		{name: "null row", body: `{"public/a":null}`, want: "null price row"},
		{name: "empty row", body: `{"public/a":{}}`, want: "empty price row"},
		{name: "rate only, no price field", body: `{"public/a":{"rate":1.4}}`, want: "no recognized price field"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
				OrganizationID:  "org-1",
				PriceProfileID:  "profile-1",
				ModelPricesLink: writePolicyPrices(t, tt.body),
				AllowlistSet:    true,
				ModelAllowlist:  []string{"public/a"},
			}}, testPolicyManager(), validPolicyOptions())

			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.want)
		})
	}
}

// TestLoadOrganizationPolicies_AcceptsRateField covers a price profile that
// carries a "rate" multiplier alongside real price fields: strict decoding
// must accept it and preserve the value, without applying it to the parsed
// cost fields (rate is not yet consumed by cost calculation).
func TestLoadOrganizationPolicies_AcceptsRateField(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0.001,"output_cost_per_token":0.002,"rate":1.4}}`),
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-1")
	require.True(t, ok)
	price, ok := policy.Price("public/a")
	require.True(t, ok)
	assert.Equal(t, 1.4, price.Rate)
	assert.Equal(t, 0.001, price.InputCostPerToken)
	assert.Equal(t, 0.002, price.OutputCostPerToken)
}

func TestLoadOrganizationPolicies_AllowlistRequiresProfilePrice(t *testing.T) {
	_, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"unrelated-model":{"input_cost_per_token":0.001}}`),
		AllowlistSet:    true,
		ModelAllowlist:  []string{"public/a"},
	}}, testPolicyManager(), validPolicyOptions())

	require.Error(t, err)
	assert.Contains(t, err.Error(), "no profile price")
}

func TestLoadOrganizationPolicies_AllowlistAcceptsNormalizedProfilePrice(t *testing.T) {
	manager := testPolicyManagerWithModels("z-ai/glm-5.3-flash")
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"glm-5.3-flash":{"input_cost_per_token":0.001}}`),
		AllowlistSet:    true,
		ModelAllowlist:  []string{"z-ai/glm-5.3-flash"},
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	_, ok := registry.Policy("org-1")
	require.True(t, ok)
}

func TestLoadOrganizationPolicies_AllowlistAcceptsPriceForRoutedTarget(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"route-a":{"input_cost_per_token":0.001}}`),
		AllowlistSet:    true,
		ModelAllowlist:  []string{"public/a"},
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-1")
	require.True(t, ok)
	resolution, err := manager.ResolveOrganizationModel(policy, "public/a")
	require.NoError(t, err)
	require.NotNil(t, resolution.ModelPrice)
	assert.Equal(t, 0.001, resolution.ModelPrice.InputCostPerToken)
}

func TestResolveOrganizationModel_ProviderPrefixedModelUsesNormalizedProfilePrice(t *testing.T) {
	manager := testPolicyManagerWithModels("z-ai/glm-5.3-flash")
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"glm-5.3-flash":{"input_cost_per_token":0.001}}`),
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-1")
	require.True(t, ok)

	price, ok := policy.Price("z-ai/glm-5.3-flash")
	require.True(t, ok)
	assert.Equal(t, 0.001, price.InputCostPerToken)

	resolution, err := manager.ResolveOrganizationModel(policy, "z-ai/glm-5.3-flash")
	require.NoError(t, err)
	assert.Equal(t, "z-ai/glm-5.3-flash", resolution.PriceModelID)
	assert.Equal(t, "glm-5.3-flash", resolution.MatchedPriceKey,
		"billing_price_model_name is the tariff row key, not the provider-prefixed public ID")
	assert.Contains(t, resolution.PriceCandidates, "z-ai/glm-5.3-flash")
	require.NotNil(t, resolution.ModelPrice)
	assert.Equal(t, 0.001, resolution.ModelPrice.InputCostPerToken)
	assert.Equal(t, []string{"z-ai/glm-5.3-flash"}, responseModelIDs(manager.GetAllModelsScopedForOrganization(scope.PublicContext(), policy)))
}

func TestResolveOrganizationModel_MappingPriceFallsBackToTarget(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"route-b":{"input_cost_per_token":0.001}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-1")
	require.True(t, ok)

	resolution, err := manager.ResolveOrganizationModel(policy, "public/shared")
	require.NoError(t, err)
	assert.Equal(t, "public/shared", resolution.PriceModelID)
	assert.Equal(t, "route-b", resolution.CanonicalModelID)
	assert.Equal(t, "route-b", resolution.MatchedPriceKey,
		"billing_price_model_name is the tariff row that priced, not the public alias")
	assert.Contains(t, resolution.PriceCandidates, "public/shared")
	assert.Contains(t, resolution.PriceCandidates, "route-b")
	require.NotNil(t, resolution.ModelPrice)
	assert.Equal(t, 0.001, resolution.ModelPrice.InputCostPerToken)
}

func TestLookupProfilePrice_ExactBeforeNormalized(t *testing.T) {
	exact := &ModelPrice{InputCostPerToken: 9}
	bare := &ModelPrice{InputCostPerToken: 1}
	prices := map[string]*ModelPrice{
		"z-ai/glm-5.3-flash": exact,
		"glm-5.3-flash":      bare,
	}

	got, ok := LookupProfilePrice(prices, "z-ai/glm-5.3-flash")
	require.True(t, ok)
	assert.Same(t, exact, got, "an exact profile key must win over the normalized fallback")

	got, ok = LookupProfilePrice(prices, "other-provider/glm-5.3-flash")
	require.True(t, ok)
	assert.Same(t, bare, got, "a provider-prefixed name falls back to the bare normalized key")

	got, ok = LookupProfilePrice(prices, "  Z-AI/GLM-5.3-FLASH  ")
	require.True(t, ok)
	assert.Same(t, exact, got, "lookup trims and lowercases the raw key")

	_, ok = LookupProfilePrice(prices, "missing-model")
	assert.False(t, ok)
	_, ok = LookupProfilePrice(nil, "glm-5.3-flash")
	assert.False(t, ok)
}

func TestLoadOrganizationPolicies_FreePriceAndScopedCatalog(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0},"org/model":{"input_cost_per_token":0.5,"cache_read_input_tokens_free":true}}`),
		ModelMappings:   map[string]string{"org/model": "route-b"},
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-1")
	require.True(t, ok)

	catalog := manager.GetAllModelsScopedForOrganization(scope.PublicContext(), policy)

	assert.Equal(t, []string{"alias/a", "org/model", "public/a"}, responseModelIDs(catalog),
		"the public alias is priced through its canonical target and stays in the catalog")
	resolution, err := manager.ResolveOrganizationModel(policy, "org/model")
	require.NoError(t, err)
	assert.Equal(t, "org/model", resolution.PublicModelID)
	assert.Equal(t, "route-b", resolution.CanonicalModelID)
	assert.Equal(t, "route-b", resolution.ModelID)
	assert.Equal(t, "org/model", resolution.PriceModelID)
	require.NotNil(t, resolution.ModelPrice)
	assert.True(t, resolution.ModelPrice.CacheReadInputTokensFree)
}

func TestOrganizationPolicyAcceptsExternalModel(t *testing.T) {
	manager := testPolicyManager()
	manager.SetExternalModelIDs([]string{"runway/gen4.5"})
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-video",
		PriceProfileID:  "profile-video",
		ModelPricesLink: writePolicyPrices(t, `{"runway/gen4.5":{"output_cost_per_video_per_second":1.25}}`),
		AllowlistSet:    true,
		ModelAllowlist:  []string{"runway/gen4.5"},
	}}, manager, validPolicyOptions())
	require.NoError(t, err)
	policy, ok := registry.Policy("org-video")
	require.True(t, ok)

	resolution, err := manager.ResolveOrganizationModelScoped(policy, "runway/gen4.5", scope.PublicContext())
	require.NoError(t, err)
	assert.Equal(t, "runway/gen4.5", resolution.ModelID)
	require.NotNil(t, resolution.ModelPrice)
	assert.Equal(t, 1.25, resolution.ModelPrice.OutputCostPerVideoPerSecond)
	assert.Equal(
		t,
		[]string{"runway/gen4.5"},
		responseModelIDs(manager.GetAllModelsScopedForOrganization(scope.PublicContext(), policy)),
	)
}

func TestOrganizationPolicy_DisableAutoCacheControl(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{
		{
			// No price profile: the "default catalog" construction branch.
			OrganizationID:          "org-no-pricing",
			DisableAutoCacheControl: true,
		},
		{
			// A price profile: the other construction branch.
			OrganizationID:          "org-priced",
			PriceProfileID:          "profile-priced",
			ModelPricesLink:         writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0.001}}`),
			DisableAutoCacheControl: true,
		},
		{
			OrganizationID: "org-default",
		},
	}, manager, validPolicyOptions())
	require.NoError(t, err)

	noPricing, ok := registry.Policy("org-no-pricing")
	require.True(t, ok)
	assert.True(t, noPricing.DisablesAutoCacheControl())

	priced, ok := registry.Policy("org-priced")
	require.True(t, ok)
	assert.True(t, priced.DisablesAutoCacheControl())

	defaultPolicy, ok := registry.Policy("org-default")
	require.True(t, ok)
	assert.False(t, defaultPolicy.DisablesAutoCacheControl())

	var nilPolicy *OrganizationPolicy
	assert.False(t, nilPolicy.DisablesAutoCacheControl())
}

// TestOrganizationPolicy_VATIncluded: vat_included is the organization's own
// tax treatment, not a property of a price profile, so it must work through
// both LoadOrganizationPolicies construction branches (no price profile and
// a priced one) the same way DisableAutoCacheControl does above.
func TestOrganizationPolicy_VATIncluded(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{
		{
			// No price profile: the "default catalog" construction branch.
			OrganizationID: "org-no-pricing",
			VATIncluded:    true,
		},
		{
			// A price profile: the other construction branch.
			OrganizationID:  "org-priced",
			PriceProfileID:  "profile-priced-vat",
			ModelPricesLink: writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0.001}}`),
			VATIncluded:     true,
		},
		{
			OrganizationID: "org-default",
		},
	}, manager, validPolicyOptions())
	require.NoError(t, err)

	noPricing, ok := registry.Policy("org-no-pricing")
	require.True(t, ok)
	assert.True(t, noPricing.IncludesVAT())

	priced, ok := registry.Policy("org-priced")
	require.True(t, ok)
	assert.True(t, priced.IncludesVAT())

	defaultPolicy, ok := registry.Policy("org-default")
	require.True(t, ok)
	assert.False(t, defaultPolicy.IncludesVAT())

	var nilPolicy *OrganizationPolicy
	assert.False(t, nilPolicy.IncludesVAT())
}

func TestOrganizationPolicy_DisableForceStreamForTTFT(t *testing.T) {
	manager := testPolicyManager()
	registry, err := LoadOrganizationPolicies([]config.OrganizationPolicyConfig{
		{
			// No price profile: the "default catalog" construction branch.
			OrganizationID:            "org-no-pricing",
			DisableForceStreamForTTFT: true,
		},
		{
			// A price profile: the other construction branch.
			OrganizationID:            "org-priced",
			PriceProfileID:            "profile-priced",
			ModelPricesLink:           writePolicyPrices(t, `{"public/a":{"input_cost_per_token":0.001}}`),
			DisableForceStreamForTTFT: true,
		},
		{
			OrganizationID: "org-default",
		},
	}, manager, validPolicyOptions())
	require.NoError(t, err)

	noPricing, ok := registry.Policy("org-no-pricing")
	require.True(t, ok)
	assert.True(t, noPricing.DisablesForceStreamForTTFT())

	priced, ok := registry.Policy("org-priced")
	require.True(t, ok)
	assert.True(t, priced.DisablesForceStreamForTTFT())

	defaultPolicy, ok := registry.Policy("org-default")
	require.True(t, ok)
	assert.False(t, defaultPolicy.DisablesForceStreamForTTFT())

	var nilPolicy *OrganizationPolicy
	assert.False(t, nilPolicy.DisablesForceStreamForTTFT())
}
