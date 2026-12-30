package proxy

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type organizationPolicyTestDB struct {
	litellmdb.NoopManager
	tokens map[string]*dbmodels.TokenInfo
	// mu guards logs: vision describe calls log spend from parallel goroutines.
	mu   sync.Mutex
	logs []*dbmodels.SpendLogEntry
}

func (d *organizationPolicyTestDB) IsEnabled() bool           { return true }
func (d *organizationPolicyTestDB) IsHealthy() bool           { return true }
func (d *organizationPolicyTestDB) SpendLoggingEnabled() bool { return true }

func (d *organizationPolicyTestDB) ValidateToken(_ context.Context, rawToken string) (*dbmodels.TokenInfo, error) {
	info := d.tokens[rawToken]
	if info == nil {
		return nil, litellmdb.ErrTokenNotFound
	}
	return info.Clone(), nil
}

func (d *organizationPolicyTestDB) LogSpend(entry *dbmodels.SpendLogEntry) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.logs = append(d.logs, entry)
	return nil
}

func writeProxyPolicyPrices(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "prices.json")
	require.NoError(t, os.WriteFile(path, []byte(body), 0600))
	return path
}

func newOrganizationPolicyProxy(t *testing.T, upstreamURL string, db *organizationPolicyTestDB, policies []config.OrganizationPolicyConfig) *Proxy {
	t.Helper()
	credential := config.CredentialConfig{
		Name: "provider", Type: config.ProviderTypeOpenAI, BaseURL: upstreamURL, APIKey: "provider-key", RPM: 100, TPM: 10000,
	}
	return newOrganizationPolicyProxyWithCredential(t, db, policies, credential)
}

func newOrganizationPolicyProxyWithCredential(
	t *testing.T,
	db *organizationPolicyTestDB,
	policies []config.OrganizationPolicyConfig,
	credential config.CredentialConfig,
) *Proxy {
	t.Helper()
	logger := testhelpers.NewTestLogger()
	manager := routermodels.New(logger, 100, []config.ModelRPMConfig{
		{Name: "route-a", Credential: credential.Name},
		{Name: "route-b", Credential: credential.Name},
	})
	manager.SetModelAliases(map[string]string{"public/shared": "route-a"})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	manager.SetCredentials([]config.CredentialConfig{credential})
	registry, err := routermodels.LoadOrganizationPolicies(policies, manager, routermodels.OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled:      true,
		LiteLLMDBRequired:     true,
		DisableSpendLogsWrite: false,
	})
	require.NoError(t, err)

	builder := NewTestProxyBuilder().WithCredentials(credential).WithMasterKey("master-key")
	builder.config.ModelManager = manager
	builder.config.OrganizationPolicies = registry
	prx := builder.Build()
	prx.LiteLLMDB = db
	return prx
}

func TestOrganizationPolicy_ShadowMappingUsesExactPriceAndMetadata(t *testing.T) {
	var calls atomic.Int32
	var upstreamModel string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		upstreamModel, _ = body["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"route-b","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1"},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.001,"output_cost_per_token":0.002}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, int32(1), calls.Load())
	assert.Equal(t, "route-b", upstreamModel)
	require.Len(t, db.logs, 1)
	log := db.logs[0]
	assert.Equal(t, "route-b", log.Model)
	assert.Equal(t, "route-b", log.ModelGroup)
	assert.Equal(t, "provider:route-b", log.ModelID)
	assert.Equal(t, "org-1", log.OrganizationID)
	var metadata map[string]any
	require.NoError(t, json.Unmarshal([]byte(log.Metadata), &metadata))
	spendMetadata := metadata["spend_logs_metadata"].(map[string]any)
	assert.Equal(t, "public/shared", spendMetadata["public_model_name"])
	assert.Equal(t, "route-b", spendMetadata["canonical_model_name"])
	assert.Equal(t, "profile-1", spendMetadata["billing_profile_id"])
	assert.Equal(t, "public/shared", spendMetadata["billing_price_model_name"])
	assert.Equal(t, "org-1", spendMetadata["billing_organization_id"])
	assert.NotEmpty(t, spendMetadata["billing_profile_sha256"])

	// The same public alias retains its organization route and base input price
	// when a team negotiates only its output rate.
	db.tokens["team-token"] = &dbmodels.TokenInfo{Token: "team-hash", TeamID: "team", TeamOrganizationID: "org-1"}
	prx.priceRegistry = routermodels.NewModelPriceRegistry()
	_, err := prx.priceRegistry.LoadPriceDocument(writeProxyPolicyPrices(t, `{"$overrides":{"teams":{"team":{"public/shared":{"output_cost_per_token":0}}}}}`))
	require.NoError(t, err)
	req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer team-token")
	w = httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.Len(t, db.logs, 2)
	assert.InDelta(t, 0.020, db.logs[0].Spend, 1e-9)
	assert.InDelta(t, 0.010, db.logs[1].Spend, 1e-9)
	assert.Equal(t, "route-b", db.logs[1].Model)

}

// TestOrganizationPolicy_MappingPricesFromTargetProfileKey: a mapped request
// is priced by the organization's profile row for its target (canonical /
// routed / real ID) when the public ID itself has no row, mirroring the
// default price registry's candidate lookup.
func TestOrganizationPolicy_MappingPricesFromTargetProfileKey(t *testing.T) {
	var calls atomic.Int32
	var upstreamModel string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		upstreamModel, _ = body["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"route-b","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1"},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"route-b":{"input_cost_per_token":0.001,"output_cost_per_token":0.002}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), calls.Load())
	assert.Equal(t, "route-b", upstreamModel)
	require.Len(t, db.logs, 1)
	assert.Equal(t, "route-b", db.logs[0].Model)
	assert.InDelta(t, 0.02, db.logs[0].Spend, 1e-9)
	var metadata map[string]any
	require.NoError(t, json.Unmarshal([]byte(db.logs[0].Metadata), &metadata))
	spendMetadata := metadata["spend_logs_metadata"].(map[string]any)
	// billing_price_model_name records the tariff row that actually priced the
	// request, not the client-facing alias: this profile keys the price as
	// "route-b".
	assert.Equal(t, "route-b", spendMetadata["billing_price_model_name"])
}

func TestOrganizationPolicy_MissingPriceRejectsBeforeProvider(t *testing.T) {
	monitoring.RequestsTotal.Reset()
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1"},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"unrelated-model":{"input_cost_per_token":0.001}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}})
	handler := &recordingHandler{}
	prx.logger = slog.New(handler)
	prx.metrics = monitoring.New(true)

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusServiceUnavailable, w.Code)
	assert.Equal(t, int32(0), calls.Load())
	assert.Empty(t, db.logs)

	var logged bool
	for _, record := range handler.records {
		if record.Message != "Organization model pricing unavailable" {
			continue
		}
		logged = true
		assert.Equal(t, slog.LevelError, record.Level)
		org, ok := handler.attr(record, "organization_id")
		require.True(t, ok)
		assert.Equal(t, "org-1", org)
		profile, ok := handler.attr(record, "price_profile_id")
		require.True(t, ok)
		assert.Equal(t, "profile-1", profile)
		model, ok := handler.attr(record, "model")
		require.True(t, ok)
		assert.Equal(t, "public/shared", model)
	}
	assert.True(t, logged, "the 503 must be logged with organization, profile and model context")
	assert.Equal(t, 1.0, testutil.ToFloat64(monitoring.RequestsTotal.WithLabelValues("", "public/shared", "/v1/chat/completions", "503")),
		"the 503 must be counted in RequestsTotal")
}

// TestOrganizationPolicy_ProviderPrefixedModelUsesNormalizedProfilePrice
// covers the incident shape: a profile keyed by bare model names (like the
// default price list) must price a provider-prefixed public model ID such as
// "z-ai/glm-5.3-flash" via its normalized name "glm-5.3-flash".
func TestOrganizationPolicy_ProviderPrefixedModelUsesNormalizedProfilePrice(t *testing.T) {
	var calls atomic.Int32
	var upstreamModel string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		upstreamModel, _ = body["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"z-ai/glm-5.3-flash","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1"},
	}}
	credential := config.CredentialConfig{
		Name: "provider", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "provider-key", RPM: 100, TPM: 10000,
	}
	logger := testhelpers.NewTestLogger()
	manager := routermodels.New(logger, 100, []config.ModelRPMConfig{{Name: "z-ai/glm-5.3-flash", Credential: credential.Name}})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	manager.SetCredentials([]config.CredentialConfig{credential})
	registry, err := routermodels.LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"glm-5.3-flash":{"input_cost_per_token":0.001,"output_cost_per_token":0.002}}`),
	}}, manager, routermodels.OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled:      true,
		LiteLLMDBRequired:     true,
		DisableSpendLogsWrite: false,
	})
	require.NoError(t, err)
	builder := NewTestProxyBuilder().WithCredentials(credential).WithMasterKey("master-key")
	builder.config.ModelManager = manager
	builder.config.OrganizationPolicies = registry
	prx := builder.Build()
	prx.LiteLLMDB = db

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"z-ai/glm-5.3-flash","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), calls.Load())
	assert.Equal(t, "z-ai/glm-5.3-flash", upstreamModel)
	require.Len(t, db.logs, 1)
	assert.InDelta(t, 0.02, db.logs[0].Spend, 1e-9)
	var metadata map[string]any
	require.NoError(t, json.Unmarshal([]byte(db.logs[0].Metadata), &metadata))
	spendMetadata := metadata["spend_logs_metadata"].(map[string]any)
	assert.Equal(t, "glm-5.3-flash", spendMetadata["billing_price_model_name"],
		"billing_price_model_name records the matched tariff row key, not the provider-prefixed public ID")
}

func TestOrganizationPolicy_ACLDenialPrecedesMissingPrice(t *testing.T) {
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1", Models: []string{"other"}},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"route-b":{"input_cost_per_token":0.001}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}})
	prx.strictAllTeamModelsACL = true

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusForbidden, w.Code)
	assert.Equal(t, int32(0), calls.Load())
	assert.Empty(t, db.logs)
}

func TestOrganizationPolicy_DanglingConfiguredIdentityRejectsBeforeProvider(t *testing.T) {
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", DirectOrganizationDangling: true},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.001}}`),
	}})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusForbidden, w.Code)
	assert.Equal(t, int32(0), calls.Load())
	assert.Empty(t, db.logs)
}

func TestOrganizationPolicy_TeamFallbackSetsAccountingOrganization(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"route-a","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", TeamID: "team-1", TeamOrganizationID: "org-team"},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-team",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.001}}`),
	}})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, db.logs, 1)
	assert.Equal(t, "org-team", db.logs[0].OrganizationID)
}

func TestOrganizationPolicy_DirectOrganizationTakesPrecedenceOverTeam(t *testing.T) {
	var upstreamModel string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		upstreamModel, _ = body["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"route-b","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`))
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {
			Token:                "token-hash",
			UserID:               "user-1",
			TeamID:               "team-1",
			DirectOrganizationID: "org-direct",
			OrganizationID:       "org-direct",
			TeamOrganizationID:   "org-team",
		},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{
		{
			OrganizationID:  "org-direct",
			PriceProfileID:  "profile-direct",
			ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.001}}`),
			ModelMappings:   map[string]string{"public/shared": "route-b"},
		},
		{
			OrganizationID:  "org-team",
			PriceProfileID:  "profile-team",
			ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.002}}`),
			ModelMappings:   map[string]string{"public/shared": "route-a"},
		},
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "route-b", upstreamModel)
	require.Len(t, db.logs, 1)
	assert.Equal(t, "org-direct", db.logs[0].OrganizationID)
}

func TestOrganizationPolicy_AddsCandidateSetACL(t *testing.T) {
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1", Models: []string{"public/shared"}},
	}}
	prx := newOrganizationPolicyProxy(t, "http://provider.example", db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.001}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}})
	prx.strictAllTeamModelsACL = true

	assert.True(t, prx.isAnyModelAllowedForToken(db.tokens["token"], []string{"public/shared", "route-b", "route-b"}))
	assert.False(t, prx.isAnyModelAllowedForToken(db.tokens["token"], []string{"route-b", "route-b", "route-b"}))
}

func TestOrganizationPolicy_FrozenPriceSurvivesDefaultRegistryChange(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	policy := &routermodels.OrganizationPolicy{
		OrganizationID: "org-1", PriceProfileID: "profile-1", ProfileSHA256: "sha",
	}
	price := &routermodels.ModelPrice{InputCostPerToken: 0.001}
	logCtx := &RequestLogContext{
		OrganizationPolicy:   policy,
		PublicModelID:        "public/shared",
		ModelID:              "route-b",
		RealModelID:          "route-b",
		PriceModelID:         "public/shared",
		ModelPrice:           price,
		billingPriceResolved: true,
		billingPriceModelID:  "public/shared",
		billingPrice:         price,
	}
	registry := routermodels.NewModelPriceRegistry()
	registry.Update(map[string]*routermodels.ModelPrice{"route-b": {InputCostPerToken: 9}})
	prx.priceRegistry = registry

	resolvedID, resolved, _ := prx.resolveRetryBillingPrice(logCtx, "public/shared", "route-b", "route-b")

	assert.Equal(t, "public/shared", resolvedID)
	assert.Same(t, price, resolved)
}

func TestOrganizationPolicy_DefaultPriceUsesGlobalAliasAndRefresh(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		assert.Equal(t, "route-a", body["model"])
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"route-a","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	}))
	defer upstream.Close()
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1"},
	}}
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID: "org-1", CredentialDenylist: []string{"other-provider"},
	}})
	for _, rate := range []float64{0.001, 0.002} {
		setTestModelPrice(prx, "route-a", &routermodels.ModelPrice{InputCostPerToken: rate, OutputCostPerToken: rate})
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
		req.Header.Set("Authorization", "Bearer token")
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, req)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		require.NotEmpty(t, db.logs)
		entry := db.logs[len(db.logs)-1]
		assert.InDelta(t, 15*rate, entry.Spend, 1e-12)
		assert.Equal(t, "org-1", entry.OrganizationID)
		var metadata map[string]any
		require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &metadata))
		spendMetadata := metadata["spend_logs_metadata"].(map[string]any)
		assert.Equal(t, "org-1", spendMetadata["billing_organization_id"])
		assert.NotContains(t, spendMetadata, "billing_profile_id")
		assert.NotContains(t, spendMetadata, "billing_profile_sha256")
	}
	require.Len(t, db.logs, 2)
	policy, _ := prx.organizationPolicies.Load().Policy("org-1")
	logCtx := &RequestLogContext{OrganizationPolicy: policy}
	_, retryPrice, _ := prx.resolveRetryBillingPrice(logCtx, "public/shared", "route-a", "route-a")
	require.NotNil(t, retryPrice)
	assert.Equal(t, 0.002, retryPrice.InputCostPerToken)

	prx.strictAllTeamModelsACL = true
	db.tokens["token"].Models = []string{"route-b"}
	assert.False(t, prx.IsOrganizationModelAllowedForToken(db.tokens["token"], policy, "public/shared"))
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	assert.Equal(t, http.StatusForbidden, w.Code)
	require.Len(t, db.logs, 2)
}

func TestOrganizationPolicy_InvisibleTargetRejectsBeforePriceAndProvider(t *testing.T) {
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {
			Token:                "token-hash",
			UserID:               "user-1",
			KeyName:              "scope-b",
			DirectOrganizationID: "org-1",
			OrganizationID:       "org-1",
		},
	}}
	credential := config.CredentialConfig{
		Name: "provider", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "provider-key",
		RPM: 100, TPM: 10000, Scopes: []string{"scope-a"},
	}
	prx := newOrganizationPolicyProxyWithCredential(t, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.001}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}}, credential)

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"public/shared","messages":[]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	assert.Equal(t, http.StatusNotFound, w.Code)
	assert.Equal(t, int32(0), calls.Load())
	assert.Empty(t, db.logs)
}

func stringsReader(value string) *strings.Reader {
	return strings.NewReader(value)
}

// TestOrganizationPolicy_HotSwapViaSetOrganizationPolicies: the registry
// must be swappable on a live Proxy without reconstructing it -- today's
// behavior (a plain pointer set once at New) would need a restart to pick
// up a changed or newly added organization policy.
func TestOrganizationPolicy_HotSwapViaSetOrganizationPolicies(t *testing.T) {
	credential := config.CredentialConfig{
		Name: "provider", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream.invalid", APIKey: "provider-key", RPM: 100, TPM: 10000,
	}
	manager := routermodels.New(testhelpers.NewTestLogger(), 100, []config.ModelRPMConfig{
		{Name: "route-a", Credential: credential.Name},
	})
	manager.SetModelAliases(map[string]string{"public/shared": "route-a"})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	manager.SetCredentials([]config.CredentialConfig{credential})

	builder := NewTestProxyBuilder().WithCredentials(credential).WithMasterKey("master-key")
	builder.config.ModelManager = manager
	prx := builder.Build() // no OrganizationPolicies set: the registry starts nil

	info := &dbmodels.TokenInfo{DirectOrganizationID: "org-1"}
	policy, dangling := prx.OrganizationPolicyForTokenInfo(info)
	require.False(t, dangling)
	require.Nil(t, policy, "expected no policy before any registry has been set")

	registry, err := routermodels.LoadOrganizationPolicies([]config.OrganizationPolicyConfig{
		{OrganizationID: "org-1"},
	}, manager, routermodels.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true})
	require.NoError(t, err)

	prx.SetOrganizationPolicies(registry)

	policy, orgID, dangling := prx.effectiveOrganizationPolicy(info)
	require.False(t, dangling)
	require.NotNil(t, policy, "expected the policy installed by SetOrganizationPolicies, with no restart")
	assert.Equal(t, "org-1", orgID)
}

// recordingHandler captures every log record's level and message, so a test
// can assert on what was logged without depending on text formatting.
type recordingHandler struct {
	records []slog.Record
}

func (h *recordingHandler) Enabled(context.Context, slog.Level) bool { return true }
func (h *recordingHandler) Handle(_ context.Context, r slog.Record) error {
	h.records = append(h.records, r)
	return nil
}
func (h *recordingHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *recordingHandler) WithGroup(string) slog.Handler      { return h }

func (h *recordingHandler) attr(r slog.Record, key string) (string, bool) {
	var value string
	var found bool
	r.Attrs(func(a slog.Attr) bool {
		if a.Key == key {
			value = a.Value.String()
			found = true
			return false
		}
		return true
	})
	return value, found
}

// TestLogPriceShadowComparison: shadow mode must only ever read and log --
// it must never change what a request is billed -- and must stay silent
// outside shadow mode or without both stores wired.
func TestEffectiveOrganizationPrice(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "profile-1"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}

	t.Run("silent when rollout is off", func(t *testing.T) {
		handler := &recordingHandler{}
		store := routermodels.NewPriceProfileStore()
		store.Replace(map[string]routermodels.PriceProfileVersion{
			"profile-1": {Prices: map[string]*routermodels.ModelPrice{"public/a": {InputCostPerToken: 2}}},
		})
		rollout := routermodels.NewRolloutStore() // defaults to off
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

		got, _ := prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)
		assert.Empty(t, handler.records)
		assert.Same(t, filePrice, got, "off must never bill from the DB source even though one is available")
	})

	t.Run("silent without a price profile store", func(t *testing.T) {
		handler := &recordingHandler{}
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: nil, rolloutStore: rollout}

		got, _ := prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)
		assert.Empty(t, handler.records)
		assert.Same(t, filePrice, got)
	})

	t.Run("warns when file and DB prices disagree", func(t *testing.T) {
		handler := &recordingHandler{}
		store := routermodels.NewPriceProfileStore()
		// Version distinguishes this scenario's cachedModelPricesEqual key from the
		// other subtests sharing policy/profile-1/model "public/a" below.
		store.Replace(map[string]routermodels.PriceProfileVersion{
			"profile-1": {Version: "v-disagree", Prices: map[string]*routermodels.ModelPrice{"public/a": {InputCostPerToken: 2}}},
		})
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

		got, _ := prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)
		assert.Same(t, filePrice, got, "shadow must never bill from the DB source, even on a disagreement")

		require.Len(t, handler.records, 1)
		assert.Equal(t, slog.LevelWarn, handler.records[0].Level)
		assert.Contains(t, handler.records[0].Message, "disagree")
		modelID, ok := handler.attr(handler.records[0], "model_id")
		require.True(t, ok)
		assert.Equal(t, "public/a", modelID)
	})

	t.Run("debug-logs when file and DB prices agree", func(t *testing.T) {
		handler := &recordingHandler{}
		store := routermodels.NewPriceProfileStore()
		store.Replace(map[string]routermodels.PriceProfileVersion{
			"profile-1": {Version: "v-agree", Prices: map[string]*routermodels.ModelPrice{"public/a": filePrice}},
		})
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

		prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)

		require.Len(t, handler.records, 1)
		assert.Equal(t, slog.LevelDebug, handler.records[0].Level)
		assert.Contains(t, handler.records[0].Message, "agree")
	})

	// A nil map (the file price never set tool_cost_per_call) and an
	// explicit empty map (the DB payload set it to {}) bill identically --
	// reflect.DeepEqual would treat them as different and log a false
	// disagreement on every request for this model.
	t.Run("matches a normalized profile key in shadow", func(t *testing.T) {
		handler := &recordingHandler{}
		store := routermodels.NewPriceProfileStore()
		store.Replace(map[string]routermodels.PriceProfileVersion{
			"profile-1": {Version: "v-normalized", Prices: map[string]*routermodels.ModelPrice{"glm-5.3-flash": filePrice}},
		})
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

		got, _ := prx.effectiveOrganizationPrice(t.Context(), policy, "", "z-ai/glm-5.3-flash", filePrice)

		assert.Same(t, filePrice, got, "shadow must never bill from the DB source")
		require.Len(t, handler.records, 1)
		assert.Equal(t, slog.LevelDebug, handler.records[0].Level, "a provider-prefixed ID priced by its bare profile key must agree, not warn missing")
		assert.Contains(t, handler.records[0].Message, "agree")
	})

	t.Run("nil and empty maps are not a disagreement", func(t *testing.T) {
		handler := &recordingHandler{}
		filePriceNilMap := &routermodels.ModelPrice{InputCostPerToken: 1, ToolCostPerCall: nil}
		dbPriceEmptyMap := &routermodels.ModelPrice{InputCostPerToken: 1, ToolCostPerCall: map[string]float64{}}
		store := routermodels.NewPriceProfileStore()
		store.Replace(map[string]routermodels.PriceProfileVersion{
			"profile-1": {Version: "v-nil-empty", Prices: map[string]*routermodels.ModelPrice{"public/a": dbPriceEmptyMap}},
		})
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

		prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePriceNilMap)

		require.Len(t, handler.records, 1)
		assert.Equal(t, slog.LevelDebug, handler.records[0].Level, "a nil vs. empty map must not be reported as a disagreement")
		assert.Contains(t, handler.records[0].Message, "agree")
	})

	t.Run("warns when the DB has no profile at all", func(t *testing.T) {
		handler := &recordingHandler{}
		store := routermodels.NewPriceProfileStore() // no profiles at all
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

		prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)

		require.Len(t, handler.records, 1)
		assert.Equal(t, slog.LevelWarn, handler.records[0].Level)
		assert.Contains(t, handler.records[0].Message, "no DB price")
	})

	t.Run("warns when the profile exists but not this model", func(t *testing.T) {
		handler := &recordingHandler{}
		store := routermodels.NewPriceProfileStore()
		store.Replace(map[string]routermodels.PriceProfileVersion{
			"profile-1": {Version: "v1", Prices: map[string]*routermodels.ModelPrice{"public/other": {InputCostPerToken: 1}}},
		})
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})
		prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

		prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)

		require.Len(t, handler.records, 1)
		assert.Equal(t, slog.LevelWarn, handler.records[0].Level)
		assert.Contains(t, handler.records[0].Message, "no DB price for this model")
	})
}

// TestLogPriceShadowComparison_WarnsOnceThenAgainOnANewDBVersion: one
// mismatched or not-yet-migrated profile must not flood the logs with a
// warning on every request for the whole 24-48h shadow window -- the same
// dedup discipline missingPriceReferenceWarnings already applies in
// billing_price.go. A new DB profile version (a real change, not a repeat)
// must still get its own fresh warning.
func TestEffectiveOrganizationPrice_WarnsOnceThenAgainOnANewDBVersion(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{OrganizationID: "org-dedup", PriceProfileID: "dedup-profile"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}
	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})

	store := routermodels.NewPriceProfileStore()
	store.Replace(map[string]routermodels.PriceProfileVersion{
		"dedup-profile": {Version: "v1", Prices: map[string]*routermodels.ModelPrice{"public/a": {InputCostPerToken: 2}}},
	})
	handler := &recordingHandler{}
	prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

	prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)
	prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)
	prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)
	require.Len(t, handler.records, 1, "the same disagreement must warn only once across repeated requests")
	assert.Contains(t, handler.records[0].Message, "(logged once)")

	// A new DB version is a real change -- even if the disagreement persists,
	// it must get a fresh warning, not be swallowed by the old key.
	store.Replace(map[string]routermodels.PriceProfileVersion{
		"dedup-profile": {Version: "v2", Prices: map[string]*routermodels.ModelPrice{"public/a": {InputCostPerToken: 3}}},
	})
	prx.effectiveOrganizationPrice(t.Context(), policy, "", "public/a", filePrice)
	require.Len(t, handler.records, 2, "a new DB profile version must produce a fresh warning")
}

// TestEffectiveOrganizationPrice_Full: once the prices rollout stage is
// "full", every request bills from the DB-sourced price profile instead of
// the file-sourced one -- the first behavior change any rollout stage
// actually makes (shadow and canary-miss both still bill from file).
func TestEffectiveOrganizationPrice_Full(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "profile-1"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}
	dbPrice := &routermodels.ModelPrice{InputCostPerToken: 2}
	store := routermodels.NewPriceProfileStore()
	store.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v1", SHA256: "db-sha", Prices: map[string]*routermodels.ModelPrice{"public/a": dbPrice}},
	})
	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutFull}, routermodels.Rollout{})
	handler := &recordingHandler{}
	prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

	got, source := prx.effectiveOrganizationPrice(t.Context(), policy, "any-key", "public/a", filePrice)

	assert.Same(t, dbPrice, got, "full must bill from the DB source")
	assert.Equal(t, priceSourceDB, source.Source)
	assert.Equal(t, "v1", source.Version)
	assert.Equal(t, "db-sha", source.SHA256, "the identity recorded on the request must be the DB payload's own digest")
	assert.Empty(t, handler.records, "full billing from a model the DB has a price for logs nothing")
}

// TestEffectiveOrganizationPrice_FullNormalizedProfileKey: a DB profile keyed
// by bare model names must bill a provider-prefixed public ID via the
// normalized lookup instead of falling back to the file tariff.
func TestEffectiveOrganizationPrice_FullNormalizedProfileKey(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "profile-1"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}
	dbPrice := &routermodels.ModelPrice{InputCostPerToken: 2}
	store := routermodels.NewPriceProfileStore()
	store.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v1", SHA256: "db-sha", Prices: map[string]*routermodels.ModelPrice{"glm-5.3-flash": dbPrice}},
	})
	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutFull}, routermodels.Rollout{})
	handler := &recordingHandler{}
	prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

	got, source := prx.effectiveOrganizationPrice(t.Context(), policy, "any-key", "z-ai/glm-5.3-flash", filePrice)

	assert.Same(t, dbPrice, got, "a provider-prefixed public ID must find the bare DB profile key")
	assert.Equal(t, priceSourceDB, source.Source)
	assert.True(t, source.Live)
	assert.Empty(t, handler.records)
}

// TestEffectiveOrganizationPrice_FullFallsBackToFileWhenDBHasNoPrice: a
// model the DB profile doesn't have yet (migration in progress) must still
// bill -- from the file source -- rather than go unpriced, with a
// deduplicated warning so the operator can find what's not migrated yet.
func TestEffectiveOrganizationPrice_FullFallsBackToFileWhenDBHasNoPrice(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "profile-1"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}
	store := routermodels.NewPriceProfileStore()
	store.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*routermodels.ModelPrice{"public/other": {InputCostPerToken: 2}}},
	})
	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutFull}, routermodels.Rollout{})
	handler := &recordingHandler{}
	prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

	got, _ := prx.effectiveOrganizationPrice(t.Context(), policy, "any-key", "public/a", filePrice)

	assert.Same(t, filePrice, got, "a model missing from the DB profile must still bill, from the file source")
	require.Len(t, handler.records, 1)
	assert.Equal(t, slog.LevelWarn, handler.records[0].Level)
	assert.Contains(t, handler.records[0].Message, "billing from file")
}

// TestEffectiveOrganizationPrice_CanaryIsStableAndProportional: canary must
// bucket a stable fraction of keys onto the DB source (same guarantee
// Rollout.UseDB's own unit test already covers in internal/models) and must
// leave the rest on the file source, applied through the full
// effectiveOrganizationPrice path.
func TestEffectiveOrganizationPrice_CanaryIsStableAndProportional(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "profile-1"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}
	dbPrice := &routermodels.ModelPrice{InputCostPerToken: 2}
	store := routermodels.NewPriceProfileStore()
	store.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*routermodels.ModelPrice{"public/a": dbPrice}},
	})
	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutCanary, DBPercentBP: 5000}, routermodels.Rollout{})
	prx := &Proxy{logger: slog.New(&recordingHandler{}), priceProfileStore: store, rolloutStore: rollout}

	fromDB := 0
	const keys = 2000
	for i := range keys {
		key := fmt.Sprintf("key-%d", i)
		got, _ := prx.effectiveOrganizationPrice(t.Context(), policy, key, "public/a", filePrice)
		if got == dbPrice {
			fromDB++
		} else {
			require.Same(t, filePrice, got, "a canary-miss key must still bill from the file source")
		}
		// Stability: the same key must always land on the same source.
		again, _ := prx.effectiveOrganizationPrice(t.Context(), policy, key, "public/a", filePrice)
		require.Same(t, got, again, "key %q must not flap between sources across calls", key)
	}
	pct := float64(fromDB) / float64(keys)
	assert.InDelta(t, 0.5, pct, 0.1, "expected roughly 50%% of keys on the DB source at 5000bp")
}

// TestEffectiveOrganizationPrice_StaleDBProfileFallsBackToFile: a profile
// PriceProfileStore carried over because the latest sync could not refresh
// it (PriceProfileVersion.Stale) must not be billed during canary/full --
// it is last-known-good for diagnostics, not confirmation that it is still
// correct now. Billing must fall back to the file source instead of an
// indefinitely-old DB rate.
func TestEffectiveOrganizationPrice_StaleDBProfileFallsBackToFile(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "profile-1"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}
	store := routermodels.NewPriceProfileStore()
	// First sync: a usable profile.
	store.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*routermodels.ModelPrice{"public/a": {InputCostPerToken: 2}}},
	})
	// Second sync: this profile's current_version row is now unusable, so
	// the profile is omitted and the store marks it Stale (see
	// PriceProfileStore.Replace).
	store.Replace(map[string]routermodels.PriceProfileVersion{})

	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutFull}, routermodels.Rollout{})
	handler := &recordingHandler{}
	prx := &Proxy{logger: slog.New(handler), priceProfileStore: store, rolloutStore: rollout}

	got, source := prx.effectiveOrganizationPrice(t.Context(), policy, "any-key", "public/a", filePrice)

	assert.Same(t, filePrice, got, "a stale DB profile must not be billed; fall back to file")
	assert.Equal(t, priceSourceFile, source.Source)
	require.Len(t, handler.records, 1)
	assert.Equal(t, slog.LevelWarn, handler.records[0].Level)
	assert.Contains(t, handler.records[0].Message, "stale")
}

// TestEffectiveOrganizationPrice_DBOnlyOrgBaselineIsLabeledDBNotFile is a
// Qodo-flagged regression: a DB-only organization's baseline price (its
// policy snapshot, used whenever rollout isn't live-selecting the DB
// profile for this request) is itself DB-derived -- it must be labeled
// "db" with the snapshot's version/digest, not "file" with none, or spend
// metadata records a database organization's charge as if it had a file
// tariff.
func TestEffectiveOrganizationPrice_DBOnlyOrgBaselineIsLabeledDBNotFile(t *testing.T) {
	priceProfileStore := routermodels.NewPriceProfileStore()
	priceProfileStore.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v7", SHA256: "db-sha", Prices: map[string]*routermodels.ModelPrice{"public/a": {InputCostPerToken: 1}}},
	})
	manager := routermodels.New(slog.New(slog.DiscardHandler), 0, nil)
	built := routermodels.BuildDBOrganizationPolicies(
		map[string]queries.AirOrgPolicy{"org-1": {PriceProfileID: "profile-1"}},
		manager, priceProfileStore,
		routermodels.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true},
		slog.New(slog.DiscardHandler),
	)
	policy := built["org-1"]
	require.NotNil(t, policy, "sanity: the DB-only policy must have built")

	rollout := routermodels.NewRolloutStore() // zero value: off
	prx := &Proxy{logger: slog.New(slog.DiscardHandler), priceProfileStore: priceProfileStore, rolloutStore: rollout}

	filePrice, _ := policy.Price("public/a") // the policy's own snapshot -- what effectiveOrganizationPrice must return here
	got, source := prx.effectiveOrganizationPrice(t.Context(), policy, "any-key", "public/a", filePrice)

	assert.Same(t, filePrice, got, "rollout off must still bill from the policy's own (DB-derived) snapshot")
	assert.Equal(t, priceSourceDB, source.Source, "a DB-only organization's baseline must never be labeled \"file\"")
	assert.Equal(t, "v7", source.Version)
	assert.Equal(t, "db-sha", source.SHA256)
	assert.False(t, source.Live, "no live priceProfileStore lookup happened for this request -- billingPriceResolver must stay on the snapshot")
}

// TestBillingPriceResolver_DBOnlyOrgBaselineStaysOnTheSnapshot is the
// deeper half of the same Qodo-flagged regression: billingPriceResolver
// must not treat BillingPriceSource == "db" alone as license to re-query
// priceProfileStore live for an ImageGenerationToolModel reference. If it
// did, a DB-only organization's baseline request (rollout off/shadow/a
// canary miss) would resolve its base price from the policy's snapshot but
// its referenced price from whatever priceProfileStore holds right now --
// two different profile versions on one request, exactly the bug class
// TestOrganizationTariff_ImageToolReferenceFollowsTheWinningPriceSource
// already guards for canary/full's live lookup. BillingPriceLive is the
// guard for this baseline case.
func TestBillingPriceResolver_DBOnlyOrgBaselineStaysOnTheSnapshot(t *testing.T) {
	priceProfileStore := routermodels.NewPriceProfileStore()
	priceProfileStore.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v1", Prices: map[string]*routermodels.ModelPrice{
			"public/a":  {InputCostPerToken: 1, ImageGenerationToolModel: "org-image"},
			"org-image": {OutputCostPerImage: 5},
		}},
	})
	manager := routermodels.New(slog.New(slog.DiscardHandler), 0, nil)
	built := routermodels.BuildDBOrganizationPolicies(
		map[string]queries.AirOrgPolicy{"org-1": {PriceProfileID: "profile-1"}},
		manager, priceProfileStore,
		routermodels.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true},
		slog.New(slog.DiscardHandler),
	)
	policy := built["org-1"]
	require.NotNil(t, policy)

	// A later sync moves the live profile to a different org-image rate --
	// simulating the race the Live flag exists to prevent: if the
	// resolver read this live value instead of the policy's own snapshot,
	// it would get 50, not the snapshot's 5.
	priceProfileStore.Replace(map[string]routermodels.PriceProfileVersion{
		"profile-1": {Version: "v2", Prices: map[string]*routermodels.ModelPrice{
			"public/a":  {InputCostPerToken: 1, ImageGenerationToolModel: "org-image"},
			"org-image": {OutputCostPerImage: 50},
		}},
	})

	logCtx := testLogCtx(t)
	logCtx.OrganizationPolicy = policy
	logCtx.BillingPriceSource = priceSourceDB
	logCtx.BillingPriceLive = false // the baseline case this test is about
	logCtx.BillingProfileVersion = policy.ProfileVersion

	prx := &Proxy{logger: slog.New(slog.DiscardHandler), priceProfileStore: priceProfileStore}
	resolved := prx.billingPriceResolver(logCtx)("org-image")

	require.NotNil(t, resolved)
	assert.Equal(t, float64(5), resolved.OutputCostPerImage,
		"a non-live db baseline must resolve the reference from the policy's own snapshot (5), not a live priceProfileStore lookup (50)")
}

func TestYandexSearchPriceFromOrganization(t *testing.T) {
	rows, _, err := routermodels.DecodeStrictPriceProfile([]byte(`{"yandex-search":{"tool_cost_per_call":{"web_sync_day":0.007463529412,"web_sync_night":0.005597647059}}}`), "test")
	require.NoError(t, err)
	profiles := routermodels.NewPriceProfileStore()
	profiles.Replace(map[string]routermodels.PriceProfileVersion{"client": {Version: "v5", SHA256: "deadbeef", Prices: rows}})
	policies := routermodels.NewOrganizationPolicyStore()
	policies.Replace(map[string]*routermodels.OrganizationPolicy{"org": {OrganizationID: "org", PriceProfileID: "client"}})
	p := &Proxy{priceProfileStore: profiles}
	p.SetOrganizationPolicies(routermodels.MergeOrganizationPolicies(nil, policies))
	info := &dbmodels.TokenInfo{TeamOrganizationID: "org"}
	for _, org := range []string{"", "another"} {
		info.OrganizationID = org
		rejected, _, _, _ := p.YandexSearchPrice(info, "day")
		require.Zero(t, rejected)
	}
	info.OrganizationID = "org"
	usd, id, v, sha := p.YandexSearchPrice(info, "day")
	require.Equal(t, 0.007463529412, usd)
	require.Equal(t, "client", id)
	require.Equal(t, "v5", v)
	require.Equal(t, "deadbeef", sha)
	usd, _, _, _ = p.YandexSearchPrice(info, "night")
	require.Equal(t, 0.005597647059, usd)
	info.TeamDangling = true
	usd, _, _, _ = p.YandexSearchPrice(info, "day")
	require.Zero(t, usd)
	info.TeamDangling = false
	profiles.Replace(nil)
	usd, _, _, _ = p.YandexSearchPrice(info, "day")
	require.Zero(t, usd)
}

func TestYandexSearchStrictPrice(t *testing.T) {
	for _, raw := range []string{
		`{"yandex-search":{"tool_cost_per_call":{"web_sync_day":1}}}`,
		`{"yandex-search":{"tool_cost_per_call":{"web_sync_day":1,"web_sync_night":0}}}`,
		`{"chat":{"tool_cost_per_call":{"web_sync_day":1,"web_sync_night":1}}}`,
	} {
		_, _, err := routermodels.DecodeStrictPriceProfile([]byte(raw), "test")
		require.Error(t, err)
	}
}
