package models

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNew(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	manager := New(logger, 100, []config.ModelRPMConfig{})

	assert.NotNil(t, manager)
	assert.NotNil(t, manager.credentialModels)
	assert.NotNil(t, manager.allModels)
	assert.NotNil(t, manager.modelToCredentials)
}

func TestNew_WithStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100, TPM: 10000},
		{Name: "gpt-3.5-turbo", RPM: 200, TPM: 20000},
	}

	manager := New(logger, 50, staticModels)

	assert.NotNil(t, manager)
	assert.True(t, manager.IsEnabled())

	// Check that static models are loaded
	models := manager.GetAllModels()
	assert.Equal(t, 2, len(models.Data))
}

func TestGetAllModels_WithStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100},
		{Name: "gpt-3.5-turbo", RPM: 200},
	}
	manager := New(logger, 100, staticModels)

	result := manager.GetAllModels()

	assert.Equal(t, "list", result.Object)
	assert.Equal(t, 2, len(result.Data))
}

func TestGetAllModelsScoped_FiltersByCredentialScope(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	staticModels := []config.ModelRPMConfig{
		{Name: "shared-model"},
		{Name: "team-a-model", Credential: "team-a-cred"},
		{Name: "team-b-model", Credential: "team-b-cred"},
	}
	manager := New(logger, 100, staticModels)
	credentials := []config.CredentialConfig{
		{Name: "shared-cred", Type: config.ProviderTypeOpenAI},
		{Name: "team-a-cred", Type: config.ProviderTypeOpenAI, Scopes: []string{"team-a"}},
		{Name: "team-b-cred", Type: config.ProviderTypeOpenAI, Scopes: []string{"team-b"}},
	}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)

	resp := manager.GetAllModelsScoped(scope.NewContext([]string{"team-a"}, nil))
	ids := make([]string, 0, len(resp.Data))
	for _, model := range resp.Data {
		ids = append(ids, model.ID)
	}

	assert.ElementsMatch(t, []string{"shared-model", "team-a-model"}, ids)
}

func TestGetAllModelsScoped_ProjectsExplicitClientSurfaceAfterVisibility(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "backend-a", Credential: "team-a"},
		{Name: "backend-b", Credential: "team-b"},
	})
	manager.SetModelAliases(map[string]string{
		"public/a": "backend-a",
		"public/b": "backend-b",
	})
	manager.SetClientModelIDs([]string{"public/a", "public/b"})
	credentials := []config.CredentialConfig{
		{Name: "team-a", Type: config.ProviderTypeOpenAI, Scopes: []string{"team-a"}},
		{Name: "team-b", Type: config.ProviderTypeOpenAI, Scopes: []string{"team-b"}},
	}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)

	visibility := scope.NewContext([]string{"team-a"}, nil)
	assert.Equal(t, []string{"public/a"}, responseModelIDs(manager.GetAllModelsScoped(visibility)))
	assert.Equal(t, []string{"public/a"}, responseModelIDs(manager.GetAllModelsWithAccessGroupsScoped(visibility)))
}

func TestClientCatalogActivatesPublicAliasThroughCanonicalRouteAlias(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI}
	manager := New(logger, 100, []config.ModelRPMConfig{{
		Name:       "gpt-4.1",
		Credential: credential.Name,
	}})
	manager.SetModelAliases(map[string]string{"openai/gpt-4.1": "gpt-4.1"})
	manager.SetClientModelIDs([]string{"openai/gpt-4.1"})
	manager.SetPublicModelAliases(map[string]string{"gpt-4.1": "openai/gpt-4.1"})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})

	assert.Equal(t, []string{"gpt-4.1"}, responseModelIDs(manager.GetAllModels()))
	assert.Equal(t, []string{"gpt-4.1", "openai/gpt-4.1"}, responseModelIDs(manager.GetClientModels()))
	assert.True(t, manager.IsModelIDAllowedByScope("gpt-4.1", []string{"openai/gpt-4.1"}))
}

func TestAcceptedModelAliasRoutesWithoutDiscovery(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI}
	manager := New(logger, 100, []config.ModelRPMConfig{{
		Name:       "gpt-4.1",
		Credential: credential.Name,
	}})
	manager.SetModelAliases(map[string]string{"openai/gpt-4.1": "gpt-4.1"})
	manager.SetClientModelIDs([]string{"openai/gpt-4.1"})
	manager.SetAcceptedModelAliases(map[string]string{"legacy-gpt-4.1": "openai/gpt-4.1"})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})

	assert.True(t, manager.IsClientModelIDRoutable("legacy-gpt-4.1"))
	canonical, alias, err := manager.ResolvePublicModelAlias("legacy-gpt-4.1")
	assert.NoError(t, err)
	assert.True(t, alias)
	assert.Equal(t, "openai/gpt-4.1", canonical)
	assert.Equal(t, []string{"openai/gpt-4.1"}, responseModelIDs(manager.GetClientModels()))
}

func TestGetAllModelsWithAccessGroupsScoped_FiltersAliasesByScope(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "team-a-model", Credential: "team-a-cred"},
		{Name: "team-b-model", Credential: "team-b-cred"},
	})
	credentials := []config.CredentialConfig{
		{Name: "team-a-cred", Type: config.ProviderTypeOpenAI, Scopes: []string{"team-a"}},
		{Name: "team-b-cred", Type: config.ProviderTypeOpenAI, Scopes: []string{"team-b"}},
	}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)
	manager.SetModelAliases(map[string]string{
		"team-a-alias": "team-a-model",
		"team-b-alias": "team-b-model",
	})
	manager.SetPublicModelAliases(map[string]string{
		"team-a-public": "team-a-model",
		"team-b-public": "team-b-model",
	})

	visibility := scope.NewContext([]string{"team-a"}, nil)
	ids := responseModelIDs(manager.GetAllModelsWithAccessGroupsScoped(visibility))

	// Aliases inherit the scope visibility of their target: a team-a key must
	// not discover team-b models through either alias mechanism.
	assert.Equal(t, []string{"openai/team-a-model", "team-a-alias", "team-a-public"}, ids)
}

func TestSetClientModelIDsInvalidatesScopedCatalogCache(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "backend-a", Credential: "team-a"},
	})
	credentials := []config.CredentialConfig{
		{Name: "team-a", Type: config.ProviderTypeOpenAI},
	}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)
	manager.SetModelAliases(map[string]string{
		"public/a": "backend-a",
	})

	before := responseModelIDs(manager.GetAllModelsScoped(scope.AdminContext()))
	assert.Equal(t, []string{"backend-a", "public/a"}, before)

	// The setter must purge the scoped discovery cache as well, otherwise the
	// pre-boundary catalog keeps being served for the cache TTL.
	manager.SetClientModelIDs([]string{"public/a"})
	after := responseModelIDs(manager.GetAllModelsScoped(scope.AdminContext()))
	assert.Equal(t, []string{"public/a"}, after)
}

func TestExternalModelsRemainOutsideUnscopedCatalog(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "provider", Type: config.ProviderTypeOpenAI}
	manager := New(logger, 100, []config.ModelRPMConfig{{Name: "text-model", Credential: credential.Name}})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	manager.SetCredentials([]config.CredentialConfig{credential})
	manager.SetClientModelIDs([]string{})
	manager.SetExternalModelIDs([]string{"runway/gen4.5", "runway/gen4_turbo"})

	assert.Empty(t, manager.GetAllModelsScoped(scope.PublicContext()).Data)
	assert.True(t, manager.IsClientModelIDRoutable("runway/gen4.5"))
	assert.True(t, manager.IsClientModelIDRoutable("runway/gen4_turbo"))
	assert.Empty(t, manager.GetCredentialsForModel("runway/gen4.5"))
	assert.False(t, manager.HasModel("provider", "runway/gen4.5"))

	manager.SetExternalModelIDs(nil)
	assert.Empty(t, manager.GetAllModelsScoped(scope.PublicContext()).Data)
}

func TestGetAllModelsScoped_AdminExcludesCredentialsWithoutRoute(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	staticModels := []config.ModelRPMConfig{{Name: "blocked-model", Credential: "proxy"}}
	manager := New(logger, 100, staticModels)
	credentials := []config.CredentialConfig{{
		Name:                    "proxy",
		Type:                    config.ProviderTypeProxy,
		ProviderScopeExpression: scope.FalseExpression(),
		ProviderScopeKnown:      true,
	}}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)

	response := manager.GetAllModelsScoped(scope.AdminContext())

	assert.Empty(t, response.Data)
}

func TestGetAllModelsScoped_FetchesOnlyVisibleProxyCredentials(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	visibleRequests := 0
	visibleServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		visibleRequests++
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(&httputil.ProxyHealthResponse{
			Credentials: map[string]httputil.CredentialHealthStats{
				"upstream": {Type: "openai"},
			},
			Models: map[string]httputil.ModelHealthStats{
				"visible": {Credential: "upstream", Model: "visible-model"},
			},
		})
	}))
	defer visibleServer.Close()

	hiddenRequests := 0
	hiddenServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hiddenRequests++
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(&httputil.ProxyHealthResponse{
			Credentials: map[string]httputil.CredentialHealthStats{
				"upstream": {Type: "openai"},
			},
			Models: map[string]httputil.ModelHealthStats{
				"hidden": {Credential: "upstream", Model: "hidden-model"},
			},
		})
	}))
	defer hiddenServer.Close()

	manager := New(logger, 100, nil)
	manager.cacheExpiration = -time.Second
	manager.SetCredentials([]config.CredentialConfig{
		{Name: "visible-proxy", Type: config.ProviderTypeProxy, BaseURL: visibleServer.URL, Scopes: []string{"team-a"}},
		{Name: "hidden-proxy", Type: config.ProviderTypeProxy, BaseURL: hiddenServer.URL, Scopes: []string{"team-b"}},
	})

	resp := manager.GetAllModelsScoped(scope.NewContext([]string{"team-a"}, nil))
	ids := make([]string, 0, len(resp.Data))
	for _, model := range resp.Data {
		ids = append(ids, model.ID)
	}

	assert.Equal(t, 1, visibleRequests)
	assert.Equal(t, 0, hiddenRequests)
	assert.Contains(t, ids, "visible-model")
	assert.NotContains(t, ids, "hidden-model")

	resp = manager.GetAllModelsScoped(scope.NewContext([]string{"team-a"}, nil))
	ids = ids[:0]
	for _, model := range resp.Data {
		ids = append(ids, model.ID)
	}

	assert.Equal(t, 1, visibleRequests)
	assert.Equal(t, 0, hiddenRequests)
	assert.Contains(t, ids, "visible-model")
	assert.NotContains(t, ids, "hidden-model")
}

func TestGetAllModelsScoped_CacheIsBounded(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{{Name: "shared-model"}})
	credentials := []config.CredentialConfig{{Name: "shared", Type: config.ProviderTypeOpenAI}}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)

	for i := 0; i < scopedAllModelsCacheSize+10; i++ {
		manager.GetAllModelsScoped(scope.NewContext([]string{fmt.Sprintf("tenant-%d", i)}, nil))
	}

	assert.Equal(t, scopedAllModelsCacheSize, manager.scopedAllModelsCache.Len())
}

func TestGetAllModelsScoped_CacheSeparatesDynamicModelScopes(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	staticModels := []config.ModelRPMConfig{
		{Name: "team-a-model", Credential: "shared"},
		{Name: "team-b-model", Credential: "shared"},
	}
	manager := New(logger, 100, staticModels)
	credentials := []config.CredentialConfig{{Name: "shared", Type: config.ProviderTypeOpenAI}}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)
	manager.ReplaceModelScopesForCredential("shared", map[string]ScopeMetadata{
		"team-a-model": {Scopes: []string{"team-a"}},
		"team-b-model": {Scopes: []string{"team-b"}},
	})

	teamA := manager.GetAllModelsScoped(scope.NewContext([]string{"team-a"}, nil))
	teamB := manager.GetAllModelsScoped(scope.NewContext([]string{"team-b"}, nil))

	assert.Equal(t, []string{"team-a-model"}, responseModelIDs(teamA))
	assert.Equal(t, []string{"team-b-model"}, responseModelIDs(teamB))
}

func TestGetAllModelsScoped_CacheKeyDistinguishesDelimitedScopeValues(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{{Name: "model-a", Credential: "shared"}})
	credentials := []config.CredentialConfig{{Name: "shared", Type: config.ProviderTypeOpenAI}}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)
	manager.ReplaceModelScopesForCredential("shared", map[string]ScopeMetadata{
		"model-a": {Scopes: []string{"a"}},
	})

	separate := manager.GetAllModelsScoped(scope.NewContext([]string{"a", "b"}, nil))
	combined := manager.GetAllModelsScoped(scope.NewContext([]string{"a,b"}, nil))

	assert.Equal(t, []string{"model-a"}, responseModelIDs(separate))
	assert.Empty(t, responseModelIDs(combined))
}

func TestGetAllModelsScoped_RemovesExpiredCacheEntry(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{{Name: "shared-model"}})
	credentials := []config.CredentialConfig{{Name: "shared", Type: config.ProviderTypeOpenAI}}
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)
	visibility := scope.NewContext([]string{"team-a"}, nil)

	manager.GetAllModelsScoped(visibility)
	cacheKey := manager.scopedAllModelsCacheKeyLocked(visibility)
	cached, ok := manager.scopedAllModelsCache.Peek(cacheKey)
	assert.True(t, ok)
	cached.expiresAt = time.Now().Add(-time.Second)
	manager.scopedAllModelsCache.Add(cacheKey, cached)

	_, ok = manager.getCachedScopedAllModels(visibility)

	assert.False(t, ok)
	assert.False(t, manager.scopedAllModelsCache.Contains(cacheKey))
}

func TestCurrentModelsLocked_DropsStaleFetchedModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, nil)
	manager.SetCredentials([]config.CredentialConfig{{Name: "proxy", Type: config.ProviderTypeProxy}})
	manager.ReplaceModelsForCredential("proxy", []string{"current-model"})

	manager.mu.Lock()
	response := manager.currentModelsLocked(ModelsResponse{
		Object: "list",
		Data:   []Model{{ID: "stale-model"}},
	}, map[string]bool{"proxy": true})
	manager.mu.Unlock()

	assert.Equal(t, []string{"current-model"}, responseModelIDs(response))
}

func responseModelIDs(response ModelsResponse) []string {
	ids := make([]string, 0, len(response.Data))
	for _, model := range response.Data {
		ids = append(ids, model.ID)
	}
	return ids
}

func TestGetAllModels_Empty(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	result := manager.GetAllModels()

	assert.Equal(t, "list", result.Object)
	assert.Equal(t, 0, len(result.Data))
}

func TestGetAllModelsPublishesConfiguredAliasesAlongsideTargetsInDeterministicOrder(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "z-backend", RPM: 100},
		{Name: "a-backend", RPM: 100},
		{Name: "standalone-public", RPM: 100},
	})
	manager.SetModelAliases(map[string]string{
		"openai/z-public":           "z-backend",
		"openai/a-public":           "a-backend",
		"openai/a-public-secondary": "a-backend",
		"orphan/alias":              "missing-backend",
	})

	first := manager.GetClientModels()
	second := manager.GetClientModels()

	firstIDs := make([]string, 0, len(first.Data))
	secondIDs := make([]string, 0, len(second.Data))
	for _, model := range first.Data {
		firstIDs = append(firstIDs, model.ID)
	}
	for _, model := range second.Data {
		secondIDs = append(secondIDs, model.ID)
	}
	assert.Equal(t, []string{"a-backend", "openai/a-public", "openai/a-public-secondary", "openai/z-public", "standalone-public", "z-backend"}, firstIDs)
	assert.Equal(t, firstIDs, secondIDs)
}

func TestGetAllModelsIncludesConfiguredMigrationShortAliasesOnly(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	targets := []string{
		"gpt-4o-mini",
		"gpt-4o-mini-retry",
		"claude-sonnet-4.5",
		"text-embedding-3-small",
		"gpt-image-1",
	}
	staticModels := make([]config.ModelRPMConfig, 0, len(targets)+1)
	for _, target := range targets {
		staticModels = append(staticModels, config.ModelRPMConfig{Name: target, RPM: 100})
	}
	staticModels = append(staticModels, config.ModelRPMConfig{Name: "unrelated/public-model", RPM: 100})
	manager := New(logger, 100, staticModels)
	manager.SetModelAliases(map[string]string{
		"openai/gpt-4o-mini":            "gpt-4o-mini",
		"openai/gpt-4o-mini-retry":      "gpt-4o-mini-retry",
		"anthropic/claude-sonnet-4.5":   "claude-sonnet-4.5",
		"openai/text-embedding-3-small": "text-embedding-3-small",
		"openai/gpt-image-1":            "gpt-image-1",
		"chatgpt-4o-latest":             "openai/gpt-4o",
		"must-not-leak-orphan":          "unconfigured/backend-model",
	})

	response := manager.GetClientModels()
	ids := make([]string, 0, len(response.Data))
	for _, model := range response.Data {
		ids = append(ids, model.ID)
	}

	configuredAliases := []string{
		"openai/gpt-4o-mini",
		"openai/gpt-4o-mini-retry",
		"anthropic/claude-sonnet-4.5",
		"openai/text-embedding-3-small",
		"openai/gpt-image-1",
	}
	for _, expected := range append(targets, configuredAliases...) {
		assert.Contains(t, ids, expected)
	}
	assert.Contains(t, ids, "unrelated/public-model")
	assert.NotContains(t, ids, "chatgpt-4o-latest")
	assert.NotContains(t, ids, "must-not-leak-orphan")
	assert.Len(t, ids, len(targets)+1+len(configuredAliases))
}

func TestRouterAliasViaDBPublicCandidateIsDiscoverableAndRoutable(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, nil)
	manager.SetModelAliases(map[string]string{
		"chatgpt-4o-latest": "openai/gpt-4o",
		"openai/gpt-4o":     "gpt-4o",
	})
	dbCredential := config.CredentialConfig{Name: "db-model-gpt-4o", Type: config.ProviderTypeOpenAI}
	manager.SetCredentials([]config.CredentialConfig{dbCredential})
	manager.UpdateDBModels([]config.ModelRPMConfig{{
		Name:       "openai/gpt-4o",
		Model:      "gpt-4o",
		Credential: dbCredential.Name,
	}}, nil, []config.CredentialConfig{dbCredential})

	response := manager.GetClientModels()
	ids := make([]string, 0, len(response.Data))
	for _, model := range response.Data {
		ids = append(ids, model.ID)
	}
	assert.Equal(t, []string{"chatgpt-4o-latest", "openai/gpt-4o"}, ids)
	assert.NotContains(t, ids, "gpt-4o", "provider backend name must not leak into the public catalog")

	resolved, isAlias := manager.ResolveAlias("chatgpt-4o-latest")
	assert.True(t, isAlias)
	assert.Equal(t, "openai/gpt-4o", resolved)
	assert.Equal(t, []string{dbCredential.Name}, manager.GetCredentialsForModel(resolved))
	realModel, ok := manager.GetRealModelNameForCredential(resolved, dbCredential.Name)
	assert.True(t, ok)
	assert.Equal(t, "gpt-4o", realModel)
}

func TestRoutableAliasTargetCanAlsoBeAnAliasKey(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "db-model-gpt-4o", Type: config.ProviderTypeOpenAI}
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "openai/gpt-4o", Model: "gpt-4o", Credential: credential.Name},
		{Name: "cycle/a", Credential: credential.Name},
		{Name: "cycle/b", Credential: credential.Name},
	})
	manager.SetModelAliases(map[string]string{
		"chatgpt-4o-latest":        "openai/gpt-4o",
		"chatgpt-4o-latest-backup": "openai/gpt-4o",
		"openai/gpt-4o":            "gpt-4o",
		"deep/public":              "deep/intermediate",
		"deep/intermediate":        "openai/gpt-4o",
		"orphan/public":            "missing/backend",
		"cycle/a":                  "cycle/b",
		"cycle/b":                  "cycle/a",
	})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})

	response := manager.GetClientModels()
	ids := make([]string, 0, len(response.Data))
	for _, model := range response.Data {
		ids = append(ids, model.ID)
	}
	assert.Contains(t, ids, "chatgpt-4o-latest")
	assert.Contains(t, ids, "chatgpt-4o-latest-backup")
	assert.Contains(t, ids, "deep/intermediate")
	assert.NotContains(t, ids, "deep/public")
	assert.NotContains(t, ids, "orphan/public")

	assert.True(t, manager.IsModelIDAllowedByScope("chatgpt-4o-latest", []string{"openai/gpt-4o"}),
		"a configured request alias inherits its exact LiteLLM model-group permission")
	assert.False(t, manager.IsModelIDAllowedByScope("openai/gpt-4o", []string{"chatgpt-4o-latest"}),
		"an internal alias target cannot gain permission from the public alias in reverse")
}

func TestModelScopeWildcardMatchingIsProviderAwareAndTreatsRegexSyntaxLiterally(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credentials := []config.CredentialConfig{
		{Name: "openai-provider", Type: config.ProviderTypeOpenAI},
		{Name: "bedrock-provider", Type: config.ProviderTypeBedrock},
	}
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "gpt-4o-mini", Credential: "openai-provider"},
		{Name: "gpt-5.3-chat", Credential: "openai-provider"},
		{Name: "gpt-4o-mini-retry", Credential: "openai-provider"},
		{Name: "claude-sonnet-4-5", Credential: "openai-provider"},
		{Name: "gemini-2.5-flash", Credential: "openai-provider"},
		{Name: "anthropic.claude-3-5-sonnet-20240620-v1:0", Credential: "bedrock-provider"},
	})
	manager.SetCredentials(credentials)
	manager.LoadModelsFromConfig(credentials)
	manager.SetModelAliases(map[string]string{
		"openai/gpt-4o-mini":                                "gpt-4o-mini",
		"openai/gpt-5.3-chat":                               "gpt-5.3-chat",
		"anthropic/claude-sonnet-4-5":                       "claude-sonnet-4-5",
		"google/gemini-2.5-flash":                           "gemini-2.5-flash",
		"bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0": "anthropic.claude-3-5-sonnet-20240620-v1:0",
	})

	assert.True(t, manager.IsModelIDAllowedByScope("gpt-4o-mini", []string{"openai/*"}),
		"a configured short model inherits its canonical provider prefix")
	assert.True(t, manager.IsModelIDAllowedByScope("gpt-5.3-chat", []string{"openai/*"}),
		"new configured models do not require a compiled registry update")
	assert.False(t, manager.IsModelIDAllowedByScope("gpt-4o-mini", []string{"openai/gpt-4o-mini"}),
		"an exact provider-qualified entry must not widen access to the short request ID")
	assert.True(t, manager.IsModelIDAllowedByScope("anthropic.claude-3-5-sonnet-20240620-v1:0", []string{"bedrock/anthropic.*"}))
	assert.False(t, manager.IsModelIDAllowedByScope("gpt-4o-mini-retry", []string{"openai/*"}),
		"an unknown custom short model must not inherit its transport provider")
	assert.True(t, manager.IsModelIDAllowedByScope("claude-sonnet-4-5", []string{"anthropic/*"}),
		"provider identity comes from the canonical model, not the OpenAI-compatible transport")
	assert.False(t, manager.IsModelIDAllowedByScope("claude-sonnet-4-5", []string{"openai/*"}),
		"an OpenAI-compatible transport must not widen Claude access into openai/*")
	assert.True(t, manager.IsModelIDAllowedByScope("gemini-2.5-flash", []string{"vertex_ai/*"}))
	assert.False(t, manager.IsModelIDAllowedByScope("gemini-2.5-flash", []string{"openai/*"}),
		"an OpenAI-compatible transport must not widen Gemini access into openai/*")
	assert.True(t, manager.IsModelIDAllowedByScope("openai/gpt-4.1", []string{"openai/gpt-4.*"}))
	assert.False(t, manager.IsModelIDAllowedByScope("openai/gpt-4x1", []string{"openai/gpt-4.*"}),
		"dot must remain literal instead of acting as regex syntax")
	assert.False(t, manager.IsModelIDAllowedByScope("gpt-4o-mini", []string{"openai/[a-z]*"}),
		"character classes are not part of the model-scope language")
	assert.False(t, manager.IsModelIDAllowedByScope("gpt-4o-mini", []string{"anthropic/*"}))

	ambiguousCredentials := []config.CredentialConfig{
		{Name: "openai", Type: config.ProviderTypeOpenAI},
		{Name: "anthropic", Type: config.ProviderTypeAnthropic},
	}
	ambiguous := New(logger, 100, []config.ModelRPMConfig{{Name: "gpt-4o"}})
	ambiguous.SetCredentials(ambiguousCredentials)
	ambiguous.LoadModelsFromConfig(ambiguousCredentials)
	assert.False(t, ambiguous.IsModelIDAllowedByScope("gpt-4o", []string{"openai/*"}),
		"provider-qualified wildcard matching must fail closed for ambiguous short models")
}

func TestPublicModelAliasInheritsCanonicalPermissionAcrossHierarchy(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "openai-provider", Type: config.ProviderTypeOpenAI}
	manager := New(logger, 100, []config.ModelRPMConfig{{
		Name:       "gpt-4o-mini",
		Credential: credential.Name,
	}})
	manager.SetCredentials([]config.CredentialConfig{credential})
	manager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	manager.SetModelAliases(map[string]string{
		"openai/gpt-4o-mini": "gpt-4o-mini",
	})
	manager.SetPublicModelAliases(map[string]string{
		"gpt-4o-mini": "openai/gpt-4o-mini",
	})
	manager.UpdateDBModels([]config.ModelRPMConfig{{
		Name:       "openai/gpt-4o-mini",
		Model:      "gpt-4o-mini",
		Credential: credential.Name,
	}}, []config.CredentialConfig{credential}, []config.CredentialConfig{credential})

	assert.True(t, manager.IsModelIDAllowedByScope("openai/gpt-4o-mini", []string{"openai/gpt-4o-mini"}))
	assert.True(t, manager.IsModelIDAllowedByScope("gpt-4o-mini", []string{"gpt-4o-mini"}))
	assert.True(t, manager.IsModelIDAllowedByScope("gpt-4o-mini", []string{"openai/*"}),
		"LiteLLM provider wildcards remain valid for known short model IDs")
	assert.True(t, manager.IsModelIDAllowedByScope("gpt-4o-mini", []string{"openai/gpt-4o-mini"}),
		"LiteLLM checks both a configured alias and its canonical model group")

	token := &dbmodels.TokenInfo{
		Models:     []string{"openai/gpt-4o-mini", "gpt-4o-mini"},
		TeamID:     "restricted-team",
		TeamModels: []string{"openai/gpt-4o-mini"},
	}
	assert.True(t, token.IsModelAllowedBy("openai/gpt-4o-mini", manager.IsModelIDAllowedByScope))
	assert.True(t, token.IsModelAllowedBy("gpt-4o-mini", manager.IsModelIDAllowedByScope),
		"the configured alias must inherit canonical permission in every hierarchy scope")
}

func TestGetAllModelsExcludesModelsWithoutCredentialMapping(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{{
		Name:       "ghost-backend",
		Credential: "missing-credential",
	}})
	manager.SetModelAliases(map[string]string{"public/ghost": "ghost-backend"})
	manager.LoadModelsFromConfig([]config.CredentialConfig{{Name: "unrelated-credential"}})

	response := manager.GetAllModels()
	ids := make([]string, 0, len(response.Data))
	for _, model := range response.Data {
		ids = append(ids, model.ID)
	}

	assert.NotContains(t, ids, "ghost-backend")
	assert.NotContains(t, ids, "public/ghost")
}

func TestActivePublicModelAliasesUsesRoutabilityAsTheOneHopTerminalBoundary(t *testing.T) {
	availableTargets := map[string]struct{}{
		"openai/gpt-4o": {},
		"cycle/a":       {},
		"cycle/b":       {},
	}
	aliases := map[string]string{
		"chatgpt-4o-latest":        "openai/gpt-4o",
		"chatgpt-4o-latest-backup": "openai/gpt-4o",
		"openai/gpt-4o":            "gpt-4o",
		"deep/public":              "deep/intermediate",
		"deep/intermediate":        "openai/gpt-4o",
		"orphan/public":            "missing/backend",
		"cycle/a":                  "cycle/b",
		"cycle/b":                  "cycle/a",
	}

	active := activePublicModelAliases(availableTargets, aliases)

	assert.Equal(t, map[string]string{
		"chatgpt-4o-latest":        "openai/gpt-4o",
		"chatgpt-4o-latest-backup": "openai/gpt-4o",
		"deep/intermediate":        "openai/gpt-4o",
	}, active)
	assert.NotContains(t, active, "openai/gpt-4o")
	assert.NotContains(t, active, "deep/public")
	assert.NotContains(t, active, "orphan/public")
	assert.NotContains(t, active, "cycle/a")
	assert.NotContains(t, active, "cycle/b")
}

func TestGetAllModelsWithAccessGroupsPreservesQualifiedPublicModelID(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{{
		Name:       "openai/gpt-4o",
		Model:      "gpt-4o",
		Credential: "openai-provider",
	}})
	manager.SetModelAliases(map[string]string{
		"chatgpt-4o-latest": "openai/gpt-4o",
		"openai/gpt-4o":     "gpt-4o",
	})
	credentials := []config.CredentialConfig{{Name: "openai-provider", Type: config.ProviderTypeOpenAI}}
	manager.SetCredentials(credentials)
	manager.LoadModelsFromConfig(credentials)

	response := manager.GetAllModelsWithAccessGroups()
	ids := make([]string, 0, len(response.Data))
	for _, model := range response.Data {
		ids = append(ids, model.ID)
	}

	assert.Equal(t, []string{"chatgpt-4o-latest", "openai/gpt-4o"}, ids)
	assert.NotContains(t, ids, "openai/openai/gpt-4o")
}

func TestGetAllModelsWithAccessGroupsDeduplicatesAliasMatchingGroupedID(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{
		{Name: "gpt-4o-mini", Credential: "openai-provider", RPM: 100},
		{Name: "standalone", Credential: "openai-provider", RPM: 100},
	})
	manager.SetModelAliases(map[string]string{
		"openai/gpt-4o-mini": "gpt-4o-mini",
	})
	credentials := []config.CredentialConfig{{Name: "openai-provider", Type: config.ProviderTypeOpenAI}}
	manager.SetCredentials(credentials)
	manager.LoadModelsFromConfig(credentials)

	response := manager.GetAllModelsWithAccessGroups()
	ids := make([]string, 0, len(response.Data))
	for _, model := range response.Data {
		ids = append(ids, model.ID)
	}

	assert.Equal(t, []string{"openai/gpt-4o-mini", "openai/standalone"}, ids)
}

func TestGetCredentialsForModel(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100, Credential: "test1"},
		{Name: "gpt-4", RPM: 100, Credential: "test2"},
		{Name: "gpt-3.5-turbo", RPM: 200, Credential: "test1"},
	}
	manager := New(logger, 100, staticModels)

	credentials := []config.CredentialConfig{
		{Name: "test1"},
		{Name: "test2"},
	}
	manager.LoadModelsFromConfig(credentials)

	// Test existing model with multiple credentials
	creds := manager.GetCredentialsForModel("gpt-4")
	assert.Equal(t, 2, len(creds))
	assert.Contains(t, creds, "test1")
	assert.Contains(t, creds, "test2")

	// Test model with single credential
	creds2 := manager.GetCredentialsForModel("gpt-3.5-turbo")
	assert.Equal(t, 1, len(creds2))
	assert.Contains(t, creds2, "test1")

	// Test non-existing model
	creds3 := manager.GetCredentialsForModel("non-existing-model")
	assert.Nil(t, creds3)
}

func TestGetAliasesForModel(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	// Same provider-facing model exposed under three route aliases, mirroring
	// config.yaml.example's "Comet API Claude aliases for public model names".
	staticModels := []config.ModelRPMConfig{
		{Name: "anthropic/claude-haiku-4.5", Model: "claude-haiku-4-5-20251001", Credential: "comet"},
		{Name: "claude-haiku-4.5", Model: "claude-haiku-4-5-20251001", Credential: "comet"},
		{Name: "claude-haiku-4-5-20251001", Credential: "comet"},
		{Name: "gpt-4o", Credential: "openai"},
	}
	manager := New(logger, 100, staticModels)
	credentials := []config.CredentialConfig{{Name: "comet"}, {Name: "openai"}}
	manager.LoadModelsFromConfig(credentials)

	aliases := manager.GetAliasesForModel("claude-haiku-4.5", "claude-haiku-4-5-20251001")
	assert.ElementsMatch(t, []string{"claude-haiku-4.5", "anthropic/claude-haiku-4.5", "claude-haiku-4-5-20251001"}, aliases)

	// A model with no other aliases just returns itself.
	aliases2 := manager.GetAliasesForModel("gpt-4o", "gpt-4o")
	assert.Equal(t, []string{"gpt-4o"}, aliases2)

	// Empty realModelID (e.g. no alias configured) - no lookup possible, returns modelID only.
	aliases3 := manager.GetAliasesForModel("unknown-model", "")
	assert.Equal(t, []string{"unknown-model"}, aliases3)
}

func TestHasModel(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100, Credential: "test1"},
		{Name: "gpt-3.5-turbo", RPM: 200, Credential: "test1"},
		{Name: "claude-3", RPM: 150, Credential: "test2"},
	}
	manager := New(logger, 100, staticModels)

	credentials := []config.CredentialConfig{
		{Name: "test1"},
		{Name: "test2"},
	}
	manager.LoadModelsFromConfig(credentials)

	// Test credential has model
	assert.True(t, manager.HasModel("test1", "gpt-4"))
	assert.True(t, manager.HasModel("test1", "gpt-3.5-turbo"))

	// Test credential doesn't have model
	assert.False(t, manager.HasModel("test1", "claude-3"))

	// Test different credential
	assert.True(t, manager.HasModel("test2", "claude-3"))
	assert.False(t, manager.HasModel("test2", "gpt-4"))

	// Test non-existing credential with configured model (should return false - model exists but not for this cred)
	assert.False(t, manager.HasModel("non-existing", "gpt-4"))

	// Test non-existing credential with non-configured model (fallback - allow)
	assert.True(t, manager.HasModel("non-existing", "some-unknown-model"))
}

func TestHasModel_NoStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	// Should return true when no models configured (allow all)
	assert.True(t, manager.HasModel("test1", "gpt-4"))
	assert.True(t, manager.HasModel("test1", "any-model"))
}

func TestIsEnabled(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	// Test 1: No static models -> IsEnabled=false
	manager1 := New(logger, 100, []config.ModelRPMConfig{})
	assert.False(t, manager1.IsEnabled(), "Should be disabled when no static models configured")

	// Test 2: With static models -> IsEnabled=true
	manager2 := New(logger, 100, []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100},
	})
	assert.True(t, manager2.IsEnabled(), "Should be enabled when static models are configured")
}

func TestGetModelRPM(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100},
		{Name: "gpt-3.5-turbo", RPM: 200},
	}
	manager := New(logger, 50, staticModels)

	// Test existing model in config
	rpm1 := manager.GetModelRPM("gpt-4")
	assert.Equal(t, 100, rpm1)

	rpm2 := manager.GetModelRPM("gpt-3.5-turbo")
	assert.Equal(t, 200, rpm2)

	// Test non-existing model (should return default)
	rpm3 := manager.GetModelRPM("non-existing-model")
	assert.Equal(t, 50, rpm3)
}

func TestGetModelRPM_NoStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 75, []config.ModelRPMConfig{})

	// Should return default RPM when no models configured
	rpm := manager.GetModelRPM("any-model")
	assert.Equal(t, 75, rpm)
}

func TestGetModelTPM(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100, TPM: 10000},
		{Name: "gpt-3.5-turbo", RPM: 200, TPM: 20000},
	}
	manager := New(logger, 50, staticModels)

	// Test existing model in config
	tpm1 := manager.GetModelTPM("gpt-4")
	assert.Equal(t, 10000, tpm1)

	tpm2 := manager.GetModelTPM("gpt-3.5-turbo")
	assert.Equal(t, 20000, tpm2)

	// Test non-existing model (should return default -1)
	tpm3 := manager.GetModelTPM("non-existing-model")
	assert.Equal(t, -1, tpm3)
}

func TestGetModelTPM_NoStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 75, []config.ModelRPMConfig{})

	// Should return -1 (unlimited) when no models configured
	tpm := manager.GetModelTPM("any-model")
	assert.Equal(t, -1, tpm)
}

func TestGetModelTPM_ZeroValue(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100, TPM: 0}, // TPM not set
	}
	manager := New(logger, 50, staticModels)

	// Should return -1 (unlimited) when TPM is 0
	tpm := manager.GetModelTPM("gpt-4")
	assert.Equal(t, -1, tpm)
}

func TestGetModelRPMForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", Credential: "cred1", RPM: 100},
		{Name: "gpt-4", Credential: "cred2", RPM: 200},
		{Name: "gpt-3.5-turbo", Credential: "cred1", RPM: 150},
	}
	manager := New(logger, 50, staticModels)

	// Test existing model with specific credential
	rpm1 := manager.GetModelRPMForCredential("gpt-4", "cred1")
	assert.Equal(t, 100, rpm1)

	// Test same model with different credential
	rpm2 := manager.GetModelRPMForCredential("gpt-4", "cred2")
	assert.Equal(t, 200, rpm2)

	// Test model with non-existent credential (should return default)
	rpm3 := manager.GetModelRPMForCredential("gpt-4", "cred3")
	assert.Equal(t, 50, rpm3)

	// Test non-existent model (should return default)
	rpm4 := manager.GetModelRPMForCredential("non-existing", "cred1")
	assert.Equal(t, 50, rpm4)
}

func TestGetModelRPMForCredential_NoStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 75, []config.ModelRPMConfig{})

	// Should return default RPM when no models configured
	rpm := manager.GetModelRPMForCredential("any-model", "any-cred")
	assert.Equal(t, 75, rpm)
}

func TestGetModelTPMForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", Credential: "cred1", TPM: 10000},
		{Name: "gpt-4", Credential: "cred2", TPM: 20000},
		{Name: "gpt-3.5-turbo", Credential: "cred1", TPM: 0}, // 0 means unlimited
	}
	manager := New(logger, 50, staticModels)

	// Test existing model with specific credential
	tpm1 := manager.GetModelTPMForCredential("gpt-4", "cred1")
	assert.Equal(t, 10000, tpm1)

	// Test same model with different credential
	tpm2 := manager.GetModelTPMForCredential("gpt-4", "cred2")
	assert.Equal(t, 20000, tpm2)

	// Test model with TPM = 0 (should return -1 for unlimited)
	tpm3 := manager.GetModelTPMForCredential("gpt-3.5-turbo", "cred1")
	assert.Equal(t, -1, tpm3)

	// Test model with non-existent credential (should return default)
	tpm4 := manager.GetModelTPMForCredential("gpt-4", "cred3")
	assert.Equal(t, -1, tpm4)

	// Test non-existent model (should return default)
	tpm5 := manager.GetModelTPMForCredential("non-existing", "cred1")
	assert.Equal(t, -1, tpm5)
}

func TestGetModelTPMForCredential_NoStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 75, []config.ModelRPMConfig{})

	// Should return -1 (unlimited) when no models configured
	tpm := manager.GetModelTPMForCredential("any-model", "any-cred")
	assert.Equal(t, -1, tpm)
}

func TestGetModelsForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100, Credential: "test1"},
		{Name: "gpt-3.5-turbo", RPM: 200, Credential: "test1"},
		{Name: "claude-3", RPM: 150, Credential: "test2"},
		{Name: "gemini-pro", RPM: 80}, // Global model
	}
	manager := New(logger, 100, staticModels)

	credentials := []config.CredentialConfig{
		{Name: "test1"},
		{Name: "test2"},
	}
	manager.LoadModelsFromConfig(credentials)

	// Test credential with multiple models
	models1 := manager.GetModelsForCredential("test1")
	assert.Equal(t, 3, len(models1), "test1 should have 3 models (2 specific + 1 global)")

	modelIDs1 := make(map[string]bool)
	for _, model := range models1 {
		modelIDs1[model.ID] = true
	}
	assert.True(t, modelIDs1["gpt-4"], "test1 should have gpt-4")
	assert.True(t, modelIDs1["gpt-3.5-turbo"], "test1 should have gpt-3.5-turbo")
	assert.True(t, modelIDs1["gemini-pro"], "test1 should have gemini-pro (global)")

	// Test credential with one specific model + global
	models2 := manager.GetModelsForCredential("test2")
	assert.Equal(t, 2, len(models2), "test2 should have 2 models (1 specific + 1 global)")

	modelIDs2 := make(map[string]bool)
	for _, model := range models2 {
		modelIDs2[model.ID] = true
	}
	assert.True(t, modelIDs2["claude-3"], "test2 should have claude-3")
	assert.True(t, modelIDs2["gemini-pro"], "test2 should have gemini-pro (global)")

	// Test non-existent credential - should still get global models
	models3 := manager.GetModelsForCredential("non-existent")
	assert.Equal(t, 1, len(models3), "non-existent credential should have 1 global model")
	assert.Equal(t, "gemini-pro", models3[0].ID, "should have gemini-pro (global)")
}

func TestGetModelsForCredential_NoStaticModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	// Should return empty list when no models configured
	models := manager.GetModelsForCredential("any-cred")
	assert.Equal(t, 0, len(models))
}

func TestGetModelsForCredential_GlobalModelsOnly(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "global-1", RPM: 100},
		{Name: "global-2", RPM: 200},
	}
	manager := New(logger, 100, staticModels)

	credentials := []config.CredentialConfig{
		{Name: "test1"},
		{Name: "test2"},
	}
	manager.LoadModelsFromConfig(credentials)

	// Both credentials should have all global models
	models1 := manager.GetModelsForCredential("test1")
	assert.Equal(t, 2, len(models1))

	models2 := manager.GetModelsForCredential("test2")
	assert.Equal(t, 2, len(models2))
}

func TestAddModel(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	// Test adding a new model for a credential
	manager.AddModel("gateway02", "gpt-oss-120b")

	// Verify the model appears in credentialModels
	models := manager.GetModelsForCredential("gateway02")
	assert.Len(t, models, 1)
	assert.Equal(t, "gpt-oss-120b", models[0].ID)

	// Verify HasModel returns true
	assert.True(t, manager.HasModel("gateway02", "gpt-oss-120b"))

	// Test adding the same model again (should not duplicate)
	manager.AddModel("gateway02", "gpt-oss-120b")
	models = manager.GetModelsForCredential("gateway02")
	assert.Len(t, models, 1, "Should not create duplicate model entry")
}

// TestConcurrentGetAllModels tests concurrent access to GetAllModels
func TestConcurrentGetAllModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100},
		{Name: "gpt-3.5-turbo", RPM: 200},
	}
	manager := New(logger, 50, staticModels)

	// Run concurrent reads
	done := make(chan bool, 10)
	for i := 0; i < 10; i++ {
		go func() {
			result := manager.GetAllModels()
			assert.Equal(t, "list", result.Object)
			assert.Equal(t, 2, len(result.Data))
			done <- true
		}()
	}

	// Wait for all goroutines
	for i := 0; i < 10; i++ {
		<-done
	}
}

// TestConcurrentAddModelAndGetCredentialsForModel tests concurrent AddModel and GetCredentialsForModel
func TestConcurrentAddModelAndGetCredentialsForModel(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	done := make(chan bool, 20)

	// 10 goroutines adding models
	for i := 0; i < 10; i++ {
		go func(idx int) {
			modelName := "model-" + string(rune(idx+'0'))
			manager.AddModel("cred1", modelName)
			done <- true
		}(i)
	}

	// 10 goroutines reading models
	for i := 0; i < 10; i++ {
		go func() {
			creds := manager.GetCredentialsForModel("model-0")
			_ = creds // Just check it doesn't panic
			done <- true
		}()
	}

	// Wait for all goroutines
	for i := 0; i < 20; i++ {
		<-done
	}
}

// TestConcurrentSetCredentialsAndGetAllModels tests SetCredentials concurrent with GetAllModels
func TestConcurrentSetCredentialsAndGetAllModels(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	done := make(chan bool, 20)

	// 10 goroutines setting credentials
	for i := 0; i < 10; i++ {
		go func() {
			creds := []config.CredentialConfig{
				{Name: "cred1"},
				{Name: "cred2"},
			}
			manager.SetCredentials(creds)
			done <- true
		}()
	}

	// 10 goroutines calling GetAllModels
	for i := 0; i < 10; i++ {
		go func() {
			_ = manager.GetAllModels()
			done <- true
		}()
	}

	// Wait for all goroutines
	for i := 0; i < 20; i++ {
		<-done
	}
}

// TestConcurrentHasModelAndAddModel tests HasModel concurrent with AddModel
func TestConcurrentHasModelAndAddModel(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	done := make(chan bool, 20)

	// 10 goroutines adding models
	for i := 0; i < 10; i++ {
		go func(idx int) {
			modelName := "model-" + string(rune(idx+'0'))
			manager.AddModel("cred1", modelName)
			done <- true
		}(i)
	}

	// 10 goroutines checking if models exist
	for i := 0; i < 10; i++ {
		go func(idx int) {
			modelName := "model-" + string(rune(idx+'0'))
			_ = manager.HasModel("cred1", modelName)
			done <- true
		}(i)
	}

	// Wait for all goroutines
	for i := 0; i < 20; i++ {
		<-done
	}
}

// TestGetAllModels_CacheExpiryRace tests concurrent access to GetAllModels with cache expiry
// This test is designed to catch TOCTOU race conditions when cache expires
func TestGetAllModels_CacheExpiryRace(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4", RPM: 100},
		{Name: "gpt-3.5-turbo", RPM: 200},
	}
	manager := New(logger, 50, staticModels)

	// Run concurrent reads to populate cache
	done := make(chan bool, 100)
	for i := 0; i < 100; i++ {
		go func() {
			resp := manager.GetAllModels()
			if len(resp.Data) != 2 {
				t.Errorf("Expected 2 models, got %d", len(resp.Data))
			}
			done <- true
		}()
	}

	for i := 0; i < 100; i++ {
		<-done
	}
}

func TestSetModelAliases(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	aliases := map[string]string{
		"gpt-4":  "gpt-4o",
		"claude": "claude-sonnet-4-20250514",
		"gemini": "gemini-2.5-flash",
	}
	manager.SetModelAliases(aliases)

	// Verify aliases are set
	resolved, isAlias := manager.ResolveAlias("gpt-4")
	assert.True(t, isAlias)
	assert.Equal(t, "gpt-4o", resolved)

	resolved, isAlias = manager.ResolveAlias("claude")
	assert.True(t, isAlias)
	assert.Equal(t, "claude-sonnet-4-20250514", resolved)

	resolved, isAlias = manager.ResolveAlias("gemini")
	assert.True(t, isAlias)
	assert.Equal(t, "gemini-2.5-flash", resolved)
}

func TestResolveAlias_NotAnAlias(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	aliases := map[string]string{
		"gpt-4": "gpt-4o",
	}
	manager.SetModelAliases(aliases)

	// Non-alias model should return as-is
	resolved, isAlias := manager.ResolveAlias("gpt-4o")
	assert.False(t, isAlias)
	assert.Equal(t, "gpt-4o", resolved)

	resolved, isAlias = manager.ResolveAlias("unknown-model")
	assert.False(t, isAlias)
	assert.Equal(t, "unknown-model", resolved)
}

func TestResolveAlias_EmptyAliases(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	// No aliases set
	resolved, isAlias := manager.ResolveAlias("gpt-4")
	assert.False(t, isAlias)
	assert.Equal(t, "gpt-4", resolved)
}

func TestSetModelAliases_SkipsSelfAlias(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	aliases := map[string]string{
		"gpt-4":  "gpt-4", // self-reference, should be skipped
		"claude": "claude-sonnet-4-20250514",
	}
	manager.SetModelAliases(aliases)

	// Self-alias should not resolve
	resolved, isAlias := manager.ResolveAlias("gpt-4")
	assert.False(t, isAlias)
	assert.Equal(t, "gpt-4", resolved)

	// Normal alias should work
	resolved, isAlias = manager.ResolveAlias("claude")
	assert.True(t, isAlias)
	assert.Equal(t, "claude-sonnet-4-20250514", resolved)
}

func TestSetModelAliases_Overwrite(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	// Set initial aliases
	manager.SetModelAliases(map[string]string{"gpt-4": "gpt-4o"})
	resolved, _ := manager.ResolveAlias("gpt-4")
	assert.Equal(t, "gpt-4o", resolved)

	// Overwrite with new aliases
	manager.SetModelAliases(map[string]string{"gpt-4": "gpt-4o-mini"})
	resolved, _ = manager.ResolveAlias("gpt-4")
	assert.Equal(t, "gpt-4o-mini", resolved)
}

// TestGetRemoteModels_CacheExpiryRace tests concurrent access to GetRemoteModels with cache expiry
// This test is designed to catch TOCTOU race conditions when cache expires
func TestNewModelPriceRegistry(t *testing.T) {
	registry := NewModelPriceRegistry()

	assert.NotNil(t, registry)
	assert.Equal(t, 0, registry.Count())
	assert.True(t, registry.LastUpdate().IsZero(), "LastUpdate should be zero for a new registry")
}

func TestModelPriceRegistry_UpdateAndGetPrice(t *testing.T) {
	registry := NewModelPriceRegistry()

	prices := map[string]*ModelPrice{
		"gpt-4": {
			InputCostPerToken:  0.00003,
			OutputCostPerToken: 0.00006,
		},
		"claude-3-opus": {
			InputCostPerToken:  0.000015,
			OutputCostPerToken: 0.000075,
		},
		"gemini-1.5-pro": {
			InputCostPerToken:           0.0000035,
			OutputCostPerToken:          0.0000105,
			OutputCostPerReasoningToken: 0.000014,
		},
	}

	registry.Update(prices)

	// Verify Count matches
	assert.Equal(t, 3, registry.Count())

	// Verify LastUpdate is recent
	assert.False(t, registry.LastUpdate().IsZero(), "LastUpdate should not be zero after Update")
	assert.WithinDuration(t, time.Now().UTC(), registry.LastUpdate(), 5*time.Second)

	// Verify GetPrice returns correct values
	gpt4Price := registry.GetPrice("gpt-4")
	assert.NotNil(t, gpt4Price)
	assert.Equal(t, 0.00003, gpt4Price.InputCostPerToken)
	assert.Equal(t, 0.00006, gpt4Price.OutputCostPerToken)

	claudePrice := registry.GetPrice("claude-3-opus")
	assert.NotNil(t, claudePrice)
	assert.Equal(t, 0.000015, claudePrice.InputCostPerToken)
	assert.Equal(t, 0.000075, claudePrice.OutputCostPerToken)

	geminiPrice := registry.GetPrice("gemini-1.5-pro")
	assert.NotNil(t, geminiPrice)
	assert.Equal(t, 0.000014, geminiPrice.OutputCostPerReasoningToken)
}

func TestModelPriceRegistry_MergeDB(t *testing.T) {
	registry := NewModelPriceRegistry()

	initial := map[string]*ModelPrice{
		"gpt-4": {
			InputCostPerToken:  0.00003,
			OutputCostPerToken: 0.00006,
		},
		"claude-3-opus": {
			InputCostPerToken:  0.000015,
			OutputCostPerToken: 0.000075,
		},
	}
	registry.Update(initial)
	prevUpdate := registry.LastUpdate()

	dbPrices := map[string]*ModelPrice{
		"gpt-4": {
			InputCostPerToken:  0.000031,
			OutputCostPerToken: 0.000061,
		},
		"gemini-1.5-pro": {
			InputCostPerToken:  0.0000035,
			OutputCostPerToken: 0.0000105,
		},
	}
	registry.MergeDB(dbPrices)

	assert.Equal(t, 3, registry.Count())
	assert.WithinDuration(t, time.Now().UTC(), registry.LastUpdate(), 5*time.Second)
	assert.True(t, registry.LastUpdate().After(prevUpdate) || registry.LastUpdate().Equal(prevUpdate))

	// DB prices should override existing entries.
	updated := registry.GetPrice("gpt-4")
	assert.NotNil(t, updated)
	assert.Equal(t, 0.000031, updated.InputCostPerToken)
	assert.Equal(t, 0.000061, updated.OutputCostPerToken)

	// Existing non-DB entries should remain.
	claude := registry.GetPrice("claude-3-opus")
	assert.NotNil(t, claude)
	assert.Equal(t, 0.000015, claude.InputCostPerToken)

	// New DB entries should be added.
	gemini := registry.GetPrice("gemini-1.5-pro")
	assert.NotNil(t, gemini)
}

// TestModelPriceRegistry_MergeDB_ScopedToExactKey guards against an earlier
// version of this fix that swept the whole registry for any key whose
// NormalizeModelName matched the DB override's key, silently clobbering
// unrelated aliases that happen to share a normalized form. A DB override
// for the plain model must never leak into an independently, deliberately
// priced alias like "yandex/gpt-5.1" (see llmarena/services default.libsonnet)
// unless the DB record names that alias's own exact key.
func TestModelPriceRegistry_MergeDB_ScopedToExactKey(t *testing.T) {
	registry := NewModelPriceRegistry()

	registry.Update(map[string]*ModelPrice{
		"gpt-5.1":        {InputCostPerToken: 1.625e-06},
		"yandex/gpt-5.1": {InputCostPerToken: 1.22353e-05},
	})

	registry.MergeDB(map[string]*ModelPrice{
		"gpt-5.1": {InputCostPerToken: 9.99e-06},
	})

	plain := registry.GetPrice("gpt-5.1")
	require.NotNil(t, plain)
	assert.Equal(t, 9.99e-06, plain.InputCostPerToken, "plain gpt-5.1 should pick up the DB override")

	yandex := registry.GetPrice("yandex/gpt-5.1")
	require.NotNil(t, yandex)
	assert.Equal(t, 1.22353e-05, yandex.InputCostPerToken, "yandex/gpt-5.1 must be untouched — the DB override didn't name it")
}

func TestModelPriceRegistry_GetPrice_NotFound(t *testing.T) {
	registry := NewModelPriceRegistry()

	// Empty registry
	result := registry.GetPrice("nonexistent-model")
	assert.Nil(t, result)

	// After adding some prices, lookup a model that doesn't exist
	registry.Update(map[string]*ModelPrice{
		"gpt-4": {InputCostPerToken: 0.00003},
	})

	result = registry.GetPrice("claude-3-opus")
	assert.Nil(t, result, "GetPrice should return nil for a model not in the registry")
}

func TestUpdateDBModels_PreservesStaticAndMapsDB(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "static-global", RPM: 10},
		{Name: "static-specific", Credential: "yaml-1", RPM: 20},
		{Name: "static-real", Model: "real-static", RPM: 30},
	}
	manager := New(logger, 100, staticModels)

	staticCreds := []config.CredentialConfig{
		{Name: "yaml-1"},
		{Name: "yaml-2"},
	}
	manager.LoadModelsFromConfig(staticCreds)

	dbModels := []config.ModelRPMConfig{
		{Name: "db-global", RPM: 5},
		{Name: "db-specific", Credential: "db-cred-1", RPM: 7, TPM: 9, Model: "real-db"},
		{Name: "db-unknown", Credential: "missing", RPM: 11},
	}
	dbCreds := []config.CredentialConfig{
		{Name: "db-cred-1"},
		{Name: "db-model-foo"},
	}
	allCreds := append(append([]config.CredentialConfig(nil), staticCreds...), dbCreds...)

	manager.UpdateDBModels(dbModels, staticCreds, allCreds)

	assert.ElementsMatch(t, []string{"yaml-1", "yaml-2"}, manager.GetCredentialsForModel("static-global"))
	assert.ElementsMatch(t, []string{"yaml-1", "yaml-2"}, manager.GetCredentialsForModel("db-global"))
	assert.ElementsMatch(t, []string{"db-cred-1"}, manager.GetCredentialsForModel("db-specific"))
	assert.Nil(t, manager.GetCredentialsForModel("db-unknown"))

	// DB model with a specific credential goes into the per-credential map.
	real, ok := manager.GetRealModelNameForCredential("db-specific", "db-cred-1")
	assert.True(t, ok)
	assert.Equal(t, "real-db", real)

	// Global GetRealModelName should NOT find it (it has a credential).
	_, ok = manager.GetRealModelName("db-specific")
	assert.False(t, ok)

	real, ok = manager.GetRealModelName("static-real")
	assert.True(t, ok)
	assert.Equal(t, "real-static", real)
}

// TestUpdateDBModels_StaticRealNameNotOverriddenByDB verifies that a static
// models[].model mapping (e.g. "anthropic/claude-opus-4.7" → "global.anthropic.claude-opus-4-7")
// is never replaced by a conflicting entry from the LiteLLM DB sync.
// Regression test: without the fix, UpdateDBModels would overwrite staticModelRealNames
// with DB values, causing requests to be forwarded with the wrong model name and
// returning empty responses with 0 tokens after the first sync cycle.
func TestUpdateDBModels_StaticRealNameNotOverriddenByDB(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "anthropic/claude-opus-4.7", Model: "global.anthropic.claude-opus-4-7", RPM: 1000},
		{Name: "z-ai/glm-4.7-flash", Model: "zai.glm-4.7-flash", RPM: 1000},
	}
	m := New(logger, 100, staticModels)

	staticCreds := []config.CredentialConfig{{Name: "cred-1"}}
	m.LoadModelsFromConfig(staticCreds)

	// Simulate DB sync where LiteLLM has a conflicting model field
	// (e.g. the DB stores "claude-opus-4" instead of the correct "global.anthropic.claude-opus-4-7")
	dbModels := []config.ModelRPMConfig{
		{Name: "anthropic/claude-opus-4.7", Model: "claude-opus-4", RPM: 500, Credential: "db-cred"},
		{Name: "z-ai/glm-4.7-flash", Model: "wrong-real-name", RPM: 500, Credential: "db-cred"},
	}
	dbCreds := []config.CredentialConfig{{Name: "db-cred"}}
	allCreds := append(append([]config.CredentialConfig(nil), staticCreds...), dbCreds...)

	m.UpdateDBModels(dbModels, staticCreds, allCreds)

	// Static real names must survive the DB sync unchanged
	real, ok := m.GetRealModelName("anthropic/claude-opus-4.7")
	assert.True(t, ok)
	assert.Equal(t, "global.anthropic.claude-opus-4-7", real,
		"DB sync must not overwrite static models[].model mapping")

	real, ok = m.GetRealModelName("z-ai/glm-4.7-flash")
	assert.True(t, ok)
	assert.Equal(t, "zai.glm-4.7-flash", real,
		"DB sync must not overwrite static models[].model mapping")
}

func TestUpdateDBModels_DBOnlyGlobalMapping(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	manager := New(logger, 100, []config.ModelRPMConfig{})

	staticCreds := []config.CredentialConfig{}
	dbCreds := []config.CredentialConfig{
		{Name: "db-cred-1"},
		{Name: "db-model-foo"},
	}
	dbModels := []config.ModelRPMConfig{
		{Name: "db-global", RPM: 5},
	}

	manager.UpdateDBModels(dbModels, staticCreds, dbCreds)

	creds := manager.GetCredentialsForModel("db-global")
	assert.ElementsMatch(t, []string{"db-cred-1"}, creds)
}

// TestUpdateDBModels_DBModelResponsesOnly covers the primary "AIR instead of LiteLLM"
// deployment shape: a model synced from the LiteLLM DB (model_info.mode: "responses",
// translated by model_table.go into ModelRPMConfig.ResponsesOnly) must be converted to
// Responses API shape exactly like a static config.yaml entry would be. Before this fix,
// modelResponsesOnly/modelResponsesOnlyPerCred were only ever populated from static
// models in New(), so a DB-only responses_only model was silently never converted and
// every request to it 400d upstream.
func TestUpdateDBModels_DBModelResponsesOnly(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	m := New(logger, 100, nil)
	staticCreds := []config.CredentialConfig{}
	dbCreds := []config.CredentialConfig{{Name: "db-cred-1"}}

	dbModels := []config.ModelRPMConfig{
		{Name: "gpt-5-pro", Credential: "db-cred-1", RPM: 100, ResponsesOnly: true},
		{Name: "gpt-4o-mini", Credential: "db-cred-1", RPM: 100},
	}
	m.UpdateDBModels(dbModels, staticCreds, dbCreds)

	assert.True(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "db-cred-1"),
		"a DB-synced model_info.mode:responses model must be flagged responses_only")
	assert.False(t, m.IsResponsesOnlyForCredential("gpt-4o-mini", "db-cred-1"))
}

// TestUpdateDBModels_ResponsesOnlyClearedWhenDBModelRemoved verifies that responses_only
// for a DB-only model (no static config.yaml entry) disappears on the next sync cycle
// once LiteLLM stops reporting model_info.mode: "responses" for it (e.g. the deployment
// was reconfigured or removed) -- the flag must not linger from a stale sync.
func TestUpdateDBModels_ResponsesOnlyClearedWhenDBModelRemoved(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	m := New(logger, 100, nil)
	staticCreds := []config.CredentialConfig{}
	dbCreds := []config.CredentialConfig{{Name: "db-cred-1"}}

	m.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-5-pro", Credential: "db-cred-1", RPM: 100, ResponsesOnly: true},
	}, staticCreds, dbCreds)
	assert.True(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "db-cred-1"))

	// Next sync cycle: LiteLLM no longer reports this model as responses_only (mode
	// changed, or the model_table.go translation no longer sees mode: "responses").
	m.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "gpt-5-pro", Credential: "db-cred-1", RPM: 100, ResponsesOnly: false},
	}, staticCreds, dbCreds)
	assert.False(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "db-cred-1"),
		"responses_only must be rebuilt fresh each sync, not accumulate from a stale one")
}

// TestUpdateDBModels_StaticResponsesOnlyNotLostAfterDBSync mirrors
// TestUpdateDBModels_StaticRealNameNotOverriddenByDB for the responses_only flag: a
// static config.yaml responses_only:true entry must survive DB sync cycles unrelated to
// it, the same way staticModelRealNames does via its own static snapshot.
func TestUpdateDBModels_StaticResponsesOnlyNotLostAfterDBSync(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-5-pro", Credential: "openai_main", ResponsesOnly: true, RPM: 100},
	}
	m := New(logger, 100, staticModels)
	staticCreds := []config.CredentialConfig{{Name: "openai_main"}}
	m.LoadModelsFromConfig(staticCreds)

	dbCreds := []config.CredentialConfig{{Name: "db-cred-1"}}
	allCreds := append(append([]config.CredentialConfig(nil), staticCreds...), dbCreds...)

	// Unrelated DB models sync in, repeatedly -- must never touch the static entry.
	for i := 0; i < 2; i++ {
		m.UpdateDBModels([]config.ModelRPMConfig{
			{Name: "unrelated-model", Credential: "db-cred-1", RPM: 5},
		}, staticCreds, allCreds)
		assert.True(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "openai_main"),
			"static responses_only must survive DB sync cycle %d", i)
	}
}

// TestGetRealModelNameForCredential_SameAliasMultipleProviders verifies that the same model
// alias (e.g. "claude-haiku-4.5") resolves to the correct real name for each credential,
// even when Bedrock and OpenRouter both expose it under the same name but with different
// provider-specific identifiers.
func TestGetRealModelNameForCredential_SameAliasMultipleProviders(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{
			Name:       "claude-haiku-4.5",
			Model:      "global.anthropic.claude-haiku-4-5-20251001-v1:0",
			Credential: "bedrock_aws",
			RPM:        100,
		},
		{
			Name:       "claude-haiku-4.5",
			Model:      "anthropic/claude-haiku-4.5",
			Credential: "openrouter",
			RPM:        100,
		},
	}
	m := New(logger, 100, staticModels)

	// Each credential gets its own correct real name.
	real, ok := m.GetRealModelNameForCredential("claude-haiku-4.5", "bedrock_aws")
	assert.True(t, ok)
	assert.Equal(t, "global.anthropic.claude-haiku-4-5-20251001-v1:0", real)

	real, ok = m.GetRealModelNameForCredential("claude-haiku-4.5", "openrouter")
	assert.True(t, ok)
	assert.Equal(t, "anthropic/claude-haiku-4.5", real)

	// Global lookup finds nothing (all entries are credential-specific).
	_, ok = m.GetRealModelName("claude-haiku-4.5")
	assert.False(t, ok)

	// Credential that has no mapping falls through to global (nothing here).
	_, ok = m.GetRealModelNameForCredential("claude-haiku-4.5", "unknown-cred")
	assert.False(t, ok)
}

// TestIsResponsesOnlyForCredential_SameAliasMultipleProviders reproduces a
// real misconfiguration: the same public alias ("gpt-5-pro") served by two
// credentials on different providers, only one of which is actually
// Responses-API-exclusive. responses_only must apply only to the credential
// it was configured on, not leak onto every credential that happens to share
// the alias.
func TestIsResponsesOnlyForCredential_SameAliasMultipleProviders(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{
			Name:          "gpt-5-pro",
			Credential:    "openai_main",
			ResponsesOnly: true,
			RPM:           100,
		},
		{
			Name:       "gpt-5-pro",
			Credential: "openrouter_fallback",
			RPM:        100,
		},
	}
	m := New(logger, 100, staticModels)

	assert.True(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "openai_main"),
		"the credential responses_only was actually set on must be flagged")
	assert.False(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "openrouter_fallback"),
		"a fallback credential for the same alias that never opted in must not be converted to Responses API shape")
	assert.False(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "unknown-cred"))
}

// TestIsResponsesOnlyForCredential_FallbackToGlobal verifies that a
// responses_only entry with no credential set (the pre-existing global
// behavior) still applies regardless of which credential ends up serving
// that alias.
func TestIsResponsesOnlyForCredential_FallbackToGlobal(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-5-pro", ResponsesOnly: true, RPM: 100},
	}
	m := New(logger, 100, staticModels)

	assert.True(t, m.IsResponsesOnlyForCredential("gpt-5-pro", "any-credential"))
}

// TestGetRealModelNameForCredential_FallbackToGlobal verifies that when a model has a
// global real name (no credential in config) and is routed to any credential, the global
// real name is used as fallback.
func TestGetRealModelNameForCredential_FallbackToGlobal(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "my-model", Model: "real-provider-name", RPM: 100},
	}
	m := New(logger, 100, staticModels)

	// Any credential gets the global real name.
	real, ok := m.GetRealModelNameForCredential("my-model", "any-cred")
	assert.True(t, ok)
	assert.Equal(t, "real-provider-name", real)

	// Global lookup also works.
	real, ok = m.GetRealModelName("my-model")
	assert.True(t, ok)
	assert.Equal(t, "real-provider-name", real)
}

func TestGetRemoteModels_CacheExpiryRace(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	manager := New(logger, 100, []config.ModelRPMConfig{})

	// Create a mock HTTP server that responds with a models list
	server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Header().Set("Content-Type", "application/json")
			models := map[string]interface{}{
				"object": "list",
				"data": []map[string]string{
					{"id": "gpt-4", "object": "model", "owned_by": "openai"},
					{"id": "gpt-3.5-turbo", "object": "model", "owned_by": "openai"},
				},
			}
			err := json.NewEncoder(w).Encode(models)
			assert.Nil(t, err)
		} else {
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	cred := &config.CredentialConfig{
		Name:    "test-proxy",
		Type:    config.ProviderTypeProxy,
		BaseURL: server.URL,
		APIKey:  "test-key",
	}

	// Run concurrent reads to test cache logic under concurrency
	// Note: Using 10 goroutines instead of 100 because:
	// - httputil has minProxyFetchInterval = 100ms rate limiting per credential
	// - 100 goroutines * 100ms = 10 seconds minimum (exceeds 5s default timeout)
	// - 10 goroutines * 100ms = 1 second (fits within timeout)
	// This still thoroughly tests concurrent access and caching behavior
	done := make(chan bool, 10)
	for i := 0; i < 10; i++ {
		go func() {
			models := manager.GetRemoteModels(cred)
			if len(models) > 0 {
				// Successfully fetched models from cache/server
				assert.Equal(t, 2, len(models))
				assert.Equal(t, "gpt-4", models[0].ID)
			}
			done <- true
		}()
	}

	for i := 0; i < 10; i++ {
		<-done
	}
}

func TestManager_GetModelWeightForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4o", Credential: "ours", Weight: 200},
		{Name: "gpt-4o", Credential: "azure"}, // no weight → unset
		{Name: "shared", Weight: 7},           // global entry (no credential)
	}
	m := New(logger, 50, staticModels)

	assert.Equal(t, 200, m.GetModelWeightForCredential("gpt-4o", "ours"), "credential-specific override")
	assert.Equal(t, 0, m.GetModelWeightForCredential("gpt-4o", "azure"), "unset model weight is 0")
	assert.Equal(t, 7, m.GetModelWeightForCredential("shared", "anyone"), "falls back to global entry")
	assert.Equal(t, 0, m.GetModelWeightForCredential("unknown-model", "ours"), "untracked model is 0")
}

func TestManager_GetModelWeightForCredential_DBSpecificUnsetFallsBackToStaticGlobal(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	staticModels := []config.ModelRPMConfig{
		{Name: "shared", Weight: 7},
	}
	m := New(logger, 50, staticModels)

	staticCreds := []config.CredentialConfig{{Name: "yaml-cred"}}
	dbCreds := []config.CredentialConfig{{Name: "db-cred"}}
	allCreds := append(append([]config.CredentialConfig(nil), staticCreds...), dbCreds...)
	dbModels := []config.ModelRPMConfig{
		{Name: "shared", Credential: "db-cred"},
	}

	m.UpdateDBModels(dbModels, staticCreds, allCreds)

	assert.Equal(t, 7, m.GetModelWeightForCredential("shared", "db-cred"),
		"DB credential-specific unset weight must not block the global YAML weight")
}

func TestManager_SetModelPriorityForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	m := New(logger, 50, nil)

	assert.Equal(t, 0, m.GetModelPriorityForCredential("gpt-4o", "proxy-a"), "nothing learned yet")

	m.SetModelPriorityForCredential("gpt-4o", "proxy-a", 200)
	assert.Equal(t, 200, m.GetModelPriorityForCredential("gpt-4o", "proxy-a"))
	// A different credential for the same model is unaffected.
	assert.Equal(t, 0, m.GetModelPriorityForCredential("gpt-4o", "proxy-b"))

	// Priority 0 (a valid default-group value, not a sentinel — see doc comment on
	// SetModelPriorityForCredential) clears any previously learned entry, same as a
	// negative value would.
	m.SetModelPriorityForCredential("gpt-4o", "proxy-a", 0)
	assert.Equal(t, 0, m.GetModelPriorityForCredential("gpt-4o", "proxy-a"))
}

func TestManager_ReplaceModelPrioritiesForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	m := New(logger, 50, nil)

	m.ReplaceModelPrioritiesForCredential("proxy-a", map[string]int{
		"gpt-4o":           100,
		"claude-3-opus":    200,
		"best-group":       0,  // review_158 #14: a learned 0 IS a real, stored value
		"invalid-negative": -1, // still dropped
	})

	assert.Equal(t, 100, m.GetModelPriorityForCredential("gpt-4o", "proxy-a"))
	assert.Equal(t, 200, m.GetModelPriorityForCredential("claude-3-opus", "proxy-a"))

	// review_158 #14: "upstream serves this model in its best group (0)" must be
	// distinguishable from "nothing learned" — LearnedModelPriorityForCredential's ok flag
	// carries that. A learned 0 is authoritative and must not fall through to the
	// credential's static priority: field.
	p, ok := m.LearnedModelPriorityForCredential("best-group", "proxy-a")
	assert.Equal(t, 0, p)
	assert.True(t, ok, "learned priority 0 must read back as learned")

	_, ok = m.LearnedModelPriorityForCredential("invalid-negative", "proxy-a")
	assert.False(t, ok, "a negative priority is dropped, not stored")

	_, ok = m.LearnedModelPriorityForCredential("never-seen", "proxy-a")
	assert.False(t, ok, "a model no poll ever reported reads back as not-learned")

	// A second poll cycle with a different snapshot fully replaces the first —
	// "claude-3-opus" must be gone, not merged.
	m.ReplaceModelPrioritiesForCredential("proxy-a", map[string]int{
		"gpt-4o": 300,
	})
	assert.Equal(t, 300, m.GetModelPriorityForCredential("gpt-4o", "proxy-a"))
	assert.Equal(t, 0, m.GetModelPriorityForCredential("claude-3-opus", "proxy-a"), "stale entry from the previous snapshot must be cleared")

	// Another credential's priorities for the same model are untouched by proxy-a's replace.
	m.SetModelPriorityForCredential("gpt-4o", "proxy-b", 50)
	m.ReplaceModelPrioritiesForCredential("proxy-a", nil)
	assert.Equal(t, 0, m.GetModelPriorityForCredential("gpt-4o", "proxy-a"))
	assert.Equal(t, 50, m.GetModelPriorityForCredential("gpt-4o", "proxy-b"))
}

func TestManager_ReplaceModelPriorityTiersForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	m := New(logger, 50, nil)

	// The stored slice is sorted ascending by priority at build time
	// (proxy.buildModelPriorityTiers); the getter preserves that order.
	m.ReplaceModelPriorityTiersForCredential("usa03", map[string][]httputil.ModelPriorityTier{
		"gemini-2.5-flash": {
			{Priority: 1, Weight: 40, LimitRPM: 200, CurrentRPM: 5},
			{Priority: 2, Weight: 1, LimitRPM: 500, CurrentRPM: 10},
		},
	})

	tiers := m.GetModelPriorityTiersForCredential("gemini-2.5-flash", "usa03")
	require.Len(t, tiers, 2)
	assert.Equal(t, 1, tiers[0].Priority, "returned in stored (ascending) order")
	assert.Equal(t, 2, tiers[1].Priority)

	// Scalar getter derives MIN over the live tiers.
	assert.Equal(t, 1, m.GetModelPriorityForCredential("gemini-2.5-flash", "usa03"))

	// tier 1 saturated → scalar lifts to the next live tier.
	m.ReplaceModelPriorityTiersForCredential("usa03", map[string][]httputil.ModelPriorityTier{
		"gemini-2.5-flash": {
			{Priority: 1, Weight: 40, LimitRPM: 200, CurrentRPM: 200},
			{Priority: 2, Weight: 1, LimitRPM: 500, CurrentRPM: 10},
		},
	})
	assert.Equal(t, 2, m.GetModelPriorityForCredential("gemini-2.5-flash", "usa03"))

	// no tier live → scalar exposes the WORST (highest) priority overall, never 0 and
	// never the cheapest — matches the scalar path's trackWorstPriority so a fully
	// exhausted multi-tier proxy does not advertise itself as cheap down the chain.
	m.ReplaceModelPriorityTiersForCredential("usa03", map[string][]httputil.ModelPriorityTier{
		"gemini-2.5-flash": {
			{Priority: 1, Banned: true},
			{Priority: 2, Banned: true},
		},
	})
	assert.Equal(t, 2, m.GetModelPriorityForCredential("gemini-2.5-flash", "usa03"))

	// nil snapshot clears; a different credential is untouched.
	m.ReplaceModelPriorityTiersForCredential("ger01", map[string][]httputil.ModelPriorityTier{
		"gpt-5": {{Priority: 1}, {Priority: 3}},
	})
	m.ReplaceModelPriorityTiersForCredential("usa03", nil)
	assert.Nil(t, m.GetModelPriorityTiersForCredential("gemini-2.5-flash", "usa03"))
	assert.Len(t, m.GetModelPriorityTiersForCredential("gpt-5", "ger01"), 2)
}

func newDBAliasManager(t *testing.T) *Manager {
	t.Helper()
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	credential := config.CredentialConfig{Name: "vllm-a", Type: config.ProviderTypeVLLM}
	manager := New(logger, 100, nil)
	manager.SetCredentials([]config.CredentialConfig{credential})
	manager.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "qwen-fast", Model: "qwen-fp8", Credential: credential.Name},
		{Name: "gpt-oss-120b", Credential: credential.Name},
	}, nil, []config.CredentialConfig{credential})
	return manager
}

func TestDBPublicModelAlias_ResolvesToTargetAndIsListed(t *testing.T) {
	manager := newDBAliasManager(t)
	manager.SetDBPublicModelAliases(map[string]string{"qwen-flash": "qwen-fast"})

	canonical, isAlias, err := manager.ResolvePublicModelAlias("qwen-flash")
	require.NoError(t, err)
	assert.True(t, isAlias)
	assert.Equal(t, "qwen-fast", canonical)
	assert.True(t, manager.IsClientModelIDRoutable("qwen-flash"))

	// Clients still discover the alias next to its target (the /v1/models path).
	assert.Equal(t, []string{"gpt-oss-120b", "qwen-fast", "qwen-flash"},
		responseModelIDs(manager.GetAllModelsScoped(scope.AdminContext())))

	// A key limited to either name may use the alias; one limited to another model may not.
	assert.True(t, manager.IsModelIDAllowedByScope("qwen-flash", []string{"qwen-flash"}))
	assert.True(t, manager.IsModelIDAllowedByScope("qwen-flash", []string{"qwen-fast"}))
	assert.False(t, manager.IsModelIDAllowedByScope("qwen-flash", []string{"gpt-oss-120b"}))
	assert.False(t, manager.IsModelIDAllowedByScope("qwen-fast", []string{"qwen-flash"}),
		"the target must not gain permission from a scope that only lists the alias")
}

func TestDBPublicModelAlias_RealModelWinsOverAlias(t *testing.T) {
	manager := newDBAliasManager(t)
	manager.SetDBPublicModelAliases(map[string]string{"gpt-oss-120b": "qwen-fast"})

	_, isAlias, err := manager.ResolvePublicModelAlias("gpt-oss-120b")
	require.NoError(t, err)
	assert.False(t, isAlias, "a routable model is never shadowed by an alias of the same name")
}

func TestDBPublicModelAlias_ConfiguredAliasWins(t *testing.T) {
	manager := newDBAliasManager(t)
	manager.SetDBPublicModelAliases(map[string]string{"qwen-flash": "qwen-fast"})
	manager.SetPublicModelAliases(map[string]string{"qwen-flash": "gpt-oss-120b"})

	canonical, isAlias, err := manager.ResolvePublicModelAlias("qwen-flash")
	require.NoError(t, err)
	assert.True(t, isAlias)
	assert.Equal(t, "gpt-oss-120b", canonical)

	// The configured alias survives a DB sync in either order.
	manager.SetDBPublicModelAliases(map[string]string{"qwen-flash": "qwen-fast", "other": "qwen-fast"})
	canonical, _, err = manager.ResolvePublicModelAlias("qwen-flash")
	require.NoError(t, err)
	assert.Equal(t, "gpt-oss-120b", canonical)
	canonical, isAlias, err = manager.ResolvePublicModelAlias("other")
	require.NoError(t, err)
	assert.True(t, isAlias)
	assert.Equal(t, "qwen-fast", canonical)
}

func TestDBPublicModelAlias_SyncReplacesTheSet(t *testing.T) {
	manager := newDBAliasManager(t)
	manager.SetDBPublicModelAliases(map[string]string{"qwen-flash": "qwen-fast"})
	manager.SetDBPublicModelAliases(map[string]string{"qwen-flash": "qwen-fast"}) // unchanged sync

	manager.SetDBPublicModelAliases(map[string]string{"qwen-turbo": "qwen-fast"})
	_, gone, err := manager.ResolvePublicModelAlias("qwen-flash")
	require.NoError(t, err)
	assert.False(t, gone, "an alias removed from router_settings stops resolving")
	listed := responseModelIDs(manager.GetAllModelsScoped(scope.AdminContext()))
	assert.NotContains(t, listed, "qwen-flash")
	assert.Contains(t, listed, "qwen-turbo")

	// An alias whose target has no deployment left is not routable.
	manager.SetDBPublicModelAliases(map[string]string{"qwen-turbo": "missing"})
	_, _, err = manager.ResolvePublicModelAlias("qwen-turbo")
	assert.Error(t, err)
}

func TestManager_GetConfiguredModelPriorityForCredential(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))

	zero, twenty, thirty := 0, 20, 30
	staticModels := []config.ModelRPMConfig{
		{Name: "gpt-4o", Credential: "ours", Priority: &twenty},
		{Name: "gpt-4o", Credential: "azure"}, // unset → inherit credential priority
		{Name: "zero-group", Credential: "ours", Priority: &zero},
		{Name: "shared", Priority: &thirty}, // global entry (no credential)
		{Name: "shared", Credential: "ours"},
	}
	m := New(logger, 50, staticModels)

	p, ok := m.GetConfiguredModelPriorityForCredential("gpt-4o", "ours")
	assert.True(t, ok)
	assert.Equal(t, 20, p)

	_, ok = m.GetConfiguredModelPriorityForCredential("gpt-4o", "azure")
	assert.False(t, ok, "unset model priority stays unset — the credential's own priority decides")

	p, ok = m.GetConfiguredModelPriorityForCredential("zero-group", "ours")
	assert.True(t, ok, "explicit 0 is a real group")
	assert.Equal(t, 0, p)

	p, ok = m.GetConfiguredModelPriorityForCredential("shared", "ours")
	assert.True(t, ok, "credential-specific unset entry falls through to the global one")
	assert.Equal(t, 30, p)

	p, ok = m.GetConfiguredModelPriorityForCredential("shared", "anyone")
	assert.True(t, ok)
	assert.Equal(t, 30, p, "global entry applies to any credential")

	_, ok = m.GetConfiguredModelPriorityForCredential("unknown-model", "ours")
	assert.False(t, ok)
}

func TestManager_GetConfiguredModelPriorityForCredential_FromDB(t *testing.T) {
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelError}))
	m := New(logger, 50, nil)

	twenty := 20
	m.UpdateDBModels(
		[]config.ModelRPMConfig{{Name: "gpt-4o", Credential: "db-cred", Priority: &twenty}},
		nil,
		[]config.CredentialConfig{{Name: "db-cred"}},
	)

	p, ok := m.GetConfiguredModelPriorityForCredential("gpt-4o", "db-cred")
	assert.True(t, ok)
	assert.Equal(t, 20, p)

	// Dropping the DB model clears the override with it.
	m.UpdateDBModels(nil, nil, nil)
	_, ok = m.GetConfiguredModelPriorityForCredential("gpt-4o", "db-cred")
	assert.False(t, ok)
}
