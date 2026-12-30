package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	modeltable "github.com/mixaill76/auto_ai_router/internal/litellmdb/model_table"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/modelupdate"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSplitCredentialModel(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected []string
	}{
		{
			name:     "standard format",
			input:    "openai_main:gpt-4o",
			expected: []string{"openai_main", "gpt-4o"},
		},
		{
			name:     "with multiple colons in model name",
			input:    "openai_main:gpt-4o:turbo",
			expected: []string{"openai_main", "gpt-4o:turbo"},
		},
		{
			name:     "simple names",
			input:    "cred1:model1",
			expected: []string{"cred1", "model1"},
		},
		{
			name:     "with dashes and underscores",
			input:    "openai_backup:gpt-3.5-turbo",
			expected: []string{"openai_backup", "gpt-3.5-turbo"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := modelupdate.SplitCredentialModel(tt.input)
			assert.Equal(t, tt.expected, result)
		})
	}
}

func TestInitializeModelManagerKeepsBackendRateLimitsBehindClientSurface(t *testing.T) {
	cfg := &config.Config{
		Server: config.ServerConfig{DefaultModelsRPM: -1},
		Fail2Ban: config.Fail2BanConfig{
			MaxAttempts: 3,
			BanDuration: time.Minute,
			ErrorCodes:  []int{429},
		},
		Credentials: []config.CredentialConfig{{
			Name: "provider", Type: config.ProviderTypeOpenAI, RPM: -1, TPM: -1,
		}},
		Models: []config.ModelRPMConfig{{
			Name: "backend-chat", Credential: "provider", RPM: 7, TPM: 70,
		}},
		ModelAlias:     map[string]string{"public/chat": "backend-chat"},
		ClientModelIDs: []string{"public/chat"},
	}
	logger := slog.New(slog.DiscardHandler)
	_, limiter, bal, _ := initializeBalancer(cfg, logger, nil, nil)
	manager := initializeModelManager(logger, cfg, limiter, bal)

	assert.Equal(t, 7, limiter.GetModelLimitRPM("provider", "backend-chat"))
	assert.Equal(t, 70, limiter.GetModelLimitTPM("provider", "backend-chat"))
	assert.Equal(t, -1, limiter.GetModelLimitRPM("provider", "public/chat"))
	models := manager.GetClientModels()
	if assert.Len(t, models.Data, 1) {
		assert.Equal(t, "public/chat", models.Data[0].ID)
	}
}

func TestInitializeModelManagerRegistersAcceptedModelAliases(t *testing.T) {
	cfg := &config.Config{
		Server: config.ServerConfig{DefaultModelsRPM: -1},
		Credentials: []config.CredentialConfig{{
			Name: "provider", Type: config.ProviderTypeOpenAI, RPM: -1, TPM: -1,
		}},
		Models: []config.ModelRPMConfig{{
			Name: "backend-chat", Credential: "provider", RPM: 7, TPM: 70,
		}},
		ModelAlias:         map[string]string{"public/chat": "backend-chat"},
		ClientModelIDs:     []string{"public/chat"},
		AcceptedModelAlias: map[string]string{"legacy-chat": "public/chat"},
	}
	logger := slog.New(slog.DiscardHandler)
	_, limiter, bal, _ := initializeBalancer(cfg, logger, nil, nil)
	manager := initializeModelManager(logger, cfg, limiter, bal)

	assert.True(t, manager.IsClientModelIDRoutable("legacy-chat"))
	canonical, alias, err := manager.ResolvePublicModelAlias("legacy-chat")
	require.NoError(t, err)
	assert.True(t, alias)
	assert.Equal(t, "public/chat", canonical)

	models := manager.GetClientModels()
	require.Len(t, models.Data, 1)
	assert.Equal(t, "public/chat", models.Data[0].ID)
}

// TestInitializeBalancerReturnsHybridBackendForCallerToClose is a regression
// test: initializeBalancer must NOT close the HybridBackend itself (a defer
// inside the function would fire when it returns, within microseconds of
// construction, killing the background writeWorker/syncWorker before the
// server ever serves a request — see the bug this signature change fixes).
// Instead it must hand the HybridBackend back so main() owns its lifetime.
func TestInitializeBalancerReturnsHybridBackendForCallerToClose(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	baseCfg := &config.Config{
		Server: config.ServerConfig{DefaultModelsRPM: -1},
	}

	t.Run("hybrid enabled with a redis backend", func(t *testing.T) {
		cfg := *baseCfg
		cfg.Redis = config.RedisConfig{Hybrid: true, SyncInterval: time.Minute}
		redisBackend := ratelimit.NewRedisBackendFromClient(nil, "test:")

		_, _, _, hybridBackend := initializeBalancer(&cfg, logger, redisBackend, nil)
		require.NotNil(t, hybridBackend, "expected a non-nil HybridBackend when Redis.Hybrid is set with a redisBackend")
		hybridBackend.Close() // must not already be closed; a double-close would hang/panic otherwise
	})

	t.Run("hybrid disabled", func(t *testing.T) {
		cfg := *baseCfg
		cfg.Redis = config.RedisConfig{Hybrid: false}
		redisBackend := ratelimit.NewRedisBackendFromClient(nil, "test:")

		_, _, _, hybridBackend := initializeBalancer(&cfg, logger, redisBackend, nil)
		assert.Nil(t, hybridBackend)
	})

	t.Run("no redis backend", func(t *testing.T) {
		cfg := *baseCfg
		cfg.Redis = config.RedisConfig{Hybrid: true, SyncInterval: time.Minute}

		_, _, _, hybridBackend := initializeBalancer(&cfg, logger, nil, nil)
		assert.Nil(t, hybridBackend)
	})
}

func TestBalancerRedisBackend(t *testing.T) {
	own := ratelimit.NewRedisBackendFromClient(nil, "ru01")

	t.Run("default balancer prefix (equal to key prefix) keeps the deployment backend", func(t *testing.T) {
		got := balancerRedisBackend(config.RedisConfig{KeyPrefix: "ru01", BalancerKeyPrefix: "ru01"}, own)
		assert.Same(t, own, got)
	})

	t.Run("empty balancer prefix in a code-built config keeps the deployment backend", func(t *testing.T) {
		got := balancerRedisBackend(config.RedisConfig{KeyPrefix: "ru01"}, own)
		assert.Same(t, own, got)
	})

	t.Run("balancer prefix namespaces only the limiter backend", func(t *testing.T) {
		got := balancerRedisBackend(config.RedisConfig{KeyPrefix: "ru01", BalancerKeyPrefix: "air-balancer:"}, own)
		assert.Equal(t, "air-balancer:", got.KeyPrefix())
		assert.Equal(t, "ru01", own.KeyPrefix(), "the deployment's own backend (budget/auth/response store) must keep its prefix")
	})
}

// TestConnectRedisWithRetry_BoundedByOverallDeadline is a regression test for
// the ~75s worst-case startup block found in review: connectRedisWithRetry
// must give up and fall back to nil well before its full
// (attempts x (connect+ping timeout)) + backoff-sum arithmetic would allow,
// so the HTTP listener/readiness probe is never held up for over a minute on
// a genuine (not just cold-start-blip) Redis outage.
func TestConnectRedisWithRetry_BoundedByOverallDeadline(t *testing.T) {
	// Bind then immediately close a local port: connecting to it afterward
	// fails fast with "connection refused" (not a timeout), so this test
	// exercises the retry/backoff/deadline bookkeeping, not raw dial latency.
	l, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := l.Addr().String()
	require.NoError(t, l.Close())

	cfg := config.RedisConfig{
		InitAddresses:     []string{addr},
		ForceSingleClient: true,
		ConnectTimeout:    time.Second,
	}
	logger := slog.New(slog.DiscardHandler)

	start := time.Now()
	rb := connectRedisWithRetry(cfg, logger, monitoring.New(false))
	elapsed := time.Since(start)

	assert.Nil(t, rb, "expected fallback to nil against an unreachable address")
	assert.Less(t, elapsed, 20*time.Second,
		fmt.Sprintf("connectRedisWithRetry took %s — should be bounded well under the old ~75s worst case", elapsed))
}

// startDrainTestServer serves handler the way main does: request contexts
// derive from a context that drainHTTP can cancel.
func startDrainTestServer(t *testing.T, handler http.HandlerFunc) (*http.Server, context.CancelFunc, string) {
	t.Helper()
	reqCtx, cancelRequests := context.WithCancel(context.Background())
	t.Cleanup(cancelRequests)
	server := &http.Server{
		Handler:     handler,
		BaseContext: func(net.Listener) context.Context { return reqCtx },
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	go func() { _ = server.Serve(ln) }()
	t.Cleanup(func() { _ = server.Close() })
	return server, cancelRequests, "http://" + ln.Addr().String()
}

// sendDrainTestRequest issues a GET in the background; the returned channel
// yields the request's error once it completes.
func sendDrainTestRequest(url string) <-chan error {
	done := make(chan error, 1)
	go func() {
		resp, err := http.Get(url)
		if err == nil {
			_ = resp.Body.Close()
		}
		done <- err
	}()
	return done
}

func TestDrainHTTP_LetsRequestsFinishWithinTimeout(t *testing.T) {
	ctxErr := make(chan error, 1)
	started := make(chan struct{})
	server, cancelRequests, url := startDrainTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		close(started)
		time.Sleep(100 * time.Millisecond)
		ctxErr <- r.Context().Err()
		w.WriteHeader(http.StatusOK)
	})
	done := sendDrainTestRequest(url)
	<-started

	drainHTTP(slog.New(slog.DiscardHandler), server, cancelRequests, 5*time.Second, 5*time.Second)

	require.NoError(t, <-done)
	assert.NoError(t, <-ctxErr, "a request that finishes within shutdown_timeout must not be cancelled")
}

// TestDrainHTTP_CancelsRequestsPastTimeout is the regression test for the stop
// path exiting the process when a request outlived shutdown_timeout, which cut
// the request and skipped the spend-log flush and the DB pool close. Now the
// request is cancelled and has returned, having logged its spend, by the time
// drainHTTP returns and main shuts the sinks down.
func TestDrainHTTP_CancelsRequestsPastTimeout(t *testing.T) {
	started := make(chan struct{})
	returned := make(chan struct{})
	server, cancelRequests, url := startDrainTestServer(t, func(w http.ResponseWriter, r *http.Request) {
		close(started)
		<-r.Context().Done()
		// What the proxy's client-disconnect path does for an aborted request:
		// log the spend, then return.
		close(returned)
	})
	sendDrainTestRequest(url)
	<-started

	start := time.Now()
	drainHTTP(slog.New(slog.DiscardHandler), server, cancelRequests, 50*time.Millisecond, time.Minute)

	// Waiting out the grace would mean the request never reacted to the
	// cancellation.
	assert.Less(t, time.Since(start), 10*time.Second, "the cancelled request should return well within the grace")
	select {
	case <-returned:
	default:
		t.Fatal("drainHTTP returned before the cancelled request did")
	}
}

// fakeAirSyncManager records which of FetchModelsForAIR / FetchAirConfig a
// sync tick actually called, so the test below can check that
// load_db_models and sync_config gate independent work.
type fakeAirSyncManager struct {
	*litellmdb.NoopManager
	fetchedModels bool
	fetchedAir    bool
	airRows       modeltable.AirConfigRows
	// airErr, when set, makes FetchAirConfig fail; airCalls counts every call
	// so a retry-budget test can assert how many attempts actually ran.
	airErr   error
	airCalls int
}

func (m *fakeAirSyncManager) FetchModelsForAIR(_ context.Context, _ string) ([]config.CredentialConfig, []config.ModelRPMConfig, map[string]*models.ModelPrice, map[string]string, error) {
	m.fetchedModels = true
	return nil, nil, nil, nil, nil
}

func (m *fakeAirSyncManager) FetchAirConfig(_ context.Context) (modeltable.AirConfigRows, error) {
	m.fetchedAir = true
	m.airCalls++
	if m.airErr != nil {
		return modeltable.AirConfigRows{}, m.airErr
	}
	return m.airRows, nil
}

// TestSyncDBModelTable_LoadModelsAndSyncConfigAreIndependent is the PR A
// acceptance check from the prices-to-db migration plan: load_db_models and
// sync_config each gate their own fetch on a sync tick, and setting one
// does not pull in the other.
func TestSyncDBModelTable_LoadModelsAndSyncConfigAreIndependent(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)

	tests := []struct {
		name           string
		loadDBModels   bool
		syncConfig     bool
		wantModelsCall bool
		wantAirCall    bool
	}{
		{"both off", false, false, false, false},
		{"load_db_models only", true, false, true, false},
		{"sync_config only", false, true, false, true},
		{"both on", true, true, true, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			balCfg := &config.Config{Server: config.ServerConfig{DefaultModelsRPM: -1}}
			_, limiter, bal, _ := initializeBalancer(balCfg, logger, nil, nil)
			modelManager := initializeModelManager(logger, balCfg, limiter, bal)
			priceRegistry := models.NewModelPriceRegistry()
			priceProfileStore := models.NewPriceProfileStore()
			modelCatalogStore := models.NewModelCatalogStore()
			rolloutStore := models.NewRolloutStore()
			orgPolicyStore := models.NewOrganizationPolicyStore()
			staticOrgPolicies := models.NewOrganizationPolicyRegistry()

			fake := &fakeAirSyncManager{NoopManager: litellmdb.NewNoopManager()}
			cfg := &config.Config{
				LiteLLMDB: config.LiteLLMDBConfig{
					LoadLitellmDBModels: tt.loadDBModels,
					SyncConfig:          tt.syncConfig,
				},
			}

			syncDBModelTable(t.Context(), logger, fake, nil, bal, modelManager, limiter,
				priceRegistry, priceProfileStore, modelCatalogStore, rolloutStore,
				orgPolicyStore, staticOrgPolicies, func(*models.OrganizationPolicyRegistry) {}, cfg)

			assert.Equal(t, tt.wantModelsCall, fake.fetchedModels, "FetchModelsForAIR")
			assert.Equal(t, tt.wantAirCall, fake.fetchedAir, "FetchAirConfig")
		})
	}
}

// TestSyncAirConfig_AppliesPriceProfilesAndCatalogToStores is PR B's
// noopOrganizationPolicySync returns a fresh, empty OrganizationPolicyStore
// and OrganizationPolicyRegistry plus a setOrganizationPolicies callback
// that discards what it's given, for syncAirConfig tests that exercise
// something other than the organization-policy DB feed.
func noopOrganizationPolicySync() (*models.OrganizationPolicyStore, *models.OrganizationPolicyRegistry, func(*models.OrganizationPolicyRegistry)) {
	return models.NewOrganizationPolicyStore(), models.NewOrganizationPolicyRegistry(), func(*models.OrganizationPolicyRegistry) {}
}

// metOrgPolicyOptsForTest is the litellm_db prerequisite set
// BuildDBOrganizationPolicies requires before building anything; every
// syncAirConfig test below wants that path exercised, not the
// prerequisite gate itself (that's models.TestBuildDBOrganizationPolicies_SkipsEverythingWhenPrerequisitesUnmet).
func metOrgPolicyOptsForTest() models.OrganizationPolicyLoadOptions {
	return models.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true}
}

// acceptance check: syncAirConfig must not just read and log air_* rows (PR
// A's scope) -- it must apply the ones that resolved cleanly to
// priceProfileStore and modelCatalogStore.
func TestSyncAirConfig_AppliesPriceProfilesAndCatalogToStores(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	price := &models.ModelPrice{InputCostPerToken: 0.00000125}
	fake := &fakeAirSyncManager{
		NoopManager: litellmdb.NewNoopManager(),
		airRows: modeltable.AirConfigRows{
			PriceProfiles: map[string]modeltable.AirPriceProfile{
				"default": {
					CurrentVersion: "v1",
					Versions: map[string]modeltable.AirPriceVersion{
						"v1": {SHA256: "abc", Prices: map[string]*models.ModelPrice{"openai/gpt-5.2": price}},
					},
				},
				// No usable current version: must not appear in the store,
				// and must not stop "default" from being applied.
				"broken": {Versions: map[string]modeltable.AirPriceVersion{}},
			},
			CatalogVersion: "v1",
			ModelCatalog: map[string]modeltable.AirModelCatalogVersion{
				"v1": {
					SHA256:                 "catalog-sha",
					AirModelCatalogPayload: queries.AirModelCatalogPayload{ModelAlias: map[string]string{"gpt-4": "openai/gpt-4"}, ClientModelIDs: []string{"gpt-4"}},
				},
			},
			Rollout: queries.AirRollout{
				Prices:  queries.AirRolloutMode{Mode: "shadow"},
				Catalog: queries.AirRolloutMode{Mode: "canary", DBPercentBP: 500},
			},
		},
	}

	modelManager := models.New(logger, 0, nil)
	priceProfileStore := models.NewPriceProfileStore()
	modelCatalogStore := models.NewModelCatalogStore()
	rolloutStore := models.NewRolloutStore()
	orgPolicyStore, staticOrgPolicies, setOrgPolicies := noopOrganizationPolicySync()
	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, priceProfileStore, modelCatalogStore, rolloutStore,
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	got, ok := priceProfileStore.Price("default", "openai/gpt-5.2")
	require.True(t, ok)
	assert.Same(t, price, got)
	_, ok = priceProfileStore.Profile("broken")
	assert.False(t, ok, "a profile with no usable current version must not be applied")

	catalog := modelCatalogStore.Current()
	assert.Equal(t, "v1", catalog.Version)
	assert.Equal(t, "catalog-sha", catalog.SHA256)
	assert.Equal(t, "openai/gpt-4", catalog.ModelAlias["gpt-4"])

	assert.True(t, rolloutStore.Prices().Shadow(), "expected the prices rollout stage to be applied")
	assert.Equal(t, models.RolloutCanary, rolloutStore.Catalog().Mode)
}

// TestSyncAirConfig_NoUsableCatalogVersionKeepsPrevious: a sync cycle that
// finds no usable catalog version (CatalogVersion unset, or it names a
// version this cycle couldn't decode) must leave modelCatalogStore exactly
// as it was, not reset it to empty.
func TestSyncAirConfig_NoUsableCatalogVersionKeepsPrevious(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelCatalogStore := models.NewModelCatalogStore()
	modelCatalogStore.Replace(models.ModelCatalog{Version: "v1", ModelAlias: map[string]string{"gpt-4": "openai/gpt-4"}})

	fake := &fakeAirSyncManager{NoopManager: litellmdb.NewNoopManager()} // airRows zero value: no catalog version
	modelManager := models.New(logger, 0, nil)
	orgPolicyStore, staticOrgPolicies, setOrgPolicies := noopOrganizationPolicySync()
	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, models.NewPriceProfileStore(), modelCatalogStore, models.NewRolloutStore(),
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	catalog := modelCatalogStore.Current()
	assert.Equal(t, "v1", catalog.Version, "the previous catalog version must still be in effect")
}

// TestSyncAirConfig_InvalidRolloutRowKeepsPreviousStage: a malformed
// air_rollout row (RolloutInvalid) must not revert an already-active
// rollout stage to off for the cycle -- that would silently interrupt a
// running shadow/canary/full window over one bad sync.
func TestSyncAirConfig_InvalidRolloutRowKeepsPreviousStage(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	rolloutStore := models.NewRolloutStore()
	rolloutStore.Replace(models.Rollout{Mode: models.RolloutShadow}, models.Rollout{})

	fake := &fakeAirSyncManager{
		NoopManager: litellmdb.NewNoopManager(),
		airRows:     modeltable.AirConfigRows{RolloutInvalid: true},
	}
	modelManager := models.New(logger, 0, nil)
	orgPolicyStore, staticOrgPolicies, setOrgPolicies := noopOrganizationPolicySync()
	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, models.NewPriceProfileStore(), models.NewModelCatalogStore(), rolloutStore,
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	assert.True(t, rolloutStore.Prices().Shadow(), "the previous rollout stage must still be in effect")
}

// TestSyncAirConfig_CatalogRolloutModeDrivesModelManager is the catalog
// counterpart of the price rollout tests above: syncAirConfig must consult
// rolloutStore.Catalog() and act on modelManager accordingly -- "full"
// installs the DB catalog as an override, "shadow" leaves config.yaml in
// effect, and leaving full clears any override that was installed.
func TestSyncAirConfig_CatalogRolloutModeDrivesModelManager(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelManager := models.New(logger, 0, nil)
	modelManager.SetModelAliases(map[string]string{"gpt-4": "openai/gpt-4"})

	airRows := modeltable.AirConfigRows{
		CatalogVersion: "v1",
		ModelCatalog: map[string]modeltable.AirModelCatalogVersion{
			"v1": {AirModelCatalogPayload: queries.AirModelCatalogPayload{
				ModelAlias:     map[string]string{"gpt-5": "openai/gpt-5"},
				ClientModelIDs: []string{"gpt-5"},
			}},
		},
		Rollout: queries.AirRollout{Catalog: queries.AirRolloutMode{Mode: "full"}},
	}
	fake := &fakeAirSyncManager{NoopManager: litellmdb.NewNoopManager(), airRows: airRows}
	modelCatalogStore := models.NewModelCatalogStore()
	rolloutStore := models.NewRolloutStore()
	orgPolicyStore, staticOrgPolicies, setOrgPolicies := noopOrganizationPolicySync()

	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, models.NewPriceProfileStore(), modelCatalogStore, rolloutStore,
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	resolved, aliased := modelManager.ResolveAlias("gpt-5")
	assert.True(t, aliased, "full mode must install the DB catalog as an override")
	assert.Equal(t, "openai/gpt-5", resolved)
	_, aliased = modelManager.ResolveAlias("gpt-4")
	assert.False(t, aliased, "full mode replaces config.yaml's model_alias, it does not merge with it")

	// Switching to shadow must clear the override and go back to config.yaml.
	fake.airRows.Rollout.Catalog.Mode = "shadow"
	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, models.NewPriceProfileStore(), modelCatalogStore, rolloutStore,
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	resolved, aliased = modelManager.ResolveAlias("gpt-4")
	assert.True(t, aliased, "shadow mode must leave config.yaml's model_alias in effect")
	assert.Equal(t, "openai/gpt-4", resolved)
	_, aliased = modelManager.ResolveAlias("gpt-5")
	assert.False(t, aliased, "shadow mode must never install the DB-sourced alias")
}

// TestSyncAirConfig_CatalogFullWithNoUsableCatalogKeepsStaticBoundary is a
// Qodo-flagged regression: catalog rollout can reach "full" before any
// air_model_catalog row has ever synced successfully (a fresh process, or
// every attempt so far failed to decode). modelCatalogStore.Current() is
// then its zero value, whose nil ClientModelIDs ApplyDBModelCatalog would
// read as "not configured" -- lifting a configured client_model_ids
// deny-all boundary and exposing a routable backend model ID to ordinary
// keys. syncAirConfig must keep config.yaml's boundary in effect until a
// real catalog version is available.
func TestSyncAirConfig_CatalogFullWithNoUsableCatalogKeepsStaticBoundary(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelManager := models.New(logger, 0, nil)
	creds := []config.CredentialConfig{{Name: "c1"}}
	modelManager.UpdateDBModels([]config.ModelRPMConfig{{Name: "backend-model", Credential: "c1"}}, creds, creds)
	modelManager.SetCredentials(creds)
	modelManager.SetClientModelIDs([]string{"gpt-4"}) // explicit boundary; "backend-model" is not in it

	require.False(t, modelManager.IsClientModelIDRoutable("backend-model"), "sanity: the static boundary must already exclude it")

	fake := &fakeAirSyncManager{
		NoopManager: litellmdb.NewNoopManager(),
		airRows:     modeltable.AirConfigRows{Rollout: queries.AirRollout{Catalog: queries.AirRolloutMode{Mode: "full"}}}, // no CatalogVersion
	}
	modelCatalogStore := models.NewModelCatalogStore() // never Replace()'d: zero value
	rolloutStore := models.NewRolloutStore()
	orgPolicyStore, staticOrgPolicies, setOrgPolicies := noopOrganizationPolicySync()

	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, models.NewPriceProfileStore(), modelCatalogStore, rolloutStore,
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	assert.False(t, modelManager.IsClientModelIDRoutable("backend-model"),
		"full mode with no usable DB catalog must not lift the config.yaml client_model_ids boundary")
}

// TestSyncAirConfig_CatalogFullWithNilClientModelIDsKeepsStaticBoundary is
// the second half of the empty-catalog guard (see the decoder's own rejection
// of a payload without client_model_ids): a catalog that reached the store
// with nil ClientModelIDs -- e.g. a store built outside the decoder -- must
// not be applied in full mode. ApplyDBModelCatalog would read nil as "not
// configured" and lift the config.yaml client_model_ids boundary.
func TestSyncAirConfig_CatalogFullWithNilClientModelIDsKeepsStaticBoundary(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelManager := models.New(logger, 0, nil)
	creds := []config.CredentialConfig{{Name: "c1"}}
	modelManager.UpdateDBModels([]config.ModelRPMConfig{{Name: "backend-model", Credential: "c1"}}, creds, creds)
	modelManager.SetCredentials(creds)
	modelManager.SetClientModelIDs([]string{"gpt-4"})

	require.False(t, modelManager.IsClientModelIDRoutable("backend-model"), "sanity: the static boundary must already exclude it")

	modelCatalogStore := models.NewModelCatalogStore()
	modelCatalogStore.Replace(models.ModelCatalog{Version: "v1", ModelAlias: map[string]string{"gpt-5": "openai/gpt-5"}}) // ClientModelIDs nil
	fake := &fakeAirSyncManager{
		NoopManager: litellmdb.NewNoopManager(),
		airRows:     modeltable.AirConfigRows{Rollout: queries.AirRollout{Catalog: queries.AirRolloutMode{Mode: "full"}}},
	}
	rolloutStore := models.NewRolloutStore()
	orgPolicyStore, staticOrgPolicies, setOrgPolicies := noopOrganizationPolicySync()

	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, models.NewPriceProfileStore(), modelCatalogStore, rolloutStore,
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	assert.False(t, modelManager.IsClientModelIDRoutable("backend-model"),
		"full mode with a nil client_model_ids catalog must not lift the config.yaml boundary")
	_, aliased := modelManager.ResolveAlias("gpt-5")
	assert.False(t, aliased, "a catalog lacking client_model_ids must not be applied in full mode")
}

// TestSyncAirConfig_OrganizationPolicyDBFeed is item 2 of the router-side
// migration plan: an air_org_policy row must reach the live registry
// through setOrganizationPolicies without a client.ts entry, config.yaml
// must keep winning for an organization id it already defines, and a row
// that stops resolving must not make a DB-only organization disappear
// (fail-open) on one bad sync -- it must keep being served, fail-closed,
// from its last successfully-built policy.
func TestSyncAirConfig_OrganizationPolicyDBFeed(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelManager := models.New(logger, 0, nil)
	priceProfileStore := models.NewPriceProfileStore()
	orgPolicyStore := models.NewOrganizationPolicyStore()
	// A simple (no price_profile_id) config.yaml policy for "org-static",
	// distinguishable from the DB row of the same id by response_cost_mode.
	staticOrgPolicies, err := models.LoadOrganizationPolicies(
		[]config.OrganizationPolicyConfig{{OrganizationID: "org-static", ResponseCostMode: config.ResponseCostModeTotal}},
		modelManager,
		models.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true},
	)
	require.NoError(t, err)

	var installed *models.OrganizationPolicyRegistry
	setOrgPolicies := func(r *models.OrganizationPolicyRegistry) { installed = r }

	// The air_price_profile row itself is part of every sync cycle's
	// fetched rows (not pre-seeded on the store out of band): syncAirConfig
	// replaces priceProfileStore from rows.PriceProfiles on every call, so
	// a fixture that omits it here would go Stale immediately, which is a
	// different scenario (see models.TestBuildDBOrganizationPolicies_RejectsStalePriceProfile).
	priceProfiles := map[string]modeltable.AirPriceProfile{
		"profile-1": {
			CurrentVersion: "v1",
			Versions: map[string]modeltable.AirPriceVersion{
				"v1": {SHA256: "abc", Prices: map[string]*models.ModelPrice{"gpt-5": {InputCostPerToken: 1}}},
			},
		},
	}
	fake := &fakeAirSyncManager{
		NoopManager: litellmdb.NewNoopManager(),
		airRows: modeltable.AirConfigRows{
			PriceProfiles: priceProfiles,
			OrgPolicies: map[string]queries.AirOrgPolicy{
				"org-db-only": {PriceProfileID: "profile-1"},
				// Same id as the static policy: must not override it.
				"org-static": {PriceProfileID: "profile-1"},
			},
		},
	}

	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, priceProfileStore, models.NewModelCatalogStore(), models.NewRolloutStore(),
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	require.NotNil(t, installed, "setOrganizationPolicies must be called")
	dbOnly, ok := installed.Policy("org-db-only")
	require.True(t, ok, "a DB-only organization must reach the live registry with no client.ts entry")
	assert.Equal(t, "profile-1", dbOnly.PriceProfileID)
	assert.True(t, dbOnly.DBSourced())

	static, ok := installed.Policy("org-static")
	require.True(t, ok)
	assert.True(t, static.ReturnsResponseCost(), "config.yaml must keep winning for an organization id it already defines")
	assert.False(t, static.HasCustomPricing(), "the config.yaml policy has no price_profile_id; the DB row's must not have leaked through")

	// A sync that no longer reports org-db-only's row (deleted, or this
	// cycle's fetch failed to decode it) must not make it vanish outright
	// (fail-open) -- it must keep being served from its last successfully
	// built policy (fail-closed), same per-organization stickiness as price
	// profiles. The price profile row itself keeps resolving cleanly here;
	// only the organization's own row is gone, isolating the scenario this
	// test is about.
	fake.airRows.OrgPolicies = map[string]queries.AirOrgPolicy{"org-static": {PriceProfileID: "profile-1"}}
	require.NoError(t, syncAirConfig(t.Context(), logger, fake, modelManager, priceProfileStore, models.NewModelCatalogStore(), models.NewRolloutStore(),
		orgPolicyStore, staticOrgPolicies, setOrgPolicies, metOrgPolicyOptsForTest()))

	stillThere, ok := installed.Policy("org-db-only")
	require.True(t, ok, "a DB-only organization must keep being served across a transient sync failure, not fail open")
	assert.Equal(t, "profile-1", stillThere.PriceProfileID)
}

// TestApplyInitialAirConfig_SyncsBeforeFirstTick is the regression test for
// the startup window the audit flagged: with sync_config on and a DB-only
// organization, the air_* config must already be in effect before the sync
// loop's first tick (db_model_sync_interval, 1m by default). The loop starts
// its ticker and fires only a full interval later, so applyInitialAirConfig --
// the synchronous startup sync main runs ahead of it -- is what closes that
// window. With sync_config off nothing is fetched.
func TestApplyInitialAirConfig_SyncsBeforeFirstTick(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelManager := models.New(logger, 0, nil)
	staticOrgPolicies, err := models.LoadOrganizationPolicies(nil, modelManager,
		models.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true})
	require.NoError(t, err)

	airRows := modeltable.AirConfigRows{
		PriceProfiles: map[string]modeltable.AirPriceProfile{
			"profile-1": {
				CurrentVersion: "v1",
				Versions: map[string]modeltable.AirPriceVersion{
					"v1": {SHA256: "abc", Prices: map[string]*models.ModelPrice{"gpt-5": {InputCostPerToken: 1}}},
				},
			},
		},
		OrgPolicies: map[string]queries.AirOrgPolicy{
			"org-db-only": {PriceProfileID: "profile-1"},
		},
	}

	t.Run("sync_config on: DB-only organization and price profile are live at startup", func(t *testing.T) {
		fake := &fakeAirSyncManager{NoopManager: litellmdb.NewNoopManager(), airRows: airRows}
		var installed *models.OrganizationPolicyRegistry
		setOrgPolicies := func(r *models.OrganizationPolicyRegistry) { installed = r }
		priceProfileStore := models.NewPriceProfileStore()
		cfg := &config.Config{LiteLLMDB: config.LiteLLMDBConfig{
			Enabled: true, IsRequired: true, SyncConfig: true,
		}}

		applyInitialAirConfig(t.Context(), logger, fake, modelManager, models.NewModelPriceRegistry(), priceProfileStore,
			models.NewModelCatalogStore(), models.NewRolloutStore(), models.NewOrganizationPolicyStore(),
			staticOrgPolicies, setOrgPolicies, cfg)

		require.True(t, fake.fetchedAir, "startup sync must fetch air_* rows synchronously")
		require.NotNil(t, installed, "the merged policy registry must be installed before the first tick")
		policy, ok := installed.Policy("org-db-only")
		require.True(t, ok, "a DB-only organization must be in the live registry for the first request after restart")
		assert.Equal(t, "profile-1", policy.PriceProfileID)
		_, ok = priceProfileStore.Price("profile-1", "gpt-5")
		assert.True(t, ok, "DB price profiles must be synced before the first tick too")
	})

	t.Run("sync_config off: nothing is fetched", func(t *testing.T) {
		fake := &fakeAirSyncManager{NoopManager: litellmdb.NewNoopManager(), airRows: airRows}
		installed := false
		setOrgPolicies := func(*models.OrganizationPolicyRegistry) { installed = true }
		cfg := &config.Config{LiteLLMDB: config.LiteLLMDBConfig{Enabled: true, SyncConfig: false}}

		applyInitialAirConfig(t.Context(), logger, fake, models.New(logger, 0, nil), models.NewModelPriceRegistry(),
			models.NewPriceProfileStore(), models.NewModelCatalogStore(), models.NewRolloutStore(),
			models.NewOrganizationPolicyStore(), staticOrgPolicies, setOrgPolicies, cfg)

		assert.False(t, fake.fetchedAir, "sync_config off must not touch air_* rows")
		assert.False(t, installed)
	})
}

// TestApplyInitialAirConfig_RetriesFetchFailure: when the DB is briefly
// unreachable at startup (cold-start race), the startup sync retries with
// backoff instead of leaving the router on config.yaml policies for a full
// sync interval. A persistent failure gives up after the bounded attempt
// budget, never blocks indefinitely, and keeps the file policies in effect.
func TestApplyInitialAirConfig_RetriesFetchFailure(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelManager := models.New(logger, 0, nil)
	staticOrgPolicies, err := models.LoadOrganizationPolicies(nil, modelManager,
		models.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true})
	require.NoError(t, err)

	// Keep the retry budget test instant: swap the sleep for a no-op.
	origSleep := airConfigInitialSyncSleep
	airConfigInitialSyncSleep = func(context.Context, time.Duration) {}
	t.Cleanup(func() { airConfigInitialSyncSleep = origSleep })

	airRows := modeltable.AirConfigRows{
		PriceProfiles: map[string]modeltable.AirPriceProfile{
			"profile-1": {
				CurrentVersion: "v1",
				Versions: map[string]modeltable.AirPriceVersion{
					"v1": {SHA256: "abc", Prices: map[string]*models.ModelPrice{"gpt-5": {InputCostPerToken: 1}}},
				},
			},
		},
		OrgPolicies: map[string]queries.AirOrgPolicy{"org-db-only": {PriceProfileID: "profile-1"}},
	}

	t.Run("transient failure is retried and then succeeds", func(t *testing.T) {
		// First attempt fails, the retry sees the DB come up.
		fake := &flakyFetchAirManager{failFirst: 1}
		fake.airRows = airRows
		fake.NoopManager = litellmdb.NewNoopManager()
		var installed *models.OrganizationPolicyRegistry
		setOrgPolicies := func(r *models.OrganizationPolicyRegistry) { installed = r }
		cfg := &config.Config{LiteLLMDB: config.LiteLLMDBConfig{Enabled: true, IsRequired: true, SyncConfig: true}}

		applyInitialAirConfig(t.Context(), logger, fake, modelManager, models.NewModelPriceRegistry(), models.NewPriceProfileStore(),
			models.NewModelCatalogStore(), models.NewRolloutStore(), models.NewOrganizationPolicyStore(),
			staticOrgPolicies, setOrgPolicies, cfg)

		assert.Equal(t, 2, fake.airCalls, "a transient failure must be retried once more")
		require.NotNil(t, installed)
		_, ok := installed.Policy("org-db-only")
		assert.True(t, ok, "the retried sync must install the DB organization")
	})

	t.Run("persistent failure gives up after the attempt budget", func(t *testing.T) {
		fake := &fakeAirSyncManager{
			NoopManager: litellmdb.NewNoopManager(),
			airRows:     airRows,
			airErr:      errors.New("connection refused"),
		}
		installed := false
		setOrgPolicies := func(*models.OrganizationPolicyRegistry) { installed = true }
		cfg := &config.Config{LiteLLMDB: config.LiteLLMDBConfig{Enabled: true, IsRequired: true, SyncConfig: true}}

		applyInitialAirConfig(t.Context(), logger, fake, modelManager, models.NewModelPriceRegistry(), models.NewPriceProfileStore(),
			models.NewModelCatalogStore(), models.NewRolloutStore(), models.NewOrganizationPolicyStore(),
			staticOrgPolicies, setOrgPolicies, cfg)

		assert.Equal(t, airConfigInitialSyncAttempts, fake.airCalls,
			"a persistent failure must use the whole bounded attempt budget, not loop forever")
		assert.False(t, installed, "no DB policy may be installed while the fetch keeps failing")
	})
}

// flakyFetchAirManager fails the first failFirst FetchAirConfig calls and then
// succeeds, to exercise the startup retry path against a transient outage.
type flakyFetchAirManager struct {
	fakeAirSyncManager
	failFirst int
}

func (m *flakyFetchAirManager) FetchAirConfig(ctx context.Context) (modeltable.AirConfigRows, error) {
	if m.airCalls < m.failFirst {
		m.airCalls++
		m.fetchedAir = true
		return modeltable.AirConfigRows{}, errors.New("connection refused")
	}
	return m.fakeAirSyncManager.FetchAirConfig(ctx)
}

// TestApplyInitialAirConfig_StalledFetchRespectsBound is the regression test
// for the High Qodo finding on the retry PR: the overall bound must cut off a
// stalled fetch itself, not just stop retrying between attempts. Each fetch
// gets its own 30s timeout inside syncAirConfig, so a between-attempts check
// alone let the first attempt hold startup for up to 30s despite the 5s bound.
func TestApplyInitialAirConfig_StalledFetchRespectsBound(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	modelManager := models.New(logger, 0, nil)
	staticOrgPolicies, err := models.LoadOrganizationPolicies(nil, modelManager,
		models.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true})
	require.NoError(t, err)

	origBound := airConfigInitialSyncBound
	airConfigInitialSyncBound = 250 * time.Millisecond
	t.Cleanup(func() { airConfigInitialSyncBound = origBound })
	origSleep := airConfigInitialSyncSleep
	airConfigInitialSyncSleep = func(context.Context, time.Duration) {}
	t.Cleanup(func() { airConfigInitialSyncSleep = origSleep })

	fake := &stalledFetchAirManager{fakeAirSyncManager: fakeAirSyncManager{NoopManager: litellmdb.NewNoopManager()}}
	cfg := &config.Config{LiteLLMDB: config.LiteLLMDBConfig{Enabled: true, IsRequired: true, SyncConfig: true}}

	start := time.Now()
	applyInitialAirConfig(t.Context(), logger, fake, modelManager, models.NewModelPriceRegistry(), models.NewPriceProfileStore(),
		models.NewModelCatalogStore(), models.NewRolloutStore(), models.NewOrganizationPolicyStore(),
		staticOrgPolicies, func(*models.OrganizationPolicyRegistry) {}, cfg)
	elapsed := time.Since(start)

	assert.Less(t, elapsed, 2*time.Second,
		"a stalled fetch must be cut off by the startup bound, not run its own 30s timeout")
	assert.Equal(t, 1, fake.airCalls, "the bound expired during the first attempt, so no retry should start")
}

// stalledFetchAirManager blocks FetchAirConfig until the passed context ends,
// standing in for a DB connection that hangs instead of failing fast.
type stalledFetchAirManager struct {
	fakeAirSyncManager
}

func (m *stalledFetchAirManager) FetchAirConfig(ctx context.Context) (modeltable.AirConfigRows, error) {
	m.fetchedAir = true
	m.airCalls++
	<-ctx.Done()
	return modeltable.AirConfigRows{}, ctx.Err()
}

// TestAirConfigProxyStores is a Qodo-flagged regression: main wired
// priceProfileStore/modelCatalogStore/rolloutStore into the Proxy
// unconditionally, so with litellm_db.sync_config off (the default, and
// every deployment today) /health's air_config appeared present-but-empty
// instead of absent, even though nothing ever populates these stores
// without sync_config on.
func TestAirConfigProxyStores(t *testing.T) {
	priceProfileStore := models.NewPriceProfileStore()
	modelCatalogStore := models.NewModelCatalogStore()
	rolloutStore := models.NewRolloutStore()

	t.Run("sync_config off: production-equivalent wiring yields nil stores", func(t *testing.T) {
		cfg := &config.Config{LiteLLMDB: config.LiteLLMDBConfig{SyncConfig: false}}
		gotPrices, gotCatalog, gotRollout := airConfigProxyStores(cfg, priceProfileStore, modelCatalogStore, rolloutStore)
		assert.Nil(t, gotPrices)
		assert.Nil(t, gotCatalog)
		assert.Nil(t, gotRollout)
	})

	t.Run("sync_config on: the real stores are wired through", func(t *testing.T) {
		cfg := &config.Config{LiteLLMDB: config.LiteLLMDBConfig{SyncConfig: true}}
		gotPrices, gotCatalog, gotRollout := airConfigProxyStores(cfg, priceProfileStore, modelCatalogStore, rolloutStore)
		assert.Same(t, priceProfileStore, gotPrices)
		assert.Same(t, modelCatalogStore, gotCatalog)
		assert.Same(t, rolloutStore, gotRollout)
	})
}

func TestKafkaStreamsUseTheQueueFullTimeout(t *testing.T) {
	cfg := &config.Config{Kafka: config.KafkaConfig{
		Enabled:             true,
		Brokers:             []string{"127.0.0.1:1"},
		Topic:               "spend",
		LogQueueSize:        1,
		LogBatchSize:        1,
		LogFlushInterval:    time.Second,
		LogWorkers:          1,
		LogQueueFullTimeout: 200 * time.Millisecond,
		RawBodies:           config.KafkaRawBodiesConfig{Enabled: true, Topic: "raw-bodies"},
		RouterResponses:     config.KafkaRouterResponsesConfig{Enabled: true, Topic: "router-responses"},
	}}
	log := slog.New(slog.DiscardHandler)
	spend := initializeKafkaLog(cfg, log, litellmdb.NewNoopManager())
	rawBodies := initializeRawBodyLog(cfg, log)
	responses := initializeRouterResponseLog(cfg, log)

	streams := map[string]struct {
		queue    func() error
		shutdown func(context.Context) error
	}{
		"spend events": {func() error { return spend.LogSpend(&kafkalog.SpendEvent{RequestID: "r"}) }, spend.Shutdown},
		"raw bodies":   {func() error { return rawBodies.LogRawBody(&kafkalog.RawBodyEvent{RequestID: "r"}) }, rawBodies.Shutdown},
		"router responses": {func() error {
			return responses.LogRouterResponse(&kafkalog.RouterResponseEvent{RequestID: "r"})
		}, responses.Shutdown},
	}
	for name, stream := range streams {
		t.Run(name, func(t *testing.T) {
			t.Cleanup(func() {
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
				defer cancel()
				_ = stream.shutdown(ctx)
			})
			// The only worker is stuck on an unreachable broker, so a queue of one fills at once.
			var err error
			start := time.Now()
			for i := 0; i < 10 && err == nil; i++ {
				err = stream.queue()
			}
			elapsed := time.Since(start)
			assert.ErrorIs(t, err, kafkalog.ErrQueueFull)
			assert.GreaterOrEqual(t, elapsed, 200*time.Millisecond)
			assert.Less(t, elapsed, 2*time.Second)
		})
	}
}
