// Package main is the entrypoint for the auto_ai_router proxy server.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"math"
	"net"
	"net/http"
	"net/http/pprof"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/accountevents"
	"github.com/mixaill76/auto_ai_router/internal/auth"
	"github.com/mixaill76/auto_ai_router/internal/balancer"
	"github.com/mixaill76/auto_ai_router/internal/banreader"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/fail2ban"
	"github.com/mixaill76/auto_ai_router/internal/health"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/imagepolicycache"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/budget"
	"github.com/mixaill76/auto_ai_router/internal/logger"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/modelupdate"
	"github.com/mixaill76/auto_ai_router/internal/moderation"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/proxy"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
	"github.com/mixaill76/auto_ai_router/internal/router"
	"github.com/mixaill76/auto_ai_router/internal/startup"
	"github.com/mixaill76/auto_ai_router/internal/telemetry"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"

	// Register native Responses API converters for Vertex AI, Anthropic, and Bedrock.
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	_ "github.com/mixaill76/auto_ai_router/internal/converter/anthropic/responses"
	_ "github.com/mixaill76/auto_ai_router/internal/converter/bedrock/responses"
	_ "github.com/mixaill76/auto_ai_router/internal/converter/vertex/responses"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/valkey-io/valkey-go"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel/propagation"
)

var (
	Version = "dev"
	Commit  = "unknown"
)

func main() {
	configPath := flag.String("config", "config.yaml", "Path to configuration file")
	flag.Parse()

	// ==================== Load Configuration ====================
	cfg, err := config.Load(*configPath)
	if err != nil {
		slog.Error("Failed to load config", "error", err)
		os.Exit(1)
	}

	httputil.SetProxyFetchTimeout(cfg.Server.ProxyHealthTimeout)

	// ==================== Initialize OpenTelemetry ====================
	// Must happen before logger creation so OTLP log export covers all startup logs.
	// Export diagnostics go to a stdout-only logger: routing them through the
	// OTEL pipeline would generate a record per export batch and loop forever.
	otelDiagLog := logger.New(cfg.Server.LoggingLevel)
	otelSDK, otelErr := telemetry.Setup(context.Background(), &cfg.OTEL, Version, Commit, otelDiagLog)

	stdoutLogs := cfg.Server.StdoutLogsEnabled
	if !stdoutLogs && otelSDK.LogHandler() == nil {
		// Refusing to run a server with no log destination at all:
		// stdout was disabled but OTEL log export is not active either.
		slog.Warn("stdout_logs_enabled=false but OTEL log export is not active, keeping stdout logs")
		stdoutLogs = true
	}
	log := logger.NewMulti(cfg.Server.LoggingLevel, stdoutLogs, otelSDK.LogHandler())
	if otelErr != nil {
		// OTEL is observability, not core functionality — degrade instead of failing startup.
		log.Error("Failed to initialize OpenTelemetry, continuing without it", "error", otelErr)
	} else if otelSDK != nil {
		log.Info("OpenTelemetry initialized",
			"endpoint", cfg.OTEL.Endpoint,
			"protocol", cfg.OTEL.Protocol,
			"logs_enabled", cfg.OTEL.LogsEnabled,
			"traces_enabled", cfg.OTEL.TracesEnabled,
			"metrics_enabled", otelSDK.MetricsEnabled(),
		)
	}

	config.PrintConfig(log, cfg)

	log.Info("Starting auto_ai_router",
		"version", Version,
		"commit", Commit,
		"logging_level", cfg.Server.LoggingLevel,
		"port", cfg.Server.Port,
	)

	logCredentials(log, cfg.Credentials)

	// ==================== Startup Validation ====================
	startup.ValidateProxyCredentialsAtStartup(cfg, log)

	// ==================== Initialize Core Components ====================

	// Record metrics whenever any sink consumes them — the pull /metrics
	// endpoint (prometheus_enabled) and/or OTLP push (otel.enabled). The pull
	// endpoint and the push pipeline are wired up separately below. Created
	// early so the Redis connection attempt below can record fallback/error
	// metrics.
	metrics := monitoring.New(cfg.MetricsCollectionEnabled())

	// Create a shared Redis/Valkey backend if enabled.
	// The same underlying client is reused by both the rate limiter and the response store.
	var redisBackend *ratelimit.RedisBackend
	if cfg.Redis.Enabled {
		redisBackend = connectRedisWithRetry(cfg.Redis, log, metrics)
		if redisBackend != nil {
			defer redisBackend.Close()
		}
	}

	litellmDBManager := initializeLiteLLMDB(cfg, log)
	moderator := moderationOrExit(log, cfg.Moderation)
	kafkaLogManager := initializeKafkaLog(cfg, log, litellmDBManager)
	rawBodyLogManager := initializeRawBodyLog(cfg, log)
	routerResponseLogManager := initializeRouterResponseLog(cfg, log)

	// Outcome events for the health worker: kafka-first transport (the
	// service no longer accepts HTTP reports). Broker/SASL/TLS come from
	// the kafka section; only the topic is account-events specific.
	var accountEvents *accountevents.Publisher
	if cfg.AccountEvents.Enabled {
		accountEvents, err = accountevents.New(&cfg.AccountEvents, &cfg.Kafka, log)
		if err != nil {
			log.Error("Failed to create account events publisher, disabling", "error", err)
			accountEvents = nil
		} else {
			log.Info("Account events publishing enabled", "topic", cfg.AccountEvents.Topic)
		}
	}

	// ==================== Budget reservation & key-level RPM/TPM ====================
	// Both are Redis-backed and reuse the shared valkey client with isolated key
	// namespaces. When Redis is disabled they stay nil and the proxy falls back to
	// snapshot-only budget checks (see todo_auth_billing.md P1.4).
	var budgetReserver *budget.Reserver
	var keyRateLimiter *ratelimit.RPMLimiter
	if redisBackend != nil && cfg.LiteLLMDB.Enabled {
		if cfg.LiteLLMDB.EnforceBudgetReservation {
			budgetKeyPrefix := cfg.Redis.KeyPrefix + "litellmbudget:"
			if cfg.Redis.Hybrid {
				budgetReserver = budget.NewHybrid(redisBackend.Client(), budgetKeyPrefix, cfg.LiteLLMDB.BudgetReservationTTL, cfg.Redis.SyncInterval, log, metrics)
				log.Info("Budget reservation: enabled (hybrid: local decisions, async Redis sync)")
			} else {
				budgetReserver = budget.New(redisBackend.Client(), budgetKeyPrefix, cfg.LiteLLMDB.BudgetReservationTTL)
				log.Info("Budget reservation: enabled (Redis-backed, atomic overspend protection)")
			}
			defer budgetReserver.Close()
		}
		if cfg.LiteLLMDB.EnforceKeyRateLimits {
			authRedisBackend := ratelimit.NewRedisBackendFromClient(redisBackend.Client(), cfg.Redis.KeyPrefix+"litellmauth:")
			if cfg.Redis.Hybrid {
				hybridAuthBackend := ratelimit.NewHybridBackend(authRedisBackend, cfg.Redis.SyncInterval, log, metrics)
				defer hybridAuthBackend.Close()
				keyRateLimiter = ratelimit.NewWithHybrid(hybridAuthBackend)
			} else {
				keyRateLimiter = ratelimit.NewWithRedis(authRedisBackend)
			}
			log.Info("Key-level TPM/RPM enforcement: enabled (Redis-backed, per key/user/team/org)")
		}
	} else if cfg.LiteLLMDB.Enabled {
		log.Warn("Budget reservation and key-level rate limits disabled: Redis is not enabled (redis.enabled=false). Falling back to snapshot-only budget checks (see todo_auth_billing.md P1.4 for the overspend race this leaves open).")
	}

	// ==================== Initialize Balancer & Model Manager (YAML-only) ====================
	// IMPORTANT: Do NOT modify cfg.Credentials or cfg.Models here.
	// The balancer and model manager snapshot YAML-only data as their immutable
	// "static" baseline. DB data is applied AFTER construction via UpdateDBCredentials /
	// UpdateDBModels so that the sync loop can correctly add/remove DB-sourced entries.

	priceRegistry := models.NewModelPriceRegistry()
	// air_price_profile / air_model_catalog / air_org_policy, read
	// independently of the above (see litellm_db.sync_config): populated and
	// consulted by syncAirConfig every sync cycle, gated by air_rollout.
	priceProfileStore := models.NewPriceProfileStore()
	rolloutStore := models.NewRolloutStore()
	if cfg.Server.DefaultPriceProfileID != "" && !cfg.LiteLLMDB.SyncConfig {
		log.Warn("default_price_profile_id requires litellm_db.sync_config; using file pricing")
	}
	if cfg.Server.DefaultPriceProfileID != "" && cfg.LiteLLMDB.SyncConfig {
		priceRegistry.BindDefaultProfile(priceProfileStore, rolloutStore, cfg.Server.DefaultPriceProfileID)
	}
	modelCatalogStore := models.NewModelCatalogStore()
	orgPolicyStore := models.NewOrganizationPolicyStore()

	// The tool price document: the price of the tools the ROUTER runs on
	// the model's behalf (the provider's own Search/Fetch APIs), apart from
	// the model's token prices. It is a separate document from the model
	// prices, because it answers a different question and is billed from
	// different counters.
	if cfg.Server.ToolPricesPath != "" {
		toolPrices, toolPricesErr := models.LoadToolPrices(cfg.Server.ToolPricesPath)
		if toolPricesErr != nil {
			log.Warn("Failed to load the tool prices document", "path", cfg.Server.ToolPricesPath, "error", toolPricesErr)
		} else {
			if moonshotPrices, ok := toolPrices.MoonshotToolPrices(); ok {
				priceRegistry.SetMoonshotToolPrices(&moonshotPrices)
				log.Info("Tool prices loaded",
					"path", cfg.Server.ToolPricesPath,
					"moonshot_search_cost_per_call", moonshotPrices.SearchCostPerCall,
					"moonshot_search_pro_cost_per_call", moonshotPrices.SearchProCostPerCall,
					"moonshot_fetch_cost_per_call", moonshotPrices.FetchCostPerCall)
			} else {
				log.Info("Tool prices loaded, without Moonshot's tools", "path", cfg.Server.ToolPricesPath)
			}
		}
	}
	f2b, rateLimiter, bal, hybridBackend := initializeBalancer(cfg, log, redisBackend, metrics)
	if hybridBackend != nil {
		defer hybridBackend.Close()
	}

	// Ban decision source: with account_events enabled (kafka path) the
	// router reads the worker's bans straight from Redis and materializes
	// them into the local fail2ban; otherwise no external bans are applied
	// (the router keeps its fail2ban rules). Unknown/stale state always
	// fails open (nothing is dead).
	var banReader *banreader.Reader
	banDecisionsExternal := false
	if cfg.AccountEvents.Enabled {
		if redisBackend != nil {
			banReader = banreader.New(redisBackend.Client(), cfg.Redis, f2b,
				credentialProviderTypes(cfg), cfg.AccountEvents.ReaderInterval, log)
			bal.SetHealthChecker(banReader)
			// The local fail2ban counters may now step aside: an external
			// source of bans is really connected. Only then.
			banDecisionsExternal = true
			log.Info("Health worker ban reader active",
				"interval", cfg.AccountEvents.ReaderInterval)
		} else {
			log.Warn("account_events enabled but redis disabled: ban reader inactive, local fail2ban stays active")
		}
	}

	modelManager := initializeModelManager(log, cfg, rateLimiter, bal)

	// ==================== Apply Initial DB Model Table ====================
	// Fetch DB data and apply it through the same code-path used by the sync loop,
	// so that staticCreds / staticModelLimits stay YAML-only.
	// staticCreds is the YAML-only snapshot used by the sync loop to differentiate
	// static vs. DB-sourced credentials.
	staticCreds := append([]config.CredentialConfig(nil), cfg.Credentials...)
	if litellmDBManager.IsEnabled() {
		applyInitialDBModelTable(context.Background(), litellmDBManager, staticCreds, bal, modelManager, rateLimiter, priceRegistry, cfg, log)
	}
	modelManager.SetExternalModelIDs(cfg.Video.ModelIDs())
	organizationPolicies := loadOrganizationPoliciesOrExit(log, cfg, modelManager, priceRegistry)
	if !organizationPolicies.Empty() {
		log.Info("Organization policies loaded", "count", len(cfg.OrganizationPolicies))
	}
	tokenManager := auth.NewVertexTokenManager(log)
	defer tokenManager.Stop()

	// ==================== Initialize Model Pricing ====================
	if cfg.Server.ModelPricesLink != "" {
		log.Info("Using model prices from", "link", cfg.Server.ModelPricesLink, "sync_interval", cfg.Server.ModelPricesSyncInterval.String())
	} else {
		log.Debug("Model prices not configured (model_prices_link empty)")
	}

	// ==================== Create Health Checker ====================
	healthChecker := health.NewDBHealthChecker()
	if litellmDBManager.IsEnabled() && !litellmDBManager.IsHealthy() {
		healthChecker.SetHealthy(false)
		log.Warn("LiteLLM DB initial health check failed (marked unhealthy)")
	} else if litellmDBManager.IsEnabled() {
		log.Info("LiteLLM DB initial health check passed (marked healthy)")
	}

	// Session bindings and image-policy cache entries are shared between replicas.
	var sessionStoreRedis valkey.Client
	var imagePolicyCache *imagepolicycache.RedisCache
	if redisBackend != nil {
		sessionStoreRedis = redisBackend.Client()
		if cfg.Server.ImagePolicyCacheEnabled {
			imagePolicyCache = imagepolicycache.NewRedisWithTTL(sessionStoreRedis, cfg.Redis.KeyPrefix, cfg.Server.ImagePolicyCacheTTL)
			log.Info("Image policy refusal cache: enabled", "key_prefix", cfg.Redis.KeyPrefix)
		}
	} else if cfg.Server.ImagePolicyCacheEnabled {
		log.Warn("image_policy_cache_enabled is true but Redis is unavailable: the image policy refusal cache stays disabled")
	}

	// ==================== Create Response Store ====================
	var respStore responsestore.Store
	if redisBackend != nil {
		respStore = responsestore.NewRedis(redisBackend.Client(), cfg.Redis.KeyPrefix)
		log.Info("Response store: using Redis backend")
	} else {
		var storeErr error
		respStore, storeErr = responsestore.New()
		if storeErr != nil {
			log.Warn("Failed to initialize response store (Responses API store/previous_response_id will be disabled)",
				"error", storeErr)
			respStore = nil
		} else {
			log.Info("Response store initialized (bbolt)")
			defer func() {
				if err := respStore.Close(); err != nil {
					log.Error("Failed to close response store", "error", err)
				}
			}()
		}
	}

	keyMetrics := initializeKeyMetrics(cfg, log)

	// Off by default: a cache write is already visible under its provider's
	// own name (Anthropic-type credentials' cache_creation_tokens, Requesty's
	// caching_tokens) on both readers this router has today; this only adds
	// cache_write_tokens too, for a client confirmed to read that name alone.
	converterutil.SetMirrorCacheWriteTokens(cfg.Server.MirrorCacheWriteTokens)

	// ==================== Create Proxy ====================
	var deepSeekToolsRedis valkey.Client
	if redisBackend != nil {
		deepSeekToolsRedis = redisBackend.Client()
	}

	// The image downloader runs on the router's own limits (the
	// image_download section of the config): the size of a single image, the
	// timeouts, and the per-request budget.
	anthropicconv.SetImageDownloadLimits(anthropicconv.ImageDownloadLimits{
		MaxBytes:        cfg.ImageDownload.MaxBytes,
		TimeoutPerImage: cfg.ImageDownload.TimeoutPerImage,
		ConnectTimeout:  cfg.ImageDownload.ConnectTimeout,
	})
	// The SSRF guard's own additions: the ranges this deployment's cluster
	// uses that the built-in list does not know about, and the hosts the
	// router may fetch from even though they resolve to a blocked address
	// (a client whose images live on its own storage).
	converterutil.SetBlockedCIDRs(cfg.ImageDownload.BlockedCIDRs)
	converterutil.SetAllowedHosts(cfg.ImageDownload.AllowedHosts)

	// The provider messages this deployment may relay to a client: the
	// provider's own words, and the router's answer to them. They are set
	// here, before the proxy starts serving, because the rules are read on
	// the request path.
	if rules := cfg.ProviderMessages.Rules(); len(rules) > 0 {
		upstreamerror.SetProviderMessageRules(rules)
		log.Info("Provider message rules loaded", "count", len(rules))
	}

	proxyPriceProfileStore, proxyModelCatalogStore, proxyRolloutStore := airConfigProxyStores(
		cfg, priceProfileStore, modelCatalogStore, rolloutStore)

	prx := proxy.New(&proxy.Config{
		Balancer:                     bal,
		Moderation:                   moderator,
		Logger:                       log,
		MaxBodySizeMB:                cfg.Server.MaxBodySizeMB,
		ImageDownload:                cfg.ImageDownload,
		ResponseBodyMultiplier:       cfg.Server.ResponseBodyMultiplier,
		RequestTimeout:               cfg.Server.RequestTimeout,
		MaxIdleConns:                 cfg.Server.MaxIdleConns,
		MaxIdleConnsPerHost:          cfg.Server.MaxIdleConnsPerHost,
		IdleConnTimeout:              cfg.Server.IdleConnTimeout,
		ResponseHeaderTimeout:        cfg.Server.ResponseHeaderTimeout,
		FirstTokenTimeout:            cfg.Server.FirstTokenTimeout,
		CommitDeadline:               cfg.Server.CommitDeadline,
		AttemptReserve:               cfg.Server.AttemptReserve,
		HTTP2IdlePingTimeout:         cfg.Server.HTTP2IdlePingTimeout,
		HTTP2PingTimeout:             cfg.Server.HTTP2PingTimeout,
		MaxConnectionLifetime:        cfg.Server.MaxConnectionLifetime,
		Metrics:                      metrics,
		MasterKey:                    cfg.Server.MasterKey,
		RateLimiter:                  rateLimiter,
		TokenManager:                 tokenManager,
		ModelManager:                 modelManager,
		Version:                      Version,
		Commit:                       Commit,
		ServiceName:                  cfg.OTEL.ServiceName,
		LiteLLMDB:                    litellmDBManager,
		KafkaLog:                     kafkaLogManager,
		RawBodyLog:                   rawBodyLogManager,
		RawBodyAllowScopedCapture:    cfg.Kafka.RawBodies.AllowScopedCapture,
		RawBodyStoreRawBody:          cfg.Kafka.RawBodies.StoreRawBody,
		RawBodyStoreOnlyErrors:       cfg.Kafka.RawBodies.StoreOnlyErrors,
		RawBodyRedactSensitiveFields: cfg.Kafka.RawBodies.RedactSensitiveFields,
		RouterResponseLog:            routerResponseLogManager,
		RouterResponseRedact:         cfg.Kafka.RouterResponses.RedactSensitiveFields,
		HealthChecker:                healthChecker,
		Events:                       accountEvents,
		BanDecisionsExternal:         banDecisionsExternal,
		PriceRegistry:                priceRegistry,
		OrganizationPolicies:         organizationPolicies,
		PriceProfileStore:            proxyPriceProfileStore,
		ModelCatalogStore:            proxyModelCatalogStore,
		RolloutStore:                 proxyRolloutStore,
		MaxProviderRetries:           cfg.Server.MaxProviderRetries,
		Retry:                        cfg.Retry,
		MaxFallbackAttempts:          cfg.Server.MaxFallbackAttempts,
		AnthropicDefaultMaxTokens:    cfg.Server.AnthropicDefaultMaxTokens,
		DeepSeekTools:                cfg.Server.DeepSeekTools,
		DeepSeekToolsKeyPrefix:       cfg.Redis.KeyPrefix + "deepseektools:",
		DeepSeekToolsRedisClient:     deepSeekToolsRedis,
		ResponseStore:                respStore,
		ImagePolicyCache:             imagePolicyCache,
		SessionStickyEnabled:         cfg.Server.SessionStickyEnabled,
		SessionStickyAutoCacheCtrl:   cfg.Server.SessionStickyAutoCacheCtrl,
		SessionStickyPromptHash:      cfg.Server.SessionStickyPromptHash,
		SessionStoreTTL:              time.Duration(cfg.Server.SessionStickyTTL) * time.Minute,
		SessionStoreRedis:            sessionStoreRedis,
		SessionStoreKeyPrefix:        cfg.Redis.KeyPrefix,
		DrainUpstreamOnAbort:         cfg.Server.DrainUpstreamOnAbort,
		ForceStreamForTTFT:           cfg.Server.ForceStreamForTTFT,
		ResponseCostInBody:           cfg.Server.ResponseCostInBody,
		ResponseCompatibility:        cfg.Server.ResponseCompatibility,
		TiktokenEnabled:              cfg.Server.TiktokenEnabled,
		StrictAllTeamModelsACL:       cfg.Server.StrictAllTeamModelsACL,
		StrictBudgetRetryDecline:     cfg.Server.StrictBudgetRetryDecline,
		ResponseHeaderMode:           cfg.Server.ResponseHeaders.Mode,
		CredentialNameAsTeamID:       cfg.Server.CredentialNameAsTeamID,

		MaxConcurrentImageGenerations:    cfg.Server.MaxConcurrentImageGenerations,
		BudgetReserver:                   budgetReserver,
		KeyRateLimiter:                   keyRateLimiter,
		BudgetReservationEnabled:         cfg.LiteLLMDB.EnforceBudgetReservation,
		KeyRateLimitsEnabled:             cfg.LiteLLMDB.EnforceKeyRateLimits,
		DefaultEstimatedCompletionTokens: cfg.LiteLLMDB.DefaultEstimatedCompletionTokens,
		VisionFallback:                   cfg.VisionFallback,
		LoopGate:                         cfg.LoopGate,
		ServerWriteTimeout:               cfg.Server.WriteTimeout,
		KeyMetrics:                       keyMetrics,
	})

	videoRuntime := initializeVideoOrExit(cfg, prx, litellmDBManager, log)
	yandexSearchHandler := initializeYandexSearchOrExit(cfg, prx, litellmDBManager, kafkaLogManager, redisBackend, budgetReserver, log)

	// ==================== Background Goroutines ====================
	bgCtx, bgCancel := context.WithCancel(context.Background())
	defer bgCancel()

	prx.Start(bgCtx)
	if banReader != nil {
		go banReader.Start(bgCtx)
	}

	var wg sync.WaitGroup
	videoRuntime.start(bgCtx, &wg)
	if keyMetrics != nil {
		wg.Go(func() { keyMetrics.Run(bgCtx) })
	}
	var updateMutex sync.Mutex

	startMetricsUpdater(bgCtx, cfg, log, bal, rateLimiter, metrics, &wg, &updateMutex)
	startProxyStatsUpdater(bgCtx, log, bal, rateLimiter, modelManager, &wg, &updateMutex)
	if kafkaLogManager.IsEnabled() {
		startKafkaMetricsUpdater(bgCtx, cfg, log, kafkaLogManager, metrics, &wg)
	}
	if rawBodyLogManager.IsEnabled() {
		startRawBodyLogMetricsUpdater(bgCtx, cfg, log, rawBodyLogManager, metrics, &wg)
	}
	if routerResponseLogManager.IsEnabled() {
		startRouterResponseLogMetricsUpdater(bgCtx, cfg, log, routerResponseLogManager, metrics, &wg)
	}

	if respStore != nil {
		startResponseStoreCleanup(bgCtx, log, respStore, &wg)
	}

	if litellmDBManager.IsEnabled() {
		startDBHealthMonitor(bgCtx, log, litellmDBManager, healthChecker, &wg)
		if err := litellmDBManager.FetchMasterKey(bgCtx, cfg.Server.MasterKey); err != nil {
			log.Warn("Failed to fetch master key from LiteLLM DB.", "error", err)
		}
		if cfg.LiteLLMDB.SyncConfig {
			// A DB-only organization (air_org_policy), price profile or catalog
			// must be in effect for the first request after a restart, not only
			// after the sync loop's first tick (db_model_sync_interval, 1m by
			// default): the readiness probe passes below only after this sync.
			// The load_db_models half already has applyInitialDBModelTable; the
			// air_* half had no startup equivalent.
			applyInitialAirConfig(bgCtx, log, litellmDBManager, modelManager, priceRegistry, priceProfileStore,
				modelCatalogStore, rolloutStore, orgPolicyStore, organizationPolicies,
				prx.SetOrganizationPolicies, cfg)
		}
		if cfg.LiteLLMDB.LoadLitellmDBModels || cfg.LiteLLMDB.SyncConfig {
			startDBModelTableSyncLoop(bgCtx, log, litellmDBManager, staticCreds,
				bal, modelManager, rateLimiter, priceRegistry, priceProfileStore, modelCatalogStore, rolloutStore,
				orgPolicyStore, organizationPolicies, prx.SetOrganizationPolicies,
				cfg, cfg.LiteLLMDB.LitellmDBSyncInterval, &wg)
		}
	}

	// Start model price sync loop (only if configured)
	if cfg.Server.ModelPricesLink != "" {
		startPriceSyncLoop(bgCtx, cfg.Server.ModelPricesLink, cfg.Server.ModelPricesSyncInterval, priceRegistry, log, &wg)
	}

	// ==================== HTTP Server Setup ====================
	rtr := router.New(prx, modelManager, &cfg.Monitoring, log, cfg)
	if videoRuntime != nil {
		rtr.SetVideoHandler(videoRuntime.handler)
	}
	if yandexSearchHandler != nil {
		rtr.SetYandexSearchHandler(yandexSearchHandler)
	}
	mux := http.NewServeMux()
	mux.Handle("/", rtr)

	if cfg.Monitoring.PrometheusEnabled {
		mux.Handle("/metrics", promhttp.Handler())
		log.Info("Prometheus metrics enabled", "path", "/metrics")
	}

	rootHandler := newRootHandler(mux, cfg, keyMetrics, otelSDK.TracesEnabled())

	// Every request context derives from reqCtx, so the requests still running
	// when shutdown_timeout expires can be cancelled
	reqCtx, cancelRequests := context.WithCancel(context.Background())
	defer cancelRequests()

	server := &http.Server{
		Addr:         fmt.Sprintf(":%d", cfg.Server.Port),
		Handler:      rootHandler,
		ReadTimeout:  cfg.Server.ReadTimeout,
		WriteTimeout: cfg.Server.WriteTimeout,
		IdleTimeout:  cfg.Server.IdleTimeout,
		BaseContext:  func(net.Listener) context.Context { return reqCtx },
	}

	// Bind port explicitly so readiness is set only after the socket is open.
	ln := bindOrExit(log, "server", cfg.Server.Port)

	// Mark ready — TCP listener is bound, pod can accept traffic.
	rtr.SetReady(true)
	log.Info("Server ready", "port", cfg.Server.Port)

	go func() {
		if err := server.Serve(ln); err != nil && err != http.ErrServerClosed {
			log.Error("Server failed", "error", err)
			os.Exit(1)
		}
	}()

	// ==================== pprof (internal only, opt-in) ====================
	// Deliberately on its own listener/mux rather than the public router: pprof
	// exposes heap contents, goroutine stacks, and lets any caller trigger a
	// blocking 30s CPU profile. The Service/Ingress in front of this pod must
	// not route to PprofPort — only reachable via kubectl port-forward or
	// from inside the cluster network.
	var pprofServer *http.Server
	if cfg.Monitoring.PprofEnabled {
		// Off by default (rate 0): only sampled while pprof is explicitly
		// enabled, so this cost is opt-in like the rest of the endpoint.
		// Fraction=1 reports every contended mutex acquisition — cheap because
		// it only fires on actual contention, not on every Lock()/Unlock().
		// This is what lets /debug/pprof/mutex show contention on locks like
		// the balancer's global RWMutex (internal/balancer/roundrobin.go).
		runtime.SetMutexProfileFraction(1)

		// Sample block-profile events at a 10us granularity: fine enough to
		// catch second-scale waits that actually matter (io.Pipe backpressure
		// in streaming, the 5s spend-logger queue timeout, lock waits) without
		// recording every microsecond-scale channel op in normal I/O loops.
		// rate=1 (every event) is too heavy here — unlike mutex contention,
		// almost every goroutine spends most of its life blocked on I/O.
		runtime.SetBlockProfileRate(10000)

		pprofMux := http.NewServeMux()
		pprofMux.HandleFunc("/debug/pprof/", pprof.Index)
		pprofMux.HandleFunc("/debug/pprof/cmdline", pprof.Cmdline)
		pprofMux.HandleFunc("/debug/pprof/profile", pprof.Profile)
		pprofMux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
		pprofMux.HandleFunc("/debug/pprof/trace", pprof.Trace)

		pprofServer = &http.Server{ //nolint:gosec // G112: internal-only debug listener, never exposed via Service/Ingress (see warning log below)
			Addr:    fmt.Sprintf(":%d", cfg.Monitoring.PprofPort),
			Handler: pprofMux,
		}
		pprofLn := bindOrExit(log, "pprof", cfg.Monitoring.PprofPort)
		log.Warn("pprof enabled on internal listener — must not be exposed via Service/Ingress",
			"port", cfg.Monitoring.PprofPort)
		go func() {
			if err := pprofServer.Serve(pprofLn); err != nil && err != http.ErrServerClosed {
				log.Error("pprof server failed", "error", err)
			}
		}()
	}

	// ==================== Signal Handling & Graceful Shutdown ====================
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, os.Interrupt, syscall.SIGTERM)
	<-sigChan

	log.Info("Shutting down server...")

	// Mark not ready — stop Kubernetes from sending new traffic before draining.
	rtr.SetReady(false)

	// Wait for the load balancer / readiness probe to observe the 503 and stop
	// routing new traffic to this pod before we close the listener.
	if cfg.Server.ShutdownDelay > 0 {
		log.Info("Waiting for load balancer drain", "delay", cfg.Server.ShutdownDelay)
		time.Sleep(cfg.Server.ShutdownDelay)
	}

	// Shutdown HTTP server
	log.Info("Waiting for in-flight requests", "timeout", cfg.Server.ShutdownTimeout)
	drainHTTP(log, server, cancelRequests, cfg.Server.ShutdownTimeout, requestCancelGrace)

	// Realtime sessions are hijacked connections: http.Server.Shutdown does
	// not wait for them, so they are closed here -- before the spend sinks
	// are drained, so the money of the last segment still reaches them.
	prx.CloseRealtimeSessions(realtimeSessionShutdownGrace)

	if pprofServer != nil {
		pprofCtx, pprofCancel := context.WithTimeout(context.Background(), 5*time.Second)
		if err := pprofServer.Shutdown(pprofCtx); err != nil {
			log.Error("pprof server forced to shutdown", "error", err)
		}
		pprofCancel()
	}

	// Stop background goroutines
	log.Info("Stopping background goroutines...")
	bgCancel()

	// Wait for completion
	doneChan := make(chan struct{})
	go func() {
		wg.Wait()
		close(doneChan)
	}()

	select {
	case <-doneChan:
		log.Info("All background goroutines stopped gracefully")
	case <-time.After(60 * time.Second):
		log.Warn("Background goroutines did not stop within 60 seconds timeout")
	}

	// Kafka spend-log publisher first: its FallbackNotifier flags spend-log
	// rows through the DB pool when it drops a batch, so the pool must stay
	// open through Kafka's final flush.
	shutdownSink(log, "Kafka spend-log publisher", kafkaLogManager)
	shutdownSink(log, "Kafka raw-body publisher", rawBodyLogManager)
	shutdownSink(log, "Kafka router-response publisher", routerResponseLogManager)
	shutdownSink(log, "LiteLLM DB", litellmDBManager)

	if err := router.CloseErrorLogFiles(); err != nil {
		log.Error("Failed to close error log files", "error", err)
	}

	log.Info("Server shutdown complete")

	// Flush pending OTEL spans and log records last so the shutdown logs above
	// are exported too.
	if err := otelSDK.Shutdown(context.Background()); err != nil {
		slog.Error("OpenTelemetry shutdown error", "error", err)
	}
}

// ==================== Helper Functions ====================

const (
	redisConnectMaxAttempts = 5
	redisConnectBaseDelay   = 2 * time.Second
	redisConnectMaxDelay    = 5 * time.Second
	// redisConnectOverallBound caps the total wall-clock time
	// connectRedisWithRetry can spend before giving up and falling back to
	// local backends. Without this, 5 attempts x up to (5s connect timeout +
	// 5s ping timeout) plus backoff delays could block the HTTP listener for
	// ~75s on a genuine Redis outage (not just a cold-start blip) — long
	// enough to blow past most k8s startup/liveness probe budgets and cause a
	// probe-driven restart loop, the opposite of this function's
	// self-healing intent.
	redisConnectOverallBound = 15 * time.Second
)

// connectRedisWithRetry attempts to establish and health-check a Redis/Valkey
// connection, retrying with exponential backoff to survive transient
// cold-start races (container up before DNS/CNI/Redis is actually reachable).
// Without this, a 1-2s blip at startup silently degrades the process to
// local-only rate limiting/response storage for its entire lifetime, with no
// self-healing until the next restart. Bounded to redisConnectOverallBound
// total wall-clock time (see its doc comment) — returns nil (and falls back
// to local backends) once either that bound or redisConnectMaxAttempts is
// reached, whichever comes first.
// bindOrExit binds the main HTTP port or terminates the process. Deliberately
// its own function, not inlined in main: main has a `defer bgCancel()` for
// graceful shutdown, and os.Exit skips deferred calls — gocritic's
// exitAfterDefer flags any os.Exit in a function that also defers. Here that
// defer hasn't bought anything to skip yet (no background work has produced
// anything worth draining before the listener is even bound), so moving the
// exit into its own defer-free function is the correct fix, not a workaround.
// moderationOrExit is its own defer-free function for the same reason as
// bindOrExit: main holds `defer redisBackend.Close()` by the time the moderator
// loads, and gocritic's exitAfterDefer flags any os.Exit that would skip it.
// A broken moderation configuration is a fatal startup misconfiguration, before
// a single request can reach the router.
func moderationOrExit(log *slog.Logger, cfg config.ModerationConfig) *moderation.Moderator {
	moderator, err := moderation.New(context.Background(), cfg)
	if err != nil {
		log.Error("Failed to load moderation", "error", err)
		os.Exit(1)
	}
	return moderator
}

// airConfigProxyStores decides which of priceProfileStore, modelCatalogStore
// and rolloutStore the Proxy is actually given: all three, or all nil. They
// are only ever populated by syncAirConfig, which itself only runs while
// litellm_db.sync_config is on, so wiring the real ones into the Proxy
// regardless would leave /health's air_config (see health.go's
// airConfigHealth) present-but-empty for the common case of sync_config
// off, instead of absent -- the response shape every caller not using this
// feature already asserts on.
func airConfigProxyStores(
	cfg *config.Config,
	priceProfileStore *models.PriceProfileStore,
	modelCatalogStore *models.ModelCatalogStore,
	rolloutStore *models.RolloutStore,
) (*models.PriceProfileStore, *models.ModelCatalogStore, *models.RolloutStore) {
	if !cfg.LiteLLMDB.SyncConfig {
		return nil, nil, nil
	}
	return priceProfileStore, modelCatalogStore, rolloutStore
}

// loadOrganizationPoliciesOrExit is its own defer-free function for the same
// reason as bindOrExit: by this point main holds `defer hybridBackend.Close()`,
// and gocritic's exitAfterDefer flags any os.Exit that would skip it. A failed
// policy load is a fatal startup misconfiguration, before any background work
// worth draining exists.
func loadOrganizationPoliciesOrExit(log *slog.Logger, cfg *config.Config, modelManager *models.Manager, priceRegistry *models.ModelPriceRegistry) *models.OrganizationPolicyRegistry {
	policies, err := models.LoadOrganizationPolicies(cfg.OrganizationPolicies, modelManager, orgPolicyLoadOptions(cfg, priceRegistry))
	if err != nil {
		log.Error("Failed to load organization policies", "error", err)
		os.Exit(1)
	}
	return policies
}

// poolConns narrows a configured pool size to the int32 pgxpool expects,
// saturating rather than wrapping on a nonsensical value.
func poolConns(v int) int32 {
	if v > math.MaxInt32 {
		return math.MaxInt32
	}
	if v < 0 {
		return 0
	}
	return int32(v)
}

func bindOrExit(log *slog.Logger, what string, port int) net.Listener {
	ln, err := (&net.ListenConfig{}).Listen(context.Background(), "tcp", fmt.Sprintf(":%d", port))
	if err != nil {
		log.Error("Failed to bind "+what+" port", "error", err, "port", port)
		os.Exit(1)
	}
	return ln
}

// requestCancelGrace is how long the requests cancelled by drainHTTP get to
// return before the sinks are shut down under them. Cancellation ends a
// request at once, except with drain_upstream_on_abort: the request then keeps
// reading the provider for up to proxy.StreamDrainTimeout to capture its real
// usage, so the grace has to outlast that.
const requestCancelGrace = proxy.StreamDrainTimeout + 5*time.Second

// realtimeSessionShutdownGrace is how long the realtime sessions get to
// close and to book their last usage before the process stops waiting for
// them. It has to outlast the provider's own finish handshake, or the last
// segment of a session that was running during the rollout is lost.
const realtimeSessionShutdownGrace = 30 * time.Second

// sinkShutdownTimeout bounds how long each spend/raw-body sink gets to flush
// its queue on stop.
const sinkShutdownTimeout = 15 * time.Second

// drainHTTP stops the server and gives in-flight requests timeout to finish.
// The ones still running then are cancelled through their request context —
// the same path as a client disconnect, so they still log spend — and get
// grace to return. It never exits the process: the sinks are shut down after
// it, and exiting here would drop every spend entry still queued for them,
// including those of requests that finished long before the stop.
func drainHTTP(log *slog.Logger, server *http.Server, cancelRequests context.CancelFunc, timeout, grace time.Duration) {
	err := shutdownWithin(server, timeout)
	if errors.Is(err, context.DeadlineExceeded) {
		log.Warn("In-flight requests did not finish within shutdown_timeout, cancelling them", "timeout", timeout)
		cancelRequests()
		if err = shutdownWithin(server, grace); errors.Is(err, context.DeadlineExceeded) {
			log.Error("Requests still running after cancellation; they are cut when the process exits", "grace", grace)
			return
		}
	}
	if err != nil {
		log.Error("HTTP server shutdown error", "error", err)
	}
}

func shutdownWithin(server *http.Server, d time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	return server.Shutdown(ctx)
}

// sink is a spend or raw-body log destination with a queue to flush on stop.
type sink interface {
	IsEnabled() bool
	Shutdown(ctx context.Context) error
}

// shutdownSink flushes and closes s, bounded by sinkShutdownTimeout.
func shutdownSink(log *slog.Logger, name string, s sink) {
	if !s.IsEnabled() {
		return
	}
	log.Info("Shutting down " + name + "...")
	ctx, cancel := context.WithTimeout(context.Background(), sinkShutdownTimeout)
	defer cancel()
	if err := s.Shutdown(ctx); err != nil {
		log.Error(name+" shutdown error", "error", err)
	}
}

func connectRedisWithRetry(cfg config.RedisConfig, log *slog.Logger, metrics *monitoring.Metrics) *ratelimit.RedisBackend {
	deadline := time.Now().Add(redisConnectOverallBound)
	delay := redisConnectBaseDelay
	for attempt := 1; attempt <= redisConnectMaxAttempts; attempt++ {
		// Always let attempt 1 run regardless of the deadline — this check
		// only short-circuits *subsequent* attempts once we're already over
		// budget, it never skips the first try.
		if attempt > 1 && time.Now().After(deadline) {
			log.Warn("Redis connect retry budget exhausted, falling back to local backends", "attempt", attempt, "max_attempts", redisConnectMaxAttempts)
			break
		}
		rb, err := ratelimit.NewRedisBackend(cfg)
		if err != nil {
			metrics.RecordRedisConnectionError("connect")
			log.Warn("Failed to connect to Redis, will retry", "error", err, "attempt", attempt, "max_attempts", redisConnectMaxAttempts)
		} else {
			// Verify Redis is responsive with a health check ping.
			// Use explicit cancel (not defer) so the context is released immediately.
			pingCtx, pingCancel := context.WithTimeout(context.Background(), 5*time.Second)
			pingErr := rb.Ping(pingCtx)
			pingCancel()
			if pingErr == nil {
				log.Info("Connected to Redis/Valkey", "addresses", cfg.InitAddresses, "attempt", attempt)
				return rb
			}
			metrics.RecordRedisConnectionError("ping")
			log.Warn("Redis health check failed, will retry", "error", pingErr, "attempt", attempt, "max_attempts", redisConnectMaxAttempts)
			rb.Close()
		}

		if attempt < redisConnectMaxAttempts {
			sleepFor := delay
			if remaining := time.Until(deadline); remaining < sleepFor {
				sleepFor = remaining // don't oversleep past the overall bound
			}
			if sleepFor > 0 {
				time.Sleep(sleepFor)
			}
			delay = min(delay*2, redisConnectMaxDelay)
		}
	}

	log.Error("Failed to connect to Redis after retries, falling back to local backends", "attempts", redisConnectMaxAttempts)
	metrics.RecordRedisFallback()
	return nil
}

func logCredentials(log *slog.Logger, credentials []config.CredentialConfig) {
	log.Info("Loaded credentials", "count", len(credentials))
	for i, cred := range credentials {
		log.Info("Credential configured",
			"index", i+1,
			"name", cred.Name,
			"type", cred.Type,
			"base_url", cred.BaseURL,
			"rpm", cred.RPM,
		)
	}
}

// initializeBalancer builds the fail2ban tracker, rate limiter, and balancer.
// The returned *ratelimit.HybridBackend (nil unless cfg.Redis.Hybrid is set
// with a non-nil redisBackend) must be Close()'d by the caller at process
// shutdown — NOT from a defer inside this function, which would close it
// (and kill its background writeWorker/syncWorker) within microseconds of
// construction, before the server ever serves a request.
func initializeBalancer(
	cfg *config.Config,
	log *slog.Logger,
	redisBackend *ratelimit.RedisBackend,
	metrics *monitoring.Metrics,
) (*fail2ban.Fail2Ban, *ratelimit.RPMLimiter, *balancer.RoundRobin, *ratelimit.HybridBackend) {
	rules := convertFailBanRules(cfg.Fail2Ban.ErrorCodeRules, cfg.Fail2Ban.BanDuration, log)
	f2b := fail2ban.NewWithRules(cfg.Fail2Ban.MaxAttempts, cfg.Fail2Ban.BanDuration,
		cfg.Fail2Ban.ErrorCodes, rules)
	f2b.SetLogger(log)
	if len(cfg.Fail2Ban.CredentialOverrides) > 0 {
		overrides := make(map[string]fail2ban.CredentialOverride, len(cfg.Fail2Ban.CredentialOverrides))
		for name, override := range cfg.Fail2Ban.CredentialOverrides {
			overrides[name] = fail2ban.CredentialOverride{
				ErrorCodes:     override.ErrorCodes,
				ErrorCodeRules: convertFailBanRules(override.ErrorCodeRules, cfg.Fail2Ban.BanDuration, log),
			}
		}
		f2b.SetCredentialOverrides(overrides)
	}

	var rateLimiter *ratelimit.RPMLimiter
	var hybridBackend *ratelimit.HybridBackend
	if redisBackend != nil {
		limiterBackend := balancerRedisBackend(cfg.Redis, redisBackend)
		if cfg.Redis.Hybrid {
			log.Info("Rate limiter: using hybrid backend (local decisions, async Redis sync)",
				"sync_interval", cfg.Redis.SyncInterval, "balancer_key_prefix", limiterBackend.KeyPrefix())
			hybridBackend = ratelimit.NewHybridBackend(limiterBackend, cfg.Redis.SyncInterval, log, metrics)
			rateLimiter = ratelimit.NewWithHybrid(hybridBackend)
		} else {
			log.Info("Rate limiter: using Redis backend", "balancer_key_prefix", limiterBackend.KeyPrefix())
			rateLimiter = ratelimit.NewWithRedis(limiterBackend)
		}
	} else {
		rateLimiter = ratelimit.New()
	}

	bal := balancer.New(cfg.Credentials, f2b, rateLimiter)
	bal.SetLogger(log)

	return f2b, rateLimiter, bal, hybridBackend
}

// balancerRedisBackend returns the backend for the balancer's credential/model
// counters. By default redis.balancer_key_prefix equals redis.key_prefix and
// the deployment's own backend is used as is (current behaviour). A different
// prefix gives counters shared with other deployments that set the same value.
// The empty check only covers configs built in code (e.g. tests), where the
// YAML default is not applied.
func balancerRedisBackend(cfg config.RedisConfig, own *ratelimit.RedisBackend) *ratelimit.RedisBackend {
	if cfg.BalancerKeyPrefix == "" || cfg.BalancerKeyPrefix == cfg.KeyPrefix {
		return own
	}
	return own.WithSharedKeyPrefix(cfg.BalancerKeyPrefix)
}

func convertFailBanRules(
	rules []config.ErrorCodeRuleConfig,
	defaultBanDuration time.Duration,
	log *slog.Logger,
) []fail2ban.ErrorCodeRule {
	converted := make([]fail2ban.ErrorCodeRule, 0, len(rules))
	for _, rule := range rules {
		banDuration := defaultBanDuration
		if rule.BanDuration == "permanent" {
			banDuration = 0 // 0 = permanent ban in fail2ban
		} else if rule.BanDuration != "" {
			if dur, err := time.ParseDuration(rule.BanDuration); err == nil {
				banDuration = dur
			} else {
				log.Error("Invalid ban_duration in error_code_rules",
					"error_code", rule.Code, "error", err)
			}
		}

		converted = append(converted, fail2ban.ErrorCodeRule{
			Code:        rule.Code,
			MaxAttempts: rule.MaxAttempts,
			BanDuration: banDuration,
		})
	}
	return converted
}

func initializeModelManager(
	log *slog.Logger,
	cfg *config.Config,
	rateLimiter *ratelimit.RPMLimiter,
	bal *balancer.RoundRobin,
) *models.Manager {
	modelManager := models.New(log, cfg.Server.DefaultModelsRPM, cfg.Models)
	modelManager.LoadModelsFromConfig(cfg.Credentials)
	modelManager.SetCredentials(cfg.Credentials)
	if len(cfg.ModelAlias) > 0 {
		modelManager.SetModelAliases(cfg.ModelAlias)
	}
	// nil preserves legacy discovery; an explicit empty list denies all client IDs.
	if cfg.ClientModelIDs != nil {
		if len(cfg.ClientModelIDs) == 0 {
			log.Warn("client_model_ids is explicitly empty: client model surface is deny-all")
		}
		modelManager.SetClientModelIDs(cfg.ClientModelIDs)
	}
	if len(cfg.PublicModelAlias) > 0 {
		modelManager.SetPublicModelAliases(cfg.PublicModelAlias)
	}
	if len(cfg.AcceptedModelAlias) > 0 {
		modelManager.SetAcceptedModelAliases(cfg.AcceptedModelAlias)
	}

	// Initialize rate limiters for each model
	modelsResp := modelManager.GetAllModels()
	for _, cred := range cfg.Credentials {
		for _, model := range modelsResp.Data {
			if modelManager.HasModel(cred.Name, model.ID) {
				rpm := modelManager.GetModelRPMForCredential(model.ID, cred.Name)
				tpm := modelManager.GetModelTPMForCredential(model.ID, cred.Name)
				rateLimiter.AddModelWithTPM(cred.Name, model.ID, rpm, tpm)
				weight := balancer.EffectiveWeight(modelManager.GetModelWeightForCredential(model.ID, cred.Name), cred.Weight)
				log.Debug("Initialized model rate limiters",
					"credential", cred.Name,
					"model", model.ID,
					"rpm", rpm,
					"tpm", tpm,
					"weight", weight,
				)
				if weight != 1 {
					log.Info("Weighted routing configured",
						"credential", cred.Name,
						"model", model.ID,
						"weight", weight,
					)
				}
			}
		}
	}

	bal.SetModelChecker(modelManager)
	return modelManager
}

// startDBModelTableSyncLoop starts a background goroutine that periodically reloads
// credentials and models from the LiteLLM DB and applies a diff to the live router.
// - New DB credentials are added to the balancer and rate limiter.
// - Removed DB credentials are dropped from the balancer (rate limiter entries left stale).
// - New/changed model limits are reflected immediately in the model manager.
// - Static (YAML) credentials and models are never modified.
func startDBModelTableSyncLoop(
	bgCtx context.Context,
	log *slog.Logger,
	dbManager litellmdb.Manager,
	staticCreds []config.CredentialConfig,
	bal *balancer.RoundRobin,
	modelManager *models.Manager,
	rateLimiter *ratelimit.RPMLimiter,
	priceRegistry *models.ModelPriceRegistry,
	priceProfileStore *models.PriceProfileStore,
	modelCatalogStore *models.ModelCatalogStore,
	rolloutStore *models.RolloutStore,
	orgPolicyStore *models.OrganizationPolicyStore,
	staticOrgPolicies *models.OrganizationPolicyRegistry,
	setOrganizationPolicies func(*models.OrganizationPolicyRegistry),
	cfg *config.Config,
	interval time.Duration,
	wg *sync.WaitGroup,
) {
	wg.Add(1)
	go func() {
		defer wg.Done()

		ticker := time.NewTicker(interval)
		defer ticker.Stop()

		for {
			select {
			case <-bgCtx.Done():
				log.Debug("DB model table sync loop stopped")
				return
			case <-ticker.C:
				syncDBModelTable(bgCtx, log, dbManager, staticCreds, bal, modelManager, rateLimiter,
					priceRegistry, priceProfileStore, modelCatalogStore, rolloutStore,
					orgPolicyStore, staticOrgPolicies, setOrganizationPolicies, cfg)
			}
		}
	}()

	log.Info("DB model table sync loop started", "interval", interval)
}

// syncDBModelTable performs a single sync cycle. load_db_models and sync_config
// are independent: either, both, or (since the loop itself only starts when at
// least one is set) exactly one of them runs on a given tick, and a panic or
// fetch failure in one must not prevent the other from running.
func syncDBModelTable(
	ctx context.Context,
	log *slog.Logger,
	dbManager litellmdb.Manager,
	staticCreds []config.CredentialConfig,
	bal *balancer.RoundRobin,
	modelManager *models.Manager,
	rateLimiter *ratelimit.RPMLimiter,
	priceRegistry *models.ModelPriceRegistry,
	priceProfileStore *models.PriceProfileStore,
	modelCatalogStore *models.ModelCatalogStore,
	rolloutStore *models.RolloutStore,
	orgPolicyStore *models.OrganizationPolicyStore,
	staticOrgPolicies *models.OrganizationPolicyRegistry,
	setOrganizationPolicies func(*models.OrganizationPolicyRegistry),
	cfg *config.Config,
) {
	if cfg.LiteLLMDB.LoadLitellmDBModels {
		syncDBModels(ctx, log, dbManager, staticCreds, bal, modelManager, rateLimiter, priceRegistry, cfg)
	}
	if cfg.LiteLLMDB.SyncConfig {
		// The error is already logged inside syncAirConfig; the loop's next
		// tick retries it, same as a failed startup sync.
		_ = syncAirConfig(ctx, log, dbManager, modelManager, priceProfileStore, modelCatalogStore, rolloutStore,
			orgPolicyStore, staticOrgPolicies, setOrganizationPolicies, orgPolicyLoadOptions(cfg, priceRegistry))
	}
}

// syncDBModels fetches fresh model/credential/price DB data and applies diffs.
// This is the load_db_models sync step, unchanged since before it was split
// out of syncDBModelTable so it could run independently of syncAirConfig.
func syncDBModels(
	ctx context.Context,
	log *slog.Logger,
	dbManager litellmdb.Manager,
	staticCreds []config.CredentialConfig,
	bal *balancer.RoundRobin,
	modelManager *models.Manager,
	rateLimiter *ratelimit.RPMLimiter,
	priceRegistry *models.ModelPriceRegistry,
	cfg *config.Config,
) {
	defer func() {
		if r := recover(); r != nil {
			log.Error("Panic in DB model sync", "panic", r)
		}
	}()

	fetchCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	dbCreds, dbModelCfgs, dbPrices, dbAliases, err := dbManager.FetchModelsForAIR(fetchCtx, cfg.Server.MasterKey)
	if err != nil {
		log.Warn("DB model table sync: fetch failed", "error", err)
		return
	}

	// Apply DB credentials to balancer (diff is computed inside UpdateDBCredentials).
	bal.UpdateDBCredentials(dbCreds)
	// The one line this path never printed: with logging_level at warn nothing but the skips was visible, so an
	// empty base_url on a provider type that needs one (every one but a proxy, vllm and Vertex) built the request
	// against the relative path alone and every attempt failed with no trace of why. One line per sync.
	logUnroutableDBCredentials(log, dbCreds)

	// Build the current complete credential list (static + new DB) for model mapping.
	allCreds := append(append([]config.CredentialConfig(nil), staticCreds...), dbCreds...)

	// Apply DB models to model manager and update its credential list so that
	// DB-sourced proxy credentials participate in GetAllModels remote fetches.
	modelManager.UpdateDBModels(dbModelCfgs, staticCreds, allCreds)
	modelManager.SetCredentials(allCreds)
	// After the models: an alias never shadows a routable model of the same name.
	modelManager.SetDBPublicModelAliases(dbAliases)

	// Upsert rate limiter entries for all DB credential+model pairs.
	// For models with no specific credential, register only static (YAML) creds —
	// synthetic DB credentials (db-model-*) must not be cross-mapped to other models.
	for _, dm := range dbModelCfgs {
		if dm.Credential != "" {
			rateLimiter.AddModelWithTPM(dm.Credential, dm.Name, dm.RPM, dm.TPM)
		} else {
			credTargets := staticCreds
			if len(credTargets) == 0 {
				// DB-only setup: map global models to non-synthetic DB creds.
				credTargets = dbCreds
			}
			for _, cred := range credTargets {
				if strings.HasPrefix(cred.Name, "db-model-") {
					continue
				}
				rateLimiter.AddModelWithTPM(cred.Name, dm.Name, dm.RPM, dm.TPM)
			}
		}
	}

	// Merge DB prices into the price registry (does not replace file-loaded prices for
	// models that are absent from the DB).
	if len(dbPrices) > 0 {
		priceRegistry.MergeDB(dbPrices)
	}

	log.Debug("DB model table sync completed",
		"credentials", len(dbCreds),
		"models", len(dbModelCfgs),
		"prices", len(dbPrices),
	)
}

// Retry budget for the startup air_* sync (see applyInitialAirConfig): a brief
// cold-start blip (DB not reachable yet, DNS/CNI race) is retried instead of
// leaving the router on file policies for a full db_model_sync_interval.
const (
	airConfigInitialSyncAttempts  = 4
	airConfigInitialSyncBaseDelay = 500 * time.Millisecond
	airConfigInitialSyncMaxDelay  = 2 * time.Second
)

// airConfigInitialSyncBound caps wall-clock time of the startup sync. It is the
// same 30s that syncAirConfig gives a single fetch, so a slow-but-working fetch
// is not cut earlier than it was before the retry existed -- the retry only adds
// time when an attempt fails fast. A var so the stalled-fetch regression test
// can shorten it.
var airConfigInitialSyncBound = 30 * time.Second

// airConfigInitialSyncSleep waits between startup sync attempts, honoring the
// overall startup deadline (ctx) so a cancellation ends the wait at once. It is
// swapped in tests to keep the retry-budget tests instant.
var airConfigInitialSyncSleep = func(ctx context.Context, d time.Duration) {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
	case <-t.C:
	}
}

// applyInitialAirConfig runs the first air_* config sync synchronously at
// startup when litellm_db.sync_config is on. startDBModelTableSyncLoop's ticker
// fires only after db_model_sync_interval (1m by default), so without this call
// an organization configured only in the DB (air_org_policy) has no policy of
// its own until that first tick: requests from it are admitted without its
// model allowlist, credential denylist or custom pricing enforced, and DB price
// profiles/catalog are not applied either. The call happens before the HTTP
// server is bound, so the readiness probe only passes once the first sync
// finished -- the same condition a tick runs under.
//
// A fetch failure is retried with exponential backoff within a bounded budget
// (airConfigInitialSyncAttempts / airConfigInitialSyncBound): a transient
// startup hiccup is recovered before the listener opens. If every attempt
// fails, the error is logged and startup continues on config.yaml policies and
// the static baseline -- same as a failed tick -- and the regular sync loop
// keeps retrying every db_model_sync_interval. is_required=true already makes
// a DB that is down at this point fatal earlier, in initializeLiteLLMDB.
func applyInitialAirConfig(
	ctx context.Context,
	log *slog.Logger,
	dbManager litellmdb.Manager,
	modelManager *models.Manager,
	priceRegistry *models.ModelPriceRegistry,
	priceProfileStore *models.PriceProfileStore,
	modelCatalogStore *models.ModelCatalogStore,
	rolloutStore *models.RolloutStore,
	orgPolicyStore *models.OrganizationPolicyStore,
	staticOrgPolicies *models.OrganizationPolicyRegistry,
	setOrganizationPolicies func(*models.OrganizationPolicyRegistry),
	cfg *config.Config,
) {
	if !cfg.LiteLLMDB.SyncConfig {
		return
	}
	opts := orgPolicyLoadOptions(cfg, priceRegistry)
	// The overall bound is a context deadline, not a between-attempts check:
	// syncAirConfig derives each fetch's timeout from the context it is given,
	// so a stalled fetch cannot run for its own 30s past the bound -- the first
	// attempt and every retry are cut off at the same deadline.
	boundCtx, cancel := context.WithTimeout(ctx, airConfigInitialSyncBound)
	defer cancel()
	sync := func() error {
		return syncAirConfig(boundCtx, log, dbManager, modelManager, priceProfileStore, modelCatalogStore, rolloutStore,
			orgPolicyStore, staticOrgPolicies, setOrganizationPolicies, opts)
	}

	delay := airConfigInitialSyncBaseDelay
	var err error
	attempts := 0
	for attempt := 1; attempt <= airConfigInitialSyncAttempts; attempt++ {
		if attempt > 1 && boundCtx.Err() != nil {
			log.Warn("Air config initial sync retry budget exhausted",
				"attempt", attempt, "max_attempts", airConfigInitialSyncAttempts)
			break
		}
		attempts = attempt
		if err = sync(); err == nil {
			return
		}
		if attempt == airConfigInitialSyncAttempts || boundCtx.Err() != nil {
			break
		}
		// The sleep already returns early on boundCtx.Done(), so the deadline
		// needs no separate clamp here.
		airConfigInitialSyncSleep(boundCtx, delay)
		delay = min(delay*2, airConfigInitialSyncMaxDelay)
	}
	log.Error("Air config initial sync failed; serving with config.yaml policies until the sync loop retries",
		"error", err, "attempts", attempts)
}

// orgPolicyLoadOptions is the litellm_db prerequisite set BuildDBOrganizationPolicies
// reads: the same flags LoadOrganizationPolicies was given for config.yaml.
// It also carries the router's own Moonshot tool prices, so an organization
// priced from its own profile (file tariff or DB profile) bills the router's
// Moonshot Search/Fetch calls the same way the default registry does.
func orgPolicyLoadOptions(cfg *config.Config, priceRegistry *models.ModelPriceRegistry) models.OrganizationPolicyLoadOptions {
	opts := models.OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled:      cfg.LiteLLMDB.Enabled,
		LiteLLMDBRequired:     cfg.LiteLLMDB.IsRequired,
		DisableSpendLogsWrite: cfg.LiteLLMDB.DisableSpendLogsWrite,
	}
	if priceRegistry != nil {
		if prices, ok := priceRegistry.MoonshotToolPrices(); ok {
			opts.MoonshotToolPrices = prices
		}
	}
	return opts
}

// syncAirConfig reads this router's air_* rows from LiteLLM_Config and
// applies the price profiles, the model catalog and the rollout stages to
// priceProfileStore, modelCatalogStore and rolloutStore, then consults
// rolloutStore.Catalog() to decide what modelManager does with the
// catalog: "full" installs it as a DB override (ApplyDBModelCatalog) that
// replaces model_alias/accepted_model_alias/client_model_ids wholesale;
// "shadow" leaves config.yaml in effect and only logs the diff
// (LogModelCatalogShadowDiff); anything else (including "off" or an
// unrecognised value) clears any previously-installed override
// (ClearDBModelCatalogOverride). The prices rollout stage, once applied,
// only ever gates a shadow-mode price comparison and canary/full DB
// billing on the request path (see internal/proxy's
// effectiveOrganizationPrice).
//
// Price profiles are merged into priceProfileStore one at a time (see
// PriceProfileStore.Replace): a profile this sync found no usable current
// version for simply isn't in the map passed here, so it keeps whatever it
// last resolved to. The catalog has only one current version, so the
// analogous case -- no usable catalog version this cycle -- is handled by
// not calling modelCatalogStore.Replace at all, leaving the previous
// version (and whatever modelManager did with it) in place. Organization
// policies follow the same per-organization stickiness via
// OrganizationPolicyStore.Replace, then setOrganizationPolicies (the live
// Proxy's SetOrganizationPolicies) installs the merge of staticOrgPolicies
// (config.yaml, always wins) with the DB-sourced ones (see
// models.MergeOrganizationPolicies) -- unconditionally, with no rollout
// gate: an air_org_policy row is understood to define a brand-new
// organization client.ts never had, not to shadow-compare against one it
// already defines. orgPolicyOpts gates BuildDBOrganizationPolicies exactly
// like LoadOrganizationPolicies gates config.yaml's organization_policies
// (custom pricing requires spend logs to actually be written): unmet, no
// DB organization is ever installed, same as config.yaml's would fail to
// load at startup.
func syncAirConfig(
	ctx context.Context,
	log *slog.Logger,
	dbManager litellmdb.Manager,
	modelManager *models.Manager,
	priceProfileStore *models.PriceProfileStore,
	modelCatalogStore *models.ModelCatalogStore,
	rolloutStore *models.RolloutStore,
	orgPolicyStore *models.OrganizationPolicyStore,
	staticOrgPolicies *models.OrganizationPolicyRegistry,
	setOrganizationPolicies func(*models.OrganizationPolicyRegistry),
	orgPolicyOpts models.OrganizationPolicyLoadOptions,
) (err error) {
	defer func() {
		if r := recover(); r != nil {
			log.Error("Panic in air config sync", "panic", r)
			err = fmt.Errorf("air config sync panicked: %v", r)
		}
	}()

	fetchCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	rows, err := dbManager.FetchAirConfig(fetchCtx)
	if err != nil {
		log.Warn("Air config sync: fetch failed", "error", err)
		return err
	}
	for _, rowErr := range rows.Errors {
		log.Warn("Air config sync: ignoring a row", "error", rowErr)
	}

	priceProfiles := make(map[string]models.PriceProfileVersion, len(rows.PriceProfiles))
	for profileID, profile := range rows.PriceProfiles {
		if profile.CurrentVersion == "" {
			continue
		}
		version, ok := profile.Versions[profile.CurrentVersion]
		if !ok {
			// buildAirConfig only sets CurrentVersion when that version
			// decoded successfully; this is defensive, not expected.
			continue
		}
		prices := models.ApplyProfileMoonshotToolPrices(version.Prices, orgPolicyOpts.MoonshotToolPrices)
		priceProfiles[profileID] = models.PriceProfileVersion{
			Version: profile.CurrentVersion,
			SHA256:  version.SHA256,
			Prices:  prices,
		}
	}
	priceProfileStore.Replace(priceProfiles)

	catalogApplied := false
	if rows.CatalogVersion != "" {
		if payload, ok := rows.ModelCatalog[rows.CatalogVersion]; ok {
			modelCatalogStore.Replace(models.ModelCatalog{
				Version:            rows.CatalogVersion,
				SHA256:             payload.SHA256,
				ModelAlias:         payload.ModelAlias,
				AcceptedModelAlias: payload.AcceptedModelAlias,
				ClientModelIDs:     payload.ClientModelIDs,
			})
			catalogApplied = true
		}
	}

	// A malformed air_rollout row must not silently revert an already-active
	// shadow/canary/full stage to off: rows.Rollout is the zero value in
	// that case, same as "never configured" -- only RolloutInvalid tells
	// them apart. Skipping the replace leaves the rollout store's last
	// valid stage in effect until a later sync decodes the row cleanly.
	if rows.RolloutInvalid {
		log.Warn("Air config sync: air_rollout row invalid, keeping the previous rollout stage")
	} else {
		rolloutStore.Replace(
			models.Rollout{Mode: models.RolloutMode(rows.Rollout.Prices.Mode), DBPercentBP: rows.Rollout.Prices.DBPercentBP},
			models.Rollout{Mode: models.RolloutMode(rows.Rollout.Catalog.Mode), DBPercentBP: rows.Rollout.Catalog.DBPercentBP},
		)
	}

	// air_rollout.catalog only ever recognises off/shadow/full (section 3 of
	// the migration plan has no catalog canary stage, unlike prices) -- an
	// unrecognised value, same as off, clears any override so a typo in the
	// row can never leave a stale DB catalog silently in effect.
	currentCatalog := modelCatalogStore.Current()
	switch rolloutStore.Catalog().Mode {
	case models.RolloutFull:
		if currentCatalog.Version == "" {
			// No catalog has ever synced successfully (fresh process, or
			// every attempt so far failed to decode): modelCatalogStore's
			// zero value has nil ClientModelIDs, which ApplyDBModelCatalog
			// would read as "not configured" and lift a configured
			// client_model_ids deny-all boundary, exposing backend model
			// IDs to ordinary keys. Keep config.yaml in effect until a
			// real version is available.
			log.Warn("Air config sync: catalog rollout is full but no usable DB catalog has loaded yet, keeping config.yaml in effect")
			modelManager.ClearDBModelCatalogOverride()
		} else if currentCatalog.ClientModelIDs == nil {
			// The decoder rejects a payload without client_model_ids, so
			// this only guards a catalog that reached the store another
			// way: nil means "not configured", which would lift the
			// deny-all boundary -- the same fail-open the decoder prevents.
			log.Warn("Air config sync: DB catalog has no client_model_ids, keeping config.yaml's client surface",
				"catalog_version", currentCatalog.Version)
			modelManager.ClearDBModelCatalogOverride()
		} else {
			modelManager.ApplyDBModelCatalog(currentCatalog)
		}
	case models.RolloutShadow:
		modelManager.ClearDBModelCatalogOverride()
		modelManager.LogModelCatalogShadowDiff(currentCatalog)
	default:
		modelManager.ClearDBModelCatalogOverride()
	}

	dbOrgPolicies := models.BuildDBOrganizationPolicies(rows.OrgPolicies, modelManager, priceProfileStore, orgPolicyOpts, log)
	orgPolicyStore.Replace(dbOrgPolicies)
	setOrganizationPolicies(models.MergeOrganizationPolicies(staticOrgPolicies, orgPolicyStore))

	log.Debug("Air config sync completed",
		"price_profiles_applied", len(priceProfiles),
		"price_profiles_seen", len(rows.PriceProfiles),
		"catalog_applied", catalogApplied,
		"catalog_version", rows.CatalogVersion,
		"org_policies_seen", len(rows.OrgPolicies),
		"org_policies_applied", len(dbOrgPolicies),
		"prices_rollout_mode", rows.Rollout.Prices.Mode,
		"catalog_rollout_mode", rows.Rollout.Catalog.Mode,
		"errors", len(rows.Errors),
	)
	return nil
}

// logUnroutableDBCredentials names the rows of this sync that cannot build a request: every converter but Vertex's
// starts from a base URL (config.Validate requires one for every type, these included - validation.go), so a row
// without one is a catalog mistake (the account's base_url was left empty), not something a retry fixes. Vertex is the
// exception: its URL is built from the project and location, and it has no base_url of its own.
func logUnroutableDBCredentials(log *slog.Logger, creds []config.CredentialConfig) {
	var missing []string
	for _, cred := range creds {
		if cred.Type == config.ProviderTypeVertexAI {
			continue
		}
		if cred.BaseURL == "" {
			missing = append(missing, fmt.Sprintf("%s (%s)", cred.Name, cred.Type))
		}
	}
	if len(missing) > 0 {
		log.Warn("DB credentials without a base_url cannot route; fill base_url in the catalog",
			"count", len(missing), "credentials", missing)
	}
}

// applyInitialDBModelTable fetches DB data and applies it through UpdateDBCredentials /
// UpdateDBModels (same path as the sync loop). This guarantees that staticCreds and
// staticModelLimits inside the balancer and model manager are YAML-only, so subsequent
// sync cycles can correctly add/remove DB-sourced entries.
func applyInitialDBModelTable(
	ctx context.Context,
	dbManager litellmdb.Manager,
	staticCreds []config.CredentialConfig,
	bal *balancer.RoundRobin,
	modelManager *models.Manager,
	rateLimiter *ratelimit.RPMLimiter,
	priceRegistry *models.ModelPriceRegistry,
	cfg *config.Config,
	log *slog.Logger,
) {
	fetchCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	dbCreds, dbModelCfgs, dbPrices, dbAliases, err := dbManager.FetchModelsForAIR(fetchCtx, cfg.Server.MasterKey)
	if err != nil {
		log.Warn("Failed to load initial model table from LiteLLM DB (continuing without DB models)",
			"error", err,
		)
		return
	}

	bal.UpdateDBCredentials(dbCreds)
	logUnroutableDBCredentials(log, dbCreds)

	allCreds := append(append([]config.CredentialConfig(nil), staticCreds...), dbCreds...)
	modelManager.UpdateDBModels(dbModelCfgs, staticCreds, allCreds)
	// Let the model manager know about all credentials (including DB proxy creds)
	// so that GetAllModels can fetch remote model lists from DB-sourced proxy credentials.
	modelManager.SetCredentials(allCreds)
	// After the models: an alias never shadows a routable model of the same name.
	modelManager.SetDBPublicModelAliases(dbAliases)

	// For models with no specific credential, register only static (YAML) creds.
	// Synthetic DB credentials (db-model-*) are model-specific and must not be
	// cross-mapped to unrelated models.
	for _, dm := range dbModelCfgs {
		if dm.Credential != "" {
			rateLimiter.AddModelWithTPM(dm.Credential, dm.Name, dm.RPM, dm.TPM)
		} else {
			credTargets := staticCreds
			if len(credTargets) == 0 {
				// DB-only setup: map global models to non-synthetic DB creds.
				credTargets = dbCreds
			}
			for _, cred := range credTargets {
				if strings.HasPrefix(cred.Name, "db-model-") {
					continue
				}
				rateLimiter.AddModelWithTPM(cred.Name, dm.Name, dm.RPM, dm.TPM)
			}
		}
	}

	if len(dbPrices) > 0 {
		priceRegistry.MergeDB(dbPrices)
	}

	log.Info("Applied initial DB model table",
		"credentials", len(dbCreds),
		"models", len(dbModelCfgs),
		"prices", len(dbPrices),
	)
}

// newRootHandler wraps mux with the server-wide middleware. A request passes
// them in this order: request ID, per-key metrics, tracing, mux.
func newRootHandler(mux http.Handler, cfg *config.Config, keyMetrics *monitoring.KeyMetrics, tracesEnabled bool) http.Handler {
	rootHandler := mux
	if tracesEnabled {
		// Server spans for every API request; health/readiness probes and
		// metrics scrapes are excluded to avoid trace noise.
		otelOpts := []otelhttp.Option{
			otelhttp.WithFilter(func(r *http.Request) bool {
				switch r.URL.Path {
				case cfg.Monitoring.HealthCheckPath, "/health/readiness", "/metrics":
					return false
				}
				return true
			}),
			otelhttp.WithSpanNameFormatter(func(_ string, r *http.Request) string {
				return r.Method + " " + r.URL.Path
			}),
		}
		// When the incoming traceparent is not trusted (no trusted hop such as a
		// LiteLLM proxy in front), override the handler's propagator with a no-op
		// extractor so client-supplied trace context is ignored and every request
		// starts a fresh root span. Outgoing propagation to upstreams still uses
		// the global propagator via the HTTP client transport and is unaffected.
		if !cfg.OTEL.TrustIncomingTraceparent {
			otelOpts = append(otelOpts, otelhttp.WithPropagators(propagation.NewCompositeTextMapPropagator()))
		}
		rootHandler = otelhttp.NewHandler(rootHandler, "auto_ai_router", otelOpts...)
	}
	// Per-key request counters observe the final status of every request, so
	// they wrap the whole mux (no-op when key metrics are disabled). They must
	// also wrap the otelhttp handler above, not be wrapped by it: the middleware
	// passes on a copy of the request, and otelhttp labels its request metrics
	// with the route (http.route) the mux set on the request otelhttp passed on.
	rootHandler = keyMetrics.Middleware(rootHandler)
	// Must wrap (run before) the otelhttp handler above, not be wrapped by it:
	// the request ID needs to already be in context by the time otelhttp starts
	// the server span, so the telemetry package's IDGenerator can reuse it as
	// the span's trace_id. Also echoes the ID to the client via X-Request-Id,
	// independently of whether tracing is enabled.
	//
	// trustIncomingTraceparent mirrors the otelhttp propagator override above:
	// only trust an inbound traceparent's trace ID as our request ID when
	// otelhttp will actually honor it (tracing enabled AND the config trusts
	// it) — otherwise otelhttp starts a fresh root span and adopting the
	// header's ID here would just be a second, uncorrelated fork.
	trustIncomingTraceparent := tracesEnabled && cfg.OTEL.TrustIncomingTraceparent
	return requestid.Middleware(trustIncomingTraceparent)(rootHandler)
}

// initializeKeyMetrics registers per-API-key metrics when
// monitoring.key_metrics is enabled and usable; nil disables every hook.
func initializeKeyMetrics(cfg *config.Config, log *slog.Logger) *monitoring.KeyMetrics {
	if !cfg.Monitoring.KeyMetrics.Enabled {
		return nil
	}
	if !cfg.KeyMetricsEnabled() {
		log.Warn("monitoring.key_metrics.enabled ignored: requires litellm_db.enabled and prometheus_enabled or otel.enabled",
			"litellm_db_enabled", cfg.LiteLLMDB.Enabled,
			"metrics_collection_enabled", cfg.MetricsCollectionEnabled())
		return nil
	}
	km, err := monitoring.NewKeyMetrics(prometheus.DefaultRegisterer, monitoring.KeyMetricsOptions{
		InfoLabels: cfg.Monitoring.KeyMetrics.InfoLabels,
		MaxKeys:    cfg.Monitoring.KeyMetrics.MaxKeys,
		IdleTTL:    cfg.Monitoring.KeyMetrics.IdleTTL,
	})
	if err != nil {
		log.Error("Failed to register per-key metrics; disabled", "error", err)
		return nil
	}
	log.Info("Per-key metrics enabled",
		"max_keys", cfg.Monitoring.KeyMetrics.MaxKeys,
		"idle_ttl", cfg.Monitoring.KeyMetrics.IdleTTL.String())
	return km
}

func initializeLiteLLMDB(cfg *config.Config, log *slog.Logger) litellmdb.Manager {
	if !cfg.LiteLLMDB.Enabled {
		log.Info("LiteLLM DB integration disabled - using NoopManager (no security checks)")
		return litellmdb.NewNoopManager()
	}

	log.Info("Initializing LiteLLM DB integration...", "is_required", cfg.LiteLLMDB.IsRequired)

	litellmCfg := &litellmdb.Config{
		DatabaseURL:                 cfg.LiteLLMDB.DatabaseURL,
		MaxConns:                    poolConns(cfg.LiteLLMDB.MaxConns),
		MinConns:                    poolConns(cfg.LiteLLMDB.MinConns),
		HealthCheckInterval:         cfg.LiteLLMDB.HealthCheckInterval,
		ConnectTimeout:              cfg.LiteLLMDB.ConnectTimeout,
		AuthCacheTTL:                cfg.LiteLLMDB.AuthCacheTTL,
		AuthCacheSize:               cfg.LiteLLMDB.AuthCacheSize,
		LogQueueSize:                cfg.LiteLLMDB.LogQueueSize,
		LogBatchSize:                cfg.LiteLLMDB.LogBatchSize,
		LogFlushInterval:            cfg.LiteLLMDB.LogFlushInterval,
		LogQueueFullTimeout:         &cfg.LiteLLMDB.LogQueueFullTimeout,
		LogWorkers:                  cfg.LiteLLMDB.LogWorkers,
		SpendUpdatesSingleRoundTrip: cfg.LiteLLMDB.SpendUpdatesSingleRoundTrip,
		DisableSpendLogsWrite:       cfg.LiteLLMDB.DisableSpendLogsWrite,
		IncludeTeamSpendInUserSpend: &cfg.LiteLLMDB.IncludeTeamSpendInUserSpend,
		PersonalOrganizationID:      cfg.LiteLLMDB.PersonalOrganizationID,
		DailySpendTimezone:          cfg.LiteLLMDB.DailySpendTimezone,
		EnforceKeyBudgetWindows:     cfg.LiteLLMDB.EnforceKeyBudgetWindows,
		BudgetTimezone:              cfg.LiteLLMDB.BudgetTimezone,
		BudgetResetTime:             cfg.LiteLLMDB.BudgetResetTime,
		EnableCostMargin:            cfg.LiteLLMDB.EnableCostMargin,
		Logger:                      log,
	}

	manager, err := litellmdb.New(litellmCfg)
	if err != nil {
		// A personal organization that does not exist would leave every personal
		// balance unchecked, so it stops the router even where the DB is optional.
		if errors.Is(err, litellmdb.ErrUnknownPersonalOrganization) {
			log.Error("CRITICAL: litellm_db.personal_organization_id names no organization",
				"error", err,
				"action", "Set it to an existing LiteLLM_OrganizationTable.organization_id, or unset it",
			)
			os.Exit(1)
		}
		if cfg.LiteLLMDB.IsRequired {
			log.Error("CRITICAL: Failed to initialize required LiteLLM DB integration",
				"error", err,
				"reason", "LiteLLM DB is configured as required (is_required=true)",
				"action", "Fix database connectivity or set is_required=false",
			)
			os.Exit(1)
		}

		log.Warn("Failed to initialize optional LiteLLM DB, degrading to NoopManager",
			"error", err,
			"impact", "Budget checks, rate limits, and token auth validation will be disabled",
		)
		return litellmdb.NewNoopManager()
	}
	log.Info("LiteLLM DB integration initialized successfully")
	return manager
}

// initializeKafkaLog sets up the Kafka spend-log publisher (internal/kafkalog),
// an independent analytics write-path alongside (not instead of) LiteLLM
// Postgres. There is no "is_required" flag here: broker unavailability never
// blocks startup or request processing on its own — it only keeps
// kafkalog.Manager.IsHealthy() false until connectivity is established (see
// auto_ai_router_kafka_spend_log_tz.md section 6). The one exception is
// Kafka-only mode (litellm_db.disable_spend_logs_write=true): there, Kafka is
// the *only* spend-log write-path, so degrading to NoopManager would silently
// drop every spend event with no write-path left at all — that case is fatal.
func initializeKafkaLog(cfg *config.Config, log *slog.Logger, litellmDBManager litellmdb.Manager) kafkalog.Manager {
	if !cfg.Kafka.Enabled {
		log.Info("Kafka spend-log publishing disabled - using NoopManager")
		return kafkalog.NewNoopManager()
	}

	log.Info("Initializing Kafka spend-log publisher...", "brokers", cfg.Kafka.Brokers, "topic", cfg.Kafka.Topic)

	kafkaCfg := &kafkalog.Config{
		Brokers:             cfg.Kafka.Brokers,
		Topic:               cfg.Kafka.Topic,
		ClientID:            cfg.Kafka.ClientID,
		LogQueueSize:        cfg.Kafka.LogQueueSize,
		LogBatchSize:        cfg.Kafka.LogBatchSize,
		LogFlushInterval:    cfg.Kafka.LogFlushInterval,
		LogQueueFullTimeout: &cfg.Kafka.LogQueueFullTimeout,
		LogWorkers:          cfg.Kafka.LogWorkers,
		TLSEnabled:          cfg.Kafka.TLSEnabled,
		SASLMechanism:       cfg.Kafka.SASLMechanism,
		SASLUsername:        cfg.Kafka.SASLUsername,
		SASLPassword:        cfg.Kafka.SASLPassword,
		TLSCACert:           cfg.Kafka.TLSCACert,
		Logger:              log,
		// Flags a batch's underlying LiteLLM_SpendLogs rows for later re-send
		// when the batch is dropped from the in-memory DLQ after a sustained
		// Kafka outage (see kafkalog.Config.FallbackNotifier doc comment).
		FallbackNotifier: litellmDBManager.MarkSpendLogKafkaFallback,
	}

	manager, err := kafkalog.New(kafkaCfg)
	if err != nil {
		if cfg.LiteLLMDB.DisableSpendLogsWrite {
			log.Error("CRITICAL: Failed to initialize Kafka spend-log publisher in Kafka-only mode",
				"error", err,
				"reason", "litellm_db.disable_spend_logs_write=true leaves Kafka as the only spend-log write-path",
				"action", "Fix Kafka connectivity/credentials or re-enable litellm_db spend log writes",
			)
			os.Exit(1)
		}

		log.Warn("Failed to initialize Kafka spend-log publisher, degrading to NoopManager",
			"error", err,
			"impact", "Spend events will not be published to Kafka/ClickHouse; Postgres logging is unaffected",
		)
		return kafkalog.NewNoopManager()
	}
	log.Info("Kafka spend-log publisher initialized successfully")
	return manager
}

// initializeRawBodyLog sets up the separate, independently-toggleable
// Kafka write-path that publishes raw request/response bodies for *failed*
// requests only (internal/kafkalog.RawBodyManager). Unlike the spend-log
// path, there is no "Kafka-only mode" fallback to worry about: this data has
// no Postgres counterpart at all, so a broker unavailable at startup just
// keeps IsHealthy() false, same as the spend-log path's default (non-fatal)
// case -- it never blocks startup or degrades to something worse than "not
// publishing this optional debugging stream".
func initializeRawBodyLog(cfg *config.Config, log *slog.Logger) kafkalog.RawBodyManager {
	if !cfg.Kafka.Enabled || !cfg.Kafka.RawBodies.Enabled {
		log.Info("Kafka raw-body publishing disabled - using NoopRawBodyManager")
		return kafkalog.NewNoopRawBodyManager()
	}

	log.Info("Initializing Kafka raw-body publisher...", "brokers", cfg.Kafka.Brokers, "topic", cfg.Kafka.RawBodies.Topic)

	rawBodyCfg := &kafkalog.Config{
		// Reuses the spend-log Kafka config's brokers/TLS/SASL/queue tuning --
		// same cluster, just a different topic with its own retention. Only
		// Topic (and, by extension, ClientID staying the router-wide default)
		// differs from initializeKafkaLog's kafkaCfg. Config.Validate() already
		// guarantees RawBodies.Topic is non-empty and != Kafka.Topic whenever
		// RawBodies.Enabled is true, so no fallback is needed here.
		Brokers:             cfg.Kafka.Brokers,
		Topic:               cfg.Kafka.RawBodies.Topic,
		ClientID:            cfg.Kafka.ClientID,
		LogQueueSize:        cfg.Kafka.LogQueueSize,
		LogBatchSize:        cfg.Kafka.LogBatchSize,
		LogFlushInterval:    cfg.Kafka.LogFlushInterval,
		LogQueueFullTimeout: &cfg.Kafka.LogQueueFullTimeout,
		LogWorkers:          cfg.Kafka.LogWorkers,
		TLSEnabled:          cfg.Kafka.TLSEnabled,
		SASLMechanism:       cfg.Kafka.SASLMechanism,
		SASLUsername:        cfg.Kafka.SASLUsername,
		SASLPassword:        cfg.Kafka.SASLPassword,
		TLSCACert:           cfg.Kafka.TLSCACert,
		Logger:              log,
		// No FallbackNotifier: there's no Postgres row for this event to flag.
	}

	manager, err := kafkalog.NewRawBody(rawBodyCfg)
	if err != nil {
		log.Warn("Failed to initialize Kafka raw-body publisher, degrading to NoopRawBodyManager",
			"error", err,
			"impact", "Raw request/response bodies for failed requests will not be published; spend logging is unaffected",
		)
		return kafkalog.NewNoopRawBodyManager()
	}
	log.Info("Kafka raw-body publisher initialized successfully")
	return manager
}

// initializeRouterResponseLog sets up the separate, independently-toggleable
// Kafka write-path that publishes what the router ANSWERED to the client
// (internal/kafkalog.RouterResponseManager).
//
// Like the raw-body path it has no Postgres counterpart, so a broker
// unavailable at startup just keeps IsHealthy() false -- it never blocks
// startup and never degrades into anything worse than "not publishing this
// optional stream".
func initializeRouterResponseLog(cfg *config.Config, log *slog.Logger) kafkalog.RouterResponseManager {
	if !cfg.Kafka.Enabled || !cfg.Kafka.RouterResponses.Enabled {
		log.Info("Kafka router-response publishing disabled - using NoopRouterResponseManager")
		return kafkalog.NewNoopRouterResponseManager()
	}

	log.Info("Initializing Kafka router-response publisher...", "brokers", cfg.Kafka.Brokers, "topic", cfg.Kafka.RouterResponses.Topic)

	// Same brokers/TLS/SASL/queue tuning as the spend-log path -- same
	// cluster, a different topic with its own retention. Only Topic differs.
	responseCfg := &kafkalog.Config{
		Brokers:             cfg.Kafka.Brokers,
		Topic:               cfg.Kafka.RouterResponses.Topic,
		ClientID:            cfg.Kafka.ClientID,
		LogQueueSize:        cfg.Kafka.LogQueueSize,
		LogBatchSize:        cfg.Kafka.LogBatchSize,
		LogFlushInterval:    cfg.Kafka.LogFlushInterval,
		LogQueueFullTimeout: &cfg.Kafka.LogQueueFullTimeout,
		LogWorkers:          cfg.Kafka.LogWorkers,
		TLSEnabled:          cfg.Kafka.TLSEnabled,
		SASLMechanism:       cfg.Kafka.SASLMechanism,
		SASLUsername:        cfg.Kafka.SASLUsername,
		SASLPassword:        cfg.Kafka.SASLPassword,
		TLSCACert:           cfg.Kafka.TLSCACert,
		Logger:              log,
		// No FallbackNotifier: there's no Postgres row for this event to flag.
	}

	manager, err := kafkalog.NewRouterResponse(responseCfg)
	if err != nil {
		log.Warn("Failed to initialize Kafka router-response publisher, degrading to NoopRouterResponseManager",
			"error", err,
			"impact", "Router response bodies will not be published; spend logging is unaffected",
		)
		return kafkalog.NewNoopRouterResponseManager()
	}
	log.Info("Kafka router-response publisher initialized successfully")
	return manager
}

// loadAndUpdateModelPrices loads model prices and updates the registry
func loadAndUpdateModelPrices(
	link string,
	registry *models.ModelPriceRegistry,
	log *slog.Logger,
	context string, // "startup" or "update" for logging
) error {
	count, err := registry.LoadPriceDocument(link)
	if err != nil {
		logMessage := "Failed to load model prices"
		if context != "" {
			logMessage += " during " + context
		}
		log.Warn(logMessage, "error", err)
		return err
	}
	if context == "startup" {
		log.Info("Model prices loaded on startup", "count", count, "link", link)
	} else {
		log.Debug("Model prices updated", "count", count)
	}
	return nil
}

// startPriceSyncLoop starts a background goroutine that periodically syncs model prices
func startPriceSyncLoop(
	bgCtx context.Context,
	modelPricesLink string,
	syncInterval time.Duration,
	registry *models.ModelPriceRegistry,
	log *slog.Logger,
	wg *sync.WaitGroup,
) {
	if modelPricesLink == "" {
		return
	}
	if syncInterval <= 0 {
		syncInterval = config.DefaultModelPricesSyncInterval
	}

	wg.Add(1)
	go func() {
		defer wg.Done()

		// Load prices immediately on startup
		_ = loadAndUpdateModelPrices(modelPricesLink, registry, log, "startup")

		// Periodic update loop (every server.model_prices_sync_interval)
		ticker := time.NewTicker(syncInterval)
		defer ticker.Stop()

		for {
			select {
			case <-bgCtx.Done():
				log.Debug("Model prices sync loop stopped")
				return
			case <-ticker.C:
				_ = loadAndUpdateModelPrices(modelPricesLink, registry, log, "update")
			}
		}
	}()

	log.Debug("Model price sync loop started", "interval", syncInterval.String(), "link", modelPricesLink)
}

func startMetricsUpdater(
	bgCtx context.Context,
	cfg *config.Config,
	log *slog.Logger,
	bal *balancer.RoundRobin,
	rateLimiter *ratelimit.RPMLimiter,
	metrics *monitoring.Metrics,
	wg *sync.WaitGroup,
	updateMutex *sync.Mutex,
) {
	if !cfg.MetricsCollectionEnabled() {
		return
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(10 * time.Second)
		defer ticker.Stop()

		for {
			select {
			case <-bgCtx.Done():
				return
			case <-ticker.C:
				updateMutex.Lock()
				updateMetrics(bal, rateLimiter, metrics)
				updateMutex.Unlock()
			}
		}
	}()

	log.Info("Metrics updater started (updates every 10 seconds)")
}

// startKafkaMetricsUpdater periodically publishes internal/kafkalog producer
// statistics (queue/DLQ counters, broker health) as Prometheus metrics.
// Without this, kafkalog.Manager.Stats()/IsHealthy() are only reachable from
// tests — this is what makes them observable in production.
func startKafkaMetricsUpdater(
	bgCtx context.Context,
	cfg *config.Config,
	log *slog.Logger,
	kafkaLogManager kafkalog.Manager,
	metrics *monitoring.Metrics,
	wg *sync.WaitGroup,
) {
	if !cfg.MetricsCollectionEnabled() {
		return
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(10 * time.Second)
		defer ticker.Stop()

		for {
			select {
			case <-bgCtx.Done():
				return
			case <-ticker.C:
				stats := kafkaLogManager.Stats()
				metrics.UpdateKafkaSpendLoggerStats(stats.Queued, stats.Produced, stats.Dropped, stats.Errors, stats.DLQSize, stats.Healthy)
			}
		}
	}()

	log.Info("Kafka spend logger metrics updater started (updates every 10 seconds)")
}

// startRouterResponseLogMetricsUpdater mirrors startRawBodyLogMetricsUpdater
// for the router-response write-path.
func startRouterResponseLogMetricsUpdater(
	bgCtx context.Context,
	cfg *config.Config,
	log *slog.Logger,
	routerResponseLogManager kafkalog.RouterResponseManager,
	metrics *monitoring.Metrics,
	wg *sync.WaitGroup,
) {
	if !cfg.MetricsCollectionEnabled() {
		return
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(10 * time.Second)
		defer ticker.Stop()

		for {
			select {
			case <-bgCtx.Done():
				return
			case <-ticker.C:
				stats := routerResponseLogManager.Stats()
				metrics.UpdateKafkaRouterResponseLoggerStats(stats.Queued, stats.Produced, stats.Dropped, stats.Errors, stats.DLQSize, stats.Healthy)
			}
		}
	}()

	log.Info("Kafka router-response logger metrics updater started (updates every 10 seconds)")
}

// startRawBodyLogMetricsUpdater mirrors startKafkaMetricsUpdater for the
// separate raw-body write-path.
func startRawBodyLogMetricsUpdater(
	bgCtx context.Context,
	cfg *config.Config,
	log *slog.Logger,
	rawBodyLogManager kafkalog.RawBodyManager,
	metrics *monitoring.Metrics,
	wg *sync.WaitGroup,
) {
	if !cfg.MetricsCollectionEnabled() {
		return
	}

	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(10 * time.Second)
		defer ticker.Stop()

		for {
			select {
			case <-bgCtx.Done():
				return
			case <-ticker.C:
				stats := rawBodyLogManager.Stats()
				metrics.UpdateKafkaRawBodyLoggerStats(stats.Queued, stats.Produced, stats.Dropped, stats.Errors, stats.DLQSize, stats.Healthy)
			}
		}
	}()

	log.Info("Kafka raw-body logger metrics updater started (updates every 10 seconds)")
}

func updateMetrics(
	bal *balancer.RoundRobin,
	rateLimiter *ratelimit.RPMLimiter,
	metrics *monitoring.Metrics,
) {
	credentials := bal.GetCredentialsSnapshot()

	credNames := make([]string, 0, len(credentials))
	for _, cred := range credentials {
		if !bal.IsProxyCredential(cred.Name) {
			credNames = append(credNames, cred.Name)
		}
	}

	modelPairs := rateLimiter.GetAllModelPairs()
	filteredPairs := make([]ratelimit.ModelPair, 0, len(modelPairs))
	for _, p := range modelPairs {
		if !bal.IsProxyCredential(p.Credential) {
			filteredPairs = append(filteredPairs, p)
		}
	}

	credStats, modelStats := rateLimiter.BatchCurrentStats(context.Background(), credNames, filteredPairs)

	for _, name := range credNames {
		cs := credStats[name]
		metrics.UpdateCredentialRPM(name, cs.RPM)
		metrics.UpdateCredentialTPM(name, cs.TPM)
		metrics.UpdateCredentialBanStatus(name, bal.HasAnyBan(name))
	}

	for _, p := range filteredPairs {
		ms := modelStats[p.Credential+":"+p.Model]
		metrics.UpdateModelRPM(p.Credential, p.Model, ms.RPM)
		metrics.UpdateModelTPM(p.Credential, p.Model, ms.TPM)
	}
}

func startProxyStatsUpdater(
	bgCtx context.Context,
	log *slog.Logger,
	bal *balancer.RoundRobin,
	rateLimiter *ratelimit.RPMLimiter,
	modelManager *models.Manager,
	wg *sync.WaitGroup,
	updateMutex *sync.Mutex,
) {
	// syncFromHealth folds the per-credential /health stats sync (limits, current usage,
	// per-model weight/priority, scopes, model set) into the single proxy poller below,
	// off the same /health response GetRemoteModelsWithError cached — so each upstream is
	// polled once per cycle. Replaces the removed second poller (proxy.UpdateAllFromRemoteHealth).
	syncFromHealth := func(cred *config.CredentialConfig) bool {
		health := modelManager.CachedRemoteHealth(cred.Name)
		if health == nil {
			return false
		}
		proxy.UpdateStatsFromHealth(health, cred, rateLimiter, log, modelManager)
		return true
	}

	// Block startup on the first poll so credential limits/scopes/model sets are populated
	// before the HTTP server starts serving (synchronous by design).
	modelupdate.UpdateAllProxyCredentials(bgCtx, bal, rateLimiter, log, modelManager, updateMutex, syncFromHealth)

	wg.Add(1)
	go func() {
		defer wg.Done()

		ticker := time.NewTicker(30 * time.Second)
		defer ticker.Stop()

		for {
			select {
			case <-bgCtx.Done():
				return
			case <-ticker.C:
				modelupdate.UpdateAllProxyCredentials(bgCtx, bal, rateLimiter, log, modelManager, updateMutex, syncFromHealth)
				// Unrelated to the call above beyond sharing this tick: piggybacked
				// here rather than a dedicated ticker since a proxy/AIR credential's
				// health-learned priority (updated just above) is exactly what makes
				// r.swrr's SWRR-cycle-per-(priority,membership) keys churn over time — see
				// PruneStaleSWRRState's doc comment for why this map is otherwise unbounded.
				bal.PruneStaleSWRRState(10 * time.Minute)
			}
		}
	}()

	log.Info("Proxy stats updater started (updates every 30 seconds)")
}

func startDBHealthMonitor(
	bgCtx context.Context,
	log *slog.Logger,
	dbManager litellmdb.Manager,
	healthChecker *health.DBHealthChecker,
	wg *sync.WaitGroup,
) {
	monitorCfg := &health.MonitorConfig{
		CheckInterval:    30 * time.Second,
		FailureThreshold: 3,
		Logger:           log,
	}

	monitor := health.NewMonitor(monitorCfg, healthChecker, dbManager)

	wg.Add(1)
	go func() {
		defer wg.Done()
		monitor.Start(bgCtx)
	}()

	log.Info("LiteLLM DB health monitor started (checks every 30 seconds)")
}

func startResponseStoreCleanup(
	bgCtx context.Context,
	log *slog.Logger,
	store responsestore.Store,
	wg *sync.WaitGroup,
) {
	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(1 * time.Hour)
		defer ticker.Stop()
		for {
			select {
			case <-bgCtx.Done():
				return
			case <-ticker.C:
				if err := store.CleanupExpired(bgCtx); err != nil {
					log.Warn("Response store cleanup error", "error", err)
				} else {
					log.Debug("Response store cleanup completed")
				}
			}
		}
	}()
	log.Info("Response store cleanup worker started (runs every 1 hour)")
}

// credentialProviderTypes returns the unique credential types from the
// static config; the ban reader merges them with the worker's providers set.
func credentialProviderTypes(cfg *config.Config) []string {
	seen := map[string]bool{}
	var out []string
	for _, cred := range cfg.Credentials {
		t := string(cred.Type)
		if t != "" && !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	return out
}
