package litellmdb

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"strings"

	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/auth"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/connection"
	modeltable "github.com/mixaill76/auto_ai_router/internal/litellmdb/model_table"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/spendlog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/vaultsecret"
	imodels "github.com/mixaill76/auto_ai_router/internal/models"
)

// Manager is the main interface for the litellmdb module
type Manager interface {
	FetchMasterKey(ctx context.Context, defaultKey string) error

	// Auth - synchronous authentication
	ValidateToken(ctx context.Context, rawToken string) (*models.TokenInfo, error)
	ValidateTokenForModel(ctx context.Context, rawToken, model string) (*models.TokenInfo, error)

	// Logging - asynchronous logging
	LogSpend(entry *models.SpendLogEntry) error

	// MarkSpendLogKafkaFallback flags an existing LiteLLM_SpendLogs row's
	// metadata (metadata.kafka_fallback=true, metadata.kafka_fallback_reason)
	// so it can be found later (e.g. by a DBA script querying
	// metadata->>'kafka_fallback') and re-published to Kafka. AIR intentionally
	// does not run its own resend job for this - flagging is as far as it goes.
	// Used for failures kafkalog can't flag synchronously at insert time (e.g. a
	// DLQ batch dropped after a sustained Kafka outage). Best-effort: callers
	// only log a non-nil error, never treat it as fatal.
	MarkSpendLogKafkaFallback(ctx context.Context, requestID, reason string) error

	// Model table - fetch credentials/models/prices/model group aliases (alias -> target)
	// from LiteLLM DB for AIR
	FetchModelsForAIR(ctx context.Context, signingKey string) ([]config.CredentialConfig, []config.ModelRPMConfig, map[string]*imodels.ModelPrice, map[string]string, error)

	// Status
	IsEnabled() bool
	IsHealthy() bool

	// Stats
	AuthCacheStats() models.AuthCacheStats
	SpendLoggerStats() models.SpendLoggerStats
	ConnectionStats() *pgxpool.Stat

	// Pool access (for login queries)
	GetPool() *pgxpool.Pool

	// Lifecycle
	Shutdown(ctx context.Context) error
}

// SpendCommitResult is the result of an acknowledged accounting transaction.
type SpendCommitResult = spendlog.CommitResult

// SpendCommitter is implemented by managers that can acknowledge a spend
// entry synchronously. Callers that require durable accounting can opt in
// without expanding the base Manager interface used by read-only components.
type SpendCommitter interface {
	CommitSpend(context.Context, *models.SpendLogEntry) (SpendCommitResult, error)
}

// ==================== NoopManager ====================

// NoopManager is a no-op implementation when module is disabled
type NoopManager struct{}

// NewNoopManager creates a new no-op manager
func NewNoopManager() *NoopManager {
	return &NoopManager{}
}

// FetchMasterKey validates a token
func (n *NoopManager) FetchMasterKey(_ context.Context, _ string) error {
	return nil
}

func (n *NoopManager) FetchModelsForAIR(_ context.Context, _ string) ([]config.CredentialConfig, []config.ModelRPMConfig, map[string]*imodels.ModelPrice, map[string]string, error) {
	return nil, nil, nil, nil, nil
}

func (n *NoopManager) ValidateToken(_ context.Context, _ string) (*models.TokenInfo, error) {
	return nil, models.ErrModuleDisabled
}

func (n *NoopManager) ValidateTokenForModel(_ context.Context, _, _ string) (*models.TokenInfo, error) {
	return nil, models.ErrModuleDisabled
}

func (n *NoopManager) LogSpend(_ *models.SpendLogEntry) error {
	// no-op
	return nil
}

// CommitSpend is a no-op when the LiteLLM database module is disabled.
func (n *NoopManager) CommitSpend(_ context.Context, _ *models.SpendLogEntry) (SpendCommitResult, error) {
	return SpendCommitResult{}, nil
}

// SpendLoggingEnabled reports whether PostgreSQL spend writes are active.
func (n *NoopManager) SpendLoggingEnabled() bool {
	return false
}

func (n *NoopManager) MarkSpendLogKafkaFallback(_ context.Context, _, _ string) error {
	// no-op
	return nil
}

func (n *NoopManager) IsEnabled() bool {
	return false
}

func (n *NoopManager) IsHealthy() bool {
	return false
}

func (n *NoopManager) AuthCacheStats() models.AuthCacheStats {
	return models.AuthCacheStats{}
}

func (n *NoopManager) SpendLoggerStats() models.SpendLoggerStats {
	return models.SpendLoggerStats{}
}

func (n *NoopManager) ConnectionStats() *pgxpool.Stat {
	return nil
}

func (n *NoopManager) GetPool() *pgxpool.Pool {
	return nil
}

func (n *NoopManager) Shutdown(_ context.Context) error {
	return nil
}

// ==================== DefaultManager ====================

// DefaultManager is the real implementation of Manager
type DefaultManager struct {
	pool        *connection.ConnectionPool
	auth        *auth.Authenticator
	spendLogger *spendlog.Logger
	modelTable  *modeltable.ProxyModelTable
	config      *models.Config
	logger      *slog.Logger
	// vault resolves a credential's "vault:<path>[:<field>]" api_key/credentials_json straight from
	// Vault, for a credential with no infra declaration of its own (see vaultsecret). Nil when
	// config.VaultRole is empty: such a reference then stays unresolved (logged by
	// resolveCredentialSecrets, not fatal to the sync cycle).
	vault *vaultsecret.Resolver
}

// New creates a new Manager instance
// Returns error if database connection fails
func New(cfg *models.Config) (Manager, error) {
	cfg.ApplyDefaults()

	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	// Create connection pool
	pool, err := connection.NewConnectionPool(cfg)
	if err != nil {
		return nil, err
	}

	// Ensure pool is cleaned up if any subsequent initialization fails
	defer func() {
		if err != nil && pool != nil {
			pool.Close()
		}
	}()

	// Create auth cache
	cache, err := auth.NewCache(cfg.AuthCacheSize, cfg.AuthCacheTTL)
	if err != nil {
		return nil, err
	}

	// Create authenticator
	authenticator := auth.NewAuthenticator(pool, cache, cfg.Logger).WithCostMargin(cfg.EnableCostMargin)
	var logger *spendlog.Logger
	if !cfg.DisableSpendLogging {
		logger = spendlog.NewLogger(pool, cfg)
		logger.Start()
	}

	vault, err := vaultsecret.New(cfg.VaultAddr, cfg.VaultRole, cfg.VaultMount, cfg.VaultCacheTTL, cfg.Logger)
	if err != nil {
		return nil, fmt.Errorf("vault resolver: %w", err)
	}

	m := &DefaultManager{
		pool:        pool,
		auth:        authenticator,
		spendLogger: logger,
		modelTable:  modeltable.NewProxyModelTable(pool, cfg.Logger),
		config:      cfg,
		logger:      cfg.Logger,
		vault:       vault,
	}

	// Clear error so defer doesn't close pool
	err = nil

	cfg.Logger.Info("LiteLLM DB Manager initialized",
		"database", maskDatabaseURL(cfg.DatabaseURL),
		"max_conns", cfg.MaxConns,
		"auth_cache_size", cfg.AuthCacheSize,
		"log_queue_size", cfg.LogQueueSize,
	)

	return m, err
}

// FetchMasterKey validates a token
func (m *DefaultManager) FetchMasterKey(ctx context.Context, defaultKey string) error {
	return m.auth.FetchMasterKey(ctx, defaultKey)
}

// FetchModelsForAIR loads credentials, model RPM configs, prices and model group aliases from LiteLLM DB
func (m *DefaultManager) FetchModelsForAIR(ctx context.Context, signingKey string) ([]config.CredentialConfig, []config.ModelRPMConfig, map[string]*imodels.ModelPrice, map[string]string, error) {
	creds, modelCfgs, prices, aliases, err := m.modelTable.FetchModelsForAIR(ctx, signingKey)
	if err != nil {
		return creds, modelCfgs, prices, aliases, err
	}
	m.resolveCredentialSecrets(ctx, creds)
	return creds, modelCfgs, prices, aliases, nil
}

// resolveCredentialSecrets resolves each DB credential's "os.environ/<VAR>" or "vault:<path>" api_key
// and credentials_json in place -- model_table's own conversion never does (it "performs no I/O so
// the whole conversion can be exercised against exported data"), so this is the one place in the DB
// path that may actually reach Vault or the environment. A credential whose reference fails to
// resolve is logged and left as the literal reference: it then behaves exactly as it already did
// before this existed (a visibly wrong key, not a panic or a dropped credential) -- the static
// (YAML) credential of the same name, if any, still wins the balancer's name clash regardless.
func (m *DefaultManager) resolveCredentialSecrets(ctx context.Context, creds []config.CredentialConfig) {
	for i := range creds {
		if resolved, ok := m.resolveSecretString(ctx, creds[i].Name, "api_key", creds[i].APIKey); ok {
			creds[i].APIKey = resolved
		}
		if resolved, ok := m.resolveSecretString(ctx, creds[i].Name, "credentials_json", creds[i].CredentialsJSON); ok {
			creds[i].CredentialsJSON = resolved
		}
	}
}

const envPrefix = "os.environ/"

func (m *DefaultManager) resolveSecretString(ctx context.Context, credentialName, field, value string) (string, bool) {
	switch {
	case value == "":
		return "", false
	case strings.HasPrefix(value, envPrefix):
		envVar := strings.TrimPrefix(value, envPrefix)
		if envValue := os.Getenv(envVar); envValue != "" {
			return envValue, true
		}
		m.logger.Warn("DB credential env reference unresolved; leaving it as is",
			"credential", credentialName, "field", field, "env_var", envVar)
		return "", false
	case vaultsecret.HasRef(value):
		resolved, err := m.vault.Resolve(ctx, value)
		if err != nil {
			m.logger.Warn("DB credential vault reference unresolved; leaving it as is",
				"credential", credentialName, "field", field, "error", err)
			return "", false
		}
		return resolved, true
	default:
		return "", false
	}
}

// ValidateToken validates a token
func (m *DefaultManager) ValidateToken(ctx context.Context, rawToken string) (*models.TokenInfo, error) {
	return m.auth.ValidateToken(ctx, rawToken)
}

// ValidateTokenForModel validates a token with model access check
func (m *DefaultManager) ValidateTokenForModel(ctx context.Context, rawToken, model string) (*models.TokenInfo, error) {
	return m.auth.ValidateTokenForModel(ctx, rawToken, model)
}

// LogSpend adds an entry to the logging queue
func (m *DefaultManager) LogSpend(entry *models.SpendLogEntry) error {
	if m.config.DisableSpendLogsWrite || m.spendLogger == nil {
		return nil
	}
	return m.spendLogger.Log(entry)
}

// CommitSpend writes one spend entry synchronously. The spend logger provides
// request-ID idempotency and retains the entry for asynchronous replay when a
// database attempt fails.
func (m *DefaultManager) CommitSpend(ctx context.Context, entry *models.SpendLogEntry) (SpendCommitResult, error) {
	if m.config.DisableSpendLogsWrite || m.spendLogger == nil {
		return SpendCommitResult{}, nil
	}
	return m.spendLogger.CommitSpend(ctx, entry)
}

// SpendLoggingEnabled reports whether PostgreSQL spend writes are active.
func (m *DefaultManager) SpendLoggingEnabled() bool {
	return !m.config.DisableSpendLogsWrite && m.spendLogger != nil
}

// MarkSpendLogKafkaFallback flags an existing spend log row's metadata so it
// can be found and re-published to Kafka later (by external/DBA tooling, not
// by AIR itself). request_id is the table's primary key, so this is a single
// targeted update — it's a no-op (rows affected = 0, no error) if the row
// doesn't exist, which can happen if litellm_db writes are disabled for this
// request.
func (m *DefaultManager) MarkSpendLogKafkaFallback(ctx context.Context, requestID, reason string) error {
	const query = `
		UPDATE "LiteLLM_SpendLogs"
		SET metadata = COALESCE(metadata, '{}'::jsonb)
			|| jsonb_build_object('kafka_fallback', true, 'kafka_fallback_reason', $2::text)
		WHERE request_id = $1
	`
	_, err := m.pool.Pool().Exec(ctx, query, requestID, reason)
	return err
}

// IsEnabled returns true (module is enabled)
func (m *DefaultManager) IsEnabled() bool {
	return true
}

// IsHealthy returns database connection health status
func (m *DefaultManager) IsHealthy() bool {
	return m.pool.IsHealthy()
}

// AuthCacheStats returns auth cache statistics
func (m *DefaultManager) AuthCacheStats() models.AuthCacheStats {
	return m.auth.CacheStats()
}

// SpendLoggerStats returns spend logger statistics
func (m *DefaultManager) SpendLoggerStats() models.SpendLoggerStats {
	if m.spendLogger == nil {
		return models.SpendLoggerStats{}
	}
	return m.spendLogger.Stats()
}

// ConnectionStats returns connection pool statistics
func (m *DefaultManager) ConnectionStats() *pgxpool.Stat {
	return m.pool.Stats()
}

// GetPool returns the underlying pgxpool.Pool for direct queries.
func (m *DefaultManager) GetPool() *pgxpool.Pool {
	return m.pool.Pool()
}

// Shutdown stops all components
func (m *DefaultManager) Shutdown(ctx context.Context) error {
	m.logger.Info("Shutting down LiteLLM DB Manager...")

	// First stop spend logger (to write all pending logs)
	if m.spendLogger != nil {
		if err := m.spendLogger.Shutdown(ctx); err != nil {
			m.logger.Error("SpendLogger shutdown error", "error", err)
		}
	}

	// Close connection pool
	m.pool.Close()

	m.logger.Info("LiteLLM DB Manager shutdown complete")
	return nil
}

// ==================== Compile-time interface check ====================

var _ Manager = (*DefaultManager)(nil)
var _ Manager = (*NoopManager)(nil)
var _ SpendCommitter = (*DefaultManager)(nil)
var _ SpendCommitter = (*NoopManager)(nil)
