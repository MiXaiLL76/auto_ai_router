// Package modeltable reads model deployments from the LiteLLM database.
package modeltable

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/connection"
	cryptoutils "github.com/mixaill76/auto_ai_router/internal/litellmdb/crypto_utils"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/secretref"
	"github.com/mixaill76/auto_ai_router/internal/scope"

	manager "github.com/mixaill76/auto_ai_router/internal/models"
)

// ProxyModelTable
// Synchronous (blocking) - token validation must complete before request processing
type ProxyModelTable struct {
	pool   *connection.ConnectionPool
	logger *slog.Logger
}

// NewProxyModelTable creates a new authenticator
func NewProxyModelTable(pool *connection.ConnectionPool, logger *slog.Logger) *ProxyModelTable {
	return &ProxyModelTable{
		pool:   pool,
		logger: logger,
	}
}

// acquire returns a pooled connection that the caller must Release. An unhealthy pool
// and a failed acquire are both reported as ErrConnectionFailed.
func (a *ProxyModelTable) acquire(ctx context.Context) (*pgxpool.Conn, error) {
	if !a.pool.IsHealthy() {
		return nil, models.ErrConnectionFailed
	}
	conn, err := a.pool.Acquire(ctx)
	if err != nil {
		a.logger.Error("Failed to acquire connection", "error", err)
		return nil, models.ErrConnectionFailed
	}
	return conn, nil
}

func (a *ProxyModelTable) FetchModels(ctx context.Context, tx pgx.Tx) ([]queries.ModelTable, error) {
	results, err := a.queryModels(ctx, tx, queries.QueryProxyModelTableWithBlocked, true)
	if isUndefinedColumn(err) {
		// Schemas from before LiteLLM added the blocked column.
		a.logger.Debug("LiteLLM_ProxyModelTable has no blocked column, reading without it")
		results, err = a.queryModels(ctx, tx, queries.QueryProxyModelTable, false)
	}
	if err != nil {
		return nil, err
	}

	a.logger.Info("Models loaded from DB", "count", len(results))
	return results, nil
}

func (a *ProxyModelTable) queryModels(ctx context.Context, tx pgx.Tx, query string, withBlocked bool) ([]queries.ModelTable, error) {
	rows, err := tx.Query(ctx, query)
	if err != nil {
		if !isUndefinedColumn(err) {
			a.logger.Error("Failed to execute QueryProxyModelTable", "error", err)
		}
		return nil, err
	}
	defer rows.Close()

	var results []queries.ModelTable

	for rows.Next() {
		var m queries.ModelTable
		var blocked *bool
		targets := []any{&m.ModelID, &m.ModelName, &m.LlmParams, &m.ModelInfo}
		if withBlocked {
			targets = append(targets, &blocked)
		}
		if err := rows.Scan(targets...); err != nil {
			a.logger.Error("Failed to scan row", "error", err)
			continue
		}
		m.Blocked = blocked != nil && *blocked
		results = append(results, m)
	}

	if err = rows.Err(); err != nil {
		if !isUndefinedColumn(err) {
			a.logger.Error("Failed to read QueryProxyModelTable rows", "error", err)
		}
		return nil, err
	}
	return results, nil
}

// isUndefinedColumn reports whether err is PostgreSQL's undefined_column (42703).
func isUndefinedColumn(err error) bool {
	var pgErr *pgconn.PgError
	return errors.As(err, &pgErr) && pgErr.Code == "42703"
}

// FetchRouterSettings loads model_group_alias and fallbacks from
// LiteLLM_Config.router_settings. A database without that row yields empty settings, and
// parts of the row with an unexpected structure are logged and ignored.
func (a *ProxyModelTable) FetchRouterSettings(ctx context.Context, tx pgx.Tx) (queries.RouterSettings, error) {
	var raw []byte
	rows, err := tx.Query(ctx, queries.QueryRouterSettings)
	if err != nil {
		a.logger.Error("Failed to execute QueryRouterSettings", "error", err)
		return queries.RouterSettings{}, err
	}
	defer rows.Close()
	if rows.Next() {
		if err := rows.Scan(&raw); err != nil {
			a.logger.Error("Failed to scan router_settings", "error", err)
			return queries.RouterSettings{}, err
		}
	}
	if err := rows.Err(); err != nil {
		return queries.RouterSettings{}, err
	}

	// Parsing is best-effort: whatever has an unexpected shape is dropped and reported,
	// the rest is still used. A row AIR does not understand must not stop the sync.
	settings, err := queries.ParseRouterSettings(raw)
	if err != nil {
		a.logger.Warn("router_settings has unexpected structure, ignoring the unusable parts", "error", err)
	}
	return settings, nil
}

func (a *ProxyModelTable) FetchCredentials(ctx context.Context, tx pgx.Tx) ([]queries.CredentialTable, error) {
	rows, err := tx.Query(ctx, queries.QueryCredentialsTable)
	if err != nil {
		a.logger.Error("Failed to execute QueryCredentialsTable", "error", err)
		return nil, err
	}
	defer rows.Close()

	var results []queries.CredentialTable

	for rows.Next() {
		var m queries.CredentialTable
		err := rows.Scan(
			&m.CredentialID,
			&m.CredentialName,
			&m.CredentialParams,
			&m.CredentialInfo,
		)
		if err != nil {
			a.logger.Error("Failed to scan row", "error", err)
			continue
		}
		results = append(results, m)
	}

	if err = rows.Err(); err != nil {
		return nil, err
	}

	a.logger.Info("Credentials loaded from DB", "count", len(results))
	return results, nil
}

// FetchModelsForAIR also returns the router_settings.model_group_alias entries that are
// usable on this fleet (alias -> target model group). They are not turned into models:
// the caller registers them as public model aliases so an alias is resolved to its
// target before routing and shares the target's limits, balancer state and billing.
//
// Credentials, models and router_settings are read inside one READ COMMITTED
// transaction. Reading each on its own connection let a concurrent LiteLLM admin
// write (e.g. an alias update) land between two of the three reads, producing an
// aliases/models snapshot that never existed together in the DB.
func (a *ProxyModelTable) FetchModelsForAIR(ctx context.Context, signingKey string) ([]config.CredentialConfig, []config.ModelRPMConfig, map[string]*manager.ModelPrice, map[string]string, error) {
	conn, err := a.acquire(ctx)
	if err != nil {
		return nil, nil, nil, nil, err
	}
	defer conn.Release()

	tx, err := conn.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.ReadCommitted})
	if err != nil {
		a.logger.Error("Failed to begin transaction", "error", err)
		return nil, nil, nil, nil, err
	}
	defer rollbackTransaction(ctx, tx)

	creds, err := a.FetchCredentials(ctx, tx)
	if err != nil {
		a.logger.Error("Failed to FetchCredentials", "error", err)
		return nil, nil, nil, nil, err
	}
	dbModels, err := a.FetchModels(ctx, tx)
	if err != nil {
		a.logger.Error("Failed to FetchModels", "error", err)
		return nil, nil, nil, nil, err
	}
	// A failed read must fail the whole sync: applying models without their aliases
	// would make every aliased name 404 until the next successful cycle.
	router, err := a.FetchRouterSettings(ctx, tx)
	if err != nil {
		a.logger.Error("Failed to FetchRouterSettings", "error", err)
		return nil, nil, nil, nil, err
	}

	if err := tx.Commit(ctx); err != nil {
		a.logger.Error("Failed to commit transaction", "error", err)
		return nil, nil, nil, nil, err
	}

	airCredentials, airModels, airPrices, airAliases := buildAIRModels(a.logger, creds, dbModels, router, signingKey)
	return airCredentials, airModels, airPrices, airAliases, nil
}

const transactionRollbackTimeout = 250 * time.Millisecond

// rollbackTransaction uses an independent bounded context so the caller's own
// deadline cannot prevent PostgreSQL from cleaning up a failed transaction. pgx
// treats Rollback as a no-op after a successful commit.
func rollbackTransaction(parent context.Context, tx pgx.Tx) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(parent), transactionRollbackTimeout)
	defer cancel()
	_ = tx.Rollback(ctx)
}

// buildAIRModels turns rows read from the LiteLLM database into AIR credentials,
// per-credential model configs, prices and model group aliases. It performs no I/O so the whole
// conversion can be exercised against exported data.
func buildAIRModels(
	logger *slog.Logger,
	creds []queries.CredentialTable,
	dbModels []queries.ModelTable,
	router queries.RouterSettings,
	signingKey string,
) ([]config.CredentialConfig, []config.ModelRPMConfig, map[string]*manager.ModelPrice, map[string]string) {
	// Decrypt named credentials
	for i := range creds {
		if creds[i].CredentialParams == nil {
			continue
		}
		if err := cryptoutils.DecryptCredentialLiteLLMParams(creds[i].CredentialParams, signingKey); err != nil {
			logger.Warn("Failed to decrypt credential params",
				"credential", derefStr(creds[i].CredentialName, "<nil>"),
				"error", err,
			)
		}
	}

	// Decrypt inline model credentials.
	// Note: GenericLiteLLMParams.CustomLLMProvider has the same JSON tag as the embedded
	// CredentialLiteLLMParams.CustomLLMProviderName. Go JSON picks the outer field, so
	// CustomLLMProviderName is always nil after unmarshal and DecryptCredentialLiteLLMParams
	// skips it. We must decrypt the outer CustomLLMProvider separately.
	for i := range dbModels {
		if dbModels[i].LlmParams == nil {
			continue
		}
		if err := cryptoutils.DecryptCredentialLiteLLMParams(&dbModels[i].LlmParams.CredentialLiteLLMParams, signingKey); err != nil {
			logger.Warn("Failed to decrypt model inline credential",
				"model", derefStr(dbModels[i].ModelName, "<nil>"),
				"error", err,
			)
		}
		// Decrypt outer CustomLLMProvider (shadowed by embedded field in JSON unmarshal).
		p := dbModels[i].LlmParams
		if p.CustomLLMProvider != nil && *p.CustomLLMProvider != "" {
			decrypted, err := cryptoutils.DecryptValueHelper(*p.CustomLLMProvider, "custom_llm_provider", signingKey)
			switch {
			case errors.Is(err, cryptoutils.ErrNotCiphertext):
				// The catalog writes this one in plaintext (account-service's projection), and LiteLLM encrypts it:
				// both are valid, and neither is a reason to log.
			case err != nil:
				logger.Warn("Failed to decrypt model custom_llm_provider",
					"model", derefStr(dbModels[i].ModelName, "<nil>"),
					"error", err,
				)
			default:
				p.CustomLLMProvider = &decrypted
			}
		}
		// LiteLLM stores the bound credential name encrypted; the catalog writes it in plaintext, and both bind a
		// deployment to its credential. Only real ciphertext that does not open is worth a word.
		if p.LiteLLMCredentialName != nil && *p.LiteLLMCredentialName != "" {
			decrypted, err := cryptoutils.DecryptValueHelper(*p.LiteLLMCredentialName, "litellm_credential_name", signingKey)
			switch {
			case err == nil:
				p.LiteLLMCredentialName = &decrypted
			case !errors.Is(err, cryptoutils.ErrNotCiphertext):
				logger.Warn("Failed to decrypt model credential name",
					"model", derefStr(dbModels[i].ModelName, "<nil>"),
					"error", err,
				)
			}
		}
	}

	// A named credential whose credential_info carries no provider takes it from the
	// deployments that reference it (LiteLLM keeps custom_llm_provider on the model).
	providerByCredential := make(map[string]string)
	for _, model := range dbModels {
		if model.LlmParams == nil {
			continue
		}
		name := model.LlmParams.EffectiveCredentialName()
		if name == "" {
			continue
		}
		if provider := modelProviderName(model.LlmParams); provider != "" {
			if _, seen := providerByCredential[name]; !seen {
				providerByCredential[name] = provider
			}
		}
	}

	// Build named credential map and list
	credByName := make(map[string]bool)
	credTypeByName := make(map[string]config.ProviderType)
	var airCredentials []config.CredentialConfig

	for _, cred := range creds {
		if cred.CredentialName == nil {
			continue
		}
		cfg, err := convertCredentialTableToConfig(cred)
		if err != nil {
			// The key names a file that is not there (yet) or outside the catalog's directory: leave this credential
			// out of the snapshot and keep serving the others. The row stays in the database, so the next sync picks
			// it up once the file is written.
			logger.Warn("Skipping credential: its key could not be read",
				"credential", derefStr(cred.CredentialName, "<nil>"),
				"error", err,
			)
			continue
		}
		if cfg.Type == "" {
			if provider, ok := providerByCredential[*cred.CredentialName]; ok {
				cfg.Type = mapProviderType(provider)
			}
		}
		if cfg.Type == "" {
			logger.Warn("Skipping credential with unsupported provider",
				"credential", derefStr(cred.CredentialName, "<nil>"),
			)
			continue
		}
		if credByName[*cred.CredentialName] {
			logger.Warn("Duplicate credential name in DB, skipping",
				"credential", *cred.CredentialName,
			)
			continue
		}
		credByName[*cred.CredentialName] = true
		credTypeByName[*cred.CredentialName] = cfg.Type
		airCredentials = append(airCredentials, cfg)
	}

	// Process models → RPM configs, inline credentials, prices
	var airModels []config.ModelRPMConfig
	airPrices := make(map[string]*manager.ModelPrice)

	for _, model := range dbModels {
		if model.ModelName == nil || model.LlmParams == nil {
			continue
		}
		modelName := *model.ModelName

		if model.Blocked {
			logger.Info("Skipping blocked model", "model", modelName, "model_id", derefStr(model.ModelID, ""))
			continue
		}
		if model.Mode() == "rerank" {
			logger.Info("Skipping rerank model: /rerank is not supported", "model", modelName)
			continue
		}

		// Determine which credential this model uses
		var credName string
		if bound := model.LlmParams.EffectiveCredentialName(); bound != "" {
			credName = bound
			if !credByName[credName] {
				logger.Warn("Model references unknown credential",
					"model", modelName,
					"credential", credName,
				)
				continue
			}
		} else if hasInlineEndpoint(model.LlmParams) {
			// Create synthetic credential from model inline params
			syntheticName := fmt.Sprintf("db-model-%s", derefStr(model.ModelID, modelName))
			if !credByName[syntheticName] {
				syntheticCred, err := convertInlineCredToConfig(syntheticName, model.LlmParams)
				if err != nil {
					// Also a Vertex deployment without what an OAuth token needs (requireUsableAuth): it is not a route.
					logger.Warn("Skipping model: its inline credentials are not usable",
						"model", modelName,
						"error", err,
					)
					continue
				}
				if syntheticCred.Type == "" {
					logger.Warn("Skipping model with unsupported inline provider",
						"model", modelName,
					)
					continue
				}
				credByName[syntheticName] = true
				credTypeByName[syntheticName] = syntheticCred.Type
				airCredentials = append(airCredentials, syntheticCred)
			}
			credName = syntheticName
		}

		// Build ModelRPMConfig
		rpmCfg := config.ModelRPMConfig{
			Name:       modelName,
			Credential: credName,
			// A model whose upstream only accepts OpenAI's native Responses API (not
			// Chat Completions) is marked model_info.mode: "responses" by LiteLLM, the
			// same convention already used for "rerank" above. Without this, a
			// responses_only model synced from the DB (the primary "AIR instead of
			// LiteLLM" deployment shape) never gets its Chat->Responses conversion and
			// every request to it 400s -- static config.yaml is the only place the
			// flag could otherwise come from.
			ResponsesOnly:  model.Mode() == "responses",
			SupportsVision: model.SupportsVision(),
		}
		if model.LlmParams.RPM != nil {
			rpmCfg.RPM = *model.LlmParams.RPM

		}
		if rpmCfg.RPM == 0 {
			rpmCfg.RPM = -1
		}
		if model.LlmParams.TPM != nil {
			rpmCfg.TPM = *model.LlmParams.TPM
		}
		if rpmCfg.TPM == 0 {
			rpmCfg.TPM = -1
		}
		// Map real provider model name (e.g. "gemini-2.0-flash" → "vertex_ai/gemini-2.0-flash")
		if model.LlmParams.Model != nil && *model.LlmParams.Model != "" {
			if realName := config.TrimVLLMProviderPrefix(*model.LlmParams.Model); realName != modelName {
				rpmCfg.Model = realName
			}
		}
		// Vertex and Bedrock address a model by its bare id: the converter builds the URL as
		// `{base}/model/<id>/invoke` and `.../publishers/<publisher>/models/<id>:...`, so a LiteLLM-style prefix
		// (`vertex_ai/gemini-3`, `bedrock/<id>`) would end up inside the path and name a model the provider does not
		// have. The provider may be stated on the deployment or only on its credential (`credential_info`): either
		// one names the prefix, and the credential's type is already resolved above.
		//
		// Deliberately not applied to every type. For an OpenAI-wire or Anthropic credential the model id travels in
		// the request body, and infra's own config.yaml uses `openai/…` and `anthropic/…` in it on purpose - they are
		// part of what the gateway upstream is asked for (`ru01/models.ts`: `openai/gpt-5.3-codex` on requesty,
		// `anthropic/claude-opus-5-5` on qlan). Trimming those would send a different model than the same route does
		// from the file. vLLM keeps its own trim above, which is the one LiteLLM's `hosted_vllm/` spelling needs.
		providerType := mapProviderType(modelProviderName(model.LlmParams))
		if providerType == "" {
			providerType = credTypeByName[credName]
		}
		if providerType == config.ProviderTypeVertexAI || providerType == config.ProviderTypeBedrock {
			if realName := config.TrimProviderPrefix(providerType, rpmCfg.Model); realName != rpmCfg.Model {
				rpmCfg.Model = realName
			}
		}
		applyAirModelParams(&rpmCfg, model.LlmParams)
		// Default request params are a vLLM-deployment feature only.
		if credTypeByName[credName] == config.ProviderTypeVLLM {
			rpmCfg.DefaultParams = model.LlmParams.DefaultRequestParams()
		}
		airModels = append(airModels, rpmCfg)

		// Build ModelPrice from CustomPricingLiteLLMParams
		if price := convertPricingToModelPrice(&model.LlmParams.CustomPricingLiteLLMParams); price != nil {
			price.LiteLLMProvider = pricingProviderName(model.LlmParams)
			// Key by the exact DB model name, not its normalized form: MergeDB
			// treats each key as an exact override (plus that key's own
			// lowercased form) specifically so a price for "gpt-5-mini" never
			// leaks into a distinctly-keyed "openrouter/gpt-5-mini" alias or
			// vice versa. Normalizing here would collapse both DB rows into
			// the same map key before MergeDB ever sees them, silently
			// dropping one price — defeating that protection entirely.
			airPrices[modelName] = price
		}
	}

	airAliases := resolveModelGroupAliases(logger, airModels, router)

	logger.Info("FetchModelsForAIR completed",
		"credentials", len(airCredentials),
		"models", len(airModels),
		"prices", len(airPrices),
		"aliases", len(airAliases),
	)

	return airCredentials, airModels, airPrices, airAliases
}

// resolveModelGroupAliases selects the LiteLLM router_settings.model_group_alias entries
// AIR can serve, as alias -> target model group. In LiteLLM an alias is resolved to its
// target group before a deployment is picked, so requests under either name share one
// set of deployments, limits and health state. AIR gets the same by registering the
// result as public model aliases (routing resolves them before credential selection)
// instead of copying deployments under the alias name, which would give the alias its
// own rate limiter, balancer state and bans.
//
// An alias is dropped when it names a real model group (the group wins, as in LiteLLM),
// points at itself, or its target has no usable deployment.
//
// router_settings.fallbacks (group-to-group failover) is deliberately not applied:
// AIR's failover works between credentials of one model, not between models, so
// importing it as credential tiers would misroute. It is logged at debug level so the
// gap is visible.
func resolveModelGroupAliases(
	logger *slog.Logger,
	airModels []config.ModelRPMConfig,
	router queries.RouterSettings,
) map[string]string {
	if len(router.Fallbacks) > 0 {
		logger.Debug("router_settings.fallbacks is not imported (model-level failover unsupported)",
			"groups", len(router.Fallbacks))
	}
	if len(router.ModelGroupAlias) == 0 {
		return nil
	}

	groups := make(map[string]struct{}, len(airModels))
	for _, m := range airModels {
		groups[m.Name] = struct{}{}
	}

	aliases := make([]string, 0, len(router.ModelGroupAlias))
	for alias := range router.ModelGroupAlias {
		aliases = append(aliases, alias)
	}
	sort.Strings(aliases)

	resolved := make(map[string]string, len(aliases))
	for _, alias := range aliases {
		target := router.ModelGroupAlias[alias]
		if alias == target {
			continue
		}
		if _, exists := groups[alias]; exists {
			logger.Info("model_group_alias ignored: a model group with that name exists",
				"alias", alias, "target", target)
			continue
		}
		if _, ok := groups[target]; !ok {
			logger.Warn("model_group_alias target has no usable deployments",
				"alias", alias, "target", target)
			continue
		}
		resolved[alias] = target
	}
	if len(resolved) == 0 {
		return nil
	}
	return resolved
}

// ==================== Helper functions ====================

func derefStr(s *string, fallback string) string {
	if s != nil {
		return *s
	}
	return fallback
}

// modelProviderName returns a deployment's own (decrypted) custom_llm_provider.
func modelProviderName(params *queries.GenericLiteLLMParams) string {
	if params == nil {
		return ""
	}
	if params.CustomLLMProvider != nil && *params.CustomLLMProvider != "" {
		return *params.CustomLLMProvider
	}
	if params.CustomLLMProviderName != nil {
		return *params.CustomLLMProviderName
	}
	return ""
}

// hasInlineEndpoint reports whether a deployment carries its own connection details.
// Besides secrets (hasInlineCredentials) a vLLM deployment counts with just an
// api_base: vLLM is routinely run without an API key.
func hasInlineEndpoint(params *queries.GenericLiteLLMParams) bool {
	if params == nil {
		return false
	}
	if hasInlineCredentials(&params.CredentialLiteLLMParams) {
		return true
	}
	// The provider block LiteLLM nests inline (`litellm_params.api_key` as an object) is the deployment's own
	// connection details too, whatever the provider: a Vertex deployment states project and location there.
	for _, key := range []string{"api_key", "api_base", "vertex_project", "vertex_location", "vertex_credentials"} {
		if params.InlineProvider[key] != "" {
			return true
		}
	}
	return mapProviderType(modelProviderName(params)) == config.ProviderTypeVLLM &&
		params.APIBase != nil && *params.APIBase != ""
}

// mapProviderType converts a LiteLLM custom_llm_provider string to config.ProviderType
func mapProviderType(provider string) config.ProviderType {
	p := strings.ToLower(provider)
	// A value that is already one of the router's own types passes through: `config.yaml` takes `type` as it is
	// (`CredentialConfig.Type` is the `ProviderType` itself), and a database row carries LiteLLM's
	// `custom_llm_provider` - `anthropic`, `bedrock`, `vertex-ai` - which are those same words. Guessing from
	// substrings below then only has to cover LiteLLM's own aliases (`vertex_ai`, `hosted_vllm`).
	if t := config.ProviderType(p); t.IsValid() {
		return t
	}
	switch {
	case config.IsVLLMProviderName(p):
		return config.ProviderTypeVLLM
	case p == "air" || p == "aar" || strings.Contains(p, "auto_ai_router") || strings.Contains(p, "auto-ai-router"):
		return config.ProviderTypeAIR
	case strings.Contains(p, "openai") || strings.Contains(p, "router"):
		return config.ProviderTypeOpenAI
	case strings.Contains(p, "vertex"):
		return config.ProviderTypeVertexAI
	case config.IsGoogleGeminiProvider(p):
		return config.ProviderTypeGemini
	case strings.Contains(p, "cometapi") || strings.Contains(p, "comet-api"):
		return config.ProviderTypeCometAPI
	case strings.Contains(p, "proman") || strings.Contains(p, "pro-man") || strings.Contains(p, "pro_man"):
		return config.ProviderTypeProMan
	case strings.Contains(p, "anthropic") || strings.Contains(p, "claude"):
		return config.ProviderTypeAnthropic
	case strings.Contains(p, "bedrock"):
		return config.ProviderTypeBedrock
	case strings.Contains(p, "xai"):
		return config.ProviderTypeOpenAI
	default:
		// Unknown/unsupported providers are intentionally dropped for now.
		return ""
	}
}

// fillCredentialFromParams fills a CredentialConfig from CredentialLiteLLMParams
func fillCredentialFromParams(cfg *config.CredentialConfig, params *queries.CredentialLiteLLMParams) error {
	if params == nil {
		return nil
	}
	if params.APIKey != nil {
		// A key may be a reference (`os.environ/KEY01`): the catalog keeps keys in Vault and names them, so the value
		// arrives here as a reference exactly as from config.yaml. Both entry points must resolve it the same way -
		// without this the router sent the literal "os.environ/…" to the provider as the bearer.
		key := config.ResolveEnvString(*params.APIKey)
		// A `file:` key is the catalog's own: `account-service` mounts a Secret of one file per account and names the
		// file here (`file:/etc/air/secrets/<name>`), so a key added from the panel needs no infra PR and no restart.
		// A file that is not there yet is not a fault of the pass: the next sync may have it, and skipping the
		// credential leaves the others serving. Vertices and other file-shaped values are not read here: only the key.
		if secretref.IsReference(key) {
			resolved, err := secretref.Resolve(key)
			if err != nil {
				return fmt.Errorf("credential %s: %w", cfg.Name, err)
			}
			key = resolved
		}
		cfg.APIKey = key
	}
	if params.APIBase != nil {
		cfg.BaseURL = *params.APIBase
	}
	if params.VertexProject != nil {
		cfg.ProjectID = *params.VertexProject
	}
	if params.VertexLocation != nil {
		cfg.Location = *params.VertexLocation
	}
	if params.VertexCredentials != nil {
		cfg.CredentialsJSON = config.ResolveEnvString(*params.VertexCredentials)
	}
	return nil
}

// fillCredentialFromInline fills a credential from the object LiteLLM nests provider details in, under the names
// LiteLLM reads them (the keys `api_key`, `api_base`, `vertex_project`, `vertex_location`, `api_credentials`).
func fillCredentialFromInline(cfg *config.CredentialConfig, inline map[string]string) error {
	get := func(keys ...string) (string, bool) {
		for _, key := range keys {
			if value, ok := inline[key]; ok && value != "" {
				return value, true
			}
		}
		return "", false
	}
	if key, ok := get("api_key"); ok {
		key := config.ResolveEnvString(key)
		if secretref.IsReference(key) {
			resolved, err := secretref.Resolve(key)
			if err != nil {
				return fmt.Errorf("credential %s: %w", cfg.Name, err)
			}
			key = resolved
		}
		cfg.APIKey = key
	}
	if base, ok := get("api_base"); ok {
		cfg.BaseURL = config.ResolveEnvString(base)
	}
	// The provider is on the deployment, not inside the block; a block that states `custom_llm_provider` on its own
	// wins over it, as LiteLLM reads it.
	if provider, ok := get("custom_llm_provider"); ok {
		if t := mapProviderType(provider); t != "" {
			cfg.Type = t
		}
	}
	if project, ok := get("vertex_project"); ok {
		cfg.ProjectID = project
	}
	if location, ok := get("vertex_location"); ok {
		cfg.Location = location
	}
	if credentials, ok := get("api_credentials", "vertex_credentials"); ok {
		// `file:/app/creds/<project>.json` names the mount infra gives every Vertex project. A plain path is the same
		// thing stated as config.yaml states it (`credentials_file`, which the token manager opens), and only a JSON
		// document is the inline form (`credentials_json`). The three are alternatives; a path must not reach the
		// token manager as JSON, which it would fail to parse.
		switch {
		case secretref.IsReference(credentials):
			resolved, err := secretref.ResolveServiceAccount(credentials)
			if err != nil {
				return fmt.Errorf("credential %s: %w", cfg.Name, err)
			}
			cfg.CredentialsJSON = resolved
			cfg.CredentialsFile = ""
		case strings.HasPrefix(strings.TrimSpace(credentials), "{"):
			cfg.CredentialsJSON = config.ResolveEnvString(credentials)
			cfg.CredentialsFile = ""
		default:
			cfg.CredentialsFile = config.ResolveEnvString(credentials)
			cfg.CredentialsJSON = ""
		}
	}
	return nil
}

// convertCredentialTableToConfig converts a DB CredentialTable row to config.CredentialConfig
func convertCredentialTableToConfig(cred queries.CredentialTable) (config.CredentialConfig, error) {
	cfg := config.CredentialConfig{RPM: -1, TPM: -1}

	if cred.CredentialName != nil {
		cfg.Name = *cred.CredentialName
	}

	// Provider type from credential_info
	if cred.CredentialInfo != nil && cred.CredentialInfo.CustomLLMProvider != nil {
		cfg.Type = mapProviderType(*cred.CredentialInfo.CustomLLMProvider)
	}
	if cred.CredentialInfo != nil {
		cfg.Scopes = scope.NormalizeList(cred.CredentialInfo.AirScopes)
		cfg.DeniedScopes = scope.NormalizeList(append(cred.CredentialInfo.AirDeniedScopes, cred.CredentialInfo.AirForbiddenScopes...))
		cfg.ReasoningOnly = cred.CredentialInfo.AirReasoningOnly
	}

	// LiteLLM's own values first, then the catalog's `air_*` on top: a catalog states `air_credentials_file` as an
	// alternative to an inline `vertex_credentials`, and it must win - so it is applied after the plain fields.
	if err := fillCredentialFromParams(&cfg, cred.CredentialParams); err != nil {
		return cfg, err
	}
	if cred.CredentialInfo != nil {
		applyAirCredentialInfo(&cfg, cred.CredentialInfo)
	}

	// config.yaml trims a trailing `/v1` from every base_url (config.Normalize), and a row must produce the same
	// CredentialConfig as the file does. Which converter needs it differs, so the trim is applied for all of them:
	//
	// - OpenAI/proxy/: `BuildURL` returns "" and the proxy concatenates `base_url + <client path>`; the client's
	//   path already starts with `/v1`, so a `/v1` base gives `/v1/v1/chat/completions` without this.
	// - Bedrock: the URL is `base + /model/<id>/invoke`, and that endpoint has no version segment, so a `/v1` base
	//   would ask for `/v1/model/…` - a 404.
	// - Anthropic: `converterutil.BuildVersionedURL` already collapses a doubled `/v1`, so there the trim changes
	//   nothing either way. It is here for the parity with config.yaml, not to fix the URL.
	// - Vertex: the URL is built from project and location, so base_url is not read at all.
	cfg.BaseURL = strings.TrimSuffix(cfg.BaseURL, "/v1")
	// The same refusal the inline path makes: the DB path never runs config.Validate (balancer.UpdateDBCredentials),
	// and a Vertex route without a project, a location or something to authenticate with is not a route - it would
	// send an empty bearer on every request.
	if err := requireUsableAuth(&cfg); err != nil {
		return cfg, err
	}
	return cfg, nil
}

// applyAirCredentialInfo fills the catalog's own credential fields, which LiteLLM has no column for and the
// credential_info JSON carries (`air_*`). A field absent from the JSON is left at the router's default - the same
// "absent means inherit" rule config.yaml has - so every assignment is behind a nil check.
func applyAirCredentialInfo(cfg *config.CredentialConfig, info *queries.CredentialLiteLLMInfo) {
	if info.AirAuthType != nil {
		cfg.AuthType = strings.ToLower(strings.TrimSpace(*info.AirAuthType))
	}
	if info.AirRoutingID != nil {
		cfg.RoutingID = *info.AirRoutingID
	}
	if info.AirPriority != nil {
		cfg.Priority = *info.AirPriority
	}
	if info.AirFallbackPriority != nil {
		cfg.FallbackPriority = *info.AirFallbackPriority
	}
	if info.AirWeight != nil {
		cfg.Weight = *info.AirWeight
	}
	if info.AirIsFallback != nil {
		cfg.IsFallback = *info.AirIsFallback
	}
	if info.AirRPM != nil {
		cfg.RPM = *info.AirRPM
	}
	if info.AirTPM != nil {
		cfg.TPM = *info.AirTPM
	}
	if info.AirSystemOne != nil {
		cfg.SystemOne = *info.AirSystemOne
	}
	if info.AirDeepseekTools != nil {
		cfg.DeepSeekTools = *info.AirDeepseekTools
	}
	if info.AirMoonshotTools != nil {
		cfg.MoonshotTools = *info.AirMoonshotTools
	}
	if info.AirGoogleProto != nil {
		cfg.GoogleProtocol = *info.AirGoogleProto
	}
	if info.AirOpenAIProto != nil {
		cfg.OpenAIProtocol = *info.AirOpenAIProto
	}
	if info.AirRequestHeaders != nil {
		cfg.RequestHeaders = info.AirRequestHeaders
	}
	groupIDs := make([]string, 0, len(info.AirGroups)+1)
	for _, g := range info.AirGroups {
		if g = strings.TrimSpace(g); g != "" && !containsString(groupIDs, g) {
			groupIDs = append(groupIDs, g)
		}
	}
	if info.AirGroup != nil {
		if g := strings.TrimSpace(*info.AirGroup); g != "" && !containsString(groupIDs, g) {
			groupIDs = append([]string{g}, groupIDs...)
		}
	}
	if len(groupIDs) > 0 {
		cfg.Groups = groupIDs
		cfg.Group = groupIDs[0]
	}
	parseGroupPolicy := func(raw *queries.AirGroupPolicy) *config.GroupPolicy {
		if raw == nil {
			return nil
		}
		policy := &config.GroupPolicy{BanScope: strings.ToLower(strings.TrimSpace(raw.BanScope))}
		if policy.BanScope == "" {
			policy.BanScope = "model"
		}
		if policy.BanScope != "model" && policy.BanScope != "all" {
			policy.BanScope = "model"
		}
		for _, d := range []struct {
			src *queries.DurationField
			dst *time.Duration
		}{
			{raw.FirstTokenTimeout, &policy.FirstTokenTimeout},
			{raw.ResponseHeaderTimeout, &policy.ResponseHeaderTimeout},
			{raw.AttemptTimeoutBan, &policy.AttemptTimeoutBan},
		} {
			if d.src == nil || *d.src == "" {
				continue
			}
			if parsed, err := config.ParseDurationOrSeconds(string(*d.src)); err == nil {
				*d.dst = parsed
			}
		}
		if policy.HasTimeoutLimit() || policy.AttemptTimeoutBan != 0 || cfg.Group != "" {
			return policy
		}
		return nil
	}
	if len(info.AirGroupPolicies) > 0 {
		cfg.GroupPolicies = make(map[string]*config.GroupPolicy, len(info.AirGroupPolicies))
		for gid, raw := range info.AirGroupPolicies {
			gid = strings.TrimSpace(gid)
			if gid == "" {
				continue
			}
			if policy := parseGroupPolicy(&raw); policy != nil {
				cfg.GroupPolicies[gid] = policy
			}
		}
	}
	if info.AirGroupPolicy != nil {
		if policy := parseGroupPolicy(info.AirGroupPolicy); policy != nil {
			cfg.GroupPolicy = policy
			if cfg.Group != "" && cfg.GroupPolicies == nil {
				cfg.GroupPolicies = map[string]*config.GroupPolicy{cfg.Group: policy}
			}
		}
	}
	for _, d := range []struct {
		src   *queries.DurationField
		dst   *time.Duration
		field string
	}{
		{info.AirResponseHeader, &cfg.ResponseHeaderTimeout, "response_header_timeout"},
		{info.AirFirstTokenTimeout, &cfg.FirstTokenTimeout, "first_token_timeout"},
		{info.AirCommitDeadline, &cfg.CommitDeadline, "commit_deadline"},
		{info.AirAttemptReserve, &cfg.AttemptReserve, "attempt_reserve"},
		{info.AirDrainTimeout, &cfg.DrainTimeout, "drain_timeout"},
		{info.AirAttemptTimeoutBan, &cfg.AttemptTimeoutBan, "attempt_timeout_ban"},
	} {
		// A time a snapshot or a person wrote as a duration string or a bare number of seconds (DurationField
		// accepts both); a value that does not parse is left unset rather than failing the whole catalog load
		// (unlike the catalog snapshot, a DB row here never fails the router - it is one deployment among
		// many, and the rest must still serve).
		if d.src == nil || *d.src == "" {
			continue
		}
		if parsed, err := config.ParseDurationOrSeconds(string(*d.src)); err == nil {
			*d.dst = parsed
		}
	}
	if info.AirDrainOnAbort != nil {
		cfg.DrainUpstreamOnAbort = *info.AirDrainOnAbort
		cfg.DrainUpstreamOnAbortSet = true
	}
	// The credential's egress exit. Without it every route goes direct - 117 of 130 production credentials
	// route through an exit, so a credential row that states none is served straight from the cluster.
	if info.AirProxyURL != nil {
		cfg.ProxyURL = *info.AirProxyURL
	}
	// A Vertex service account's path, read from the mount as config.yaml's `credentials_file` is. It wins over an
	// inline `vertex_credentials` JSON when both are present, matching config.yaml (which refuses both at once) by
	// preferring the file a catalog states explicitly.
	if info.AirCredentialsFile != nil {
		cfg.CredentialsFile = *info.AirCredentialsFile
		cfg.CredentialsJSON = "" // a path and an inline JSON are alternatives; the file is the explicit one
	}

}

// applyAirModelParams fills the catalog's own model fields, which LiteLLM has no column for and litellm_params
// carries (`air_*`). Absent stays at the router's default (a pointer nil check each), the same rule config.yaml has.
func applyAirModelParams(cfg *config.ModelRPMConfig, params *queries.GenericLiteLLMParams) {
	if params.AirWeight != nil {
		cfg.Weight = *params.AirWeight
	}
	// Same pointer semantics as config.yaml's models[].priority: a stated 0 is a real
	// group (the default), nil inherits the credential's priority.
	if params.AirPriority != nil && *params.AirPriority >= 0 {
		priority := *params.AirPriority
		cfg.Priority = &priority
	}
	if params.AirServiceTier != nil {
		cfg.ServiceTier = *params.AirServiceTier
	}
	// Tri-state: a pointer is exactly the router's own convention, so copy it as it is (nil means auto-detect).
	if params.AirPassthroughResponses != nil {
		cfg.PassthroughResponses = params.AirPassthroughResponses
	}
	if params.AirPassthroughMessages != nil {
		cfg.PassthroughMessages = params.AirPassthroughMessages
	}
	if params.AirWebSocketResponses != nil {
		cfg.WebSocketResponses = *params.AirWebSocketResponses
	}
	if params.AirSupportsVision != nil {
		cfg.SupportsVision = params.AirSupportsVision
	}
	if params.AirDrainOnAbort != nil {
		cfg.DrainUpstreamOnAbort = *params.AirDrainOnAbort
		cfg.DrainUpstreamOnAbortSet = true
	}
	for _, d := range []struct {
		src *queries.DurationField
		dst *time.Duration
	}{
		{params.AirResponseHeaderTimeout, &cfg.ResponseHeaderTimeout},
		{params.AirFirstTokenTimeout, &cfg.FirstTokenTimeout},
		{params.AirCommitDeadline, &cfg.CommitDeadline},
		{params.AirAttemptReserve, &cfg.AttemptReserve},
		{params.AirDrainTimeout, &cfg.DrainTimeout},
		{params.AirAttemptTimeoutBan, &cfg.AttemptTimeoutBan},
	} {
		if d.src == nil || *d.src == "" {
			continue
		}
		if parsed, err := config.ParseDurationOrSeconds(string(*d.src)); err == nil {
			*d.dst = parsed
		}
	}
	if len(params.AirReasoningEffortMap) > 0 {
		if parsed, err := config.NewReasoningEffortMap(params.AirReasoningEffortMap); err == nil && !parsed.IsEmpty() {
			cfg.ReasoningEffortMap = &parsed
		}
	}
}

// convertInlineCredToConfig creates a CredentialConfig from model inline params.
// Returns an error when the params' key names a file that cannot be read: the caller leaves that model out of the
// snapshot, as it does for a credential's own key.
func convertInlineCredToConfig(name string, params *queries.GenericLiteLLMParams) (config.CredentialConfig, error) {
	cfg := config.CredentialConfig{Name: name, RPM: -1, TPM: -1}

	if params == nil {
		return cfg, nil
	}

	// Determine provider type: prefer top-level CustomLLMProvider, then embedded one
	providerName := ""
	if params.CustomLLMProvider != nil && *params.CustomLLMProvider != "" {
		providerName = *params.CustomLLMProvider
	} else if params.CustomLLMProviderName != nil && *params.CustomLLMProviderName != "" {
		providerName = *params.CustomLLMProviderName
	}
	if providerName != "" {
		cfg.Type = mapProviderType(providerName)
	}

	if err := fillCredentialFromParams(&cfg, &params.CredentialLiteLLMParams); err != nil {
		return cfg, err
	}
	// A deployment's inline provider block: filled after the typed fields, so the shape LiteLLM itself would send is
	// the one that wins. Its `api_credentials` holds the service account - the key LiteLLM reads it as - where the
	// credential table's own name for the same thing is `vertex_credentials`.
	if err := fillCredentialFromInline(&cfg, params.InlineProvider); err != nil {
		return cfg, err
	}
	cfg.BaseURL = strings.TrimSuffix(cfg.BaseURL, "/v1")
	if err := requireUsableAuth(&cfg); err != nil {
		return cfg, err
	}
	return cfg, nil
}

// requireUsableAuth refuses a credential config.Validate would refuse: Vertex needs a project and a location, and a
// token manager needs something to authenticate with - an API key (Express mode) or a service-account JSON. The DB
// path never runs config.Validate (see balancer.UpdateDBCredentials), and a Vertex route without them is not a route:
// it would either send an empty bearer or fail on every request with the same error.
func requireUsableAuth(cfg *config.CredentialConfig) error {
	if cfg.Type != config.ProviderTypeVertexAI {
		return nil
	}
	if cfg.ProjectID == "" {
		return fmt.Errorf("credential %s: project_id is required for vertex-ai type", cfg.Name)
	}
	if cfg.Location == "" {
		return fmt.Errorf("credential %s: location is required for vertex-ai type", cfg.Name)
	}
	if cfg.APIKey == "" && cfg.CredentialsFile == "" && cfg.CredentialsJSON == "" {
		return fmt.Errorf("credential %s: api_key or a service account is required for vertex-ai type", cfg.Name)
	}
	return nil
}

// hasInlineCredentials returns true if the params have any non-empty auth credentials
func hasInlineCredentials(params *queries.CredentialLiteLLMParams) bool {
	if params == nil {
		return false
	}
	return (params.APIKey != nil && *params.APIKey != "") ||
		(params.VertexProject != nil && *params.VertexProject != "") ||
		(params.VertexCredentials != nil && *params.VertexCredentials != "")
}

// convertPricingToModelPrice converts CustomPricingLiteLLMParams to a ModelPrice.
// Returns nil if no pricing data is present.
func convertPricingToModelPrice(p *queries.CustomPricingLiteLLMParams) *manager.ModelPrice {
	if p == nil {
		return nil
	}
	if p.InputCostPerToken == nil && p.OutputCostPerToken == nil && p.OutputCostPerVideoPerSecond == nil && len(p.SearchContextCostPerQuery) == 0 {
		return nil
	}

	price := &manager.ModelPrice{}
	if p.InputCostPerToken != nil {
		price.InputCostPerToken = *p.InputCostPerToken
	}
	if p.OutputCostPerToken != nil {
		price.OutputCostPerToken = *p.OutputCostPerToken
	}
	if p.InputCostPerTokenAbove32kTokens != nil {
		price.InputCostPerTokenAbove32k = *p.InputCostPerTokenAbove32kTokens
	}
	if p.OutputCostPerTokenAbove32kTokens != nil {
		price.OutputCostPerTokenAbove32k = *p.OutputCostPerTokenAbove32kTokens
	}
	if p.InputCostPerTokenAbove100kTokens != nil {
		price.InputCostPerTokenAbove100k = *p.InputCostPerTokenAbove100kTokens
	}
	if p.OutputCostPerTokenAbove100kTokens != nil {
		price.OutputCostPerTokenAbove100k = *p.OutputCostPerTokenAbove100kTokens
	}
	if p.InputCostPerTokenAbove128kTokens != nil {
		price.InputCostPerTokenAbove128k = *p.InputCostPerTokenAbove128kTokens
	}
	if p.OutputCostPerTokenAbove128kTokens != nil {
		price.OutputCostPerTokenAbove128k = *p.OutputCostPerTokenAbove128kTokens
	}
	if p.InputCostPerTokenAbove200kTokens != nil {
		price.InputCostPerTokenAbove200k = *p.InputCostPerTokenAbove200kTokens
	}
	if p.OutputCostPerTokenAbove200kTokens != nil {
		price.OutputCostPerTokenAbove200k = *p.OutputCostPerTokenAbove200kTokens
	}
	if p.InputCostPerTokenAbove256kTokens != nil {
		price.InputCostPerTokenAbove256k = *p.InputCostPerTokenAbove256kTokens
	}
	if p.OutputCostPerTokenAbove256kTokens != nil {
		price.OutputCostPerTokenAbove256k = *p.OutputCostPerTokenAbove256kTokens
	}
	if p.InputCostPerTokenAbove272kTokens != nil {
		price.InputCostPerTokenAbove272k = *p.InputCostPerTokenAbove272kTokens
	}
	if p.OutputCostPerTokenAbove272kTokens != nil {
		price.OutputCostPerTokenAbove272k = *p.OutputCostPerTokenAbove272kTokens
	}
	if p.InputCostPerTokenAbove512kTokens != nil {
		price.InputCostPerTokenAbove512k = *p.InputCostPerTokenAbove512kTokens
	}
	if p.OutputCostPerTokenAbove512kTokens != nil {
		price.OutputCostPerTokenAbove512k = *p.OutputCostPerTokenAbove512kTokens
	}
	if p.InputCostPerAudioToken != nil {
		price.InputCostPerAudioToken = *p.InputCostPerAudioToken
	}
	if p.OutputCostPerAudioToken != nil {
		price.OutputCostPerAudioToken = *p.OutputCostPerAudioToken
	}
	if p.OutputCostPerReasoningToken != nil {
		price.OutputCostPerReasoningToken = *p.OutputCostPerReasoningToken
	}
	if p.CacheReadInputTokenCost != nil {
		price.InputCostPerCachedToken = *p.CacheReadInputTokenCost
	}
	if p.CacheCreationInputTokenCost != nil {
		price.CacheCreationInputTokenCost = *p.CacheCreationInputTokenCost
	}
	if p.CacheReadInputTokenCostAbove32kTokens != nil {
		price.CacheReadInputTokenCostAbove32k = *p.CacheReadInputTokenCostAbove32kTokens
	}
	if p.CacheCreationInputTokenCostAbove32kTokens != nil {
		price.CacheCreationInputTokenCostAbove32k = *p.CacheCreationInputTokenCostAbove32kTokens
	}
	if p.CacheReadInputTokenCostAbove100kTokens != nil {
		price.CacheReadInputTokenCostAbove100k = *p.CacheReadInputTokenCostAbove100kTokens
	}
	if p.CacheCreationInputTokenCostAbove100kTokens != nil {
		price.CacheCreationInputTokenCostAbove100k = *p.CacheCreationInputTokenCostAbove100kTokens
	}
	if p.CacheCreationInputTokenCostAbove1hrAbove100kTokens != nil {
		price.CacheCreationInputTokenCostAbove1hrAbove100k = *p.CacheCreationInputTokenCostAbove1hrAbove100kTokens
	}
	if p.CacheReadInputTokenCostAbove128kTokens != nil {
		price.CacheReadInputTokenCostAbove128k = *p.CacheReadInputTokenCostAbove128kTokens
	}
	if p.CacheCreationInputTokenCostAbove128kTokens != nil {
		price.CacheCreationInputTokenCostAbove128k = *p.CacheCreationInputTokenCostAbove128kTokens
	}
	if p.CacheReadInputTokenCostAbove200kTokens != nil {
		price.CacheReadInputTokenCostAbove200k = *p.CacheReadInputTokenCostAbove200kTokens
	}
	if p.CacheCreationInputTokenCostAbove200kTokens != nil {
		price.CacheCreationInputTokenCostAbove200k = *p.CacheCreationInputTokenCostAbove200kTokens
	}
	if p.CacheReadInputTokenCostAbove256kTokens != nil {
		price.CacheReadInputTokenCostAbove256k = *p.CacheReadInputTokenCostAbove256kTokens
	}
	if p.CacheCreationInputTokenCostAbove256kTokens != nil {
		price.CacheCreationInputTokenCostAbove256k = *p.CacheCreationInputTokenCostAbove256kTokens
	}
	if p.CacheCreationInputTokenCostAbove1hr != nil {
		price.CacheCreationInputTokenCostAbove1hr = *p.CacheCreationInputTokenCostAbove1hr
	}
	if p.CacheCreationInputTokenCostAbove1hrAbove200kTokens != nil {
		price.CacheCreationInputTokenCostAbove1hrAbove200k = *p.CacheCreationInputTokenCostAbove1hrAbove200kTokens
	}
	if p.CacheReadInputTokenCostAbove272kTokens != nil {
		price.CacheReadInputTokenCostAbove272k = *p.CacheReadInputTokenCostAbove272kTokens
	}
	if p.CacheCreationInputTokenCostAbove272kTokens != nil {
		price.CacheCreationInputTokenCostAbove272k = *p.CacheCreationInputTokenCostAbove272kTokens
	}
	if p.CacheCreationInputTokenCost12h != nil {
		price.CacheCreationInputTokenCost12h = *p.CacheCreationInputTokenCost12h
	}
	if p.CacheCreationInputTokenCost12hAbove272kTokens != nil {
		price.CacheCreationInputTokenCost12hAbove272k = *p.CacheCreationInputTokenCost12hAbove272kTokens
	}
	if p.CacheReadInputTokenCostAbove512kTokens != nil {
		price.CacheReadInputTokenCostAbove512k = *p.CacheReadInputTokenCostAbove512kTokens
	}
	if p.CacheCreationInputTokenCostAbove512kTokens != nil {
		price.CacheCreationInputTokenCostAbove512k = *p.CacheCreationInputTokenCostAbove512kTokens
	}
	if p.CacheReadInputAudioTokenCost != nil {
		price.CacheReadInputAudioTokenCost = *p.CacheReadInputAudioTokenCost
	}
	if p.ExplicitCacheReadInputTokenCost != nil {
		price.ExplicitCacheReadInputTokenCost = *p.ExplicitCacheReadInputTokenCost
	}
	if p.ExplicitCacheReadInputTokenCostAbove32k != nil {
		price.ExplicitCacheReadInputTokenCostAbove32k = *p.ExplicitCacheReadInputTokenCostAbove32k
	}
	if p.ExplicitCacheReadInputTokenCostAbove128k != nil {
		price.ExplicitCacheReadInputTokenCostAbove128k = *p.ExplicitCacheReadInputTokenCostAbove128k
	}
	if p.ExplicitCacheReadInputTokenCostAbove256k != nil {
		price.ExplicitCacheReadInputTokenCostAbove256k = *p.ExplicitCacheReadInputTokenCostAbove256k
	}
	if p.OutputCostPerImage != nil {
		price.OutputCostPerImage = *p.OutputCostPerImage
	}
	if p.OutputCostPerImageToken != nil {
		price.OutputCostPerImageToken = *p.OutputCostPerImageToken
	}
	if p.InputCostPerImageToken != nil {
		price.InputCostPerImageToken = *p.InputCostPerImageToken
	}
	if p.InputCostPerVideoToken != nil {
		price.InputCostPerVideoToken = *p.InputCostPerVideoToken
	}
	if p.OutputCostPerVideoPerSecond != nil {
		price.OutputCostPerVideoPerSecond = *p.OutputCostPerVideoPerSecond
	}
	if len(p.SearchContextCostPerQuery) > 0 {
		price.SearchContextCostPerQuery = p.SearchContextCostPerQuery
	}
	if p.WebSearchBillingUnit != nil {
		price.WebSearchBillingUnit = *p.WebSearchBillingUnit
	}
	if len(p.ToolCostPerCall) > 0 {
		price.ToolCostPerCall = p.ToolCostPerCall
	}
	if p.XSearchCostPerPost != nil {
		price.XSearchCostPerPost = *p.XSearchCostPerPost
	}
	if p.XSearchCostPerProfile != nil {
		price.XSearchCostPerProfile = *p.XSearchCostPerProfile
	}
	if p.ImageGenerationToolModel != nil {
		price.ImageGenerationToolModel = *p.ImageGenerationToolModel
	}
	if p.LongContextPricingMode != nil {
		price.LongContextPricingMode = *p.LongContextPricingMode
	}
	if p.ReasoningTokensAccounting != nil {
		price.ReasoningTokensAccounting = *p.ReasoningTokensAccounting
	}

	return price
}

func pricingProviderName(params *queries.GenericLiteLLMParams) string {
	if params == nil {
		return ""
	}
	if provider := modelProviderName(params); provider != "" {
		return provider
	}
	if params.Model != nil {
		if slash := strings.IndexByte(*params.Model, '/'); slash > 0 {
			return (*params.Model)[:slash]
		}
	}
	return ""
}

func containsString(values []string, needle string) bool {
	for _, v := range values {
		if v == needle {
			return true
		}
	}
	return false
}
