package config

import (
	"fmt"
	"log/slog"
	"maps"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/security"
)

// resolveEnvString resolves environment variable if value is in format "os.environ/VAR_NAME"
func resolveEnvString(value string) string {
	return ResolveEnvString(value)
}

// ResolveEnvString resolves an "os.environ/VAR_NAME" reference to the variable's value, or returns the value as it
// is when it names no variable. An empty result for a reference means the variable is unset (a warning is logged).
//
// Exported for the sources that carry values as data rather than as YAML: a LiteLLM credential row's `api_key` may be
// such a reference (the catalog keeps keys in Vault and names them, never storing a value), and that path had no
// resolver at all - it sent the literal string "os.environ/…" to the provider as the bearer. Both entry points must
// resolve a reference the same way.
func ResolveEnvString(value string) string {
	const prefix = "os.environ/"
	if strings.HasPrefix(value, prefix) {
		envVar := strings.TrimPrefix(value, prefix)
		if envValue := os.Getenv(envVar); envValue != "" {
			return envValue
		}
		slog.Warn("environment variable not set, returning empty string",
			"env_var", envVar,
			"pattern", value,
		)
		return ""
	}
	return value
}

// parseFunc is a function type that parses a string value into the desired type
type parseFunc[T any] func(string) (T, error)

// parseOptionalBool parses a tri-state boolean: nil when the value is omitted or its
// environment variable resolves to "".
func parseOptionalBool(tempValue, fieldPath string) (*bool, error) {
	resolved := resolveEnvString(tempValue)
	if resolved == "" {
		return nil, nil
	}
	value, err := strconv.ParseBool(resolved)
	if err != nil {
		return nil, fmt.Errorf("invalid %s: %w", fieldPath, err)
	}
	return &value, nil
}

// parseField resolves env variable and parses value with proper error context
func parseField[T any](tempValue string, defaultValue T, parser parseFunc[T], fieldPath string) (T, error) {
	if tempValue == "" {
		return defaultValue, nil
	}

	resolved := resolveEnvString(tempValue)
	if resolved == "" {
		return defaultValue, nil
	}

	parsed, err := parser(resolved)
	if err != nil {
		return defaultValue, fmt.Errorf("invalid %s: %w", fieldPath, err)
	}
	return parsed, nil
}

// ParseDurationOrSeconds parses a timeout value written either as a Go duration ("2.5s", "900ms", "-1s") or as a
// bare number of seconds ("2.5", "8"). Exported for a source that carries budgets as data rather than YAML: a LiteLLM
// catalog row's `air_*` budgets are the same strings this file reads, and must parse to the same durations.
func ParseDurationOrSeconds(value string) (time.Duration, error) {
	return parseDurationOrSeconds(value)
}

// parseDurationOrSeconds parses a timeout value written either as a Go
// duration ("2.5s", "900ms", "-1s") or as a bare number of seconds ("2.5",
// "8"). Fractional values are the reason this is not just time.ParseDuration:
// a budget like 2.5s sits exactly where operators want it, and writing "2.5"
// should mean the same thing as "2.5s".
func parseDurationOrSeconds(value string) (time.Duration, error) {
	if d, err := time.ParseDuration(value); err == nil {
		return d, nil
	}
	seconds, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return 0, fmt.Errorf("expected a duration such as 2.5s or 900ms, or a number of seconds such as 2.5: %q", value)
	}
	return time.Duration(seconds * float64(time.Second)), nil
}

// parseTimeOfDay parses a 24-hour "HH:MM" or "HH:MM:SS" time of day into
// the time since midnight, the formats LiteLLM's parse_budget_reset_time
// accepts.
func parseTimeOfDay(value string) (time.Duration, error) {
	for _, layout := range []string{"15:04", "15:04:05"} {
		if t, err := time.Parse(layout, value); err == nil {
			return time.Duration(t.Hour())*time.Hour + time.Duration(t.Minute())*time.Minute +
				time.Duration(t.Second())*time.Second, nil
		}
	}
	return 0, fmt.Errorf("expected a 24-hour HH:MM or HH:MM:SS time of day, got %q", value)
}

// validateBaseURL validates that a URL is properly formed with http/https scheme
func validateBaseURL(credentialName, baseURL string) error {
	parsedURL, err := url.Parse(baseURL)
	if err != nil {
		return fmt.Errorf("credential %s: invalid base_url: %w", credentialName, err)
	}
	if parsedURL.Scheme != "http" && parsedURL.Scheme != "https" {
		return fmt.Errorf("credential %s: base_url must use http or https scheme, got: %s", credentialName, parsedURL.Scheme)
	}
	if parsedURL.Host == "" {
		return fmt.Errorf("credential %s: base_url must have a host", credentialName)
	}
	return nil
}

// isUnlimited checks if a value represents unlimited (-1)
func isUnlimited(value int) bool {
	return value == -1
}

// PrintConfig outputs the configuration in a structured, readable format to the logger
func PrintConfig(logger *slog.Logger, cfg *Config) {
	logger.Info("=== Configuration Loaded ===")

	// Server config
	logger.Info("server",
		"port", cfg.Server.Port,
		"max_body_size_mb", cfg.Server.MaxBodySizeMB,
		"response_body_multiplier", cfg.Server.ResponseBodyMultiplier,
		"response_compatibility", cfg.Server.ResponseCompatibility,
		"request_timeout", cfg.Server.RequestTimeout.String(),
		"read_timeout", cfg.Server.ReadTimeout.String(),
		"write_timeout", cfg.Server.WriteTimeout.String(),
		"idle_timeout", cfg.Server.IdleTimeout.String(),
		"shutdown_delay", cfg.Server.ShutdownDelay.String(),
		"shutdown_timeout", cfg.Server.ShutdownTimeout.String(),
		"logging_level", cfg.Server.LoggingLevel,
		"stdout_logs_enabled", cfg.Server.StdoutLogsEnabled,
		"credential_name_as_team_id", cfg.Server.CredentialNameAsTeamID,
		"master_key", "***REDACTED***",
		"default_models_rpm", rpmToString(cfg.Server.DefaultModelsRPM),
		"max_idle_conns", cfg.Server.MaxIdleConns,
		"max_idle_conns_per_host", cfg.Server.MaxIdleConnsPerHost,
		"idle_conn_timeout", cfg.Server.IdleConnTimeout.String(),
		"max_connection_lifetime", cfg.Server.MaxConnectionLifetime.String(),
		"max_in_flight_requests", cfg.Server.MaxInFlightRequests,
		"model_prices_link", cfg.Server.ModelPricesLink,
		"model_prices_sync_interval", cfg.Server.ModelPricesSyncInterval.String(),
		"max_provider_retries", cfg.Server.MaxProviderRetries,
		"max_fallback_attempts", cfg.Server.MaxFallbackAttempts,
		"anthropic_default_max_tokens", cfg.Server.AnthropicDefaultMaxTokens,
		"response_headers_mode", cfg.Server.ResponseHeaders.Mode,
		"session_sticky_enabled", cfg.Server.SessionStickyEnabled,
		"session_sticky_ttl_minutes", cfg.Server.SessionStickyTTL,
	)

	// Monitoring config
	logger.Info("monitoring",
		"prometheus_enabled", cfg.Monitoring.PrometheusEnabled,
		"health_check_path", cfg.Monitoring.HealthCheckPath,
		"log_errors", cfg.Monitoring.LogErrors,
		"errors_log_path", cfg.Monitoring.ErrorsLogPath,
		"pprof_enabled", cfg.Monitoring.PprofEnabled,
		"pprof_port", cfg.Monitoring.PprofPort,
		"webui_enabled", cfg.Monitoring.WebUIEnabled,
		"key_metrics_enabled", cfg.KeyMetricsEnabled(),
		"key_metrics_info_labels", cfg.Monitoring.KeyMetrics.InfoLabels,
		"key_metrics_max_keys", cfg.Monitoring.KeyMetrics.MaxKeys,
		"key_metrics_idle_ttl", cfg.Monitoring.KeyMetrics.IdleTTL.String(),
	)

	// Fail2Ban config
	logger.Info("fail2ban",
		"max_attempts", cfg.Fail2Ban.MaxAttempts,
		"ban_duration", banDurationToString(cfg.Fail2Ban.BanDuration),
		"error_codes_count", len(cfg.Fail2Ban.ErrorCodes),
		"error_code_rules_count", len(cfg.Fail2Ban.ErrorCodeRules),
	)

	// Provider messages: the provider's own words the router may relay to a
	// client, and the router's answer to them. The count is what an
	// operator checks after adding a rule: the router's own built-in rules
	// are separate and always in force.
	logger.Info("provider_messages",
		"configured_count", len(cfg.ProviderMessages.Messages),
	)

	// Credentials
	logger.Info("credentials",
		"total_count", len(cfg.Credentials),
	)
	for i, cred := range cfg.Credentials {
		credLog := map[string]any{
			"name":              cred.Name,
			"type":              cred.Type,
			"base_url":          cred.BaseURL,
			"auth_type":         cred.AuthType,
			"rpm":               rpmToString(cred.RPM),
			"tpm":               tpmToString(cred.TPM),
			"is_fallback":       cred.IsFallback,
			"fallback_priority": cred.FallbackPriority,
			"priority":          cred.Priority,
		}

		// Header names only: values may hold secrets resolved from the environment.
		if len(cred.RequestHeaders) > 0 {
			credLog["request_headers"] = slices.Sorted(maps.Keys(cred.RequestHeaders))
		}

		// Add Vertex AI specific fields if present
		if cred.Type == ProviderTypeVertexAI {
			credLog["project_id"] = cred.ProjectID
			credLog["location"] = cred.Location
		}

		logger.Info(fmt.Sprintf("  [%d] credential", i), convertMapToArgs(credLog)...)
	}

	// Models
	logger.Info("models",
		"total_count", len(cfg.Models),
	)
	if len(cfg.Models) > 0 && len(cfg.Models) <= 10 {
		// Only show details if there are a few models
		for i, model := range cfg.Models {
			// Treat 0 as unlimited for display (same semantics as rate limiter)
			rpm := model.RPM
			if rpm == 0 {
				rpm = -1
			}
			tpm := model.TPM
			if tpm == 0 {
				tpm = -1
			}
			modelArgs := []any{
				"name", model.Name,
				"credential", model.Credential,
				"rpm", rpmToString(rpm),
				"tpm", tpmToString(tpm),
			}
			if model.SupportsVision != nil {
				modelArgs = append(modelArgs, "supports_vision", *model.SupportsVision)
			}
			if model.SupportsAudioInput != nil {
				modelArgs = append(modelArgs, "supports_audio_input", *model.SupportsAudioInput)
			}
			if model.SupportsVideoClient != nil {
				modelArgs = append(modelArgs, "supports_video_client", *model.SupportsVideoClient)
			}
			if model.SupportsVideoServer != nil {
				modelArgs = append(modelArgs, "supports_video_server", *model.SupportsVideoServer)
			}
			logger.Info(fmt.Sprintf("  [%d] model", i), modelArgs...)
		}
	}

	// Model aliases
	if cfg.ClientModelIDs != nil {
		logger.Info("client_model_ids", "total_count", len(cfg.ClientModelIDs), "enforced", true)
	}
	if len(cfg.ModelAlias) > 0 {
		logger.Info("model_alias", "total_count", len(cfg.ModelAlias))
		for alias, target := range cfg.ModelAlias {
			logger.Info("  alias", "from", alias, "to", target)
		}
	}
	if len(cfg.PublicModelAlias) > 0 {
		logger.Info("public_model_alias", "total_count", len(cfg.PublicModelAlias))
		for alias, target := range cfg.PublicModelAlias {
			logger.Info("  public alias", "from", alias, "to", target)
		}
	}
	if len(cfg.AcceptedModelAlias) > 0 {
		logger.Info("accepted_model_alias", "total_count", len(cfg.AcceptedModelAlias))
		for alias, target := range cfg.AcceptedModelAlias {
			logger.Info("  accepted alias", "from", alias, "to", target)
		}
	}
	if len(cfg.OrganizationPolicies) > 0 {
		logger.Info("organization_policies", "total_count", len(cfg.OrganizationPolicies))
	}
	if visionFallbackConfigured(cfg) {
		logger.Info("vision_fallback",
			"mode", cfg.VisionFallback.Mode,
			"describe_model", cfg.VisionFallback.DescribeModel,
			"max_images", cfg.VisionFallback.MaxImages,
			"max_tokens", cfg.VisionFallback.MaxTokens,
			"timeout", cfg.VisionFallback.Timeout,
			"inject_into_response", cfg.VisionFallback.InjectEnabled(),
		)
	}
	logger.Info("image_download",
		"max_bytes", cfg.ImageDownload.MaxBytes,
		"max_total_bytes", cfg.ImageDownload.MaxTotalBytes,
		"max_count", cfg.ImageDownload.MaxCount,
		"timeout", cfg.ImageDownload.Timeout,
		"timeout_per_image", cfg.ImageDownload.TimeoutPerImage,
		"connect_timeout", cfg.ImageDownload.ConnectTimeout,
		"blocked_cidr", cfg.ImageDownload.BlockedCIDRs,
		"allowed_hosts", cfg.ImageDownload.AllowedHosts,
	)
	if cfg.LoopGate.Enabled() {
		logger.Info("loop_gate",
			"mode", cfg.LoopGate.Mode,
			"providers", cfg.LoopGate.Providers,
			"ngram", cfg.LoopGate.NGram,
			"arm_words", cfg.LoopGate.ArmWords,
			"min_repeat", cfg.LoopGate.MinRepeat,
			"min_ratio", cfg.LoopGate.MinRatio,
			"cut_min_ratio", cfg.LoopGate.CutRatio(),
			"max_attempts", cfg.LoopGate.MaxAttempts,
			"retry_deadline", cfg.LoopGate.RetryDeadline,
			"retry_presence_penalty", cfg.LoopGate.RetryPresencePenalty,
		)
	}
	if cfg.Video.Enabled {
		logger.Info("video",
			"enabled", true,
			"models", len(cfg.Video.Models),
			"runway_base_url", cfg.Video.RunwayBaseURL,
			"s3_endpoint", cfg.Video.S3Endpoint,
			"s3_bucket", cfg.Video.S3Bucket,
			"s3_prefix", cfg.Video.S3Prefix,
			"worker_concurrency", cfg.Video.WorkerConcurrency,
		)
	}

	// LiteLLM DB config
	if cfg.LiteLLMDB.Enabled {
		logger.Info("litellm_db (ENABLED)",
			"database_url", security.MaskDatabaseURL(cfg.LiteLLMDB.DatabaseURL),
			"is_required", cfg.LiteLLMDB.IsRequired,
			"max_conns", cfg.LiteLLMDB.MaxConns,
			"min_conns", cfg.LiteLLMDB.MinConns,
			"health_check_interval", cfg.LiteLLMDB.HealthCheckInterval.String(),
			"connect_timeout", cfg.LiteLLMDB.ConnectTimeout.String(),
			"auth_cache_ttl", cfg.LiteLLMDB.AuthCacheTTL.String(),
			"auth_cache_size", cfg.LiteLLMDB.AuthCacheSize,
			"log_queue_size", cfg.LiteLLMDB.LogQueueSize,
			"log_queue_full_timeout", cfg.LiteLLMDB.LogQueueFullTimeout.String(),
			"log_batch_size", cfg.LiteLLMDB.LogBatchSize,
			"log_flush_interval", cfg.LiteLLMDB.LogFlushInterval.String(),
			"log_workers", cfg.LiteLLMDB.LogWorkers,
			"spend_updates_single_round_trip", cfg.LiteLLMDB.SpendUpdatesSingleRoundTrip,
			"disable_spend_logs_write", cfg.LiteLLMDB.DisableSpendLogsWrite,
			"include_team_spend_in_user_spend", cfg.LiteLLMDB.IncludeTeamSpendInUserSpend,
			"personal_organization_id", cfg.LiteLLMDB.PersonalOrganizationID,
			"enforce_budget_reservation", cfg.LiteLLMDB.EnforceBudgetReservation,
			"budget_reservation_ttl", cfg.LiteLLMDB.BudgetReservationTTL.String(),
			"enforce_key_rate_limits", cfg.LiteLLMDB.EnforceKeyRateLimits,
			"default_estimated_completion_tokens", cfg.LiteLLMDB.DefaultEstimatedCompletionTokens,
			"enable_cost_margin", cfg.LiteLLMDB.EnableCostMargin,
		)
	} else {
		logger.Info("litellm_db", "status", "DISABLED")
	}

	// Kafka spend-log config
	if cfg.Kafka.Enabled {
		saslPassword := ""
		if cfg.Kafka.SASLPassword != "" {
			saslPassword = "***REDACTED***"
		}
		logger.Info("kafka (ENABLED)",
			"brokers", cfg.Kafka.Brokers,
			"topic", cfg.Kafka.Topic,
			"client_id", cfg.Kafka.ClientID,
			"log_queue_size", cfg.Kafka.LogQueueSize,
			"log_batch_size", cfg.Kafka.LogBatchSize,
			"log_flush_interval", cfg.Kafka.LogFlushInterval.String(),
			"log_queue_full_timeout", cfg.Kafka.LogQueueFullTimeout.String(),
			"log_workers", cfg.Kafka.LogWorkers,
			"tls_enabled", cfg.Kafka.TLSEnabled,
			"tls_ca_cert", cfg.Kafka.TLSCACert,
			"sasl_mechanism", cfg.Kafka.SASLMechanism,
			"sasl_username", cfg.Kafka.SASLUsername,
			"sasl_password", saslPassword,
		)
	} else {
		logger.Info("kafka", "status", "DISABLED")
	}

	// OTEL config
	if cfg.OTEL.Enabled {
		logger.Info("otel (ENABLED)",
			"endpoint", cfg.OTEL.Endpoint,
			"protocol", cfg.OTEL.Protocol,
			"insecure", cfg.OTEL.Insecure,
			"service_name", cfg.OTEL.ServiceName,
			"logs_enabled", cfg.OTEL.LogsEnabled,
			"traces_enabled", cfg.OTEL.TracesEnabled,
			"trace_sample_ratio", cfg.OTEL.TraceSampleRatio,
		)
	} else {
		logger.Info("otel", "status", "DISABLED")
	}

	logger.Info("=== Configuration Ready ===")
}

// rpmToString converts RPM value to string, showing "unlimited" for -1
func rpmToString(rpm int) string {
	if rpm == -1 {
		return "unlimited (-1)"
	}
	return fmt.Sprintf("%d", rpm)
}

// tpmToString converts TPM value to string, showing "unlimited" for -1
func tpmToString(tpm int) string {
	if tpm == -1 {
		return "unlimited (-1)"
	}
	return fmt.Sprintf("%d", tpm)
}

// banDurationToString converts ban duration to readable string
func banDurationToString(d time.Duration) string {
	if d == 0 {
		return "permanent"
	}
	return d.String()
}

// convertMapToArgs converts a map[string]any to []any for logger.Info
// Maintains consistent key ordering for deterministic output
func convertMapToArgs(m map[string]any) []any {
	// Define preferred order of keys
	keyOrder := []string{
		"name", "type", "base_url", "auth_type", "api_key", "project_id", "location",
		"credentials_file", "credentials_json", "rpm", "tpm", "is_fallback",
	}

	args := make([]any, 0, len(m)*2)

	// Add keys in preferred order
	for _, key := range keyOrder {
		if val, exists := m[key]; exists {
			args = append(args, key, val)
		}
	}

	// Add any remaining keys not in preferred order
	addedKeys := make(map[string]bool)
	for _, key := range keyOrder {
		addedKeys[key] = true
	}
	for key, val := range m {
		if !addedKeys[key] {
			args = append(args, key, val)
		}
	}

	return args
}

// visionFallbackConfigured reports whether the vision_fallback section matters for
// this configuration: it was set explicitly, or a model declares supports_vision.
// Flags that only come from the database are not known here.
func visionFallbackConfigured(cfg *Config) bool {
	if cfg.VisionFallback.DescribeModel != "" ||
		(cfg.VisionFallback.Mode != "" && cfg.VisionFallback.Mode != VisionFallbackReject) {
		return true
	}
	for _, model := range cfg.Models {
		if model.SupportsVision != nil {
			return true
		}
	}
	return false
}
