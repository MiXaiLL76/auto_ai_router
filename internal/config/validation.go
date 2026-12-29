package config

import (
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/scope"
)

// Validate checks configuration and applies defaults in order, returning the first error.
func (c *Config) Validate() error {
	if err := c.validateFeatures(); err != nil {
		return err
	}
	if err := c.Server.validate(); err != nil {
		return err
	}
	if err := c.validateAccess(); err != nil {
		return err
	}
	if err := c.validateCredentials(); err != nil {
		return err
	}
	if err := c.validateModels(); err != nil {
		return err
	}
	return c.validateIntegrations()
}

func (c *Config) validateFeatures() error {
	if err := c.Moderation.validate(); err != nil {
		return err
	}
	if err := c.Video.Validate(); err != nil {
		return err
	}
	if err := c.YandexSearch.Validate(); err != nil {
		return err
	}
	if err := c.ImageDownload.Validate(); err != nil {
		return err
	}
	if err := c.VisionFallback.Validate(); err != nil {
		return err
	}
	if err := c.ProviderMessages.Validate(); err != nil {
		return err
	}
	if err := c.validateLoopGate(); err != nil {
		return err
	}
	if c.VisionFallback.Mode == VisionFallbackDescribe {
		for _, model := range c.Models {
			if model.Name == c.VisionFallback.DescribeModel && model.SupportsVision != nil && !*model.SupportsVision {
				return fmt.Errorf("vision_fallback.describe_model %q is declared supports_vision: false", model.Name)
			}
		}
	}
	return nil
}

func (c *Config) validateLoopGate() error {
	if err := c.LoopGate.Validate(); err != nil {
		return err
	}
	for _, cred := range c.Credentials {
		if err := cred.LoopGate.Validate("credential " + cred.Name + " loop_gate"); err != nil {
			return err
		}
	}
	for _, model := range c.Models {
		if err := model.LoopGate.Validate("model " + model.Name + " loop_gate"); err != nil {
			return err
		}
	}

	return c.validateLoopGateCombinations()
}

// validateLoopGateCombinations resolves the loop gate settings of every
// credential and model pair, so a credential or model override that is valid
// alone but not together with the inherited values (cut_min_ratio below the
// effective min_ratio) fails at startup instead of disabling the gate at
// request time. A model's loop_gate is looked up as at request time
// (models.Manager.GetLoopGateOverride): a model entry without a credential
// serves every credential, except one with its own entry for that model and a
// loop_gate of its own, which wins there.
func (c *Config) validateLoopGateCombinations() error {
	// model name -> credential ("" = every credential) -> the entry, the last
	// one winning as in the models manager.
	gates := make(map[string]map[string]ModelRPMConfig)
	var names []string
	for _, model := range c.Models {
		if model.LoopGate == nil {
			continue
		}
		if gates[model.Name] == nil {
			gates[model.Name] = make(map[string]ModelRPMConfig)
			names = append(names, model.Name)
		}
		gates[model.Name][model.Credential] = model
	}
	for _, cred := range c.Credentials {
		if _, err := c.LoopGate.Resolve(cred.Type, cred.LoopGate); err != nil {
			return fmt.Errorf("credential %s: %w", cred.Name, err)
		}
		for _, name := range names {
			model, ok := gates[name][cred.Name]
			if !ok {
				if model, ok = gates[name][""]; !ok {
					continue
				}
			}
			if _, err := c.LoopGate.Resolve(cred.Type, cred.LoopGate, model.LoopGate); err != nil {
				return fmt.Errorf("model %s on credential %s: %w", model.Name, cred.Name, err)
			}
		}
	}
	return nil
}

func (s *ServerConfig) validate() error {
	if s.Port <= 0 || s.Port > 65535 {
		return fmt.Errorf("invalid port: %d", s.Port)
	}

	if s.MaxBodySizeMB <= 0 {
		return fmt.Errorf("invalid max_body_size_mb: %d", s.MaxBodySizeMB)
	}

	if s.ResponseBodyMultiplier <= 0 {
		s.ResponseBodyMultiplier = 10
	}
	switch s.ResponseCompatibility {
	case "", "native":
		s.ResponseCompatibility = "native"
	case "litellm":
	default:
		return fmt.Errorf("invalid response_compatibility: %s (must be native or litellm)", s.ResponseCompatibility)
	}

	if s.ResponseHeaders.Mode == "" {
		s.ResponseHeaders.Mode = ResponseHeaderModePassthrough
	}
	if s.ResponseHeaders.Mode != ResponseHeaderModePassthrough && s.ResponseHeaders.Mode != ResponseHeaderModeAllowlist {
		return fmt.Errorf("response_headers.mode must be passthrough or allowlist, got %q", s.ResponseHeaders.Mode)
	}

	// -1 means unlimited timeout
	if s.RequestTimeout < 0 && s.RequestTimeout != -1 {
		return fmt.Errorf("invalid request_timeout: %v", s.RequestTimeout)
	}
	if err := validateDurationOverride("server.response_header_timeout", s.ResponseHeaderTimeout); err != nil {
		return err
	}
	if err := validateAttemptBudget("server.response_header_timeout", s.ResponseHeaderTimeout, s.RequestTimeout); err != nil {
		return err
	}
	if err := validateDurationOverride("server.first_token_timeout", s.FirstTokenTimeout); err != nil {
		return err
	}
	if err := validateAttemptBudget("server.first_token_timeout", s.FirstTokenTimeout, s.RequestTimeout); err != nil {
		return err
	}
	if err := validateAttemptBudgetSum("server", s.ResponseHeaderTimeout, s.FirstTokenTimeout, s.RequestTimeout); err != nil {
		return err
	}
	if err := validateLatencyBudget("server", s.CommitDeadline, s.AttemptReserve, s.RequestTimeout); err != nil {
		return err
	}

	// A non-positive interval would make the ticker panic; fall back to the default.
	if s.ModelPricesSyncInterval <= 0 {
		s.ModelPricesSyncInterval = DefaultModelPricesSyncInterval
	}

	// A non-positive timeout would cut every in-flight request on stop; fall back to the default.
	if s.ShutdownTimeout <= 0 {
		s.ShutdownTimeout = DefaultShutdownTimeout
	}

	switch s.LoggingLevel {
	case "":
		s.LoggingLevel = "info"
	case "info", "debug", "error":
	default:
		return fmt.Errorf("invalid logging_level: %s (must be info, debug, or error)", s.LoggingLevel)
	}

	// Validate master_key
	if s.MasterKey == "" {
		return fmt.Errorf("master_key is required")
	}

	// Validate and normalize default_models_rpm
	// -1 means unlimited RPM, 0 is treated as unlimited
	if s.DefaultModelsRPM == 0 {
		s.DefaultModelsRPM = -1 // Convert 0 to unlimited (-1)
	} else if s.DefaultModelsRPM < -1 {
		return fmt.Errorf("invalid default_models_rpm: %d (must be -1 for unlimited or positive number)", s.DefaultModelsRPM)
	}

	// ReadTimeout equals RequestTimeout (not configurable via YAML)
	s.ReadTimeout = s.RequestTimeout

	// Validate AnthropicDefaultMaxTokens (0 = use default of 32000)
	if s.AnthropicDefaultMaxTokens < 0 {
		return fmt.Errorf("invalid anthropic_default_max_tokens: %d (must be >= 0)", s.AnthropicDefaultMaxTokens)
	}

	// Validate MaxProviderRetries
	if s.MaxProviderRetries < 0 {
		return fmt.Errorf("invalid max_provider_retries: %d (must be >= 0)", s.MaxProviderRetries)
	}

	// Validate MaxFallbackAttempts (0 = use default of 5)
	if s.MaxFallbackAttempts < 0 {
		return fmt.Errorf("invalid max_fallback_attempts: %d (must be >= 0)", s.MaxFallbackAttempts)
	}
	if s.ImagePolicyCacheTTL != 0 && s.ImagePolicyCacheTTL < time.Millisecond {
		return fmt.Errorf("invalid image_policy_cache_ttl: %s (must be at least 1ms or zero for the default)", s.ImagePolicyCacheTTL)
	}
	if s.MaxConnectionLifetime < 0 {
		return fmt.Errorf("invalid max_connection_lifetime: %s (must be >= 0)", s.MaxConnectionLifetime)
	}
	if s.MaxInFlightRequests < 0 {
		return fmt.Errorf("invalid max_in_flight_requests: %d (must be >= 0, 0 = no cap)", s.MaxInFlightRequests)
	}
	if s.MaxConcurrentRealtimeSessions == 0 {
		s.MaxConcurrentRealtimeSessions = DefaultMaxConcurrentRealtimeSessions
	}
	if s.MaxConcurrentRealtimeSessions < -1 {
		return fmt.Errorf("invalid max_concurrent_realtime_sessions: %d (must be -1 for unlimited, 0 for default, or positive)", s.MaxConcurrentRealtimeSessions)
	}
	if s.RealtimeKeySessionLimit == 0 {
		s.RealtimeKeySessionLimit = DefaultRealtimeKeySessionLimit
	}
	if s.RealtimeKeySessionLimit < -1 {
		return fmt.Errorf("invalid realtime_key_session_limit: %d (must be -1 for unlimited, 0 for default, or positive)", s.RealtimeKeySessionLimit)
	}
	if s.RealtimeMaxFrameMB == 0 {
		s.RealtimeMaxFrameMB = DefaultRealtimeMaxFrameMB
	}
	if s.RealtimeMaxFrameMB < 1 || s.RealtimeMaxFrameMB > MaxRealtimeMaxFrameMB {
		return fmt.Errorf("invalid realtime_max_frame_mb: %d (must be positive, 0 for default, at most %d)", s.RealtimeMaxFrameMB, MaxRealtimeMaxFrameMB)
	}
	if s.RealtimeMaxMessagesPerSecond == 0 {
		s.RealtimeMaxMessagesPerSecond = DefaultRealtimeMaxMessagesPerSecond
	}
	if s.RealtimeMaxMessagesPerSecond < -1 || s.RealtimeMaxMessagesPerSecond > MaxRealtimeMaxMessagesPerSecond {
		return fmt.Errorf("invalid realtime_max_messages_per_second: %d (must be -1 for unlimited, 0 for default, or 1..%d)", s.RealtimeMaxMessagesPerSecond, MaxRealtimeMaxMessagesPerSecond)
	}
	if s.RealtimeMaxMBPerSecond == 0 {
		s.RealtimeMaxMBPerSecond = DefaultRealtimeMaxMBPerSecond
	}
	if s.RealtimeMaxMBPerSecond < -1 || s.RealtimeMaxMBPerSecond > MaxRealtimeMaxMBPerSecond {
		return fmt.Errorf("invalid realtime_max_mb_per_second: %d (must be -1 for unlimited, 0 for default, or 1..%d)", s.RealtimeMaxMBPerSecond, MaxRealtimeMaxMBPerSecond)
	}
	if s.RealtimeMaxSessionDuration == 0 {
		s.RealtimeMaxSessionDuration = DefaultRealtimeMaxSessionDuration
	}
	if s.RealtimeMaxSessionDuration < 0 {
		return fmt.Errorf("invalid realtime_max_session_duration: %s (must be positive or 0 for the default)", s.RealtimeMaxSessionDuration)
	}
	if s.RealtimeShutdownGrace == 0 {
		s.RealtimeShutdownGrace = DefaultRealtimeShutdownGrace
	}
	if s.RealtimeShutdownGrace < 0 {
		return fmt.Errorf("invalid realtime_shutdown_grace: %s (must be positive or 0 for the default)", s.RealtimeShutdownGrace)
	}
	if s.SessionStickyTTL < 0 {
		return fmt.Errorf("invalid session_sticky_ttl_minutes: %d (must be >= 0)", s.SessionStickyTTL)
	}

	// Validate IdleTimeout against WriteTimeout
	if s.IdleTimeout == 0 {
		s.IdleTimeout = s.WriteTimeout * 2
	}
	return nil
}

func (c *Config) validateAccess() error {
	if c.Fail2Ban.MaxAttempts <= 0 {
		return fmt.Errorf("invalid max_attempts: %d", c.Fail2Ban.MaxAttempts)
	}

	if len(c.Credentials) == 0 && !c.LiteLLMDB.Enabled {
		return fmt.Errorf("no credentials configured")
	}

	if err := ValidateOrganizationPolicies(c.OrganizationPolicies); err != nil {
		return err
	}
	return c.Fail2Ban.validateErrorCodeRules()
}

func (c *Fail2BanConfig) validateErrorCodeRules() error {
	if code, duplicate := duplicateErrorCode(c.ErrorCodeRules); duplicate {
		return fmt.Errorf("fail2ban: duplicate error_code_rules for code %d", code)
	}
	for name, override := range c.CredentialOverrides {
		if code, duplicate := duplicateErrorCode(override.ErrorCodeRules); duplicate {
			return fmt.Errorf("fail2ban: duplicate error_code_rules for code %d in credential_overrides[%s]", code, name)
		}
	}
	return nil
}

func duplicateErrorCode(rules []ErrorCodeRuleConfig) (int, bool) {
	seen := make(map[int]struct{}, len(rules))
	for _, rule := range rules {
		if _, duplicate := seen[rule.Code]; duplicate {
			return rule.Code, true
		}
		seen[rule.Code] = struct{}{}
	}
	return 0, false
}

func (c *Config) validateCredentials() error {
	routingIDs := make(map[string]string)
	for i := range c.Credentials {
		cred := &c.Credentials[i]
		if err := cred.validate(i); err != nil {
			return err
		}
		if err := validateDurationOverride("credential "+cred.Name+" response_header_timeout", cred.ResponseHeaderTimeout); err != nil {
			return err
		}
		if err := validateAttemptBudget("credential "+cred.Name+" response_header_timeout", cred.ResponseHeaderTimeout, c.Server.RequestTimeout); err != nil {
			return err
		}
		if err := validateDurationOverride("credential "+cred.Name+" attempt_timeout_ban", cred.AttemptTimeoutBan); err != nil {
			return err
		}
		if err := validateDurationOverride("credential "+cred.Name+" first_token_timeout", cred.FirstTokenTimeout); err != nil {
			return err
		}
		if err := validateAttemptBudget("credential "+cred.Name+" first_token_timeout", cred.FirstTokenTimeout, c.Server.RequestTimeout); err != nil {
			return err
		}
		if err := validateAttemptBudgetSum("credential "+cred.Name, cred.ResponseHeaderTimeout, cred.FirstTokenTimeout, c.Server.RequestTimeout); err != nil {
			return err
		}
		if err := validateLatencyBudget("credential "+cred.Name, cred.CommitDeadline, cred.AttemptReserve, c.Server.RequestTimeout); err != nil {
			return err
		}
		if cred.RoutingID != "" {
			if previous, ok := routingIDs[cred.RoutingID]; ok {
				return fmt.Errorf("credential %s: routing_id is already assigned to credential %s", cred.Name, previous)
			}
			routingIDs[cred.RoutingID] = cred.Name
		}
		// Share fallback priority normalization with DB credentials.
		cred.NormalizeFallbackPriority()
	}
	return nil
}

func (cred *CredentialConfig) validate(i int) error {
	if cred.Name == "" {
		return fmt.Errorf("credential %d: name is required", i)
	}

	if _, err := ParseProxyURL(cred.ProxyURL); err != nil {
		return fmt.Errorf("credential %s: %w", cred.Name, err)
	}

	// Validate provider type
	if !cred.Type.IsValid() {
		return fmt.Errorf("credential %s: invalid type: %s (must be 'openai', 'vertex-ai', 'gemini', 'anthropic', 'cometapi', 'proman', 'bedrock', 'proxy', 'air', or 'vllm')", cred.Name, cred.Type)
	}
	if cred.RoutingID != "" {
		if !scope.ValidCredentialRoutingID(cred.RoutingID) {
			return fmt.Errorf("credential %s: routing_id must be route- followed by 1 to 12 digits", cred.Name)
		}
		if cred.IsProxyLike() {
			return fmt.Errorf("credential %s: routing_id requires a direct credential", cred.Name)
		}
	}
	if cred.AuthType != "" && cred.AuthType != "bearer" && cred.AuthType != "x-api-key" {
		return fmt.Errorf("credential %s: invalid auth_type: %s (must be 'bearer' or 'x-api-key')", cred.Name, cred.AuthType)
	}
	if cred.InlineImageURLs && cred.Type != ProviderTypeOpenAI {
		return fmt.Errorf("credential %s: inline_image_urls is only supported for 'openai' type, got: %s", cred.Name, cred.Type)
	}
	if cred.OpenAIProtocol && cred.Type != ProviderTypeCometAPI {
		return fmt.Errorf("credential %s: openai_proto is only supported for 'cometapi' type, got: %s", cred.Name, cred.Type)
	}
	if cred.GoogleProtocol && cred.Type != ProviderTypeCometAPI {
		return fmt.Errorf("credential %s: google_proto is only supported for 'cometapi' type, got: %s", cred.Name, cred.Type)
	}
	if cred.OpenAIProtocol && cred.GoogleProtocol {
		return fmt.Errorf("credential %s: openai_proto and google_proto are mutually exclusive", cred.Name)
	}
	if cred.SystemOne && cred.EffectiveProviderType() != ProviderTypeOpenAI {
		return fmt.Errorf("credential %s: system_one needs an OpenAI-wire credential (openai, vllm), got: %s", cred.Name, cred.Type)
	}
	if err := validateCredentialRequestHeaders(cred.Name, cred.Type, cred.RequestHeaders); err != nil {
		return err
	}
	if err := validateCredentialResponseHeaders(cred.Name, cred.Type, cred.ResponseHeaders); err != nil {
		return err
	}
	if err := cred.validateProviderSettings(); err != nil {
		return err
	}
	if cred.RealtimeSessionLimit < -1 {
		return fmt.Errorf("credential %s: invalid realtime_session_limit: %d (must be -1 for unlimited, 0 for default, or positive)", cred.Name, cred.RealtimeSessionLimit)
	}

	return cred.validateLimits()
}

func (cred *CredentialConfig) validateProviderSettings() error {
	switch cred.Type {
	case ProviderTypeVertexAI:
		return cred.validateVertexSettings()
	case ProviderTypeProxy, ProviderTypeAIR, ProviderTypeVLLM:
		// Remote routers and vLLM can run without an API key.
	case ProviderTypeGemini:
		if cred.APIKey == "" {
			return fmt.Errorf("credential %s: api_key is required for gemini type", cred.Name)
		}
	default:
		if cred.APIKey == "" {
			return fmt.Errorf("credential %s: api_key is required", cred.Name)
		}
	}

	if cred.BaseURL == "" {
		switch cred.Type {
		case ProviderTypeProxy, ProviderTypeAIR, ProviderTypeVLLM, ProviderTypeGemini:
			return fmt.Errorf("credential %s: base_url is required for %s type", cred.Name, cred.Type)
		default:
			return fmt.Errorf("credential %s: base_url is required", cred.Name)
		}
	}
	return validateBaseURL(cred.Name, cred.BaseURL)
}

func (cred *CredentialConfig) validateVertexSettings() error {
	// For Vertex AI, project_id and location are required
	if cred.ProjectID == "" {
		return fmt.Errorf("credential %s: project_id is required for vertex-ai type", cred.Name)
	}
	if cred.Location == "" {
		return fmt.Errorf("credential %s: location is required for vertex-ai type", cred.Name)
	}
	// API Key is required for Vertex AI (Express Mode)
	if cred.APIKey == "" && cred.CredentialsFile == "" && cred.CredentialsJSON == "" {
		return fmt.Errorf("credential %s: api_key, credentials_file, or credentials_json is required for vertex-ai type", cred.Name)
	}
	// Validate credentials_file exists if provided
	if cred.CredentialsFile != "" {
		if _, err := os.Stat(cred.CredentialsFile); err != nil {
			return fmt.Errorf("credential %s: credentials_file does not exist or is not accessible: %w", cred.Name, err)
		}
	}
	return nil
}

func (cred *CredentialConfig) validateLimits() error {
	// -1 means unlimited RPM
	if cred.RPM <= 0 && !isUnlimited(cred.RPM) {
		return fmt.Errorf("credential %s: invalid rpm: %d (must be -1 for unlimited or positive number)", cred.Name, cred.RPM)
	}
	// TPM: 0 or -1 means unlimited, positive means limited
	if cred.TPM < -1 {
		return fmt.Errorf("credential %s: invalid tpm: %d (must be -1 or 0 for unlimited, or positive number)", cred.Name, cred.TPM)
	}
	// Weight: 0 means default (1), positive means a higher share. Negative is invalid.
	if cred.Weight < 0 {
		return fmt.Errorf("credential %s: invalid weight: %d (must be 0 for default or positive number)", cred.Name, cred.Weight)
	}
	if cred.FallbackPriority < 0 {
		return fmt.Errorf("credential %s: invalid fallback_priority: %d (must be >= 0)", cred.Name, cred.FallbackPriority)
	}
	if cred.IsFallback && cred.FallbackPriority > 0 {
		return fmt.Errorf("credential %s: invalid fallback_priority: fallback credentials cannot set fallback_priority", cred.Name)
	}
	if cred.Priority < 0 {
		return fmt.Errorf("credential %s: invalid priority: %d (must be >= 0)", cred.Name, cred.Priority)
	}
	if cred.Priority > 0 && cred.FallbackPriority > 0 {
		return fmt.Errorf("credential %s: invalid priority: cannot set both priority and fallback_priority", cred.Name)
	}
	if cred.IsFallback && cred.Priority > 0 && cred.Priority != FallbackPriorityGroup {
		return fmt.Errorf("credential %s: invalid priority: fallback credentials cannot set priority (always tried last, pinned to group %d)", cred.Name, FallbackPriorityGroup)
	}
	return nil
}

func (c *Config) validateModels() error {
	if err := c.validateServiceTiers(); err != nil {
		return err
	}
	for _, model := range c.Models {
		if model.Weight < 0 {
			return fmt.Errorf("model %s: invalid weight: %d (must be 0 for default or positive number)", model.Name, model.Weight)
		}
		if model.Priority != nil {
			if *model.Priority < 0 {
				return fmt.Errorf("model %s: invalid priority: %d (must be >= 0)", model.Name, *model.Priority)
			}
			if model.Credential != "" {
				for _, cred := range c.Credentials {
					if cred.Name == model.Credential && cred.IsFallback {
						return fmt.Errorf("model %s: invalid priority: fallback credential %s is always tried last and cannot set a priority", model.Name, model.Credential)
					}
				}
			}
		}
		label := "model " + model.Name
		if model.Credential != "" {
			label += " on credential " + model.Credential
		}
		if err := validateDurationOverride(label+" response_header_timeout", model.ResponseHeaderTimeout); err != nil {
			return err
		}
		if err := validateAttemptBudget(label+" response_header_timeout", model.ResponseHeaderTimeout, c.Server.RequestTimeout); err != nil {
			return err
		}
		if err := validateDurationOverride(label+" attempt_timeout_ban", model.AttemptTimeoutBan); err != nil {
			return err
		}
		if err := validateDurationOverride(label+" first_token_timeout", model.FirstTokenTimeout); err != nil {
			return err
		}
		if err := validateAttemptBudget(label+" first_token_timeout", model.FirstTokenTimeout, c.Server.RequestTimeout); err != nil {
			return err
		}
		if err := validateAttemptBudgetSum(label, model.ResponseHeaderTimeout, model.FirstTokenTimeout, c.Server.RequestTimeout); err != nil {
			return err
		}
		if err := validateLatencyBudget(label, model.CommitDeadline, model.AttemptReserve, c.Server.RequestTimeout); err != nil {
			return err
		}
		if err := c.validateEffectiveLatencyBudget(label, model); err != nil {
			return err
		}
	}

	// client_model_ids is an explicit product boundary. When present (including
	// an empty list), AIR must not infer public request identifiers from provider
	// backend names. Keep it exact and require compatibility aliases to resolve
	// into that advertised canonical set.
	if c.ClientModelIDs != nil {
		clientIDs := make(map[string]struct{}, len(c.ClientModelIDs))
		for _, modelID := range c.ClientModelIDs {
			if modelID == "" {
				return fmt.Errorf("client_model_ids must not contain an empty model ID")
			}
			if _, duplicate := clientIDs[modelID]; duplicate {
				return fmt.Errorf("client_model_ids contains duplicate model ID %q", modelID)
			}
			clientIDs[modelID] = struct{}{}
		}
		for label, aliases := range map[string]map[string]string{
			"public_model_alias":   c.PublicModelAlias,
			"accepted_model_alias": c.AcceptedModelAlias,
		} {
			for alias, target := range aliases {
				if _, exists := clientIDs[target]; !exists {
					return fmt.Errorf("%s %q targets %q outside client_model_ids", label, alias, target)
				}
				if _, collision := clientIDs[alias]; collision {
					return fmt.Errorf("%s %q collides with client_model_ids", label, alias)
				}
			}
		}
	}
	return nil
}

// validateDurationOverride enforces the shared sentinel convention for the
// layered duration overrides: 0 inherits the next level, DurationOptOut (-1s)
// explicitly disables the override, and any other negative value is a typo
// (e.g. -999999s) that would otherwise pass silently. This is deliberately
// narrower than request_timeout's -1 = unlimited convention: here a negative
// value means "off", not "unbounded".
func validateDurationOverride(field string, value time.Duration) error {
	if value < 0 && value != DurationOptOut {
		return fmt.Errorf("%s: %v is invalid (use 0 to inherit or -1s to disable)", field, value)
	}
	return nil
}

// validateAttemptBudget rejects a positive per-attempt budget (response
// headers or first token) that can never fire because the enclosing request
// timeout expires first. A request timeout <= 0 means unlimited (or the -1
// sentinel), so there is nothing to compare against.
func validateAttemptBudget(field string, value, requestTimeout time.Duration) error {
	if value > 0 && requestTimeout > 0 && value > requestTimeout {
		return fmt.Errorf("%s: %v exceeds request_timeout %v, so it can never fire", field, value, requestTimeout)
	}
	return nil
}

// validateAttemptBudgetSum rejects a response-header budget and a first-token
// budget that cannot both fit inside request_timeout. They run sequentially
// within one attempt (headers first, then the wait for the first token), so
// their sum is the attempt's worst case; a sum above request_timeout means one
// of them can never fire in a configuration that uses both. A negative value
// is an explicit opt-out and a non-positive request_timeout means unlimited,
// so both are skipped.
func validateAttemptBudgetSum(field string, headerBudget, firstTokenBudget, requestTimeout time.Duration) error {
	if headerBudget <= 0 || firstTokenBudget <= 0 || requestTimeout <= 0 {
		return nil
	}
	if headerBudget+firstTokenBudget > requestTimeout {
		return fmt.Errorf("%s: response_header_timeout %v + first_token_timeout %v exceeds request_timeout %v, so one of them can never fire", field, headerBudget, firstTokenBudget, requestTimeout)
	}
	return nil
}

// validateLatencyBudget checks the cross-field rules of a model's commit
// latency budget: commit_deadline and attempt_reserve. Each is a positive
// opt-in budget (negative other than the -1s opt-out is rejected), and
// commit_deadline must fit inside request_timeout or it could never fire.
// attempt_reserve may be set at one level while the commit_deadline it reserves
// from is inherited from another, so the two cannot always be compared here --
// an reserve with no effective commit_deadline is a no-op at enforcement. But
// when both are set at the same level, reserve must be strictly below commit:
// a reserve >= commit would leave a first attempt no budget at all.
func validateLatencyBudget(field string, commit, reserve, requestTimeout time.Duration) error {
	if err := validateDurationOverride(field+" commit_deadline", commit); err != nil {
		return err
	}
	if err := validateDurationOverride(field+" attempt_reserve", reserve); err != nil {
		return err
	}
	if err := validateAttemptBudget(field+" commit_deadline", commit, requestTimeout); err != nil {
		return err
	}
	if commit > 0 && reserve >= commit {
		return fmt.Errorf("%s attempt_reserve %v must be less than commit_deadline %v, or no attempt could run", field, reserve, commit)
	}
	return nil
}

// resolveLayeredDuration mirrors the runtime resolveDurationOverride used by
// the proxy: the first non-zero value wins along model -> credential -> server.
// A DurationOptOut (-1s) is non-zero and therefore an explicit opt-out, exactly
// as at runtime.
func resolveLayeredDuration(modelValue, credentialValue, fallback time.Duration) time.Duration {
	if modelValue != 0 {
		return modelValue
	}
	if credentialValue != 0 {
		return credentialValue
	}
	return fallback
}

// validateEffectiveLatencyBudget compares attempt_reserve with commit_deadline
// AFTER resolving both across config levels (model -> credential -> server).
// validateLatencyBudget only catches a reserve >= commit conflict when both are
// set at the same level; a model-level attempt_reserve with an inherited
// credential- or server-level commit_deadline slips through and, at runtime,
// leaves the reserve gate no room to ever start a retry (silently disabling
// multi-attempt fallback). Resolving the layered values here turns that silent
// misconfiguration into a startup error. Either value <= 0 means "not active"
// (no commit budget, or nothing reserved), so nothing is compared.
func (c *Config) validateEffectiveLatencyBudget(label string, model ModelRPMConfig) error {
	var credentialCommit, credentialReserve time.Duration
	if model.Credential != "" {
		for i := range c.Credentials {
			if c.Credentials[i].Name == model.Credential {
				credentialCommit = c.Credentials[i].CommitDeadline
				credentialReserve = c.Credentials[i].AttemptReserve
				break
			}
		}
	}
	effectiveCommit := resolveLayeredDuration(model.CommitDeadline, credentialCommit, c.Server.CommitDeadline)
	effectiveReserve := resolveLayeredDuration(model.AttemptReserve, credentialReserve, c.Server.AttemptReserve)
	if effectiveCommit > 0 && effectiveReserve > 0 && effectiveReserve >= effectiveCommit {
		return fmt.Errorf("%s attempt_reserve %v must be less than commit_deadline %v after applying model/credential/server overrides, or no attempt could run", label, effectiveReserve, effectiveCommit)
	}
	return nil
}

func (c *Config) validateIntegrations() error {
	if c.Redis.Enabled && len(c.Redis.InitAddresses) == 0 {
		return fmt.Errorf("redis.addresses is required when redis is enabled")
	}
	if err := c.OTEL.validate(); err != nil {
		return err
	}
	if c.Moderation.Enabled && !c.LiteLLMDB.Enabled {
		return fmt.Errorf("moderation requires litellm_db.enabled")
	}
	if c.Moderation.Enabled && c.Moderation.Mode == ModerationObserve && (!c.Kafka.Enabled || !c.Kafka.RouterResponses.Enabled) {
		return fmt.Errorf("moderation observe mode requires kafka.enabled and kafka.router_responses.enabled")
	}
	if err := c.LiteLLMDB.validate(); err != nil {
		return err
	}
	if err := c.Kafka.validate(); err != nil {
		return err
	}
	if err := c.Kafka.validateAuxiliaryTopics(); err != nil {
		return err
	}

	if !c.Kafka.Enabled && c.LiteLLMDB.DisableSpendLogsWrite {
		return fmt.Errorf("invalid config: litellm_db.disable_spend_logs_write=true requires kafka.enabled=true, otherwise spend logs are lost entirely")
	}
	return nil
}

func (c *OTELConfig) validate() error {
	if !c.Enabled {
		return nil
	}
	if c.Protocol != "grpc" && c.Protocol != "http" {
		return fmt.Errorf("otel.protocol must be 'grpc' or 'http', got: %s", c.Protocol)
	}
	if c.Endpoint == "" {
		return fmt.Errorf("otel.endpoint is required when otel is enabled")
	}
	if c.TraceSampleRatio < 0 || c.TraceSampleRatio > 1 {
		return fmt.Errorf("otel.trace_sample_ratio must be in [0.0, 1.0], got: %f", c.TraceSampleRatio)
	}
	return nil
}

func (c *LiteLLMDBConfig) validate() error {
	// The air_* sync loop only starts inside the "DB module enabled" branch
	// of main.go: without litellm_db.enabled, sync_config would parse fine
	// and do nothing, silently.
	if c.SyncConfig && !c.Enabled {
		return fmt.Errorf("litellm_db.sync_config requires litellm_db.enabled=true")
	}
	if !c.Enabled {
		return nil
	}
	if c.DatabaseURL == "" {
		return fmt.Errorf("litellm_db.database_url is required when enabled")
	}
	if !strings.HasPrefix(c.DatabaseURL, "postgres://") && !strings.HasPrefix(c.DatabaseURL, "postgresql://") {
		return fmt.Errorf("litellm_db.database_url must start with postgres:// or postgresql://, got: %s", c.DatabaseURL)
	}
	if c.EnforceBudgetReservation && c.BudgetReservationTTL <= 0 {
		return fmt.Errorf("litellm_db.budget_reservation_ttl must be positive when budget reservation is enabled")
	}
	if c.EnforceBudgetReservation && c.DefaultEstimatedCompletionTokens <= 0 {
		return fmt.Errorf("litellm_db.default_estimated_completion_tokens must be positive when budget reservation is enabled")
	}
	if c.LogWorkers <= 0 {
		return fmt.Errorf("litellm_db.log_workers must be positive, got: %d", c.LogWorkers)
	}
	if c.LogQueueFullTimeout < 0 {
		return fmt.Errorf("litellm_db.log_queue_full_timeout must not be negative, got: %s", c.LogQueueFullTimeout)
	}
	return nil
}

func (c *KafkaConfig) validate() error {
	if !c.Enabled {
		return nil
	}
	if len(c.Brokers) == 0 {
		return fmt.Errorf("kafka.brokers is required when kafka is enabled")
	}
	if c.Topic == "" {
		return fmt.Errorf("kafka.topic is required when kafka is enabled")
	}
	if c.LogQueueSize <= 0 {
		return fmt.Errorf("kafka.log_queue_size must be positive, got: %d", c.LogQueueSize)
	}
	if c.LogBatchSize <= 0 {
		return fmt.Errorf("kafka.log_batch_size must be positive, got: %d", c.LogBatchSize)
	}
	if c.LogFlushInterval <= 0 {
		return fmt.Errorf("kafka.log_flush_interval must be positive, got: %s", c.LogFlushInterval)
	}
	if c.LogWorkers <= 0 {
		return fmt.Errorf("kafka.log_workers must be positive, got: %d", c.LogWorkers)
	}
	switch c.SASLMechanism {
	case "", "PLAIN", "SCRAM-SHA-256", "SCRAM-SHA-512":
	default:
		return fmt.Errorf("kafka.sasl_mechanism unsupported, got: %s", c.SASLMechanism)
	}
	if c.SASLMechanism != "" && (c.SASLUsername == "" || c.SASLPassword == "") {
		return fmt.Errorf("kafka.sasl_username and kafka.sasl_password are required when kafka.sasl_mechanism is set")
	}
	return nil
}

func (c *KafkaConfig) validateAuxiliaryTopics() error {
	if c.RawBodies.AllowScopedCapture && (!c.RawBodies.Enabled || !c.RawBodies.StoreRawBody) {
		return fmt.Errorf("kafka.raw_bodies.allow_scoped_capture requires kafka.raw_bodies.enabled=true and store_raw_body=true")
	}
	if c.RawBodies.Enabled {
		if !c.Enabled {
			return fmt.Errorf("kafka.raw_bodies.enabled requires kafka.enabled=true")
		}
		if c.RawBodies.Topic == "" {
			return fmt.Errorf("kafka.raw_bodies.topic is required when kafka.raw_bodies is enabled")
		}
		if c.RawBodies.Topic == c.Topic {
			return fmt.Errorf("kafka.raw_bodies.topic must differ from kafka.topic")
		}
	}

	if c.RouterResponses.Enabled {
		if !c.Enabled {
			return fmt.Errorf("kafka.router_responses.enabled requires kafka.enabled=true")
		}
		if c.RouterResponses.Topic == "" {
			return fmt.Errorf("kafka.router_responses.topic is required when kafka.router_responses is enabled")
		}
		// Its own topic, distinct from the spend-log topic and from the
		// raw-bodies topic: the three carry different streams with different
		// retention, and a shared topic would mix a response body into the
		// spend log (which is billed on and kept for years).
		if c.RouterResponses.Topic == c.Topic {
			return fmt.Errorf("kafka.router_responses.topic must differ from kafka.topic")
		}
		if c.RouterResponses.Topic == c.RawBodies.Topic {
			return fmt.Errorf("kafka.router_responses.topic must differ from kafka.raw_bodies.topic")
		}
	}
	return nil
}
