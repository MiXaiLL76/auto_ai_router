package proxy

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/config"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
)

const (
	thinkingModeAdaptive    = "adaptive"
	thinkingModeDisabled    = "disabled"
	thinkingModeEnabled     = "enabled"
	thinkingModeUnknown     = "unknown"
	thinkingModeUnspecified = "unspecified"
)

func (p *Proxy) reasoningOnlyExclusions(reasoningRequested bool) map[string]bool {
	if reasoningRequested {
		return nil
	}

	excluded := make(map[string]bool)
	for _, cred := range p.balancer.GetCredentialsSnapshot() {
		if cred.ReasoningOnly {
			excluded[cred.Name] = true
			monitoring.CredentialSelectionRejected.WithLabelValues("reasoning_required").Inc()
		}
	}
	return excluded
}

// Exclude incompatible explicit profiles before the balancer can charge their
// quota. Other validators and implicit profiles still run on the selected
// credential.
func (p *Proxy) incompatibleReasoningProfiles(
	logCtx *RequestLogContext,
	body []byte,
	modelID string,
	api anthropicconv.RequestAPI,
	exclude map[string]bool,
) ([]string, error) {
	if p.modelManager == nil || !p.modelManager.HasReasoningProfile(modelID) || logCtx.IsSystemOne {
		return nil, nil
	}
	var pinnedCredential string
	if routing := nativeWSRoutingFromContext(logCtx.Context()); routing != nil {
		pinnedCredential = routing.credential
	}
	fault := validateReasoningProfile(body, "", api, logCtx.clientServiceTiers, true)
	if !isClientRequestFault(fault) {
		return nil, nil
	}

	hasCompatible := false
	incompatible := p.balancer.CredentialNamesMatching(func(cred *config.CredentialConfig) bool {
		if (pinnedCredential != "" && cred.Name != pinnedCredential) ||
			exclude[cred.Name] || !cred.VisibleTo(logCtx.Scope) ||
			!p.modelManager.HasModelScoped(cred.Name, modelID, logCtx.Scope) {
			return false
		}
		if p.modelManager.GetReasoningProfile(modelID, cred.Name) != config.ReasoningProfileNativeAdaptive {
			hasCompatible = true
			return false
		}
		mapped := p.mapNativeAdaptiveEffort(body, modelID, cred, api)
		if !bytes.Equal(mapped, body) && validateReasoningProfile(mapped, "", api, logCtx.clientServiceTiers, true) == nil {
			hasCompatible = true
			return false
		}
		return true
	})
	if len(incompatible) != 0 && !hasCompatible {
		return nil, fault
	}
	return incompatible, nil
}

// mapNativeAdaptiveEffort works on the client's API shape so route validation
// and conversion see the same effort, including when Messages is passed through.
func (p *Proxy) mapNativeAdaptiveEffort(body []byte, model string, cred *config.CredentialConfig, api anthropicconv.RequestAPI) []byte {
	if cred.IsProxyLike() {
		return body
	}
	effortMap := p.modelManager.GetReasoningEffortMap(model, cred.Name)
	if effortMap.IsEmpty() {
		return body
	}
	switch api {
	case anthropicconv.MessagesAPI:
		return openai.MapReasoningEffortFields(body, effortMap.Resolve, "output_config.effort", "thinking.effort")
	case anthropicconv.ResponsesAPI:
		return openai.MapReasoningEffortFields(body, effortMap.Resolve, "reasoning.effort", "chat_template_kwargs.reasoning_effort")
	default:
		return openai.MapReasoningEffortFields(body, effortMap.Resolve, "reasoning_effort",
			"reasoning.effort", "extra_body.reasoning.effort", "thinking.effort", "extra_body.thinking.effort",
			"chat_template_kwargs.reasoning_effort")
	}
}

func reasoningRequestAPI(path string, isResponsesAPI bool) anthropicconv.RequestAPI {
	if path == "/v1/messages" {
		return anthropicconv.MessagesAPI
	}
	if isResponsesAPI {
		return anthropicconv.ResponsesAPI
	}
	return anthropicconv.ChatAPI
}

func validateReasoningProfile(body []byte, model string, api anthropicconv.RequestAPI, clientTiers []string, nativeAdaptive bool) error {
	if err := anthropicconv.ValidateThinkingControls(body, model, api, nativeAdaptive); err != nil {
		return err
	}
	for _, tier := range clientTiers {
		if err := anthropicconv.ValidateServiceTier(tier, model, nativeAdaptive); err != nil {
			return err
		}
	}
	return nil
}

func requestUsesReasoning(body []byte) bool {
	requested, _ := requestReasoning(body)
	return requested
}

func requestReasoning(body []byte) (bool, string) {
	requested, source, _ := requestReasoningDetails(body)
	return requested, source
}

func requestReasoningDetails(body []byte) (bool, string, string) {
	if !bytes.Contains(body, []byte("reasoning")) &&
		!bytes.Contains(body, []byte("thinking")) &&
		bytes.IndexByte(body, '\\') < 0 {
		return false, "", thinkingModeUnspecified
	}
	var request map[string]interface{}
	if json.Unmarshal(body, &request) != nil {
		return false, "", thinkingModeUnspecified
	}
	requested, source := mapReasoningSource(request, "")
	return requested, source, mapThinkingMode(request)
}

func mapThinkingMode(fields map[string]interface{}) string {
	if value, ok := fields["thinking"]; ok {
		return normalizeThinkingMode(value)
	}
	if nested, ok := fields["extra_body"].(map[string]interface{}); ok {
		return mapThinkingMode(nested)
	}
	return thinkingModeUnspecified
}

func normalizeThinkingMode(value interface{}) string {
	if fields, ok := value.(map[string]interface{}); ok {
		value, ok = fields["type"]
		if !ok {
			return thinkingModeUnknown
		}
	}
	kind, ok := value.(string)
	if !ok {
		return thinkingModeUnknown
	}
	switch strings.ToLower(strings.TrimSpace(kind)) {
	case thinkingModeAdaptive:
		return thinkingModeAdaptive
	case thinkingModeDisabled, "between_tools": // Sonnet 5.5's "disabled"
		return thinkingModeDisabled
	case thinkingModeEnabled:
		return thinkingModeEnabled
	default:
		return thinkingModeUnknown
	}
}

func mapReasoningSource(fields map[string]interface{}, prefix string) (bool, string) {
	if value, ok := fields["reasoning_effort"]; ok && reasoningValueEnabled(value) {
		return true, prefix + "reasoning_effort"
	}
	if value, ok := fields["reasoning"]; ok && reasoningValueEnabled(value) {
		return true, prefix + "reasoning"
	}
	if value, ok := fields["thinking"]; ok && reasoningValueEnabled(value) {
		return true, prefix + "thinking"
	}
	// Gemini's camelCase spellings are accepted by the Gemini converter too.
	for _, key := range []string{"thinking_budget", "thinkingBudget"} {
		if value, ok := fields[key]; ok && reasoningBudgetEnabled(value) {
			return true, prefix + key
		}
	}
	for _, key := range []string{"thinking_level", "thinkingLevel"} {
		if value, ok := fields[key]; ok && reasoningValueEnabled(value) {
			return true, prefix + key
		}
	}
	if requested, source := thinkingConfigReasoningSource(fields, prefix); requested {
		return true, source
	}
	if nested, ok := fields["extra_body"].(map[string]interface{}); ok {
		if requested, source := mapReasoningSource(nested, prefix+"extra_body."); requested {
			return true, source
		}
		// The Gemini converter also reads extra_body.generation_config.thinking_config.
		if gc, ok := nested["generation_config"].(map[string]interface{}); ok {
			if requested, source := thinkingConfigReasoningSource(gc, prefix+"extra_body.generation_config."); requested {
				return true, source
			}
		}
	}
	return false, ""
}

// thinkingConfigReasoningSource checks fields' thinking_config / thinkingConfig.
func thinkingConfigReasoningSource(fields map[string]interface{}, prefix string) (bool, string) {
	for _, key := range []string{"thinking_config", "thinkingConfig"} {
		if nested, ok := fields[key].(map[string]interface{}); ok {
			if requested, source := mapReasoningSource(nested, prefix+key+"."); requested {
				return true, source
			}
		}
	}
	return false, ""
}

func reasoningValueEnabled(value interface{}) bool {
	switch typed := value.(type) {
	case string:
		return reasoningStringEnabled(typed)
	case bool:
		return typed
	case float64:
		return typed != 0
	case map[string]interface{}:
		if effort, ok := typed["effort"]; ok {
			if effort != nil {
				return reasoningValueEnabled(effort)
			}
		}
		if kind, ok := typed["type"]; ok {
			if kind != nil {
				return reasoningValueEnabled(kind)
			}
		}
		if budget, ok := typed["budget_tokens"]; ok {
			return reasoningBudgetEnabled(budget)
		}
		if budget, ok := typed["thinking_budget"]; ok {
			return reasoningBudgetEnabled(budget)
		}
		if level, ok := typed["thinking_level"]; ok {
			return reasoningValueEnabled(level)
		}
		return len(typed) > 0
	default:
		return false
	}
}

func reasoningBudgetEnabled(value interface{}) bool {
	switch typed := value.(type) {
	case float64:
		return typed != 0
	case string:
		budget, err := strconv.ParseFloat(strings.TrimSpace(typed), 64)
		return err == nil && budget != 0
	default:
		return false
	}
}

func reasoningStringEnabled(value string) bool {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "0", "false", "none", "disable", "disabled", "off", "between_tools":
		return false
	default:
		return true
	}
}
