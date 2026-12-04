package anthropic

import (
	"encoding/json"
	"regexp"
	"strconv"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

const minTextTokensWithThinking = 1024

// thinkingBindingBeta lets a request carry thinking.block_binding (without it the
// API rejects the field) and adds input_transformations to the response.
const thinkingBindingBeta = "thinking-binding-controls-2026-08-01"

var claudeVersionPattern = regexp.MustCompile(`claude-(opus|sonnet|haiku|fable)-([0-9]+)(?:[.-]([0-9]+))?`)

// claudeVersion parses the family and version out of a Claude model ID under any
// provider spelling (claude-sonnet-5-5, us.anthropic.claude-opus-4-7-v1:0,
// policy/claude-sonnet-5.5, claude-opus-5@20260101). minor is -1 when the ID has
// none: a trailing number longer than two digits is a date suffix. Mythos IDs carry
// no version and do not match.
func claudeVersion(model string) (family string, major, minor int, ok bool) {
	match := claudeVersionPattern.FindStringSubmatch(strings.ToLower(model))
	if match == nil {
		return "", 0, 0, false
	}
	major, err := strconv.Atoi(match[2])
	if err != nil {
		return "", 0, 0, false
	}
	minor = -1
	if len(match[3]) > 0 && len(match[3]) <= 2 {
		minor, _ = strconv.Atoi(match[3])
	}
	return match[1], major, minor, true
}

// IsKnownClaudeModel reports whether model is a versioned opus / sonnet / haiku / fable
// ID under any provider spelling, or Mythos (its IDs carry no version). Older IDs that
// put the version first (claude-3-haiku) are not matched.
func IsKnownClaudeModel(model string) bool {
	if strings.Contains(strings.ToLower(model), "mythos") {
		return true
	}
	_, _, _, ok := claudeVersion(model)
	return ok
}

// thinkingOffMode is how a model runs without extended thinking.
type thinkingOffMode int

const (
	// thinkingOffWhenOmitted: no thinking unless asked for; "disabled" is accepted too
	// (Claude 4.x and older, and any non-Claude model behind a gateway).
	thinkingOffWhenOmitted thinkingOffMode = iota
	// thinkingOffDisabled: thinks when thinking is omitted; "disabled" turns it off.
	thinkingOffDisabled
	// thinkingOffDisabledUpToHigh: as thinkingOffDisabled, at effort high or below
	// only (Claude Opus 5, Claude Haiku 5.5).
	thinkingOffDisabledUpToHigh
	// thinkingOffBetweenTools: rejects "disabled" and takes "between_tools", at effort
	// high or below only (Claude Sonnet 5.5).
	thinkingOffBetweenTools
	// thinkingAlwaysOn: thinking can't be turned off, "disabled" is a 400 at any effort
	// (Claude Opus 5.5, Fable, Mythos, and the native adaptive models).
	thinkingAlwaysOn
)

// IsNativeAdaptiveModel reports whether model is a non-Claude model that takes adaptive
// thinking controls as they are: thinking.type "adaptive", or no
// thinking field, which means the same, with output_config.effort "low" to "max" and the
// model's own default effort when none is sent. It always thinks, has no budget_tokens
// form, and answers "disabled", effort "none" and a service tier with a 400.
func IsNativeAdaptiveModel(model string, nativeAdaptive ...bool) bool {
	return converterutil.IsNativeAdaptiveModel(model, nativeAdaptive...)
}

// nativeAdaptiveEfforts are the output_config.effort values a native adaptive model takes.
var nativeAdaptiveEfforts = map[string]bool{"low": true, "medium": true, "high": true, "xhigh": true, "max": true}

// ValidateThinkingControls rejects the thinking settings a native adaptive model (see
// IsNativeAdaptiveModel) answers with a 400: thinking off (thinking.type "disabled", or
// an effort of "none"), any other thinking type than "adaptive", and an effort outside
// "low" to "max" (Chat and Responses may also send "minimal", converted to "low").
// Upstream 400 bodies reach the client masked and are retried on other credentials, so
// the router answers these itself. body is the client request in the api shape.
func ValidateThinkingControls(body []byte, model string, api RequestAPI, nativeAdaptive ...bool) error {
	if !IsNativeAdaptiveModel(model, nativeAdaptive...) {
		return nil
	}
	var request struct {
		Thinking        interface{}            `json:"thinking"`
		ReasoningEffort interface{}            `json:"reasoning_effort"`
		Reasoning       interface{}            `json:"reasoning"`
		OutputConfig    interface{}            `json:"output_config"`
		ExtraBody       map[string]interface{} `json:"extra_body"`
	}
	if json.Unmarshal(body, &request) != nil {
		return nil // malformed: fails later with its own error
	}
	// Every effort the request carries is checked, whichever of them the converter
	// ends up using.
	var thinking interface{}
	var efforts []string
	var effortParam string
	switch api {
	case MessagesAPI:
		thinking = request.Thinking
		efforts, effortParam = []string{reasoningObjectEffort(request.OutputConfig)}, "output_config.effort"
	case ResponsesAPI:
		// The Responses converter reads no thinking field.
		efforts, effortParam = []string{reasoningObjectEffort(request.Reasoning)}, "reasoning.effort"
	default:
		// The same sources as OpenAIToAnthropic.
		thinking = request.ExtraBody["thinking"]
		if request.Thinking != nil {
			thinking = request.Thinking
		}
		effort, _ := request.ReasoningEffort.(string)
		efforts = []string{effort, reasoningObjectEffort(request.ExtraBody["reasoning"]), reasoningObjectEffort(request.Reasoning)}
		effortParam = "reasoning_effort"
	}
	if thinkingMap, ok := thinking.(map[string]interface{}); ok {
		switch thinkingType, _ := thinkingMap["type"].(string); thinkingType {
		case "", "adaptive":
		case "disabled", "between_tools":
			return converterutil.NewRequestValidationError("thinking.type",
				`this model always thinks and does not support thinking.type "`+thinkingType+`": omit thinking or use "adaptive", and lower the effort to think less`)
		default:
			return converterutil.NewRequestValidationError("thinking.type",
				`this model supports only thinking.type "adaptive" (no budget_tokens): set the depth with the effort, "low", "medium", "high", "xhigh" or "max"`)
		}
		effort, _ := thinkingMap["effort"].(string)
		efforts = append(efforts, effort)
	}
	for _, effort := range efforts {
		switch {
		case effort == "", nativeAdaptiveEfforts[effort], effort == "minimal" && api != MessagesAPI:
		case reasoningEffortOff(effort):
			return converterutil.NewRequestValidationError(effortParam,
				`this model always thinks and does not support effort "`+effort+`": use "low" for the least thinking`)
		default:
			return converterutil.NewRequestValidationError(effortParam,
				`unsupported effort "`+effort+`": use "low", "medium", "high", "xhigh" or "max"`)
		}
	}
	return nil
}

// ValidateServiceTier rejects a client service_tier that asks a native adaptive model
// (see IsNativeAdaptiveModel) for another tier than the standard one: it has none, and
// the router strips client service tiers, so the request would run at the standard
// tier without a word.
func ValidateServiceTier(tier, model string, nativeAdaptive ...bool) error {
	return converterutil.ValidateServiceTier(tier, model, nativeAdaptive...)
}

func thinkingOffModeFor(model string, nativeAdaptive ...bool) thinkingOffMode {
	if strings.Contains(strings.ToLower(model), "mythos") || IsNativeAdaptiveModel(model, nativeAdaptive...) {
		return thinkingAlwaysOn
	}
	family, major, minor, ok := claudeVersion(model)
	switch {
	case !ok || major < 5:
		return thinkingOffWhenOmitted
	case family == "fable", family == "opus" && major == 5 && minor == 5:
		return thinkingAlwaysOn
	case family == "sonnet" && major == 5 && minor == 5:
		return thinkingOffBetweenTools
	case family == "opus" && major == 5 && minor <= 0, family == "haiku" && major == 5 && minor == 5:
		return thinkingOffDisabledUpToHigh
	default:
		return thinkingOffDisabled
	}
}

// thinkingOff is the explicit "no extended thinking" config for model at effort, or nil
// when the model can't run without thinking there (the request then omits thinking and
// the model runs adaptive): Opus 5.5, Fable and Mythos never can; Sonnet 5.5, Opus 5 and
// Haiku 5.5 not above effort high. Sonnet 5.5 rejects "disabled" and takes
// "between_tools" in its place.
func thinkingOff(model, effort string, nativeAdaptive ...bool) *AnthropicThinking {
	aboveHigh := effort == "xhigh" || effort == "max"
	switch thinkingOffModeFor(model, nativeAdaptive...) {
	case thinkingAlwaysOn:
		return nil
	case thinkingOffBetweenTools:
		if aboveHigh {
			return nil
		}
		return &AnthropicThinking{Type: "between_tools"}
	case thinkingOffDisabledUpToHigh:
		if aboveHigh {
			return nil
		}
	}
	return &AnthropicThinking{Type: "disabled"}
}

// thinksByDefault reports whether model runs adaptive thinking when a request omits
// thinking (Claude 5 models), unlike Claude 4.x, where omitting it means no thinking.
func thinksByDefault(model string) bool {
	return thinkingOffModeFor(model) != thinkingOffWhenOmitted
}

// ThinksByDefault reports whether model runs adaptive thinking when a request
// omits thinking.
//
// Exported for the OpenAI-wire request path (see converter.RequestFrom): a
// provider that speaks the OpenAI wire protocol but fronts a Claude model
// needs to be told to turn thinking off in Anthropic's own words, because
// "reasoning_effort": "none" does not mean that to such a provider.
//
// The companion "is this effort an off-request" check lives in the openai
// package, which this one imports -- so it cannot be shared back the other
// way without an import cycle.
func ThinksByDefault(model string) bool {
	return thinksByDefault(model)
}

// reasoningEffortOff reports whether an OpenAI reasoning effort asks for no reasoning.
func reasoningEffortOff(effort string) bool {
	switch effort {
	case "none", "disable", "disabled", "off":
		return true
	}
	return false
}

// mapThinkingConfig maps OpenAI thinking / reasoning_effort parameters to an Anthropic
// ThinkingConfig (and optional OutputConfig for Claude 4+ adaptive thinking).
//
// Priority:
//  1. Anthropic-style thinking param: {"type": "enabled"/"adaptive", ...}
//  2. OpenAI reasoning_effort string → mapped accordingly
//
// Claude 3.x: returns (*AnthropicThinking{Type:"enabled", BudgetTokens:N}, nil)
// Claude 4+:  returns (*AnthropicThinking{Type:"adaptive"}, *AnthropicOutputConfig{Effort:E}),
// with a nil OutputConfig when no effort was given, so the model default applies.
// Claude Sonnet 5.5 asked for no thinking: returns (*AnthropicThinking{Type:"between_tools"}, nil).
func mapThinkingConfig(thinking interface{}, reasoningEffort string, modelName string, nativeAdaptive ...bool) (*AnthropicThinking, *AnthropicOutputConfig) {
	adaptive := isAdaptiveThinkingModel(modelName, nativeAdaptive...)
	mode := thinkingOffModeFor(modelName, nativeAdaptive...)
	betweenTools := mode == thinkingOffBetweenTools
	// disabledUpToHigh models (Claude Haiku 5.5, Claude Opus 5) take an
	// explicit "disabled" to turn thinking off, but only up to effort high.
	// They are also adaptive, so omitting the thinking field makes them
	// THINK BY DEFAULT -- which is why "disabled" has to reach them as an
	// explicit field rather than as no field at all.
	disabledUpToHigh := mode == thinkingOffDisabledUpToHigh

	if thinking != nil {
		if thinkingMap, ok := thinking.(map[string]interface{}); ok {
			thinkingType, _ := thinkingMap["type"].(string)
			display, _ := thinkingMap["display"].(string)
			budgetTokens, _ := thinkingMap["budget_tokens"].(float64)
			blockBinding := thinkingMap["block_binding"]
			switch thinkingType {
			case "enabled":
				if budgetTokens > 0 {
					if adaptive {
						// An effort the client set explicitly wins over the one derived from the budget.
						effort := mapReasoningEffortToEffort(reasoningEffort)
						if effort == "" {
							effort = budgetTokensToEffort(int(budgetTokens))
						}
						return derivedAdaptiveThinking(modelName, blockBinding, nativeAdaptive...), &AnthropicOutputConfig{Effort: effort}
					}
					return &AnthropicThinking{Type: "enabled", BudgetTokens: int(budgetTokens), BlockBinding: blockBinding}, nil
				}
				// "enabled" without positive budget — fall through to reasoning_effort
			case "adaptive":
				effort, _ := thinkingMap["effort"].(string)
				if effort == "" {
					effort = mapReasoningEffortToEffort(reasoningEffort)
				}
				if adaptive {
					tc := &AnthropicThinking{Type: "adaptive", Display: display, BlockBinding: blockBinding}
					if effort == "" {
						return tc, nil
					}
					return tc, &AnthropicOutputConfig{Effort: effort}
				}
				// Caller passed adaptive but model uses legacy format — convert effort→budget
				if effort == "" {
					effort = "medium"
				}
				budget := effortToBudgetTokens(effort)
				if budget > 0 {
					return &AnthropicThinking{Type: "enabled", BudgetTokens: budget, BlockBinding: blockBinding}, nil
				}
			case "disabled":
				if betweenTools {
					// Sonnet 5.5 rejects "disabled" and takes "between_tools"
					// in its place.
					tc := &AnthropicThinking{Type: "between_tools", Display: display, BudgetTokens: int(budgetTokens), BlockBinding: blockBinding}
					if effort := mapReasoningEffortToEffort(reasoningEffort); effort != "" {
						return tc, &AnthropicOutputConfig{Effort: effort}
					}
					return tc, nil
				}
				if disabledUpToHigh {
					// The client asked for no thinking and this model takes
					// "disabled" to say so -- but only up to effort high;
					// above that it cannot run without thinking, and the
					// request is rejected (see validateThinkingOffEffort).
					//
					// The explicit field matters: these models think by
					// default, so NO thinking field would leave them
					// reasoning, which is the opposite of what the client
					// asked for.
					if effort := mapReasoningEffortToEffort(reasoningEffort); effort != "" {
						return &AnthropicThinking{Type: "disabled"}, &AnthropicOutputConfig{Effort: effort}
					}
					return &AnthropicThinking{Type: "disabled"}, nil
				}
				// Every other model: "disabled" means no extended thinking,
				// which for them is simply the absence of the field.
				return nil, nil
			case "between_tools":
				if !betweenTools {
					// Only Sonnet 5.5 takes "between_tools"; elsewhere it
					// means nothing, and the model keeps its own default.
					return nil, nil
				}
				// The other fields are kept so validateBetweenTools reports them.
				tc := &AnthropicThinking{Type: "between_tools", Display: display, BudgetTokens: int(budgetTokens), BlockBinding: blockBinding}
				if effort := mapReasoningEffortToEffort(reasoningEffort); effort != "" {
					return tc, &AnthropicOutputConfig{Effort: effort}
				}
				return tc, nil
			}
		}
	}

	if reasoningEffort != "" {
		if reasoningEffortOff(reasoningEffort) {
			// The client asked for no reasoning. Only Sonnet 5.5 was handled
			// here; for every other model this fell through to the effort
			// mapping below, where "none" maps to no budget and so to NO
			// thinking config at all -- which on the adaptive models means
			// they keep thinking. The client asked for no reasoning and got
			// reasoning.
			//
			// The fix is model-specific, because the ways to say "no
			// thinking" differ:
			//   - Sonnet 5.5 takes "between_tools" (thinking only between
			//     tool calls) -- already handled, and it is NOT the same
			//     thing as thinking being off.
			//   - Haiku 5.5 takes an explicit "disabled", and needs it:
			//     it thinks by default, so no thinking field means it
			//     reasons. This is the case that was broken.
			//   - A model that always thinks (Opus 5.5, Fable, Mythos)
			//     gets nothing -- the request cannot be satisfied.
			//   - A model that thinks only when asked (Claude 4.x and
			//     older) gets nothing -- that IS thinking off, and it is
			//     what it always did.
			if betweenTools {
				return thinkingOff(modelName, ""), nil
			}
			if disabledUpToHigh {
				return &AnthropicThinking{Type: "disabled"}, nil
			}
			return nil, nil
		}
		if adaptive {
			effort := mapReasoningEffortToEffort(reasoningEffort)
			if effort != "" {
				return derivedAdaptiveThinking(modelName, nil, nativeAdaptive...), &AnthropicOutputConfig{Effort: effort}
			}
		} else {
			budget := mapReasoningEffortToBudget(reasoningEffort)
			if budget > 0 {
				return &AnthropicThinking{Type: "enabled", BudgetTokens: budget}, nil
			}
		}
	}

	return nil, nil
}

// derivedAdaptiveThinking is the adaptive config the router builds from an effort or a
// budget. Claude gets display "summarized" (Claude 4.7+ omits the thinking text by
// default); a native adaptive model returns its thinking anyway and gets the documented
// fields only.
func derivedAdaptiveThinking(model string, blockBinding interface{}, nativeAdaptive ...bool) *AnthropicThinking {
	thinking := &AnthropicThinking{Type: "adaptive", BlockBinding: blockBinding}
	if !IsNativeAdaptiveModel(model, nativeAdaptive...) {
		thinking.Display = "summarized"
	}
	return thinking
}

// applyThinkingSideEffects computes the max_tokens/anthropic_beta/temperature updates a
// resolved thinking config (tc, oc as returned by mapThinkingConfig) requires. Shared by
// OpenAIToAnthropic (messages.go) and NormalizeMessagesForPassthrough (messages_api.go) —
// both already share mapThinkingConfig's resolution logic; this shares the "what follows
// from that resolution" logic too, so a future change to Anthropic's thinking requirements
// (a new required beta, a different temperature exception, ...) only needs updating here
// instead of in two independently-maintained copies. Callers are responsible for writing
// the returned values into whatever request representation they use (typed struct vs raw
// JSON map) and for actually setting thinking/output_config themselves. A nil temperature
// leaves the client's as sent.
func applyThinkingSideEffects(tc *AnthropicThinking, oc *AnthropicOutputConfig, model string, maxTokens int, betas []string, nativeAdaptive ...bool) (newMaxTokens int, newBetas []string, temperature *float64) {
	newMaxTokens = EnsureMaxTokensForThinking(maxTokens, tc)
	if IsNativeAdaptiveModel(model, nativeAdaptive...) {
		// Adaptive thinking is the model's own control, not an Anthropic API feature:
		// no Anthropic beta, and the client's temperature stands.
		return newMaxTokens, betas, nil
	}
	newBetas = betas
	if oc != nil {
		// effort-based adaptive thinking requires the effort beta header
		newBetas = appendBetaUnique(newBetas, "effort-2025-11-24")
	}
	if tc.BlockBinding != nil {
		newBetas = appendBetaUnique(newBetas, thinkingBindingBeta)
	}
	// Anthropic requires temperature=1.0 when thinking is enabled.
	thinkingTemperature := 1.0
	return newMaxTokens, newBetas, &thinkingTemperature
}

// validateBetweenTools rejects what the API rejects with between_tools: any other
// thinking field, and effort above high. Upstream 400 bodies reach the client
// masked as "Invalid request" and are retried on other credentials, so the router
// answers these itself.
func validateBetweenTools(tc *AnthropicThinking, effort string) error {
	if tc == nil || tc.Type != "between_tools" {
		return nil
	}
	if tc.Display != "" || tc.BudgetTokens > 0 || tc.BlockBinding != nil {
		return converterutil.NewRequestValidationError("thinking",
			`thinking off on claude-sonnet-5.5 (thinking.type "between_tools", which "disabled" maps to) takes no other fields: remove display, budget_tokens and block_binding, or use thinking.type "adaptive"`)
	}
	if effort == "xhigh" || effort == "max" {
		return converterutil.NewRequestValidationError("output_config.effort",
			`thinking off on claude-sonnet-5.5 (thinking.type "disabled" or "between_tools") supports effort "low", "medium" or "high"; use thinking.type "adaptive" for "xhigh" or "max"`)
	}
	return nil
}

// validateThinkingOffEffort rejects a request that turns thinking off at an
// effort the model cannot do it at.
//
// Claude Haiku 5.5 and Claude Opus 5 take thinking.type "disabled" to turn
// thinking off, but only up to effort "high": above that the model cannot run
// without thinking, and Anthropic answers "output_config.effort 'xhigh' is
// not supported when thinking is disabled on this model".
//
// The router answers this itself rather than letting the provider's 400
// through, for the same reason it validates the Sonnet 5.5 case: the client
// gets an error that names the field and the fix, instead of one it cannot
// act on.
func validateThinkingOffEffort(tc *AnthropicThinking, effort, model string, nativeAdaptive ...bool) error {
	if tc == nil || tc.Type != "disabled" {
		return nil
	}
	if thinkingOffModeFor(model, nativeAdaptive...) != thinkingOffDisabledUpToHigh {
		return nil
	}
	if effort == "xhigh" || effort == "max" {
		return converterutil.NewRequestValidationError("output_config.effort",
			`thinking off on this model (thinking.type "disabled") supports effort "low", "medium" or "high"; use thinking.type "adaptive" for "xhigh" or "max"`)
	}
	return nil
}

// appendBetaUnique appends s to slice only if it is not already present.
func appendBetaUnique(slice []string, s string) []string {
	for _, v := range slice {
		if v == s {
			return slice
		}
	}
	return append(slice, s)
}

// MapThinkingConfigFromEffort is the public entry point for packages (e.g. responses converter)
// that only have an effort string and model name, without a raw thinking param.
func MapThinkingConfigFromEffort(effort, modelName string, nativeAdaptive ...bool) (*AnthropicThinking, *AnthropicOutputConfig) {
	return mapThinkingConfig(nil, effort, modelName, nativeAdaptive...)
}

// EnsureMaxTokensForThinking raises max_tokens when legacy thinking uses a
// budget_tokens value. Anthropic requires max_tokens to be greater than the
// thinking budget; otherwise the provider rejects the request before generation.
func EnsureMaxTokensForThinking(maxTokens int, thinking *AnthropicThinking) int {
	if thinking == nil || thinking.Type != "enabled" || thinking.BudgetTokens <= 0 {
		return maxTokens
	}
	if maxTokens > thinking.BudgetTokens {
		return maxTokens
	}
	return thinking.BudgetTokens + minTextTokensWithThinking
}

// isAdaptiveThinkingModel reports whether the model uses adaptive thinking.
func isAdaptiveThinkingModel(model string, nativeAdaptive ...bool) bool {
	if strings.Contains(strings.ToLower(model), "mythos") || IsNativeAdaptiveModel(model, nativeAdaptive...) {
		return true
	}
	_, major, minor, ok := claudeVersion(model)
	return ok && (major >= 5 || major == 4 && minor >= 6)
}

// mapReasoningEffortToBudget maps an OpenAI reasoning_effort string to an Anthropic
// budget_tokens value for Claude 3.x models. Returns 0 for unknown or disabled values.
func mapReasoningEffortToBudget(effort string) int {
	switch effort {
	case "minimal":
		return 1024
	case "low":
		return 5000
	case "medium":
		return 15000
	case "high":
		return 30000
	case "disable", "none":
		return 0
	default:
		return 0
	}
}

// mapReasoningEffortToEffort maps an OpenAI reasoning_effort string to an Anthropic
// output_config.effort value for Claude 4+ models. Returns "" for disabled values.
func mapReasoningEffortToEffort(effort string) string {
	switch effort {
	case "minimal", "low":
		return "low"
	case "medium":
		return "medium"
	case "high":
		return "high"
	case "xhigh":
		return "xhigh"
	case "max":
		return "max"
	case "disable", "none":
		return ""
	default:
		return ""
	}
}

// budgetTokensToEffort converts a legacy budget_tokens value to the nearest
// output_config.effort level for Claude 4+ adaptive thinking.
func budgetTokensToEffort(budget int) string {
	switch {
	case budget <= 5000:
		return "low"
	case budget <= 15000:
		return "medium"
	case budget <= 30000:
		return "high"
	default:
		return "high"
	}
}

// effortToBudgetTokens converts an output_config.effort string to a legacy
// budget_tokens value for Claude 3.x models.
func effortToBudgetTokens(effort string) int {
	switch effort {
	case "low":
		return 5000
	case "medium":
		return 15000
	case "high", "xhigh", "max":
		return 30000
	default:
		return 0
	}
}
