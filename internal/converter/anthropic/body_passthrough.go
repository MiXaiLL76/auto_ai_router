package anthropic

import (
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// Top-level fields each passthrough rule reads or writes.
var (
	passthroughFields      = []string{"thinking", "max_tokens", "anthropic_beta", "output_config", "temperature", "top_p", "top_k"}
	betaFields             = []string{"anthropic_beta"}
	toolChoiceFields       = []string{"tools", "tool_choice", "extra_body"}
	thinkingControlsFields = []string{"thinking", "reasoning_effort", "reasoning", "output_config", "extra_body"}
)

// NormalizeMessagesForPassthroughBody is NormalizeMessagesForPassthrough as edits of b.
func NormalizeMessagesForPassthroughBody(b *reqbody.Body, model string, isRealAnthropicBackend bool) error {
	return b.Apply(passthroughFields, func(body []byte) ([]byte, error) {
		return NormalizeMessagesForPassthrough(body, model, isRealAnthropicBackend)
	})
}

// ExtractBetaHeaderBody is ExtractBetaHeader as edits of b; it returns the betas.
func ExtractBetaHeaderBody(b *reqbody.Body) []string {
	if b.Valid() && !b.Has("anthropic_beta") {
		return nil
	}
	var betas []string
	_ = b.Apply(betaFields, func(body []byte) ([]byte, error) {
		var out []byte
		out, betas = ExtractBetaHeader(body)
		return out, nil
	})
	return betas
}

// ValidateToolChoiceBody is ValidateToolChoice of b.
func ValidateToolChoiceBody(b *reqbody.Body, model string, api RequestAPI) error {
	if !forcedToolChoiceRejected.MatchString(strings.ToLower(model)) {
		return nil
	}
	return ValidateToolChoice(b.Subset(toolChoiceFields...), model, api)
}

// ValidateThinkingControlsBody is ValidateThinkingControls of b.
func ValidateThinkingControlsBody(b *reqbody.Body, model string, api RequestAPI) error {
	if !IsNativeAdaptiveModel(model) {
		return nil
	}
	return ValidateThinkingControls(b.Subset(thinkingControlsFields...), model, api)
}
