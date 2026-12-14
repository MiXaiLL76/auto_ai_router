package openai

import (
	"bytes"
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// SetThinkingDisabled turns extended thinking off in an OpenAI-wire request
// body by putting Anthropic's own words into it, and removes the
// reasoning_effort field that asked for it.
//
// Why both: a provider that speaks the OpenAI wire protocol but fronts a
// Claude model does not read "reasoning_effort": "none" as "no reasoning".
// Measured against Requesty (router.requesty.ai) with
// anthropic/claude-haiku-5-5, a model that thinks by default:
//
//	reasoning_effort: "none"        -> reasoning STILL RUNS (and it also
//	                                    makes the model reason where the
//	                                    client asked for none)
//	thinking: {"type": "disabled"}   -> reasoning off
//
// Leaving reasoning_effort in the body is not harmless: with
// thinking disabled AND reasoning_effort "none" present, Requesty turns
// reasoning back ON -- the effort is the stronger signal there. So the
// effort goes, and the explicit disable takes its place.
//
// The body is returned unchanged when it already carries an explicit
// thinking config: the client asked for something specific, and that is
// not the router's to override.
func SetThinkingDisabled(body []byte) []byte {
	if !bytes.Contains(body, []byte(`"reasoning_effort"`)) &&
		!bytes.Contains(body, []byte(`"reasoning"`)) && !jsonscan.HasEscapedASCII(body) {
		return body
	}
	top, _ := jsonscan.ScanTop(body)
	// The client said how it wants thinking handled; leave it alone.
	if top.Has("thinking") {
		return body
	}

	// The effective effort is the NESTED one when it is there: the Anthropic
	// converter resolves the same pair the same way (reasoning.effort wins
	// over reasoning_effort -- see openAIReasoningEffort), and a request
	// that carries both is a client's own contradiction, not something to
	// resolve differently on this path.
	if !isReasoningEffortOff(effectiveReasoningEffort(top)) {
		return body
	}
	// Both forms go: the one that asked for off AND the other one, whatever
	// it said. Leaving the other in place is what breaks the request -- a
	// body carrying both "reasoning_effort": "high" and reasoning.effort
	// "none" would keep the "high", and the provider reads the effort as
	// the stronger signal and turns reasoning back ON (measured against
	// Requesty).
	return top.Rewrite(
		jsonscan.Edit{Name: "reasoning_effort"},
		jsonscan.Edit{Name: "reasoning"},
		jsonscan.Edit{Name: "thinking", Raw: []byte(`{"type":"disabled"}`)},
	)
}

// effectiveReasoningEffort returns the reasoning effort a request asks for,
// and whether it asks for one at all.
//
// The Responses API carries it nested (reasoning: {effort: "none"}), the
// Chat API flat (reasoning_effort: "none"); a request may carry both, and
// then the nested one wins -- the same precedence the Anthropic converter
// applies (see openAIReasoningEffort).
func effectiveReasoningEffort(top *jsonscan.Top) string {
	var effort string
	if raw, ok := top.Raw("reasoning"); ok {
		reasoning, _ := jsonscan.ScanTop(raw)
		if value, found := reasoning.Raw("effort"); found && json.Unmarshal(value, &effort) == nil && effort != "" {
			return effort
		}
	}
	if raw, ok := top.Raw("reasoning_effort"); ok {
		_ = json.Unmarshal(raw, &effort)
	}
	return effort
}

// isReasoningEffortOff reports whether an OpenAI reasoning effort asks for
// no reasoning.
func isReasoningEffortOff(effort string) bool {
	switch effort {
	case "none", "disable", "disabled", "off":
		return true
	}
	return false
}
