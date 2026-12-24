package anthropic

import "github.com/mixaill76/auto_ai_router/internal/converter/publicrefusal"

// RefusalMessage exposes a safe explanation of the upstream category through the
// standard OpenAI refusal field. Missing details must still produce an explicit
// refusal; an empty answer alone is never evidence of a refusal.
func RefusalMessage(stopReason string, details *StopDetails) string {
	if stopReason != "refusal" {
		return ""
	}
	category := ""
	if details != nil {
		category = details.Category
	}
	return publicrefusal.Message(category)
}

// unbilledRefusalCategories are the refusal categories Anthropic does not bill
// when the refusal comes before any output; "" stands for a null category.
// Source: platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing
// (bio, frontier_llm and reasoning_extraction are billed). Anthropic says the
// billed categories can change.
// shortcut: applies on every route that reports Anthropic's stop_reason,
// Bedrock and Vertex included, though the page covers Anthropic's own billing;
// check the partners' invoices before relying on it there.
var unbilledRefusalCategories = map[string]bool{
	"cyber":         true,
	"cryptanalysis": true,
	"general_harms": true,
	"":              true,
}

// UnbilledRefusal reports whether an answer that ended with stopReason and
// stopCategory is a refusal Anthropic does not bill: declined before any
// output (producedOutput false), in an unbilled category. Such a refusal still
// reports its whole input -- including a cache write that never happened -- in
// usage, and no usage field says it is free. A refusal after output is billed.
func UnbilledRefusal(stopReason, stopCategory string, producedOutput bool) bool {
	return stopReason == "refusal" && !producedOutput && unbilledRefusalCategories[stopCategory]
}
