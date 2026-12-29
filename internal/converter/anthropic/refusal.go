package anthropic

import "github.com/mixaill76/auto_ai_router/internal/converter/publicrefusal"

// RefusalMessage exposes a safe explanation of the upstream category through the
// standard OpenAI refusal field. Missing details must still produce an explicit
// refusal; an empty answer alone is never evidence of a refusal.
func RefusalMessage(stopReason string, details *StopDetails) string {
	if stopReason != "refusal" {
		return ""
	}
	return publicrefusal.Message(refusalCategory(details))
}

// refusalCategory is details' category. Details already made public (by the
// SSE sanitizer in front of the converter, or by another AIR) carry an
// unpublished category as no category plus the Unrecognized explanation; that
// must not read as a null category, which Anthropic bills differently.
func refusalCategory(details *StopDetails) string {
	if details == nil {
		return ""
	}
	return publicrefusal.CategoryFromDetails(details.Category, details.Explanation)
}

// unbilledRefusalCategories are the refusal categories Anthropic does not bill
// when the refusal comes before any output; "" stands for a null category.
// Source: platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/pricing
// (bio, frontier_llm and reasoning_extraction are billed). Anthropic says the
// billed categories can change; a category not listed here (including
// publicrefusal.UnrecognizedCategory) is billed.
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
