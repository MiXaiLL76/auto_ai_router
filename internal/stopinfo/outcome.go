package stopinfo

import "strings"

// Outcome values, as the spend log records them.
const (
	OutcomeStop          = "stop"
	OutcomeMaxTokens     = "max_tokens"
	OutcomeToolCalls     = "tool_calls"
	OutcomeRefusal       = "refusal"
	OutcomeContentFilter = "content_filter"
	OutcomeGuardrail     = "guardrail"
	OutcomeError         = "error"
	OutcomeOther         = "other"
)

// Outcome derives the request's one-word verdict from what was recorded.
//
// The order is deliberate. A Bedrock guardrail intervention outranks every
// finish_reason: Bedrock answers a guardrail block with an ordinary
// end_turn/stop_reason, so the finish reason alone would call it a normal stop.
// A refusal and a content filter are told apart because they are different
// events to an operator: a refusal is the model declining (Anthropic's
// stop_reason "refusal" with its category), a content_filter is a provider
// filter cutting the answer (Gemini's SAFETY, an OpenAI content_filter).
//
// failed says the request ended as a failure (a non-2xx status, a mid-stream
// error, a transport break). It outranks the finish reason only when there is
// no finished answer at all: a stream that delivered a full answer and then
// failed to send [DONE] is still a filtered/refused answer to report, and the
// row's status column already says the request failed.
func (i Info) Outcome(failed bool) string {
	switch {
	case strings.EqualFold(i.GuardrailAction, "INTERVENED"):
		return OutcomeGuardrail
	case i.ProviderStopReason == "refusal":
		return OutcomeRefusal
	case failed && i.FinishReason == "":
		// A failed request with no finish reason -- including a Responses
		// "failed"/"cancelled" status, which records the provider's word with
		// no finish reason -- produced no completed answer.
		return OutcomeError
	case i.FinishReason == "content_filter":
		// A Gemini SAFETY/IMAGE_SAFETY cut, or an OpenAI content filter.
		return OutcomeContentFilter
	case i.FinishReason == "length":
		return OutcomeMaxTokens
	case i.FinishReason == "tool_calls":
		return OutcomeToolCalls
	case i.FinishReason == "stop":
		return OutcomeStop
	case i.FinishReason != "":
		return i.FinishReason
	default:
		return OutcomeOther
	}
}

// SecurityEvent reports whether the request belongs in the long-retention
// security table: a refusal, a provider content filter, a guardrail
// intervention, or a content-policy violation classified from an error body.
func SecurityEvent(outcome, errorCode string) bool {
	switch outcome {
	case OutcomeRefusal, OutcomeContentFilter, OutcomeGuardrail:
		return true
	}
	return errorCode == "content_policy_violation"
}
