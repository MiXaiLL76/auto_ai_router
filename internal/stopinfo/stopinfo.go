// Package stopinfo carries what ended a model's answer: the finish_reason the
// client was given, the provider's own stop reason as it sent it, the
// provider-specific category behind a refusal, and Bedrock's guardrail action.
//
// It exists because the router's own converters know these values at the moment
// they parse a terminal event (an Anthropic message_delta, a Gemini
// finishReason) and then throw the provider's spelling away: the client is
// answered "content_filter" whether Gemini said SAFETY, PROHIBITED_CONTENT or
// IMAGE_SAFETY, and a Claude refusal's stop_details.category never left the
// router at all. The spend log has to keep both, so the converters are given a
// single sink to write what they saw into as they parse it -- no buffering, no
// second pass over the stream.
//
// A Sink is per request. Retries and restarts write into the same one and the
// last observation wins: the row describes the attempt the request ended on,
// like every other per-request field of the spend log.
package stopinfo

import "sync"

// Info is what a request's answer ended with.
type Info struct {
	// FinishReason is what the client received: stop, length, tool_calls,
	// content_filter (or a provider's own value when it is passed through).
	FinishReason string
	// ProviderStopReason is the provider's own value, untranslated: Anthropic's
	// stop_reason, Gemini's finishReason, an OpenAI finish_reason, a Responses
	// status. Empty when the answer never reached a terminal event.
	ProviderStopReason string
	// StopCategory is the provider-specific reason behind a refusal: Anthropic's
	// stop_details.category, Gemini's finishReason / promptFeedback.blockReason,
	// Azure's filtered content_filter_results categories.
	StopCategory string
	// GuardrailAction is Bedrock's amazon-bedrock-guardrailAction: INTERVENED or
	// NONE. Empty when no guardrail assessed the request.
	GuardrailAction string
}

// Sink is a concurrency-safe holder of one request's Info. Converters may run
// on another goroutine than the one that logs the request, hence the mutex.
type Sink struct {
	mu   sync.Mutex
	info Info
}

// New returns an empty sink.
func New() *Sink { return &Sink{} }

// Observe records what a terminal event said. A non-empty value replaces the
// previous one (the later event is the provider's last word); an empty value
// leaves the field as it was, so a converter that only knows part of the
// picture never erases what an earlier one recorded.
func (s *Sink) Observe(finishReason, providerStopReason, stopCategory string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if finishReason != "" {
		s.info.FinishReason = finishReason
	}
	if providerStopReason != "" {
		s.info.ProviderStopReason = providerStopReason
	}
	if stopCategory != "" {
		s.info.StopCategory = stopCategory
	}
}

// ObserveGuardrail records Bedrock's guardrail action.
func (s *Sink) ObserveGuardrail(action string) {
	if s == nil || action == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.info.GuardrailAction = action
}

// Reset clears everything recorded so far. A retry or a loop-gate restart
// starts a new attempt on the same request; the row describes the attempt the
// request ended on, so an earlier attempt's refusal or guardrail must not leak
// into a later normal answer.
func (s *Sink) Reset() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.info = Info{}
}

// Snapshot returns what has been recorded so far.
func (s *Sink) Snapshot() Info {
	if s == nil {
		return Info{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.info
}
