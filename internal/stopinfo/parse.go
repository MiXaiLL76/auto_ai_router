package stopinfo

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/publicrefusal"
)

// needles gate the parse: a payload that contains none of them cannot be a
// terminal event, and scanning for a few substrings is far cheaper than a JSON
// decode on every chunk of a stream.
var (
	finishReasonNeedle  = []byte(`"finish_reason"`)
	stopReasonNeedle    = []byte(`"stop_reason"`)
	statusNeedle        = []byte(`"status"`)
	incompleteNeedle    = []byte(`"incomplete_details"`)
	finishRayNeedle     = []byte(`"finishReason"`)
	blockReasonNeedle   = []byte(`"blockReason"`)
	guardrailNeedle     = []byte(`"amazon-bedrock-guardrailAction"`)
	contentFilterNeedle = []byte(`"content_filter_results"`)
	refusalNeedle       = []byte(`"refusal"`)
)

// ObservePayload records what one already-split response payload says about the
// end of the answer. It accepts the shapes the router both receives and emits:
//
//   - a Chat Completions chunk or completion (choices[].finish_reason, and an
//     Azure choices[].content_filter_results);
//   - an Anthropic message / message_delta event (stop_reason, stop_details);
//   - a Responses event or response object (status, incomplete_details.reason);
//   - a Gemini/Vertex response (candidates[].finishReason, promptFeedback).
//
// The parse is gated: a payload with none of the markers returns immediately.
// Values already recorded are replaced only by non-empty ones, so a later
// event is the provider's last word and a converter's provider-specific value
// is never erased by a payload that does not repeat it.
func (s *Sink) ObservePayload(payload []byte) {
	if s == nil || len(payload) == 0 {
		return
	}
	payload = bytes.TrimSpace(payload)
	if len(payload) == 0 || payload[0] != '{' {
		return
	}
	hasGuardrail := bytes.Contains(payload, guardrailNeedle)
	// A Chat Completions chunk carries "finish_reason":null on every content
	// chunk; only a non-null value is a terminal marker, and treating null as
	// one would decode every chunk of every stream a second time.
	hasFinish := hasNonNullValue(payload, finishReasonNeedle)
	hasStop := hasNonNullValue(payload, stopReasonNeedle) && bytes.Contains(payload, []byte(`"type"`))
	hasStatus := hasNonNullValue(payload, statusNeedle) && (bytes.Contains(payload, incompleteNeedle) || bytes.Contains(payload, []byte(`"response"`)))
	hasGemini := hasNonNullValue(payload, finishRayNeedle) || hasNonNullValue(payload, blockReasonNeedle)
	hasFilter := bytes.Contains(payload, contentFilterNeedle)
	// AIR's Chat adapter sends an Anthropic refusal's public text in its own
	// chunk, before the chunk with finish_reason.
	hasRefusal := hasNonNullValue(payload, refusalNeedle)
	if !hasGuardrail && !hasFinish && !hasStop && !hasStatus && !hasGemini && !hasFilter && !hasRefusal {
		return
	}

	var doc map[string]json.RawMessage
	if json.Unmarshal(payload, &doc) != nil {
		return
	}
	// The Anthropic stream wraps its message in "message" and its delta in
	// "delta"; a Responses stream wraps the response in "response".
	if nested, ok := rawObject(doc["message"]); ok {
		s.observeAnthropicMessage(nested)
	}
	if nested, ok := rawObject(doc["delta"]); ok {
		s.observeAnthropicDelta(nested)
	}
	if nested, ok := rawObject(doc["response"]); ok {
		s.observeResponsesResponse(nested)
	}
	s.observeAnthropicMessage(doc)
	s.observeResponsesResponse(doc)
	s.observeChat(doc)
	s.observeGemini(doc)
	if action := rawString(doc["amazon-bedrock-guardrailAction"]); action != "" {
		s.ObserveGuardrail(action)
	}
}

// ObserveBody records what a whole (non-streamed) response body says. It runs
// the same shape readers as ObservePayload, so a converted body and a stream
// are described identically.
func (s *Sink) ObserveBody(body []byte) {
	if s == nil || len(body) == 0 {
		return
	}
	body = bytes.TrimSpace(body)
	if len(body) == 0 || body[0] != '{' {
		return
	}
	var doc map[string]json.RawMessage
	if json.Unmarshal(body, &doc) != nil {
		return
	}
	if nested, ok := rawObject(doc["response"]); ok {
		s.observeResponsesResponse(nested)
	}
	s.observeAnthropicMessage(doc)
	s.observeResponsesResponse(doc)
	s.observeChat(doc)
	s.observeGemini(doc)
	if action := rawString(doc["amazon-bedrock-guardrailAction"]); action != "" {
		s.ObserveGuardrail(action)
	}
}

// observeAnthropicMessage reads an Anthropic message body or a message_start's
// message: stop_reason and stop_details.category.
func (s *Sink) observeAnthropicMessage(doc map[string]json.RawMessage) {
	reason := rawString(doc["stop_reason"])
	if reason == "" {
		return
	}
	s.Observe(FinishReasonForAnthropic(reason), reason, anthropicStopCategory(doc))
}

// observeAnthropicDelta reads a stream's message_delta: the same two fields.
func (s *Sink) observeAnthropicDelta(doc map[string]json.RawMessage) {
	reason := rawString(doc["stop_reason"])
	if reason == "" {
		return
	}
	s.Observe(FinishReasonForAnthropic(reason), reason, anthropicStopCategory(doc))
}

// anthropicStopCategory is stop_details.category. Behind another AIR an
// unpublished category arrives as no category with publicrefusal's
// Unrecognized explanation; it is restored as UnrecognizedCategory, so it is
// never taken for a null one.
func anthropicStopCategory(doc map[string]json.RawMessage) string {
	details, ok := rawObject(doc["stop_details"])
	if !ok {
		return ""
	}
	return publicrefusal.CategoryFromDetails(rawString(details["category"]), rawString(details["explanation"]))
}

// observeResponsesResponse reads a Responses API object: status is the
// provider's own word, incomplete_details.reason the category.
//
// A non-terminal status (created, in_progress, queued) is not an answer's
// ending: a stream that broke after one of those produced no answer at all, and
// recording "stop" there would hide the failure from Outcome. A failed or
// cancelled response keeps its status as the provider's word, with no finish
// reason -- the request did not complete.
func (s *Sink) observeResponsesResponse(doc map[string]json.RawMessage) {
	status := rawString(doc["status"])
	if status == "" {
		return
	}
	switch status {
	case "created", "in_progress", "queued":
		return
	case "failed", "cancelled":
		s.Observe("", status, "")
		return
	}
	category := ""
	if details, ok := rawObject(doc["incomplete_details"]); ok {
		category = rawString(details["reason"])
	}
	// finish_reason is what the client gets and always updates; the provider's
	// own status and the category behind it are recorded only when nothing more
	// specific was yet. A converted body (an Anthropic refusal rewritten into
	// Responses) would otherwise replace "refusal"/"cyber" with
	// "incomplete"/"content_filter".
	s.Observe(FinishReasonForResponses(status, category), "", "")
	// AIR's Responses adapter carries an Anthropic refusal as a refusal content
	// part; restore it before the generic incomplete/content_filter pair.
	s.observeRelayedResponsesRefusal(doc)
	s.observeProviderStopIfEmpty(status, category)
}

// observeRelayedResponsesRefusal looks for AIR's public refusal text in a
// Responses object's output[].content[] refusal parts.
func (s *Sink) observeRelayedResponsesRefusal(doc map[string]json.RawMessage) {
	items, _ := rawArray(doc["output"])
	for _, rawItem := range items {
		item, ok := rawObject(rawItem)
		if !ok {
			continue
		}
		parts, _ := rawArray(item["content"])
		for _, rawPart := range parts {
			part, ok := rawObject(rawPart)
			if !ok {
				continue
			}
			if category, ok := publicRefusalCategory(rawString(part["refusal"])); ok {
				s.observeProviderStopIfEmpty("refusal", category)
				return
			}
		}
	}
}

// observeProviderStopIfEmpty records the provider's own status and category
// only when nothing was recorded yet. The two are one answer: a converted
// Responses body (an Anthropic refusal rewritten into Responses) carries status
// "incomplete" with incomplete_details.reason "content_filter" even when the
// raw provider body had no category at all (a refusal without stop_details, or
// Vertex's MAX_TOKENS -> max_output_tokens). Filling the category on its own,
// after the provider's own stop_reason is already known, would invent one the
// provider never sent. A native Responses provider is the first to speak, so
// its status/category pair is recorded as-is.
func (s *Sink) observeProviderStopIfEmpty(reason, category string) {
	if s == nil || (reason == "" && category == "") {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.info.ProviderStopReason != "" {
		return
	}
	if reason != "" {
		s.info.ProviderStopReason = reason
	}
	if category != "" && s.info.StopCategory == "" {
		s.info.StopCategory = category
	}
}

// observeChat reads Chat Completions choices: the finish_reason of the choice
// that carries one, and Azure's content_filter_results categories.
//
// The finish_reason is recorded as what the CLIENT receives; it is also the
// provider's own word only when nothing more specific was recorded first, so a
// converted body (an Anthropic answer rewritten into Chat) never overwrites
// the stop_reason the provider actually sent.
func (s *Sink) observeChat(doc map[string]json.RawMessage) {
	choices, ok := rawArray(doc["choices"])
	if !ok {
		return
	}
	for _, raw := range choices {
		choice, ok := rawObject(raw)
		if !ok {
			continue
		}
		// An Anthropic refusal relayed by another AIR (a proxy credential) is
		// only a Chat refusal text here; restore its stop_reason and category so
		// the spend log can tell an unbilled refusal from a normal answer.
		for _, key := range []string{"delta", "message"} {
			if inner, ok := rawObject(choice[key]); ok {
				text := rawString(inner["refusal"])
				if text == "" {
					// An AIR in LiteLLM compatibility mode nests it here.
					fields, _ := rawObject(inner["provider_specific_fields"])
					text = rawString(fields["refusal"])
				}
				if category, ok := publicRefusalCategory(text); ok {
					s.observeProviderStopIfEmpty("refusal", category)
				}
			}
		}
		reason := rawString(choice["finish_reason"])
		categories := filteredContentFilterCategories(choice["content_filter_results"])
		if reason != "" {
			s.Observe(reason, "", "")
			if reason == "refusal" {
				// AIR relays a Claude refusal as "content_filter", so this one is
				// another provider's own; without a category it would pass for
				// Anthropic's null category, which is not billed.
				s.observeProviderStopIfEmpty(reason, publicrefusal.UnrecognizedCategory)
			} else {
				s.observeProviderStopReasonIfEmpty(reason)
			}
		}
		if categories != "" {
			s.Observe("", "", categories)
		}
	}
}

// publicRefusalCategory reports whether text is one of AIR's own public refusal
// messages (publicrefusal.Message), and the category it names. Any other
// refusal text, such as an OpenAI model's own refusal, is not recognized.
func publicRefusalCategory(text string) (string, bool) {
	if text == "" {
		return "", false
	}
	if category := publicrefusal.CategoryFromMessage(text); category != "" {
		return category, true
	}
	return "", text == publicrefusal.Unknown
}

// observeProviderStopReasonIfEmpty records a provider's own value only when
// none is known yet.
func (s *Sink) observeProviderStopReasonIfEmpty(reason string) {
	if s == nil || reason == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.info.ProviderStopReason == "" {
		s.info.ProviderStopReason = reason
	}
}

// observeGemini reads a Vertex/Gemini response: the first candidate's
// finishReason as-is, and a promptFeedback blockReason.
func (s *Sink) observeGemini(doc map[string]json.RawMessage) {
	if feedback, ok := rawObject(doc["promptFeedback"]); ok {
		reason := rawString(feedback["blockReason"])
		if reason != "" {
			s.Observe("content_filter", reason, reason)
		}
	}
	candidates, ok := rawArray(doc["candidates"])
	if !ok {
		return
	}
	for _, raw := range candidates {
		candidate, ok := rawObject(raw)
		if !ok {
			continue
		}
		reason := rawString(candidate["finishReason"])
		if reason == "" {
			continue
		}
		category := ""
		if isGeminiPolicyReason(reason) {
			category = reason
		}
		s.Observe(FinishReasonForGemini(reason), reason, category)
		return
	}
}

// FinishReasonForAnthropic maps an Anthropic stop_reason to the value the client
// is given. An unrecognized reason maps to "stop", as the Chat converter does;
// the provider's own value survives in ProviderStopReason.
func FinishReasonForAnthropic(reason string) string {
	switch reason {
	case "end_turn":
		return "stop"
	case "max_tokens", "schema_enforcement_failed":
		// schema_enforcement_failed (Claude models later than 5.5): the output does
		// not match the schema and must be discarded. Anthropic's own OpenAI
		// compatibility layer reports it as "length" too.
		return "length"
	case "tool_use":
		return "tool_calls"
	case "stop_sequence":
		return "stop"
	case "content_filter", "refusal":
		return "content_filter"
	default:
		// Includes "": a body with no stop_reason is delivered as "stop", as
		// the Chat converter always did.
		return "stop"
	}
}

// FinishReasonForGemini maps a Gemini/Vertex finishReason to the value the
// client is given.
func FinishReasonForGemini(reason string) string {
	switch reason {
	case "STOP":
		return "stop"
	case "MAX_TOKENS", "CONTINUATION":
		return "length"
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
		return "content_filter"
	case "TOOL_CALL":
		return "tool_calls"
	default:
		// Includes "": an empty finishReason is delivered as "stop", as every
		// converter always did.
		return "stop"
	}
}

// FinishReasonForResponses maps a Responses API status (and its
// incomplete_details.reason) to the value a Chat client is given.
func FinishReasonForResponses(status, incompleteReason string) string {
	switch status {
	case "incomplete":
		switch incompleteReason {
		case "max_output_tokens":
			return "length"
		case "content_filter":
			return "content_filter"
		}
		return "stop"
	case "failed":
		return "stop"
	case "":
		return ""
	default:
		return "stop"
	}
}

// isGeminiPolicyReason reports whether a Gemini finishReason describes a policy
// refusal rather than a normal end.
func isGeminiPolicyReason(reason string) bool {
	switch reason {
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
		return true
	}
	return false
}

// filteredContentFilterCategories lists, comma-separated, the Azure content
// filter categories whose verdict is a block. Only categories reported as
// filtered are listed; the provider's severities and free text stay out of the
// log.
func filteredContentFilterCategories(raw json.RawMessage) string {
	object, ok := rawObject(raw)
	if !ok {
		return ""
	}
	var categories []string
	for name, value := range object {
		entry, ok := rawObject(value)
		if !ok {
			continue
		}
		if !rawBool(entry["filtered"]) {
			continue
		}
		categories = append(categories, name)
	}
	if len(categories) == 0 {
		return ""
	}
	sortStrings(categories)
	return strings.Join(categories, ",")
}

func rawObject(raw json.RawMessage) (map[string]json.RawMessage, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, false
	}
	var object map[string]json.RawMessage
	if json.Unmarshal(trimmed, &object) != nil || object == nil {
		return nil, false
	}
	return object, true
}

func rawArray(raw json.RawMessage) ([]json.RawMessage, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return nil, false
	}
	var items []json.RawMessage
	if json.Unmarshal(trimmed, &items) != nil {
		return nil, false
	}
	return items, true
}

func rawString(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) < 2 || trimmed[0] != '"' {
		return ""
	}
	var value string
	if json.Unmarshal(trimmed, &value) != nil {
		return ""
	}
	return value
}

// hasNonNullValue reports whether payload contains the quoted field name
// followed by a JSON value other than null. Whitespace between the colon and
// the value is allowed (some encoders put it there); anything else -- the field
// being null, or only mentioned inside a string -- is not a hit.
func hasNonNullValue(payload, field []byte) bool {
	offset := 0
	for {
		idx := bytes.Index(payload[offset:], field)
		if idx < 0 {
			return false
		}
		rest := payload[offset+idx+len(field):]
		rest = bytes.TrimLeft(rest, " \t\r\n")
		if len(rest) > 0 && rest[0] == ':' {
			rest = bytes.TrimLeft(rest[1:], " \t\r\n")
			if !bytes.HasPrefix(rest, []byte("null")) {
				return true
			}
		}
		offset += idx + len(field)
		if offset >= len(payload) {
			return false
		}
	}
}

func rawBool(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return bytes.Equal(trimmed, []byte("true"))
}

// sortStrings sorts s in place (a tiny insertion sort: the list is at most a
// handful of Azure categories).
func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
}
