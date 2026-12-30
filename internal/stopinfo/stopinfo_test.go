package stopinfo

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestObserveBody_AnthropicRefusal pins what a Claude refusal leaves behind: the
// finish_reason the client gets, the provider's own stop_reason, and its public
// category. The category never left the router before this.
func TestObserveBody_AnthropicRefusal(t *testing.T) {
	body := []byte(`{"id":"msg_1","type":"message","role":"assistant","content":[],` +
		`"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber","explanation":"no"}}`)

	sink := New()
	sink.ObserveBody(body)

	info := sink.Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason, "the client's finish_reason")
	assert.Equal(t, "refusal", info.ProviderStopReason, "the provider's own word")
	assert.Equal(t, "cyber", info.StopCategory, "the category behind the refusal")
	assert.Equal(t, OutcomeRefusal, info.Outcome(false))
	// The explanation is never recorded: it is provider prose.
	assert.NotContains(t, info.StopCategory, "no")
}

// TestObservePayload_AnthropicMessageDelta covers the streamed refusal.
func TestObservePayload_AnthropicMessageDelta(t *testing.T) {
	payload := []byte(`{"type":"message_delta","delta":{"stop_reason":"refusal",` +
		`"stop_details":{"category":"bio"}},"usage":{"output_tokens":0}}`)

	sink := New()
	sink.ObservePayload(payload)

	info := sink.Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "bio", info.StopCategory)
	assert.Equal(t, OutcomeRefusal, info.Outcome(false))
}

// TestObservePayload_GeminiFinishReasons pins that the provider's own value
// survives the flattening into content_filter: SAFETY, PROHIBITED_CONTENT and
// IMAGE_SAFETY used to be indistinguishable in the log.
func TestObservePayload_GeminiFinishReasons(t *testing.T) {
	for _, reason := range []string{"SAFETY", "PROHIBITED_CONTENT", "IMAGE_SAFETY", "BLOCKLIST", "SPII"} {
		t.Run(reason, func(t *testing.T) {
			sink := New()
			sink.ObservePayload([]byte(`{"candidates":[{"finishReason":"` + reason + `"}]}`))

			info := sink.Snapshot()
			assert.Equal(t, "content_filter", info.FinishReason)
			assert.Equal(t, reason, info.ProviderStopReason)
			assert.Equal(t, reason, info.StopCategory)
			assert.Equal(t, OutcomeContentFilter, info.Outcome(false))
		})
	}
}

// TestObservePayload_GeminiPromptBlock reads a prompt-level refusal, which
// carries no candidate at all.
func TestObservePayload_GeminiPromptBlock(t *testing.T) {
	sink := New()
	sink.ObservePayload([]byte(`{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}`))

	info := sink.Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason)
	assert.Equal(t, "PROHIBITED_CONTENT", info.StopCategory)
	assert.Equal(t, OutcomeContentFilter, info.Outcome(false))
}

// TestObservePayload_AzureFilteredCategories records only the categories Azure
// marked as filtered.
func TestObservePayload_AzureFilteredCategories(t *testing.T) {
	payload := []byte(`{"choices":[{"index":0,"finish_reason":"content_filter",` +
		`"content_filter_results":{"hate":{"filtered":true,"severity":"high"},` +
		`"violence":{"filtered":true,"severity":"low"},` +
		`"self_harm":{"filtered":false,"severity":"safe"}}}]}`)

	sink := New()
	sink.ObservePayload(payload)

	info := sink.Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason)
	assert.Equal(t, "hate,violence", info.StopCategory, "only the filtered categories, sorted")
	assert.Equal(t, OutcomeContentFilter, info.Outcome(false))
}

// TestObserve_GuardrailOutranksStop pins the one place a finish_reason lies:
// Bedrock answers a guardrail block with an ordinary end_turn.
func TestObserve_GuardrailOutranksStop(t *testing.T) {
	sink := New()
	sink.Observe("stop", "end_turn", "")
	sink.ObserveGuardrail("INTERVENED")

	info := sink.Snapshot()
	assert.Equal(t, "INTERVENED", info.GuardrailAction)
	assert.Equal(t, OutcomeGuardrail, info.Outcome(false))
}

// TestObserve_LastWordWins covers the retry rule: a later attempt replaces the
// earlier one's report, and an empty value never erases a known one.
func TestObserve_LastWordWins(t *testing.T) {
	sink := New()
	sink.Observe("length", "MAX_TOKENS", "SAFETY")
	sink.Observe("stop", "STOP", "")

	info := sink.Snapshot()
	assert.Equal(t, "stop", info.FinishReason)
	assert.Equal(t, "STOP", info.ProviderStopReason)
	assert.Equal(t, "SAFETY", info.StopCategory, "an empty value never erases a known one")
}

// TestObservePayload_ChatDoesNotOverwriteProviderReason pins that a converted
// Chat body's finish_reason does not replace the provider's own stop_reason
// recorded earlier by the converter.
func TestObservePayload_ChatDoesNotOverwriteProviderReason(t *testing.T) {
	sink := New()
	sink.Observe("content_filter", "refusal", "cyber")
	sink.ObservePayload([]byte(`{"choices":[{"index":0,"finish_reason":"content_filter"}]}`))

	info := sink.Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "cyber", info.StopCategory)
}

// TestOutcome_FailureWithoutFinishReason is the transport-break case: a request
// that never reached a terminal event is an error, not "other".
func TestOutcome_FailureWithoutFinishReason(t *testing.T) {
	assert.Equal(t, OutcomeError, Info{}.Outcome(true))
	assert.Equal(t, OutcomeOther, Info{}.Outcome(false))
}

// TestObserver_SplitAcrossWrites covers a stream event that arrives in pieces,
// as a network read may deliver it.
func TestObserver_SplitAcrossWrites(t *testing.T) {
	sink := New()
	observer := NewObserver(sink)
	require.NotNil(t, observer)

	_, _ = observer.Write([]byte("data: {\"choices\":[{\"index\":0,\"finish_"))
	_, _ = observer.Write([]byte("reason\":\"length\"}]}\n\ndata: [DONE]\n\n"))

	assert.Equal(t, "length", sink.Snapshot().FinishReason)
}

// TestObserver_NoSink stays a no-op writer, so the routes that have no log
// context pay nothing.
func TestObserver_NoSink(t *testing.T) {
	assert.Nil(t, NewObserver(nil))
	var observer *Observer
	_, err := observer.Write([]byte("data: {}\n\n"))
	assert.NoError(t, err)
}

// TestFinishReasonMappings pins the provider-value mappings the converters use.
func TestFinishReasonMappings(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"end_turn", "stop"},
		{"max_tokens", "length"},
		{"schema_enforcement_failed", "length"},
		{"tool_use", "tool_calls"},
		{"stop_sequence", "stop"},
		{"refusal", "content_filter"},
		{"pause_turn", "stop"},
		{"", "stop"},
	} {
		assert.Equal(t, tc.want, FinishReasonForAnthropic(tc.in), tc.in)
	}
	for _, tc := range []struct{ in, want string }{
		{"STOP", "stop"},
		{"MAX_TOKENS", "length"},
		{"CONTINUATION", "length"},
		{"SAFETY", "content_filter"},
		{"IMAGE_PROHIBITED_CONTENT", "content_filter"},
		{"TOOL_CALL", "tool_calls"},
	} {
		assert.Equal(t, tc.want, FinishReasonForGemini(tc.in), tc.in)
	}
	assert.Equal(t, "length", FinishReasonForResponses("incomplete", "max_output_tokens"))
	assert.Equal(t, "content_filter", FinishReasonForResponses("incomplete", "content_filter"))
	assert.Equal(t, "stop", FinishReasonForResponses("completed", ""))
}

// TestObservePayload_NullFinishReasonIsNotTerminal pins the hot-path gate: an
// OpenAI-wire content chunk carries "finish_reason":null on every chunk, and
// must not be treated as a terminal event (nor decoded a second time).
func TestObservePayload_NullFinishReasonIsNotTerminal(t *testing.T) {
	sink := New()
	sink.ObservePayload([]byte(`{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}`))
	assert.Equal(t, Info{}, sink.Snapshot(), "a null finish_reason says nothing")

	// The non-null form still is a terminal event, with or without whitespace.
	sink.ObservePayload([]byte(`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`))
	assert.Equal(t, "stop", sink.Snapshot().FinishReason)
	sink.ObservePayload([]byte(`{"choices":[{"index":0,"delta":{},"finish_reason" : "length"}]}`))
	assert.Equal(t, "length", sink.Snapshot().FinishReason)
}

// TestObservePayload_ResponsesNonTerminalStatus pins that a status which is not
// an answer's ending records nothing, so a stream cut after it reads as an
// error rather than a normal stop.
func TestObservePayload_ResponsesNonTerminalStatus(t *testing.T) {
	for _, status := range []string{"created", "in_progress", "queued"} {
		t.Run(status, func(t *testing.T) {
			sink := New()
			sink.ObservePayload([]byte(`{"type":"response.created","response":{"id":"r1","status":"` + status + `"}}`))
			assert.Equal(t, Info{}, sink.Snapshot(), status)
			assert.Equal(t, OutcomeError, sink.Snapshot().Outcome(true), "a stream cut here is an error")
		})
	}
}

// TestObservePayload_ResponsesFailedOrCancelled pins that a failed/cancelled
// response keeps the provider's status but no finish reason, and an outcome
// that is an error -- not a stop.
func TestObservePayload_ResponsesFailedOrCancelled(t *testing.T) {
	for _, status := range []string{"failed", "cancelled"} {
		t.Run(status, func(t *testing.T) {
			sink := New()
			sink.ObservePayload([]byte(`{"type":"response.failed","response":{"id":"r1","status":"` + status + `"}}`))
			info := sink.Snapshot()
			assert.Equal(t, status, info.ProviderStopReason)
			assert.Empty(t, info.FinishReason)
			assert.Equal(t, OutcomeError, info.Outcome(true))
		})
	}
}

// TestSinkReset pins the retry rule: an earlier attempt's refusal or guardrail
// must not leak into a later attempt's row.
func TestSinkReset(t *testing.T) {
	sink := New()
	sink.Observe("content_filter", "refusal", "cyber")
	sink.ObserveGuardrail("INTERVENED")
	require.Equal(t, OutcomeGuardrail, sink.Snapshot().Outcome(false))

	sink.Reset()
	assert.Equal(t, Info{}, sink.Snapshot())

	sink.Observe("stop", "end_turn", "")
	assert.Equal(t, OutcomeStop, sink.Snapshot().Outcome(false))
}

// TestObservePayload_GuardrailOnly pins a Bedrock guardrail event that carries
// no stop reason of its own (the action rides beside the last chunk).
func TestObservePayload_GuardrailOnly(t *testing.T) {
	sink := New()
	sink.ObservePayload([]byte(`{"type":"message_stop","amazon-bedrock-guardrailAction":"INTERVENED"}`))
	info := sink.Snapshot()
	assert.Equal(t, "INTERVENED", info.GuardrailAction)
	assert.Equal(t, OutcomeGuardrail, info.Outcome(false))
}

// TestObserver_OversizedLineKeepsNextLine pins the drop boundary: an
// over-long line is discarded up to its newline, the line after it is read.
func TestObserver_OversizedLineKeepsNextLine(t *testing.T) {
	sink := New()
	observer := NewObserver(sink)
	require.NotNil(t, observer)

	_, _ = observer.Write(bytes.Repeat([]byte("x"), maxPendingLine+10))
	_, _ = observer.Write([]byte("\n"))
	_, _ = observer.Write([]byte(`data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}` + "\n"))

	assert.Equal(t, "length", sink.Snapshot().FinishReason, "the line after an oversized one is still observed")
}

// TestObserve_ResponsesKeepsProviderDetail pins that a converted Responses body
// does not overwrite the provider's own stop reason and category recorded first.
func TestObserve_ResponsesKeepsProviderDetail(t *testing.T) {
	sink := New()
	sink.Observe("content_filter", "refusal", "cyber")
	sink.ObservePayload([]byte(`{"type":"response.completed","response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}}`))

	info := sink.Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason, "the client's verdict still updates")
	assert.Equal(t, "refusal", info.ProviderStopReason, "the provider's own word is kept")
	assert.Equal(t, "cyber", info.StopCategory)
	assert.Equal(t, OutcomeRefusal, info.Outcome(false))
}

// TestObserve_ResponsesDoesNotInventCategory pins that a converted Responses
// body never fills a category the provider itself did not send: an Anthropic
// refusal without stop_details.category leaves StopCategory empty, even though
// the Responses converter rewrites it to incomplete_details.reason
// "content_filter".
func TestObserve_ResponsesDoesNotInventCategory(t *testing.T) {
	sink := New()
	sink.ObserveBody([]byte(`{"id":"msg_1","type":"message","role":"assistant","content":[],"stop_reason":"refusal"}`))
	sink.ObserveBody([]byte(`{"id":"resp_1","object":"response","status":"incomplete","incomplete_details":{"reason":"content_filter"}}`))

	info := sink.Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Empty(t, info.StopCategory, "the provider sent no category; the converted body must not invent one")
	assert.Equal(t, "content_filter", info.FinishReason)
	assert.Equal(t, OutcomeRefusal, info.Outcome(false))
}

// TestObserve_ResponsesDoesNotInventCategoryForVertexMAXTokens pins the same
// rule for Vertex: MAX_TOKENS is the provider's own word, and the converted
// Responses reason "max_output_tokens" is not its category.
func TestObserve_ResponsesDoesNotInventCategoryForVertexMAXTokens(t *testing.T) {
	sink := New()
	sink.ObserveBody([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"x"}]},"finishReason":"MAX_TOKENS"}]}`))
	sink.ObserveBody([]byte(`{"id":"resp_1","object":"response","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}`))

	info := sink.Snapshot()
	assert.Equal(t, "MAX_TOKENS", info.ProviderStopReason)
	assert.Empty(t, info.StopCategory)
	assert.Equal(t, "length", info.FinishReason)
	assert.Equal(t, OutcomeMaxTokens, info.Outcome(false))
}

// TestObserve_ResponsesNativeRecordsCategory pins that a native Responses
// provider still records its own incomplete_details.reason: nothing was
// observed before it, so the status/category pair is the provider's own word.
func TestObserve_ResponsesNativeRecordsCategory(t *testing.T) {
	sink := New()
	sink.ObservePayload([]byte(`{"type":"response.completed","response":{"id":"resp_1","status":"incomplete","incomplete_details":{"reason":"content_filter"}}}`))

	info := sink.Snapshot()
	assert.Equal(t, "incomplete", info.ProviderStopReason)
	assert.Equal(t, "content_filter", info.StopCategory)
	assert.Equal(t, "content_filter", info.FinishReason)
	assert.Equal(t, OutcomeContentFilter, info.Outcome(false))
}
