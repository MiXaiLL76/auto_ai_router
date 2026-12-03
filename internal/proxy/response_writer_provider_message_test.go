package proxy

import (
	"net/http"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A provider that packs the status of the failure, its own error class and
// code, and the explanation meant for the client into ONE message, and
// answers HTTP 200 with the failure in the body:
//
//	{"response":{"id":"resp_1","error":{"code":"InvalidParameter",
//	          "message":"<400> InternalError.Algo.InvalidParameter: Agent capabilities are not enabled for the current model."}}}
//
// The router read neither the status nor a code it knew, so the request was
// answered 500 or 502 -- "Request failed", which reads like the provider
// being down and invites a retry on another credential when every credential
// refuses it identically.
//
// These are the cases as production produced them.
func TestStatusCodeFromProviderBodyError_ProviderPrefixedMessage(t *testing.T) {
	body := []byte(`{"response":{"id":"resp_1","error":{"code":"InvalidParameter",` +
		`"message":"<400> InternalError.Algo.InvalidParameter: Agent capabilities are not enabled for the current model."}}}`)

	status, ok := statusCodeFromProviderBodyError(http.StatusOK, body)
	require.True(t, ok, "the error inside a 200 body must be recognized")
	assert.Equal(t, http.StatusBadRequest, status,
		"the status the provider stated is the status the client is answered with")
}

// TestMaskedUpstreamErrorBody_ProviderPrefixedMessage pins what the client
// actually sees: the provider's own explanation, and nothing else of the
// provider's -- not its error class, not its code, not the status prefix.
func TestMaskedUpstreamErrorBody_ProviderPrefixedMessage(t *testing.T) {
	body := []byte(`{"response":{"id":"resp_1","error":{"code":"InvalidParameter",` +
		`"message":"<400> InternalError.Algo.InvalidParameter: Agent capabilities are not enabled for the current model."}}}`)

	status, ok := statusCodeFromProviderBodyError(http.StatusOK, body)
	require.True(t, ok)

	masked := maskedUpstreamErrorBody(status, "req-1", body)
	assert.Contains(t, string(masked), "Agent capabilities are not enabled for the current model.",
		"the client must be told what the provider said")
	assert.NotContains(t, string(masked), "InternalError",
		"the provider's own error class is not the client's business")
	assert.NotContains(t, string(masked), "<400>",
		"the provider's status prefix is not the client's business")
}

// TestStatusCodeFromProviderStreamError_ProviderPrefixedMessage is the
// streaming counterpart: the same failure arriving as a terminal stream
// error event.
func TestStatusCodeFromProviderStreamError_ProviderPrefixedMessage(t *testing.T) {
	payload := `{"type":"response.failed","response":{"status":"failed","error":{"code":"InvalidParameter",` +
		`"message":"<400> InternalError.Algo.InvalidParameter: Agent capabilities are not enabled for the current model."}}}`

	extracted := extractStreamErrorEvent([]byte("data: " + payload + "\n\n"))
	require.NotEmpty(t, extracted, "the terminal error event must be extracted")

	assert.Equal(t, http.StatusBadRequest, statusCodeFromProviderStreamError(extracted))
}

// TestStatusCodeFromProviderBodyError_ConfiguredRule checks that a rule a
// deployment configures works end to end: the provider's words are matched,
// the router's answer is what the client is told, and the provider's own
// text does not reach it.
//
// This is the path a provider message takes when it has no status prefix at
// all -- the provider answers 200 with the failure in the body, and only the
// rule says what the failure is worth.
func TestStatusCodeFromProviderBodyError_ConfiguredRule(t *testing.T) {
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })

	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		ProviderCode: "InvalidParameter",
		Match:        "unsupported model",
		Code:         "invalid_model",
		Message:      "Invalid model",
		Status:       http.StatusBadRequest,
	}})

	body := []byte(`{"error":{"code":"InvalidParameter","message":"Unsupported model: 'kimi-k2.7-code'"}}`)

	status, ok := statusCodeFromProviderBodyError(http.StatusOK, body)
	require.True(t, ok)
	assert.Equal(t, http.StatusBadRequest, status,
		"the rule's status is the status the client is answered with")

	masked := maskedUpstreamErrorBody(status, "req-1", body)
	assert.Contains(t, string(masked), "Invalid model")
	assert.NotContains(t, string(masked), "kimi-k2.7-code",
		"the provider's own text must not reach the client")
}

// TestStatusCodeFromProviderBodyError_NestedProviderError checks that a
// provider's error nested one level down is read: production carried the
// shape {"error":{"detail":{...}}}, and a reader that stopped at the first
// level found no code, no message and no status in it -- so the failure fell
// through to the generic 502 and the rule that names it went unused.
func TestStatusCodeFromProviderBodyError_NestedProviderError(t *testing.T) {
	body := []byte(`{"error":{"detail":{"code":"InvalidParameter",` +
		`"message":"<400> InternalError.Algo.InvalidParameter: Agent capabilities are not enabled for the current model."}}}`)

	status, ok := statusCodeFromProviderBodyError(http.StatusOK, body)
	require.True(t, ok, "the nested error must be recognized")
	assert.Equal(t, http.StatusBadRequest, status)
}

// TestMaskedUpstreamErrorBody_RuleForANon400Status checks that a rule
// asking for a 404 is honored with its own message: the status and the
// message come from ONE rule, so a rule that sets a status cannot lose the
// message that goes with it.
func TestMaskedUpstreamErrorBody_RuleForANon400Status(t *testing.T) {
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })

	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		ProviderCode: "InvalidParameter",
		Match:        "insufficient permission",
		Code:         "invalid_request",
		Message:      "Caller lacks permission",
		Status:       http.StatusNotFound,
	}})

	body := []byte(`{"error":{"code":"InvalidParameter","message":"insufficient permission to call this resource"}}`)

	masked := maskedUpstreamErrorBody(http.StatusNotFound, "req-1", body)
	assert.Contains(t, string(masked), "Caller lacks permission",
		"the rule's message must reach the client")
}

// TestShouldRetry_RuleForbidsTheRetry checks that a rule saying the failure
// must not be replayed keeps the router from replaying it.
//
// The status alone does not say this: a 400 is in the router's retryable set
// (a provider account may lack a model another account serves), so without
// the rule's own answer the request is asked of every credential in the
// pool. Production measured it: 441 requests, 1 236 attempts, not one
// attempt succeeded.
func TestShouldRetry_RuleForbidsTheRetry(t *testing.T) {
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })

	notRetryable := false
	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		ProviderCode: "InvalidParameter",
		Match:        "agent capabilities are not enabled for the current model",
		Code:         "invalid_request",
		Message:      "Agent capabilities are not enabled for the current model.",
		Status:       http.StatusBadRequest,
		Retryable:    &notRetryable,
	}})

	body := []byte(`{"error":{"code":"InvalidParameter",` +
		`"message":"<400> InternalError.Algo.InvalidParameter: Agent capabilities are not enabled for the current model."}}`)

	retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, body)
	assert.False(t, retry, "the rule forbids the replay")
}

// TestShouldRetry_RuleAllowsTheRetry checks the other direction: a rule that
// says the failure MAY be replayed keeps it replayable even when the status
// alone would not say so.
func TestShouldRetry_RuleAllowsTheRetry(t *testing.T) {
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })

	retryable := true
	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		ProviderCode: "InvalidParameter",
		Match:        "the model is not served by this account",
		Code:         "invalid_model",
		Message:      "Invalid model",
		Status:       http.StatusBadRequest,
		Retryable:    &retryable,
	}})

	body := []byte(`{"error":{"code":"InvalidParameter","message":"the model is not served by this account"}}`)

	retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, body)
	assert.True(t, retry, "the rule allows the replay")
}

// TestShouldRetry_RuleForbidsTheRetryOnTheStreamingPath checks the same on
// the streaming path: a terminal error event is classified the same way, and
// the rule's answer must reach that path too.
func TestShouldRetry_RuleForbidsTheRetryOnTheStreamingPath(t *testing.T) {
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })

	notRetryable := false
	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		ProviderCode: "InvalidParameter",
		Match:        "agent capabilities are not enabled for the current model",
		Code:         "invalid_request",
		Message:      "Agent capabilities are not enabled for the current model.",
		Status:       http.StatusBadRequest,
		Retryable:    &notRetryable,
	}})

	payload := `{"type":"response.failed","response":{"status":"failed","error":{"code":"InvalidParameter",` +
		`"message":"<400> InternalError.Algo.InvalidParameter: Agent capabilities are not enabled for the current model."}}}`

	status := statusCodeFromProviderStreamError(payload)
	require.Equal(t, http.StatusBadRequest, status)

	retry, _ := ShouldRetryWithFallback(status, []byte(payload))
	assert.False(t, retry, "the rule forbids the replay on the streaming path too")
}

// TestShouldRetry_ContentPolicyRefusalIsNotReplayed checks that a
// content-policy refusal is not replayed, even when a rule matched the
// message and said the failure MAY be replayed.
//
// The rule's answer and the client's message are found through the same
// path, so they cannot disagree. It used to be otherwise: the retryable
// answer skipped the content-policy guard -- so a refusal took the rule's
// "yes" and was replayed across the whole credential pool, on a prompt every
// credential refuses identically.
func TestShouldRetry_ContentPolicyRefusalIsNotReplayed(t *testing.T) {
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })

	retryable := true
	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		Match:     "quota exceeded for this account",
		Code:      "invalid_request",
		Message:   "Quota exceeded",
		Status:    http.StatusBadRequest,
		Retryable: &retryable,
	}})

	body := []byte(`{"error":{"code":"SomeError","message":"quota exceeded for this account",` +
		`"metadata":{"error_type":"content_filter"}}}`)

	retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, body)
	assert.False(t, retry, "a refusal must not be replayed")
}

// TestStatusCodeFromProviderStreamError_RequestSideIsNot502 covers the reason
// the coarse classifier now recognizes request-side failures.
//
// A terminal SSE event reaches ClassifyProviderErrorInfo, which knew rate
// limit / timeout / overload / internal / a stated status and otherwise
// answered 502. Production carried 119 context_length_exceeded events in 10
// days (plus 48 malformed-schema and 60 tool-protocol ones), all answered
// "Request failed" and retried across credentials that could only answer
// identically -- while the same context_length_exceeded as an HTTP body was a
// correct 400.
func TestStatusCodeFromProviderStreamError_RequestSideIsNot502(t *testing.T) {
	requestSide := map[string]string{
		"context window":      `{"type":"error","sequence_number":2,"error":{"message":"Your input exceeds the context window of this model. Please adjust your input and try again.","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}`,
		"context, body shape": `{"type":"error","error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Your input exceeds the context window of this model.","param":"input"}}`,
		"invalid json schema": `{"type":"error","error":{"message":"Invalid JSON schema: regex lookaround is not supported.","type":"invalid_request_error","param":"tools","code":"invalid_json_schema"}}`,
		"tool call protocol":  `{"type":"error","error":{"message":"No tool call found for function call output with call_id call_x.","type":"invalid_request_error","param":"input"}}`,
	}
	for name, payload := range requestSide {
		assert.Equal(t, http.StatusBadRequest, statusCodeFromProviderStreamError(payload),
			"%s: a request-side failure must be a 400 on the stream path too", name)
	}
}

// TestStatusCodeFromProviderStreamError_KeepsMomentaryStatuses guards the
// other direction: recognizing more request-side failures must not relabel a
// momentary account state as a permanent request fault. A rate limit or a
// timeout is retryable; a content-policy refusal that ALSO reports a rate
// limit is still the rate limit (signals.go's hasRequestSideSignal exists for
// exactly this); and ordinary prose ("should be retried") must not be read as
// a validation complaint.
func TestStatusCodeFromProviderStreamError_KeepsMomentaryStatuses(t *testing.T) {
	cases := map[string]struct {
		payload string
		want    int
	}{
		"rate limit":        {`{"type":"error","error":{"message":"Rate limit exceeded","type":"rate_limit_error","code":"rate_limit_exceeded"}}`, http.StatusTooManyRequests},
		"timeout":           {`{"error":{"message":"Request timed out while generating","type":"timeout_error"}}`, http.StatusRequestTimeout},
		"overloaded":        {`{"type":"error","error":{"message":"The engine is currently overloaded","type":"engine_overloaded_error"}}`, http.StatusServiceUnavailable},
		"content+ratelimit": {`{"type":"error","error":{"message":"Request was blocked by content policy; rate limit exceeded, please slow down","type":"rate_limit_error"}}`, http.StatusTooManyRequests},
		"prose 'should be'": {`{"error":{"message":"The model is temporarily overloaded. This should be retried after a short delay.","type":"overloaded_error"}}`, http.StatusServiceUnavailable},
		"prose 'must be'":   {`{"error":{"message":"Rate limit exceeded: this request must be retried after the window resets.","type":"rate_limit_error","code":"rate_limit_exceeded"}}`, http.StatusTooManyRequests},
		"router mid-stream": {`{"error":{"origin":"router","message":"The provider sent an error mid-stream."}}`, http.StatusBadGateway},
	}
	for name, tc := range cases {
		assert.Equal(t, tc.want, statusCodeFromProviderStreamError(tc.payload), name)
	}
}

// TestStatusCodeFromProviderStreamError_HonoursRuleStatus pins that a
// configured provider_messages rule keeps its OWN status on the stream path.
// The rule's status is what the operator decided the failure is worth, and
// the coarse classifier already consults it first.
func TestStatusCodeFromProviderStreamError_HonoursRuleStatus(t *testing.T) {
	notRetryable := false
	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		Match: "temporarily restricted", Code: "account_restricted",
		Message: "Account temporarily restricted", Status: http.StatusTooManyRequests, Retryable: &notRetryable,
	}})
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })

	assert.Equal(t, http.StatusTooManyRequests,
		statusCodeFromProviderStreamError(`{"type":"error","error":{"message":"temporarily restricted","type":"invalid_request_error"}}`),
		"a rule's own status must survive the stream path")
}

// TestStatusCodeFromProviderStreamError_UntruncatedPayload covers a provider
// error event large enough to lose its tail.
//
// ErrorBodyRaw is bounded to maxErrorBodyRawBytes (16 KB) for the log. A
// provider that echoes a tool schema back in its error -- production carried a
// 17 KB response.failed from Azure -- then arrives truncated MID-STRING, the
// JSON no longer parses, and the status falls to the bare 502 catch-all even
// though the provider's own code said rate_limit_exceeded. The classifier now
// reads StreamErrorPayload, the untruncated copy; this pins that a stated
// status survives a payload bigger than the log bound.
func TestStatusCodeFromProviderStreamError_UntruncatedPayload(t *testing.T) {
	head := `{"type":"response.failed","response":{"id":"resp_x","status":"failed",` +
		`"error":{"type":null,"code":"rate_limit_exceeded","message":"Your requests have exceeded token rate limit.","param":null},` +
		`"model":"gpt-6-sol","output":[],"tools":[`
	big := head + `{"x":"` + strings.Repeat("A", 17000) + `"}]}}`
	require.Greater(t, len(big), maxErrorBodyRawBytes, "the fixture must exceed the log bound")

	// The truncated copy is what the log keeps -- and it cannot be parsed.
	truncated := extractErrorBodyRaw([]byte(big))
	assert.Equal(t, http.StatusBadGateway, statusCodeFromProviderStreamError(truncated),
		"the truncated copy proves the bound is what broke the classification")

	// The untruncated copy is what the classifier reads now.
	assert.Equal(t, http.StatusTooManyRequests, statusCodeFromProviderStreamError(big),
		"a stated rate limit must survive a payload larger than the log bound")
}

// TestStreamErrorPayloadPreferredByClassifier pins the accessor's precedence:
// the untruncated copy wins whenever markProxyProviderStreamError kept one,
// and the truncated field is only the fallback for paths that never went
// through it.
func TestStreamErrorPayloadPreferredByClassifier(t *testing.T) {
	logCtx := &RequestLogContext{
		StreamErrorPayload: `{"error":{"code":"rate_limit_exceeded","message":"slow down"}}`,
		ErrorBodyRaw:       `{"error":{"code":"rate_lim`, // what the bound would leave
	}
	assert.Equal(t, logCtx.StreamErrorPayload, streamErrorPayloadForClassification(logCtx))

	logCtx.StreamErrorPayload = ""
	assert.Equal(t, logCtx.ErrorBodyRaw, streamErrorPayloadForClassification(logCtx),
		"without an untruncated copy the fallback keeps the old behaviour")
	assert.Equal(t, "", streamErrorPayloadForClassification(nil))
}

// TestResetSimulatedAttemptStateClearsStreamErrorPayload pins that the
// untruncated classifier payload is cleared with the rest of a dead attempt's
// outcome.
//
// The field is the copy the classifier prefers, so leaving it set would carry
// credential A's error into credential B's attempt: a transport reset on B
// carries no payload of its own, markStreamFailure sets none, and the accessor
// would then classify B from A's unrelated failure -- the status, the message
// and the ban decision all derived from a different credential.
func TestResetSimulatedAttemptStateClearsStreamErrorPayload(t *testing.T) {
	logCtx := &RequestLogContext{}
	markProxyProviderStreamError(logCtx, http.StatusTooManyRequests,
		`{"type":"error","error":{"code":"rate_limit_exceeded","message":"slow down"}}`, "seen")
	require.NotEmpty(t, logCtx.StreamErrorPayload, "the attempt must record its payload first")

	resetSimulatedAttemptState(logCtx)

	assert.Empty(t, logCtx.StreamErrorPayload,
		"a dead attempt's payload must not survive into the next credential's attempt")
	assert.Empty(t, streamErrorPayloadForClassification(logCtx),
		"the classifier must see no payload for an attempt that carried none")
}

// TestErrorMessageForLogUsesUntruncatedPayload pins that the LOGGED message is
// classified from the same untruncated body the client's status came from.
// Classifying the log-bounded copy meant the two could disagree on a large
// event, and the specific detail was lost.
func TestErrorMessageForLogUsesUntruncatedPayload(t *testing.T) {
	head := `{"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded",` +
		`"message":"exceeded token rate limit","param":"max_tokens"},"tools":[`
	big := head + `{"x":"` + strings.Repeat("A", 17000) + `"}]}}`
	require.Greater(t, len(big), maxErrorBodyRawBytes)

	logCtx := &RequestLogContext{
		HTTPStatus:         http.StatusTooManyRequests,
		StreamErrorPayload: big,
		ErrorBodyRaw:       extractErrorBodyRaw([]byte(big)), // truncated, unparseable
	}
	assert.Equal(t, "Rate limit exceeded", errorMessageForLog(logCtx),
		"the log message must be classified from the untruncated payload")
}
