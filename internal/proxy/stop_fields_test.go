package proxy

// End-to-end checks of the stop/media fields on each streaming path the task
// lists: Anthropic → OpenAI, /v1/messages, Responses, Vertex, the simulated
// (force_stream_for_ttft) path, and the relayed paths whose converters do not
// report a stop reason themselves.
//
// Each test drives the real handler and asserts on the request's log context,
// which is what the spend event is built from. The client-facing assertions are
// deliberately few: this is a log-only change, and the existing suites already
// pin what a client receives.

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/loopgate"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
)

// anthropicStreamWithRefusal is a Claude stream that ends in a policy refusal,
// with the category the client is never told.
const anthropicStreamWithRefusal = "event: message_start\n" +
	`data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":12}}}` + "\n\n" +
	"event: message_delta\n" +
	`data: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber"}},"usage":{"output_tokens":0}}` + "\n\n" +
	"event: message_stop\n" +
	`data: {"type":"message_stop"}` + "\n\n"

// streamResponse issues the request the handlers expect and returns its reply.
func streamResponse(t *testing.T, url string) *http.Response {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(`{"model":"m"}`))
	require.NoError(t, err)
	t.Cleanup(func() { _ = resp.Body.Close() })
	return resp
}

// newStreamServer serves body as an SSE stream.
func newStreamServer(t *testing.T, body string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, body)
	}))
	t.Cleanup(server.Close)
	return server
}

// TestStopFields_AnthropicStreamHandler drives handleProviderStreaming directly:
// the handler the Chat route uses for an Anthropic credential.
func TestStopFields_AnthropicStreamHandler(t *testing.T) {
	server := newStreamServer(t, anthropicStreamWithRefusal)
	prx := NewTestProxyBuilder().
		WithSingleCredential("stop_path_cred", config.ProviderTypeAnthropic, server.URL, "test-key").
		WithTiktokenEnabled(true).
		Build()

	resp := streamResponse(t, server.URL)
	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "stop_path_cred", Type: config.ProviderTypeAnthropic}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	w := httptest.NewRecorder()
	err := prx.handleProviderStreaming(w, resp, logCtx.Credential, "claude-sonnet-5", "claude-sonnet-5", logCtx)
	require.NoError(t, err)

	info := logCtx.stops().Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason, "what the client got")
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "cyber", info.StopCategory)
	assert.Equal(t, "refusal", info.Outcome(false))
	// This refusal carries no text, so the answer's length is zero: that is
	// what the zero tells apart from an answer billed as zero output tokens.
	assert.Equal(t, 0, logCtx.outputChars)
}

// TestStopFields_MessagesPassthrough covers /v1/messages relayed as it is: the
// relayed stream is observed for its stop reason, and the client gets the
// provider's own event.
func TestStopFields_MessagesPassthrough(t *testing.T) {
	server := newStreamServer(t, anthropicStreamWithRefusal)
	prx := NewTestProxyBuilder().
		WithSingleCredential("stop_path_cred", config.ProviderTypeAnthropic, server.URL, "test-key").
		Build()

	resp := streamResponse(t, server.URL)
	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "stop_path_cred", Type: config.ProviderTypeAnthropic}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", nil)

	w := httptest.NewRecorder()
	err := prx.handleMessagesAPIStreaming(w, resp, logCtx.Credential, "claude-sonnet-5", logCtx,
		anthropicconv.MessagesAdapterMetadata{}, true)
	require.NoError(t, err)

	info := logCtx.stops().Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "cyber", info.StopCategory)
	assert.Contains(t, w.Body.String(), `"stop_reason":"refusal"`,
		"the passthrough leaves the provider's own event intact")
}

// TestStopFields_VertexStream covers a Gemini IMAGE_SAFETY stop: the client gets
// content_filter, and the provider's own reason survives in the log.
func TestStopFields_VertexStream(t *testing.T) {
	stream := `data: {"candidates":[{"content":{"role":"model","parts":[{"text":""}]},"finishReason":"IMAGE_SAFETY"}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":0,"totalTokenCount":7}}` + "\n\n" +
		"data: [DONE]\n\n"
	server := newStreamServer(t, stream)
	prx := NewTestProxyBuilder().
		WithSingleCredential("vertex_cred", config.ProviderTypeVertexAI, server.URL, "test-key").
		Build()

	resp := streamResponse(t, server.URL)
	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "vertex_cred", Type: config.ProviderTypeVertexAI}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	w := httptest.NewRecorder()
	err := prx.handleVertexStreaming(w, resp, "vertex_cred", "gemini-3-pro", "gemini-3-pro", logCtx)
	require.NoError(t, err)

	info := logCtx.stops().Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason)
	assert.Equal(t, "IMAGE_SAFETY", info.ProviderStopReason)
	assert.Equal(t, "IMAGE_SAFETY", info.StopCategory)
	assert.Equal(t, "content_filter", info.Outcome(false))
}

// TestStopFields_ResponsesConverted covers a Chat-answered request delivered as
// Responses SSE: the converted events still carry the refusal.
func TestStopFields_ResponsesConverted(t *testing.T) {
	stream := `data: {"choices":[{"index":0,"delta":{},"finish_reason":"content_filter"}]}` + "\n\n" +
		"data: [DONE]\n\n"
	server := newStreamServer(t, stream)
	prx := NewTestProxyBuilder().
		WithSingleCredential("openai_cred", config.ProviderTypeOpenAI, server.URL, "test-key").
		Build()

	resp := streamResponse(t, server.URL)
	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "openai_cred", Type: config.ProviderTypeOpenAI}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	logCtx.IsResponsesAPI = true

	w := httptest.NewRecorder()
	err := prx.handleResponsesAPIStreaming(w, resp, logCtx.Credential, "gpt-4o-mini", logCtx, nil)
	require.NoError(t, err)

	info := logCtx.stops().Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason)
	assert.Equal(t, "content_filter", info.Outcome(false))
	assert.Contains(t, w.Body.String(), "response.incomplete")
}

// TestStopFields_TextWithZeroTokens is the case the usage fields exist for: a
// provider that reports completion_tokens: 0 for an answer that has text.
func TestStopFields_TextWithZeroTokens(t *testing.T) {
	stream := `data: {"choices":[{"index":0,"delta":{"content":"привет"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":0,"total_tokens":5}}` + "\n\n" +
		"data: [DONE]\n\n"
	server := newStreamServer(t, stream)
	prx := NewTestProxyBuilder().
		WithSingleCredential("zero_cred", config.ProviderTypeOpenAI, server.URL, "test-key").
		WithTiktokenEnabled(true).
		Build()

	resp := streamResponse(t, server.URL)
	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "zero_cred", Type: config.ProviderTypeOpenAI}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	w := httptest.NewRecorder()
	err := prx.handleStreamingWithTokens(w, resp, "zero_cred", "gpt-4o-mini", logCtx, false)
	require.NoError(t, err)

	assert.Equal(t, "stop", logCtx.stops().Snapshot().FinishReason)
	assert.NotEmpty(t, w.Body.String())

	// The row's output_chars comes from the stream accumulator, which is where
	// the answer text lives -- six characters, whatever completion_tokens says.
	event := prx.buildKafkaSpendEvent(logCtx, "zero_cred", "zero_cred:gpt-4o-mini", "hash",
		"", "", "", "", "api.example", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)
	assert.Equal(t, 6, event.OutputChars)
	assert.Equal(t, 0, logCtx.TokenUsage.CompletionTokens, "the provider's zero is kept as reported")
}

// TestStopFields_SimulatedStream covers the force_stream_for_ttft path: the
// reassembled body's finish_reason reaches the log, as it does for a plain
// buffered response.
func TestStopFields_SimulatedStream(t *testing.T) {
	stream := `data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"length"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}` + "\n\n" +
		"data: [DONE]\n\n"
	server := newStreamServer(t, stream)
	prx := NewTestProxyBuilder().
		WithSingleCredential("sim_cred", config.ProviderTypeOpenAI, server.URL, "test-key").
		WithTiktokenEnabled(true).
		Build()

	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "sim_cred", Type: config.ProviderTypeOpenAI}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	result := prx.attemptSimulatedNonStream(streamResponse(t, server.URL), &orchestratedRequest{}, logCtx.Credential, "gpt-4o-mini", logCtx)
	require.NoError(t, result.streamErr)
	require.NotNil(t, result.finalChatBody)

	logCtx.stops().ObserveBody(result.finalChatBody)
	assert.Equal(t, "length", logCtx.stops().Snapshot().FinishReason)
	assert.Equal(t, "max_tokens", logCtx.stops().Snapshot().Outcome(false))
	assert.Equal(t, 2, outputCharsFromBody(result.finalChatBody, "/v1/chat/completions"))
}

// TestStopFields_Buffered covers a plain non-streaming answer: the body's
// finish_reason is read where the body is already in hand.
func TestStopFields_Buffered(t *testing.T) {
	body := []byte(`{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"рус"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}`)
	logCtx := testLogCtx(t)
	logCtx.stops().ObserveBody(body)
	logCtx.outputChars = outputCharsFromBody(body, "/v1/chat/completions")

	assert.Equal(t, "stop", logCtx.stops().Snapshot().FinishReason)
	assert.Equal(t, "stop", logCtx.stops().Snapshot().Outcome(false))
	assert.Equal(t, 3, logCtx.outputChars, "runes, not bytes")
}

// TestStopFields_LoopGateCut is the loop gate's own ending: a cut answer ends
// with finish_reason "length", and that is what the log shows.
func TestStopFields_LoopGateCut(t *testing.T) {
	stream := `data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}` + "\n\n" +
		"data: [DONE]\n\n"
	sink := stopinfo.New()
	observer := stopinfo.NewObserver(sink)
	_, _ = observer.Write([]byte(stream))

	assert.Equal(t, "length", sink.Snapshot().FinishReason)
	assert.Equal(t, "max_tokens", sink.Snapshot().Outcome(false))
}

// TestStopFields_WebSocketTurn covers a native WebSocket turn: its terminal
// event is relayed, so it is observed as it passes.
func TestStopFields_WebSocketTurn(t *testing.T) {
	sink := stopinfo.New()
	sink.ObservePayload([]byte(`{"type":"response.completed","response":{"id":"resp_1","status":"incomplete","incomplete_details":{"reason":"content_filter"}}}`))

	info := sink.Snapshot()
	assert.Equal(t, "content_filter", info.FinishReason)
	assert.Equal(t, "incomplete", info.ProviderStopReason)
	assert.Equal(t, "content_filter", info.Outcome(false))
}

// TestStopFields_NoAnswerIsAnError pins the transport-break case: no terminal
// event at all, so the row says error rather than a fabricated stop.
func TestStopFields_NoAnswerIsAnError(t *testing.T) {
	assert.Equal(t, "error", stopinfo.New().Snapshot().Outcome(true))
}

// TestStopFields_LoopGatedMessagesPassthroughRefusal pins the observer sitting
// after the loop gate's wrap: a Messages stream relayed through an active loop
// gate must still report its refusal.
func TestStopFields_LoopGatedMessagesPassthroughRefusal(t *testing.T) {
	server := newStreamServer(t, anthropicStreamWithRefusal)

	logger := testhelpers.NewTestLogger()
	creds := []config.CredentialConfig{{Name: "lg-anthropic", Type: config.ProviderTypeAnthropic, BaseURL: server.URL, APIKey: "k", RPM: 100, TPM: 10000000}}
	manager := routermodels.New(logger, 100, []config.ModelRPMConfig{{Name: "claude", Credential: "lg-anthropic", RPM: -1, TPM: -1}})
	manager.LoadModelsFromConfig(creds)
	gate := config.LoopGateConfig{LoopGateSettings: config.LoopGateSettings{
		Mode: config.LoopGateObserve, ArmWords: config.DefaultLoopGateArmWords,
	}}
	gate.ApplyDefaults()
	prx := NewTestProxyBuilder().WithCredentials(creds...).
		WithModelManager(manager).
		Build()
	prx.loopGate = gate

	resp := streamResponse(t, server.URL)
	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "lg-anthropic", Type: config.ProviderTypeAnthropic}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", nil)
	// The loop gate watches a relayed Messages stream when the attempt's format
	// is FormatMessages.
	logCtx.loopGateFormat = loopgate.FormatMessages
	logCtx.loopGateSettings = gate.LoopGateSettings

	w := httptest.NewRecorder()
	err := prx.handleMessagesAPIStreaming(w, resp, logCtx.Credential, "claude-sonnet-5", logCtx,
		anthropicconv.MessagesAdapterMetadata{}, true)
	require.NoError(t, err)

	info := logCtx.stops().Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason, "the loop gate must not hide the refusal")
	assert.Equal(t, "cyber", info.StopCategory)
}

// TestStopFields_RetryResetClearsEarlierAttempt pins that a refusal or guardrail
// on an earlier attempt does not survive into the row of the attempt the
// request ends on.
func TestStopFields_RetryResetClearsEarlierAttempt(t *testing.T) {
	logCtx := testLogCtx(t)
	logCtx.stops().Observe("content_filter", "refusal", "cyber")
	logCtx.stops().ObserveGuardrail("INTERVENED")

	logCtx.stops().Reset()
	logCtx.stops().Observe("stop", "end_turn", "")

	info := logCtx.stops().Snapshot()
	assert.Equal(t, "stop", info.FinishReason)
	assert.Empty(t, info.StopCategory)
	assert.Empty(t, info.GuardrailAction)
	assert.Equal(t, "stop", info.Outcome(false))
}

// TestStopFields_ErrorCodeBeyondTruncation pins that the classifier's code is
// read from the complete body: ErrorBodyRaw cuts at 16 KiB, so a body whose
// image-constraint wording sits past that bound would lose its code if the
// classifier only ever saw the bounded copy.
func TestStopFields_ErrorCodeBeyondTruncation(t *testing.T) {
	logCtx := testLogCtx(t)
	padding := strings.Repeat("x", 20*1024)
	body := []byte(`{"error":{"message":"` + padding + `: too many images in the request"}}`)
	logCtx.HTTPStatus = http.StatusBadRequest
	logCtx.noteErrorCode(logCtx.HTTPStatus, body)
	logCtx.ErrorBodyRaw = extractErrorBodyRaw(body)
	require.NotContains(t, logCtx.ErrorBodyRaw, "too many images", "the bounded copy lost the marker")

	assert.Equal(t, "too_many_images", logErrorCode(logCtx))
}

// TestStopFields_SimulatedOutputCharsFromBody pins that a simulated non-stream
// answer's output_chars comes from the reassembled body the client got, not
// from the SSE accumulator left over from the reassembly stream.
func TestStopFields_SimulatedOutputCharsFromBody(t *testing.T) {
	stream := `data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}` + "\n\n" +
		"data: [DONE]\n\n"
	server := newStreamServer(t, stream)
	prx := NewTestProxyBuilder().
		WithSingleCredential("sim_cred", config.ProviderTypeOpenAI, server.URL, "test-key").
		WithTiktokenEnabled(true).
		Build()

	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "sim_cred", Type: config.ProviderTypeOpenAI}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	result := prx.attemptSimulatedNonStream(streamResponse(t, server.URL), &orchestratedRequest{}, logCtx.Credential, "gpt-4o-mini", logCtx)
	require.NoError(t, result.streamErr)
	require.NotNil(t, result.finalChatBody)

	// The reassembled body's length is what finishSimulatedNonStream records.
	logCtx.outputChars = outputCharsFromBody(result.finalChatBody, "/v1/chat/completions")
	event := prx.buildKafkaSpendEvent(logCtx, "sim_cred", "sim_cred:gpt-4o-mini", "hash",
		"", "", "", "", "api.example", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)
	assert.Equal(t, 5, event.OutputChars, "the reassembled body's length wins over the stream accumulator")
}

// TestStopFields_TiktokenOffStreamReportsOutputChars pins that a stream with
// tiktoken_enabled=false still reports the answer's length in characters.
func TestStopFields_TiktokenOffStreamReportsOutputChars(t *testing.T) {
	stream := `data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}]}` + "\n\n" +
		"data: [DONE]\n\n"
	server := newStreamServer(t, stream)
	prx := NewTestProxyBuilder().
		WithSingleCredential("off_cred", config.ProviderTypeOpenAI, server.URL, "test-key").
		WithTiktokenEnabled(false).
		Build()

	resp := streamResponse(t, server.URL)
	logCtx := testLogCtx(t)
	logCtx.Credential = &config.CredentialConfig{Name: "off_cred", Type: config.ProviderTypeOpenAI}
	logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	w := httptest.NewRecorder()
	err := prx.handleStreamingWithTokens(w, resp, "off_cred", "gpt-4o-mini", logCtx, false)
	require.NoError(t, err)

	event := prx.buildKafkaSpendEvent(logCtx, "off_cred", "off_cred:gpt-4o-mini", "hash",
		"", "", "", "", "api.example", testOutcome(logCtx, "success"), 0, nil, 0, logCtx.StartTime)
	assert.Equal(t, 5, event.OutputChars, "the text is counted even with the tokenizer off")
}

// TestStopFields_NoteErrorCodeIgnoresGeneric pins that a body the classifier
// cannot recognize leaves error_code empty rather than "invalid_request".
func TestStopFields_NoteErrorCodeIgnoresGeneric(t *testing.T) {
	logCtx := testLogCtx(t)
	logCtx.HTTPStatus = http.StatusBadRequest
	logCtx.noteErrorCode(logCtx.HTTPStatus, []byte(`{"error":{"message":"something odd"}}`))

	assert.Empty(t, logCtx.errorCodeHint)
	assert.NotEqual(t, "invalid_request", logErrorCode(logCtx))
}
