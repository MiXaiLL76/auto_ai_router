package proxy

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// openAIChatSSE builds a Chat Completions SSE body from the given chunk JSON payloads.
func openAIChatSSE(payloads ...string) string {
	var b strings.Builder
	for _, p := range payloads {
		b.WriteString("data: " + p + "\n\n")
	}
	b.WriteString("data: [DONE]\n\n")
	return b.String()
}

func TestReassembleChatCompletion_Basic(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}`,
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}]}`,
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`,
	)

	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)

	var out struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Model   string `json:"model"`
		Created int64  `json:"created"`
		Choices []struct {
			Index        int    `json:"index"`
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
			TotalTokens      int `json:"total_tokens"`
		} `json:"usage"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	assert.Equal(t, "chatcmpl-1", out.ID)
	assert.Equal(t, "chat.completion", out.Object)
	assert.Equal(t, "gpt-4o", out.Model)
	assert.Equal(t, int64(1700000000), out.Created)
	require.Len(t, out.Choices, 1)
	assert.Equal(t, 0, out.Choices[0].Index)
	assert.Equal(t, "assistant", out.Choices[0].Message.Role)
	assert.Equal(t, "Hello world", out.Choices[0].Message.Content)
	assert.Equal(t, "stop", out.Choices[0].FinishReason)
	assert.Equal(t, 5, out.Usage.PromptTokens)
	assert.Equal(t, 2, out.Usage.CompletionTokens)
	assert.Equal(t, 7, out.Usage.TotalTokens)
}

func TestReassembleChatCompletion_ToolCalls(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"chatcmpl-2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}`,
		`{"id":"chatcmpl-2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]},"finish_reason":null}]}`,
		`{"id":"chatcmpl-2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"London\"}"}}]},"finish_reason":"tool_calls"}]}`,
	)

	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)

	var out struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "tool_calls", out.Choices[0].FinishReason)
	require.Len(t, out.Choices[0].Message.ToolCalls, 1)
	tc := out.Choices[0].Message.ToolCalls[0]
	assert.Equal(t, "call_1", tc.ID)
	assert.Equal(t, "function", tc.Type)
	assert.Equal(t, "get_weather", tc.Function.Name)
	assert.Equal(t, `{"city":"London"}`, tc.Function.Arguments)
}

func TestReassembleChatCompletion_MultiChoiceAndReasoning(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"chatcmpl-3","object":"chat.completion.chunk","model":"deepseek-chat","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"think"},"finish_reason":null},{"index":1,"delta":{"role":"assistant"},"finish_reason":null}]}`,
		`{"id":"chatcmpl-3","object":"chat.completion.chunk","model":"deepseek-chat","choices":[{"index":1,"delta":{"content":"second"},"finish_reason":"stop"},{"index":0,"delta":{"content":"first"},"finish_reason":"stop"}]}`,
	)

	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)

	var out struct {
		Choices []struct {
			Index   int `json:"index"`
			Message struct {
				Content          string  `json:"content"`
				ReasoningContent *string `json:"reasoning_content"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	require.Len(t, out.Choices, 2)
	assert.Equal(t, 0, out.Choices[0].Index)
	assert.Equal(t, "first", out.Choices[0].Message.Content)
	require.NotNil(t, out.Choices[0].Message.ReasoningContent)
	assert.Equal(t, "think", *out.Choices[0].Message.ReasoningContent)
	assert.Equal(t, 1, out.Choices[1].Index)
	assert.Equal(t, "second", out.Choices[1].Message.Content)
}

func TestReassembleChatCompletion_EmptyStream(t *testing.T) {
	assert.Nil(t, reassembleChatCompletion([]byte("data: [DONE]\n\n")))
	assert.Nil(t, reassembleChatCompletion([]byte(": keepalive\n\n")))
	assert.Nil(t, reassembleChatCompletion([]byte("not sse at all")))
}

// TestHandleSimulatedNonStream_CapturesTTFT drives the simulated non-stream
// handler directly: upstream answers SSE to a forced stream, and the handler
// must reassemble the JSON body, stamp CompletionStartTime (TTFT) on the first
// content delta and serve the response as application/json.
func TestHandleSimulatedNonStream_CapturesTTFT(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")

	stream := openAIChatSSE(
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}`,
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":"stop"}]}`,
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`,
	)
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(stream)),
	}

	start := time.Now().Add(-time.Second)
	logCtx := &RequestLogContext{StartTime: start, RequestID: "test-req", Request: req}
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}
	prepared := &orchestratedRequest{streaming: false}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	require.False(t, logCtx.CompletionStartTime.IsZero())
	assert.GreaterOrEqual(t, logCtx.CompletionStartTime, start)

	var out struct {
		Object  string `json:"object"`
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "chat.completion", out.Object)
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "Hello world", out.Choices[0].Message.Content)
	assert.Equal(t, "stop", out.Choices[0].FinishReason)
}

// TestProxyRequest_ForceStreamForTTFT_E2E verifies the full request path with
// the toggle on: the outbound body must carry stream:true and
// stream_options.include_usage, and the client — who asked for a non-streaming
// response — must receive reassembled application/json instead of SSE.
func TestProxyRequest_ForceStreamForTTFT_E2E(t *testing.T) {
	type capturedRequest struct {
		body []byte
	}
	captured := make(chan capturedRequest, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		captured <- capturedRequest{body: body}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(openAIChatSSE(
			`{"id":"chatcmpl-e2e","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
			`{"id":"chatcmpl-e2e","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"E2E "},"finish_reason":null}]}`,
			`{"id":"chatcmpl-e2e","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"answer"},"finish_reason":"stop"}]}`,
			`{"id":"chatcmpl-e2e","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`,
		)))
	}))
	defer upstream.Close()

	proxy := NewTestProxyBuilder().
		WithSingleCredential("openai", config.ProviderTypeOpenAI, upstream.URL, "upstream-key").
		WithForceStreamForTTFT(true).
		Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	proxy.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))

	outbound := <-captured
	var outboundBody map[string]any
	require.NoError(t, json.Unmarshal(outbound.body, &outboundBody))
	assert.Equal(t, true, outboundBody["stream"], "outbound body must force stream:true")
	streamOptions, ok := outboundBody["stream_options"].(map[string]any)
	require.True(t, ok, "outbound body must carry stream_options")
	assert.Equal(t, true, streamOptions["include_usage"])

	var out struct {
		Object  string `json:"object"`
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "chat.completion", out.Object)
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "E2E answer", out.Choices[0].Message.Content)
}

// writeSimulatedBody is the one write path all three simulated non-stream
// handlers (chat-shaped, native Responses, passthrough Responses) share,
// called once the request's usage is final, the same way the plain
// (non-simulated) non-streaming path adds the cost. This was the one path
// left uncovered when response_cost_in_body first shipped: the header
// appeared, the body didn't.
func TestWriteSimulatedBody_InjectsCostForOptedInOrganization(t *testing.T) {
	p := NewTestProxyBuilder().
		WithSingleCredential("openai", config.ProviderTypeOpenAI, "http://unused.invalid", "upstream-key").
		Build()
	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	resp := &http.Response{StatusCode: http.StatusOK}
	cred := &config.CredentialConfig{Name: "openai"}
	logCtx := &RequestLogContext{
		OrganizationPolicy: &models.OrganizationPolicy{ReturnResponseCostInBody: true},
		ModelPrice:         &models.ModelPrice{InputCostPerToken: 0.0003, OutputCostPerToken: 0.00024},
		TokenUsage:         &converter.TokenUsage{PromptTokens: 10, CompletionTokens: 5},
	}
	body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)

	w := httptest.NewRecorder()
	p.writeSimulatedBody(w, r, resp, cred, "gpt-4o", logCtx, body)

	var decoded struct {
		Usage struct {
			PromptTokens int     `json:"prompt_tokens"`
			Cost         float64 `json:"cost"`
		} `json:"usage"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &decoded))
	assert.Equal(t, 10, decoded.Usage.PromptTokens)
	assert.InDelta(t, 0.0042, decoded.Usage.Cost, 1e-12)
}

// Organizations that didn't opt in (the overwhelming majority) must see the
// body byte-for-byte unchanged -- this is the same additive-only contract
// as every other injection point.
func TestWriteSimulatedBody_LeavesBodyUntouchedWithoutOptIn(t *testing.T) {
	p := NewTestProxyBuilder().
		WithSingleCredential("openai", config.ProviderTypeOpenAI, "http://unused.invalid", "upstream-key").
		Build()
	r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	resp := &http.Response{StatusCode: http.StatusOK}
	cred := &config.CredentialConfig{Name: "openai"}
	logCtx := &RequestLogContext{
		responseCostKnown: true,
		responseCostUSD:   0.0042,
	}
	body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)

	w := httptest.NewRecorder()
	p.writeSimulatedBody(w, r, resp, cred, "gpt-4o", logCtx, body)

	assert.Equal(t, body, w.Body.Bytes())
}

// TestProxyRequest_ForceStreamForTTFT_ToggleOff verifies the toggle leaves
// existing behavior untouched: with it off, a non-streaming request is
// forwarded as-is and an SSE upstream response is streamed to the client.
func TestProxyRequest_ForceStreamForTTFT_ToggleOff(t *testing.T) {
	var capturedBody map[string]any
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &capturedBody)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(openAIChatSSE(
			`{"id":"chatcmpl-off","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"streamed"},"finish_reason":"stop"}]}`,
		)))
	}))
	defer upstream.Close()

	proxy := NewTestProxyBuilder().
		WithSingleCredential("openai", config.ProviderTypeOpenAI, upstream.URL, "upstream-key").
		Build() // toggle off (default)
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	proxy.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "text/event-stream", w.Header().Get("Content-Type"))
	assert.Contains(t, w.Body.String(), "data: ")
	assert.Equal(t, false, capturedBody["stream"], "outbound body must stay untouched with toggle off")
}

// TestProxyRequest_ForceStreamForTTFT_MessagesE2E covers /v1/messages: the
// reassembled Chat-shaped body is converted back to the Messages API format the
// client asked for, and the upstream Anthropic body carries stream:true with no
// OpenAI-only stream_options leak.
func TestProxyRequest_ForceStreamForTTFT_MessagesE2E(t *testing.T) {
	type capturedRequest struct {
		body []byte
	}
	captured := make(chan capturedRequest, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		captured <- capturedRequest{body: body}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-3-5-sonnet","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":12,"output_tokens":1}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi "}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"there"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}

event: message_stop
data: {"type":"message_stop"}
`))
	}))
	defer upstream.Close()

	proxy := NewTestProxyBuilder().
		WithSingleCredential("anthropic", config.ProviderTypeAnthropic, upstream.URL, "upstream-key").
		WithForceStreamForTTFT(true).
		Build()
	req := httptest.NewRequest("POST", "/v1/messages", strings.NewReader(`{
		"model":"claude-3-5-sonnet",
		"max_tokens":1024,
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	proxy.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))

	outbound := <-captured
	var outboundBody map[string]any
	require.NoError(t, json.Unmarshal(outbound.body, &outboundBody))
	assert.Equal(t, true, outboundBody["stream"], "outbound Anthropic body must force stream:true")
	assert.NotContains(t, outboundBody, "stream_options", "OpenAI-only stream_options must not leak into the Anthropic body")

	var out struct {
		Type       string `json:"type"`
		StopReason string `json:"stop_reason"`
		Content    []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "message", out.Type)
	assert.Equal(t, "end_turn", out.StopReason)
	require.Len(t, out.Content, 1)
	assert.Equal(t, "text", out.Content[0].Type)
	assert.Equal(t, "Hi there", out.Content[0].Text)
}

// errReader returns up to len(data) bytes, then a transport error instead of
// io.EOF — simulating a mid-stream upstream connection drop.
type errReader struct {
	data []byte
	err  error
	pos  int
}

func (r *errReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, r.err
	}
	n := copy(p, r.data[r.pos:])
	r.pos += n
	return n, nil
}

// TestHandleSimulatedNonStream_MidStreamTransportError verifies a real
// mid-stream error (not EOF) is classified as a failure and returns a masked
// 502 instead of silently serving the truncated partial content as 200.
func TestHandleSimulatedNonStream_MidStreamTransportError(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	sse := openAIChatSSE(
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`,
	)
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(&errReader{data: []byte(sse), err: io.ErrUnexpectedEOF}),
	}
	start := time.Now().Add(-time.Second)
	logCtx := &RequestLogContext{StartTime: start, RequestID: "test-req", Request: req}
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI}
	cred.ResponseHeaders = map[string]string{"X-Pool": "west"}
	prepared := &orchestratedRequest{streaming: false}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, "west", w.Result().Header.Get("X-Pool"))
	require.Equal(t, http.StatusBadGateway, w.Code)
	assert.Equal(t, "failure", logCtx.Status)
	assert.Equal(t, "stream_error", logCtx.StreamOutcome)
	// Final in-memory state only -- writeSimulatedError unconditionally sets
	// logCtx.HTTPStatus itself right after finalizeStreamingLog runs, so this
	// passes either way and is NOT the regression guard for the spend-log bug
	// (see TestFinalizeStreamingLogArgument_UsesClassifiedFailureStatus below,
	// which catches the actual mechanism: what finalizeStreamingLog bakes into
	// the spend log *before* that overwrite ever happens).
	assert.Equal(t, http.StatusBadGateway, logCtx.HTTPStatus)
}

// The spend log is written synchronously inside finalizeStreamingLog, before
// writeSimulatedError's later (client-facing only) assignment to
// logCtx.HTTPStatus -- so the status finalizeStreamingLog is CALLED WITH is
// what actually lands in spend logs/ClickHouse, independent of whatever
// happens to logCtx afterward. This is the real regression guard for the bug
// TestHandleSimulatedNonStream_MidStreamTransportError's own HTTPStatus
// assertion can't catch (writeSimulatedError papers over it in-memory
// either way): previously all three simulated handlers called
// finalizeStreamingLog with resp.StatusCode (the upstream's original 2xx)
// instead of the classified failure status, so a request failing 40+ seconds
// in still logged a clean 200 even though the client got 502/504.
func TestFinalizeStreamingLogArgument_UsesClassifiedFailureStatus(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := &RequestLogContext{
		Request:       httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil),
		StreamOutcome: "stream_error", // what markStreamFailure would have set
	}

	// What handleSimulatedNonStream (and its two siblings) must now pass as
	// finalizeStreamingLog's statusCode argument for a transport failure --
	// simulatedFailureStatus's own result, not resp.StatusCode.
	prx.finalizeStreamingLog(logCtx, 0, nil, "openai", simulatedFailureStatus(context.DeadlineExceeded), false, false)
	assert.Equal(t, http.StatusGatewayTimeout, logCtx.HTTPStatus, "a timeout-shaped failure must bake 504 into the spend log")

	logCtx2 := &RequestLogContext{
		Request:       httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil),
		StreamOutcome: "stream_error",
	}
	prx.finalizeStreamingLog(logCtx2, 0, nil, "openai", simulatedFailureStatus(io.ErrUnexpectedEOF), false, false)
	assert.Equal(t, http.StatusBadGateway, logCtx2.HTTPStatus, "a plain connection-drop failure must bake 502 into the spend log")
}

// A timeout-shaped transport failure classifies as 504, not a bare 502 -- for
// both the client response and the spend log, mirroring the isTimeoutError
// convention used elsewhere (e.g. the "all attempts exhausted" tail).
func TestHandleSimulatedNonStream_TimeoutClassifiesAsGatewayTimeout(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	sse := openAIChatSSE(
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`,
	)
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(&errReader{data: []byte(sse), err: context.DeadlineExceeded}),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-req-timeout", Request: req}
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI}
	prepared := &orchestratedRequest{streaming: false}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	assert.Equal(t, http.StatusGatewayTimeout, w.Code)
	assert.Equal(t, http.StatusGatewayTimeout, logCtx.HTTPStatus)
}

// TestReassembleChatCompletion_Images verifies streamed image deltas (Gemini
// image generation) survive the reassembly, mirroring the non-stream message
// shape instead of being dropped.
func TestReassembleChatCompletion_Images(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"chatcmpl-img","object":"chat.completion.chunk","model":"gemini-2.0-flash","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
		`{"id":"chatcmpl-img","object":"chat.completion.chunk","model":"gemini-2.0-flash","choices":[{"index":0,"delta":{"images":[{"b64_json":"AAAA","type":"image/png"}]},"finish_reason":"stop"}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)

	var out struct {
		Choices []struct {
			Message struct {
				Images []map[string]any `json:"images"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	require.Len(t, out.Choices, 1)
	require.Len(t, out.Choices[0].Message.Images, 1)
	assert.Equal(t, "AAAA", out.Choices[0].Message.Images[0]["b64_json"])
	assert.Equal(t, "image/png", out.Choices[0].Message.Images[0]["type"])
}

// TestReassembleChatCompletion_WebSearch verifies the top-level web_search
// payload of a chunk survives reassembly (it has no field on
// OpenAIStreamingChunk and would otherwise be silently dropped).
func TestReassembleChatCompletion_WebSearch(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"chatcmpl-ws","object":"chat.completion.chunk","model":"gpt-4o","web_search":[{"title":"Result title","url":"https://example.com"}],"choices":[{"index":0,"delta":{"content":"found"},"finish_reason":"stop"}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)

	var out map[string]any
	require.NoError(t, json.Unmarshal(body, &out))
	ws, ok := out["web_search"].([]any)
	require.True(t, ok, "web_search must survive reassembly")
	require.Len(t, ws, 1)
}

// TestHandleSimulatedNonStream_WebSearchHidden verifies HideWebSearchResults
// strips web_search (mirroring the plain non-stream path) and that
// ClientResponseID is captured for billing correlation.
func TestHandleSimulatedNonStream_WebSearchHiddenAndClientResponseID(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	stream := openAIChatSSE(
		`{"id":"chatcmpl-ws","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","web_search":[{"title":"Result title"}],"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
		`{"id":"chatcmpl-ws","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"found"},"finish_reason":"stop"}]}`,
	)
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(stream)),
	}
	logCtx := &RequestLogContext{StartTime: time.Now().Add(-time.Second), RequestID: "test-req", Request: req, HideWebSearchResults: true}
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI}
	prepared := &orchestratedRequest{streaming: false}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code)
	assert.NotContains(t, w.Body.String(), "web_search", "hidden web_search must be stripped")
	assert.Equal(t, "chatcmpl-ws", logCtx.ClientResponseID, "ClientResponseID must be captured for billing correlation")
}

// TestReassembleChatCompletion_NoNullFinishReason verifies a choice that never
// received a terminal finish_reason is emitted without a null value, matching
// the string-only non-stream contract.
func TestReassembleChatCompletion_NoNullFinishReason(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"chatcmpl-nf","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"hi"}}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)
	assert.NotContains(t, string(body), `"finish_reason":null`)
}

// TestSetStreamTrue_PreservesLargeIntegers verifies the JSON round-trip used by
// applyForceStream does not round integers beyond float64 precision (it must
// only add stream/stream_options, never rewrite other fields).
func TestSetStreamTrue_PreservesLargeIntegers(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","seed":9007199254740993,"stream":false}`)
	out := setStreamTrue(reqbody.Parse(body)).Bytes()
	assert.Contains(t, string(out), `"seed":9007199254740993`, "large integer must survive byte-for-byte")
	var raw map[string]any
	require.NoError(t, json.Unmarshal(out, &raw))
	assert.Equal(t, true, raw["stream"])

	withOptions := injectStreamOptions(reqbody.Parse(out)).Bytes()
	assert.Contains(t, string(withOptions), `"seed":9007199254740993`, "injectStreamOptions must preserve large integers too")
}

// TestApplyForceStream_SkipsProxyLike verifies AIR-to-AIR chains are never
// force-streamed: their response path streams SSE straight to the client
// without reassembly, which would break the non-stream contract.
func TestApplyForceStream_SkipsProxyLike(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`)
	cred := &config.CredentialConfig{Name: "air", Type: config.ProviderTypeAIR, BaseURL: "http://peer"}

	out := prx.applyForceStream(credentialPreparedRequest{body: reqbody.New(body), proxyBody: reqbody.New(body), path: "/v1/chat/completions"}, false, cred, req, false)
	assert.Equal(t, string(body), string(out.body.Bytes()), "proxy-like bodies must be left untouched")
	assert.NotContains(t, string(out.body.Bytes()), `"stream":true`)
}

// TestApplyForceStream_NativeResponses verifies that a native-Responses
// credential (Anthropic/Vertex) is now force-streamed too: the outbound body
// must carry stream:true and the forcedNativeNonStream marker must be set.
func TestApplyForceStream_NativeResponses(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	body := []byte(`{"model":"claude-haiku-4.5","input":"hi","stream":false}`)
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}

	out := prx.applyForceStream(credentialPreparedRequest{
		body:            reqbody.New(body),
		proxyBody:       reqbody.New(body),
		path:            "/v1/responses",
		nativeResponses: true,
	}, false, cred, req, false)

	assert.True(t, out.forcedNativeNonStream, "native Responses request must be marked as forced")
	assert.Contains(t, string(out.body.Bytes()), `"stream":true`, "outbound native body must force stream:true")
}

// TestApplyForceStream_NativeResponses_ToggleOff verifies the toggle still gates
// the native path: with the feature off, the native body is left untouched.
func TestApplyForceStream_NativeResponses_ToggleOff(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(false).Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	body := []byte(`{"model":"claude-haiku-4.5","input":"hi","stream":false}`)
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}

	out := prx.applyForceStream(credentialPreparedRequest{
		body:            reqbody.New(body),
		proxyBody:       reqbody.New(body),
		path:            "/v1/responses",
		nativeResponses: true,
	}, false, cred, req, false)

	assert.False(t, out.forcedNativeNonStream)
	assert.NotContains(t, string(out.body.Bytes()), `"stream":true`)
}

// stubProviderResponses is a minimal ProviderResponses used to drive the
// simulated native non-stream handler without registering a real provider
// converter (which would change the behavior of unrelated orchestrator tests).
// Its StreamTo reads the provider SSE (ignored), writes one Responses SSE text
// delta, and reports the terminal Response via onComplete.
type stubProviderResponses struct {
	final *responses.Response
}

func (s *stubProviderResponses) RequestFrom(body []byte) ([]byte, string, error) {
	return body, "application/json", nil
}

func (s *stubProviderResponses) ResponseTo(body []byte, displayModelID string) (*responses.Response, error) {
	return s.final, nil
}

func (s *stubProviderResponses) StreamTo(reader io.Reader, writer io.Writer, displayModelID string,
	meta *responses.ResponsesMetadata, onComplete func(*responses.Response)) error {
	// Emit a Responses-shaped content delta so the TTFT scanner sees real content.
	_, _ = writer.Write([]byte("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n"))
	_, _ = reader.Read(make([]byte, 1)) // consume a byte so the upstream body is read
	if onComplete != nil {
		onComplete(s.final)
	}
	return nil
}

func (s *stubProviderResponses) BuildURL(cred *config.CredentialConfig) string {
	return "http://upstream"
}

func TestSimulatedResponsesUsesCurrentCredential(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	prepared := &orchestratedRequest{}
	serve := func(cred *config.CredentialConfig, converter responses.ProviderResponses, stream string) (*httptest.ResponseRecorder, *RequestLogContext) {
		t.Helper()
		logCtx := &RequestLogContext{Request: req, StartTime: time.Now(), RequestID: "response-format"}
		resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(stream))}
		w := httptest.NewRecorder()
		prx.handleSimulatedNonStream(w, req, resp, prepared, cred, converter, "m", "m", logCtx, nil, "http://upstream", nil,
			false, false, false, logCtx.StartTime, nil, nil, 0)
		return w, logCtx
	}

	native := &config.CredentialConfig{Name: "native", Type: config.ProviderTypeAnthropic}
	prepared.useCredential(native, credentialPreparedRequest{nativeResponses: true})
	w, logCtx := serve(native, nil, "")
	require.Equal(t, http.StatusBadGateway, w.Code)
	require.Equal(t, w.Code, logCtx.HTTPStatus)
	require.Equal(t, "failure", logCtx.Status)

	pass := &config.CredentialConfig{Name: "passthrough", Type: config.ProviderTypeOpenAI}
	prepared.useCredential(pass, credentialPreparedRequest{passthroughResponses: true})
	w, _ = serve(pass, nil, responsesSSE(`{"type":"response.completed","response":{"id":"resp_pass","object":"response","status":"completed","output":[]}}`))
	require.Equal(t, http.StatusOK, w.Code)
	var reply responses.Response
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &reply))
	assert.Equal(t, "resp_pass", reply.ID)

	prepared.useCredential(native, credentialPreparedRequest{nativeResponses: true})
	w, _ = serve(native, &stubProviderResponses{final: &responses.Response{ID: "resp_native", Object: "response"}}, "")
	require.Equal(t, http.StatusOK, w.Code)
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &reply))
	assert.Equal(t, "resp_native", reply.ID)
}

// TestHandleSimulatedNativeNonStream_CapturesTTFT drives the native simulated
// handler directly: the provider answers SSE, the converter folds it into a
// terminal Responses object via onComplete, and the handler must serve
// application/json with the full text, stamping CompletionStartTime (TTFT) on
// the first content delta.
func TestHandleSimulatedNativeNonStream_CapturesTTFT(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/responses",
		strings.NewReader(`{"model":"claude-haiku-4.5","input":"hi"}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")

	provResponses := &stubProviderResponses{final: &responses.Response{
		ID:     "resp_1",
		Object: "response",
		Model:  "claude-haiku-4.5",
		Status: "in_progress",
		Output: []responses.OutputItem{{
			Type:   "message",
			ID:     "msg_1",
			Status: "completed",
			Role:   "assistant",
			Content: []responses.OutputContent{
				{Type: "output_text", Text: "Hello world"},
			},
		}},
		Usage: &responses.Usage{InputTokens: 10, OutputTokens: 5, TotalTokens: 15},
	}}

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader("event: message_start\ndata: {\"type\":\"message_start\"}\n\n")),
	}

	start := time.Now().Add(-time.Second)
	logCtx := &RequestLogContext{StartTime: start, RequestID: "test-native-req", Request: req}
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}
	prepared := &orchestratedRequest{streaming: false, nativeResponses: true, forcedNativeNonStream: true, body: reqbody.New([]byte(`{"model":"claude-haiku-4.5","input":"hi"}`))}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, provResponses, "claude-haiku-4.5", "claude-haiku-4.5",
		logCtx, nil, "http://upstream", prepared.body,
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	require.False(t, logCtx.CompletionStartTime.IsZero(), "TTFT must be stamped on the first content delta")
	assert.GreaterOrEqual(t, logCtx.CompletionStartTime, start)

	var out struct {
		Object string `json:"object"`
		Status string `json:"status"`
		Output []struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "response", out.Object)
	assert.Equal(t, "completed", out.Status)
	require.NotEmpty(t, out.Output)
	require.NotEmpty(t, out.Output[0].Content)
	assert.Equal(t, "Hello world", out.Output[0].Content[0].Text)
}

// TestHandleSimulatedNativeNonStream_SavesResponse verifies store: true on a
// forced native Responses request still persists the terminal object for
// later GET /v1/responses/{id} retrieval — saveResponseFn was previously
// never called on this path, unlike the chat-shaped and passthrough
// reassembly paths.
func TestHandleSimulatedNativeNonStream_SavesResponse(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/responses",
		strings.NewReader(`{"model":"claude-haiku-4.5","input":"hi","store":true}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")

	provResponses := &stubProviderResponses{final: &responses.Response{
		ID:     "resp_1",
		Object: "response",
		Model:  "claude-haiku-4.5",
		Status: "in_progress",
		Output: []responses.OutputItem{{
			Type:   "message",
			ID:     "msg_1",
			Status: "completed",
			Role:   "assistant",
			Content: []responses.OutputContent{
				{Type: "output_text", Text: "Hello world"},
			},
		}},
		Usage: &responses.Usage{InputTokens: 10, OutputTokens: 5, TotalTokens: 15},
	}}

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader("event: message_start\ndata: {\"type\":\"message_start\"}\n\n")),
	}

	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-native-store-req", Request: req}
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}
	prepared := &orchestratedRequest{streaming: false, nativeResponses: true, forcedNativeNonStream: true, body: reqbody.New([]byte(`{"model":"claude-haiku-4.5","input":"hi","store":true}`))}
	w := httptest.NewRecorder()

	var saved *responses.Response
	saveResponseFn := func(r *responses.Response) { saved = r }

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, provResponses, "claude-haiku-4.5", "claude-haiku-4.5",
		logCtx, saveResponseFn, "http://upstream", prepared.body,
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code)
	require.NotNil(t, saved, "saveResponseFn must be called so store: true responses are retrievable later")
	assert.Equal(t, "resp_1", saved.ID)
	assert.Equal(t, "completed", saved.Status)
}

// responsesSSE builds a Responses API SSE body whose terminal event carries the
// full final Response object — the wire format a codex/OpenAI passthrough
// upstream returns.
func responsesSSE(finalJSON string) string {
	var b strings.Builder
	b.WriteString("event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-4o-mini\",\"status\":\"in_progress\"}}\n\n")
	b.WriteString("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n")
	b.WriteString("event: response.completed\ndata: " + finalJSON + "\n\n")
	return b.String()
}

// TestApplyForceStream_PassthroughResponses verifies a codex/OpenAI passthrough
// Responses request is now force-streamed too, with its own marker.
func TestApplyForceStream_PassthroughResponses(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	body := []byte(`{"model":"gpt-4o-mini","input":"hi","stream":false}`)
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}

	out := prx.applyForceStream(credentialPreparedRequest{
		body:                 reqbody.New(body),
		proxyBody:            reqbody.New(body),
		path:                 "/v1/responses",
		passthroughResponses: true,
	}, false, cred, req, false)

	assert.True(t, out.forcedPassthroughNonStream, "passthrough Responses request must be marked as forced")
	assert.Contains(t, string(out.body.Bytes()), `"stream":true`, "outbound body must force stream:true")
	assert.False(t, out.forcedNativeNonStream, "passthrough must not take the native marker")
}

// TestHandleSimulatedPassthroughNonStream_CapturesTTFT drives the passthrough
// simulated handler directly: the upstream SSE is Responses-shaped and its
// terminal event carries the whole Response, which the handler must write back
// as non-stream JSON while stamping TTFT.
func TestHandleSimulatedPassthroughNonStream_CapturesTTFT(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"gpt-4o-mini","input":"hi"}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")

	finalJSON := `{"type":"response.completed","response":{"id":"resp_1","object":"response","model":"gpt-4o-mini","status":"completed","output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hello world"}]}],"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}}}`
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(responsesSSE(finalJSON))),
	}

	start := time.Now().Add(-time.Second)
	logCtx := &RequestLogContext{StartTime: start, RequestID: "test-passthrough-req", Request: req}
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}
	prepared := &orchestratedRequest{streaming: false, passthroughResponses: true, forcedPassthroughNonStream: true, body: reqbody.New([]byte(`{"model":"gpt-4o-mini","input":"hi"}`))}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o-mini", "gpt-4o-mini", logCtx, nil, "http://upstream", prepared.body,
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	require.False(t, logCtx.CompletionStartTime.IsZero(), "TTFT must be stamped on the first content delta")
	assert.GreaterOrEqual(t, logCtx.CompletionStartTime, start)

	var out struct {
		Object string `json:"object"`
		Status string `json:"status"`
		Output []struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "response", out.Object)
	assert.Equal(t, "completed", out.Status)
	require.NotEmpty(t, out.Output)
	require.NotEmpty(t, out.Output[0].Content)
	assert.Equal(t, "Hello world", out.Output[0].Content[0].Text)
}

// TestSimulatedPassthrough_TerminalEventWithoutTypedResponse: a terminal event
// that does not fit responses.Response (here a non-string metadata value) still
// ends the stream. Its response is returned as sent and billed; only the store,
// which needs the typed response, is skipped. It used to be a 502.
func TestSimulatedPassthrough_TerminalEventWithoutTypedResponse(t *testing.T) {
	for _, tt := range []struct {
		name      string
		metadata  string
		wantSaved bool
	}{
		{name: "untyped metadata", metadata: `{"attempt":1}`, wantSaved: false},
		{name: "typed metadata", metadata: `{"attempt":"1"}`, wantSaved: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			finalJSON := `{"type":"response.completed","response":{"id":"resp_1","object":"response","status":"completed","model":"m",` +
				`"metadata":` + tt.metadata + `,"output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hello"}]}],` +
				`"usage":{"input_tokens":700,"output_tokens":42,"total_tokens":742}}}`
			resp := &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader(responsesSSE(finalJSON))),
			}
			prx := NewTestProxyBuilder().WithSingleCredential("intl", config.ProviderTypeOpenAI, "http://x", "key").Build()
			req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
			req.Header.Set("Authorization", "Bearer master-key")
			logCtx := &RequestLogContext{Request: req}
			cred := &config.CredentialConfig{Name: "intl", Type: config.ProviderTypeOpenAI, BaseURL: "http://x"}
			prepared := &orchestratedRequest{passthroughResponses: true, forcedPassthroughNonStream: true, body: reqbody.New([]byte(`{}`))}
			var saved []*responses.Response
			saveFn := func(r *responses.Response) { saved = append(saved, r) }
			w := httptest.NewRecorder()

			prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "m", "m", logCtx, saveFn, "http://x", prepared.body,
				false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

			require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
			var out struct {
				ID       string          `json:"id"`
				Status   string          `json:"status"`
				Metadata json.RawMessage `json:"metadata"`
				Output   []struct {
					Content []struct {
						Text string `json:"text"`
					} `json:"content"`
				} `json:"output"`
			}
			require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
			assert.Equal(t, "resp_1", out.ID)
			assert.Equal(t, "completed", out.Status)
			assert.JSONEq(t, tt.metadata, string(out.Metadata))
			require.Len(t, out.Output, 1)
			require.Len(t, out.Output[0].Content, 1)
			assert.Equal(t, "Hello", out.Output[0].Content[0].Text)

			require.NotNil(t, logCtx.TokenUsage)
			assert.Equal(t, 700, logCtx.TokenUsage.PromptTokens)
			assert.Equal(t, 42, logCtx.TokenUsage.CompletionTokens)
			assert.Equal(t, 742, prx.rateLimiter.GetCurrentTPM("intl"))
			assert.Equal(t, tt.wantSaved, len(saved) == 1)
		})
	}
}

// responsesOnlySSETransport simulates a responses_only upstream (only /v1/responses)
// answering with a Responses API SSE stream — the shape force_stream_for_ttft now
// handles for convertedToResponses requests.
type responsesOnlySSETransport struct {
	t *testing.T
}

func (tr responsesOnlySSETransport) RoundTrip(r *http.Request) (*http.Response, error) {
	assert.Equal(tr.t, "/v1/responses", r.URL.Path,
		"AIR must call the provider's native /v1/responses for a responses_only model")
	body, err := io.ReadAll(r.Body)
	require.NoError(tr.t, err)
	var reqBody map[string]interface{}
	require.NoError(tr.t, json.Unmarshal(body, &reqBody))
	assert.Contains(tr.t, reqBody, "input", "outbound body must be Responses-API-shaped")
	assert.NotContains(tr.t, reqBody, "messages")
	assert.Equal(tr.t, true, reqBody["stream"], "force_stream_for_ttft must set stream:true")

	sse := "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-5-pro\",\"status\":\"in_progress\"}}\n\n" +
		"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"4\"}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"msg_1\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"4\",\"annotations\":[]}]}],\"usage\":{\"input_tokens\":9,\"output_tokens\":1,\"total_tokens\":10}}}\n\n"
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(sse)),
		Request:    r,
	}, nil
}

// TestProxyRequest_ForceStream_ResponsesOnly_ChatEndpoint verifies the
// convertedToResponses path now measures TTFT: the client asks for a
// non-streaming /v1/chat/completions against a responses_only model, the
// outbound body is converted to Responses shape and forced to stream, and the
// client still receives reassembled Chat-Completions JSON.
func TestProxyRequest_ForceStream_ResponsesOnly_ChatEndpoint(t *testing.T) {
	credential := config.CredentialConfig{Name: "openai_main", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.openai.com", APIKey: "provider-key", RPM: -1, TPM: -1}
	prx := NewTestProxyBuilder().WithCredentials(credential).WithForceStreamForTTFT(true).Build()
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-5-pro", ResponsesOnly: true, Credential: "openai_main", RPM: -1, TPM: -1},
	})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{credential})
	prx.client.Transport = responsesOnlySSETransport{t: t}

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"gpt-5-pro","max_tokens":64,"messages":[{"role":"user","content":"2+2?"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	var resp map[string]interface{}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &resp), "client must receive Chat-Completions JSON, got: %s", w.Body.String())
	assert.Equal(t, "chat.completion", resp["object"])
	choices := resp["choices"].([]interface{})
	require.Len(t, choices, 1)
	choice := choices[0].(map[string]interface{})
	assert.Equal(t, "stop", choice["finish_reason"])
	assert.Equal(t, "4", choice["message"].(map[string]interface{})["content"])
}

// completionsSSE builds a legacy OpenAI Completions SSE body
// (choices[].text, object "text_completion").
func completionsSSE(payloads ...string) string {
	var b strings.Builder
	for _, p := range payloads {
		b.WriteString("data: " + p + "\n\n")
	}
	b.WriteString("data: [DONE]\n\n")
	return b.String()
}

func TestReassembleCompletions_Basic(t *testing.T) {
	stream := completionsSSE(
		`{"id":"cmpl-1","object":"text_completion","created":1,"model":"gpt-3.5-turbo-instruct","choices":[{"text":"Hel","index":0,"finish_reason":null}]}`,
		`{"id":"cmpl-1","object":"text_completion","created":1,"model":"gpt-3.5-turbo-instruct","choices":[{"text":"lo","index":0,"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`,
	)
	body := reassembleCompletions([]byte(stream))
	require.NotNil(t, body)
	var out struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Index        int    `json:"index"`
			Text         string `json:"text"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			TotalTokens int `json:"total_tokens"`
		} `json:"usage"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	assert.Equal(t, "cmpl-1", out.ID)
	assert.Equal(t, "text_completion", out.Object)
	assert.Equal(t, "gpt-3.5-turbo-instruct", out.Model)
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "Hello", out.Choices[0].Text)
	assert.Equal(t, "stop", out.Choices[0].FinishReason)
	assert.Equal(t, 5, out.Usage.TotalTokens)
}

// TestProxyRequest_ForceStream_Completions verifies the legacy /v1/completions
// path: with force_stream_for_ttft on, the outbound body is forced to stream and
// the client still receives a text_completion JSON body (not a chat-completion
// one, and not an empty message.content).
func TestProxyRequest_ForceStream_Completions(t *testing.T) {
	var gotBody string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		gotBody = string(b)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(completionsSSE(
			`{"id":"cmpl-9","object":"text_completion","created":1,"model":"gpt-3.5-turbo-instruct","choices":[{"text":"PONG","index":0,"finish_reason":"stop"}]}`,
		)))
	}))
	defer upstream.Close()

	p := NewTestProxyBuilder().
		WithSingleCredential("openai", config.ProviderTypeOpenAI, upstream.URL, "k").
		WithForceStreamForTTFT(true).Build()
	req := httptest.NewRequest("POST", "/v1/completions", strings.NewReader(`{"model":"gpt-3.5-turbo-instruct","prompt":"say hi","stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	p.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	var outbound map[string]any
	require.NoError(t, json.Unmarshal([]byte(gotBody), &outbound))
	assert.Equal(t, true, outbound["stream"], "outbound completions body must force stream:true")

	var out struct {
		Object  string `json:"object"`
		Choices []struct {
			Text         string `json:"text"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "text_completion", out.Object, "client must receive text_completion, got: %s", w.Body.String())
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "PONG", out.Choices[0].Text)
}

// TestApplyForceStream_ChatSetsForcedMarker verifies a normal chat request
// forced to stream carries the forcedChatNonStream marker, which the converter
// call site uses to build a streaming upstream URL (Vertex/Gemini).
func TestApplyForceStream_ChatSetsForcedMarker(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":false}`)
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}

	out := prx.applyForceStream(credentialPreparedRequest{body: reqbody.New(body), proxyBody: reqbody.New(body), path: "/v1/chat/completions"}, false, cred, req, false)

	assert.True(t, out.forcedChatNonStream, "chat request must carry the forced marker")
	assert.Contains(t, string(out.body.Bytes()), `"stream":true`)
}

// TestForceStream_GeminiChat_UsesStreamingURL verifies that with
// force_stream_for_ttft on, a non-streaming gemini chat request reaches the
// upstream's streaming URL (streamGenerateContent), so the simulated path can
// reassemble it and measure TTFT.
func TestForceStream_GeminiChat_UsesStreamingURL(t *testing.T) {
	var gotPath string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":1,\"totalTokenCount\":4}}\n\n"))
	}))
	defer upstream.Close()

	proxy := NewTestProxyBuilder().
		WithSingleCredential("gemini", config.ProviderTypeGemini, upstream.URL, "k").
		WithForceStreamForTTFT(true).
		Build()
	req := httptest.NewRequest("POST", "/v1/chat/completions",
		strings.NewReader(`{"model":"gemini-2.5-flash","messages":[{"role":"user","content":"hi"}],"stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	proxy.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Contains(t, gotPath, "streamGenerateContent", "gemini upstream must be called on the streaming URL")
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
}

// TestReassembleChatCompletion_Logprobs verifies per-token logprobs streamed by
// the upstream (one content entry per chunk) survive reassembly into the
// non-stream choice, matching the plain non-stream response shape.
func TestReassembleChatCompletion_Logprobs(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"","role":"assistant"},"logprobs":{"content":[],"refusal":null}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.1,"top_logprobs":[{"token":"Hi","logprob":-0.1}]}],"refusal":null}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"!"},"logprobs":{"content":[{"token":"!","logprob":-0.5,"top_logprobs":[{"token":"!","logprob":-0.5}]}],"refusal":null}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			Logprobs *struct {
				Content []struct {
					Token string `json:"token"`
				} `json:"content"`
			} `json:"logprobs"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "Hi!", out.Choices[0].Message.Content)
	require.NotNil(t, out.Choices[0].Logprobs, "logprobs must survive reassembly")
	require.Len(t, out.Choices[0].Logprobs.Content, 2)
	assert.Equal(t, "Hi", out.Choices[0].Logprobs.Content[0].Token)
	assert.Equal(t, "!", out.Choices[0].Logprobs.Content[1].Token)
}

// TestReassembleChatCompletion_NoLogprobsWhenAbsent verifies logprobs is null
// for an ordinary stream that never carried it, as the plain non-stream
// response has it.
func TestReassembleChatCompletion_NoLogprobsWhenAbsent(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)
	assert.Contains(t, string(body), `"logprobs":null`)
}

// TestReassembleChatCompletion_Annotations verifies url_citation annotations
// streamed on delta.annotations survive reassembly into message.annotations,
// matching the non-stream shape.
func TestReassembleChatCompletion_Annotations(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant","content":"see "}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"here","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com","title":"t"}}]}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)
	var out struct {
		Choices []struct {
			Message struct {
				Content     string `json:"content"`
				Annotations []struct {
					Type string `json:"type"`
				} `json:"annotations"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "see here", out.Choices[0].Message.Content)
	require.Len(t, out.Choices[0].Message.Annotations, 1, "annotations must survive reassembly")
	assert.Equal(t, "url_citation", out.Choices[0].Message.Annotations[0].Type)
}

// TestReassembleChatCompletion_MessageAnnotationsCarrier verifies the
// non-standard choices[].message.annotations carrier some aggregators
// (Requesty) use instead of delta.annotations also survives reassembly.
func TestReassembleChatCompletion_MessageAnnotationsCarrier(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"message":{"annotations":[{"type":"url_citation"}]}}]}`,
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)
	var out struct {
		Choices []struct {
			Message struct {
				Annotations []struct {
					Type string `json:"type"`
				} `json:"annotations"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	require.Len(t, out.Choices, 1)
	require.Len(t, out.Choices[0].Message.Annotations, 1, "message.annotations carrier must survive reassembly")
	assert.Equal(t, "url_citation", out.Choices[0].Message.Annotations[0].Type)
}

// TestReassembleChatCompletion_NoAnnotationsWhenAbsent verifies the
// annotations field is omitted entirely for an ordinary stream that never
// carried any, keeping the plain non-stream shape.
func TestReassembleChatCompletion_NoAnnotationsWhenAbsent(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"c1","object":"chat.completion.chunk","model":"gpt-4o-mini","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":"stop"}]}`,
	)
	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)
	assert.NotContains(t, string(body), `"annotations"`)
}

// TestApplyForceStream_SkipsNonChatPaths is a regression guard: force_stream_for_ttft
// must only touch chat-shaped endpoints. Images and embeddings previously got a
// stray "stream": true and their providers reject it (gpt-image-1-mini 400
// "unknown parameter: stream"), breaking a request that worked with the toggle off.
func TestApplyForceStream_SkipsNonChatPaths(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}
	req := httptest.NewRequest("POST", "/v1/images/generations", strings.NewReader(`{}`))

	for _, c := range []struct{ path, body string }{
		{"/v1/images/generations", `{"model":"gpt-image-1","prompt":"x"}`},
		{"/v1/images/edits", `{"model":"gpt-image-1","prompt":"x"}`},
		{"/v1/embeddings", `{"model":"text-embedding-3-small","input":"hi"}`},
	} {
		out := prx.applyForceStream(credentialPreparedRequest{body: reqbody.New([]byte(c.body)), proxyBody: reqbody.New([]byte(c.body)), path: c.path}, false, cred, req, false)
		assert.NotContains(t, string(out.body.Bytes()), `"stream":true`, "path %s must not be force-streamed", c.path)
	}
}

// TestApplyForceStream_TouchesChatPaths confirms the chat-shaped endpoints are
// still forced (the fix must not disable the feature).
func TestApplyForceStream_TouchesChatPaths(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
	cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}

	for _, path := range []string{"/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions"} {
		req := httptest.NewRequest("POST", path, strings.NewReader(`{}`))
		body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
		out := prx.applyForceStream(credentialPreparedRequest{body: reqbody.New(body), proxyBody: reqbody.New(body), path: path}, false, cred, req, false)
		assert.Contains(t, string(out.body.Bytes()), `"stream":true`, "path %s must be force-streamed", path)
	}
}

// TestApplyForceStream_OrganizationOptOut pins the forceStreamForTTFTDisabled
// gate across every branch applyForceStream can take: an opted-out
// organization's request must reach upstream exactly as the client sent it,
// with none of the forced* markers set, on every one of them -- a future
// branch added below the gate must opt into forcing explicitly, not inherit
// it by accident.
func TestApplyForceStream_OrganizationOptOut(t *testing.T) {
	openaiCred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}
	anthropicCred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}

	cases := []struct {
		name string
		path string
		cred *config.CredentialConfig
		req  credentialPreparedRequest
	}{
		{
			name: "native Responses",
			path: "/v1/responses",
			cred: anthropicCred,
			req: credentialPreparedRequest{
				path:            "/v1/responses",
				nativeResponses: true,
				body:            reqbody.New([]byte(`{"model":"claude-haiku-4.5","input":"hi","stream":false}`)),
			},
		},
		{
			name: "passthrough Responses",
			path: "/v1/responses",
			cred: openaiCred,
			req: credentialPreparedRequest{
				path:                 "/v1/responses",
				passthroughResponses: true,
				body:                 reqbody.New([]byte(`{"model":"gpt-4o-mini","input":"hi","stream":false}`)),
			},
		},
		{
			name: "chat completions",
			path: "/v1/chat/completions",
			cred: openaiCred,
			req: credentialPreparedRequest{
				path: "/v1/chat/completions",
				body: reqbody.New([]byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":false}`)),
			},
		},
		{
			name: "messages",
			path: "/v1/messages",
			cred: anthropicCred,
			req: credentialPreparedRequest{
				path: "/v1/messages",
				body: reqbody.New([]byte(`{"model":"claude-haiku-4.5","messages":[{"role":"user","content":"hi"}],"stream":false}`)),
			},
		},
	}

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
			httpReq := httptest.NewRequest("POST", c.path, strings.NewReader(`{}`))

			optedOut := prx.applyForceStream(c.req, false, c.cred, httpReq, true)
			assert.NotContains(t, string(optedOut.body.Bytes()), `"stream":true`,
				"%s: an opted-out organization's body must reach upstream unchanged", c.name)
			assert.False(t, optedOut.forcedNativeNonStream, "%s: opt-out must not set forcedNativeNonStream", c.name)
			assert.False(t, optedOut.forcedPassthroughNonStream, "%s: opt-out must not set forcedPassthroughNonStream", c.name)
			assert.False(t, optedOut.forcedChatNonStream, "%s: opt-out must not set forcedChatNonStream", c.name)

			forced := prx.applyForceStream(c.req, false, c.cred, httpReq, false)
			assert.Contains(t, string(forced.body.Bytes()), `"stream":true`,
				"%s: without the opt-out the global toggle must still force stream:true", c.name)
		})
	}
}

// TestSimulatedPassthrough_DataWithoutSpace covers upstreams that emit SSE
// frames as "data:{...}" (no space after the colon, which the SSE spec allows
// and e.g. Alibaba DashScope through a proxy does). The reassembly must still
// find the terminal response.completed event and return the non-stream JSON.
func TestSimulatedPassthrough_DataWithoutSpace(t *testing.T) {
	sse := "id:1\n" +
		"event:response.created\n" +
		"data:{\"type\":\"response.created\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n" +
		"event:response.output_text.delta\n" +
		"data:{\"type\":\"response.output_text.delta\",\"delta\":\"PONG\"}\n\n" +
		"event:response.completed\n" +
		"data:{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"m1\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"PONG\"}]}],\"usage\":{\"input_tokens\":3,\"output_tokens\":1,\"total_tokens\":4}}}\n\n" +
		"data:[DONE]\n\n"

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(sse)),
	}
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")
	logCtx := &RequestLogContext{Request: req}
	cred := &config.CredentialConfig{Name: "intl", Type: config.ProviderTypeOpenAI, BaseURL: "http://x"}
	prepared := &orchestratedRequest{passthroughResponses: true, forcedPassthroughNonStream: true, body: reqbody.New([]byte(`{}`))}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "m", "m", logCtx, nil, "http://x", prepared.body,
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
	var out struct {
		Object string `json:"object"`
		Status string `json:"status"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "response", out.Object)
	assert.Equal(t, "completed", out.Status)
}

// hijackAfterPartialSSE writes one SSE chunk, flushes it, then closes the raw
// TCP connection without a proper chunk terminator -- the real-transport
// equivalent of errReader's io.ErrUnexpectedEOF, used to exercise
// handleSimulatedNonStream's retry through the full ProxyRequest path
// (sendToCredential does a real p.client.Do, so a synthetic *http.Response
// like errReader's can't stand in for a credential being retried onto).
func hijackAfterPartialSSE(w http.ResponseWriter, partial string) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, partial)
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
	if hj, ok := w.(http.Hijacker); ok {
		if conn, _, err := hj.Hijack(); err == nil {
			_ = conn.Close()
		}
	}
}

// TestHandleSimulatedNonStream_TransportFailureRetriesOnNextCredential
// verifies the user-requested fix: a transport break mid-stream on the
// force_stream_for_ttft path (what today's acompletion incident hit) now
// retries on the next credential instead of failing the client outright --
// nothing was ever written to the client for the dead primary attempt, so
// the retry is fully transparent.
func TestHandleSimulatedNonStream_TransportFailureRetriesOnNextCredential(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		hijackAfterPartialSSE(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"fallback answer"},"finish_reason":"stop"}]}`,
		))
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).WithForceStreamForTTFT(true).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(1), secondaryHits.Load())

	var out struct {
		Object  string `json:"object"`
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "chat.completion", out.Object)
	require.Len(t, out.Choices, 1)
	assert.Equal(t, "fallback answer", out.Choices[0].Message.Content)
}

// TestHandleSimulatedNonStream_TransportFailureExhaustsRetries verifies that
// once every available credential has broken transport mid-stream, the
// client still gets the classified 502 (not a masked 200) -- the retry adds
// a chance to recover, it doesn't change the final failure contract.
func TestHandleSimulatedNonStream_TransportFailureExhaustsRetries(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		hijackAfterPartialSSE(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		hijackAfterPartialSSE(w, `data: {"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"also partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(1).WithForceStreamForTTFT(true).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadGateway, w.Code, w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(1), secondaryHits.Load())
}

// TestHandleSimulatedNonStream_OverflowDoesNotRetry verifies overflow stays
// non-retryable (explicitly out of scope, see simulatedNonStreamAttemptResult's
// doc): a different credential isn't expected to fix a response that is a
// size property of the content itself, so the second credential must never
// be hit even though one is available.
func TestHandleSimulatedNonStream_OverflowDoesNotRetry(t *testing.T) {
	var secondaryHits atomic.Int32
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"fallback"},"finish_reason":"stop"}]}`,
		))
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).Build()
	prx.maxResponseBodySize = 20 // tiny: the SSE chunk below is well over this

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	sse := openAIChatSSE(
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"this content is definitely longer than twenty bytes"},"finish_reason":"stop"}]}`,
	)
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(sse)),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-req-overflow", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid"}
	prepared := &orchestratedRequest{streaming: false}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusBadGateway, w.Code)
	assert.Equal(t, int32(0), secondaryHits.Load(), "overflow must not retry on another credential")
}

// TestResetSimulatedAttemptState_ClearsPriorAttemptFields is the direct
// regression guard for the field-leak bug: markStreamFailure/
// markProxyProviderStreamError write Status/StreamOutcome/ErrorMsg/
// ErrorBodyRaw/ClientResponseBody/ErrorOrigin/HTTPStatus straight onto
// logCtx, and CompletionStartTime gets stamped by the stream scanner --
// resetSimulatedAttemptState must zero all of them so a dead attempt never
// leaks into a later attempt's outcome on the same logCtx.
func TestResetSimulatedAttemptState_ClearsPriorAttemptFields(t *testing.T) {
	logCtx := &RequestLogContext{
		Status:              "failure",
		StreamOutcome:       "stream_error",
		ErrorMsg:            "stream_error",
		ErrorBodyRaw:        `{"error":"boom"}`,
		ClientResponseBody:  `{"error":"boom"}`,
		ErrorOrigin:         ErrorOriginUnclassifiedStreamError,
		HTTPStatus:          http.StatusBadGateway,
		CompletionStartTime: time.Now(),
	}

	resetSimulatedAttemptState(logCtx)

	assert.Empty(t, logCtx.Status)
	assert.Empty(t, logCtx.StreamOutcome)
	assert.Empty(t, logCtx.ErrorMsg)
	assert.Empty(t, logCtx.ErrorBodyRaw)
	assert.Empty(t, logCtx.ClientResponseBody)
	assert.Empty(t, string(logCtx.ErrorOrigin))
	assert.Zero(t, logCtx.HTTPStatus)
	assert.True(t, logCtx.CompletionStartTime.IsZero())

	assert.NotPanics(t, func() { resetSimulatedAttemptState(nil) })
}

// TestHandleSimulatedNonStream_SuccessfulRetryLogsSuccess is the end-to-end
// regression guard: a transport failure on the first credential that is then
// retried away to a successful second credential must log the request as a
// success. Before resetSimulatedAttemptState, the first attempt's
// markStreamFailure call left Status="failure"/StreamOutcome="stream_error"
// stamped on logCtx, and finalizeStreamingLog's own
// `StreamOutcome == "stream_error"` check then forced Status back to
// "failure" even though the client received a clean 200 -- the spend log
// disagreed with what was actually served.
func TestHandleSimulatedNonStream_SuccessfulRetryLogsSuccess(t *testing.T) {
	var secondaryHits atomic.Int32
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"fallback answer"},"finish_reason":"stop"}]}`,
		))
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).WithDrainUpstreamOnAbort(true).Build()
	transport := &contextRecordingTransport{RoundTripper: prx.client.Transport}
	prx.client.Transport = transport

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	// Primary answers with a real content chunk (so CompletionStartTime gets
	// stamped) before the transport breaks -- the exact shape that leaked a
	// stale TTFT and failure status into the eventual successful attempt.
	sse := openAIChatSSE(
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`,
	)
	primaryCtx, cancelPrimary := context.WithCancel(req.Context())
	defer cancelPrimary()
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body: &cancelOnCloseBody{
			ReadCloser: io.NopCloser(&errReader{data: []byte(sse), err: io.ErrUnexpectedEOF}),
			cancel:     cancelPrimary,
		},
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-req-retry-logs-success", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid"}
	prepared := &orchestratedRequest{streaming: false}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), secondaryHits.Load())
	assert.ErrorIs(t, primaryCtx.Err(), context.Canceled)
	require.NotNil(t, transport.upstreamCtx)
	assert.ErrorIs(t, transport.upstreamCtx.Err(), context.Canceled)

	assert.Equal(t, "success", logCtx.Status, "the dead primary attempt must not leak 'failure' into a successfully retried request")
	assert.NotEqual(t, "stream_error", logCtx.StreamOutcome)
	assert.Empty(t, logCtx.ErrorMsg)
	assert.Equal(t, http.StatusOK, logCtx.HTTPStatus)
}

// TestHandleSimulatedNonStream_SuccessfulRetryDoesNotLeakTokenUsage is the
// billing-side counterpart of the Status/StreamOutcome leak above: logCtx.
// TokenUsage is accumulated across chunks with MergeNonZero (a zero/absent
// field never overwrites an already-merged non-zero one), so cached-token
// and web-search usage a dead first attempt reported must not survive into a
// second attempt that reports neither -- otherwise the successful response
// gets billed for cache reads and web searches it never actually used.
func TestHandleSimulatedNonStream_SuccessfulRetryDoesNotLeakTokenUsage(t *testing.T) {
	var secondaryHits atomic.Int32
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"fallback answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`,
		))
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	// Primary reports cached-token and web-search usage before the transport
	// breaks -- a provider's first usage-bearing chunk (cache/search tooling)
	// can easily arrive before a later mid-stream disconnect.
	sse := openAIChatSSE(
		`{"id":"chatcmpl-1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"prompt_tokens_details":{"cached_tokens":999},"web_search_requests":3}}`,
	)
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(&errReader{data: []byte(sse), err: io.ErrUnexpectedEOF}),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-req-retry-token-usage", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid"}
	prepared := &orchestratedRequest{streaming: false}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o", "gpt-4o",
		logCtx, nil, "http://upstream", reqbody.Parse([]byte(`{"model":"gpt-4o","messages":[]}`)),
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), secondaryHits.Load())
	require.NotNil(t, logCtx.TokenUsage)

	assert.Equal(t, 10, logCtx.TokenUsage.PromptTokens)
	assert.Equal(t, 5, logCtx.TokenUsage.CompletionTokens)
	assert.Zero(t, logCtx.TokenUsage.CachedInputTokens, "cached-token usage from the dead primary attempt must not be billed on the successful retry")
	assert.Zero(t, logCtx.TokenUsage.WebSearchRequests, "web-search usage from the dead primary attempt must not be billed on the successful retry")
}

// TestHandleSimulatedNonStream_RetryOntoHTTPErrorUsesNextCredential covers a
// gap the plain transport-retry tests miss: a retried credential can answer
// with an HTTP error (429, 5xx) instead of a stream. Before the fix, that error
// body was fed into the SSE reassembler, which found no content and reported a
// terminal 502 -- never trying the healthy credential still left in the pool.
// A retryable status must be classified like the main retry loop does and move
// on to the next credential.
func TestHandleSimulatedNonStream_RetryOntoHTTPErrorUsesNextCredential(t *testing.T) {
	var primaryHits, secondaryHits, thirdHits atomic.Int32
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		hijackAfterPartialSSE(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer primary.Close()
	// Secondary answers 429 (retryable), not a stream.
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"message":"rate limited","type":"rate_limit_error"}}`)
	}))
	defer secondary.Close()
	third := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		thirdHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c3","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"third works"},"finish_reason":"stop"}]}`,
		))
	}))
	defer third.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "third", Type: config.ProviderTypeOpenAI, BaseURL: third.URL, APIKey: "third-key", Priority: 2, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(3).WithForceStreamForTTFT(true).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(1), secondaryHits.Load())
	assert.Equal(t, int32(1), thirdHits.Load(), "a retryable HTTP error on the second credential must not stop the retry chain")
}

// TestHandleSimulatedNonStream_RetryHTTPErrorsExhaustedSurfacesRealStatus: when
// every remaining credential answers a retryable HTTP error, the client gets
// the real upstream status (429) rather than a generic 502.
func TestHandleSimulatedNonStream_RetryHTTPErrorsExhaustedSurfacesRealStatus(t *testing.T) {
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hijackAfterPartialSSE(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"message":"rate limited","type":"rate_limit_error"}}`)
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(3).WithForceStreamForTTFT(true).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusTooManyRequests, w.Code, w.Body.String())
}

// TestHandleSimulatedNonStream_MidStreamBreakRecordsCredentialError covers the
// accounting gap around the transport-retry: a credential whose stream breaks
// mid-body (after the 200 header, so sendToCredential's own transport-failure
// recording never runs) was retried away without being counted against it --
// no balancer RecordResponse, no CredentialErrorsTotal. A credential that keeps
// dropping streams was invisible to fail2ban and the error metric.
func TestHandleSimulatedNonStream_MidStreamBreakRecordsCredentialError(t *testing.T) {
	monitoring.CredentialErrorsTotal.Reset()

	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hijackAfterPartialSSE(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"fallback answer"},"finish_reason":"stop"}]}`,
		))
	}))
	defer secondary.Close()

	builder := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "breaker", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "healthy", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).WithForceStreamForTTFT(true)
	builder.config.Metrics = monitoring.New(true)
	prx := builder.Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())

	count := testutil.ToFloat64(monitoring.CredentialErrorsTotal.WithLabelValues("breaker"))
	assert.Equal(t, float64(1), count, "a credential whose stream breaks mid-body must record one CredentialErrorsTotal")
	// The companion balancer.RecordResponse call is asserted indirectly: the
	// test balancer's fail2ban tracks 500s, so a 502 recorded for the breaker
	// would ban it after maxAttempts; here one call is below the threshold, so
	// the observable surface is the metric above.
}

// TestHandleSimulatedNonStream_Surfaced429CarriesRetryAfter: a 429 that the
// retry chain surfaces to the client (every remaining credential answered a
// retryable error) must carry a Retry-After header, exactly as the main loop's
// final-error path adds via ensureRetryAfterOn429 -- otherwise a client told to
// back off has no hint and hammers the pool immediately.
func TestHandleSimulatedNonStream_Surfaced429CarriesRetryAfter(t *testing.T) {
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hijackAfterPartialSSE(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"message":"rate limited","type":"rate_limit_error"}}`)
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(3).WithForceStreamForTTFT(true).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusTooManyRequests, w.Code, w.Body.String())
	assert.NotEmpty(t, w.Header().Get("Retry-After"), "a surfaced 429 must carry a Retry-After header")
}

// TestHandleSimulatedNonStream_SurfacedErrorReportsFailingCredentialURL: the
// spend row's api_base is derived from logCtx.TargetURL, which targetURL is
// captured by value at attempt 0 -- so a surfaced error on a retried credential
// must report that credential's URL, not the original one's, and must be set
// before finalizeStreamingLog writes the row.
func TestHandleSimulatedNonStream_SurfacedErrorReportsFailingCredentialURL(t *testing.T) {
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hijackAfterPartialSSE(w, `data: {"id":"c1","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}`+"\n\n")
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"message":"bad request","type":"invalid_request_error"}}`)
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).WithForceStreamForTTFT(true).Build()
	setTestModelPrice(prx, "gpt-4o", &models.ModelPrice{InputCostPerToken: 0.001, OutputCostPerToken: 0.001})
	db := &stubLiteLLMManager{}
	prx.LiteLLMDB = db

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{
		"model":"gpt-4o",
		"messages":[{"role":"user","content":"hi"}],
		"stream":false
	}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
	require.Len(t, db.loggedEntries, 1)
	wantHost := strings.TrimPrefix(secondary.URL, "http://")
	assert.Equal(t, wantHost, db.loggedEntries[0].APIBase,
		"the spend row's api_base must name the credential that actually failed, not the original one")
}

// TestReassembleChatCompletion_SameIndexDistinctToolCalls is the reassembler's
// defensive half of the tool-call-index fix (see the Anthropic converter's
// ToolCallIndexAdvanceWithoutStop test): if a Chat-SSE stream still carries two
// distinct tool calls under one index, stitching strictly by index would append
// the second call's name and arguments onto the first, yielding one call named
// "bashavito_..." with two JSON objects in arguments (the Avito incident). A
// differing non-empty id under a taken index must open a new call instead.
func TestReassembleChatCompletion_SameIndexDistinctToolCalls(t *testing.T) {
	stream := openAIChatSSE(
		`{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant"}}]}`,
		`{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"toolu_bash","type":"function","function":{"name":"bash"}}]}}]}`,
		`{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"command\":\"ls\"}"}}]}}]}`,
		`{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"toolu_avito","type":"function","function":{"name":"avito_internal_knowledge_search_tool"}}]}}]}`,
		`{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"query\":\"x\"}"}}]}}]}`,
		`{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
	)

	body := reassembleChatCompletion([]byte(stream))
	require.NotNil(t, body)

	var out struct {
		Choices []struct {
			Message struct {
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(body, &out))
	require.Len(t, out.Choices, 1)
	tcs := out.Choices[0].Message.ToolCalls
	require.Len(t, tcs, 2, "two distinct ids under one index must stay two calls")

	assert.Equal(t, "bash", tcs[0].Function.Name)
	assert.Equal(t, `{"command":"ls"}`, tcs[0].Function.Arguments)
	assert.Equal(t, "avito_internal_knowledge_search_tool", tcs[1].Function.Name)
	assert.Equal(t, `{"query":"x"}`, tcs[1].Function.Arguments)
	assert.NotContains(t, tcs[0].Function.Name, "avito", "first call must not absorb the second call's name")
}

// errorPropagatingProviderResponses is a local, registry-free
// responses.ProviderResponses stand-in that -- unlike stubProviderResponses
// above -- genuinely forwards whatever its reader returns instead of always
// succeeding. Used to exercise attemptSimulatedNativeNonStream's own
// transport-failure classification directly (no package-level registration
// of a real provider needed: internal/proxy's test binary never imports
// internal/converter/anthropic/responses, so registering it here as a
// package-level init side effect would leak into unrelated orchestrator
// tests that assert on native-Responses classification for other models).
type errorPropagatingProviderResponses struct {
	final *responses.Response
}

func (s *errorPropagatingProviderResponses) RequestFrom(body []byte) ([]byte, string, error) {
	return body, "application/json", nil
}

func (s *errorPropagatingProviderResponses) ResponseTo(body []byte, displayModelID string) (*responses.Response, error) {
	return s.final, nil
}

func (s *errorPropagatingProviderResponses) StreamTo(reader io.Reader, writer io.Writer, displayModelID string,
	meta *responses.ResponsesMetadata, onComplete func(*responses.Response)) error {
	if _, err := io.Copy(writer, reader); err != nil {
		return err
	}
	if onComplete != nil {
		onComplete(s.final)
	}
	return nil
}

func (s *errorPropagatingProviderResponses) BuildURL(cred *config.CredentialConfig) string {
	return "http://upstream"
}

// TestHandleSimulatedNativeNonStream_TransportFailureRetriesOnNextCredential
// mirrors TestHandleSimulatedNonStream_TransportFailureRetriesOnNextCredential
// for the native-Responses path (Anthropic/Vertex): a transport break on the
// first credential must retry on the next one instead of failing outright --
// before retry support existed here, handleSimulatedNativeNonStream had no
// way to try another credential at all. The retried-onto credential answers
// a retryable HTTP error (429) rather than a second stream: sendToCredential
// classifies that status before ever building a provResponses for it (see
// errorPropagatingProviderResponses's doc comment for why this test cannot
// use a second real native stream), so this still exercises the full retry
// loop -- nextRetryCredential, sendToCredential, the ban-signal/metrics
// accounting -- without a package-level provider registration.
func TestHandleSimulatedNativeNonStream_TransportFailureRetriesOnNextCredential(t *testing.T) {
	var secondaryHits atomic.Int32
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"message":"rate limited","type":"rate_limit_error"}}`)
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeAnthropic, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeAnthropic, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).Build()

	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	// Primary answers with real content before the transport breaks.
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(&errReader{data: []byte("partial content"), err: io.ErrUnexpectedEOF}),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-native-retry", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeAnthropic, BaseURL: "http://primary.invalid"}
	nativeBody := []byte(`{"model":"claude-haiku-4.5","input":"hi"}`)
	prepared := &orchestratedRequest{
		streaming: false, nativeResponses: true, forcedNativeNonStream: true,
		body: reqbody.New(nativeBody), responsesMetadata: &responses.ResponsesMetadata{},
		// nextRetryCredential rebuilds the retry request from these base*
		// fields (prepareRequestForCredential), not from body/realModelID --
		// without them the retry attempt gets an empty/mismatched body.
		baseBody: reqbody.New(nativeBody), baseProxyBody: reqbody.New(nativeBody), baseRealModelID: "claude-haiku-4.5", basePath: "/v1/responses",
		isResponsesAPI: true,
	}
	provResponses := &errorPropagatingProviderResponses{final: &responses.Response{
		ID: "resp_1", Object: "response", Model: "claude-haiku-4.5", Status: "in_progress",
	}}
	w := httptest.NewRecorder()

	// Calling the handler directly (not through ProxyRequest) skips the main
	// loop's own seeding of triedCreds with the initial credential's name --
	// without it, a second retry attempt (there is no third credential, but
	// the loop still tries) would be free to pick "primary" right back.
	triedCreds := map[string]bool{"primary": true}
	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, provResponses, "claude-haiku-4.5", "claude-haiku-4.5",
		logCtx, nil, "http://upstream", prepared.body,
		false, false, false, time.Now(), triedCreds, map[string]bool{"primary": true}, 0)

	require.Equal(t, http.StatusTooManyRequests, w.Code, w.Body.String())
	assert.Equal(t, int32(1), secondaryHits.Load(), "a transport break on the first credential must retry on the next one")
}

// TestHandleSimulatedPassthroughNonStream_TransportFailureRetriesOnNextCredential
// mirrors TestHandleSimulatedNonStream_TransportFailureRetriesOnNextCredential
// for the codex/OpenAI passthrough Responses path: a transport break (no
// terminal response.completed event ever arrives) on the first credential
// must retry on the next one instead of failing outright.
func TestHandleSimulatedPassthroughNonStream_TransportFailureRetriesOnNextCredential(t *testing.T) {
	for _, format := range []string{"responses", "chat/completions"} {
		t.Run(format, func(t *testing.T) {
			testSimulatedResponsesRetry(t, format)
		})
	}
}

func testSimulatedResponsesRetry(t *testing.T, format string) {
	t.Helper()
	var secondaryHits atomic.Int32
	secondFinalJSON := `{"type":"response.completed","response":{"id":"resp_2","object":"response","model":"gpt-4o-mini","status":"completed","output":[{"type":"message","id":"msg_2","status":"completed","role":"assistant","content":[{"type":"output_text","text":"fallback answer"}]}],"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}}`
	passthrough := format == "responses"
	reply := responsesSSE(secondFinalJSON)
	if !passthrough {
		reply = openAIChatSSE(`{"id":"chatcmpl_2","choices":[{"index":0,"delta":{"role":"assistant","content":"fallback answer"},"finish_reason":"stop"}]}`)
	}
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		assert.Equal(t, "/v1/"+format, r.URL.Path)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, reply)
	}))
	defer secondary.Close()

	credentials := []config.CredentialConfig{
		{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	}
	prx := NewTestProxyBuilder().WithCredentials(credentials...).WithForceStreamForTTFT(true).WithMaxProviderRetries(2).Build()
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-4o-mini", Credential: "secondary", RPM: -1, TPM: -1, PassthroughResponses: &passthrough},
	})
	prx.modelManager.LoadModelsFromConfig(credentials)

	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"gpt-4o-mini","input":"hi"}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")

	// Primary emits the created + a delta event, then the connection breaks --
	// no response.completed ever arrives.
	partialSSE := "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-4o-mini\",\"status\":\"in_progress\"}}\n\n" +
		"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n"
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(&errReader{data: []byte(partialSSE), err: io.ErrUnexpectedEOF}),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-passthrough-retry", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: "http://primary.invalid"}
	body := []byte(`{"model":"gpt-4o-mini","input":"hi"}`)
	prepared := &orchestratedRequest{
		body: reqbody.New(body), baseBody: reqbody.New(body), baseProxyBody: reqbody.New(body), basePath: req.URL.Path,
		baseRealModelID: "gpt-4o-mini", isResponsesAPI: true,
		passthroughResponses: true, forcedPassthroughNonStream: true,
	}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-4o-mini", "gpt-4o-mini", logCtx, nil, "http://upstream", prepared.body,
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), secondaryHits.Load())

	var out struct {
		Object string `json:"object"`
		Status string `json:"status"`
		Output []struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "response", out.Object)
	assert.Equal(t, "completed", out.Status)
	require.NotEmpty(t, out.Output)
	require.NotEmpty(t, out.Output[0].Content)
	assert.Equal(t, "fallback answer", out.Output[0].Content[0].Text)
}

// TestProxyRequest_ForceStream_RetryableStreamEventRetriesNextCredential: a
// force_stream_for_ttft request whose upstream answers 2xx with a terminal
// error event the retry policy classifies as retryable (429) is replayed on the
// next credential, and the client gets the second credential's reassembled
// non-stream JSON — not a generic 502 built from the body-less stream.
func TestProxyRequest_ForceStream_RetryableStreamEventRetriesNextCredential(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(openAIChatSSE(
			`{"error":{"code":"rate_limit_exceeded","message":"Resource exhausted. Please try again later.","type":"rate_limit_error"}}`,
		)))
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`,
		)))
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "k1", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "k2", Priority: 1, RPM: 100, TPM: 100000},
	).WithForceStreamForTTFT(true).WithMaxProviderRetries(3).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(1), secondaryHits.Load(), "a retryable stream error must retry on the next credential")
	assert.Contains(t, w.Body.String(), "ok")
}

// TestProxyRequest_ForceStream_EmptyStreamRetriesNextCredential: a 2xx stream
// that closes without a single content chunk is a provider-side failure, so the
// request is replayed on the next credential instead of surfacing a generic 502.
func TestProxyRequest_ForceStream_EmptyStreamRetriesNextCredential(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer primary.Close()
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(openAIChatSSE(
			`{"id":"c2","object":"chat.completion.chunk","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}`,
		)))
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "k1", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "k2", Priority: 1, RPM: 100, TPM: 100000},
	).WithForceStreamForTTFT(true).WithMaxProviderRetries(3).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(1), secondaryHits.Load(), "a content-free 2xx stream must retry on the next credential")
	assert.Contains(t, w.Body.String(), "ok")
}

// TestProxyRequest_ForceStream_EmptyStreamAllCredentialsReturnsError: with no
// credential left, a content-free stream surfaces an error (not a silent empty
// 200).
func TestProxyRequest_ForceStream_EmptyStreamAllCredentialsReturnsError(t *testing.T) {
	var hits atomic.Int32
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	defer upstream.Close()

	prx := NewTestProxyBuilder().WithSingleCredential("only", config.ProviderTypeOpenAI, upstream.URL, "k").
		WithForceStreamForTTFT(true).WithMaxProviderRetries(2).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	assert.GreaterOrEqual(t, w.Code, 500, "a content-free stream must not be a silent 200: %s", w.Body.String())
}

// TestProxyRequest_ForceStream_PromptBlockReturns400NoRetry reproduces the
// production incident behind this fix: Vertex/Gemini answers a prompt-level
// content refusal with HTTP 200 and a single chunk carrying only
// promptFeedback.blockReason and no candidates. Before the fix the converter
// dropped that field, the reassembler found no content, and the client got a
// generic 502 after exhausting every credential (the ~90s retry storm). Now the
// block is surfaced as a 400 content-policy error on the FIRST credential,
// with no retry: every credential refuses the same prompt.
func TestProxyRequest_ForceStream_PromptBlockReturns400NoRetry(t *testing.T) {
	var hits atomic.Int32
	blocked := `data: {"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"},"usageMetadata":{"promptTokenCount":6,"totalTokenCount":6}}` + "\n\n"
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, blocked+"data: [DONE]\n\n")
	}))
	defer upstream.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "vertex-a", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "k1", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "vertex-b", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "k2", Priority: 1, RPM: 100, TPM: 100000},
	).WithForceStreamForTTFT(true).WithMaxProviderRetries(5).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"blocked"}],"stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadRequest, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, int32(1), hits.Load(), "a content-policy refusal must not be retried across credentials")
	assert.Contains(t, w.Body.String(), "content policy")
}

// TestProxyRequest_ForceStream_PromptBlockAllCredsStill400 pins the no-retry
// guarantee with a full pool: even with several credentials available, a prompt
// block costs exactly one upstream call and still returns 400.
func TestProxyRequest_ForceStream_PromptBlockAllCredsStill400(t *testing.T) {
	var hits atomic.Int32
	blocked := `data: {"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":9,"totalTokenCount":9}}` + "\n\n"
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, blocked+"data: [DONE]\n\n")
	}))
	defer upstream.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "a", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "k1", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "b", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "k2", Priority: 1, RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "c", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "k3", Priority: 2, RPM: 100, TPM: 100000},
	).WithForceStreamForTTFT(true).WithMaxProviderRetries(5).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"blocked"}],"stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadRequest, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, int32(1), hits.Load(), "the block must be decided on the first credential, never retried")
}

// TestProxyRequest_LiveStream_PromptBlockReturns400 covers the explicit
// stream:true client path (no force_stream_for_ttft): the same vertex prompt
// block must surface as a 400 with the content-policy message, decided on the
// first credential and never retried.
func TestProxyRequest_LiveStream_PromptBlockReturns400(t *testing.T) {
	var hits atomic.Int32
	blocked := `data: {"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"},"usageMetadata":{"promptTokenCount":6,"totalTokenCount":6}}` + "\n\n"
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, blocked+"data: [DONE]\n\n")
	}))
	defer upstream.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "g1", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "k1", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "g2", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "k2", Priority: 1, RPM: 100, TPM: 100000},
	).WithForceStreamForTTFT(true).WithMaxProviderRetries(5).Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"gemini-2.5-pro","messages":[{"role":"user","content":"blocked"}],"stream":true}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadRequest, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, int32(1), hits.Load(), "a content-policy refusal must not be retried across credentials")
	assert.Contains(t, w.Body.String(), "content policy")
}

// TestProxyRequest_ForceStream_ClientAbortReturns499 covers the production
// incident behind this fix: a client whose own timeout is shorter than the
// provider's latency cancels a force_stream_for_ttft non-streaming request
// mid-stream. The provider was still answering, so this must surface as 499
// (client closed request), never a 502 that blames the credential and misleads
// analytics. Reproduced with llama-3.3-70b via OpenRouter: a 10s client timeout
// produced a 502 with duration ~10s and an SSE body fragment.
func TestProxyRequest_ForceStream_ClientAbortReturns499(t *testing.T) {
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"partial\"},\"finish_reason\":null}]}\n\n")
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		<-r.Context().Done() // stall until the canceled upstream request ends
	}))
	defer upstream.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "c1", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "k", RPM: 100, TPM: 100000},
	).WithForceStreamForTTFT(true).WithMaxProviderRetries(3).Build()

	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	go func() { time.Sleep(300 * time.Millisecond); cancel() }()
	prx.ProxyRequest(w, req)

	require.Equal(t, StatusClientClosedRequest, w.Code, "body: %s", w.Body.String())
	assert.Contains(t, w.Body.String(), "Client disconnected")
}

// TestProxyRequest_ForceStream_ClientAbortDoesNotBlameCredential pins the second
// half of the same fix: a client cancel must not count against the credential's
// error metric (the provider did nothing wrong).
func TestProxyRequest_ForceStream_ClientAbortDoesNotBlameCredential(t *testing.T) {
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n")
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		<-r.Context().Done()
	}))
	defer upstream.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "abort-cred", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "k", RPM: 100, TPM: 100000},
	).WithForceStreamForTTFT(true).WithMaxProviderRetries(3).Build()

	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	go func() { time.Sleep(300 * time.Millisecond); cancel() }()
	prx.ProxyRequest(w, req)

	require.Equal(t, StatusClientClosedRequest, w.Code, "body: %s", w.Body.String())
	// The credential error counter must not have been bumped for this cancel.
	metric := monitoring.CredentialErrorsTotal.WithLabelValues("abort-cred")
	assert.Equal(t, float64(0), testutil.ToFloat64(metric), "a client cancel must not count as a credential error")
}

// canceledBodyReader yields a non-EOF read error once its context is canceled,
// standing in for an upstream body read interrupted by a client disconnect.
type canceledBodyReader struct{ ctx context.Context }

func (r canceledBodyReader) Read([]byte) (int, error) { <-r.ctx.Done(); return 0, r.ctx.Err() }
func (r canceledBodyReader) Close() error             { return nil }

// errPropagatingProviderResponses propagates the upstream read error from
// StreamTo, as the real provider converter does on a broken stream -- unlike
// the success-path stub, which swallows it.
type errPropagatingProviderResponses struct{}

func (s *errPropagatingProviderResponses) RequestFrom(body []byte) ([]byte, string, error) {
	return body, "application/json", nil
}
func (s *errPropagatingProviderResponses) ResponseTo([]byte, string) (*responses.Response, error) {
	return &responses.Response{Object: "response"}, nil
}
func (s *errPropagatingProviderResponses) StreamTo(reader io.Reader, _ io.Writer, _ string, _ *responses.ResponsesMetadata, _ func(*responses.Response)) error {
	_, err := io.Copy(io.Discard, reader)
	return err
}
func (s *errPropagatingProviderResponses) BuildURL(*config.CredentialConfig) string {
	return "http://upstream"
}

// TestHandleSimulatedNativeNonStream_ClientAbortReturns499 is the native
// Responses sibling of TestProxyRequest_ForceStream_ClientAbortReturns499: a
// client cancel mid-stream must surface 499, not a 502 that blames the provider.
func TestHandleSimulatedNativeNonStream_ClientAbortReturns499(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       canceledBodyReader{ctx: ctx},
	}
	start := time.Now()
	logCtx := &RequestLogContext{StartTime: start, RequestID: "native-abort", Request: req}
	cred := &config.CredentialConfig{Name: "c", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}
	prepared := &orchestratedRequest{streaming: false, nativeResponses: true, forcedNativeNonStream: true, body: reqbody.New([]byte(`{}`))}
	w := httptest.NewRecorder()

	go func() { time.Sleep(200 * time.Millisecond); cancel() }()
	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, &errPropagatingProviderResponses{}, "m", "m",
		logCtx, nil, "http://upstream", prepared.body,
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, StatusClientClosedRequest, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, "client_aborted", logCtx.StreamOutcome)
	assert.Contains(t, w.Body.String(), "Client disconnected")
}

// TestHandleSimulatedPassthroughNonStream_ClientAbortReturns499 is the
// passthrough sibling of the same fix.
func TestHandleSimulatedPassthroughNonStream_ClientAbortReturns499(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`)).WithContext(ctx)
	req.Header.Set("Authorization", "Bearer master-key")

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       canceledBodyReader{ctx: ctx},
	}
	start := time.Now()
	logCtx := &RequestLogContext{StartTime: start, RequestID: "pt-abort", Request: req}
	cred := &config.CredentialConfig{Name: "c", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}
	prepared := &orchestratedRequest{streaming: false, passthroughResponses: true, forcedPassthroughNonStream: true, body: reqbody.New([]byte(`{}`))}
	w := httptest.NewRecorder()

	go func() { time.Sleep(200 * time.Millisecond); cancel() }()
	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "m", "m", logCtx, nil, "http://upstream", prepared.body,
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, StatusClientClosedRequest, w.Code, "body: %s", w.Body.String())
	assert.Equal(t, "client_aborted", logCtx.StreamOutcome)
	assert.Contains(t, w.Body.String(), "Client disconnected")
}

// azureRateLimitErrorSSE is the shape Azure's /v1/responses answers a
// rate-limited request with: HTTP 200, and a terminal error event in the
// stream carrying type "too_many_requests" / code "rate_limit_exceeded".
// The first frame (response.created) precedes it, so the failure only
// surfaces mid-stream -- the provider never sends an HTTP error status.
const azureRateLimitErrorSSE = "event: response.created\n" +
	`data: {"type":"response.created","response":{"id":"resp_1","object":"response","model":"gpt-6-luna","status":"in_progress"}}` + "\n\n" +
	"event: error\n" +
	`data: {"type":"error","error":{"type":"too_many_requests","code":"rate_limit_exceeded","headers":{"x-ms-fe-error":"true"},` +
	`"message":"Your requests to gpt-6-luna for gpt-6-luna in eastus2 have exceeded token rate limit.","param":null},"sequence_number":1}` + "\n\n"

// TestHandleSimulatedPassthroughNonStream_RateLimitErrorReturns429 is the
// passthrough Responses sibling of the native test below: a provider that
// answers HTTP 200 and then streams a terminal rate-limit error must surface
// as 429 (with a Retry-After), not as a bare 502 blaming the provider for
// being broken -- the model answers normally once the limit window rolls over.
func TestHandleSimulatedPassthroughNonStream_RateLimitErrorReturns429(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(azureRateLimitErrorSSE)),
	}
	start := time.Now()
	logCtx := &RequestLogContext{StartTime: start, RequestID: "pt-ratelimit", Request: req}
	cred := &config.CredentialConfig{Name: "c", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}
	cred.ResponseHeaders = map[string]string{"X-Pool": "west"}
	prepared := &orchestratedRequest{streaming: false, passthroughResponses: true, forcedPassthroughNonStream: true, body: reqbody.New([]byte(`{}`))}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "m", "m", logCtx, nil, "http://upstream", prepared.body,
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, "west", w.Result().Header.Get("X-Pool"))
	require.Equal(t, http.StatusTooManyRequests, w.Code, "body: %s", w.Body.String())
	assert.Contains(t, w.Body.String(), "rate_limit_error")
	assert.NotEmpty(t, w.Header().Get("Retry-After"), "a 429 must tell the client when to come back")
	assert.Equal(t, http.StatusTooManyRequests, logCtx.HTTPStatus)
}

// TestHandleSimulatedNativeNonStream_RateLimitErrorReturns429 is the native
// Responses sibling of the passthrough test above: the same provider error,
// reported through the native Responses converter's path.
func TestHandleSimulatedNativeNonStream_RateLimitErrorReturns429(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(azureRateLimitErrorSSE)),
	}
	start := time.Now()
	logCtx := &RequestLogContext{StartTime: start, RequestID: "native-ratelimit", Request: req}
	cred := &config.CredentialConfig{Name: "c", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}
	cred.ResponseHeaders = map[string]string{"X-Pool": "west"}
	prepared := &orchestratedRequest{streaming: false, nativeResponses: true, forcedNativeNonStream: true, body: reqbody.New([]byte(`{}`))}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, &errPropagatingProviderResponses{}, "m", "m",
		logCtx, nil, "http://upstream", prepared.body,
		false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, "west", w.Result().Header.Get("X-Pool"))
	require.Equal(t, http.StatusTooManyRequests, w.Code, "body: %s", w.Body.String())
	assert.Contains(t, w.Body.String(), "rate_limit_error")
	assert.NotEmpty(t, w.Header().Get("Retry-After"), "a 429 must tell the client when to come back")
	assert.Equal(t, http.StatusTooManyRequests, logCtx.HTTPStatus)
}

// TestHandleSimulatedNativeNonStream_LogsProviderStop pins that force_stream
// for a native Responses request reports what the PROVIDER's stream said, not
// the status forced onto the client's object. The client is answered
// "completed" (the plain non-stream path's rule), but a sample the provider
// stopped at its output limit must still read as max_tokens in the spend row.
func TestHandleSimulatedNativeNonStream_LogsProviderStop(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"claude-haiku-4.5","input":"hi"}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")

	provResponses := &stubProviderResponses{final: &responses.Response{
		ID:     "resp_1",
		Object: "response",
		Model:  "claude-haiku-4.5",
		Status: "incomplete",
		IncompleteDetails: &responses.IncompleteDetails{
			Reason: "max_output_tokens",
		},
		Output: []responses.OutputItem{{
			Type:   "message",
			ID:     "msg_1",
			Status: "completed",
			Role:   "assistant",
			Content: []responses.OutputContent{
				{Type: "output_text", Text: "partial"},
			},
		}},
		Usage: &responses.Usage{InputTokens: 10, OutputTokens: 16, TotalTokens: 26},
	}}

	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader("event: message_start\ndata: {\"type\":\"message_start\"}\n\n")),
	}

	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-native-stop", Request: req}
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}
	prepared := &orchestratedRequest{streaming: false, nativeResponses: true, forcedNativeNonStream: true, body: reqbody.New([]byte(`{"model":"claude-haiku-4.5","input":"hi"}`))}
	w := httptest.NewRecorder()

	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, provResponses, "claude-haiku-4.5", "claude-haiku-4.5",
		logCtx, nil, "http://upstream", prepared.body,
		false, false, false, time.Now(), map[string]bool{}, map[string]bool{}, 0)

	require.Equal(t, http.StatusOK, w.Code)

	// The client still gets the non-stream object the plain path would send.
	var out struct {
		Status string `json:"status"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &out))
	assert.Equal(t, "completed", out.Status, "the client's non-stream response keeps the forced status")

	info := logCtx.stops().Snapshot()
	assert.Equal(t, "incomplete", info.ProviderStopReason, "the provider's own status is what the log keeps")
	assert.Equal(t, "max_output_tokens", info.StopCategory)
	assert.Equal(t, "length", info.FinishReason, "the forced completed status must not overwrite the provider's answer ending")
	assert.Equal(t, "max_tokens", info.Outcome(false))
}
