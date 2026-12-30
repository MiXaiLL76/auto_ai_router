package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// scriptedChunkReader hands drainForcedStream one scripted network read per
// Read call, so a test controls exactly where the upstream SSE event is cut.
type scriptedChunkReader struct {
	chunks []string
	next   int
}

func (r *scriptedChunkReader) Read(p []byte) (int, error) {
	for r.next < len(r.chunks) && len(r.chunks[r.next]) == 0 {
		r.next++
	}
	if r.next >= len(r.chunks) {
		return 0, io.EOF
	}
	n := copy(p, r.chunks[r.next])
	r.chunks[r.next] = r.chunks[r.next][n:]
	if len(r.chunks[r.next]) == 0 {
		r.next++
	}
	return n, nil
}

func (r *scriptedChunkReader) Close() error { return nil }

// TestForcedPassthroughResponses_ToolCountersSurviveSplitTerminalEvent covers
// a non-stream /v1/responses request that force_stream_for_ttft sends upstream
// as a stream. OpenAI models report response.completed carrying the built-in
// tool counters (and the provider's early response.created/in_progress events
// report zero web searches). When a network read cuts that terminal event in
// two, the counters must still be read from the whole event: reading usage per
// network read keeps the early zero as authoritative and loses the rest of the
// tool counters (image_generation, xAI server tools, reasoning accounting).
func TestForcedPassthroughResponses_ToolCountersSurviveSplitTerminalEvent(t *testing.T) {
	const earlyZero = "event: response.created\n" +
		"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-5.6-luna\",\"status\":\"in_progress\",\"output\":[],\"usage\":null,\"tool_usage\":{\"web_search\":{\"num_requests\":0}}}}\n\n" +
		"event: response.in_progress\n" +
		"data: {\"type\":\"response.in_progress\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"model\":\"gpt-5.6-luna\",\"status\":\"in_progress\",\"output\":[],\"usage\":null,\"tool_usage\":{\"web_search\":{\"num_requests\":0}}}}\n\n"

	webSearchItems := strings.Repeat(`{"type":"web_search_call","id":"ws","status":"completed"},`, 6)
	responses := map[string]string{
		"web_search": `{"id":"resp_1","object":"response","status":"completed","model":"gpt-5.6-luna",` +
			`"output":[` + webSearchItems + `{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"done"}]}],` +
			`"usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120},` +
			`"tool_usage":{"web_search":{"num_requests":15}}}`,
		"image_generation": `{"id":"resp_1","object":"response","status":"completed","model":"gpt-5.6-luna",` +
			`"output":[{"type":"image_generation_call","id":"ig_1","status":"completed","result":"aGk="},` +
			`{"type":"image_generation_call","id":"ie_2","status":"completed","result":"aGk="},` +
			`{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"done"}]}],` +
			`"usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120}}`,
		"xai_tools": `{"id":"resp_1","object":"response","status":"completed","model":"grok-4.7",` +
			`"output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"done"}]}],` +
			`"usage":{"input_tokens":100,"output_tokens":20,"total_tokens":120,` +
			`"server_side_tool_usage_details":{"web_search_calls":1,"x_search_calls":2,"x_posts_fetched":7,"x_users_fetched":3,"code_interpreter_calls":1}}}`,
		"reasoning_accounting": `{"id":"resp_1","object":"response","status":"completed","model":"grok-4.6",` +
			`"output":[{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"done"}]}],` +
			`"usage":{"input_tokens":32,"output_tokens":9,"total_tokens":135,"output_tokens_details":{"reasoning_tokens":94}}}`,
	}
	assertions := map[string]func(t *testing.T, usage *converter.TokenUsage){
		"web_search": func(t *testing.T, usage *converter.TokenUsage) {
			assert.Equal(t, 15, usage.WebSearchRequests, "num_requests from the terminal tool_usage, not the early zero or the six output items")
			assert.True(t, usage.WebSearchRequestsReported)
		},
		"image_generation": func(t *testing.T, usage *converter.TokenUsage) {
			assert.Equal(t, 1, usage.ImageToolGenerations)
			assert.Equal(t, 1, usage.ImageToolEdits)
		},
		"xai_tools": func(t *testing.T, usage *converter.TokenUsage) {
			assert.Equal(t, 1, usage.WebSearchRequests)
			assert.Equal(t, 2, usage.XSearchCalls)
			assert.Equal(t, 7, usage.XSearchPosts)
			assert.Equal(t, 3, usage.XSearchProfiles)
			assert.Equal(t, 1, usage.CodeExecutionCalls)
			assert.True(t, usage.ServerToolUsageReported)
		},
		"reasoning_accounting": func(t *testing.T, usage *converter.TokenUsage) {
			assert.Equal(t, 32, usage.PromptTokens)
			assert.Equal(t, 9, usage.CompletionTokens)
			assert.Equal(t, 94, usage.ReasoningTokens)
			assert.Equal(t, converter.ReasoningAccountingAdditive, usage.ReasoningAccounting)
		},
	}

	order := []string{"web_search", "image_generation", "xai_tools", "reasoning_accounting"}
	for _, kind := range order {
		payload := responses[kind]
		terminal := "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":" + payload + "}\n\n"
		half := len(terminal) / 2
		shapes := []struct {
			name   string
			chunks []string
		}{
			{"whole terminal event", []string{terminal}},
			{"whole terminal event after early zero reports", []string{earlyZero, terminal}},
			// A read boundary in the middle of the terminal JSON: neither piece
			// is a complete event for the old per-read usage extractor.
			{"split terminal event after early zero reports", []string{earlyZero, terminal[:half], terminal[half:]}},
		}
		for _, shape := range shapes {
			t.Run(kind+"/"+shape.name, func(t *testing.T) {
				prx := NewTestProxyBuilder().Build()
				req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{}`))
				req.Header.Set("Authorization", "Bearer master-key")
				start := time.Now()
				logCtx := &RequestLogContext{StartTime: start, RequestID: "test-forced-tool-counters", Request: req}
				resp := &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
					Body:       &scriptedChunkReader{chunks: append([]string(nil), shape.chunks...)},
				}
				cred := &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}
				body := []byte(`{"model":"gpt-5.6-luna","input":"hi"}`)
				prepared := &orchestratedRequest{
					streaming: false, passthroughResponses: true, forcedPassthroughNonStream: true, body: body,
				}
				w := httptest.NewRecorder()

				prx.handleSimulatedNonStream(w, req, resp, prepared, cred, nil, "gpt-5.6-luna", "gpt-5.6-luna",
					logCtx, nil, "http://upstream", body,
					false, false, false, start, map[string]bool{}, map[string]bool{}, 0)

				require.Equal(t, http.StatusOK, w.Code, w.Body.String())
				require.NotNil(t, logCtx.TokenUsage)
				assertions[kind](t, logCtx.TokenUsage)
			})
		}
	}
}
