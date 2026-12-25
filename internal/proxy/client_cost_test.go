package proxy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	litellmmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestShouldExposeCostToClient(t *testing.T) {
	assert.False(t, shouldExposeCostToClient(nil))
	assert.False(t, shouldExposeCostToClient(&RequestLogContext{}))
	assert.False(t, shouldExposeCostToClient(&RequestLogContext{
		OrganizationPolicy: &models.OrganizationPolicy{ReturnResponseCostInBody: false},
	}))
	assert.True(t, shouldExposeCostToClient(&RequestLogContext{
		OrganizationPolicy: &models.OrganizationPolicy{ReturnResponseCostInBody: true},
	}))
	assert.True(t, shouldExposeCostToClient(&RequestLogContext{costInBody: true}))
}

func TestIsCostInBodyPath(t *testing.T) {
	for _, path := range []string{"/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/v1/embeddings", "/v1/images/generations", "/v1/images/edits", "/v1/chat/completions/"} {
		assert.True(t, isCostInBodyPath(path), path)
	}
	for _, path := range []string{"/v1/responses/resp_1", "/v1/systemone", "/v1/videos", "/v1/models"} {
		assert.False(t, isCostInBodyPath(path), path)
	}
}

func testLogCtxWithFlatPrice() *RequestLogContext {
	return &RequestLogContext{
		ModelPrice: &models.ModelPrice{
			InputCostPerToken:  0.000001,
			OutputCostPerToken: 0.000002,
		},
	}
}

func TestClientCost(t *testing.T) {
	p := &Proxy{}

	t.Run("no usage is priced as none, as the spend log prices it", func(t *testing.T) {
		cost, ok := p.clientCost(testLogCtxWithFlatPrice(), nil)
		require.True(t, ok)
		assert.Zero(t, cost)

		logCtx := testLogCtxWithFlatPrice()
		logCtx.TokenInfo = &litellmmodels.TokenInfo{
			CostMarginLayers: []litellmmodels.CostMarginLayer{
				{Providers: litellmmodels.CostMarginConfig{"global": {FixedAmount: 0.001}}},
			},
		}
		cost, ok = p.clientCost(logCtx, nil)
		require.True(t, ok)
		assert.InDelta(t, 0.001, cost, 1e-12, "a successful request pays the fixed margin")
	})

	t.Run("no price", func(t *testing.T) {
		_, ok := p.clientCost(&RequestLogContext{}, &converter.TokenUsage{PromptTokens: 100, CompletionTokens: 50})
		assert.False(t, ok)
		_, ok = p.clientCost(&RequestLogContext{}, &converter.TokenUsage{})
		assert.False(t, ok, "a model without a price has no cost even when it used nothing")
	})

	t.Run("margin-adjusted total", func(t *testing.T) {
		logCtx := testLogCtxWithFlatPrice()
		logCtx.TokenInfo = &litellmmodels.TokenInfo{
			CostMarginLayers: []litellmmodels.CostMarginLayer{
				{Providers: litellmmodels.CostMarginConfig{"global": {Percentage: 0.1}}},
			},
		}
		// base = 1000*0.000001 + 1000*0.000002 = 0.003; +10% margin = 0.0033
		cost, ok := p.clientCost(logCtx, &converter.TokenUsage{PromptTokens: 1000, CompletionTokens: 1000})
		require.True(t, ok)
		assert.InDelta(t, 0.0033, cost, 1e-9)
	})

	// The spend log bills a successful request its fixed margin even when the
	// tokens cost nothing, so the client's figure carries it too.
	t.Run("a fixed margin applies as it does in the spend log", func(t *testing.T) {
		logCtx := &RequestLogContext{
			ModelPrice: &models.ModelPrice{},
			TokenInfo: &litellmmodels.TokenInfo{
				CostMarginLayers: []litellmmodels.CostMarginLayer{
					{Providers: litellmmodels.CostMarginConfig{"global": {FixedAmount: 0.01}}},
				},
			},
		}
		cost, ok := p.clientCost(logCtx, &converter.TokenUsage{PromptTokens: 1000, CompletionTokens: 1000})
		require.True(t, ok)
		assert.InDelta(t, 0.01, cost, 1e-12)
	})

	t.Run("prices a copy, leaving the usage the spend log will bill untouched", func(t *testing.T) {
		logCtx := testLogCtxWithFlatPrice()
		logCtx.WebSearchContextSize = "high"
		usage := &converter.TokenUsage{PromptTokens: 1000, CompletionTokens: -5}
		_, ok := p.clientCost(logCtx, usage)
		require.True(t, ok)
		assert.Equal(t, -5, usage.CompletionTokens)
		assert.Empty(t, usage.WebSearchContextSize)
	})
}

func TestSetCostField(t *testing.T) {
	t.Run("replaces a provider's cost", func(t *testing.T) {
		out, changed := setCostField([]byte(`{"prompt_tokens":1,"cost":9.99}`), "cost", 0.5, true)
		require.True(t, changed)
		assert.JSONEq(t, `{"prompt_tokens":1,"cost":0.5}`, string(out))
	})

	t.Run("removes every repeated cost key", func(t *testing.T) {
		out, changed := setCostField([]byte(`{"cost":1, "prompt_tokens":1,"cost":2}`), "cost", 0.5, true)
		require.True(t, changed)
		assert.Equal(t, 1, strings.Count(string(out), `"cost"`))
		assert.Contains(t, string(out), `"cost":0.5`)
		assert.NotContains(t, string(out), `"cost":1`)
	})

	t.Run("removes a provider's cost when there is none to put", func(t *testing.T) {
		out, changed := setCostField([]byte(`{"cost":1,"prompt_tokens":1,"cost_details":{"a":1}}`), "cost", 0, false)
		require.True(t, changed)
		assert.JSONEq(t, `{"prompt_tokens":1,"cost_details":{"a":1}}`, string(out))
	})

	t.Run("no cost and none to put leaves the bytes", func(t *testing.T) {
		in := []byte(`{"prompt_tokens":1}`)
		out, changed := setCostField(in, "cost", 0, false)
		assert.False(t, changed)
		assert.Equal(t, in, out)
	})
}

func TestSetUsageCost(t *testing.T) {
	t.Run("only the last usage is edited, preserving unrelated duplicates", func(t *testing.T) {
		body := realEscapes(` {"usage":{"c%u006fst":9},"us%u0061ge":{"n" : 1e999,"cost":1,"n":2,"c%u006fst":9}} `)[0]
		want := realEscapes(` {"usage":{"c%u006fst":9},"us%u0061ge":{"n" : 1e999,"n":2,"cost":0.25}} `)[0]
		out, changed := setUsageCost([]byte(body), "cost", 0.25, true)
		require.True(t, changed)
		assert.Equal(t, want, string(out))
	})
	t.Run("malformed tail leaves the entire response unchanged", func(t *testing.T) {
		body := []byte(`{"usage":{"cost":9}} {}`)
		out, changed := setUsageCost(body, "cost", 0.25, true)
		assert.False(t, changed)
		assert.Equal(t, body, out)
	})

	t.Run("targets the top-level usage, not a nested one", func(t *testing.T) {
		body := []byte(`{"metadata":{"usage":{"prompt_tokens":10}},"usage":{"prompt_tokens":10}}`)
		out, changed := setUsageCost(body, "cost", 0.25, true)
		require.True(t, changed)
		assert.Equal(t, `{"metadata":{"usage":{"prompt_tokens":10}},"usage":{"prompt_tokens":10,"cost":0.25}}`, string(out))
	})

	t.Run("keeps the bytes around usage", func(t *testing.T) {
		body := []byte(`{"id":"resp1","choices":[{"message":{"content":"if (a < b && b > c) { ok(); }"}}],"usage":{"prompt_tokens":10}}`)
		out, changed := setUsageCost(body, "cost", 0.0001, true)
		require.True(t, changed)
		assert.True(t, strings.HasPrefix(string(out), `{"id":"resp1","choices":[{"message":{"content":"if (a < b && b > c) { ok(); }"}}],`))
	})

	for name, body := range map[string]string{
		"no usage":     `{"error":{"message":"x"}}`,
		"null usage":   `{"usage":null}`,
		"malformed":    `{"usage":`,
		"not a object": `[1]`,
	} {
		t.Run(name+" is left alone", func(t *testing.T) {
			out, changed := setUsageCost([]byte(body), "cost", 1, true)
			assert.False(t, changed)
			assert.Equal(t, body, string(out))
		})
	}
}

func TestSSECostRewriterEscapedUsage(t *testing.T) {
	body := realEscapes(`{"response":{"metadata":{"us%u0061ge":{"cost":9}},"us%u0061ge":{"c%u006fst":9}}}`)[0]
	want := realEscapes(`{"response":{"metadata":{"us%u0061ge":{"cost":9}},"us%u0061ge":{"cost":0.25}}}`)[0]
	rewriter := &sseCostRewriter{field: "cost", price: func([]byte) (float64, bool) { return 0.25, true }}
	out := rewriter.rewrite([]byte("data: "+body+"\n\n"), false)
	assert.Equal(t, "data: "+want+"\n\n", string(out))
}

func TestRewriteUsageCost(t *testing.T) {
	priced := func() (float64, bool) { return 0.5, true }
	unpriced := func() (float64, bool) {
		t.Fatal("message_start must not be priced")
		return 0, false
	}

	for name, tc := range map[string]struct {
		in, want string
		price    func() (float64, bool)
	}{
		"chat chunk": {
			`{"choices":[],"usage":{"prompt_tokens":1,"cost":9}}`,
			`{"choices":[],"usage":{"prompt_tokens":1,"cost":0.5}}`, priced,
		},
		"responses terminal event": {
			`{"type":"response.completed","response":{"id":"r","usage":{"input_tokens":1}}}`,
			`{"type":"response.completed","response":{"id":"r","usage":{"input_tokens":1,"cost":0.5}}}`, priced,
		},
		"messages message_delta": {
			`{"type":"message_delta","usage":{"output_tokens":5}}`,
			`{"type":"message_delta","usage":{"output_tokens":5,"cost":0.5}}`, priced,
		},
		"messages message_start loses the provider's cost": {
			`{"type":"message_start","message":{"usage":{"input_tokens":1,"cost":9}}}`,
			`{"type":"message_start","message":{"usage":{"input_tokens":1}}}`, unpriced,
		},
	} {
		t.Run(name, func(t *testing.T) {
			out, changed := rewriteUsageCost([]byte(tc.in), "cost", tc.price)
			require.True(t, changed)
			assert.Equal(t, tc.want, string(out))
		})
	}

	t.Run("an event without usage is not priced", func(t *testing.T) {
		in := `{"type":"response.created","response":{"id":"r","usage":null}}`
		out, changed := rewriteUsageCost([]byte(in), "cost", unpriced)
		assert.False(t, changed)
		assert.Equal(t, in, string(out))
	})
}

func TestSSECostRewriter(t *testing.T) {
	newRewriter := func(costs ...float64) (*sseCostRewriter, *int) {
		calls := 0
		return &sseCostRewriter{field: "cost", price: func([]byte) (float64, bool) {
			cost := costs[min(calls, len(costs)-1)]
			calls++
			return cost, true
		}}, &calls
	}
	stream := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"cost\":9}}\n\n" +
		"data: [DONE]\n\n"
	want := strings.Replace(stream, `"cost":9`, `"cost":0.5`, 1)

	t.Run("whole events", func(t *testing.T) {
		rw, calls := newRewriter(0.5)
		assert.Equal(t, want, string(rw.rewrite([]byte(stream), true)))
		assert.Equal(t, 1, *calls)
	})

	t.Run("an event split across writes waits for its end", func(t *testing.T) {
		rw, _ := newRewriter(0.5)
		var out []byte
		for i := range len(stream) {
			out = append(out, rw.rewrite([]byte{stream[i]}, false)...)
		}
		out = append(out, rw.rewrite(nil, true)...)
		assert.Equal(t, want, string(out))
	})

	t.Run("bytes without usage pass as they are", func(t *testing.T) {
		rw, calls := newRewriter(0.5)
		chunk := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		assert.Equal(t, chunk, rw.rewrite(chunk, false))
		assert.Zero(t, *calls)
	})

	t.Run("every event with usage gets the cost so far", func(t *testing.T) {
		rw, _ := newRewriter(1, 2)
		in := "data: {\"usage\":{\"prompt_tokens\":1,\"cost\":9}}\n\ndata: {\"usage\":{\"prompt_tokens\":2,\"cost\":9}}\n\n"
		out := string(rw.rewrite([]byte(in), true))
		assert.Equal(t, "data: {\"usage\":{\"prompt_tokens\":1,\"cost\":1}}\n\ndata: {\"usage\":{\"prompt_tokens\":2,\"cost\":2}}\n\n", out)
	})

	t.Run("no cost from a provider error event on", func(t *testing.T) {
		rw, calls := newRewriter(0.5)
		in := "data: {\"error\":{\"message\":\"boom\"},\"usage\":{\"prompt_tokens\":1,\"cost\":9}}\n\ndata: {\"usage\":{\"prompt_tokens\":1,\"cost\":9}}\n\n"
		out := string(rw.rewrite([]byte(in), true))
		assert.Equal(t, "data: {\"error\":{\"message\":\"boom\"},\"usage\":{\"prompt_tokens\":1}}\n\ndata: {\"usage\":{\"prompt_tokens\":1}}\n\n", out)
		assert.Zero(t, *calls)
	})

	t.Run("the end of the stream runs beforeTail before pricing its last bytes", func(t *testing.T) {
		for name, last := range map[string]string{"unterminated": "", "terminated by the last write": "\n\n"} {
			usage := 1.0
			rw := &sseCostRewriter{
				price:      func([]byte) (float64, bool) { return usage, true },
				beforeTail: func() { usage = 2 },
				field:      "cost",
			}
			out := string(rw.rewrite([]byte("data: {\"usage\":{\"prompt_tokens\":2}}"), false))
			assert.Empty(t, out, name)
			out = string(rw.rewrite([]byte(last), true))
			assert.Equal(t, "data: {\"usage\":{\"prompt_tokens\":2,\"cost\":2}}"+last, out, name)
		}
	})

	t.Run("an event with several data lines is rewritten as one document", func(t *testing.T) {
		rw, _ := newRewriter(0.5)
		in := "event: usage\r\ndata: {\"usage\":\r\ndata: {\"prompt_tokens\":1,\"cost\":9}}\r\n\r\n"
		out := string(rw.rewrite([]byte(in), true))
		assert.Equal(t, "event: usage\r\ndata: {\"usage\":\r\ndata: {\"prompt_tokens\":1,\"cost\":0.5}}\r\n\r\n", out)
	})

	t.Run("nil rewriter passes everything", func(t *testing.T) {
		var rw *sseCostRewriter
		assert.Equal(t, stream, string(rw.rewrite([]byte(stream), true)))
	})
}

func TestSSECostReader(t *testing.T) {
	stream := "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":1000,\"cost\":9}}\n\ndata: [DONE]\n\n"
	p := &Proxy{}
	logCtx := testLogCtxWithFlatPrice()
	logCtx.costInBody = true
	usage := &converter.TokenUsage{PromptTokens: 1000, CompletionTokens: 1000}
	rewriter := p.newSSECostRewriter(logCtx, nil, func([]byte) *converter.TokenUsage { return usage }, nil)
	require.NotNil(t, rewriter)

	out := mustReadAll(t, iotest.OneByteReader(newSSECostReader(strings.NewReader(stream), rewriter)))
	assert.Equal(t, strings.Replace(stream, `"cost":9`, `"cost":0.003`, 1), string(out))

	assert.Nil(t, p.newSSECostRewriter(&RequestLogContext{}, nil, nil, nil), "no rewriter when the client gets no cost")
	unpriced := p.newSSECostRewriter(logCtx, nil, nil, nil)
	out = mustReadAll(t, newSSECostReader(strings.NewReader(stream), unpriced))
	assert.NotContains(t, string(out), `"cost"`, "without usage to price only the provider's figure goes")
}

func TestStreamCostIsIndependentOfReadBoundaries(t *testing.T) {
	const first = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1}}\n\n"
	const second = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":2}}\n\n"
	for name, chunks := range map[string][]string{
		"coalesced": {first + second},
		"separate":  {first, second},
		"split":     {first[:20], first[20:] + second[:20], second[20:]},
	} {
		t.Run(name, func(t *testing.T) {
			p := NewTestProxyBuilder().Build()
			logCtx := testLogCtxWithFlatPrice()
			logCtx.costInBody = true
			logCtx.Request = httptest.NewRequest(http.MethodPost, "/v1/completions", nil)
			logCtx.Credential = &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI}
			resp := &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       &fragmentedStreamReadCloser{chunks: stringChunks(chunks)},
				Request:    logCtx.Request,
			}
			w := httptest.NewRecorder()
			require.NoError(t, p.handleStreamingWithTokens(w, resp, "openai", "test-model", logCtx, false))
			costs := regexp.MustCompile(`"cost":[0-9.]+`).FindAllString(w.Body.String(), -1)
			assert.Equal(t, []string{`"cost":0.000001`, `"cost":0.000002`}, costs)
		})
	}
}

func TestLiteLLMStreamCostUsesCumulativeUsage(t *testing.T) {
	const stream = "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}],\"usage\":{\"prompt_tokens\":10,\"cost\":9.99}}\n\n" +
		"data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"completion_tokens\":5,\"cost\":9.99}}\n\n" +
		"data: [DONE]\n\n"
	upstream := costInBodyUpstream(t, "text/event-stream", stream)
	p, db := costInBodyProxy(config.ProviderTypeOpenAI, upstream.URL, true)
	p.responseCompat = compatlitellm.New()
	w := httptest.NewRecorder()
	p.ProxyRequest(w, costInBodyRequest("/v1/chat/completions", `{"model":"test-model","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`))
	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, db.loggedEntries, 1)
	assert.Equal(t, float64(10), db.loggedEntries[0].Spend)
	assert.Equal(t, []string{`"cost":5`, `"cost":10`}, regexp.MustCompile(`"cost":[0-9.]+`).FindAllString(w.Body.String(), -1))
	assert.NotContains(t, w.Body.String(), "9.99")
	assert.NotContains(t, w.Body.String(), "air_cost_")
}

// A LiteLLM-compatible stream keeps the usage frame of a client that asked
// for usage even when every count is zero. A stream cannot tell that from
// usage it has not read, so the frame gets no cost, and the provider's
// figure is still removed.
func TestLiteLLMStreamZeroUsageGetsNoCost(t *testing.T) {
	request, info := withResponseCompatRequest(httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil))
	info.Streaming = true
	info.IncludeUsage = true
	recorder := httptest.NewRecorder()
	writer := newResponseCompatibilityWriter(recorder, compatlitellm.New(), request)
	logCtx := testLogCtxWithFlatPrice()
	logCtx.costInBody = true
	wireCostInjectionForCompatWriter(writer, &Proxy{}, logCtx)
	writer.Header().Set("Content-Type", "text/event-stream")
	writer.WriteHeader(http.StatusOK)

	_, err := writer.Write([]byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":0,\"total_tokens\":0,\"cost\":9.99}}\n\ndata: [DONE]\n\n"))
	require.NoError(t, err)
	require.NoError(t, writer.Close())
	assert.Contains(t, recorder.Body.String(), `"total_tokens":0`)
	assert.NotContains(t, recorder.Body.String(), `"cost"`)
}

// A converted stream is rewritten per whole event however the converter
// writes it, and not priced after a provider error the converter hides.
func TestTransformedStreamCost(t *testing.T) {
	run := func(t *testing.T, litellm bool, upstream string, transform func(io.Reader, string, io.Writer) error) string {
		t.Helper()
		request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		logCtx := testLogCtxWithFlatPrice()
		logCtx.costInBody = true
		logCtx.Credential = &config.CredentialConfig{Name: "converted", Type: config.ProviderTypeOpenAI}
		prx := NewTestProxyBuilder().Build()
		recorder := httptest.NewRecorder()
		var w http.ResponseWriter = recorder
		var compat *responseCompatibilityWriter
		if litellm {
			var info *responseCompatRequest
			request, info = withResponseCompatRequest(request)
			info.Streaming = true
			info.IncludeUsage = true
			compat = newResponseCompatibilityWriter(recorder, compatlitellm.New(), request)
			wireCostInjectionForCompatWriter(compat, prx, logCtx)
			w = compat
		}
		logCtx.Request = request
		resp := &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"text/event-stream"}},
			Body:       io.NopCloser(strings.NewReader(upstream)),
			Request:    request,
		}
		_ = prx.handleTransformedStreaming(w, resp, "converted", "test-model", "converted", transform, logCtx, false, false)
		if compat != nil {
			require.NoError(t, compat.Close())
		}
		return recorder.Body.String()
	}
	responsesToChat := func(r io.Reader, model string, w io.Writer) error {
		return responses.TransformResponsesStreamToChat(r, model, w)
	}

	t.Run("an event written in pieces is billed from complete usage", func(t *testing.T) {
		const usage = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"cost\":9.99}}\n\n"
		out := run(t, false, "data: [DONE]\n\n", func(r io.Reader, _ string, w io.Writer) error {
			if _, err := io.Copy(io.Discard, r); err != nil {
				return err
			}
			for i := range len(usage) {
				if _, err := w.Write([]byte{usage[i]}); err != nil {
					return err
				}
			}
			return nil
		})
		assert.Equal(t, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"cost\":0.001}}\n\n", out)
	})

	const failedUsage = "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"boom\"},\"usage\":{\"input_tokens\":1000,\"output_tokens\":1000,\"total_tokens\":2000}}}"
	for name, tc := range map[string]struct {
		litellm  bool
		upstream string
	}{
		"a provider error the converter turns into text": {false, "event: error\ndata: {\"type\":\"error\",\"message\":\"boom\"}\n\n" + failedUsage + "\n\n"},
		"the same in litellm mode":                       {true, "event: error\ndata: {\"type\":\"error\",\"message\":\"boom\"}\n\n" + failedUsage + "\n\n"},
		"a failed last event without a newline":          {false, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n" + failedUsage},
		"a failed last event with one newline":           {false, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n" + failedUsage + "\n"},
	} {
		t.Run(name, func(t *testing.T) {
			out := run(t, tc.litellm, tc.upstream, responsesToChat)
			assert.Contains(t, out, `"prompt_tokens":1000`)
			assert.NotContains(t, out, `"cost"`)
		})
	}
}

// Converted twice (provider to chat to Responses), the provider's stream is
// read, and watched for errors, on the first converter's goroutine.
func TestTwoStepConvertedStreamCost(t *testing.T) {
	const upstream = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":1000,\"output_tokens\":0}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1000}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic}
	logCtx := testLogCtxWithFlatPrice()
	logCtx.costInBody = true
	logCtx.Request = request
	logCtx.Credential = cred
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       &fragmentedStreamReadCloser{chunks: stringChunks(strings.SplitAfter(upstream, "\n\n"))},
		Request:    request,
	}
	w := httptest.NewRecorder()

	require.NoError(t, NewTestProxyBuilder().Build().handleResponsesAPIStreaming(w, resp, cred, "test-model", logCtx, nil))
	assert.Contains(t, w.Body.String(), `"cost":0.003`)
}

// Through another router a JSON response gets the cost of the usage its
// caller bills; System One paths get none.
func TestWriteProxyResponseCostOnCostPaths(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 1000, CompletionTokens: 1000}
	for path, want := range map[string]bool{"/v1/chat/completions": true, "/v1/images/generations": true, "/v1/systemone": false} {
		logCtx := testLogCtxWithFlatPrice()
		logCtx.OrganizationPolicy = &models.OrganizationPolicy{ReturnResponseCostInBody: true}
		recorder := httptest.NewRecorder()
		NewTestProxyBuilder().Build().writeProxyResponse(recorder, &ProxyResponse{
			StatusCode: http.StatusOK,
			Headers:    http.Header{"Content-Type": []string{"application/json"}},
			Body:       []byte(`{"data":[],"usage":{"prompt_tokens":1000,"completion_tokens":1000,"total_tokens":2000}}`),
		}, httptest.NewRequest(http.MethodPost, path, nil), &config.CredentialConfig{Name: "cred"}, "model", logCtx, usage)
		assert.Equal(t, want, strings.Contains(recorder.Body.String(), `"cost":0.003`), path)
	}
}

func mustReadAll(t *testing.T, r interface{ Read([]byte) (int, error) }) []byte {
	t.Helper()
	var out bytes.Buffer
	_, err := out.ReadFrom(r)
	require.NoError(t, err)
	return out.Bytes()
}

func TestSetCostFieldFormatting(t *testing.T) {
	t.Run("inserts before the closing brace with a leading comma", func(t *testing.T) {
		out, ok := setCostField([]byte(`{"a":1,"b":2}`), "cost", 0.5, true)
		require.True(t, ok)
		assert.JSONEq(t, `{"a":1,"b":2,"cost":0.5}`, string(out))
	})

	t.Run("an empty object gets no leading comma", func(t *testing.T) {
		out, ok := setCostField([]byte(`{}`), "cost", 0.5, true)
		require.True(t, ok)
		assert.JSONEq(t, `{"cost":0.5}`, string(out))
	})

	t.Run("formats like X-Total-Cost's strconv.FormatFloat, no exponent, no float64 noise", func(t *testing.T) {
		// 1000*0.000001 + 1000*0.000002 computed as float64 addition --
		// exactly the kind of value that json.Marshal(float64) could print
		// with 17 significant digits (binary floating-point artifacts);
		// strconv.FormatFloat(_, 'f', -1, 64) prints the shortest decimal
		// that round-trips instead.
		cost := 1000*0.000001 + 1000*0.000002
		out, ok := setCostField([]byte(`{}`), "cost", cost, true)
		require.True(t, ok)
		assert.Contains(t, string(out), `"cost":0.003}`)

		small, ok := setCostField([]byte(`{}`), "cost", 0.0000001, true)
		require.True(t, ok)
		assert.NotContains(t, string(small), "e-", "must not use exponent notation")
	})

	t.Run("rejects non-object or garbage bytes", func(t *testing.T) {
		_, ok := setCostField([]byte(`[1,2]`), "cost", 1.0, true)
		assert.False(t, ok)
		_, ok = setCostField([]byte(`{not json}`), "cost", 1.0, true)
		assert.False(t, ok)
	})
}

// costInBodyUpstream serves one canned response for every request.
func costInBodyUpstream(t *testing.T, contentType, body string) *httptest.Server {
	t.Helper()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", contentType)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(upstream.Close)
	return upstream
}

// costInBodyProxy is a router with response_cost_in_body set to enabled, one
// credential of credType in front of upstream and a price of 0.5 per input
// and 1 per output token.
func costInBodyProxy(credType config.ProviderType, upstreamURL string, enabled bool) (*Proxy, *stubLiteLLMManager) {
	prx := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{
			Name: "upstream", Type: credType, BaseURL: upstreamURL, APIKey: "upstream-key", RPM: 100, TPM: 100000,
		}).
		WithMasterKey("master-key").
		WithResponseCostInBody(enabled).
		WithTiktokenEnabled(false).
		Build()
	db := &stubLiteLLMManager{}
	prx.LiteLLMDB = db
	registry := models.NewModelPriceRegistry()
	registry.Update(map[string]*models.ModelPrice{"test-model": {InputCostPerToken: 0.5, OutputCostPerToken: 1}})
	prx.priceRegistry = registry
	return prx, db
}

func costInBodyRequest(path, body string) *http.Request {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	return req
}

func TestProxyRequest_StreamCostUsesEscapedFinalUsage(t *testing.T) {
	const running = `{"id":"c1","model":"test-model","choices":[{"index":0,"delta":{"content":"hi"}}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}`
	final := realEscapes(`{"id":"c1","model":"test-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"%u0075sage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"cost":9.99}}`)[0]
	stream := "data: " + running + "\n\ndata: " + final + "\n\ndata: [DONE]\n\n"
	for _, provider := range []config.ProviderType{config.ProviderTypeOpenAI, config.ProviderTypeAIR} {
		t.Run(string(provider), func(t *testing.T) {
			upstream := costInBodyUpstream(t, "text/event-stream", stream)
			prx, db := costInBodyProxy(provider, upstream.URL, true)
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, costInBodyRequest("/v1/chat/completions", `{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			var costs []float64
			for _, payload := range splitSSEPayloads(w.Body.Bytes(), nil) {
				var event struct {
					Usage struct {
						Cost *float64 `json:"cost"`
					} `json:"usage"`
				}
				require.NoError(t, json.Unmarshal(payload, &event))
				if event.Usage.Cost != nil {
					costs = append(costs, *event.Usage.Cost)
				}
			}
			assert.Equal(t, []float64{6, 10}, costs)
			require.Len(t, db.loggedEntries, 1)
			assert.Equal(t, 10.0, db.loggedEntries[0].Spend)
		})
	}
}

// The node's response_cost_in_body gives every client the billed cost: the
// provider's own figure never reaches it, the spend log keeps the provider's
// figure for reconciliation, and the cost the client reads last equals the
// spend row -- directly and through another router.
func TestProxyRequest_ResponseCostInBody(t *testing.T) {
	const chatStream = "data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"cost\":9.99}}\n\n" +
		"data: [DONE]\n\n"
	const chatJSON = `{"id":"c1","object":"chat.completion","model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"cost":9.99}}`
	const messagesStream = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"test-model\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":1,\"cost\":9.99}}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	// The provider's last word: a finished choice with the final usage, cut
	// before its line ends.
	const chatStreamUnterminated = "data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11,\"cost\":9.99}}\n\n" +
		"data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"cost\":9.99}}"
	const responsesJSON = `{"id":"r1","object":"response","model":"test-model","status":"completed","output":[],"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,"cost":9.99}}`
	const responsesStream = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n" +
		"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"test-model\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15,\"cost\":9.99}}}\n\n"

	for _, tc := range []struct {
		name        string
		credType    config.ProviderType
		path        string
		request     string
		contentType string
		upstream    string
	}{
		{"chat stream", config.ProviderTypeOpenAI, "/v1/chat/completions", `{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "text/event-stream", chatStream},
		{"chat json", config.ProviderTypeOpenAI, "/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`, "application/json", chatJSON},
		{"chat stream through a router", config.ProviderTypeAIR, "/v1/chat/completions", `{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "text/event-stream", chatStream},
		{"chat json through a router", config.ProviderTypeAIR, "/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`, "application/json", chatJSON},
		{"messages stream through a router", config.ProviderTypeAIR, "/v1/messages", `{"model":"test-model","max_tokens":10,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, "text/event-stream", messagesStream},
		{"responses stream through a router", config.ProviderTypeAIR, "/v1/responses", `{"model":"test-model","stream":true,"input":"hi"}`, "text/event-stream", responsesStream},
		{"responses json through a router", config.ProviderTypeAIR, "/v1/responses", `{"model":"test-model","input":"hi"}`, "application/json", responsesJSON},
		{"chat stream ending without a newline", config.ProviderTypeOpenAI, "/v1/chat/completions", `{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`, "text/event-stream", chatStreamUnterminated},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := costInBodyUpstream(t, tc.contentType, tc.upstream)
			prx, db := costInBodyProxy(tc.credType, upstream.URL, true)
			w := httptest.NewRecorder()

			prx.ProxyRequest(w, costInBodyRequest(tc.path, tc.request))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			require.Len(t, db.loggedEntries, 1)
			entry := db.loggedEntries[0]
			require.Positive(t, entry.Spend)
			out := w.Body.String()
			assert.NotContains(t, out, "9.99", "the provider's own figure must not reach the client")
			costs := regexp.MustCompile(`"cost":([0-9.]+)`).FindAllStringSubmatch(out, -1)
			require.NotEmpty(t, costs, out)
			last, err := strconv.ParseFloat(costs[len(costs)-1][1], 64)
			require.NoError(t, err)
			assert.Equal(t, entry.Spend, last, "the cost the client reads last is the spend row")
			assert.Contains(t, entry.Metadata, `"provider_reported_cost":9.99`)
		})
	}

	t.Run("message_start carries no cost", func(t *testing.T) {
		upstream := costInBodyUpstream(t, "text/event-stream", messagesStream)
		prx, _ := costInBodyProxy(config.ProviderTypeAIR, upstream.URL, true)
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, costInBodyRequest("/v1/messages", `{"model":"test-model","max_tokens":10,"stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		start := w.Body.String()[:strings.Index(w.Body.String(), "event: content_block_delta")]
		assert.NotContains(t, start, `"cost"`)
	})

	t.Run("a Responses terminal event cut before its line ends gets no cost", func(t *testing.T) {
		// The spend log reads it only after the stream (and not its paid
		// tool counters, an issue of its own), so the cost has nothing to
		// price yet; billing stays the same with the switch on and off.
		stream := "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"test-model\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15," +
			"\"server_side_tool_usage_details\":{\"x_search_calls\":1,\"x_posts_fetched\":4},\"cost\":9.99}}}"
		spend := map[bool]float64{}
		for _, enabled := range []bool{true, false} {
			upstream := costInBodyUpstream(t, "text/event-stream", stream)
			prx, db := costInBodyProxy(config.ProviderTypeOpenAI, upstream.URL, enabled)
			prx.priceRegistry.Update(map[string]*models.ModelPrice{"test-model": {InputCostPerToken: 0.5, OutputCostPerToken: 1, XSearchCostPerPost: 100}})
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, costInBodyRequest("/v1/responses", `{"model":"test-model","stream":true,"input":"hi"}`))
			require.Len(t, db.loggedEntries, 1)
			spend[enabled] = db.loggedEntries[0].Spend
			if enabled {
				assert.NotContains(t, w.Body.String(), `"cost"`)
			}
		}
		assert.Equal(t, spend[false], spend[true])
	})

	t.Run("buffered Responses through a router: the cost is the spend", func(t *testing.T) {
		// A paid counter the enrichment of a passthrough Responses body
		// does not keep, next to the provider's own cost.
		upstream := costInBodyUpstream(t, "application/json", `{"id":"r1","object":"response","model":"test-model","status":"completed","output":[],"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,"web_fetch_requests":2,"cost":9.99}}`)
		prx, db := costInBodyProxy(config.ProviderTypeAIR, upstream.URL, true)
		prx.priceRegistry.Update(map[string]*models.ModelPrice{"test-model": {InputCostPerToken: 0.5, OutputCostPerToken: 1, ToolCostPerCall: map[string]float64{"web_fetch": 100}}})
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, costInBodyRequest("/v1/responses", `{"model":"test-model","input":"hi"}`))
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		require.Len(t, db.loggedEntries, 1)
		costs := regexp.MustCompile(`"cost":([0-9.]+)`).FindAllStringSubmatch(w.Body.String(), -1)
		require.Len(t, costs, 1, w.Body.String())
		cost, err := strconv.ParseFloat(costs[0][1], 64)
		require.NoError(t, err)
		assert.Equal(t, db.loggedEntries[0].Spend, cost)
		assert.Contains(t, db.loggedEntries[0].Metadata, `"provider_reported_cost":9.99`)
	})

	t.Run("a Responses stream prices a cache write reported only as cache_write_tokens", func(t *testing.T) {
		upstream := costInBodyUpstream(t, "text/event-stream", "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"model\":\"test-model\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15,\"input_tokens_details\":{\"cache_write_tokens\":4}}}}\n\n")
		prx, db := costInBodyProxy(config.ProviderTypeOpenAI, upstream.URL, true)
		prx.priceRegistry.Update(map[string]*models.ModelPrice{"test-model": {InputCostPerToken: 0.5, OutputCostPerToken: 1, CacheCreationInputTokenCost: 2}})
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, costInBodyRequest("/v1/responses", `{"model":"test-model","stream":true,"input":"hi"}`))
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		require.Len(t, db.loggedEntries, 1)
		// 6 regular input x0.5 + 4 cache writes x2 + 5 output x1
		assert.Equal(t, 16.0, db.loggedEntries[0].Spend)
		assert.Contains(t, w.Body.String(), `"cost":16}`)
	})

	t.Run("usage the spend log could not read gets no cost", func(t *testing.T) {
		content := "data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n"
		// One usage object over two data lines: the usage observers read
		// data lines one by one and cannot parse it.
		split := content + "data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[],\"usage\":\ndata: {\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"cost\":9.99}}\n\ndata: [DONE]\n\n"
		// Only a total: the extractors read no usage from it, with or
		// without a tool report of zeros next to the provider's figure.
		totalOnly := content + "data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[],\"usage\":{\"total_tokens\":15,\"cost\":9.99}}\n\ndata: [DONE]\n\n"
		totalWithTools := content + "data: {\"id\":\"c1\",\"model\":\"test-model\",\"choices\":[],\"usage\":{\"total_tokens\":15,\"server_side_tool_usage_details\":{\"web_search_calls\":0},\"cost\":9.99}}\n\ndata: [DONE]\n\n"
		for name, tc := range map[string]struct {
			credType config.ProviderType
			stream   string
		}{
			"split, direct":                {config.ProviderTypeOpenAI, split},
			"split, through a router":      {config.ProviderTypeAIR, split},
			"total only, direct":           {config.ProviderTypeOpenAI, totalOnly},
			"total only, through a router": {config.ProviderTypeAIR, totalOnly},
			"total and zero tools, direct": {config.ProviderTypeOpenAI, totalWithTools},
		} {
			upstream := costInBodyUpstream(t, "text/event-stream", tc.stream)
			prx, _ := costInBodyProxy(tc.credType, upstream.URL, true)
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, costInBodyRequest("/v1/chat/completions", `{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
			require.Equal(t, http.StatusOK, w.Code, name)
			assert.Contains(t, w.Body.String(), `"total_tokens":15`, name)
			assert.NotContains(t, w.Body.String(), `"cost"`, name)
		}
	})

	t.Run("zero usage through a router costs zero", func(t *testing.T) {
		upstream := costInBodyUpstream(t, "application/json", `{"id":"c1","object":"chat.completion","model":"test-model","choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}`)
		prx, db := costInBodyProxy(config.ProviderTypeAIR, upstream.URL, true)
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, costInBodyRequest("/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`))
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		require.Len(t, db.loggedEntries, 1)
		assert.Zero(t, db.loggedEntries[0].Spend)
		assert.Contains(t, w.Body.String(), `"cost":0}`)
	})

	t.Run("a body with the cost loses the provider's digest", func(t *testing.T) {
		for _, tc := range []struct {
			credType                         config.ProviderType
			path, request, contentType, body string
			// rewrittenWithoutCost: the body changes without the cost too
			// (a Responses stream gets the request's store echoed).
			rewrittenWithoutCost bool
		}{
			{config.ProviderTypeOpenAI, "/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`, "application/json", chatJSON, false},
			{config.ProviderTypeOpenAI, "/v1/responses", `{"model":"test-model","stream":true,"input":"hi"}`, "text/event-stream", responsesStream, true},
			{config.ProviderTypeAnthropic, "/v1/messages", `{"model":"test-model","max_tokens":10,"stream":true,"messages":[{"role":"user","content":"hi"}]}`, "text/event-stream", messagesStream, false},
		} {
			for _, enabled := range []bool{true, false} {
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.Header().Set("Content-Type", tc.contentType)
					w.Header().Set("Content-Digest", "sha-256=:provider:")
					_, _ = w.Write([]byte(tc.body))
				}))
				prx, _ := costInBodyProxy(tc.credType, upstream.URL, enabled)
				w := httptest.NewRecorder()
				prx.ProxyRequest(w, costInBodyRequest(tc.path, tc.request))
				upstream.Close()
				require.Equal(t, http.StatusOK, w.Code)
				keepsDigest := !enabled && !tc.rewrittenWithoutCost
				assert.Equal(t, keepsDigest, w.Header().Get("Content-Digest") != "", "%s enabled=%v", tc.path, enabled)
			}
		}
	})

	t.Run("off leaves the response as it is", func(t *testing.T) {
		upstream := costInBodyUpstream(t, "application/json", chatJSON)
		prx, _ := costInBodyProxy(config.ProviderTypeOpenAI, upstream.URL, false)
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, costInBodyRequest("/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`))
		require.Equal(t, http.StatusOK, w.Code)
		assert.Contains(t, w.Body.String(), `"cost":9.99`)
	})

	t.Run("a response to another router is left as it is", func(t *testing.T) {
		upstream := costInBodyUpstream(t, "application/json", chatJSON)
		prx, _ := costInBodyProxy(config.ProviderTypeOpenAI, upstream.URL, true)
		req := costInBodyRequest("/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`)
		req.Header.Set(HeaderAIRProxyClient, "1")
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, req)
		require.Equal(t, http.StatusOK, w.Code)
		assert.Contains(t, w.Body.String(), `"cost":9.99`)
	})
}

// Image endpoints get the cost priced like their spend, which the switch does
// not change: per image as the spend log counts them, directly and through
// another router, from a JSON body or the stream event with usage, natively
// and in LiteLLM compatibility.
func TestProxyRequest_ImageResponseCostInBody(t *testing.T) {
	const generate = `{"model":"test-model","prompt":"a cat","n":3}`
	const generateStream = `{"model":"test-model","prompt":"a cat","n":3,"stream":true}`
	const imagesJSON = `{"created":1,"data":[{"b64_json":"aGk="},{"b64_json":"aGk="}],"usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,"cost":9.99}}`
	const countOnlyJSON = `{"created":1,"usage":{"generated_images":2,"input_tokens":10,"total_tokens":10,"cost":9.99}}`
	const partial = "event: image_generation.partial_image\ndata: {\"type\":\"image_generation.partial_image\",\"b64_json\":\"aGk=\"}\n\n"
	const completed = "event: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"b64_json\":\"aGk=\",\"usage\":{\"generated_images\":2,\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15,\"cost\":9.99}}\n\n"
	const countOnly = "event: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"usage\":{\"generated_images\":2}}\n\n"
	const inputOnly = "data: {\"type\":\"image_generation.input\",\"usage\":{\"input_images\":1}}\n\n"
	// 0.25 per image, 0.001 per input token; without a count the request's
	// n of 3 is billed.
	for _, tc := range []struct {
		name, path, request, contentType, upstream string
		credType                                   config.ProviderType
		spend                                      float64
	}{
		{"json", "/v1/images/generations", generate, "application/json", imagesJSON, config.ProviderTypeOpenAI, 0.51},
		{"json through a router", "/v1/images/generations", generate, "application/json", imagesJSON, config.ProviderTypeAIR, 0.51},
		{"json with a count and no data", "/v1/images/generations", generate, "application/json", countOnlyJSON, config.ProviderTypeOpenAI, 0.51},
		{"edit json", "/v1/images/edits", `{"model":"test-model","prompt":"a hat","image":"https://img.example/cat.png","n":3}`, "application/json", imagesJSON, config.ProviderTypeOpenAI, 0.51},
		{"stream", "/v1/images/generations", generateStream, "text/event-stream", partial + completed + "data: [DONE]\n\n", config.ProviderTypeOpenAI, 0.51},
		{"stream through a router", "/v1/images/generations", generateStream, "text/event-stream", partial + completed + "data: [DONE]\n\n", config.ProviderTypeAIR, 0.51},
		{"stream with only a count", "/v1/images/generations", generateStream, "text/event-stream", countOnly + "data: [DONE]\n\n", config.ProviderTypeOpenAI, 0.5},
		{"stream with only counts, input images last", "/v1/images/generations", generateStream, "text/event-stream", countOnly + inputOnly + "data: [DONE]\n\n", config.ProviderTypeOpenAI, 0.75},
		{"stream with tokens and count in two events", "/v1/images/generations", generateStream, "text/event-stream",
			"data: {\"type\":\"image_generation.partial_image\",\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15}}\n\n" + countOnly + "data: [DONE]\n\n", config.ProviderTypeOpenAI, 0.51},
		{"stream with input images after the count", "/v1/images/generations", generateStream, "text/event-stream", completed + inputOnly + "data: [DONE]\n\n", config.ProviderTypeOpenAI, 0.76},
		{"gemini stream with fewer images than asked", "/v1/images/generations", `{"model":"gemini-image","prompt":"a cat","n":3,"stream":true}`, "text/event-stream",
			"data: {\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"aW1n\"}}],\"role\":\"model\"},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":5,\"totalTokenCount\":15}}\n\n", config.ProviderTypeGemini, 0.76},
		{"stream without usage", "/v1/images/generations", generateStream, "text/event-stream",
			"event: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"b64_json\":\"aGk=\"}\n\ndata: [DONE]\n\n", config.ProviderTypeOpenAI, 0.75},
	} {
		for _, litellm := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s litellm=%v", tc.name, litellm), func(t *testing.T) {
				for _, enabled := range []bool{false, true} {
					upstream := costInBodyUpstream(t, tc.contentType, tc.upstream)
					prx, db := costInBodyProxy(tc.credType, upstream.URL, enabled)
					price := &models.ModelPrice{InputCostPerToken: 0.001, OutputCostPerImage: 0.25}
					prx.priceRegistry.Update(map[string]*models.ModelPrice{"test-model": price, "gemini-image": price})
					if litellm {
						prx.responseCompat = compatlitellm.New()
					}
					w := httptest.NewRecorder()
					prx.ProxyRequest(w, costInBodyRequest(tc.path, tc.request))
					require.Equal(t, http.StatusOK, w.Code, w.Body.String())
					require.Len(t, db.loggedEntries, 1)
					assert.InDelta(t, tc.spend, db.loggedEntries[0].Spend, 1e-9, "enabled=%v", enabled)
					costs := regexp.MustCompile(`"cost":([0-9.]+)`).FindAllStringSubmatch(w.Body.String(), -1)
					if !enabled || strings.Contains(tc.name, "without usage") {
						for _, cost := range costs {
							assert.Equal(t, "9.99", cost[1], "only a provider's own figure without the switch")
						}
						if enabled {
							assert.Empty(t, costs, w.Body.String())
						}
						continue
					}
					require.NotEmpty(t, costs, w.Body.String())
					last, err := strconv.ParseFloat(costs[len(costs)-1][1], 64)
					require.NoError(t, err)
					assert.InDelta(t, db.loggedEntries[0].Spend, last, 1e-9, "the cost the client reads last")
					assert.NotContains(t, w.Body.String(), `"cost":9.99`)
				}
			})
		}
	}

	t.Run("a large image event across many reads", func(t *testing.T) {
		image := strings.Repeat("aGk=", 64*1024)
		stream := "event: image_generation.partial_image\ndata: {\"type\":\"image_generation.partial_image\",\"b64_json\":\"" + image + "\"}\n\n" +
			"event: image_generation.completed\ndata: {\"type\":\"image_generation.completed\",\"b64_json\":\"" + image + "\",\"usage\":{\"generated_images\":2,\"input_tokens\":10,\"cost\":9.99}}\n\ndata: [DONE]\n\n"
		for _, credType := range []config.ProviderType{config.ProviderTypeOpenAI, config.ProviderTypeAIR} {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				for rest := stream; rest != ""; {
					n := min(4096, len(rest))
					_, _ = w.Write([]byte(rest[:n]))
					w.(http.Flusher).Flush()
					rest = rest[n:]
				}
			}))
			prx, db := costInBodyProxy(credType, upstream.URL, true)
			prx.priceRegistry.Update(map[string]*models.ModelPrice{"test-model": {InputCostPerToken: 0.001, OutputCostPerImage: 0.25}})
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, costInBodyRequest("/v1/images/generations", generateStream))
			upstream.Close()
			require.Equal(t, http.StatusOK, w.Code)
			require.Len(t, db.loggedEntries, 1)
			assert.InDelta(t, 0.51, db.loggedEntries[0].Spend, 1e-9, credType)
			assert.Equal(t, 2, strings.Count(w.Body.String(), image), "both images arrive whole")
			assert.Contains(t, w.Body.String(), `,"cost":0.51}`, credType)
			assert.NotContains(t, w.Body.String(), "9.99")
		}
	})

	t.Run("json from the fallback", func(t *testing.T) {
		primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			http.Error(w, `{"error":{"message":"down"}}`, http.StatusServiceUnavailable)
		}))
		t.Cleanup(primary.Close)
		fallback := costInBodyUpstream(t, "application/json", imagesJSON)
		prx := NewTestProxyBuilder().
			WithCredentials(
				config.CredentialConfig{Name: "upstream", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "k", RPM: 100, TPM: 100000},
				config.CredentialConfig{Name: "relay", Type: config.ProviderTypeProxy, BaseURL: fallback.URL, RPM: 100, TPM: 100000, IsFallback: true},
			).
			WithMasterKey("master-key").
			WithResponseCostInBody(true).
			Build()
		db := &stubLiteLLMManager{}
		prx.LiteLLMDB = db
		prx.priceRegistry = models.NewModelPriceRegistry()
		prx.priceRegistry.Update(map[string]*models.ModelPrice{"test-model": {InputCostPerToken: 0.001, OutputCostPerImage: 0.25}})
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, costInBodyRequest("/v1/images/generations", generate))
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		require.NotEmpty(t, db.loggedEntries)
		spend := db.loggedEntries[len(db.loggedEntries)-1].Spend
		assert.InDelta(t, 0.51, spend, 1e-9)
		assert.Contains(t, w.Body.String(), fmt.Sprintf(`"cost":%v`, spend))
	})
}
