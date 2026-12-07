package proxy

import (
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWriteProxyResponseSynthesizesCacheCreationFromRequestyNaming(t *testing.T) {
	// Non-streaming via a proxy credential / fallback path (writeProxyResponse):
	// the upstream (Requesty) reported the cache write only under caching_tokens.
	// The standard cache_creation_tokens must be synthesized for pricing.
	originalBody := []byte(`{"id":"rqsty-cmpl-1","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":130,"completion_tokens":10,"total_tokens":140,"prompt_tokens_details":{"cached_tokens":0,"caching_tokens":100,"caching_token_details":{"caching_1h_tokens":0,"caching_5m_tokens":100}}}}`)
	resp := &ProxyResponse{
		StatusCode: http.StatusOK,
		Headers:    http.Header{"Content-Type": []string{"application/json"}},
		Body:       append([]byte(nil), originalBody...),
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, &config.CredentialConfig{Name: "test"}, "anthropic/claude-sonnet-4.6", nil, nil)

	require.Equal(t, http.StatusOK, w.Code)
	var payload struct {
		Usage struct {
			PromptTokensDetails struct {
				CacheCreationTokens      int `json:"cache_creation_tokens"`
				CachingTokens            int `json:"caching_tokens"`
				CacheCreationTokenDetail struct {
					Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens"`
				} `json:"cache_creation_token_details"`
			} `json:"prompt_tokens_details"`
		} `json:"usage"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &payload))
	d := payload.Usage.PromptTokensDetails
	assert.Equal(t, 100, d.CacheCreationTokens, "standard name must be synthesized")
	assert.Equal(t, 100, d.CachingTokens, "Requesty field preserved")
	assert.Equal(t, 100, d.CacheCreationTokenDetail.Ephemeral5mInputTokens)
}

func TestWriteProxyResponseNormalizesQwenUsageBeforeCompression(t *testing.T) {
	originalBody := []byte(`{"id":"chatcmpl-1","choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1370,"completion_tokens":4774,"completion_tokens_details":{"text_tokens":4774,"reasoning_tokens":4417,"provider_detail":"kept"}},"provider_metadata":{"trace":"kept"}}`)
	resp := &ProxyResponse{
		StatusCode: http.StatusOK,
		Headers: http.Header{
			"Content-Type":   []string{"application/json"},
			"ETag":           []string{`"upstream-body"`},
			"Content-Digest": []string{"sha-256=:invalid-after-normalization=:"},
			"X-Provider":     []string{"kept"},
		},
		Body: append([]byte(nil), originalBody...),
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	req.Header.Set("Accept-Encoding", "gzip")
	w := httptest.NewRecorder()

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, &config.CredentialConfig{Name: "test"}, "qwen/qwen3.6-35b-a3b", nil, nil)

	require.Equal(t, http.StatusOK, w.Code)
	require.Equal(t, "gzip", w.Header().Get("Content-Encoding"))
	assert.Equal(t, strconv.Itoa(w.Body.Len()), w.Header().Get("Content-Length"))
	assert.Empty(t, w.Header().Get("ETag"))
	assert.Empty(t, w.Header().Get("Content-Digest"))
	assert.Equal(t, "kept", w.Header().Get("X-Provider"))
	assert.Equal(t, originalBody, resp.Body, "diagnostic upstream body must remain unchanged")

	zr, err := gzip.NewReader(w.Body)
	require.NoError(t, err)
	decoded, err := io.ReadAll(zr)
	require.NoError(t, err)
	require.NoError(t, zr.Close())

	var payload struct {
		ID      string `json:"id"`
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens        int `json:"completion_tokens"`
			CompletionTokensDetails struct {
				TextTokens      int    `json:"text_tokens"`
				ReasoningTokens int    `json:"reasoning_tokens"`
				ProviderDetail  string `json:"provider_detail"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
		ProviderMetadata struct {
			Trace string `json:"trace"`
		} `json:"provider_metadata"`
	}
	require.NoError(t, json.Unmarshal(decoded, &payload))
	assert.Equal(t, "chatcmpl-1", payload.ID)
	require.Len(t, payload.Choices, 1)
	assert.Equal(t, "ok", payload.Choices[0].Message.Content)
	assert.Equal(t, 4774, payload.Usage.CompletionTokens)
	assert.Equal(t, 357, payload.Usage.CompletionTokensDetails.TextTokens)
	assert.Equal(t, 4417, payload.Usage.CompletionTokensDetails.ReasoningTokens)
	assert.Empty(t, payload.Usage.CompletionTokensDetails.ProviderDetail)
	assert.Empty(t, payload.ProviderMetadata.Trace)
}

func TestWriteProxyResponseMasksError(t *testing.T) {
	originalBody := []byte(`{"error":{"message":"upstream failed"},"usage":{"completion_tokens":4774,"completion_tokens_details":{"text_tokens":4774,"reasoning_tokens":4417}}}`)
	resp := &ProxyResponse{
		StatusCode: http.StatusBadGateway,
		Headers:    http.Header{"ETag": []string{`"unchanged-error-body"`}},
		Body:       originalBody,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, &config.CredentialConfig{Name: "test"}, "qwen3.6-35b-a3b", nil, nil)

	assert.Equal(t, http.StatusBadGateway, w.Code)
	assert.NotContains(t, w.Body.String(), "upstream failed")
	assert.Contains(t, w.Body.String(), "Request failed")
	assert.Empty(t, w.Header().Get("ETag"))
}

func TestWriteProxyResponseClassifiesBadRequestError(t *testing.T) {
	originalBody := []byte(`{"error":{"message":"tool_choice type must be one of auto, none, required","param":"tool_choice","code":"invalid_request_error"}}`)
	resp := &ProxyResponse{
		StatusCode: http.StatusBadRequest,
		Headers:    http.Header{"ETag": []string{`"raw-error"`}},
		Body:       originalBody,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, &config.CredentialConfig{Name: "test"}, "gpt-4o", nil, nil)

	require.Equal(t, http.StatusBadRequest, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	assert.Empty(t, w.Header().Get("ETag"))
	assert.NotContains(t, w.Body.String(), "must be one of")
	assert.Contains(t, w.Body.String(), `"message":"Invalid tool_choice"`)
	assert.Contains(t, w.Body.String(), `"code":"invalid_tool_choice"`)
	assert.Contains(t, w.Body.String(), `"param":"tool_choice"`)
	assert.Equal(t, originalBody, resp.Body)
}

func TestWriteProxyResponseAddsMissingQwenTextTokens(t *testing.T) {
	resp := &ProxyResponse{
		StatusCode: http.StatusOK,
		Headers:    http.Header{"Content-Type": []string{"application/json"}},
		Body:       []byte(`{"choices":[{"message":{"content":"ok"}}],"usage":{"completion_tokens":202,"completion_tokens_details":{"reasoning_tokens":194}}}`),
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, &config.CredentialConfig{Name: "test"}, "qwen3.7-plus", nil, nil)

	assert.Contains(t, w.Body.String(), `"text_tokens":8`)
	assert.Contains(t, w.Body.String(), `"reasoning_tokens":194`)
}

func TestWriteProxyResponseUsesQwenResponseModel(t *testing.T) {
	resp := &ProxyResponse{
		StatusCode: http.StatusOK,
		Headers:    http.Header{"Content-Type": []string{"application/json"}},
		Body:       []byte(`{"model":"qwen3.7-plus","choices":[{"message":{"content":"ok"}}],"usage":{"completion_tokens":202,"completion_tokens_details":{"text_tokens":0,"reasoning_tokens":194}}}`),
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	logCtx := &RequestLogContext{PublicModelID: "qwen3.7-plus"}
	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, &config.CredentialConfig{Name: "test"}, "provider-backend-alias", logCtx, nil)

	assert.Contains(t, w.Body.String(), `"text_tokens":8`)
}

func TestWriteProxyResponseProManMasksErrorAndStripsHeaders(t *testing.T) {
	rawBody := []byte(`{"error":{"message":"litellm.BadRequestError: Received Model Group=anthropic/claude-haiku-4-5-20251001/anthropic-direct-client-0dce8b1a Available Model Group Fallbacks=None"}}`)
	resp := &ProxyResponse{
		StatusCode: http.StatusBadRequest,
		Headers: http.Header{
			"Content-Type":      []string{"application/json"},
			"X-Litellm-Version": []string{"1.92.0"},
			"Llm_provider-Base": []string{"anthropic-direct"},
			"Server":            []string{"uvicorn"},
			"ETag":              []string{`"raw-error"`},
		},
		Body: rawBody,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()
	cred := &config.CredentialConfig{Name: "proman", Type: config.ProviderTypeProMan}

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, cred, "claude-haiku-4.5", nil, nil)

	require.Equal(t, http.StatusBadRequest, w.Code)
	assert.Equal(t, "application/json", w.Header().Get("Content-Type"))
	assert.Empty(t, w.Header().Get("X-Litellm-Version"))
	assert.Empty(t, w.Header().Get("Llm_provider-Base"))
	assert.Empty(t, w.Header().Get("Server"))
	assert.Empty(t, w.Header().Get("ETag"))
	assert.NotContains(t, w.Body.String(), "litellm")
	assert.NotContains(t, w.Body.String(), "anthropic-direct-client")
	assert.Contains(t, w.Body.String(), "Invalid model")
	assert.Equal(t, rawBody, resp.Body, "raw upstream body should remain available to internal logging")
}

func TestWriteProxyResponseProManSanitizesSuccessBody(t *testing.T) {
	resp := &ProxyResponse{
		StatusCode: http.StatusOK,
		Headers: http.Header{
			"Content-Type":      []string{"application/json"},
			"X-Litellm-Version": []string{"1.92.0"},
			"ETag":              []string{`"raw-success"`},
		},
		Body: []byte(`{"id":"chatcmpl-1","model":"anthropic/claude-haiku-4-5-20251001/anthropic-direct-client-0dce8b1a","provider_specific_fields":{"trace":"hidden"},"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`),
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()
	cred := &config.CredentialConfig{Name: "proman", Type: config.ProviderTypeProMan}

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, cred, "claude-haiku-4.5", nil, nil)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Empty(t, w.Header().Get("X-Litellm-Version"))
	assert.Empty(t, w.Header().Get("ETag"))
	assert.Contains(t, w.Body.String(), `"model":"claude-haiku-4.5"`)
	assert.NotContains(t, w.Body.String(), "provider_specific_fields")
	assert.NotContains(t, w.Body.String(), "anthropic-direct-client")
}

func TestWriteProxyResponseSanitizesAllCredentialTypes(t *testing.T) {
	rawBody := []byte(`{"model":"anthropic/customer-choice","caller":"customer-app","provider_specific_fields":{"keep":"regular"},"choices":[{"message":{"content":"ok"}}]}`)
	resp := &ProxyResponse{
		StatusCode: http.StatusOK,
		Headers: http.Header{
			"Content-Type": []string{"application/json"},
			"Server":       []string{"provider-server"},
		},
		Body: rawBody,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()
	cred := &config.CredentialConfig{Name: "anthropic-promanYT-01", Type: config.ProviderTypeAnthropic}

	NewTestProxyBuilder().Build().writeProxyResponse(w, resp, req, cred, "claude-haiku-4.5", nil, nil)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "provider-server", w.Header().Get("Server"))
	assert.NotContains(t, w.Body.String(), `"caller":"customer-app"`)
	assert.NotContains(t, w.Body.String(), `"provider_specific_fields"`)
	assert.NotContains(t, w.Body.String(), "anthropic-direct-client")
}

func TestClientResponseBodyForProManMasksErrors(t *testing.T) {
	cred := &config.CredentialConfig{Name: "proman", Type: config.ProviderTypeProMan}
	raw := []byte(`{"error":{"message":"litellm.BadRequestError: Received Model Group=anthropic/claude/anthropic-direct-client-0dce8b1a Available Model Group Fallbacks=None"}}`)

	body, changed, masked := clientResponseBodyForCredential(400, raw, cred, "claude-haiku-4.5", "0123456789abcdef0123456789abcdef")

	require.True(t, changed)
	require.True(t, masked)
	assert.NotContains(t, string(body), "litellm")
	assert.NotContains(t, string(body), "anthropic-direct-client")
	assert.NotContains(t, string(body), "Model Group")
	assert.Contains(t, string(body), "Invalid model")
	assert.Contains(t, string(body), `"request_id":"0123456789abcdef0123456789abcdef"`)
}

func TestWriteProxyStreamingResponseNormalizesQwenUsage(t *testing.T) {
	stream := "event: message\r\n" +
		`data: {"choices":[],"usage":{"prompt_tokens":1370,"completion_tokens":4774,"completion_tokens_details":{"text_tokens":4774,"reasoning_tokens":4417,"provider_detail":"kept"}}}` + "\r\n\r\n" +
		"data: [DONE]\r\n\r\n"
	resp := &ProxyResponse{
		StatusCode: http.StatusOK,
		Headers: http.Header{
			"Content-Type": []string{"text/event-stream"},
			"Digest":       []string{"sha-256=:invalid-after-normalization=:"},
		},
		StreamBody:  io.NopCloser(strings.NewReader(stream)),
		IsStreaming: true,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	usage, err := NewTestProxyBuilder().Build().writeProxyStreamingResponseWithTokens(
		w,
		resp,
		req,
		&config.CredentialConfig{Name: "test"},
		"gateway/qwen3.6-35b-a3b-20260415",
		"qwen3.6-35b-a3b",
		nil,
	)

	require.NoError(t, err)
	require.NotNil(t, usage)
	assert.Empty(t, w.Header().Get("Digest"))
	assert.Equal(t, 1370, usage.PromptTokens)
	assert.Equal(t, 4774, usage.CompletionTokens)
	assert.Equal(t, 357, usage.OutputTextTokens)
	assert.Equal(t, 4417, usage.ReasoningTokens)
	assert.Contains(t, w.Body.String(), "event: message\r\n")
	assert.Contains(t, w.Body.String(), `"text_tokens":357`)
	assert.Contains(t, w.Body.String(), `"reasoning_tokens":4417`)
	assert.NotContains(t, w.Body.String(), `"provider_detail"`)
	assert.Contains(t, w.Body.String(), "data: [DONE]\r\n\r\n")
}

func TestWriteProxyStreamingResponsePreservesNormalizedCachedAudioUsage(t *testing.T) {
	stream := `data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":80,"cached_audio_tokens":40,"audio_tokens":60}}}` + "\n\n" +
		"data: [DONE]\n\n"
	resp := &ProxyResponse{
		StatusCode:  http.StatusOK,
		Headers:     http.Header{"Content-Type": []string{"text/event-stream"}},
		StreamBody:  io.NopCloser(strings.NewReader(stream)),
		IsStreaming: true,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	usage, err := NewTestProxyBuilder().Build().writeProxyStreamingResponseWithTokens(
		w,
		resp,
		req,
		&config.CredentialConfig{Name: "downstream-air", Type: config.ProviderTypeAIR},
		"gpt-4o-audio",
		"gpt-4o-audio",
		nil,
		converter.TokenUsageExtractionOptions{AudioInputIncludesCachedAudio: false},
	)

	require.NoError(t, err)
	require.NotNil(t, usage)
	assert.Equal(t, 200, usage.PromptTokens)
	assert.Equal(t, 80, usage.CachedInputTokens)
	assert.Equal(t, 40, usage.CachedAudioInputTokens)
	assert.Equal(t, 60, usage.AudioInputTokens)
}

func TestWriteProxyStreamingResponseNormalizesRawOpenAICachedAudioUsage(t *testing.T) {
	stream := `data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":80,"cached_audio_tokens":40,"audio_tokens":100}}}` + "\n\n" +
		"data: [DONE]\n\n"
	resp := &ProxyResponse{
		StatusCode:  http.StatusOK,
		Headers:     http.Header{"Content-Type": []string{"text/event-stream"}},
		StreamBody:  io.NopCloser(strings.NewReader(stream)),
		IsStreaming: true,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := httptest.NewRecorder()

	usage, err := NewTestProxyBuilder().Build().writeProxyStreamingResponseWithTokens(
		w,
		resp,
		req,
		&config.CredentialConfig{Name: "generic-openai-proxy", Type: config.ProviderTypeProxy},
		"gpt-4o-audio",
		"gpt-4o-audio",
		nil,
	)

	require.NoError(t, err)
	require.NotNil(t, usage)
	assert.Equal(t, 200, usage.PromptTokens)
	assert.Equal(t, 80, usage.CachedInputTokens)
	assert.Equal(t, 40, usage.CachedAudioInputTokens)
	assert.Equal(t, 60, usage.AudioInputTokens)
}

func TestWriteProxyStreamingResponseQwenDrainCapturesUsage(t *testing.T) {
	upstreamServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, ok := w.(http.Flusher)
		require.True(t, ok)

		chunks := []string{
			`data: {"choices":[{"delta":{"content":"answer"}}]}` + "\n\n",
			`data: {"choices":[],"usage":{"prompt_tokens":1370,"completion_tokens":4774,"completion_tokens_details":{"text_tokens":4774,"reasoning_tokens":4417}}}` + "\n\n",
			"data: [DONE]\n\n",
		}
		for _, chunk := range chunks {
			_, _ = fmt.Fprint(w, chunk)
			flusher.Flush()
			time.Sleep(2 * time.Millisecond)
		}
	}))
	defer upstreamServer.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeProxy, upstreamServer.URL, "key1").
		WithRequestTimeout(5 * time.Second).
		WithDrainUpstreamOnAbort(true).
		Build()
	upstreamResp, err := http.Get(upstreamServer.URL)
	require.NoError(t, err)
	defer func() { _ = upstreamResp.Body.Close() }()

	proxyResp := &ProxyResponse{
		StatusCode:  http.StatusOK,
		Headers:     upstreamResp.Header,
		StreamBody:  upstreamResp.Body,
		IsStreaming: true,
	}
	w := newFailAfterNBytesWriter(10)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	usage, err := prx.writeProxyStreamingResponseWithTokens(w, proxyResp, req, &config.CredentialConfig{Name: "test"}, "qwen3.6-35b-a3b", "qwen3.6-35b-a3b", nil)

	require.Error(t, err)
	require.NotNil(t, usage)
	assert.Equal(t, 1370, usage.PromptTokens)
	assert.Equal(t, 4774, usage.CompletionTokens)
	assert.Equal(t, 357, usage.OutputTextTokens)
	assert.Equal(t, 4417, usage.ReasoningTokens)
}

func TestWriteProxyStreamingResponsePreservesToolOnlyUsage(t *testing.T) {
	const stream = "data: {\"choices\":[{\"message\":{\"annotations\":[{\"type\":\"url_citation\"}]}}]}\n\ndata: [DONE]\n\n"
	resp := &ProxyResponse{
		StatusCode:  http.StatusOK,
		Headers:     http.Header{"Content-Type": []string{"text/event-stream"}},
		StreamBody:  io.NopCloser(strings.NewReader(stream)),
		IsStreaming: true,
	}
	p := NewTestProxyBuilder().Build()
	cred := &config.CredentialConfig{Name: "proxy", Type: config.ProviderTypeProxy}
	logCtx := &RequestLogContext{Credential: cred}
	usage, err := p.writeProxyStreamingResponseWithTokens(httptest.NewRecorder(), resp, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil), cred, "test-model", "test-model", logCtx)
	require.NoError(t, err)
	require.NotNil(t, usage)
	require.Equal(t, 1, usage.WebSearchRequests)
}
