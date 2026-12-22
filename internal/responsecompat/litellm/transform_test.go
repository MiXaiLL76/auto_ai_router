package litellm

import (
	"encoding/json"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTransformChatCompletion(t *testing.T) {
	transformer := New()
	result := transformer.Transform(Context{
		Endpoint:       "/v1/chat/completions",
		RequestedModel: "public-model",
		RequestID:      "request-1",
	}, Response{
		StatusCode: http.StatusOK,
		Headers: http.Header{
			"Content-Type":                   {"application/json"},
			"X-Ratelimit-Remaining-Requests": {"7"},
			"X-Provider-Request-Id":          {"provider-1"},
		},
		Body: []byte(`{
			"id": "",
			"created": null,
			"model": "provider-model",
			"choices": [{
				"index": 9,
				"message": {
					"role": null,
					"content": null,
					"refusal": null,
					"tool_calls": [{"id":"call-1","type":"function","function":{"name":"f","arguments":"{}"}}],
					"unused": null
				},
				"finish_reason": "stop",
				"content_filter_results": {"hate":{"filtered":false,"severity":"safe"}},
				"logprobs": null
			}],
			"usage": {"prompt_tokens": 2, "completion_tokens": null, "total_tokens": null}
		}`),
	})

	require.Equal(t, http.StatusOK, result.StatusCode)
	assert.Empty(t, result.Headers.Get("x-litellm-call-id"))
	assert.Empty(t, result.Headers.Get("x-litellm-model-name"))
	assert.Empty(t, result.Headers.Get("llm_provider-x-provider-request-id"))
	assert.Equal(t, "7", result.Headers.Get("x-ratelimit-remaining-requests"))
	assert.Empty(t, result.Headers.Get("X-Provider-Request-Id"))

	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	assert.NotEmpty(t, body["id"])
	assert.NotNil(t, body["created"])
	assert.Equal(t, "chat.completion", body["object"])
	assert.Equal(t, "public-model", body["model"])

	choice := body["choices"].([]any)[0].(map[string]any)
	assert.Equal(t, float64(0), choice["index"])
	assert.Equal(t, "tool_calls", choice["finish_reason"])
	assert.NotContains(t, choice, "logprobs")
	assert.NotContains(t, choice, "content_filter_results")
	choiceProviderFields := choice["provider_specific_fields"].(map[string]any)
	assert.Contains(t, choiceProviderFields, "content_filter_results")

	message := choice["message"].(map[string]any)
	assert.Equal(t, "assistant", message["role"])
	assert.Contains(t, message, "content")
	assert.Nil(t, message["content"])
	assert.NotContains(t, message, "unused")
	assert.NotContains(t, message, "refusal")
	messageProviderFields := message["provider_specific_fields"].(map[string]any)
	assert.Contains(t, messageProviderFields, "refusal")
	assert.Nil(t, messageProviderFields["refusal"])

	usage := body["usage"].(map[string]any)
	assert.Equal(t, float64(0), usage["completion_tokens"])
	assert.Equal(t, float64(0), usage["total_tokens"])
}

func TestTransformModelsUsesLiteLLMModelOwner(t *testing.T) {
	result := New().Transform(Context{Endpoint: "/v1/models"}, Response{
		StatusCode: http.StatusOK,
		Headers:    make(http.Header),
		Body:       []byte(`{"object":"list","data":[{"id":"openai/gpt-4.1-mini","object":"model","owned_by":"system"}]}`),
	})

	require.Equal(t, http.StatusOK, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	model := body["data"].([]any)[0].(map[string]any)
	assert.Equal(t, "openai", model["owned_by"])
}

func TestTransformEmbeddingDropsAIRMetadata(t *testing.T) {
	result := New().Transform(Context{
		Endpoint:       "/v1/embeddings",
		RequestedModel: "qwen/qwen3-embedding-8b",
	}, Response{
		StatusCode: http.StatusOK,
		Headers:    make(http.Header),
		Body: []byte(`{
			"id":"gen-emb-1",
			"provider":"SiliconFlow",
			"model":"provider-model",
			"object":"list",
			"data":[{"index":0,"object":"embedding","embedding":[0.1]}],
			"usage":{"prompt_tokens":3,"total_tokens":3,"cost":0.00000012,"is_byok":false,"cost_details":{"upstream_inference_cost":0.00000012}}
		}`),
	})

	require.Equal(t, http.StatusOK, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	assert.NotContains(t, body, "id")
	assert.NotContains(t, body, "provider")
	assert.Equal(t, "qwen/qwen3-embedding-8b", body["model"])
	usage := body["usage"].(map[string]any)
	assert.Equal(t, float64(0), usage["completion_tokens"])
	assert.NotContains(t, usage, "cost")
	assert.NotContains(t, usage, "cost_details")
	assert.NotContains(t, usage, "is_byok")
}

func TestTransformMissingChoices(t *testing.T) {
	result := New().Transform(Context{
		Endpoint:       "/v1/chat/completions",
		RequestedModel: "public-model",
	}, Response{
		StatusCode: http.StatusOK,
		Headers:    make(http.Header),
		Body:       []byte(`{"model":"provider-model","choices":[]}`),
	})

	assert.Equal(t, http.StatusInternalServerError, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	errorBody := body["error"].(map[string]any)
	assert.Equal(t, "Request failed", errorBody["message"])
	assert.Equal(t, "500", errorBody["code"])
}

func TestTransformError(t *testing.T) {
	result := New().Transform(Context{}, Response{
		StatusCode: http.StatusTooManyRequests,
		Headers:    http.Header{"Content-Type": {"application/json"}},
		Body:       []byte(`{"error":{"message":"Alibaba credential prod-qwen throttled; see https://provider.internal/quota","type":"provider_error","code":"quota"}}`),
	})

	assert.Equal(t, http.StatusTooManyRequests, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	errorBody := body["error"].(map[string]any)
	assert.Equal(t, "Rate limit exceeded", errorBody["message"])
	assert.Equal(t, "rate_limit_error", errorBody["type"])
	assert.Equal(t, "429", errorBody["code"])
	assert.Contains(t, errorBody, "param")
	assert.NotContains(t, string(result.Body), "Alibaba")
	assert.NotContains(t, string(result.Body), "prod-qwen")
	assert.NotContains(t, string(result.Body), "provider.internal")
}

func TestTransformError_RequestEntityTooLarge(t *testing.T) {
	result := New().Transform(Context{}, Response{
		StatusCode: http.StatusRequestEntityTooLarge,
		Headers:    http.Header{"Content-Type": {"application/json"}},
		Body:       []byte(`{"error":{"message":"payload exceeds the 32MB limit for credential internal-vertex-01"}}`),
	})

	assert.Equal(t, http.StatusRequestEntityTooLarge, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	errorBody := body["error"].(map[string]any)
	assert.Equal(t, "Request entity too large", errorBody["message"])
	assert.NotContains(t, string(result.Body), "internal-vertex-01")
}

// TestTransformError_BadRequestPreservesRouterClassification reproduces the
// real production gap: the router's own already-classified 400 body (what
// maskedUpstreamErrorBody produces natively, e.g. for a rejected "logprobs"
// parameter) must survive this compatibility layer with its message/code/
// param intact, instead of being discarded for the old hardcoded generic
// "Request failed" / param:null / code:"400".
func TestTransformError_BadRequestPreservesRouterClassification(t *testing.T) {
	result := New().Transform(Context{}, Response{
		StatusCode: http.StatusBadRequest,
		Headers:    http.Header{"Content-Type": {"application/json"}},
		Body:       []byte(`{"error":{"message":"Invalid request parameter","type":"invalid_request_error","param":"logprobs","code":"invalid_parameter"}}`),
	})

	assert.Equal(t, http.StatusBadRequest, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	errorBody := body["error"].(map[string]any)
	assert.Equal(t, "Invalid request parameter", errorBody["message"])
	assert.Equal(t, "invalid_parameter", errorBody["code"])
	assert.Equal(t, "logprobs", errorBody["param"])
}

// TestTransformError_BadRequestNeverLeaksRawUpstreamText guards the security
// property TestTransformError already checks for 429: a raw, untrusted
// upstream 400 body must never reach the client verbatim either, even
// though 400 is now classified instead of always-generic.
func TestTransformError_BadRequestNeverLeaksRawUpstreamText(t *testing.T) {
	result := New().Transform(Context{}, Response{
		StatusCode: http.StatusBadRequest,
		Headers:    http.Header{"Content-Type": {"application/json"}},
		Body:       []byte(`{"error":{"message":"Alibaba credential prod-qwen misconfigured; see https://provider.internal/setup","type":"provider_error"}}`),
	})

	assert.Equal(t, http.StatusBadRequest, result.StatusCode)
	assert.NotContains(t, string(result.Body), "Alibaba")
	assert.NotContains(t, string(result.Body), "prod-qwen")
	assert.NotContains(t, string(result.Body), "provider.internal")
}

func TestTransformDropsRoutingMetadata(t *testing.T) {
	result := New().Transform(Context{
		Endpoint:       "/v1/chat/completions",
		RequestedModel: "public-model",
	}, Response{
		StatusCode: http.StatusOK,
		Headers: http.Header{
			"Content-Type":          {"application/json"},
			"Server":                {"provider-gateway"},
			"X-Provider-Request-Id": {"provider-request"},
			"Llm_provider-Api-Base": {"https://provider.internal"},
		},
		Body: []byte(`{
			"model":"provider-model",
			"provider":"secret-provider",
			"credential_name":"prod-credential",
			"base_url":"https://provider.internal",
			"fallback_route":"secondary-provider",
			"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]
		}`),
	})

	require.Equal(t, http.StatusOK, result.StatusCode)
	assert.Empty(t, result.Headers.Get("Server"))
	assert.Empty(t, result.Headers.Get("X-Provider-Request-Id"))
	assert.Empty(t, result.Headers.Get("Llm_provider-Api-Base"))
	for _, secret := range []string{"secret-provider", "prod-credential", "provider.internal", "secondary-provider"} {
		assert.NotContains(t, string(result.Body), secret)
	}
}

func TestTransformTextCompletion(t *testing.T) {
	result := New().Transform(Context{
		Endpoint:       "/v1/completions",
		RequestedModel: "public-model",
	}, Response{
		StatusCode: http.StatusOK,
		Headers:    make(http.Header),
		Body:       []byte(`{"model":"provider-model","choices":[{"index":4,"text":"hello","finish_reason":null}]}`),
	})

	require.Equal(t, http.StatusOK, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	assert.Equal(t, "text_completion", body["object"])
	choice := body["choices"].([]any)[0].(map[string]any)
	assert.Equal(t, "hello", choice["text"])
	assert.Equal(t, "stop", choice["finish_reason"])
	assert.NotContains(t, choice, "message")
}

func TestTransformImageDropsProviderCost(t *testing.T) {
	for _, endpoint := range []string{"/v1/images/generations", "/v1/images/edits"} {
		t.Run(endpoint, func(t *testing.T) {
			result := New().Transform(Context{
				Endpoint:       endpoint,
				RequestedModel: "vendor/image-model",
			}, Response{
				StatusCode: http.StatusOK,
				Headers:    make(http.Header),
				Body:       []byte(`{"data":[{"url":"https://img.example/1.jpeg","mime_type":"image/jpeg"}],"usage":{"cost_in_usd_ticks":200000000}}`),
			})

			require.Equal(t, http.StatusOK, result.StatusCode)
			var body map[string]any
			require.NoError(t, json.Unmarshal(result.Body, &body))
			assert.NotContains(t, body, "usage")
			data := body["data"].([]any)
			require.Len(t, data, 1)
			assert.Equal(t, "https://img.example/1.jpeg", data[0].(map[string]any)["url"])
		})
	}
}

// Provider cost figures in usage expose the upstream price, while the client is
// billed by the router, so they are dropped on every surface, not only images
// and embeddings. Token counts, including non-standard ones, are kept.
func TestTransformDropsProviderCostFromUsage(t *testing.T) {
	const usage = `{"prompt_tokens":8,"completion_tokens":13,"total_tokens":21,` +
		`"prompt_tokens_details":{"cached_tokens":0,"caching_tokens":0},` +
		`"completion_tokens_details":{"reasoning_tokens":0},` +
		`"cost":0.000196,"is_byok":false,"cost_details":{"upstream_inference_cost":0.000196}}`
	tests := map[string]string{
		"/v1/chat/completions": `{"model":"provider-model","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":` + usage + `}`,
		"/v1/completions":      `{"model":"provider-model","choices":[{"text":"ok","finish_reason":"stop"}],"usage":` + usage + `}`,
		"/v1/responses":        `{"id":"resp-1","object":"response","model":"provider-model","output":[],"usage":{"input_tokens":8,"output_tokens":13,"total_tokens":21,"cost":0.000196,"is_byok":false}}`,
	}
	for endpoint, body := range tests {
		t.Run(endpoint, func(t *testing.T) {
			result := New().Transform(Context{
				Endpoint:       endpoint,
				RequestedModel: "public-model",
			}, Response{
				StatusCode: http.StatusOK,
				Headers:    make(http.Header),
				Body:       []byte(body),
			})

			require.Equal(t, http.StatusOK, result.StatusCode)
			assert.NotContains(t, string(result.Body), "cost")
			assert.NotContains(t, string(result.Body), "is_byok")
			var decoded map[string]any
			require.NoError(t, json.Unmarshal(result.Body, &decoded))
			usage := decoded["usage"].(map[string]any)
			assert.Equal(t, float64(21), usage["total_tokens"])
			if details, ok := usage["prompt_tokens_details"].(map[string]any); ok {
				assert.Equal(t, float64(0), details["caching_tokens"])
			}
		})
	}
}

func TestTransformImageKeepsTokenUsage(t *testing.T) {
	result := New().Transform(Context{
		Endpoint:       "/v1/images/generations",
		RequestedModel: "vendor/image-model",
	}, Response{
		StatusCode: http.StatusOK,
		Headers:    make(http.Header),
		Body:       []byte(`{"model":"provider-image-model","created":1,"data":[{"url":"https://img.example/1.jpeg","size":"2048x2048"}],"usage":{"generated_images":1,"output_tokens":16384,"total_tokens":16384,"cost":0.04,"cost_details":{"upstream_inference_cost":0.04},"is_byok":false}}`),
	})

	require.Equal(t, http.StatusOK, result.StatusCode)
	var body map[string]any
	require.NoError(t, json.Unmarshal(result.Body, &body))
	assert.Equal(t, "vendor/image-model", body["model"])
	usage := body["usage"].(map[string]any)
	assert.Equal(t, float64(1), usage["generated_images"])
	assert.Equal(t, float64(16384), usage["output_tokens"])
	assert.Equal(t, float64(16384), usage["total_tokens"])
	assert.NotContains(t, usage, "cost")
	assert.NotContains(t, usage, "cost_details")
	assert.NotContains(t, usage, "is_byok")
}

func TestTransformKeepsToolUsageNumbersVerbatim(t *testing.T) {
	result := New().Transform(Context{Endpoint: "/v1/chat/completions", RequestedModel: "public-model"}, Response{
		StatusCode: http.StatusOK,
		Headers:    http.Header{"Content-Type": {"application/json"}},
		Body: []byte(`{"id":"c1","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
			"tool_usage":{"image_gen":{"input_tokens":0,"output_tokens":1e-1000,"total_tokens":1e1000,"note":null}}}`),
	})
	require.Equal(t, http.StatusOK, result.StatusCode, string(result.Body))
	assert.Contains(t, string(result.Body), `"tool_usage":{"image_gen":{"input_tokens":0,"output_tokens":1e-1000,"total_tokens":1e1000}}`)
}
