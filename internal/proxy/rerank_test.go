package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/models"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/mixaill76/auto_ai_router/internal/scope"
)

const (
	rerankTestModel     = "reranker"
	rerankTestRealModel = "bge-reranker-v2-m3"
	// rerankTestTokens is what vLLM counted for rerankTestBody.
	rerankTestTokens = 57
	rerankTestPrice  = 0.000001
)

const rerankTestBody = `{
	"model": "reranker",
	"query": "What is the capital of France?",
	"documents": ["The capital of Brazil is Brasilia.", "The capital of France is Paris.", "Horses and cows are both animals."],
	"top_n": 2,
	"return_documents": true,
	"truncate_prompt_tokens": 512,
	"cache_salt": "tenant-a"
}`

// rerankTestReply is a vLLM 0.36.0 reply to rerankTestBody.
const rerankTestReply = `{"id":"score-b48e5cf1daf02ca9","model":"bge-reranker-v2-m3","usage":{"prompt_tokens":57,"total_tokens":57},` +
	`"results":[{"index":1,"document":{"text":"The capital of France is Paris.","multi_modal":null},"relevance_score":0.9999659061431885},` +
	`{"index":0,"document":{"text":"The capital of Brazil is Brasilia.","multi_modal":null},"relevance_score":0.0010937851620838046}]}`

// rerankTestReplyTotalOnly is the same reply as vLLM releases from before
// usage.prompt_tokens send it.
var rerankTestReplyTotalOnly = strings.Replace(rerankTestReply, `"prompt_tokens":57,`, ``, 1)

// rerankTestReplyNoUsage is the same reply from a server that reports no usage.
var rerankTestReplyNoUsage = strings.Replace(rerankTestReply, `"usage":{"prompt_tokens":57,"total_tokens":57},`, ``, 1)

type rerankUpstream struct {
	server *httptest.Server
	calls  atomic.Int32
	path   atomic.Value
	body   atomic.Value
}

func newRerankUpstream(t *testing.T, status int, reply string) *rerankUpstream {
	t.Helper()
	u := &rerankUpstream{}
	u.server = newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		u.calls.Add(1)
		u.path.Store(r.URL.Path)
		body, _ := io.ReadAll(r.Body)
		u.body.Store(string(body))
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, reply)
	}))
	t.Cleanup(u.server.Close)
	return u
}

func (u *rerankUpstream) receivedBody(t *testing.T) map[string]any {
	t.Helper()
	raw, _ := u.body.Load().(string)
	var body map[string]any
	require.NoError(t, json.Unmarshal([]byte(raw), &body))
	return body
}

// newRerankTestProxy builds a proxy that serves the public model "reranker"
// from the given credentials, in priority order, as bge-reranker-v2-m3. It
// prices the model per input token and records the spend log.
func newRerankTestProxy(t *testing.T, credentials ...config.CredentialConfig) (*Proxy, *stubLiteLLMManager) {
	t.Helper()
	modelConfigs := make([]config.ModelRPMConfig, 0, len(credentials))
	overrides := make(map[string]config.RetryOverrideConfig, len(credentials))
	for i := range credentials {
		credentials[i].RPM = 100
		credentials[i].TPM = 100000
		credentials[i].Priority = i + 1
		modelConfigs = append(modelConfigs, config.ModelRPMConfig{Name: rerankTestModel, Model: rerankTestRealModel, Credential: credentials[i].Name})
		overrides[credentials[i].Name] = config.RetryOverrideConfig{StatusCodes: statusRange(500, 599)}
	}
	builder := NewTestProxyBuilder().
		WithCredentials(credentials...).
		WithMasterKey("master-key").
		WithMaxProviderRetries(2).
		WithRetry(config.RetryConfig{CredentialOverrides: overrides})
	builder.config.ModelManager = models.New(builder.config.Logger, 50, modelConfigs)
	builder.config.ModelManager.LoadModelsFromConfig(credentials)
	prx := builder.Build()
	for _, cred := range credentials {
		prx.rateLimiter.AddModel(cred.Name, rerankTestModel, -1)
	}
	setTestModelPrice(prx, rerankTestModel, &models.ModelPrice{InputCostPerToken: rerankTestPrice})
	spend := &stubLiteLLMManager{}
	prx.LiteLLMDB = spend
	return prx, spend
}

func vllmRerankCredential(name, upstreamURL string) config.CredentialConfig {
	return config.CredentialConfig{Name: name, Type: config.ProviderTypeVLLM, BaseURL: upstreamURL + "/v1", APIKey: "k"}
}

func rerankRequest(body string) *http.Request {
	req := httptest.NewRequest(http.MethodPost, rerankPath, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	return req
}

func TestRerank_ForwardsBodyKeepsReplyAndBillsInputTokens(t *testing.T) {
	upstream := newRerankUpstream(t, http.StatusOK, rerankTestReply)
	prx, spend := newRerankTestProxy(t, vllmRerankCredential("vllm-rerank", upstream.server.URL))

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, rerankRequest(rerankTestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), upstream.calls.Load())
	assert.Equal(t, "/v1/rerank", upstream.path.Load())

	// Only the model id changes on the way up: no rerank field is dropped,
	// cache_salt included, and no chat field is added.
	var want map[string]any
	require.NoError(t, json.Unmarshal([]byte(rerankTestBody), &want))
	want["model"] = rerankTestRealModel
	assert.Equal(t, want, upstream.receivedBody(t))

	// The reply keeps every field (nulls and full-precision scores included)
	// and names the public model.
	var got, wantReply map[string]any
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &got))
	require.NoError(t, json.Unmarshal([]byte(rerankTestReply), &wantReply))
	wantReply["model"] = rerankTestModel
	assert.Equal(t, wantReply, got)
	assert.Contains(t, w.Body.String(), `"relevance_score":0.9999659061431885`)
	assert.Contains(t, w.Body.String(), `"multi_modal":null`)
	assert.NotContains(t, w.Body.String(), `"cost"`)

	assert.Equal(t, rerankTestTokens, prx.rateLimiter.GetCurrentTPM("vllm-rerank"))
	assert.Equal(t, rerankTestTokens, prx.rateLimiter.GetCurrentModelTPM("vllm-rerank", rerankTestModel))

	// 57 input tokens at 0.000001 USD each.
	require.Len(t, spend.loggedEntries, 1)
	entry := spend.loggedEntries[0]
	assert.Equal(t, "arerank", entry.CallType)
	assert.Equal(t, rerankTestModel, entry.ModelGroup)
	assert.Equal(t, string(config.ProviderTypeVLLM), entry.CustomLLMProvider)
	assert.Equal(t, rerankTestTokens, entry.PromptTokens)
	assert.Zero(t, entry.CompletionTokens)
	assert.Equal(t, rerankTestTokens, entry.TotalTokens)
	assert.InDelta(t, 0.000057, entry.Spend, 1e-12)
}

// A server may name the model its own way in the reply (a path, an organization
// prefix); the client still sees the model it asked for.
func TestRerank_ReplyAlwaysNamesPublicModel(t *testing.T) {
	upstream := newRerankUpstream(t, http.StatusOK, strings.Replace(rerankTestReply, `"bge-reranker-v2-m3"`, `"BAAI/bge-reranker-v2-m3"`, 1))
	prx, _ := newRerankTestProxy(t, vllmRerankCredential("vllm-rerank", upstream.server.URL))

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, rerankRequest(rerankTestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	var got map[string]any
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &got))
	assert.Equal(t, rerankTestModel, got["model"])
	assert.Len(t, got["results"], 2)
	assert.Contains(t, w.Body.String(), `"multi_modal":null`)
	assert.Contains(t, w.Body.String(), `"relevance_score":0.9999659061431885`)
}

func TestRerank_BillsEveryUsageShape(t *testing.T) {
	estimate := estimatePromptTokensForModel([]byte(strings.Replace(rerankTestBody, `"reranker"`, `"`+rerankTestRealModel+`"`, 1)), rerankTestRealModel)
	require.Positive(t, estimate)

	tests := []struct {
		name   string
		reply  string
		tokens int
	}{
		{"prompt_tokens and total_tokens", rerankTestReply, rerankTestTokens},
		{"total_tokens only", rerankTestReplyTotalOnly, rerankTestTokens},
		{"no usage is billed on the estimate", rerankTestReplyNoUsage, estimate},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream := newRerankUpstream(t, http.StatusOK, tt.reply)
			prx, spend := newRerankTestProxy(t, vllmRerankCredential("vllm-rerank", upstream.server.URL))

			w := httptest.NewRecorder()
			prx.ProxyRequest(w, rerankRequest(rerankTestBody))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			// The client still gets the usage the upstream sent, or none.
			var got, want map[string]any
			require.NoError(t, json.Unmarshal(w.Body.Bytes(), &got))
			require.NoError(t, json.Unmarshal([]byte(tt.reply), &want))
			assert.Equal(t, want["usage"], got["usage"])

			assert.Equal(t, tt.tokens, prx.rateLimiter.GetCurrentTPM("vllm-rerank"))
			require.Len(t, spend.loggedEntries, 1)
			entry := spend.loggedEntries[0]
			assert.Equal(t, tt.tokens, entry.PromptTokens)
			assert.Zero(t, entry.CompletionTokens)
			assert.InDelta(t, float64(tt.tokens)*rerankTestPrice, entry.Spend, 1e-12)
		})
	}
}

func TestRerank_ProxyLikeCredentialRelaysPathBodyAndUsage(t *testing.T) {
	for name, reply := range map[string]string{
		"prompt_tokens and total_tokens": rerankTestReply,
		"total_tokens only":              rerankTestReplyTotalOnly,
	} {
		t.Run(name, func(t *testing.T) {
			peer := newRerankUpstream(t, http.StatusOK, reply)
			prx, spend := newRerankTestProxy(t,
				config.CredentialConfig{Name: "peer-air", Type: config.ProviderTypeAIR, BaseURL: peer.server.URL, APIKey: "k"})

			w := httptest.NewRecorder()
			prx.ProxyRequest(w, rerankRequest(rerankTestBody))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			assert.Equal(t, int32(1), peer.calls.Load())
			assert.Equal(t, "/v1/rerank", peer.path.Load())
			sent := peer.receivedBody(t)
			assert.Equal(t, rerankTestModel, sent["model"], "the peer router resolves the public model itself")
			assert.Equal(t, "What is the capital of France?", sent["query"])
			assert.Len(t, sent["documents"], 3)
			assert.EqualValues(t, 2, sent["top_n"])

			assert.Contains(t, w.Body.String(), `"model":"reranker"`)
			assert.Contains(t, w.Body.String(), `"multi_modal":null`)
			assert.Equal(t, rerankTestTokens, prx.rateLimiter.GetCurrentTPM("peer-air"))
			require.Len(t, spend.loggedEntries, 1)
			assert.Equal(t, rerankTestTokens, spend.loggedEntries[0].PromptTokens)
			assert.InDelta(t, 0.000057, spend.loggedEntries[0].Spend, 1e-12)
		})
	}
}

func TestRerank_FallsBackOnRetryableStatus(t *testing.T) {
	for _, status := range []int{http.StatusInternalServerError, http.StatusServiceUnavailable} {
		t.Run(strconv.Itoa(status), func(t *testing.T) {
			primary := newRerankUpstream(t, status, `{"error":{"message":"upstream trouble"}}`)
			second := newRerankUpstream(t, http.StatusOK, rerankTestReply)
			prx, spend := newRerankTestProxy(t,
				vllmRerankCredential("vllm-rerank-1", primary.server.URL),
				vllmRerankCredential("vllm-rerank-2", second.server.URL))

			w := httptest.NewRecorder()
			prx.ProxyRequest(w, rerankRequest(rerankTestBody))

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			assert.Equal(t, int32(1), primary.calls.Load())
			assert.Equal(t, int32(1), second.calls.Load())
			assert.Equal(t, "/v1/rerank", second.path.Load())
			assert.Zero(t, prx.rateLimiter.GetCurrentTPM("vllm-rerank-1"))
			assert.Equal(t, rerankTestTokens, prx.rateLimiter.GetCurrentTPM("vllm-rerank-2"))
			require.Len(t, spend.loggedEntries, 1)
			assert.Equal(t, rerankTestTokens, spend.loggedEntries[0].PromptTokens)
		})
	}
}

func TestRerank_ClientErrorsAreNotRetriedOrBilled(t *testing.T) {
	for _, status := range []int{http.StatusBadRequest, http.StatusUnprocessableEntity} {
		t.Run(strconv.Itoa(status), func(t *testing.T) {
			primary := newRerankUpstream(t, status, `{"error":{"message":"This model's maximum context length is 8192 tokens","type":"BadRequestError","code":`+strconv.Itoa(status)+`}}`)
			second := newRerankUpstream(t, http.StatusOK, rerankTestReply)
			prx, spend := newRerankTestProxy(t,
				vllmRerankCredential("vllm-rerank-1", primary.server.URL),
				vllmRerankCredential("vllm-rerank-2", second.server.URL))

			w := httptest.NewRecorder()
			prx.ProxyRequest(w, rerankRequest(rerankTestBody))

			assert.Equal(t, status, w.Code)
			assert.Contains(t, w.Body.String(), `"error"`)
			assert.Equal(t, int32(1), primary.calls.Load())
			assert.Zero(t, second.calls.Load())
			assert.Zero(t, prx.rateLimiter.GetCurrentTPM("vllm-rerank-1"))
			for _, entry := range spend.loggedEntries {
				assert.Zero(t, entry.Spend)
				assert.Zero(t, entry.PromptTokens)
			}
		})
	}
}

func TestRerank_RoutingRejections(t *testing.T) {
	t.Run("stream", func(t *testing.T) {
		upstream := newRerankUpstream(t, http.StatusOK, rerankTestReply)
		prx, spend := newRerankTestProxy(t, vllmRerankCredential("vllm-rerank", upstream.server.URL))

		w := httptest.NewRecorder()
		prx.ProxyRequest(w, rerankRequest(strings.Replace(rerankTestBody, `"top_n": 2`, `"stream": true`, 1)))

		assert.Equal(t, http.StatusBadRequest, w.Code)
		assert.Contains(t, w.Body.String(), "stream is not supported by the rerank API")
		assert.Zero(t, upstream.calls.Load())
		for _, entry := range spend.loggedEntries {
			assert.Zero(t, entry.Spend)
		}
	})

	t.Run("provider without rerank", func(t *testing.T) {
		upstream := newRerankUpstream(t, http.StatusOK, rerankTestReply)
		prx, spend := newRerankTestProxy(t,
			config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: upstream.server.URL, APIKey: "k"})

		w := httptest.NewRecorder()
		prx.ProxyRequest(w, rerankRequest(rerankTestBody))

		assert.Equal(t, http.StatusBadRequest, w.Code)
		assert.Contains(t, w.Body.String(), "does not support the rerank API")
		assert.Zero(t, upstream.calls.Load())
		for _, entry := range spend.loggedEntries {
			assert.Zero(t, entry.Spend)
		}
	})
}

func TestRerank_LiteLLMCompatibilityLeavesReplyAlone(t *testing.T) {
	upstream := newRerankUpstream(t, http.StatusOK, rerankTestReply)
	prx, _ := newRerankTestProxy(t, vllmRerankCredential("vllm-rerank", upstream.server.URL))
	prx.responseCompat = compatlitellm.New()

	w := httptest.NewRecorder()
	prx.WithResponseCompatibility(w, rerankRequest(rerankTestBody), prx.ProxyRequest)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), `"multi_modal":null`, "nulls survive")
	assert.Contains(t, w.Body.String(), `"usage":{"prompt_tokens":57,"total_tokens":57}`)
	assert.Contains(t, w.Body.String(), `"relevance_score":0.0010937851620838046`)
}

// response_cost_in_body covers the endpoints listed in isCostInBodyPath; a
// rerank reply stays as the upstream wrote it.
func TestRerank_NodeCostInBodyLeavesReplyAlone(t *testing.T) {
	upstream := newRerankUpstream(t, http.StatusOK, rerankTestReply)
	prx, spend := newRerankTestProxy(t, vllmRerankCredential("vllm-rerank", upstream.server.URL))
	prx.responseCostInBody = true

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, rerankRequest(rerankTestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), `"usage":{"prompt_tokens":57,"total_tokens":57}`)
	require.Len(t, spend.loggedEntries, 1)
	assert.InDelta(t, 0.000057, spend.loggedEntries[0].Spend, 1e-12)
}

// A commit_deadline is a chat time-to-first-token budget. A rerank reply is
// buffered and can take longer than that with many documents.
func TestRerank_CommitDeadlineDoesNotApply(t *testing.T) {
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(300 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, rerankTestReply)
	}))
	t.Cleanup(upstream.Close)
	prx, _ := newRerankTestProxy(t, vllmRerankCredential("vllm-rerank", upstream.URL))
	prx.globalCommitDeadline = 50 * time.Millisecond

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, rerankRequest(rerankTestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Contains(t, w.Body.String(), `"results"`)
}

func TestRerankUsage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	body := []byte(rerankTestBody)

	tokens, usage := prx.rerankUsage(t.Context(), &RequestLogContext{IsRerank: true}, "c", http.StatusOK, body, "m", 57,
		&converter.TokenUsage{PromptTokens: 57})
	assert.Equal(t, 57, tokens)
	assert.Equal(t, 57, usage.PromptTokens, "a reported prompt count is kept")

	totalOnly := &RequestLogContext{IsRerank: true}
	tokens, usage = prx.rerankUsage(t.Context(), totalOnly, "c", http.StatusOK, body, "m", 57, nil)
	assert.Equal(t, 57, tokens)
	require.NotNil(t, usage, "total_tokens alone is not a free call")
	assert.Equal(t, 57, usage.PromptTokens)
	assert.Zero(t, usage.CompletionTokens)
	assert.Empty(t, totalOnly.UsageSource, "the count is the provider's, not an estimate")

	reported := &converter.TokenUsage{ProviderCostUSD: 0.25}
	_, usage = prx.rerankUsage(t.Context(), &RequestLogContext{IsRerank: true}, "c", http.StatusOK, body, "m", 57, reported)
	assert.Equal(t, 57, usage.PromptTokens)
	assert.InDelta(t, 0.25, usage.ProviderCostUSD, 1e-12, "the rest of the reported usage is kept")
	assert.Zero(t, reported.PromptTokens, "the caller's usage is not changed")

	noUsage := &RequestLogContext{IsRerank: true}
	tokens, usage = prx.rerankUsage(t.Context(), noUsage, "c", http.StatusOK, body, "m", 0, nil)
	require.NotNil(t, usage, "a reply without usage is not a free call")
	assert.Equal(t, estimatePromptTokensForModel(body, "m"), usage.PromptTokens)
	assert.Equal(t, usage.PromptTokens, tokens)
	assert.Equal(t, "estimated", noUsage.UsageSource)

	armed := &RequestLogContext{IsRerank: true}
	prx.setPromptTokensEstimate(armed, body, "m")
	tokens, usage = prx.rerankUsage(t.Context(), armed, "c", http.StatusOK, nil, "m", 0, nil)
	require.NotNil(t, usage, "without a body the armed estimate is billed")
	assert.Equal(t, estimatePromptTokensForModel(body, "m"), usage.PromptTokens)
	assert.Equal(t, usage.PromptTokens, tokens)
	assert.Equal(t, "estimated", armed.UsageSource)

	tokens, usage = prx.rerankUsage(t.Context(), &RequestLogContext{}, "c", http.StatusOK, body, "m", 57, nil)
	assert.Equal(t, 57, tokens)
	assert.Nil(t, usage, "other APIs keep their behavior")

	tokens, usage = prx.rerankUsage(t.Context(), &RequestLogContext{IsRerank: true}, "c", http.StatusBadGateway, body, "m", 0, nil)
	assert.Zero(t, tokens)
	assert.Nil(t, usage, "errors are not billed")
}

// TestRerank_ProxyFallbackBillsRelayedReply: a reply relayed by a proxy-like
// fallback is billed like a direct one. writeFallbackResponse has no request
// body at hand, so a reply without usage relies on the estimate
// TryFallbackProxy arms.
func TestRerank_ProxyFallbackBillsRelayedReply(t *testing.T) {
	body := []byte(rerankTestBody)
	estimate := estimatePromptTokensForModel(body, rerankTestModel)
	require.Positive(t, estimate)

	tests := []struct {
		name   string
		reply  string
		tokens int
		source string
	}{
		{"total_tokens only", rerankTestReplyTotalOnly, rerankTestTokens, ""},
		{"no usage", rerankTestReplyNoUsage, estimate, "estimated"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fallback := newRerankUpstream(t, http.StatusOK, tt.reply)
			prx := NewTestProxyBuilder().WithPrimaryAndFallback("http://primary.local", fallback.server.URL).Build()
			logCtx := &RequestLogContext{RequestID: "rerank-fallback", IsRerank: true, Scope: scope.PublicContext(), Logged: true}
			w := httptest.NewRecorder()

			success, reason := prx.TryFallbackProxy(w, rerankRequest(rerankTestBody), rerankTestModel, "primary", nil,
				http.StatusServiceUnavailable, RetryReasonServerErr, body, time.Now().UTC(), logCtx)

			require.True(t, success, reason)
			require.Equal(t, int32(1), fallback.calls.Load())
			assert.Equal(t, "/v1/rerank", fallback.path.Load())
			require.NotNil(t, logCtx.TokenUsage, "a relayed reply is not a free call")
			assert.Equal(t, tt.tokens, logCtx.TokenUsage.PromptTokens)
			assert.Equal(t, tt.source, logCtx.UsageSource)
			assert.Equal(t, tt.tokens, prx.rateLimiter.GetCurrentTPM("fallback"))
		})
	}
}
