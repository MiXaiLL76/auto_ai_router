package proxy

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	pricing "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// qlanChatUsage is the Chat Completions usage Qlan (api.web-llm.qlan.ai, an
// Anthropic relay behind the OpenAI protocol) answers with: the cache write
// total is repeated under three names, and the Anthropic 5m/1h split is given
// as FLAT counters beside them instead of under cache_creation_token_details.
// 40 tokens went to the five-minute cache and 80 to the one-hour one.
// One line, so it can be a single SSE data line too.
const qlanChatUsage = `{"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250, "prompt_tokens_details": {"cached_tokens": 80, "cached_creation_tokens": 120, "cache_write_tokens": 120, "cache_write_5m_tokens": 40, "cache_write_1h_tokens": 80}}`

// qlanPrice prices the one-hour write above the five-minute one, which is why
// the flat split has to be read: as one tier the write would cost 360 and the
// hour-long part would be sold below cost.
func qlanPrice() *pricing.ModelPrice {
	return &pricing.ModelPrice{
		InputCostPerToken:                   1,
		OutputCostPerToken:                  2,
		CacheReadInputTokenCost:             0.5,
		CacheCreationInputTokenCost:         3,
		CacheCreationInputTokenCostAbove1hr: 6,
	}
}

// qlanProxy builds a proxy whose openai-type credential serves the Anthropic
// model through Qlan's OpenAI-compatible endpoint, as in production.
func qlanProxy(t *testing.T, upstreamURL string, dbStub *stubLiteLLMManager) *Proxy {
	t.Helper()

	builder := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{
			Name:    "qlan-claude",
			Type:    config.ProviderTypeOpenAI,
			BaseURL: upstreamURL,
			APIKey:  "upstream-key",
			RPM:     100,
			TPM:     5_000_000,
		}).
		WithMasterKey("master-key")
	builder.config.ModelManager = pricing.New(builder.config.Logger, 50, []config.ModelRPMConfig{
		{Name: "claude-opus-5.5", Credential: "qlan-claude"},
	})
	builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
	prx := builder.Build()
	prx.LiteLLMDB = dbStub
	setTestModelPrice(prx, "claude-opus-5.5", qlanPrice())
	return prx
}

// assertQlanCacheTTLSplit checks the spend log of a request that wrote 40
// tokens to the five-minute cache and 80 to the one-hour one: both tiers have
// to be there, and the one-hour part has to be billed at the price above the
// five-minute one (600 = 40 x 3 + 80 x 6).
func assertQlanCacheTTLSplit(t *testing.T, entrySpend float64, metadata map[string]interface{}) {
	t.Helper()

	usageObject := metadata["usage_object"].(map[string]interface{})
	inputDetails := usageObject["prompt_tokens_details"].(map[string]interface{})
	assert.Equal(t, float64(120), inputDetails["cache_creation_tokens"])

	creationDetails, ok := inputDetails["cache_creation_token_details"].(map[string]interface{})
	require.True(t, ok, "the flat cache_write_5m/1h split must reach the spend log")
	assert.Equal(t, float64(40), creationDetails["ephemeral_5m_input_tokens"])
	assert.Equal(t, float64(80), creationDetails["ephemeral_1h_input_tokens"])

	costBreakdown := metadata["cost_breakdown"].(map[string]interface{})
	assert.Equal(t, float64(600), costBreakdown["cache_creation_cost"])
	// 0 regular input (200 - 80 cached - 120 written) + 80 cache reads x0.5
	// + 600 cache writes + 50 output x2
	assert.Equal(t, float64(740), costBreakdown["total_cost"])
	assert.InDelta(t, 740, entrySpend, 1e-9)
}

// TestProxyRequest_QlanChatCacheTTLSplit: a Chat Completions request whose
// answer carries the cache-write TTL split as flat cache_write_5m_tokens /
// cache_write_1h_tokens. Both tiers must reach the spend log, and the
// one-hour part must be billed at its own price.
func TestProxyRequest_QlanChatCacheTTLSplit(t *testing.T) {
	const upstreamBody = `{
		"id": "msg_qlan_1",
		"object": "chat.completion",
		"created": 1,
		"model": "claude-opus-5.5",
		"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
		"usage": ` + qlanChatUsage + `
	}`

	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/v1/chat/completions", r.URL.Path)
		require.Equal(t, "Bearer upstream-key", r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(upstreamBody))
	}))
	t.Cleanup(upstream.Close)

	dbStub := &stubLiteLLMManager{}
	prx := qlanProxy(t, upstream.URL, dbStub)

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"claude-opus-5.5","messages":[{"role":"user","content":"hello"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, dbStub.loggedEntries, 1)
	entry := dbStub.loggedEntries[0]
	assert.Equal(t, 200, entry.PromptTokens)
	assert.Equal(t, 50, entry.CompletionTokens)

	assertQlanCacheTTLSplit(t, entry.Spend, decodeMetadata(t, entry.Metadata))
}

// TestProxyRequest_QlanChatStreamCacheTTLSplit: the same flat split in a
// streamed answer (the terminal chunk's usage), which the router reads on its
// own path.
func TestProxyRequest_QlanChatStreamCacheTTLSplit(t *testing.T) {
	sse := "data: " +
		`{"id":"chatcmpl-qlan","object":"chat.completion.chunk","created":1,"model":"claude-opus-5.5","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}` +
		"\n\ndata: " +
		`{"id":"chatcmpl-qlan","object":"chat.completion.chunk","created":1,"model":"claude-opus-5.5","choices":[],` +
		`"usage":` + qlanChatUsage + `}` +
		"\n\ndata: [DONE]\n\n"

	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/v1/chat/completions", r.URL.Path)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sse))
	}))
	t.Cleanup(upstream.Close)

	dbStub := &stubLiteLLMManager{}
	prx := qlanProxy(t, upstream.URL, dbStub)

	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"claude-opus-5.5","messages":[{"role":"user","content":"hello"}],"stream":true,"stream_options":{"include_usage":true}}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	require.Len(t, dbStub.loggedEntries, 1)
	entry := dbStub.loggedEntries[0]
	assert.Equal(t, 200, entry.PromptTokens)
	assert.Equal(t, 50, entry.CompletionTokens)

	assertQlanCacheTTLSplit(t, entry.Spend, decodeMetadata(t, entry.Metadata))
}
