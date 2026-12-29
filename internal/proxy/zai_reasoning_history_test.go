package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// An Anthropic client replays its earlier thinking in the history. Z.AI
// ignores thinking_blocks and reads the reasoning from reasoning_content, so
// the router adds reasoning_content beside the blocks (kept whole for a later
// Claude round trip) on its way to https://api.z.ai/api/paas/v4.
func TestProxyRequest_MessagesHistoryReasoningReachesZAIAsReasoningContent(t *testing.T) {
	sent := make(chan []byte, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/api/paas/v4/chat/completions", r.URL.Path)
		body, _ := io.ReadAll(r.Body)
		sent <- body
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c1","object":"chat.completion","created":1,"model":"glm-5.4",` +
			`"choices":[{"index":0,"message":{"role":"assistant","content":"1173","reasoning_content":"391*3"},"finish_reason":"stop"}],` +
			`"usage":{"prompt_tokens":40,"completion_tokens":5,"total_tokens":45}}`))
	}))
	defer upstream.Close()
	target, err := url.Parse(upstream.URL)
	require.NoError(t, err)

	prx := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{
			Name: "zai", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.z.ai/api/paas/v4/",
			APIKey: "upstream-key", RPM: 100, TPM: -1,
		}).
		WithMasterKey("master-key").
		Build()
	prx.client = &http.Client{Transport: rewriteHostTransport{target: target}}

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, forcedStreamRequest("/v1/messages", `{"model":"glm-5.4","max_tokens":300,`+
		`"messages":[`+
		`{"role":"user","content":"17*23?"},`+
		`{"role":"assistant","content":[{"type":"thinking","thinking":"17*23=391","signature":""},{"type":"text","text":"391"}]},`+
		`{"role":"user","content":"And 3*391?"}]}`))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	var body struct {
		Messages []map[string]any `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(<-sent, &body))
	require.Len(t, body.Messages, 3)
	older := body.Messages[1]
	assert.Equal(t, "17*23=391", older["reasoning_content"])
	assert.Equal(t, "391", older["content"])
	assert.Contains(t, older, "thinking_blocks", "the blocks stay for a Claude round trip")
}

// For Z.AI the prompt estimate counts the history reasoning (moved into
// reasoning_content) as input, exactly like the same history already sent as
// reasoning_content on /v1/chat/completions -- where Z.AI keeps it.
func TestEstimateRequestCostCountsReasoningZAIIsSent(t *testing.T) {
	registry := routermodels.NewModelPriceRegistry()
	registry.Update(map[string]*routermodels.ModelPrice{
		"glm-5.4": {InputCostPerToken: 0.01, OutputCostPerToken: 0.02},
		"glm-4.7": {InputCostPerToken: 0.01, OutputCostPerToken: 0.02},
	})
	reasoning := strings.Repeat("seventeen times twenty three ", 20)
	withBlocks := []byte(`{"messages":[{"role":"assistant","content":"391","thinking_blocks":[{"type":"thinking","thinking":"` +
		reasoning + `"}]}],"max_completion_tokens":10}`)
	asChat := []byte(`{"messages":[{"role":"assistant","content":"391","reasoning_content":"` + reasoning + `"}],"max_completion_tokens":10}`)
	prx := NewTestProxyBuilder().WithTiktokenEnabled(true).Build()
	prx.priceRegistry = registry
	estimate := func(baseURL, model string, body []byte) float64 {
		logCtx := &RequestLogContext{Credential: &config.CredentialConfig{Type: config.ProviderTypeOpenAI, BaseURL: baseURL}}
		cost, ok := prx.estimateRequestCost(logCtx, model, model, model, reqbody.Parse(body))
		require.True(t, ok)
		return cost
	}

	zai := "https://api.z.ai/api/paas/v4/"
	coding := "https://api.z.ai/api/coding/paas/v4"
	// GLM-5.4 preserves the history everywhere, on both Z.AI endpoints.
	assert.InDelta(t, estimate(zai, "glm-5.4", asChat), estimate(zai, "glm-5.4", withBlocks), 1e-9)
	assert.InDelta(t, estimate(coding, "glm-5.4", asChat), estimate(coding, "glm-5.4", withBlocks), 1e-9)
	assert.Less(t, estimate("https://api.cometapi.com/v1", "glm-5.4", withBlocks), estimate(zai, "glm-5.4", withBlocks))

	// An older model clears the history on the standard API, so the reasoning is
	// not billed input there; the Coding Plan endpoint keeps it.
	plain := []byte(`{"messages":[{"role":"assistant","content":"391"}],"max_completion_tokens":10}`)
	assert.InDelta(t, estimate(zai, "glm-4.7", plain), estimate(zai, "glm-4.7", withBlocks), 1e-9)
	assert.Less(t, estimate(zai, "glm-4.7", withBlocks), estimate(zai, "glm-5.4", withBlocks))
	assert.InDelta(t, estimate(coding, "glm-4.7", asChat), estimate(coding, "glm-4.7", withBlocks), 1e-9)

	// thinking.clear_thinking: false asks for preserved thinking on the standard API,
	// so the reasoning is counted there again -- as it is for GLM-5.4.
	keepThinking := []byte(`{"messages":[{"role":"assistant","content":"391","thinking_blocks":[{"type":"thinking","thinking":"` +
		reasoning + `"}]}],"max_completion_tokens":10,"thinking":{"type":"enabled","clear_thinking":false}}`)
	assert.InDelta(t, estimate(zai, "glm-5.4", asChat), estimate(zai, "glm-4.7", keepThinking), 1e-9)
	assert.Less(t, estimate(zai, "glm-4.7", withBlocks), estimate(zai, "glm-4.7", keepThinking))
}

// Narrowing the estimate must not narrow the request: an older model on the
// standard API still gets the history reasoning in reasoning_content, even
// though the estimate leaves it out.
func TestProxyRequest_OldZAIModelStillGetsHistoryReasoning(t *testing.T) {
	sent := make(chan []byte, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		sent <- body
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c1","object":"chat.completion","created":1,"model":"glm-4.7",` +
			`"choices":[{"index":0,"message":{"role":"assistant","content":"391"},"finish_reason":"stop"}],` +
			`"usage":{"prompt_tokens":40,"completion_tokens":5,"total_tokens":45}}`))
	}))
	defer upstream.Close()
	target, err := url.Parse(upstream.URL)
	require.NoError(t, err)

	prx := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{
			Name: "zai", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.z.ai/api/paas/v4/",
			APIKey: "upstream-key", RPM: 100, TPM: -1,
		}).
		WithMasterKey("master-key").
		Build()
	prx.client = &http.Client{Transport: rewriteHostTransport{target: target}}

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, forcedStreamRequest("/v1/messages", `{"model":"glm-4.7","max_tokens":300,`+
		`"messages":[`+
		`{"role":"user","content":"17*23?"},`+
		`{"role":"assistant","content":[{"type":"thinking","thinking":"17*23=391","signature":""},{"type":"text","text":"391"}]},`+
		`{"role":"user","content":"And 3*391?"}]}`))
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())

	var body struct {
		Messages []map[string]any `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(<-sent, &body))
	require.Len(t, body.Messages, 3)
	assert.Equal(t, "17*23=391", body.Messages[1]["reasoning_content"],
		"an old model that clears history on the standard API still receives it")
}
