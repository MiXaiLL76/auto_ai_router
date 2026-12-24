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
	litellmmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The incident shape: Anthropic declined before any output and reported the
// whole prompt as a cache write; Anthropic billed $0 for it.
func refusalUsage() *converter.TokenUsage {
	return &converter.TokenUsage{PromptTokens: 466674, CacheCreationTokens: 466258, CacheCreation5mTokens: 466258}
}

func TestIsUnbilledRefusal(t *testing.T) {
	refused := func(category string) *RequestLogContext {
		logCtx := &RequestLogContext{}
		logCtx.stops().Observe("content_filter", "refusal", category)
		return logCtx
	}
	for _, tc := range []struct {
		name   string
		ctx    *RequestLogContext
		usage  *converter.TokenUsage
		unpaid bool
	}{
		{"cyber before output", refused("cyber"), refusalUsage(), true},
		{"general_harms before output", refused("general_harms"), refusalUsage(), true},
		{"cryptanalysis before output", refused("cryptanalysis"), refusalUsage(), true},
		{"null category before output", refused(""), refusalUsage(), true},
		{"bio is billed", refused("bio"), refusalUsage(), false},
		{"reasoning_extraction is billed", refused("reasoning_extraction"), refusalUsage(), false},
		{"frontier_llm is billed", refused("frontier_llm"), refusalUsage(), false},
		{"mid-stream refusal is billed", refused("cyber"), &converter.TokenUsage{PromptTokens: 1000, CompletionTokens: 18}, false},
		{"refusal after thinking is billed", refused("cyber"), &converter.TokenUsage{PromptTokens: 1000, ReasoningTokens: 64}, false},
		{"normal answer", func() *RequestLogContext {
			c := &RequestLogContext{}
			c.stops().Observe("stop", "end_turn", "")
			return c
		}(), &converter.TokenUsage{PromptTokens: 1000}, false},
		{"nothing observed", &RequestLogContext{}, refusalUsage(), false},
		{"nil usage", refused("cyber"), nil, false},
		{"nil context", nil, refusalUsage(), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.unpaid, isUnbilledRefusal(tc.ctx, tc.usage))
		})
	}
}

func TestPriceUsage_UnbilledRefusalCostsNothing(t *testing.T) {
	p := &Proxy{}
	logCtx := testLogCtxWithFlatPrice()
	logCtx.TokenInfo = &litellmmodels.TokenInfo{
		CostMarginLayers: []litellmmodels.CostMarginLayer{
			{Providers: litellmmodels.CostMarginConfig{"global": {FixedAmount: 0.001}}},
		},
	}

	_, costs, err := p.priceUsage(logCtx, refusalUsage(), "success")
	require.NoError(t, err)
	assert.Greater(t, costs.TotalCost, 0.0, "without a refusal the same usage is billed")

	logCtx.stops().Observe("content_filter", "refusal", "cyber")
	_, costs, err = p.priceUsage(logCtx, refusalUsage(), "success")
	require.NoError(t, err)
	assert.Zero(t, costs.TotalCost, "no token cost and no fixed margin")

	cost, ok := p.clientCost(logCtx, refusalUsage())
	require.True(t, ok)
	assert.Zero(t, cost, "the usage.cost the client sees agrees with the spend log")
}

// anthropicPreOutputRefusal is what Anthropic streams for a classifier decline
// before any output, with the full prompt reported as a cache write.
const anthropicPreOutputRefusal = "event: message_start\n" +
	`data: {"type":"message_start","message":{"id":"msg_refused","type":"message","role":"assistant","model":"claude-sonnet-5","content":[],"stop_reason":null,"usage":{"input_tokens":416,"cache_creation_input_tokens":466258,"cache_read_input_tokens":0,"output_tokens":0}}}` + "\n\n" +
	"event: message_delta\n" +
	`data: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null,"stop_details":{"type":"refusal","category":"cyber","explanation":"This request was declined because it could enable cyber harm."}},"usage":{"input_tokens":416,"cache_creation_input_tokens":466258,"cache_read_input_tokens":0,"output_tokens":0}}` + "\n\n" +
	"event: message_stop\n" +
	`data: {"type":"message_stop"}` + "\n\n"

// The incident ran through two routers: the client's AIR (a proxy credential)
// in front of an AIR that called Anthropic. Both bill the request, and only the
// second sees Anthropic's stop_reason; the first sees the Chat stream the
// second sends. Neither may bill an unbilled refusal.
func TestPreOutputRefusalIsNotBilledOnEitherHop(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	// Hop 2: the AIR with the Anthropic credential.
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic}
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	direct := &RequestLogContext{RequestID: "hop2", StartTime: time.Now().UTC(), Request: request, Credential: cred, ModelID: "claude-sonnet-5", RealModelID: "claude-sonnet-5"}
	resp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(anthropicPreOutputRefusal)), Request: request}
	hop2 := httptest.NewRecorder()
	require.NoError(t, prx.handleAnthropicCompatibleStreaming(hop2, resp, cred, "claude-sonnet-5", "claude-sonnet-5", config.ProviderTypeAnthropic, "anthropic", direct))
	require.NotNil(t, direct.TokenUsage)
	assert.Equal(t, 466258, direct.TokenUsage.CacheCreationTokens, "the usage is kept in the row")
	assert.True(t, isUnbilledRefusal(direct, direct.TokenUsage), "hop 2 must not bill it")

	// Hop 1: the client's AIR, reading hop 2's Chat stream.
	proxied := &RequestLogContext{RequestID: "hop1", StartTime: time.Now().UTC(), Request: request, ModelID: "claude-sonnet-5"}
	hop1 := httptest.NewRecorder()
	usage, err := prx.writeProxyStreamingResponseWithTokens(hop1, &ProxyResponse{
		StatusCode:  http.StatusOK,
		Headers:     http.Header{"Content-Type": {"text/event-stream"}},
		StreamBody:  io.NopCloser(strings.NewReader(hop2.Body.String())),
		IsStreaming: true,
	}, request, &config.CredentialConfig{Name: "next-air", Type: config.ProviderTypeProxy}, "claude-sonnet-5", "claude-sonnet-5", proxied)
	require.NoError(t, err)
	require.NotNil(t, usage)
	assert.Equal(t, 466258, usage.CacheCreationTokens)
	assert.Zero(t, usage.CompletionTokens)
	info := proxied.stops().Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "cyber", info.StopCategory)
	assert.True(t, isUnbilledRefusal(proxied, usage), "hop 1 must not bill it either")
}
