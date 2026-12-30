package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/converter/publicrefusal"
	litellmmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The incident shape: Anthropic declined before any output and reported the
// whole prompt as a cache write; Anthropic billed $0 for it.
func refusalUsage() *converter.TokenUsage {
	return &converter.TokenUsage{PromptTokens: 466674, CacheCreationTokens: 466258, CacheCreation5mTokens: 466258}
}

func TestIsUnbilledRefusal(t *testing.T) {
	refusedOn := func(credType config.ProviderType, category string) *RequestLogContext {
		logCtx := &RequestLogContext{Credential: &config.CredentialConfig{Name: "c", Type: credType}}
		logCtx.stops().Observe("content_filter", "refusal", category)
		return logCtx
	}
	refused := func(category string) *RequestLogContext { return refusedOn(config.ProviderTypeAnthropic, category) }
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
		{"unrecognized category relayed by another AIR is billed", refusedOn(config.ProviderTypeAIR, publicrefusal.UnrecognizedCategory), refusalUsage(), false},
		{"unknown future category is billed", refused("chem"), refusalUsage(), false},
		{"null category relayed by another AIR", refusedOn(config.ProviderTypeAIR, ""), refusalUsage(), true},
		{"cyber on a proxy credential", refusedOn(config.ProviderTypeProxy, "cyber"), refusalUsage(), true},
		{"cyber on Bedrock", refusedOn(config.ProviderTypeBedrock, "cyber"), refusalUsage(), true},
		{"cyber on Vertex", refusedOn(config.ProviderTypeVertexAI, "cyber"), refusalUsage(), true},
		{"OpenAI-compatible finish_reason refusal is billed", refusedOn(config.ProviderTypeOpenAI, ""), refusalUsage(), false},
		{"vLLM refusal is billed", refusedOn(config.ProviderTypeVLLM, ""), refusalUsage(), false},
		{"aggregator refusal is billed", refusedOn(config.ProviderTypeCometAPI, "cyber"), refusalUsage(), false},
		{"no credential", func() *RequestLogContext {
			c := &RequestLogContext{}
			c.stops().Observe("content_filter", "refusal", "cyber")
			return c
		}(), refusalUsage(), false},
		{"normal answer", func() *RequestLogContext {
			c := &RequestLogContext{Credential: &config.CredentialConfig{Type: config.ProviderTypeAnthropic}}
			c.stops().Observe("stop", "end_turn", "")
			return c
		}(), &converter.TokenUsage{PromptTokens: 1000}, false},
		{"nothing observed", &RequestLogContext{Credential: &config.CredentialConfig{Type: config.ProviderTypeAnthropic}}, refusalUsage(), false},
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
	logCtx.Credential = &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic}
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
	relay := &config.CredentialConfig{Name: "next-air", Type: config.ProviderTypeAIR}
	proxied := &RequestLogContext{RequestID: "hop1", StartTime: time.Now().UTC(), Request: request, Credential: relay, ModelID: "claude-sonnet-5"}
	hop1 := httptest.NewRecorder()
	usage, err := prx.writeProxyStreamingResponseWithTokens(hop1, &ProxyResponse{
		StatusCode:  http.StatusOK,
		Headers:     http.Header{"Content-Type": {"text/event-stream"}},
		StreamBody:  io.NopCloser(strings.NewReader(hop2.Body.String())),
		IsStreaming: true,
	}, request, relay, "claude-sonnet-5", "claude-sonnet-5", proxied)
	require.NoError(t, err)
	require.NotNil(t, usage)
	assert.Equal(t, 466258, usage.CacheCreationTokens)
	assert.Zero(t, usage.CompletionTokens)
	info := proxied.stops().Snapshot()
	assert.Equal(t, "refusal", info.ProviderStopReason)
	assert.Equal(t, "cyber", info.StopCategory)
	assert.True(t, isUnbilledRefusal(proxied, usage), "hop 1 must not bill it either")
}

// An unpublished category crosses the Chat adapter as publicrefusal's
// Unrecognized text, never as the null-category text, so the hop that bills
// the client bills it.
func TestUnrecognizedRefusalCategoryIsBilledOnTheRelayHop(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	stream := strings.Replace(anthropicPreOutputRefusal, `"category":"cyber"`, `"category":"chem"`, 1)
	cred := &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic}
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	direct := &RequestLogContext{RequestID: "hop2", StartTime: time.Now().UTC(), Request: request, Credential: cred, ModelID: "claude-sonnet-5", RealModelID: "claude-sonnet-5"}
	hop2 := httptest.NewRecorder()
	require.NoError(t, prx.handleAnthropicCompatibleStreaming(hop2, &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(stream)), Request: request}, cred, "claude-sonnet-5", "claude-sonnet-5", config.ProviderTypeAnthropic, "anthropic", direct))
	assert.False(t, isUnbilledRefusal(direct, direct.TokenUsage))
	assert.NotContains(t, hop2.Body.String(), "chem", "the provider's category is never forwarded")

	relay := &config.CredentialConfig{Name: "next-air", Type: config.ProviderTypeAIR}
	proxied := &RequestLogContext{RequestID: "hop1", StartTime: time.Now().UTC(), Request: request, Credential: relay, ModelID: "claude-sonnet-5"}
	usage, err := prx.writeProxyStreamingResponseWithTokens(httptest.NewRecorder(), &ProxyResponse{
		StatusCode: http.StatusOK, Headers: http.Header{"Content-Type": {"text/event-stream"}},
		StreamBody: io.NopCloser(strings.NewReader(hop2.Body.String())), IsStreaming: true,
	}, request, relay, "claude-sonnet-5", "claude-sonnet-5", proxied)
	require.NoError(t, err)
	assert.Equal(t, publicrefusal.UnrecognizedCategory, proxied.stops().Snapshot().StopCategory)
	assert.False(t, isUnbilledRefusal(proxied, usage), "an unrecognized category must not pass for a null one")
}

// A buffered answer from a fallback AIR is read for its stop reason too.
func TestPreOutputRefusalIsNotBilledOnBufferedFallback(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	relay := &config.CredentialConfig{Name: "next-air", Type: config.ProviderTypeAIR}
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	logCtx := &RequestLogContext{RequestID: "fallback", StartTime: time.Now().UTC(), Request: request, ModelID: "claude-sonnet-5"}
	body := `{"choices":[{"index":0,"message":{"role":"assistant","content":null,"refusal":"` + publicrefusal.Message("cyber") +
		`"},"finish_reason":"content_filter"}],"usage":{"prompt_tokens":17,"completion_tokens":0,"total_tokens":17}}`
	prx.writeFallbackResponse(httptest.NewRecorder(), request, &ProxyResponse{
		StatusCode: http.StatusOK, Headers: http.Header{"Content-Type": {"application/json"}}, Body: []byte(body),
	}, relay, "claude-sonnet-5", "primary", logCtx, time.Now())
	require.NotNil(t, logCtx.TokenUsage)
	assert.Equal(t, 17, logCtx.TokenUsage.PromptTokens)
	assert.True(t, isUnbilledRefusal(logCtx, logCtx.TokenUsage))
}

// A finish_reason "refusal" of an OpenAI-compatible upstream is not a Claude
// refusal, whether it is reached directly or through another AIR.
func TestForeignFinishReasonRefusalIsBilled(t *testing.T) {
	const usage = `"usage":{"prompt_tokens":17,"completion_tokens":0,"total_tokens":17}`
	for _, credType := range []config.ProviderType{config.ProviderTypeProxy, config.ProviderTypeAIR} {
		for _, tc := range []struct{ name, contentType, request, response string }{
			{"buffered", "application/json", `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`,
				`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"refusal"}],` + usage + `}`},
			{"stream", "text/event-stream", `{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}`,
				`data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"refusal"}],` + usage + "}\n\ndata: [DONE]\n\n"},
		} {
			t.Run(string(credType)+" "+tc.name, func(t *testing.T) {
				upstream := costInBodyUpstream(t, tc.contentType, tc.response)
				prx, db := costInBodyProxy(credType, upstream.URL, false)
				w := httptest.NewRecorder()
				prx.ProxyRequest(w, costInBodyRequest("/v1/chat/completions", tc.request))
				require.Equal(t, http.StatusOK, w.Code, w.Body.String())
				require.Len(t, db.loggedEntries, 1)
				assert.Positive(t, db.loggedEntries[0].Spend)
				assert.NotContains(t, db.loggedEntries[0].Metadata, "unbilled_reason")
			})
		}
	}
}

// Two routers and a buffered Chat answer, the second router in LiteLLM mode:
// it moves the refusal text to provider_specific_fields, and the first one
// must still see which refusal it was.
func TestBufferedRefusalThroughLiteLLMModeAIR(t *testing.T) {
	for _, tc := range []struct {
		category string
		billed   bool
	}{{"cyber", false}, {"bio", true}} {
		t.Run(tc.category, func(t *testing.T) {
			anthropic := costInBodyUpstream(t, "application/json",
				`{"id":"msg_refused","type":"message","role":"assistant","model":"test-model","content":[],"stop_reason":"refusal",`+
					`"stop_details":{"type":"refusal","category":"`+tc.category+`","explanation":"declined"},`+
					`"usage":{"input_tokens":416,"cache_creation_input_tokens":466258,"cache_read_input_tokens":0,"output_tokens":0}}`)
			second, secondDB := costInBodyProxy(config.ProviderTypeAnthropic, anthropic.URL, false)
			second.responseCompat = compatlitellm.New()
			secondAnswer := httptest.NewRecorder()
			const request = `{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`
			relayed := costInBodyRequest("/v1/chat/completions", request)
			relayed.Header.Set(HeaderAIRProxyClient, "1")
			second.ProxyRequest(secondAnswer, relayed)
			require.Equal(t, http.StatusOK, secondAnswer.Code, secondAnswer.Body.String())
			require.Contains(t, secondAnswer.Body.String(), "provider_specific_fields")

			relay := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set(HeaderAIRRefusalBeforeOutput, secondAnswer.Header().Get(HeaderAIRRefusalBeforeOutput))
				_, _ = w.Write(secondAnswer.Body.Bytes())
			}))
			t.Cleanup(relay.Close)
			first, firstDB := costInBodyProxy(config.ProviderTypeAIR, relay.URL, false)
			w := httptest.NewRecorder()
			first.ProxyRequest(w, costInBodyRequest("/v1/chat/completions", request))
			require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())

			require.Len(t, secondDB.loggedEntries, 1)
			require.Len(t, firstDB.loggedEntries, 1)
			assert.Equal(t, tc.billed, secondDB.loggedEntries[0].Spend > 0, "the AIR that calls Anthropic")
			assert.Equal(t, tc.billed, firstDB.loggedEntries[0].Spend > 0, "the AIR in front of it")
		})
	}
}

// The spend row says why a request has no output and no cost.
func TestBuildMetadata_StopInfo(t *testing.T) {
	read := func(raw string) map[string]any {
		var m map[string]any
		require.NoError(t, json.Unmarshal([]byte(raw), &m))
		return m
	}
	m := read(buildMetadata("h", nil, "", 200, refusalUsage(), "", nil, "claude-sonnet-5", 0, 0, "", "",
		spendStopInfo{reason: "refusal", category: "cyber", unbilledRefusal: true}))
	assert.Equal(t, "refusal", m["stop_reason"])
	assert.Equal(t, "cyber", m["stop_category"])
	assert.Equal(t, "refusal_before_output", m["unbilled_reason"])

	m = read(buildMetadata("h", nil, "", 200, refusalUsage(), "", nil, "claude-sonnet-5", 0, 0, "", "",
		spendStopInfo{reason: "end_turn"}))
	assert.Equal(t, "end_turn", m["stop_reason"])
	assert.NotContains(t, m, "stop_category")
	assert.NotContains(t, m, "unbilled_reason")

	m = read(buildMetadata("h", nil, "", 200, refusalUsage(), "", nil, "claude-sonnet-5", 0, 0, "", ""))
	assert.NotContains(t, m, "stop_reason")
}
