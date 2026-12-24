package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMessagesReasoningFromCatalog(t *testing.T) {
	profile := &config.MessagesReasoning{
		AdaptiveEffort: config.MessagesAdaptiveProviderDefault,
		AllowDisabled:  new(false),
		BudgetTiers:    []config.MessagesBudgetTier{{MinTokens: 0, Effort: "low"}, {MinTokens: 4096, Effort: "high"}},
	}
	highProfile := &config.MessagesReasoning{AdaptiveEffort: "high"}
	minimalProfile := &config.MessagesReasoning{AdaptiveEffort: "minimal"}
	tests := []struct {
		name             string
		model            string
		provider         config.ProviderType
		wantThinking     bool
		thinking         string
		output           string
		profile          *config.MessagesReasoning
		effortMap        map[string]string
		stream           bool
		wantEffort       string
		wantOutputConfig map[string]any
		wantBeta         string
		noPassthrough    bool
		rejected         bool
	}{
		{name: "client effort wins over provider default then goes through effort map", thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"xhigh"}`, profile: profile, effortMap: map[string]string{"xhigh": "high"}, wantEffort: "high"},
		{name: "client effort wins over route effort", thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"low"}`, profile: &config.MessagesReasoning{AdaptiveEffort: "high"}, wantEffort: "low"},
		{name: "no thinking keeps provider default", profile: &config.MessagesReasoning{AdaptiveEffort: "high"}},
		{name: "Claude keeps native thinking conversion", model: "claude-sonnet-4-5", thinking: `,"thinking":{"type":"enabled","budget_tokens":8192}`, profile: profile, wantThinking: true},
		{name: "Claude aggregator uses adaptive route effort", model: "anthropic/claude-sonnet-4-6", thinking: `,"thinking":{"type":"adaptive"}`, profile: highProfile, wantThinking: true, wantEffort: "high"},
		{name: "Claude Chat keeps catalog minimal for the effort map", model: "anthropic/claude-sonnet-4-6", thinking: `,"thinking":{"type":"adaptive"}`, profile: minimalProfile, effortMap: map[string]string{"minimal": "high"}, wantThinking: true, wantEffort: "high"},
		{name: "MiniMax Chat keeps catalog minimal for the effort map", model: "MiniMax-M4", thinking: `,"thinking":{"type":"adaptive"}`, profile: minimalProfile, effortMap: map[string]string{"minimal": "high"}, wantEffort: "high"},
		{name: "Native Anthropic normalizes catalog minimal without the Chat map", model: "claude-sonnet-4-6", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"adaptive"}`, profile: minimalProfile, effortMap: map[string]string{"minimal": "high"}, wantThinking: true, wantOutputConfig: map[string]any{"effort": "low"}},
		{name: "Claude aggregator client effort wins and goes through effort map", model: "claude-sonnet-4-6", thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"medium"}`, profile: highProfile, effortMap: map[string]string{"medium": "low"}, wantThinking: true, wantEffort: "low"},
		{name: "Claude aggregator provider default omits effort", model: "claude-sonnet-4-6", thinking: `,"thinking":{"type":"adaptive"}`, profile: profile, wantThinking: true},
		{name: "Claude aggregator without thinking keeps defaults", model: "claude-sonnet-4-6", profile: highProfile},
		{name: "MiniMax Chat uses adaptive route effort", model: "MiniMax-M4", thinking: `,"thinking":{"type":"adaptive"}`, profile: highProfile, wantEffort: "high"},
		{name: "MiniMax Chat legacy client effort wins", model: "MiniMax-M4", thinking: `,"thinking":{"type":"adaptive","effort":"low"}`, profile: highProfile, wantEffort: "low"},
		{name: "MiniMax passthrough uses adaptive route effort", model: "MiniMax-M4", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"adaptive"}`, profile: highProfile, wantThinking: true, wantOutputConfig: map[string]any{"effort": "high"}},
		{name: "Claude passthrough adds effort to output config", model: "claude-sonnet-4-6", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}`, profile: highProfile, wantThinking: true, wantOutputConfig: map[string]any{"effort": "high", "format": map[string]any{"type": "json_schema", "schema": map[string]any{"type": "object"}}}, wantBeta: "effort-2025-11-24"},
		{name: "Claude passthrough client effort wins", model: "claude-sonnet-4-6", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"low"}`, profile: highProfile, wantThinking: true, wantOutputConfig: map[string]any{"effort": "low"}},
		{name: "Claude converted without passthrough keeps adaptive route effort", model: "claude-sonnet-4-6", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"adaptive"}`, profile: highProfile, wantThinking: true, wantOutputConfig: map[string]any{"effort": "high"}, noPassthrough: true},
		{name: "Claude passthrough provider default omits effort", model: "claude-sonnet-4-6", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"adaptive"}`, profile: profile, wantThinking: true},
		{name: "Claude passthrough without thinking keeps defaults", model: "claude-sonnet-4-6", provider: config.ProviderTypeAnthropic, profile: highProfile},
		{name: "Claude passthrough legacy model keeps existing budget conversion", model: "claude-sonnet-4-5", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"adaptive"}`, profile: highProfile, wantThinking: true},
		{name: "Anthropic passthrough keeps thinking", model: "claude-sonnet-4-5", provider: config.ProviderTypeAnthropic, thinking: `,"thinking":{"type":"enabled","budget_tokens":8192}`, profile: profile, wantThinking: true},
		{name: "AIR forwarding keeps thinking", provider: config.ProviderTypeAIR, thinking: `,"thinking":{"type":"adaptive"}`, profile: &config.MessagesReasoning{AdaptiveEffort: "high"}, wantThinking: true},
		{name: "adaptive streaming", thinking: `,"thinking":{"type":"adaptive"}`, profile: profile, stream: true},
		{name: "adaptive explicit route effort", thinking: `,"thinking":{"type":"adaptive"}`, profile: &config.MessagesReasoning{AdaptiveEffort: "high"}, wantEffort: "high"},
		{name: "512 tokens", thinking: `,"thinking":{"type":"enabled","budget_tokens":512}`, profile: profile, wantEffort: "low"},
		{name: "2048 tokens", thinking: `,"thinking":{"type":"enabled","budget_tokens":2048}`, profile: profile, wantEffort: "low"},
		{name: "below threshold", thinking: `,"thinking":{"type":"enabled","budget_tokens":4095}`, profile: profile, wantEffort: "low"},
		{name: "at threshold", thinking: `,"thinking":{"type":"enabled","budget_tokens":4096}`, profile: profile, wantEffort: "high"},
		{name: "8000 tokens streaming", thinking: `,"thinking":{"type":"enabled","budget_tokens":8000}`, profile: profile, stream: true, wantEffort: "high"},
		{name: "effort map follows conversion", thinking: `,"thinking":{"type":"enabled","budget_tokens":4096}`, profile: profile, effortMap: map[string]string{"high": "max"}, wantEffort: "max"},
		{name: "disabled", thinking: `,"thinking":{"type":"disabled"}`, profile: profile, rejected: true},
		{name: "disabled streaming", thinking: `,"thinking":{"type":"disabled"}`, profile: profile, stream: true, rejected: true},
		{name: "unset adaptive keeps default", thinking: `,"thinking":{"type":"adaptive"}`, wantEffort: "medium"},
		{name: "unset tiers keep budget conversion", thinking: `,"thinking":{"type":"enabled","budget_tokens":2048}`, profile: &config.MessagesReasoning{AllowDisabled: new(false)}, wantEffort: "medium"},
		{name: "unset disabled keeps prior behavior", thinking: `,"thinking":{"type":"disabled"}`},
		{name: "non-reasoning model gets no client effort", model: "ministral-8b-2512", thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"high"}`},
		{name: "non-reasoning model gets no default effort", model: "gpt-4.1-mini", thinking: `,"thinking":{"type":"adaptive"}`},
		{name: "non-reasoning model gets no budget effort", model: "gpt-4o", thinking: `,"thinking":{"type":"enabled","budget_tokens":8192}`},
		{name: "non-reasoning model with thinking off", model: "ministral-8b-2512", thinking: `,"thinking":{"type":"disabled"}`},
		{name: "non-reasoning model follows the route's effort map", model: "gpt-4o", thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"high"}`, effortMap: map[string]string{"high": "low"}, wantEffort: "low"},
		{name: "non-reasoning model follows the route's profile", model: "gpt-4o", thinking: `,"thinking":{"type":"adaptive"}`, profile: highProfile, wantEffort: "high"},
		{name: "vLLM keeps client effort whatever the model is called", model: "ministral-8b-2512", provider: config.ProviderTypeVLLM, thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"high"}`, wantEffort: "high"},
		{name: "reasoning model of the same provider keeps client effort", model: "mistral-large-4-0", thinking: `,"thinking":{"type":"adaptive"}`, output: `,"output_config":{"effort":"high"}`, wantEffort: "high"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			model := test.model
			if model == "" {
				model = "provider-model"
			}
			provider := test.provider
			if provider == "" {
				provider = config.ProviderTypeOpenAI
			}
			messagesWire := provider == config.ProviderTypeAnthropic || provider == config.ProviderTypeAIR
			upstreamBodies := make(chan map[string]any, 4)
			upstreamBetas := make(chan string, 4)
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if messagesWire {
					assert.Equal(t, "/v1/messages", r.URL.Path)
				} else {
					assert.Equal(t, "/v1/chat/completions", r.URL.Path)
				}
				var body map[string]any
				if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&body)) {
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				upstreamBodies <- body
				upstreamBetas <- r.Header.Get("anthropic-beta")
				if test.stream {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, `data: {"id":"chat_1","object":"chat.completion.chunk","model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]}`+"\n\n"+
						`data: {"id":"chat_1","object":"chat.completion.chunk","model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
					return
				}
				w.Header().Set("Content-Type", "application/json")
				if messagesWire {
					_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":3}}`)
					return
				}
				_, _ = io.WriteString(w, `{"id":"chat_1","model":"provider-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`)
			}))
			defer upstream.Close()

			baseURL := upstream.URL
			if !provider.IsProxyLike() {
				baseURL += "/v1"
			}
			mm := models.New(testhelpers.NewTestLogger(), 50, nil)
			builder := NewTestProxyBuilder().
				WithSingleCredential("provider-route", provider, baseURL, "upstream-key").
				WithMasterKey("master-key").WithModelManager(mm)
			row := config.ModelRPMConfig{
				Name: "catalog-model", Model: model, Credential: "provider-route",
				RPM: 100, TPM: -1, MessagesReasoning: test.profile,
			}
			if test.effortMap != nil {
				m, err := config.NewReasoningEffortMap(test.effortMap)
				require.NoError(t, err)
				row.ReasoningEffortMap = &m
			}
			if test.noPassthrough {
				row.PassthroughMessages = new(false)
			}
			mm.UpdateDBModels([]config.ModelRPMConfig{row}, builder.config.Credentials, builder.config.Credentials)
			prx := builder.Build()

			payload := fmt.Sprintf(`{"model":"catalog-model","max_tokens":9000,"messages":[{"role":"user","content":"hi"}],"stream":%t%s%s}`,
				test.stream, test.thinking, test.output)
			req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(payload))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			prx.ProxyRequest(rec, req)

			if test.rejected {
				require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
				assert.Contains(t, rec.Body.String(), "Reasoning is mandatory")
				assert.Contains(t, rec.Body.String(), "thinking.type")
				assert.Empty(t, upstreamBodies)
				return
			}
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Len(t, upstreamBodies, 1)
			body := <-upstreamBodies
			betaHeader := <-upstreamBetas
			if test.wantBeta != "" {
				assert.Contains(t, betaHeader, test.wantBeta)
			}
			if test.wantEffort == "" {
				assert.NotContains(t, body, "reasoning_effort")
			} else {
				assert.Equal(t, test.wantEffort, body["reasoning_effort"])
			}
			if test.wantOutputConfig != nil {
				assert.Equal(t, test.wantOutputConfig, body["output_config"])
			} else {
				assert.NotContains(t, body, "output_config")
			}
			if test.wantThinking {
				assert.Contains(t, body, "thinking")
			} else {
				assert.NotContains(t, body, "thinking")
			}
			if !provider.IsProxyLike() {
				assert.Equal(t, model, body["model"])
			}
			if test.stream {
				assert.Contains(t, rec.Body.String(), "event: message_stop")
			}
		})
	}
}

// Only the effort the Messages conversion would make up is left out: one the
// client itself asks for on Chat reaches the provider, which answers for it.
func TestChatKeepsClientEffortForNonReasoningModel(t *testing.T) {
	sent := make(chan map[string]any, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		sent <- body
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"chat_1","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`)
	}))
	defer upstream.Close()
	prx := NewTestProxyBuilder().
		WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "upstream-key").
		WithMasterKey("master-key").Build()
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, forcedStreamRequest("/v1/chat/completions",
		`{"model":"ministral-8b-2512","reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}`))

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Len(t, sent, 1)
	assert.Equal(t, "high", (<-sent)["reasoning_effort"])
}

func TestMessagesReasoningUsesReserveRouteProfileOnRetry(t *testing.T) {
	requests := make(chan map[string]any, 4)
	upstream := func(status int) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&body)) {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			requests <- body
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			if status != http.StatusOK {
				_, _ = io.WriteString(w, `{"error":{"message":"overloaded"}}`)
				return
			}
			_, _ = io.WriteString(w, `{"id":"chat_1","model":"provider-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`)
		}))
	}
	primary, reserve := upstream(http.StatusServiceUnavailable), upstream(http.StatusOK)
	defer primary.Close()
	defer reserve.Close()

	mm := models.New(testhelpers.NewTestLogger(), 50, nil)
	builder := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL + "/v1", APIKey: "primary-key", RPM: 100, Priority: 1},
		config.CredentialConfig{Name: "reserve", Type: config.ProviderTypeOpenAI, BaseURL: reserve.URL + "/v1", APIKey: "reserve-key", RPM: 100, Priority: 2},
	).WithMasterKey("master-key").WithModelManager(mm).WithMaxProviderRetries(1)
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "catalog-model", Model: "first-model", Credential: "primary", RPM: 100, TPM: -1,
			MessagesReasoning: &config.MessagesReasoning{AdaptiveEffort: config.MessagesAdaptiveProviderDefault}},
		{Name: "catalog-model", Model: "provider-model", Credential: "reserve", RPM: 100, TPM: -1,
			MessagesReasoning: &config.MessagesReasoning{AdaptiveEffort: "high"}},
	}, builder.config.Credentials, builder.config.Credentials)
	prx := builder.Build()
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
		`{"model":"catalog-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8000,"thinking":{"type":"adaptive"}}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Len(t, requests, 2)
	first, retried := <-requests, <-requests
	assert.Equal(t, "first-model", first["model"])
	assert.NotContains(t, first, "reasoning_effort")
	assert.Equal(t, "provider-model", retried["model"])
	assert.Equal(t, "high", retried["reasoning_effort"])
}

// A failed first route is retried on the next credential even when the first
// one answered with the thinking-disabled refusal: the refusal belongs to the
// route's profile, not to the request.
func TestMessagesReasoningRetriesAcrossDisabledRefusal(t *testing.T) {
	requests := make(chan map[string]any, 4)
	upstream := func(status int, body string) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var reqBody map[string]any
			if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&reqBody)) {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			requests <- reqBody
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = io.WriteString(w, body)
		}))
	}
	primary := upstream(http.StatusBadRequest, `{"error":{"code":1210,"message":"This model always engages in thinking and cannot be disabled; please use low, high, or max"}}`)
	reserve := upstream(http.StatusOK, `{"id":"chat_1","model":"provider-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`)
	defer primary.Close()
	defer reserve.Close()

	mm := models.New(testhelpers.NewTestLogger(), 50, nil)
	builder := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL + "/v1", APIKey: "k1", RPM: 100, Priority: 1},
		config.CredentialConfig{Name: "reserve", Type: config.ProviderTypeOpenAI, BaseURL: reserve.URL + "/v1", APIKey: "k2", RPM: 100, Priority: 2},
	).WithMasterKey("master-key").WithModelManager(mm).WithMaxProviderRetries(1)
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "catalog-model", Model: "first-model", Credential: "primary", RPM: 100, TPM: -1},
		{Name: "catalog-model", Model: "provider-model", Credential: "reserve", RPM: 100, TPM: -1},
	}, builder.config.Credentials, builder.config.Credentials)
	prx := builder.Build()
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
		`{"model":"catalog-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8000,"thinking":{"type":"disabled"}}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Len(t, requests, 2)
}

// Before selection: a route whose profile forbids disabled thinking is skipped
// for a thinking: disabled request so another route of the same model serves it.
func TestMessagesReasoningExcludesDisabledRefusingRoute(t *testing.T) {
	requests := make(chan string, 4)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		requests <- body["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"chat_1","model":"provider-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`)
	}))
	defer upstream.Close()

	mm := models.New(testhelpers.NewTestLogger(), 50, nil)
	builder := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL + "/v1", APIKey: "k1", RPM: 100, Priority: 1},
		config.CredentialConfig{Name: "reserve", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL + "/v1", APIKey: "k2", RPM: 100, Priority: 2},
	).WithMasterKey("master-key").WithModelManager(mm)
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "catalog-model", Model: "first-model", Credential: "primary", RPM: 100, TPM: -1,
			MessagesReasoning: &config.MessagesReasoning{AllowDisabled: new(false)}},
		{Name: "catalog-model", Model: "provider-model", Credential: "reserve", RPM: 100, TPM: -1},
	}, builder.config.Credentials, builder.config.Credentials)
	prx := builder.Build()
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
		`{"model":"catalog-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8000,"thinking":{"type":"disabled"}}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Len(t, requests, 1)
	assert.Equal(t, "provider-model", <-requests, "the route that forbids disabled thinking must be skipped")
}

// A denied credential must not turn an unrelated routing exclusion into the
// model's disabled-thinking refusal: with no reasoning policy on the route, a
// thinking: disabled request sees the same routing status as a plain one.
func TestMessagesReasoningDenylistDoesNotReportDisabledRefusal(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("denied provider was contacted")
	}))
	defer upstream.Close()

	mm := models.New(testhelpers.NewTestLogger(), 50, nil)
	builder := NewTestProxyBuilder().
		WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL+"/v1", "key").
		WithMasterKey("master-key").WithModelManager(mm)
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "catalog-model", Model: "provider-model", Credential: "provider", RPM: 100, TPM: -1},
	}, builder.config.Credentials, builder.config.Credentials)
	prx := builder.Build()

	var control int
	for _, thinking := range []string{"", `,"thinking":{"type":"disabled"}`} {
		req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
			`{"model":"catalog-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8000`+thinking+`}`))
		req.Header.Set("Authorization", "Bearer master-key")
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(HeaderAIRProxyClient, "1")
		req.Header.Set(HeaderAIRCredentialDenylist, `["provider"]`)
		rec := httptest.NewRecorder()
		prx.ProxyRequest(rec, req)
		if thinking == "" {
			control = rec.Code
		}
		assert.Equal(t, control, rec.Code)
		assert.NotContains(t, rec.Body.String(), "Reasoning is mandatory")
	}
}

// The disabled-thinking refusal is only for a request whose every permitted
// route forbids it; a denied credential leaves an empty pool, not a refusal.
func TestMessagesReasoningAdmissionIgnoresExcludedRoutes(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("upstream must not be contacted")
	}))
	defer upstream.Close()

	mm := models.New(testhelpers.NewTestLogger(), 50, nil)
	builder := NewTestProxyBuilder().
		WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL+"/v1", "key").
		WithMasterKey("master-key").WithModelManager(mm)
	mm.UpdateDBModels([]config.ModelRPMConfig{
		{Name: "catalog-model", Model: "provider-model", Credential: "provider", RPM: 100, TPM: -1,
			MessagesReasoning: &config.MessagesReasoning{AllowDisabled: new(false)}},
	}, builder.config.Credentials, builder.config.Credentials)
	prx := builder.Build()

	// Without the denylist the single permitting route forbids disabled thinking.
	req := httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
		`{"model":"catalog-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8000,"thinking":{"type":"disabled"}}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "Reasoning is mandatory")

	// With the route denied the pool is empty: the normal routing error, not the refusal.
	req = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(
		`{"model":"catalog-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8000,"thinking":{"type":"disabled"}}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(HeaderAIRProxyClient, "1")
	req.Header.Set(HeaderAIRCredentialDenylist, `["provider"]`)
	rec = httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.NotEqual(t, http.StatusBadRequest, rec.Code, rec.Body.String())
	assert.NotContains(t, rec.Body.String(), "Reasoning is mandatory")
}
