package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOutgoingServiceTierMatchesStructDecoding(t *testing.T) {
	for _, body := range realEscapes(
		`{"payload":[1e999,{"service_tier":"nested"}],"service%u005ftier":"flex"}`,
		`{"service_tier":"flex","SERVICE_TIER":"priority","service_tier":null}`,
		`{"service_tier":false,"service_tier":"flex"}`,
		`{"metadata":{"service_tier":"nested"}}`,
		`{"service_tier":"flex"} trailing`,
	) {
		var decoded struct {
			ServiceTier string `json:"service_tier"`
		}
		parsed := reqbody.Parse([]byte(body))
		wantOK := json.Unmarshal(parsed.Bytes(), &decoded) == nil
		tier, ok := outgoingServiceTier(parsed)
		require.Equal(t, wantOK, ok, body)
		if ok {
			assert.Equal(t, decoded.ServiceTier, tier, body)
		}
	}
}

func TestProxyRequestDeploymentServiceTier(t *testing.T) {
	const (
		chatPath           = "/v1/chat/completions"
		responsesPath      = "/v1/responses"
		messagesPath       = "/v1/messages"
		chatPayload        = `"messages":[{"role":"user","content":"test"}],"service_tier":"flex","extra_body":{"service_tier":"default"}`
		responsesPayload   = `"input":"test","service_tier":"flex","extra_body":{"service_tier":"default"}`
		messagesPayload    = chatPayload + `,"max_tokens":32`
		chatStreamResponse = "data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"fallback-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":null}]}\n\n" +
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"fallback-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"fallback-model\",\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}\n\n" +
			"data: [DONE]\n\n"
		chatResponse      = `{"id":"chatcmpl_1","object":"chat.completion","created":1,"model":"fallback-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
		responsesResponse = `{"id":"resp_1","object":"response","status":"completed","model":"fallback-model","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`
	)

	tests := []struct {
		name, model, clientPath, clientPayload, upstreamPath string
		forcedStream, upstreamStream                         bool
	}{
		{"chat", "priority-model", chatPath, chatPayload, chatPath, false, false},
		{"streaming chat", "priority-model", chatPath, chatPayload + `,"stream":true`, chatPath, false, true},
		{"forced streaming chat", "priority-model", chatPath, chatPayload, chatPath, true, true},
		{"responses converted to chat", "priority-model", responsesPath, responsesPayload, chatPath, false, false},
		{"native responses", "priority-model", responsesPath, responsesPayload, responsesPath, false, false},
		{"messages converted to chat", "priority-model", messagesPath, messagesPayload, chatPath, false, false},
		{"messages forced streaming", "priority-model", messagesPath, messagesPayload, chatPath, true, true},
		{"messages on standard model", "standard-model", messagesPath, messagesPayload, chatPath, false, false},
		{"another model on same credential", "standard-model", chatPath, chatPayload, chatPath, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			type upstreamRequest struct {
				path string
				body map[string]json.RawMessage
			}
			requests := make(chan upstreamRequest, 2)
			upstream := func(status int, contentType, response string) *httptest.Server {
				return newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					var body map[string]json.RawMessage
					if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&body)) {
						w.WriteHeader(http.StatusBadRequest)
						return
					}
					requests <- upstreamRequest{r.URL.Path, body}
					w.Header().Set("Content-Type", contentType)
					w.WriteHeader(status)
					_, _ = io.WriteString(w, response)
				}))
			}
			primary := upstream(http.StatusTooManyRequests, "application/json", `{"error":{"message":"rate limited","type":"rate_limit_error"}}`)
			defer primary.Close()
			response := chatResponse
			contentType := "application/json"
			if tt.upstreamStream {
				response = chatStreamResponse
				contentType = "text/event-stream"
			}
			passthroughResponses := tt.upstreamPath == responsesPath
			if passthroughResponses {
				response = responsesResponse
			}
			fallback := upstream(http.StatusOK, contentType, response)
			defer fallback.Close()

			builder := NewTestProxyBuilder().WithCredentials(
				config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key", RPM: 100},
				config.CredentialConfig{Name: "fallback", Type: config.ProviderTypeOpenAI, BaseURL: fallback.URL, APIKey: "fallback-key", RPM: 100, Priority: 1},
			).WithMaxProviderRetries(1).WithForceStreamForTTFT(tt.forcedStream)
			primaryModel := config.ModelRPMConfig{
				Name: tt.model, Credential: "primary",
				Model:                "accounts/fireworks/models/deepseek-v4p1-flash-1017",
				PassthroughResponses: &passthroughResponses,
			}
			if tt.model == "priority-model" {
				primaryModel.ServiceTier = "priority"
			}
			deployments := []config.ModelRPMConfig{
				primaryModel,
				{Name: tt.model, Credential: "fallback", Model: "fallback-model", PassthroughResponses: &passthroughResponses},
			}
			if tt.model != "priority-model" {
				priorityModel := primaryModel
				priorityModel.Name = "priority-model"
				priorityModel.ServiceTier = "priority"
				deployments = append(deployments, priorityModel)
			}
			builder.config.ModelManager = models.New(builder.config.Logger, 50, deployments)
			builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
			prx := builder.Build()
			ctx, clientSpans := recordClientSpans(t)
			req := httptest.NewRequest(http.MethodPost, tt.clientPath, strings.NewReader(`{"model":"`+tt.model+`",`+tt.clientPayload+`}`)).WithContext(ctx)
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, req)

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			if tt.clientPath == messagesPath {
				assert.Contains(t, w.Body.String(), `"type":"message"`)
			}
			require.Len(t, requests, 2)
			attempts := clientSpans()
			require.Len(t, attempts, 2)
			if tt.model == "priority-model" {
				assert.Equal(t, "priority", attempts[0]["aar.request.service_tier"])
			} else {
				assert.NotContains(t, attempts[0], "aar.request.service_tier")
			}
			assert.NotContains(t, attempts[1], "aar.request.service_tier", "the fallback must not inherit the previous attempt's tier")
			first, second := <-requests, <-requests
			assert.Equal(t, tt.upstreamPath, first.path)
			assert.Equal(t, tt.upstreamPath, second.path)
			assert.JSONEq(t, `"accounts/fireworks/models/deepseek-v4p1-flash-1017"`, string(first.body["model"]))
			assert.JSONEq(t, `"fallback-model"`, string(second.body["model"]))
			if tt.model == "priority-model" {
				assert.Equal(t, `"priority"`, string(first.body["service_tier"]))
			} else {
				assert.NotContains(t, first.body, "service_tier")
			}
			assert.NotContains(t, second.body, "service_tier")
			for _, attempt := range []upstreamRequest{first, second} {
				assert.Equal(t, tt.upstreamStream, string(attempt.body["stream"]) == "true")
				if extra := attempt.body["extra_body"]; extra != nil {
					var extraBody map[string]json.RawMessage
					require.NoError(t, json.Unmarshal(extra, &extraBody))
					assert.NotContains(t, extraBody, "service_tier")
				}
			}
		})
	}
}

func TestPrepareDeploymentServiceTierCompatibility(t *testing.T) {
	for _, tt := range []struct {
		name, realModel, path string
		passthrough           bool
	}{
		{"minimax after mapping", "MiniMaxAI/MiniMax-M3.1-Flash", "/v1/chat/completions", false},
		{"messages passthrough", "upstream-model", "/v1/messages", true},
		{"unsupported endpoint", "upstream-model", "/v1/embeddings", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cred := config.CredentialConfig{Name: "primary", Type: config.ProviderTypeOpenAI, RPM: 100}
			builder := NewTestProxyBuilder().WithCredentials(cred)
			builder.config.ModelManager = models.New(builder.config.Logger, 50, []config.ModelRPMConfig{
				{Name: "alias", Model: tt.realModel, Credential: cred.Name, ServiceTier: "priority", PassthroughMessages: &tt.passthrough},
			})
			builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
			prx := builder.Build()
			body := []byte(`{"model":"alias","messages":[{"role":"user","content":"test"}],"max_tokens":32}`)
			r := httptest.NewRequest(http.MethodPost, tt.path, nil)
			_, err := prx.prepareRequestForCredential(r, reqbody.New(body), reqbody.New(body), "alias", "alias", tt.path, false, &cred, false, false, false, false, false)
			require.ErrorIs(t, err, errServiceTierConfiguration)
			assert.False(t, isClientRequestFault(err), "an operator setting must not be blamed on client input")
			r = httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(string(body)))
			r.Header.Set("Authorization", "Bearer master-key")
			r.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, r)
			require.Equal(t, http.StatusInternalServerError, w.Code, w.Body.String())
			assert.Contains(t, w.Body.String(), "Invalid route configuration")
		})
	}
}

func TestDeploymentServiceTierBilling(t *testing.T) {
	const realModel = "accounts/fireworks/models/deepseek-v4p1-flash-1017"
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		assert.Equal(t, realModel, body["model"])
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"chatcmpl-1","object":"chat.completion","model":"`+realModel+`","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	}))
	defer upstream.Close()
	builder := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "provider-key", RPM: 100,
	})
	builder.config.ModelManager = models.New(builder.config.Logger, 50, []config.ModelRPMConfig{
		{Name: "priority-model", Model: realModel, Credential: "primary", ServiceTier: "priority"},
		{Name: "standard-model", Model: realModel, Credential: "primary"},
	})
	builder.config.ModelManager.LoadModelsFromConfig(builder.config.Credentials)
	prx := builder.Build()
	prx.priceRegistry = models.NewModelPriceRegistry()
	prx.priceRegistry.Update(map[string]*models.ModelPrice{
		realModel:        {InputCostPerToken: 1e-8, OutputCostPerToken: 2e-8},
		"priority-model": {InputCostPerToken: 2e-6, OutputCostPerToken: 4e-6},
		"standard-model": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6},
	})
	events := &stubKafkaManager{enabled: true}
	prx.kafkaLog = events
	for _, tt := range []struct {
		model string
		cost  float64
	}{{"priority-model", 40e-6}, {"standard-model", 20e-6}} {
		r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"`+tt.model+`","messages":[{"role":"user","content":"test"}]}`))
		r.Header.Set("Authorization", "Bearer master-key")
		r.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, r)
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		require.NotEmpty(t, events.events)
		assert.InDelta(t, tt.cost, events.events[len(events.events)-1].TotalCost, 1e-12, tt.model)
	}
}

func TestDeploymentServiceTierVLLMDefaults(t *testing.T) {
	for _, configured := range []string{"priority", ""} {
		t.Run("configured="+configured, func(t *testing.T) {
			cred := config.CredentialConfig{Name: "vllm", Type: config.ProviderTypeVLLM}
			builder := NewTestProxyBuilder().WithCredentials(cred)
			manager := models.New(builder.config.Logger, 50, []config.ModelRPMConfig{
				{Name: "alias", Credential: cred.Name, ServiceTier: configured},
			})
			manager.UpdateDBModels([]config.ModelRPMConfig{
				{Name: "alias", Credential: cred.Name, DefaultParams: map[string]any{"service_tier": "default", "temperature": 0.3}},
			}, nil, []config.CredentialConfig{cred})
			builder.config.ModelManager = manager
			prx := builder.Build()
			body := []byte(`{"model":"alias","messages":[{"role":"user","content":"test"}]}`)
			r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
			prepared, err := prx.prepareRequestForCredential(r, reqbody.New(body), reqbody.New(body), "alias", "alias", r.URL.Path, false, &cred, false, false, false, false, false)
			require.NoError(t, err)
			var outgoing map[string]any
			require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &outgoing))
			want := configured
			if want == "" {
				want = "default"
			}
			assert.Equal(t, want, outgoing["service_tier"])
			assert.Equal(t, 0.3, outgoing["temperature"], "other DB defaults still apply")
		})
	}
}
