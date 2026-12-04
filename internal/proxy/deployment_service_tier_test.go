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
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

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
			req := httptest.NewRequest(http.MethodPost, tt.clientPath, strings.NewReader(`{"model":"`+tt.model+`",`+tt.clientPayload+`}`))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, req)

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			if tt.clientPath == messagesPath {
				assert.Contains(t, w.Body.String(), `"type":"message"`)
			}
			require.Len(t, requests, 2)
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
