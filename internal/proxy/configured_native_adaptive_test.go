package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConfiguredNativeAdaptiveProfile(t *testing.T) {
	type outboundRequest struct {
		host string
		path string
		body map[string]interface{}
	}
	requests := make(chan outboundRequest, 16)
	serveUpstream := func(status int) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			outbound := outboundRequest{host: r.Host, path: r.URL.Path}
			if err := json.NewDecoder(r.Body).Decode(&outbound.body); err != nil {
				http.Error(w, "invalid upstream JSON", http.StatusBadRequest)
				return
			}
			requests <- outbound
			if status != http.StatusOK {
				http.Error(w, "upstream unavailable", status)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"msg_test","type":"message","role":"assistant","model":"provider-model",`+
				`"content":[{"type":"thinking","thinking":"considering this","signature":"test-signature"},`+
				`{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}`)
		}
	}
	upstream := httptest.NewServer(serveUpstream(http.StatusOK))
	defer upstream.Close()
	unavailable := httptest.NewServer(serveUpstream(http.StatusBadGateway))
	defer unavailable.Close()
	reserve := httptest.NewServer(serveUpstream(http.StatusOK))
	defer reserve.Close()

	configPath := filepath.Join(t.TempDir(), "config.yaml")
	configYAML := `
server:
  master_key: test-master
credentials:
  - name: provider
    type: anthropic
    api_key: test-upstream
    base_url: "` + upstream.URL + `"
    priority: 2
    rpm: 100
  - name: unavailable
    type: anthropic
    api_key: test-upstream
    base_url: "` + unavailable.URL + `"
    priority: 1
    rpm: 100
  - name: reserve
    type: anthropic
    api_key: test-upstream
    base_url: "` + reserve.URL + `"
    priority: 3
    rpm: 100
models:
  - name: configured-model
    model: provider-model
    credential: provider
    rpm: 100
    reasoning_profile: native_adaptive
  - name: mapped-model
    model: provider-model
    credential: unavailable
    rpm: 100
    reasoning_profile: native_adaptive
  - name: mapped-model
    model: provider-model
    credential: provider
    rpm: 100
    reasoning_profile: native_adaptive
    reasoning_effort_map: {custom: high, high: low}
    passthrough_messages: false
  - name: mapped-passthrough
    model: provider-model
    credential: provider
    rpm: 100
    reasoning_profile: native_adaptive
    reasoning_effort_map: {high: low}
    passthrough_messages: true
  - name: ordinary-model
    model: provider-model
    credential: provider
    rpm: 100
  - name: minimax-m4
    model: MiniMax-M4
    credential: unavailable
    rpm: 100
    reasoning_profile: native_adaptive
  - name: minimax-m4
    model: MiniMax-M4
    credential: provider
    rpm: 100
    reasoning_profile: native_adaptive
  - name: mixed-model
    model: provider-model
    credential: unavailable
    rpm: 100
    reasoning_profile: native_adaptive
  - name: mixed-model
    model: provider-model
    credential: provider
    rpm: 100
  - name: mixed-retry-model
    model: provider-model
    credential: unavailable
    rpm: 100
  - name: mixed-retry-model
    model: provider-model
    credential: provider
    rpm: 100
    reasoning_profile: native_adaptive
  - name: mixed-retry-model
    model: provider-model
    credential: reserve
    rpm: 100
`
	require.NoError(t, os.WriteFile(configPath, []byte(configYAML), 0600))
	cfg, err := config.Load(configPath)
	require.NoError(t, err)

	manager := models.New(testhelpers.NewTestLogger(), 50, cfg.Models)
	manager.LoadModelsFromConfig(cfg.Credentials)
	builder := NewTestProxyBuilder().WithCredentials(cfg.Credentials...).WithMasterKey(cfg.Server.MasterKey).WithMaxProviderRetries(2).
		WithSessionSticky(time.Minute)
	builder.config.ModelManager = manager
	prx := builder.Build()
	send := func(path, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+cfg.Server.MasterKey)
		req.Header.Set("Content-Type", "application/json")
		result := httptest.NewRecorder()
		prx.ProxyRequest(result, req)
		return result
	}

	tests := []struct {
		name       string
		path       string
		body       string
		wantEffort string
		wantError  string
	}{
		{
			name: "Chat uses the compatible route's map once", path: "/v1/chat/completions", wantEffort: "high",
			body: `{"model":"mapped-model","max_tokens":4096,"reasoning_effort":"custom","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Responses use the route's map", path: "/v1/responses", wantEffort: "high",
			body: `{"model":"mapped-model","max_output_tokens":4096,"reasoning":{"effort":"custom"},"input":"hi"}`,
		},
		{
			name: "Messages use the route's map", path: "/v1/messages", wantEffort: "high",
			body: `{"model":"mapped-model","max_tokens":4096,"output_config":{"effort":"custom"},"messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Messages passthrough uses the route's map", path: "/v1/messages", wantEffort: "low",
			body: `{"model":"mapped-passthrough","max_tokens":4096,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "unmapped effort is still rejected", path: "/v1/chat/completions", wantError: "reasoning_effort",
			body: `{"model":"mapped-model","max_tokens":4096,"reasoning_effort":"unknown","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Messages xhigh", path: "/v1/messages", wantEffort: "xhigh",
			body: `{"model":"configured-model","max_tokens":4096,"thinking":{"type":"adaptive"},"output_config":{"effort":"xhigh"},"service_tier":"auto","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Chat max", path: "/v1/chat/completions", wantEffort: "max",
			body: `{"model":"configured-model","max_tokens":4096,"reasoning_effort":"max","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Chat minimal", path: "/v1/chat/completions", wantEffort: "low",
			body: `{"model":"configured-model","max_tokens":4096,"reasoning_effort":"minimal","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Responses minimal", path: "/v1/responses", wantEffort: "low",
			body: `{"model":"configured-model","max_output_tokens":4096,"reasoning":{"effort":"minimal"},"input":"hi"}`,
		},
		{
			name: "Responses default effort", path: "/v1/responses",
			body: `{"model":"configured-model","max_output_tokens":4096,"input":"hi"}`,
		},
		{
			name: "Messages disabled", path: "/v1/messages", wantError: "thinking.type",
			body: `{"model":"configured-model","max_tokens":4096,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Messages enabled with budget", path: "/v1/messages", wantError: "thinking.type",
			body: `{"model":"configured-model","max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Chat none", path: "/v1/chat/completions", wantError: "reasoning_effort",
			body: `{"model":"configured-model","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Responses none", path: "/v1/responses", wantError: "reasoning.effort",
			body: `{"model":"configured-model","reasoning":{"effort":"none"},"input":"hi"}`,
		},
		{
			name: "Chat priority tier", path: "/v1/chat/completions", wantError: "service_tier",
			body: `{"model":"configured-model","service_tier":"priority","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "Messages flex tier in extra_body", path: "/v1/messages", wantError: "service_tier",
			body: `{"model":"configured-model","max_tokens":4096,"extra_body":{"service_tier":"flex"},"messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "unconfigured alias can turn off thinking", path: "/v1/chat/completions",
			body: `{"model":"ordinary-model","max_tokens":4096,"reasoning_effort":"none","service_tier":"priority","messages":[{"role":"user","content":"hi"}]}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			unavailableRPM := prx.rateLimiter.GetCurrentRPM("unavailable")
			result := send(tt.path, tt.body)
			assert.Equal(t, unavailableRPM, prx.rateLimiter.GetCurrentRPM("unavailable"))
			if tt.wantError != "" {
				require.Equal(t, http.StatusBadRequest, result.Code, result.Body.String())
				assert.Contains(t, result.Body.String(), `"param":"`+tt.wantError+`"`)
				assert.Empty(t, requests, "a rejected request must not reach the upstream")
				return
			}

			require.Equal(t, http.StatusOK, result.Code, result.Body.String())
			require.Len(t, requests, 1)
			outbound := <-requests
			assert.Equal(t, "/v1/messages", outbound.path)
			assert.Equal(t, "provider-model", outbound.body["model"])
			assert.Equal(t, float64(4096), outbound.body["max_tokens"])
			assert.NotContains(t, outbound.body, "service_tier")
			if tt.wantEffort == "" {
				assert.NotContains(t, outbound.body, "thinking")
				assert.NotContains(t, outbound.body, "output_config")
				return
			}
			assert.Equal(t, map[string]interface{}{"type": "adaptive"}, outbound.body["thinking"])
			assert.Equal(t, map[string]interface{}{"effort": tt.wantEffort}, outbound.body["output_config"])
		})
	}

	t.Run("Chat replays signed thinking", func(t *testing.T) {
		first := send("/v1/chat/completions", `{"model":"configured-model","max_tokens":4096,"reasoning_effort":"low","messages":[{"role":"user","content":"hi"}]}`)
		require.Equal(t, http.StatusOK, first.Code, first.Body.String())
		require.Len(t, requests, 1)
		<-requests

		var response struct {
			Choices []struct {
				Message json.RawMessage `json:"message"`
			} `json:"choices"`
		}
		require.NoError(t, json.Unmarshal(first.Body.Bytes(), &response))
		require.Len(t, response.Choices, 1)
		require.Contains(t, string(response.Choices[0].Message), `"signature":"test-signature"`)

		second := send("/v1/chat/completions",
			`{"model":"configured-model","max_tokens":4096,"reasoning_effort":"low","messages":[{"role":"user","content":"hi"},`+
				string(response.Choices[0].Message)+`,{"role":"user","content":"continue"}]}`)
		require.Equal(t, http.StatusOK, second.Code, second.Body.String())
		require.Len(t, requests, 1)
		outbound := <-requests
		messages, ok := outbound.body["messages"].([]interface{})
		require.True(t, ok)
		require.Len(t, messages, 3)
		assistant, ok := messages[1].(map[string]interface{})
		require.True(t, ok)
		require.Equal(t, "assistant", assistant["role"])
		assert.Contains(t, assistant["content"], map[string]interface{}{
			"type": "thinking", "thinking": "considering this", "signature": "test-signature",
		})
	})

	t.Run("MiniMax-M4 retries with adaptive effort", func(t *testing.T) {
		result := send("/v1/messages", `{"model":"minimax-m4","max_tokens":4096,"thinking":{"type":"adaptive"},"output_config":{"effort":"xhigh"},"messages":[{"role":"user","content":"hi"}]}`)
		require.Equal(t, http.StatusOK, result.Code, result.Body.String())
		require.Len(t, requests, 2)
		for _, url := range []string{unavailable.URL, upstream.URL} {
			outbound := <-requests
			assert.Equal(t, strings.TrimPrefix(url, "http://"), outbound.host)
			assert.Equal(t, "/v1/messages", outbound.path)
			assert.Equal(t, "MiniMax-M4", outbound.body["model"])
			assert.Equal(t, map[string]interface{}{"type": "adaptive"}, outbound.body["thinking"])
			assert.Equal(t, map[string]interface{}{"effort": "xhigh"}, outbound.body["output_config"])
		}
	})

	t.Run("Chat reselects profile on retry", func(t *testing.T) {
		result := send("/v1/chat/completions", `{"model":"mixed-model","max_tokens":4096,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}`)
		require.Equal(t, http.StatusOK, result.Code, result.Body.String())
		require.Len(t, requests, 2)

		primary := <-requests
		assert.Equal(t, strings.TrimPrefix(unavailable.URL, "http://"), primary.host)
		assert.Equal(t, map[string]interface{}{"type": "adaptive"}, primary.body["thinking"])
		assert.Equal(t, map[string]interface{}{"effort": "high"}, primary.body["output_config"])

		reserve := <-requests
		assert.Equal(t, strings.TrimPrefix(upstream.URL, "http://"), reserve.host)
		thinking, ok := reserve.body["thinking"].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "enabled", thinking["type"])
		assert.NotEmpty(t, thinking["budget_tokens"])
		assert.NotContains(t, reserve.body, "output_config")
	})

	t.Run("overlapping routes validate against the chosen profile", func(t *testing.T) {
		for _, input := range []struct{ field, value string }{
			{"reasoning_effort", "none"},
			{"service_tier", "priority"},
		} {
			for _, route := range []struct {
				name, model string
				wantHosts   []string
			}{
				{"skip primary", "mixed-model", []string{upstream.URL}},
				{"skip reserve after upstream 502", "mixed-retry-model", []string{unavailable.URL, reserve.URL}},
				{"reject when every route needs adaptive thinking", "minimax-m4", nil},
			} {
				t.Run(input.field+"/"+route.name, func(t *testing.T) {
					body := fmt.Sprintf(`{"model":%q,"max_tokens":4096,%q:%q,"messages":[{"role":"user","content":"hi"}]}`,
						route.model, input.field, input.value)
					result := send("/v1/chat/completions", body)

					var hosts []string
					for len(requests) > 0 {
						hosts = append(hosts, "http://"+(<-requests).host)
					}
					assert.Equal(t, route.wantHosts, hosts, "upstream attempts")
					if len(route.wantHosts) == 0 {
						require.Equal(t, http.StatusBadRequest, result.Code, result.Body.String())
						assert.Contains(t, result.Body.String(), `"param":"`+input.field+`"`)
						return
					}
					assert.Equal(t, http.StatusOK, result.Code, result.Body.String())
				})
			}
		}
	})

	t.Run("keeps the sticky binding while its route is incompatible", func(t *testing.T) {
		const session = "profile-session"
		prx.sessionStore.Set(session, "mixed-model", "unavailable")
		result := send("/v1/chat/completions", `{"model":"mixed-model","session_id":"profile-session","max_tokens":4096,"reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]}`)
		require.Equal(t, http.StatusOK, result.Code, result.Body.String())
		require.Len(t, requests, 1)
		assert.Equal(t, strings.TrimPrefix(upstream.URL, "http://"), (<-requests).host)
		bound, exists := prx.sessionStore.Get(session, "mixed-model")
		require.True(t, exists)
		assert.Equal(t, "unavailable", bound)
	})

	t.Run("unknown profile fails config loading", func(t *testing.T) {
		configPath := filepath.Join(t.TempDir(), "config.yaml")
		require.NoError(t, os.WriteFile(configPath, []byte(strings.Replace(configYAML, "native_adaptive", "unknown", 1)), 0600))
		_, err := config.Load(configPath)
		require.ErrorContains(t, err, "reasoning_profile")
	})
}
