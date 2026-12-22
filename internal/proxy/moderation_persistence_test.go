package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

func TestModerationPersistenceInBothModes(t *testing.T) {
	for _, mode := range []config.ModerationMode{config.ModerationObserve, config.ModerationEnforce} {
		for _, scenario := range []string{"allow", "block", "http", "invalid", "auth", "timeout", "attachment_block", "attachment_error"} {
			t.Run(string(mode)+"/"+scenario, func(t *testing.T) {
				api := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch scenario {
					case "http":
						w.WriteHeader(503)
						return
					case "attachment_error":
						w.WriteHeader(400)
						return
					case "invalid":
						_, _ = w.Write([]byte(`{"answers":{}}`))
						return
					case "timeout":
						select {
						case <-r.Context().Done():
						case <-time.After(300 * time.Millisecond):
						}
						return
					}
					score := 0.0
					if scenario == "block" || scenario == "attachment_block" {
						score = 0.99
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"answers": map[string]any{"sexual_content": map[string]any{"type": "noul", "noul": score}}})
				}))
				t.Cleanup(api.Close)
				cfg := config.ModerationConfig{Enabled: true, Mode: mode, Endpoint: api.URL, Timeout: time.Second, CaptureResponseText: true}
				if scenario == "timeout" {
					cfg.Timeout = 100 * time.Millisecond
				}
				var tokenStatus []int
				if scenario == "auth" {
					tokenStatus = []int{401}
				}
				m, err := newModerationTestClient(t, cfg, tokenStatus...)
				require.NoError(t, err)
				attachment := scenario == "attachment_block" || scenario == "attachment_error"
				p, provider := selectionTestProxy(t, m, !attachment, attachment)
				collector := &collectingRouterResponseManager{}
				p.routerResponseLog = collector
				p.routerResponsesEnabled = true
				kind := map[string]string{"http": "http", "invalid": "response", "auth": "auth", "timeout": "timeout", "attachment_error": "http"}[scenario]
				before := testutil.ToFloat64(monitoring.ModerationErrors.WithLabelValues(string(mode), kind))
				body := `{"model":"test-model","messages":[{"role":"user","content":"check"}]}`
				if attachment {
					body = `{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"check"},{"type":"file","file":{"filename":"a.zip","file_url":"https://example.invalid/a.zip"}}]}]}`
				}
				reply := selectionTestRequest(p, "/v1/chat/completions", body)
				events := collector.snapshot()
				require.Len(t, events, 1)
				event := events[0]
				require.NotEmpty(t, event.AirEventID)
				require.NotEmpty(t, event.RequestID)
				require.Equal(t, "test-org", event.OrganizationID)
				require.Equal(t, string(mode), event.Mode)
				require.Equal(t, "gemini-decision-2", event.ModerationModel)
				require.Len(t, event.QuestionsVersion, 64)
				require.Equal(t, 90.0, *event.Threshold)
				if kind != "" {
					require.Equal(t, "error", event.Outcome)
					require.Equal(t, kind, event.ErrorKind)
					require.Nil(t, event.Score)
					require.Empty(t, event.Scores)
					require.NotEmpty(t, event.ErrorMessage)
					require.Equal(t, before+1, testutil.ToFloat64(monitoring.ModerationErrors.WithLabelValues(string(mode), kind)))
				} else {
					require.NotNil(t, event.Score)
					if scenario == "block" || scenario == "attachment_block" {
						require.Equal(t, 99.0, *event.Score)
						require.True(t, event.WouldBlock)
						// The published outcome says what happened: observe mode
						// forwarded the request, so it is a would-block.
						wantOutcome := "block"
						if mode == config.ModerationObserve {
							wantOutcome = "would_block"
						}
						require.Equal(t, wantOutcome, event.Outcome)
					} else {
						require.Zero(t, *event.Score)
					}
				}
				if (scenario == "block" || scenario == "attachment_block") && mode == config.ModerationEnforce {
					require.Equal(t, 400, reply.Code)
					require.Zero(t, provider.Load())
					require.Equal(t, "not_called", event.ProviderOutcome)
					require.Zero(t, event.ProviderHTTPStatus)
				} else {
					require.Equal(t, 200, reply.Code, reply.Body.String())
					require.EqualValues(t, 1, provider.Load())
					require.Equal(t, "response", event.ProviderOutcome)
					require.Equal(t, 200, event.ProviderHTTPStatus)
					require.Contains(t, event.ResponseBody, "provider reply")
				}
			})
		}
	}
}

func TestEnforceCompactPersistsOneObservation(t *testing.T) {
	api := newModerationTestGuard(t, func(context.Context, string) (string, int) { return moderationTestSafe, 200 })
	t.Cleanup(api.Close)
	m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Mode: config.ModerationEnforce, Endpoint: api.URL})
	require.NoError(t, err)
	p, provider := selectionTestProxy(t, m, true, false)
	collector := &collectingRouterResponseManager{}
	p.routerResponseLog = collector
	p.routerResponsesEnabled = true
	reply := selectionTestRequest(p, "/v1/responses/compact", `{"model":"test-model","input":"check"}`)
	require.Equal(t, 200, reply.Code, reply.Body.String())
	require.EqualValues(t, 1, provider.Load())
	events := collector.snapshot()
	require.Len(t, events, 1)
	require.NotNil(t, events[0].Score)
	require.Equal(t, "/v1/responses/compact", events[0].RequestPath)
	require.Equal(t, "enforce", events[0].Mode)
}

func TestNativeWebSocketEnforcePersistsBlockedDecision(t *testing.T) {
	api := newModerationTestGuard(t, func(context.Context, string) (string, int) { return moderationTestUnsafe, 200 })
	t.Cleanup(api.Close)
	m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Mode: config.ModerationEnforce, Endpoint: api.URL})
	require.NoError(t, err)
	collector := &collectingRouterResponseManager{}
	ws := newNativeWSFixture(t, config.ProviderTypeOpenAI, "", func(p *Proxy) {
		p.moderation = m
		p.routerResponsesEnabled = true
		p.routerResponseLog = collector
		p.LiteLLMDB.(*nativeWSTestDB).tokens["client-key"].OrganizationMetadata = map[string]any{moderationEnabledMetadataField: true}
	})
	wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":"check"}`)
	event := wsEvent(t, ws.client, "error")
	require.Contains(t, string(event["error"]), "content_policy_violation")
	require.Eventually(t, func() bool { return len(collector.snapshot()) == 1 }, time.Second, time.Millisecond)
	saved := collector.snapshot()[0]
	require.Equal(t, "not_called", saved.ProviderOutcome)
	require.Equal(t, "enforce", saved.Mode)
	require.Equal(t, 99.0, *saved.Score)
}

func TestCompactModerationErrorSharesEventIDWithLog(t *testing.T) {
	api := newModerationTestGuard(t, func(context.Context, string) (string, int) { return "", 503 })
	t.Cleanup(api.Close)
	m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Mode: config.ModerationEnforce, Endpoint: api.URL})
	require.NoError(t, err)
	p, _ := selectionTestProxy(t, m, true, false)
	collector := &collectingRouterResponseManager{}
	p.routerResponseLog = collector
	p.routerResponsesEnabled = true
	var logs bytes.Buffer
	p.logger = slog.New(slog.NewJSONHandler(&logs, nil))
	req := httptest.NewRequest(http.MethodPost, "/v1/responses/compact", strings.NewReader(`{"model":"test-model","input":"check"}`))
	req = req.WithContext(requestid.WithID(req.Context(), requestid.New()))
	req.Header.Set("Authorization", "Bearer client-key")
	req.Header.Set("Content-Type", "application/json")
	reply := httptest.NewRecorder()
	p.HandleCompactResponse(reply, req)
	require.Equal(t, 200, reply.Code, reply.Body.String())
	events := collector.snapshot()
	require.Len(t, events, 1)
	var failure map[string]any
	for _, line := range strings.Split(logs.String(), "\n") {
		var entry map[string]any
		if json.Unmarshal([]byte(line), &entry) == nil && entry["moderation_error_kind"] == "http" {
			failure = entry
		}
	}
	require.NotNil(t, failure, logs.String())
	require.Equal(t, events[0].AirEventID, failure["air_event_id"])
	require.Equal(t, requestid.FromContext(req.Context()), failure["request_id"])
	require.Equal(t, "reply", events[0].RequestID, "preserve the existing provider-response identity")
	require.Nil(t, events[0].Score)
}
