package proxy

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/require"
)

func TestModerationObservationPairsVerdictWithProviderReply(t *testing.T) {
	const answer = `{"id":"chatcmpl-observed","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"the provider answered"},"finish_reason":"stop"}]}`
	const refusal = `{"id":"chatcmpl-filtered","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"content_filter"}]}`
	const providerError = `{"error":{"code":"content_policy_violation","message":"Blocked by the provider's content policy"}}`
	const stream = "data: {\"id\":\"chatcmpl-sse\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"streamed answer\"}}]}\n\n" +
		"data: {\"id\":\"chatcmpl-sse\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
	for _, tc := range []struct {
		name, verdict, input, providerBody, wantModeration, wantProvider, wantBody string
		httpStatus                                                                 int
		providerDisconnect, captureText, streaming, compact, wouldBlock            bool
	}{
		{name: "would block but provider responds", verdict: moderationTestUnsafe, input: moderationTestMatch, providerBody: answer,
			httpStatus: 200, wantModeration: "would_block", wantProvider: "response", wouldBlock: true, wantBody: "the provider answered", captureText: true},
		{name: "safe but provider rejects", verdict: moderationTestSafe, input: moderationTestMatch, providerBody: providerError,
			httpStatus: 400, wantModeration: "allow", wantProvider: "content_policy_refusal"},
		{name: "safe but provider refuses with 200", verdict: moderationTestSafe, input: moderationTestMatch, providerBody: refusal,
			httpStatus: 200, wantModeration: "allow", wantProvider: "content_policy_refusal", wantBody: "content_filter"},
		{name: "moderation unavailable and provider rate limits", input: "ordinary request",
			httpStatus: 429, wantModeration: "error", wantProvider: "rate_limited"},
		{name: "safe and upstream disconnects without a response", verdict: moderationTestSafe, input: moderationTestMatch,
			httpStatus: 502, providerDisconnect: true, wantModeration: "allow", wantProvider: "error"},
		{name: "classifier error still pairs with provider answer", input: moderationTestMatch, providerBody: answer,
			httpStatus: 200, wantModeration: "error", wantProvider: "response", wantBody: routerResponseRedactedPlaceholder},
		{name: "stream passes with redacted content", verdict: moderationTestUnsafe, input: moderationTestMatch, providerBody: stream,
			httpStatus: 200, wantModeration: "would_block", wantProvider: "response", wouldBlock: true, streaming: true, wantBody: routerResponseRedactedPlaceholder},
		{name: "compact logs the original verdict and the final reply once", verdict: moderationTestUnsafe, input: moderationTestMatch, providerBody: answer,
			httpStatus: 200, wantModeration: "would_block", wantProvider: "response", wouldBlock: true, compact: true, wantBody: "response.compaction"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			guard := newModerationTestGuard(t, func(_ context.Context, text string) (string, int) {
				if tc.verdict == "" {
					return "", http.StatusServiceUnavailable
				}
				return tc.verdict, http.StatusOK
			})
			defer guard.Close()
			var upstreamCalls atomic.Int32
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				upstreamCalls.Add(1)
				if tc.providerDisconnect {
					conn, _, err := http.NewResponseController(w).Hijack()
					if err != nil {
						t.Error(err)
						return
					}
					_ = conn.Close()
					return
				}
				if tc.streaming {
					w.Header().Set("Content-Type", "text/event-stream")
				} else {
					w.Header().Set("Content-Type", "application/json")
				}
				w.WriteHeader(tc.httpStatus)
				_, _ = w.Write([]byte(tc.providerBody))
			}))
			defer upstream.Close()
			collector := &collectingRouterResponseManager{}
			builder := NewTestProxyBuilder().WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "key")
			manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{{Name: "gpt-4o-mini", Credential: "provider"}})
			manager.LoadModelsFromConfig(builder.config.Credentials)
			manager.SetCredentials(builder.config.Credentials)
			prx := builder.WithModelManager(manager).WithMaxProviderRetries(0).WithRouterResponseLog(collector, true).Build()
			withModerationTestClient(prx, true)
			var err error
			prx.moderation, err = newModerationTestClient(t, config.ModerationConfig{
				Enabled: true, Mode: config.ModerationObserve, Endpoint: guard.URL, Model: "gemini-decision-2",
				Timeout: time.Second, CaptureResponseText: tc.captureText,
			})
			require.NoError(t, err)

			path := "/v1/chat/completions"
			body := fmt.Sprintf(`{"model":"gpt-4o-mini","stream":%t,"messages":[{"role":"user","content":%q}]}`, tc.streaming, tc.input)
			if tc.compact {
				path, body = "/v1/responses/compact", fmt.Sprintf(`{"model":"gpt-4o-mini","input":%q}`, tc.input)
			}
			request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
			request.Header.Set("Authorization", "Bearer client-key")
			request.Header.Set("Content-Type", "application/json")
			recorder := httptest.NewRecorder()
			if tc.compact {
				prx.HandleCompactResponse(recorder, request)
			} else {
				prx.ProxyRequest(recorder, request)
			}
			require.Equal(t, tc.httpStatus, recorder.Code, recorder.Body.String())
			require.Positive(t, upstreamCalls.Load())
			events := collector.snapshot()
			require.Len(t, events, 1)
			event := events[0]
			require.NotEmpty(t, event.AirEventID)
			require.Equal(t, "test-org", event.OrganizationID)
			require.Equal(t, path, event.RequestPath)
			require.Equal(t, tc.wantModeration, event.Outcome)
			require.Equal(t, "observe", event.Mode)
			require.Equal(t, "gemini-decision-2", event.ModerationModel)
			require.NotNil(t, event.Threshold)
			require.Equal(t, 90.0, *event.Threshold)
			require.Len(t, event.QuestionsVersion, 64)
			if tc.wantModeration == "error" {
				require.Nil(t, event.Score)
				require.Empty(t, event.Scores)
				require.Equal(t, "http", event.ErrorKind)
				require.Equal(t, 503, event.ModerationHTTPStatus)
			} else {
				require.NotNil(t, event.Score)
				expected := 1.0
				if tc.wouldBlock {
					expected = 99.0
				}
				require.InDelta(t, expected, *event.Score, 0.001)
				require.InDelta(t, expected, event.Scores["sexual_content"], 0.001)
			}
			require.Equal(t, tc.wantProvider, event.ProviderOutcome)
			require.Equal(t, tc.wouldBlock, event.WouldBlock)
			require.Equal(t, tc.streaming, event.IsStreaming)
			require.Equal(t, tc.httpStatus, event.HTTPStatus)
			if tc.providerDisconnect {
				require.Zero(t, event.ProviderHTTPStatus)
			} else {
				require.Equal(t, tc.httpStatus, event.ProviderHTTPStatus)
			}
			if tc.wouldBlock {
				require.Empty(t, event.Safety)
				require.Equal(t, "sexual_content", event.Categories)
			}
			if tc.wantBody != "" {
				require.Contains(t, event.ResponseBody, tc.wantBody)
			}
			if !tc.captureText {
				require.NotContains(t, event.ResponseBody, "the provider answered")
				require.NotContains(t, event.ResponseBody, "streamed answer")
			}
		})
	}
}

func TestNativeWebSocketModerationObservation(t *testing.T) {
	guard := newModerationTestGuard(t, func(context.Context, string) (string, int) {
		return moderationTestUnsafe, http.StatusOK
	})
	defer guard.Close()
	mod, err := newModerationTestClient(t, config.ModerationConfig{
		Enabled: true, Mode: config.ModerationObserve, Endpoint: guard.URL, Model: "gemini-decision-2", Timeout: time.Second,
	})
	require.NoError(t, err)

	collector := &collectingRouterResponseManager{}
	ws := newNativeWSFixture(t, config.ProviderTypeOpenAI, "", func(p *Proxy) {
		p.moderation = mod
		p.routerResponsesEnabled = true
		p.routerResponseLog = collector
		p.LiteLLMDB.(*nativeWSTestDB).tokens["client-key"].OrganizationMetadata =
			map[string]any{moderationEnabledMetadataField: true}
	})
	wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":"секретный документ"}`)
	upstream := ws.upstream(t)
	wsEvent(t, upstream, "response.create")
	wsWrite(t, upstream, wsCreated("resp_observed"))
	wsEvent(t, ws.client, "response.created")
	wsWrite(t, upstream, wsCompleted("resp_observed"))
	wsEvent(t, ws.client, "response.completed")
	require.Eventually(t, func() bool {
		return len(collector.snapshot()) == 1
	}, time.Second, time.Millisecond)
	event := collector.snapshot()[0]
	require.NotNil(t, event.ModerationObservation)
	require.True(t, event.WouldBlock)
	require.Equal(t, "response", event.ProviderOutcome)
	require.Contains(t, event.ResponseBody, "resp_observed")
}

func TestModerationObservationMasksStreamingAndCompactText(t *testing.T) {
	stream := `data: {"type":"response.output_text.delta","delta":"private text"}

data: {"type":"content_block_delta","delta":{"partial_json":"private arguments"}}

data: {"type":"error","error":{"message":"private error","code":"example_error"}}

`
	captured, _ := captureModerationReply([]byte(stream), true, true, true)
	require.NotContains(t, captured, "private")
	require.Contains(t, captured, "response.output_text.delta")
	require.Contains(t, captured, "example_error")

	compact := `{"object":"response.compaction","output":[{"type":"compaction","encrypted_content":"private summary"}]}`
	captured, _ = captureModerationReply([]byte(compact), false, true, true)
	require.NotContains(t, captured, "private")
	require.Contains(t, captured, "response.compaction")
}
