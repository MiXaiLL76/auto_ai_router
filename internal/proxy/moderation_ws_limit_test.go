package proxy

import (
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

// A moderator configured for one organization, on one path, in observe mode must
// not narrow anybody else's native WebSocket turns: the history limit is a
// moderation limit, not a transport one.
func TestModerationHistoryLimitAppliesOnlyToModeratedRequests(t *testing.T) {
	big := strings.Repeat("a", nativeWSModerationHistoryLimit+1024)
	for _, tc := range []struct {
		name        string
		enabled     bool
		mode        config.ModerationMode
		paths       []string
		orgFlag     any
		attachments bool
		wantError   bool
	}{
		{name: "moderation off", enabled: false, orgFlag: true},
		{name: "observe mode", enabled: true, mode: config.ModerationObserve, orgFlag: true},
		{name: "path not covered", enabled: true, mode: config.ModerationEnforce, paths: []string{"/v1/messages"}, orgFlag: true},
		{name: "organization not opted in", enabled: true, mode: config.ModerationEnforce, orgFlag: nil},
		{name: "attachments only with plain text", enabled: true, mode: config.ModerationEnforce, attachments: true},
		{name: "enforced and covered", enabled: true, mode: config.ModerationEnforce, orgFlag: true, wantError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := newModerationTestClient(t, config.ModerationConfig{
				Enabled: tc.enabled, Mode: tc.mode, Paths: tc.paths, Endpoint: "http://127.0.0.1:1",
			})
			require.NoError(t, err)
			ws := newNativeWSFixture(t, config.ProviderTypeOpenAI, "", func(p *Proxy) {
				p.moderation = m
				p.LiteLLMDB.(*nativeWSTestDB).tokens["client-key"].OrganizationMetadata = map[string]any{moderationEnabledMetadataField: tc.orgFlag, moderationAttachmentsEnabledMetadataField: tc.attachments}
			})
			wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":"`+big+`"}`)
			if tc.wantError {
				event := wsEvent(t, ws.client, "error")
				require.Contains(t, string(event["error"]), "content_policy_violation")
				require.Contains(t, string(event["error"]), "too large to moderate")
				return
			}
			select {
			case <-ws.accepted:
			case <-time.After(2 * time.Second):
				event := wsEvent(t, ws.client, "error")
				t.Fatalf("turn was refused: %s", event["error"])
			}
		})
	}
}

func TestModerationOversizedTurnAudit(t *testing.T) {
	for _, tc := range []struct {
		mode    config.ModerationMode
		outcome string
		block   bool
	}{
		{config.ModerationObserve, "error", false}, {config.ModerationEnforce, "block", true},
	} {
		t.Run(string(tc.mode), func(t *testing.T) {
			var calls atomic.Int32
			api := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { calls.Add(1); w.WriteHeader(http.StatusBadRequest) }))
			defer api.Close()
			m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Mode: tc.mode, Endpoint: api.URL})
			require.NoError(t, err)
			collector := &collectingRouterResponseManager{}
			ws := newNativeWSFixture(t, config.ProviderTypeOpenAI, "", func(p *Proxy) {
				p.moderation = m
				p.routerResponseLog = collector
				p.routerResponsesEnabled = true
				p.LiteLLMDB.(*nativeWSTestDB).tokens["client-key"].OrganizationMetadata = map[string]any{moderationEnabledMetadataField: true}
			})
			counter := monitoring.ModerationDecisions.WithLabelValues(string(tc.mode), tc.outcome)
			before := testutil.ToFloat64(counter)
			wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":"`+strings.Repeat("a", nativeWSModerationHistoryLimit+1024)+`"}`)
			if tc.block {
				event := wsEvent(t, ws.client, "error")
				require.Contains(t, string(event["error"]), "too large to moderate")
				require.Empty(t, ws.accepted)
			} else {
				upstream := ws.upstream(t)
				wsEvent(t, upstream, "response.create")
				wsWrite(t, upstream, wsCreated("resp_big"))
				wsEvent(t, ws.client, "response.created")
				wsWrite(t, upstream, wsCompleted("resp_big"))
				wsEvent(t, ws.client, "response.completed")
			}
			require.Eventually(t, func() bool { return len(collector.snapshot()) > 0 }, 2*time.Second, 10*time.Millisecond)
			events := collector.snapshot()
			require.Len(t, events, 1)
			event := events[0]
			require.NotNil(t, event.ModerationObservation)
			require.Equal(t, tc.outcome, event.Outcome)
			require.Equal(t, tc.block, event.WouldBlock)
			require.Equal(t, "input_too_large", event.ErrorKind)
			require.Nil(t, event.Score)
			require.Zero(t, calls.Load())
			require.Equal(t, before+1, testutil.ToFloat64(counter))
		})
	}
}
