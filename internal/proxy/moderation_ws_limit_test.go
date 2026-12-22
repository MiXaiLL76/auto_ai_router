package proxy

import (
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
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
