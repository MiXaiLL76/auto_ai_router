package proxy

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// Moderation being off leaves p.moderation nil, and the hook runs on every
// generation and compact request: reaching it must not panic.
func TestRejectModeratedRequestWithModerationDisabled(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	require.Nil(t, prx.moderation)

	for _, path := range []string{"/v1/chat/completions", "/v1/responses", "/v1/responses/compact", "/v1/messages"} {
		t.Run(path, func(t *testing.T) {
			request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{"model":"m","messages":[]}`))
			logCtx := testLogCtx(t)
			logCtx.TokenInfo = nil
			require.NotPanics(t, func() {
				blocked := prx.rejectModeratedRequest(httptest.NewRecorder(), request, logCtx, reqbody.Parse([]byte(`{"messages":[]}`)), "m")
				require.False(t, blocked)
			})
		})
	}
}
