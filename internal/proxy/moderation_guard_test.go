package proxy

import (
	"net/http"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/moderation"
	"github.com/stretchr/testify/require"
)

func TestQwenGuardProxy(t *testing.T) {
	server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"Safety: Unsafe\nCategories: Violent"}}]}`))
	}))
	defer server.Close()
	for _, tc := range []struct {
		mode          config.ModerationMode
		status, calls int
	}{
		{config.ModerationObserve, 200, 1}, {config.ModerationEnforce, 400, 0},
	} {
		m, err := moderation.New(t.Context(), config.ModerationConfig{Enabled: true, Mode: tc.mode, Provider: config.ModerationGuard, Model: "guard", Endpoint: server.URL})
		require.NoError(t, err)
		p, calls := selectionTestProxy(t, m, true, nil)
		reply := selectionTestRequest(p, "/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"test"}]}`)
		require.Equal(t, tc.status, reply.Code, reply.Body.String())
		require.EqualValues(t, tc.calls, calls.Load())
	}
}
