package moderation

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestModerationUsesConfiguredProxyURL(t *testing.T) {
	questions := filepath.Join(t.TempDir(), "questions.json")
	require.NoError(t, os.WriteFile(questions, []byte(`{"spam":{"instructions":"Is this spam?"}}`), 0600))
	var calls atomic.Int32
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		require.Equal(t, "classifier.invalid", r.URL.Host)
		require.Equal(t, "/v1/chat/completions", r.URL.Path)
		require.Equal(t, "Bearer test-key", r.Header.Get("Authorization"))
		allowReply(w)
	}))
	t.Cleanup(proxy.Close)

	cfg := config.ModerationConfig{
		Enabled: true, Provider: config.ModerationChat, Endpoint: "http://classifier.invalid/v1",
		Model: "my-instruct", APIKey: "test-key", QuestionsFile: questions,
		ConfidenceThreshold: 58, ProxyURL: proxy.URL,
	}
	require.NoError(t, cfg.Validate())
	m, err := New(t.Context(), cfg)
	require.NoError(t, err)
	result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hello"}]}`)))
	require.Equal(t, "allow", result.Outcome)
	require.EqualValues(t, 1, calls.Load())
}

func TestModerationFallbackUsesOwnProxyURL(t *testing.T) {
	questions := filepath.Join(t.TempDir(), "questions.json")
	require.NoError(t, os.WriteFile(questions, []byte(`{"spam":{"instructions":"Is this spam?"}}`), 0600))
	primary := httptest.NewServer(http.HandlerFunc(unavailable))
	t.Cleanup(primary.Close)
	var calls atomic.Int32
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		require.Equal(t, "fallback.invalid", r.URL.Host)
		allowReply(w)
	}))
	t.Cleanup(proxy.Close)

	cfg := config.ModerationConfig{
		Enabled: true, Provider: config.ModerationChat, Endpoint: primary.URL, Model: "primary",
		QuestionsFile: questions, ConfidenceThreshold: 58,
		Fallback: []config.ModerationBackendConfig{{
			Provider: config.ModerationChat, Endpoint: "http://fallback.invalid/v1", Model: "fallback",
			QuestionsFile: questions, ConfidenceThreshold: 58, ProxyURL: proxy.URL,
		}},
	}
	require.NoError(t, cfg.Validate())
	m, err := New(t.Context(), cfg)
	require.NoError(t, err)
	result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hello"}]}`)))
	require.Equal(t, "allow", result.Outcome)
	require.Equal(t, "fallback", result.Model)
	require.EqualValues(t, 1, calls.Load())
}
