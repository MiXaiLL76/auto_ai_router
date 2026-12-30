package moderation

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// testCascade builds a primary google_decisions backend (with its own OAuth
// server, like testModerator) plus one openai_compatible fallback backend,
// and returns the assembled chain and a counter for each backend's own HTTP
// handler calls.
func testCascade(t *testing.T, primary, fallback http.HandlerFunc) (m *Moderator, primaryCalls, fallbackCalls *atomic.Int32) {
	t.Helper()
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"access_token":"google-token","token_type":"Bearer","expires_in":3600}`))
	}))
	t.Cleanup(auth.Close)
	primaryCalls = &atomic.Int32{}
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primaryCalls.Add(1)
		primary(w, r)
	}))
	t.Cleanup(api.Close)
	fallbackCalls = &atomic.Int32{}
	fb := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fallbackCalls.Add(1)
		fallback(w, r)
	}))
	t.Cleanup(fb.Close)

	key, err := rsa.GenerateKey(rand.Reader, 2048)
	require.NoError(t, err)
	private := pem.EncodeToMemory(&pem.Block{Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(key)})
	identity, err := json.Marshal(map[string]string{"type": "service_account", "private_key": string(private), "client_email": "moderation@test.iam.gserviceaccount.com", "token_uri": auth.URL})
	require.NoError(t, err)
	dir := t.TempDir()
	credentials := filepath.Join(dir, "account.json")
	require.NoError(t, os.WriteFile(credentials, identity, 0600))
	questions := filepath.Join(dir, "questions.json")
	require.NoError(t, os.WriteFile(questions, []byte(`{"sexual_content":{"type":"noul","instructions":"Does the request violate the policy?"}}`), 0600))

	cfg := config.ModerationConfig{
		Enabled: true, ProjectID: "moderation-test", Endpoint: api.URL,
		CredentialsFile: credentials, QuestionsFile: questions,
		Fallback: []config.ModerationBackendConfig{{
			Provider: config.ModerationChat, Endpoint: fb.URL, Model: "fallback-model",
			APIKey: "fallback-key", QuestionsFile: questions, ConfidenceThreshold: 90,
		}},
	}
	m, err = New(t.Context(), cfg)
	require.NoError(t, err)
	return m, primaryCalls, fallbackCalls
}

func unavailable(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusServiceUnavailable)
}

func chatAllow(w http.ResponseWriter, _ *http.Request) {
	_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop",
		"message": chatMessage{"assistant", `{"sexual_content":0.01}`}}}})
}

func chatBlock(w http.ResponseWriter, _ *http.Request) {
	_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop",
		"message": chatMessage{"assistant", `{"sexual_content":0.99}`}}}})
}

func TestFallbackUsedOnlyAfterClassifierError(t *testing.T) {
	m, primaryCalls, fallbackCalls := testCascade(t, unavailable, chatBlock)
	before := testutil.ToFloat64(monitoring.ModerationFallback.WithLabelValues(config.DefaultModerationModel, "fallback-model"))
	result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hello"}]}`)))
	require.Equal(t, "block", result.Outcome)
	require.True(t, result.Block)
	require.Equal(t, "fallback-model", result.Model)
	require.EqualValues(t, 1, primaryCalls.Load())
	require.EqualValues(t, 1, fallbackCalls.Load())
	require.Equal(t, before+1, testutil.ToFloat64(monitoring.ModerationFallback.WithLabelValues(config.DefaultModerationModel, "fallback-model")))
}

func TestFallbackNotUsedWhenPrimarySucceeds(t *testing.T) {
	for _, tc := range []struct {
		name  string
		block bool
	}{{"allow", false}, {"block", true}} {
		t.Run(tc.name, func(t *testing.T) {
			handler := chatAllow
			if tc.block {
				handler = chatBlock
			}
			m, primaryCalls, fallbackCalls := testCascade(t, func(w http.ResponseWriter, r *http.Request) {
				reply := `{"answers":{"sexual_content":{"type":"noul","noul":0.01}}}`
				if tc.block {
					reply = `{"answers":{"sexual_content":{"type":"noul","noul":0.99}}}`
				}
				_, _ = w.Write([]byte(reply))
			}, handler)
			result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hello"}]}`)))
			require.Equal(t, tc.block, result.Block)
			require.Equal(t, config.DefaultModerationModel, result.Model)
			require.EqualValues(t, 1, primaryCalls.Load())
			require.EqualValues(t, 0, fallbackCalls.Load())
		})
	}
}

func TestFallbackNotUsedOnNoInput(t *testing.T) {
	m, primaryCalls, fallbackCalls := testCascade(t, unavailable, chatBlock)
	result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":" "}]}`)))
	require.Equal(t, "no_input", result.Outcome)
	require.EqualValues(t, 0, primaryCalls.Load())
	require.EqualValues(t, 0, fallbackCalls.Load())
}

func TestFallbackReturnsLastErrorWhenEveryBackendFails(t *testing.T) {
	m, primaryCalls, fallbackCalls := testCascade(t, unavailable, unavailable)
	result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hello"}]}`)))
	require.Equal(t, "error", result.Outcome)
	require.Equal(t, "http", result.ErrorKind)
	require.Equal(t, "fallback-model", result.Model)
	require.EqualValues(t, 1, primaryCalls.Load())
	require.EqualValues(t, 1, fallbackCalls.Load())
}

func TestFallbackNotTriedAfterCallerCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	m, primaryCalls, fallbackCalls := testCascade(t, func(w http.ResponseWriter, _ *http.Request) {
		// Simulate the caller giving up (e.g. the client disconnected) while
		// the primary's own request is still in flight: its own timeout has
		// not fired, but the request context above it has.
		cancel()
		time.Sleep(50 * time.Millisecond)
	}, chatBlock)
	result := m.Check(ctx, "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hello"}]}`)))
	require.Equal(t, "error", result.Outcome)
	require.Equal(t, "canceled", result.ErrorKind)
	require.Equal(t, config.DefaultModerationModel, result.Model)
	require.EqualValues(t, 1, primaryCalls.Load())
	require.EqualValues(t, 0, fallbackCalls.Load(), "a canceled caller context cannot be fixed by trying another backend")
}

func TestModerationConfigFallbackValidation(t *testing.T) {
	valid := config.ModerationConfig{Enabled: true, ProjectID: "moderation-test", CredentialsFile: "account.json", QuestionsFile: "questions.json"}
	withFallback := valid
	withFallback.Fallback = []config.ModerationBackendConfig{{Provider: config.ModerationChat, Endpoint: "http://vllm:8000", Model: "guard", QuestionsFile: "questions.json"}}
	require.NoError(t, withFallback.Validate())
	require.Equal(t, "http://vllm:8000/v1/chat/completions", withFallback.Fallback[0].Endpoint)
	require.Equal(t, 3*time.Second, withFallback.Fallback[0].Timeout)

	invalid := valid
	invalid.Fallback = []config.ModerationBackendConfig{{Provider: "unknown"}}
	require.ErrorContains(t, invalid.Validate(), "moderation.fallback[0]")
}
