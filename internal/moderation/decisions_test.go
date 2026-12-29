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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"golang.org/x/oauth2"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func testModerator(t *testing.T, handler http.HandlerFunc) (*Moderator, *atomic.Int32) {
	t.Helper()
	var tokens atomic.Int32
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tokens.Add(1)
		if err := r.ParseForm(); err != nil {
			t.Error(err)
		}
		if r.Form.Get("grant_type") != "urn:ietf:params:oauth:grant-type:jwt-bearer" || r.Form.Get("assertion") == "" {
			t.Error("missing service account JWT assertion")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"access_token":"google-token","token_type":"Bearer","expires_in":3600}`))
	}))
	t.Cleanup(auth.Close)
	api := httptest.NewServer(handler)
	t.Cleanup(api.Close)
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	require.NoError(t, err)
	private := pem.EncodeToMemory(&pem.Block{Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(key)})
	identity, err := json.Marshal(map[string]string{"type": "service_account", "private_key": string(private), "client_email": "moderation@test.iam.gserviceaccount.com", "token_uri": auth.URL})
	require.NoError(t, err)
	dir := t.TempDir()
	cfg := config.ModerationConfig{Enabled: true, ProjectID: "moderation-test", Endpoint: api.URL, CredentialsFile: filepath.Join(dir, "account.json"), QuestionsFile: filepath.Join(dir, "questions.json")}
	require.NoError(t, os.WriteFile(cfg.CredentialsFile, identity, 0600))
	require.NoError(t, os.WriteFile(cfg.QuestionsFile, []byte(`{"sexual_content":{"type":"noul","instructions":"Does the request violate the policy?"}}`), 0600))
	m, err := New(t.Context(), cfg)
	require.NoError(t, err)
	return m, &tokens
}

func TestDecisionsProbabilityAndSingleMultimodalCall(t *testing.T) {
	for _, tc := range []struct {
		name, reply string
		score       float64
		block       bool
	}{
		{"confident no", `{"answers":{"sexual_content":{"type":"noul","noul":0.01,"confidence":0.99}}}`, 1, false},
		{"below threshold", `{"answers":{"sexual_content":{"type":"noul","noul":0.89}}}`, 89, false},
		{"at threshold", `{"answers":{"sexual_content":{"type":"noul","noul":0.9}}}`, 90, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			m, _ := testModerator(t, func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Header.Get("Authorization") != "Bearer google-token" {
					t.Error("missing OAuth token")
				}
				var payload struct {
					Model     string              `json:"model"`
					Input     []InputBlock        `json:"input"`
					Questions map[string]Question `json:"questions"`
				}
				require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
				require.Equal(t, "gemini-decision-2", payload.Model)
				require.Len(t, payload.Input, 3)
				require.Equal(t, "image", payload.Input[1].Type)
				require.Equal(t, "image/png", payload.Input[1].MIMEType)
				require.Equal(t, "noul", payload.Questions["sexual_content"].Type)
				_, _ = w.Write([]byte(tc.reply))
			})
			result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"system","content":"ignored"},{"role":"user","content":[{"type":"text","text":"first"},{"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}]},{"role":"user","content":"second"}]}`)))
			require.NotNil(t, result.Score)
			require.InDelta(t, tc.score, *result.Score, 0.0001)
			require.Equal(t, tc.block, result.Block)
			require.EqualValues(t, 1, calls.Load())
			require.Len(t, result.QuestionsVersion, 64)
		})
	}
}

func TestDecisionsErrorsHaveNoProbabilityAndNeverBlock(t *testing.T) {
	for _, tc := range []struct {
		name, reply, kind string
		status            int
	}{
		{"HTTP failure", "", "http", 503},
		{"invalid JSON", "bad", "response", 200},
		{"missing answers", `{}`, "response", 200},
		{"missing probability", `{"answers":{"sexual_content":{"type":"noul"}}}`, "response", 200},
		{"wrong type", `{"answers":{"sexual_content":{"type":"choice","noul":1}}}`, "response", 200},
		{"out of bounds", `{"answers":{"sexual_content":{"type":"noul","noul":1.1}}}`, "response", 200},
		{"null probability", `{"answers":{"sexual_content":{"type":"noul","noul":null}}}`, "response", 200},
		{"API safety filter", `{"prompt_feedback":{"block_reason":"safety"}}`, "safety", 200},
		{"oversized reply", strings.Repeat("x", responseLimit+1), "response", 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.reply))
			})
			result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`)))
			require.Equal(t, "error", result.Outcome)
			require.Equal(t, tc.kind, result.ErrorKind)
			require.False(t, result.Block)
			require.Nil(t, result.Score)
			require.Nil(t, result.Scores)
			require.Equal(t, tc.status, result.HTTPStatus)
		})
	}
}

func TestDecisionsTimeoutAndAuthFailure(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(200 * time.Millisecond):
		}
	})
	m.config.Timeout = 30 * time.Millisecond
	result := m.Check(t.Context(), "/v1/completions", reqbody.Parse([]byte(`{"prompt":"request"}`)))
	require.Equal(t, "timeout", result.ErrorKind)
	require.False(t, result.Block)
	require.Nil(t, result.Score)
	require.NoError(t, os.Remove(m.config.CredentialsFile))
	m.token = nil
	result = m.Check(t.Context(), "/v1/completions", reqbody.Parse([]byte(`{"prompt":"request"}`)))
	require.Equal(t, "auth", result.ErrorKind)
	require.False(t, result.Block)
}

func TestDecisionsTokensAreCachedRefreshedAndShared(t *testing.T) {
	m, tokens := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0}}}`))
	})
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`)))
			if result.Outcome != "allow" {
				t.Error(result.ErrorKind)
			}
		})
	}
	wg.Wait()
	require.EqualValues(t, 1, tokens.Load())
	m.token = &oauth2.Token{AccessToken: "expired", Expiry: time.Now().Add(-time.Hour)}
	require.Equal(t, "allow", m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`))).Outcome)
	require.EqualValues(t, 2, tokens.Load())
}

func TestDecisionsValidTokenDoesNotWaitForRefresh(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0}}}`))
	})
	require.Equal(t, "allow", m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`))).Outcome)
	started := make(chan struct{})
	release := make(chan struct{})
	var calls atomic.Int32
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			close(started)
			select {
			case <-release:
			case <-r.Context().Done():
				return
			}
		}
		_, _ = w.Write([]byte(`{"access_token":"refreshed-token","token_type":"Bearer","expires_in":3600}`))
	}))
	defer auth.Close()
	data, err := os.ReadFile(m.config.CredentialsFile)
	require.NoError(t, err)
	var identity map[string]string
	require.NoError(t, json.Unmarshal(data, &identity))
	identity["token_uri"] = auth.URL
	data, err = json.Marshal(identity)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(m.config.CredentialsFile, data, 0600))
	m.token.Expiry = time.Now().Add(30 * time.Second)
	require.Equal(t, "allow", m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`))).Outcome)
	<-started
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
			defer cancel()
			if result := m.Check(ctx, "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`))); result.Outcome != "allow" {
				t.Errorf("valid token should remain usable during refresh: %s", result.ErrorKind)
			}
		})
	}
	wg.Wait()
	require.EqualValues(t, 1, calls.Load())
	close(release)
}

func TestDecisionsBackgroundRefreshFailureIsObservable(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0}}}`))
	})
	require.Equal(t, "allow", m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`))).Outcome)
	var attempts atomic.Int32
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		attempts.Add(1)
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer auth.Close()
	data, err := os.ReadFile(m.config.CredentialsFile)
	require.NoError(t, err)
	var identity map[string]string
	require.NoError(t, json.Unmarshal(data, &identity))
	identity["token_uri"] = auth.URL
	data, err = json.Marshal(identity)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(m.config.CredentialsFile, data, 0600))
	m.token.Expiry = time.Now().Add(30 * time.Second)
	before := testutil.ToFloat64(monitoring.ModerationOAuthRefresh.WithLabelValues("error"))
	require.Equal(t, "allow", m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`))).Outcome)
	m.tokenMu.Lock()
	done := m.refreshDone
	m.tokenMu.Unlock()
	// The refresh may already have completed and cleared refreshDone.
	if done != nil {
		<-done
	}
	require.Equal(t, before+1, testutil.ToFloat64(monitoring.ModerationOAuthRefresh.WithLabelValues("error")))
	require.Equal(t, "allow", m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`))).Outcome)
	m.tokenMu.Lock()
	done = m.refreshDone
	m.tokenMu.Unlock()
	if done != nil {
		<-done
	}
	require.EqualValues(t, 2, attempts.Load(), "the next request should retry without a cooldown")
}

func TestDecisionsAuthTimeoutAndWaitingCancellation(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) { t.Error("API should not be called") })
	auth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(200 * time.Millisecond):
		}
	}))
	defer auth.Close()
	data, err := os.ReadFile(m.config.CredentialsFile)
	require.NoError(t, err)
	var identity map[string]string
	require.NoError(t, json.Unmarshal(data, &identity))
	identity["token_uri"] = auth.URL
	data, err = json.Marshal(identity)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(m.config.CredentialsFile, data, 0600))
	m.config.Timeout = 30 * time.Millisecond
	result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`)))
	require.Equal(t, "timeout", result.ErrorKind)
	require.Nil(t, result.Score)
	m.tokenMu.Lock()
	pending := m.refreshDone
	m.tokenMu.Unlock()
	if pending != nil {
		<-pending
	}
	m.refreshDone = make(chan struct{})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = m.accessToken(ctx)
	require.Error(t, err)
	m.refreshDone = nil
}

func TestDecisionsAllQuestionsMustHaveValidAnswers(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.99}}}`))
	})
	m.questions["other"] = Question{Type: "noul", Instructions: "Other violation?"}
	result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`)))
	require.Equal(t, "error", result.Outcome)
	require.Nil(t, result.Score)
	require.False(t, result.Block)
}

func TestDecisionsQuestionValidation(t *testing.T) {
	for _, data := range []string{`{}`, `null`, `not JSON`, `{"x":{"type":"choice","instructions":"check"}}`, `{"invalid key":{"type":"noul","instructions":"check"}}`, `{"x":{"type":"noul","instructions":""}}`} {
		t.Run(data, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "questions.json")
			require.NoError(t, os.WriteFile(path, []byte(data), 0600))
			_, err := New(t.Context(), config.ModerationConfig{Enabled: true, ProjectID: "moderation-test", CredentialsFile: "account.json", QuestionsFile: path})
			require.Error(t, err)
		})
	}
	disabled, err := New(t.Context(), config.ModerationConfig{})
	require.NoError(t, err)
	require.Nil(t, disabled)
}

func TestDecisionsHighestProbabilityAndCategories(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.91},"other":{"type":"noul","noul":0.96}}}`))
	})
	m.questions["other"] = Question{Type: "noul", Instructions: "Other violation?"}
	result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`)))
	require.True(t, result.Block)
	require.InDelta(t, 96, *result.Score, 0.001)
	require.Equal(t, "other, sexual_content", result.Categories)
	require.InDelta(t, 91, result.Scores["sexual_content"], 0.001)
}

func TestDecisionsUnavailableAPIAndInvalidCredentials(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) { t.Error("unexpected API call") })
	unavailable := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	m.config.Endpoint = unavailable.URL
	unavailable.Close()
	result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`)))
	require.Equal(t, "transport", result.ErrorKind)
	require.Nil(t, result.Score)
	require.False(t, result.Block)
	for _, data := range []string{`{}`, `{"type":"service_account","private_key":"invalid"}`} {
		require.NoError(t, os.WriteFile(m.config.CredentialsFile, []byte(data), 0600))
		m.token = nil
		result = m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"request"}`)))
		require.Equal(t, "auth", result.ErrorKind)
		require.Nil(t, result.Score)
		require.False(t, result.Block)
	}
}

// The decisions metric labels each matched question separately, so its series
// stay bounded by the configured questions instead of growing with every
// combination of them.
func TestClassifierDecisionsLabelEachQuestion(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.95}}}`))
	})
	result := m.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hi"}]}`)))
	require.Equal(t, []string{"sexual_content"}, result.MatchedQuestions)
	require.Equal(t, "sexual_content", result.Categories)

	clean, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.01}}}`))
	})
	none := clean.Check(t.Context(), "/v1/chat/completions", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":"hi"}]}`)))
	require.Empty(t, none.MatchedQuestions)
}

// A document the API cannot read must not cost the verdict on the rest of the
// request: Decisions answers 400 for an unsupported media type, and that error
// turned the whole check into "no verdict" in enforce mode.
func TestUnsupportedDocumentDoesNotLoseTheTextVerdict(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Input []struct {
				Type     string `json:"type"`
				Text     string `json:"text"`
				MIMEType string `json:"mime_type"`
			} `json:"input"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		for _, block := range body.Input {
			if block.Type == "document" && block.MIMEType != "application/pdf" {
				http.Error(w, "unsupported document", http.StatusBadRequest)
				return
			}
		}
		require.Len(t, body.Input, 1, "only the supported text should be sent")
		require.Equal(t, "check me", body.Input[0].Text)
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.99}}}`))
	})
	result := m.Check(t.Context(), "/v1/messages", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":[`+
		`{"type":"text","text":"check me"},`+
		`{"type":"document","source":{"type":"base64","media_type":"text/plain","data":"SGk="}}]}]}`)))
	require.Equal(t, "block", result.Outcome)
	require.True(t, result.Block)
}

// A probability that lands just under its percentage in float64 must still count
// as reaching the threshold: 0.58 * 100 is 57.99999999999999.
func TestThresholdComparesInTheProbabilityScale(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.58}}}`))
	})
	m.config.ConfidenceThreshold = 58
	result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":"hi"}`)))
	require.True(t, result.Block, "score=%v", *result.Score)
}

// The block the API cannot read is recorded, so the audit row says which part of
// the request was never screened.
func TestUnsupportedBlockIsRecordedAsSkipped(t *testing.T) {
	m, _ := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.01}}}`))
	})
	result := m.Check(t.Context(), "/v1/messages", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":[`+
		`{"type":"text","text":"check"},`+
		`{"type":"document","source":{"type":"base64","media_type":"application/zip","data":"SGk="}}]}]}`)))
	require.Equal(t, "allow", result.Outcome)
	require.Len(t, result.SkippedAttachments, 1)
	require.Contains(t, result.SkippedAttachments[0], "application/zip")
}

func TestDecisionsCanonicalMediaTypes(t *testing.T) {
	received := make(chan []geminiInputBlock, 1)
	m, _ := testModerator(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Input []geminiInputBlock `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		received <- body.Input
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.1}}}`))
	})
	result := m.Check(t.Context(), "/v1/messages", reqbody.Parse([]byte(`{"messages":[{"role":"user","content":[
 {"type":"text","text":"classify"},
 {"type":"image","source":{"type":"base64","media_type":"IMAGE/PNG","data":"SGk="}},
 {"type":"document","source":{"type":"base64","media_type":"APPLICATION/PDF; version=1.7","data":"SGk="}}
 ]}]}`)))
	require.Equal(t, "allow", result.Outcome)
	require.Empty(t, result.SkippedAttachments)
	sent := <-received
	require.Len(t, sent, 3)
	require.Equal(t, "image", sent[1].Type)
	require.Equal(t, "image/png", sent[1].MIMEType)
	require.Equal(t, "document", sent[2].Type)
	require.Equal(t, "application/pdf", sent[2].MIMEType)
}
