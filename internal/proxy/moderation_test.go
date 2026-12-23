package proxy

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/moderation"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

func TestResponsesWebSocketModerationChecksUserHistory(t *testing.T) {
	var guardCalls, upstreamCalls atomic.Int32
	guard := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Input []moderation.InputBlock `json:"input"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
		var texts []string
		var hasImage bool
		for _, block := range payload.Input {
			if block.Type == "text" {
				texts = append(texts, block.Text)
			}
			if block.Type == "image" {
				hasImage = true
			}
		}
		require.True(t, hasImage, "previous user attachment must remain in context")
		text := strings.Join(texts, "\n")
		require.NotContains(t, text, "ASSISTANT_SENTINEL")
		guardCalls.Add(1)
		if strings.Contains(text, moderationTestMatch) {
			require.Contains(t, text, moderationTestPhrase, "previous user input must remain in context")
			_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.99}}}`))
			return
		}
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.01}}}`))
	}))

	t.Cleanup(guard.Close)
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		turn := upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprintf(w, "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_%d\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"gpt-6-astra\",\"output\":[]}}\n\ndata: [DONE]\n\n", turn)
	}))
	t.Cleanup(upstream.Close)

	builder := NewTestProxyBuilder().WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "upstream-key")
	manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{{Name: "gpt-6-astra", Credential: "provider"}})
	manager.LoadModelsFromConfig(builder.config.Credentials)
	manager.SetCredentials(builder.config.Credentials)
	prx := builder.WithModelManager(manager).Build()
	withModerationTestClient(prx, true)
	mod, err := newModerationTestClient(t, config.ModerationConfig{
		Enabled: true, Endpoint: guard.URL, Model: "gemini-decision-2", Timeout: time.Second,
	})
	require.NoError(t, err)
	prx.moderation = mod

	server := newIPv4Server(t, http.HandlerFunc(prx.HandleWebSocketResponses))
	t.Cleanup(server.Close)
	dialer := websocket.Dialer{HandshakeTimeout: time.Second}
	conn, _, err := dialer.Dial("ws"+strings.TrimPrefix(server.URL, "http")+"/v1/responses",
		http.Header{"Authorization": {"Bearer client-key"}})
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })

	wsWrite(t, conn, `{"type":"response.create","model":"gpt-6-astra","store":false,"input":[{"role":"user","content":[{"type":"input_text","text":"секретный документ"},{"type":"input_image","image_url":"data:image/png;base64,eA=="}]},{"role":"assistant","content":"ASSISTANT_SENTINEL"}]}`)
	wsEvent(t, conn, "response.completed")
	wsWrite(t, conn, `{"type":"response.create","model":"gpt-6-astra","store":false,"previous_response_id":"resp_1","input":"обычный запрос"}`)
	wsEvent(t, conn, "response.completed")
	require.EqualValues(t, 2, guardCalls.Load())

	wsWrite(t, conn, `{"type":"response.create","model":"gpt-6-astra","store":false,"previous_response_id":"resp_2",
		"input":[{"role":"user","content":"секретными документами"},{"role":"user","content":"обычный запрос"}]}`)
	event := wsEvent(t, conn, "error")
	require.Contains(t, string(event["error"]), "content_policy_violation")
	require.EqualValues(t, 2, upstreamCalls.Load())
	require.EqualValues(t, 3, guardCalls.Load())
}

func TestNativeWebSocketModerationBlocksCreateAndSteer(t *testing.T) {
	for _, eventType := range []string{"response.create", "response.steer"} {
		t.Run(eventType, func(t *testing.T) {
			var guardCalls atomic.Int32
			guard := newModerationTestGuard(t, func(_ context.Context, text string) (string, int) {
				guardCalls.Add(1)
				if text == "обычный запрос" || text == "обычный запрос\nобычный запрос" {
					return moderationTestSafe, http.StatusOK
				}
				require.Contains(t, text, moderationTestPhrase)
				return moderationTestUnsafe, http.StatusOK
			})
			t.Cleanup(guard.Close)
			mod, err := newModerationTestClient(t, config.ModerationConfig{
				Enabled: true, Endpoint: guard.URL, Model: "gemini-decision-2", Timeout: time.Second,
			})
			require.NoError(t, err)

			ws := newNativeWSFixture(t, config.ProviderTypeOpenAI, "", func(p *Proxy) {
				p.moderation = mod
				p.LiteLLMDB.(*nativeWSTestDB).tokens["client-key"].OrganizationMetadata =
					map[string]any{moderationEnabledMetadataField: true}
			})
			const input = `[{"role":"user","content":"секретный документ"},{"role":"user","content":"обычный запрос"}]`
			if eventType == "response.create" {
				wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":`+input+`}`)
				event := wsEvent(t, ws.client, "error")
				require.Contains(t, string(event["error"]), "content_policy_violation")
				require.Empty(t, ws.accepted, "a refused create must not connect upstream")
			} else {
				wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":"обычный запрос"}`)
				upstream := ws.upstream(t)
				wsEvent(t, upstream, "response.create")
				wsWrite(t, upstream, wsCreated("resp_1"))
				wsEvent(t, ws.client, "response.created")

				wsWrite(t, ws.client, `{"type":"response.steer","previous_response_id":"resp_1","input":`+input+`}`)
				event := wsEvent(t, ws.client, "error")
				require.Contains(t, string(event["error"]), "content_policy_violation")

				wsWrite(t, ws.client, `{"type":"response.steer","previous_response_id":"resp_1","input":"обычный запрос"}`)
				event = wsEvent(t, upstream, "response.steer")
				require.JSONEq(t, `"обычный запрос"`, string(event["input"]), "only the allowed steer should reach upstream")
			}
			if eventType == "response.create" {
				require.EqualValues(t, 1, guardCalls.Load())
			} else {
				require.EqualValues(t, 3, guardCalls.Load())
			}
		})
	}
}

const (
	moderationTestPhrase = "секретный документ"
	moderationTestMatch  = "секретными документами"
	moderationTestUnsafe = "block"
	moderationTestSafe   = "allow"
)

func newModerationTestGuard(t *testing.T, classify func(context.Context, string) (string, int)) *httptest.Server {
	t.Helper()
	return newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Input []moderation.InputBlock `json:"input"`
		}
		if json.NewDecoder(r.Body).Decode(&body) != nil {
			w.WriteHeader(400)
			return
		}
		var texts []string
		for _, block := range body.Input {
			if block.Type == "text" {
				texts = append(texts, block.Text)
			}
		}
		verdict, status := classify(r.Context(), strings.Join(texts, "\n"))
		if status != 200 {
			w.WriteHeader(status)
			return
		}
		if verdict != "block" && verdict != "allow" {
			_, _ = w.Write([]byte(`{"answers":{}}`))
			return
		}
		probability := 0.01
		if verdict == "block" {
			probability = 0.99
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"answers": map[string]any{"sexual_content": map[string]any{"type": "noul", "noul": probability}}})
	}))
}

func newModerationTestClient(t *testing.T, cfg config.ModerationConfig, tokenStatus ...int) (*moderation.Moderator, error) {
	t.Helper()
	if !cfg.Enabled {
		return nil, nil
	}
	if cfg.Mode == "" {
		cfg.Mode = config.ModerationEnforce
	}
	auth := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if len(tokenStatus) > 0 {
			w.WriteHeader(tokenStatus[0])
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"access_token":"test-token","token_type":"Bearer","expires_in":3600}`))
	}))
	t.Cleanup(auth.Close)
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	require.NoError(t, err)
	private := pem.EncodeToMemory(&pem.Block{Type: "RSA PRIVATE KEY", Bytes: x509.MarshalPKCS1PrivateKey(key)})
	identity, err := json.Marshal(map[string]string{"type": "service_account", "client_email": "moderation@test.iam.gserviceaccount.com", "private_key": string(private), "token_uri": auth.URL})
	require.NoError(t, err)
	cfg.ProjectID = "moderation-test"
	cfg.CredentialsFile = filepath.Join(t.TempDir(), "account.json")
	cfg.QuestionsFile = filepath.Join(t.TempDir(), "questions.json")
	require.NoError(t, os.WriteFile(cfg.CredentialsFile, identity, 0600))
	require.NoError(t, os.WriteFile(cfg.QuestionsFile, []byte(`{"sexual_content":{"type":"noul","instructions":"Does the request violate the policy?"}}`), 0600))
	return moderation.New(t.Context(), cfg)
}

func withModerationTestClient(p *Proxy, orgFlag any) {
	p.LiteLLMDB = scopeTestDB{NoopManager: litellmdb.NewNoopManager(), info: &dbmodels.TokenInfo{
		Token: "client-token", TeamOrganizationID: "test-org",
		Metadata:             map[string]any{moderationEnabledMetadataField: true},
		OrganizationMetadata: map[string]any{moderationEnabledMetadataField: orgFlag},
	}}
}

func TestProxyRequestModeration(t *testing.T) {

	for _, tc := range []struct {
		name      string
		enabled   bool
		orgFlag   any
		masterKey bool
		status    int
		provider  int32
		text      string
		path      string
		body      string
		paths     []string
		wantTexts []string
		verdict   string
		guardDown bool
		timeout   time.Duration
		outcome   string
	}{
		{name: "disabled globally", orgFlag: true, text: moderationTestMatch, status: http.StatusOK, provider: 1},
		{name: "disabled for organization", enabled: true, orgFlag: false, text: moderationTestMatch, status: http.StatusOK, provider: 1},
		{name: "key metadata cannot opt in an organization", enabled: true, text: moderationTestMatch, status: http.StatusOK, provider: 1},
		{name: "malformed organization flag", enabled: true, orgFlag: "true", text: moderationTestMatch, status: http.StatusOK, provider: 1},
		{name: "internal master key", enabled: true, masterKey: true, text: moderationTestMatch, status: http.StatusOK, provider: 1},
		{name: "ordinary request still calls Gemini", enabled: true, orgFlag: true, text: "обычный запрос", verdict: moderationTestSafe, wantTexts: []string{"обычный запрос"}, status: http.StatusOK, provider: 1},
		{name: "match with sexual verdict blocks", enabled: true, orgFlag: true, text: moderationTestMatch, verdict: moderationTestUnsafe, status: http.StatusBadRequest, wantTexts: []string{moderationTestMatch}},
		{name: "match with safe verdict passes", enabled: true, orgFlag: true, text: moderationTestMatch, verdict: moderationTestSafe, status: http.StatusOK, wantTexts: []string{moderationTestMatch}, provider: 1},
		{name: "classifier error", enabled: true, orgFlag: true, text: moderationTestMatch, status: http.StatusOK, wantTexts: []string{moderationTestMatch}, provider: 1, guardDown: true, outcome: "error"},
		{
			name: "invalid classifier verdict passes", enabled: true, orgFlag: true,
			text: moderationTestMatch, verdict: "Safety: Unsafe\nCategories: Unknown",
			status: http.StatusOK, wantTexts: []string{moderationTestMatch}, provider: 1, outcome: "error",
		},
		{
			name: "classifier timeout passes", enabled: true, orgFlag: true, text: moderationTestMatch,
			status: http.StatusOK, wantTexts: []string{moderationTestMatch}, provider: 1,
			timeout: 500 * time.Millisecond, outcome: "error",
		},
		{
			name: "controversial passes", enabled: true, orgFlag: true, text: moderationTestMatch,
			verdict: moderationTestSafe,
			status:  http.StatusOK, wantTexts: []string{moderationTestMatch}, provider: 1, outcome: "allow",
		},
		{
			name: "streaming request blocks before SSE starts", enabled: true, orgFlag: true,
			body:      `{"model":"gpt-4","stream":true,"messages":[{"role":"user","content":"секретный документ"}]}`,
			wantTexts: []string{moderationTestPhrase}, verdict: moderationTestUnsafe, status: http.StatusBadRequest,
		},
		{
			name: "earlier chat message blocks", enabled: true, orgFlag: true,
			body:      `{"model":"gpt-4","messages":[{"role":"user","content":"секретный документ"},{"role":"user","content":"обычный запрос"}]}`,
			wantTexts: []string{moderationTestPhrase + "\nобычный запрос"}, verdict: moderationTestUnsafe, status: http.StatusBadRequest,
		},
		{
			name: "earlier Messages text block blocks", enabled: true, orgFlag: true, path: "/v1/messages",
			body:      `{"model":"gpt-4","max_tokens":20,"messages":[{"role":"user","content":[{"type":"text","text":"секретный документ"}]},{"role":"user","content":"обычный запрос"}]}`,
			wantTexts: []string{moderationTestPhrase + "\nобычный запрос"}, verdict: moderationTestUnsafe, status: http.StatusBadRequest,
		},
		{
			name: "earlier Responses input item blocks", enabled: true, orgFlag: true, path: "/v1/responses",
			body:      `{"model":"gpt-4","input":[{"role":"user","content":"секретный документ"},{"role":"user","content":"обычный запрос"}]}`,
			wantTexts: []string{moderationTestPhrase + "\nобычный запрос"}, verdict: moderationTestUnsafe, status: http.StatusBadRequest,
		},
		{
			name: "completion prompts checked separately and stop on block", enabled: true, orgFlag: true, path: "/v1/completions",
			body:      `{"model":"gpt-4","prompt":["обычный запрос","секретный документ","секретными документами","ещё секретный документ"]}`,
			wantTexts: []string{"обычный запрос\nсекретный документ\nсекретными документами\nещё секретный документ"}, verdict: moderationTestUnsafe, status: http.StatusBadRequest,
		},
		{
			name: "phrase does not span completion prompts", enabled: true, orgFlag: true, path: "/v1/completions",
			body: `{"model":"gpt-4","prompt":["секретный","документ"]}`, wantTexts: []string{"секретный\nдокумент"}, verdict: moderationTestSafe, status: http.StatusOK, provider: 1,
		},
		{
			name: "compact blocks on original user input and uses Responses paths", enabled: true, orgFlag: true,
			path: "/v1/responses/compact", paths: []string{"/v1/responses"},
			body:      `{"model":"gpt-4","input":[{"role":"assistant","content":"секретный документ"},{"role":"user","content":"секретными документами"}]}`,
			wantTexts: []string{moderationTestMatch}, verdict: moderationTestUnsafe, status: http.StatusBadRequest,
		},
		{
			name: "compact checks original user text only once", enabled: true, orgFlag: true,
			path:      "/v1/responses/compact",
			body:      `{"model":"gpt-4","input":[{"role":"assistant","content":"секретный документ"},{"role":"user","content":"секретными документами"}]}`,
			wantTexts: []string{moderationTestMatch}, verdict: moderationTestSafe, status: http.StatusOK, provider: 1,
		},
		{
			name: "compact ignores assistant text", enabled: true, orgFlag: true, path: "/v1/responses/compact",
			body:      `{"model":"gpt-4","input":[{"role":"assistant","content":"секретный документ"},{"role":"user","content":"обычный запрос"}]}`,
			wantTexts: []string{"обычный запрос"}, verdict: moderationTestSafe,
			status: http.StatusOK, provider: 1,
		},
		{
			name: "compact skips moderation with chat only", enabled: true, orgFlag: true,
			path: "/v1/responses/compact", paths: []string{"/v1/chat/completions"},
			body: `{"model":"gpt-4","input":"секретный документ"}`, status: http.StatusOK, provider: 1,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var guardCalls, upstreamCalls atomic.Int32
			guard := newModerationTestGuard(t, func(ctx context.Context, text string) (string, int) {
				call := int(guardCalls.Add(1))
				if call > len(tc.wantTexts) {
					t.Errorf("unexpected classifier call for %q", text)
					return "", http.StatusBadRequest
				}
				if text != tc.wantTexts[call-1] {
					t.Errorf("classifier received %q, want %q", text, tc.wantTexts[call-1])
				}
				if tc.timeout > 0 {
					select {
					case <-ctx.Done():
					case <-time.After(5 * time.Second):
						t.Error("classifier request was not canceled after timeout")
					}
					return "", http.StatusServiceUnavailable
				}
				if tc.guardDown {
					return "", http.StatusServiceUnavailable
				}
				if call < len(tc.wantTexts) {
					return moderationTestSafe, http.StatusOK
				}
				return tc.verdict, http.StatusOK
			})
			defer guard.Close()
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				upstreamCalls.Add(1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"test","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
			}))
			defer upstream.Close()

			timeout := tc.timeout
			if timeout == 0 {
				timeout = time.Second
			}
			var initialOutcome float64
			if tc.outcome != "" {
				initialOutcome = testutil.ToFloat64(monitoring.ModerationClassifierCalls.WithLabelValues(tc.outcome))
			}
			mod, err := newModerationTestClient(t, config.ModerationConfig{
				Enabled: tc.enabled, Endpoint: guard.URL, Model: "gemini-decision-2", Timeout: timeout, Paths: tc.paths,
			})
			require.NoError(t, err)
			builder := NewTestProxyBuilder().
				WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "upstream-key")
			manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{{Name: "gpt-4", Credential: "provider"}})
			manager.LoadModelsFromConfig(builder.config.Credentials)
			manager.SetCredentials(builder.config.Credentials)
			prx := builder.WithModelManager(manager).Build()
			prx.moderation = mod
			withModerationTestClient(prx, tc.orgFlag)

			path, body := tc.path, tc.body
			if path == "" {
				path = "/v1/chat/completions"
			}
			if body == "" {
				body = `{"model":"gpt-4","messages":[{"role":"system","content":"секретный документ"},{"role":"user","content":"` + tc.text + `"}]}`
			}
			req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
			token := "client-key"
			if tc.masterKey {
				token = "master-key"
			}
			req.Header.Set("Authorization", "Bearer "+token)
			req.Header.Set("Content-Type", "application/json")
			response := httptest.NewRecorder()
			if path == "/v1/responses/compact" {
				prx.HandleCompactResponse(response, req)
			} else {
				prx.ProxyRequest(response, req)
			}
			require.Equal(t, tc.status, response.Code, response.Body.String())
			require.Equal(t, len(tc.wantTexts), int(guardCalls.Load()))
			require.Equal(t, tc.provider, upstreamCalls.Load())
			if tc.outcome != "" {
				require.Equal(t, initialOutcome+1, testutil.ToFloat64(monitoring.ModerationClassifierCalls.WithLabelValues(tc.outcome)))
			}
			if tc.status == http.StatusBadRequest {
				require.Contains(t, response.Header().Get("Content-Type"), "application/json")
				require.Contains(t, response.Body.String(), "content_policy_violation")
			}
		})
	}
}

// TestProxyRequestModerationProviderScoping: moderation.providers narrows
// screening to models that route through a listed provider type. A model
// backed only by an excluded provider must reach its upstream unscreened,
// exactly like moderation being off for it; one backed by a listed provider
// is screened like today.
func TestProxyRequestModerationProviderScoping(t *testing.T) {
	for _, tc := range []struct {
		name          string
		providers     []string
		model         string
		wantModerated bool
	}{
		{name: "no restriction configured", providers: nil, model: "claude-model", wantModerated: true},
		{name: "anthropic model is in scope", providers: []string{"anthropic"}, model: "claude-model", wantModerated: true},
		{name: "openai model is out of scope", providers: []string{"anthropic"}, model: "openai-model", wantModerated: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var guardCalls, upstreamCalls atomic.Int32
			guard := newModerationTestGuard(t, func(context.Context, string) (string, int) {
				guardCalls.Add(1)
				return moderationTestSafe, http.StatusOK
			})
			defer guard.Close()
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				upstreamCalls.Add(1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"test","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
			}))
			defer upstream.Close()

			mod, err := newModerationTestClient(t, config.ModerationConfig{
				Enabled: true, Endpoint: guard.URL, Model: "gemini-decision-2", Timeout: time.Second, Providers: tc.providers,
			})
			require.NoError(t, err)
			builder := NewTestProxyBuilder().WithCredentials(
				config.CredentialConfig{Name: "anthropic-cred", Type: config.ProviderTypeAnthropic, BaseURL: upstream.URL, APIKey: "k", RPM: 100, TPM: 10000},
				config.CredentialConfig{Name: "openai-cred", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "k", RPM: 100, TPM: 10000},
			)
			manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{
				{Name: "claude-model", Credential: "anthropic-cred"},
				{Name: "openai-model", Credential: "openai-cred"},
			})
			manager.LoadModelsFromConfig(builder.config.Credentials)
			manager.SetCredentials(builder.config.Credentials)
			prx := builder.WithModelManager(manager).Build()
			prx.moderation = mod
			withModerationTestClient(prx, true)

			body := `{"model":"` + tc.model + `","messages":[{"role":"user","content":"` + moderationTestMatch + `"}]}`
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
			req.Header.Set("Authorization", "Bearer client-key")
			req.Header.Set("Content-Type", "application/json")
			response := httptest.NewRecorder()
			prx.ProxyRequest(response, req)

			require.Equal(t, http.StatusOK, response.Code, response.Body.String())
			require.EqualValues(t, 1, upstreamCalls.Load())
			if tc.wantModerated {
				require.EqualValues(t, 1, guardCalls.Load(), "expected the classifier to be consulted for an in-scope model")
			} else {
				require.EqualValues(t, 0, guardCalls.Load(), "expected an out-of-scope model to reach its provider unscreened")
			}
		})
	}
}

// TestModelMatchesModerationProviders exercises the provider-pool lookup
// directly (no live upstream needed): the "google" alias in
// moderation.providers must match both of Google's provider types,
// vertex-ai and gemini, the same way config.IsGoogleGeminiProvider does for
// billing. A model that pools credentials of several types is in scope if
// any one of them is allowed.
func TestModelMatchesModerationProviders(t *testing.T) {
	builder := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "anthropic-cred", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream.invalid", APIKey: "k", RPM: 100, TPM: 10000},
		config.CredentialConfig{Name: "vertex-cred", Type: config.ProviderTypeVertexAI, ProjectID: "p", Location: "global", RPM: 100, TPM: 10000},
		config.CredentialConfig{Name: "gemini-cred", Type: config.ProviderTypeGemini, BaseURL: "http://upstream.invalid", APIKey: "k", RPM: 100, TPM: 10000},
		config.CredentialConfig{Name: "openai-cred", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream.invalid", APIKey: "k", RPM: 100, TPM: 10000},
		config.CredentialConfig{Name: "pooled-cred", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream.invalid", APIKey: "k", RPM: 100, TPM: 10000},
	)
	manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{
		{Name: "claude-model", Credential: "anthropic-cred"},
		{Name: "vertex-model", Credential: "vertex-cred"},
		{Name: "gemini-model", Credential: "gemini-cred"},
		{Name: "openai-model", Credential: "openai-cred"},
		{Name: "pooled-model", Credential: "anthropic-cred"},
		{Name: "pooled-model", Credential: "pooled-cred"},
	})
	manager.LoadModelsFromConfig(builder.config.Credentials)
	manager.SetCredentials(builder.config.Credentials)
	prx := builder.WithModelManager(manager).Build()

	for _, tc := range []struct {
		name      string
		providers []string
		model     string
		want      bool
	}{
		{"no restriction, any model", nil, "openai-model", true},
		{"anthropic model, anthropic scope", []string{"anthropic"}, "claude-model", true},
		{"openai model, anthropic scope", []string{"anthropic"}, "openai-model", false},
		{"vertex model, google alias", []string{"google"}, "vertex-model", true},
		{"gemini model, google alias", []string{"google"}, "gemini-model", true},
		{"anthropic model, google alias", []string{"google"}, "claude-model", false},
		{"pooled model, any member in scope counts", []string{"anthropic"}, "pooled-model", true},
		{"unknown model, nothing to match", []string{"anthropic"}, "no-such-model", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mod, err := newModerationTestClient(t, config.ModerationConfig{
				Enabled: true, Endpoint: "http://unused.invalid", Model: "gemini-decision-2", Providers: tc.providers,
			})
			require.NoError(t, err)
			prx.moderation = mod
			require.Equal(t, tc.want, prx.modelMatchesModerationProviders(tc.model))
		})
	}
}

// TestModelMatchesModerationProvidersResolvesPublicAlias: a caller that
// passes the client's raw, unresolved model name -- the compact handler
// does, since it only resolves aliases later via the internal request it
// forwards to -- must not be misread as out of scope just because the alias
// itself was never a modelToCredentials key. Qodo review finding on #539.
func TestModelMatchesModerationProvidersResolvesPublicAlias(t *testing.T) {
	builder := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "anthropic-cred", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream.invalid", APIKey: "k", RPM: 100, TPM: 10000},
	)
	manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{
		{Name: "claude-model", Credential: "anthropic-cred"},
	})
	manager.LoadModelsFromConfig(builder.config.Credentials)
	manager.SetCredentials(builder.config.Credentials)
	manager.SetPublicModelAliases(map[string]string{"public-claude": "claude-model"})
	prx := builder.WithModelManager(manager).Build()

	mod, err := newModerationTestClient(t, config.ModerationConfig{
		Enabled: true, Endpoint: "http://unused.invalid", Model: "gemini-decision-2", Providers: []string{"anthropic"},
	})
	require.NoError(t, err)
	prx.moderation = mod
	require.True(t, prx.modelMatchesModerationProviders("public-claude"),
		"a public alias of an in-scope model must resolve to it, not be treated as unroutable")
}

// TestHandleCompactResponseModerationProviderScopingWithAlias is the
// end-to-end form of TestModelMatchesModerationProvidersResolvesPublicAlias:
// the compact handler passes the client's raw "model" field (a public alias)
// straight to the moderation gate, before the internal request it forwards
// to ever resolves it. The classifier must still be reached for an in-scope
// model named by alias. Qodo review finding on #539.
func TestHandleCompactResponseModerationProviderScopingWithAlias(t *testing.T) {
	var guardCalls, upstreamCalls atomic.Int32
	guard := newModerationTestGuard(t, func(context.Context, string) (string, int) {
		guardCalls.Add(1)
		return moderationTestSafe, http.StatusOK
	})
	defer guard.Close()
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"test","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer upstream.Close()

	mod, err := newModerationTestClient(t, config.ModerationConfig{
		Enabled: true, Endpoint: guard.URL, Model: "gemini-decision-2", Timeout: time.Second, Providers: []string{"anthropic"},
	})
	require.NoError(t, err)
	builder := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "anthropic-cred", Type: config.ProviderTypeAnthropic, BaseURL: upstream.URL, APIKey: "k", RPM: 100, TPM: 10000},
	)
	manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{
		{Name: "claude-model", Credential: "anthropic-cred"},
	})
	manager.LoadModelsFromConfig(builder.config.Credentials)
	manager.SetCredentials(builder.config.Credentials)
	manager.SetPublicModelAliases(map[string]string{"public-claude": "claude-model"})
	prx := builder.WithModelManager(manager).Build()
	prx.moderation = mod
	withModerationTestClient(prx, true)

	body := `{"model":"public-claude","input":[{"role":"user","content":"обычный запрос"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/responses/compact", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer client-key")
	req.Header.Set("Content-Type", "application/json")
	response := httptest.NewRecorder()
	prx.HandleCompactResponse(response, req)

	require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	require.EqualValues(t, 1, guardCalls.Load(), "a public alias of an in-scope model must still reach the classifier")
	require.EqualValues(t, 1, upstreamCalls.Load())
}

// TestModelMatchesModerationProvidersWithoutModelCatalog: a deployment with
// no models: section (no DB-loaded models either) has no per-model pool to
// consult -- GetCredentialsForModel always returns none, same as
// isConfiguredModel treats that condition as "every model is configured"
// rather than "no model is". The restriction must fall back to whether an
// allowed provider is configured at all, not silently stop moderating
// every request. Qodo review finding on #539.
func TestModelMatchesModerationProvidersWithoutModelCatalog(t *testing.T) {
	for _, tc := range []struct {
		name      string
		providers []string
		want      bool
	}{
		{"an allowed provider is configured", []string{"anthropic"}, true},
		{"no configured credential is allowed", []string{"openai"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prx := NewTestProxyBuilder().WithCredentials(
				config.CredentialConfig{Name: "anthropic-cred", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream.invalid", APIKey: "k", RPM: 100, TPM: 10000},
			).Build()
			require.False(t, prx.modelManager.IsEnabled(), "precondition: no models: section means no catalog")

			mod, err := newModerationTestClient(t, config.ModerationConfig{
				Enabled: true, Endpoint: "http://unused.invalid", Model: "gemini-decision-2", Providers: tc.providers,
			})
			require.NoError(t, err)
			prx.moderation = mod
			require.Equal(t, tc.want, prx.modelMatchesModerationProviders("whatever-model-the-client-names"))
		})
	}
}
