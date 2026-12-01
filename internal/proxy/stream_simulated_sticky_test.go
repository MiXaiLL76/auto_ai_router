package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/require"
)

func TestProxyRequest_ForceStream_PreservesClientSessionBinding(t *testing.T) {
	const (
		model     = "gemini-2.5-flash"
		token     = "virtual-key"
		sessionID = "conversation-id"
	)
	for _, tt := range []struct {
		name, streamField        string
		clientStream, abortWrite bool
	}{
		{name: "stream omitted"},
		{name: "stream false", streamField: ",\"stream\":false"},
		{name: "stream true", streamField: ",\"stream\":true", clientStream: true},
		{name: "client disconnect during JSON write", abortWrite: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			type attempt struct {
				credential, path string
			}
			attempts := make(chan attempt, 8)
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				attempts <- attempt{r.Header.Get("X-Goog-Api-Key"), r.URL.Path}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"OK\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":1,\"totalTokenCount\":4}}\n\n")
			}))
			defer upstream.Close()

			credentials := []config.CredentialConfig{
				{Name: "first", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "first", Priority: 1, Weight: 1, RPM: 100, TPM: 10000},
				{Name: "second", Type: config.ProviderTypeGemini, BaseURL: upstream.URL, APIKey: "second", Priority: 1, Weight: 1, RPM: 100, TPM: 10000},
			}
			builder := NewTestProxyBuilder().WithCredentials(credentials...).
				WithForceStreamForTTFT(true).WithSessionSticky(time.Hour)
			manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{
				{Name: model, Model: model, Credential: "first"},
				{Name: model, Model: model, Credential: "second"},
			})
			manager.LoadModelsFromConfig(credentials)
			builder.config.ModelManager = manager

			p := builder.Build()
			p.LiteLLMDB = &clientAuthTestDB{tokens: map[string]*dbmodels.TokenInfo{
				token: {Token: "fixture-token-hash"},
			}}
			scopedID := p.stickySessionKey(&RequestLogContext{Token: token, SessionID: sessionID})
			require.NotEqual(t, sessionID, scopedID)

			var firstCredential string
			for turn := 0; turn < 4; turn++ {
				request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(
					`{"model":"`+model+`","messages":[{"role":"user","content":"Reply OK"}],"litellm_session_id":"`+sessionID+`"`+tt.streamField+"}"))
				request.Header.Set("Authorization", "Bearer "+token)
				request.Header.Set("Content-Type", "application/json")

				response := httptest.NewRecorder()
				if tt.abortWrite {
					writer := newFailAfterNBytesWriter(0)
					p.ProxyRequest(writer, request)
					require.Equal(t, http.StatusOK, writer.statusCode)
					require.Len(t, attempts, 1)
					_, scoped := p.sessionStore.Get(scopedID, model)
					_, raw := p.sessionStore.Get(sessionID, model)
					require.False(t, scoped)
					require.False(t, raw)
					return
				}
				p.ProxyRequest(response, request)
				require.Equal(t, http.StatusOK, response.Code, response.Body.String())
				if tt.clientStream {
					require.Contains(t, response.Header().Get("Content-Type"), "text/event-stream")
					require.Contains(t, response.Body.String(), "data: [DONE]")
				} else {
					require.Equal(t, "application/json", response.Header().Get("Content-Type"))
				}
				require.Len(t, attempts, 1)
				selected := <-attempts
				require.Contains(t, selected.path, ":streamGenerateContent")
				if turn == 0 {
					firstCredential = selected.credential
				}
				require.Equal(t, firstCredential, selected.credential, "turn %d", turn+1)
				bound, ok := p.sessionStore.Get(scopedID, model)
				require.True(t, ok, "successful response must create a client-scoped binding")
				require.Equal(t, firstCredential, bound)
				_, raw := p.sessionStore.Get(sessionID, model)
				require.False(t, raw)
			}
		})
	}
}
