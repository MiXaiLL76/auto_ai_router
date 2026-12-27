package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/require"
)

const releaseBodySize = 16 << 20

func releaseBodyRequest(path, token, peer string) *http.Request {
	field := "messages"
	if path == "/v1/responses" {
		field = "input"
	}
	body := []byte(`{"model":"gpt-4o","stream":true,"max_tokens":10,"` + field + `":[{"role":"user","content":"` + strings.Repeat("x ", releaseBodySize/2) + `"}]}`)
	req := httptest.NewRequest(http.MethodPost, path, &droppingReader{buf: body})
	req.ContentLength = int64(len(body))
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	if peer != "" {
		req.Header.Set(HeaderAIRProxyClient, "1")
		req.Header.Set(HeaderAIRPromptTokens, peer)
	}
	return req
}

// firstWriteRecorder closes started when the client gets its first bytes.
type firstWriteRecorder struct {
	*httptest.ResponseRecorder
	once    sync.Once
	started chan struct{}
}

func (r *firstWriteRecorder) Write(b []byte) (int, error) {
	r.once.Do(func() { close(r.started) })
	return r.ResponseRecorder.Write(b)
}

func liveHeap() uint64 {
	var m runtime.MemStats
	runtime.GC()
	runtime.GC()
	runtime.ReadMemStats(&m)
	return m.HeapAlloc
}

func TestStreamingReleasesRequestBody(t *testing.T) {
	const answerChunk, reasoningChunk = `"content":"hi"`, `"reasoning_content":"hm"`
	chat := []string{"/v1/chat/completions"}
	all := []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"}
	for _, tc := range []struct {
		name     string
		credType config.ProviderType
		token    string
		peer     string // Air-Prompt-Tokens of a sending AIR peer
		off      bool
		loopGate bool
		delta    string
		paths    []string
		held     bool
	}{
		{name: "client key to provider", credType: config.ProviderTypeOpenAI, token: "client-key", delta: answerChunk, paths: all},
		{name: "client key to AIR peer", credType: config.ProviderTypeAIR, token: "client-key", delta: answerChunk, paths: all},
		{name: "from AIR peer", credType: config.ProviderTypeOpenAI, token: "master-key", peer: "4000000", delta: answerChunk, paths: all},
		{name: "master key, nothing counted yet", credType: config.ProviderTypeOpenAI, token: "master-key", delta: answerChunk, paths: all},
		{name: "loop gate, answer started", credType: config.ProviderTypeVLLM, token: "client-key", loopGate: true, delta: answerChunk, paths: chat},
		{name: "loop gate, still reasoning", credType: config.ProviderTypeVLLM, token: "client-key", loopGate: true, delta: reasoningChunk, paths: chat, held: true},
		{name: "option off", credType: config.ProviderTypeOpenAI, token: "client-key", off: true, delta: answerChunk, paths: all, held: true},
	} {
		for _, path := range tc.paths {
			t.Run(tc.name+" "+path, func(t *testing.T) {
				credType := tc.credType
				release := make(chan struct{})
				upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{"+tc.delta+"}}]}\n\n")
					w.(http.Flusher).Flush()
					<-release
					_, _ = io.WriteString(w, "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\ndata: [DONE]\n\n")
				}))
				defer upstream.Close()

				credentials := []config.CredentialConfig{{Name: "c", Type: credType, BaseURL: upstream.URL, APIKey: "provider-key", RPM: 1000, TPM: 100000000}}
				manager := routermodels.New(testhelpers.NewTestLogger(), 100, []config.ModelRPMConfig{{Name: "gpt-4o", Model: "gpt-4o", Credential: "c", RPM: 1000, TPM: 100000000}})
				manager.LoadModelsFromConfig(credentials)
				builder := NewTestProxyBuilder().
					WithCredentials(credentials...).
					WithMasterKey("master-key").
					WithMaxBodySizeMB(256).
					WithTiktokenEnabled(true)
				builder.config.ModelManager = manager
				prx := builder.Build()
				prx.releaseRequestBody = !tc.off
				if tc.loopGate {
					prx.loopGate.Mode = config.LoopGateEnforce
				}
				prx.LiteLLMDB = &clientAuthTestDB{tokens: map[string]*dbmodels.TokenInfo{"client-key": {Token: "hash"}}}
				prx.keyRateLimitsEnabled = true
				prx.keyRateLimiter = ratelimit.New()
				setTestModelPrice(prx, "gpt-4o", &routermodels.ModelPrice{InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002})

				recorder := &firstWriteRecorder{ResponseRecorder: httptest.NewRecorder(), started: make(chan struct{})}
				done := make(chan struct{})
				go func() {
					prx.ProxyRequest(recorder, releaseBodyRequest(path, tc.token, tc.peer))
					close(done)
				}()
				select {
				case <-recorder.started:
				case <-done:
					t.Fatalf("no upstream request: %d %s", recorder.Code, recorder.Body.String())
				}
				during := liveHeap()
				// The transport drops its reader just after the last byte is sent.
				for i := 0; !tc.held && i < 50 && during > releaseBodySize; i++ {
					time.Sleep(20 * time.Millisecond)
					during = liveHeap()
				}
				close(release)
				<-done
				after := liveHeap()

				require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
				t.Logf("live heap during the stream %d MB, after %d MB", during>>20, after>>20)
				held := int64(during)-int64(after) > releaseBodySize/2
				require.Equal(t, tc.held, held, "request body held while the response streams")
			})
		}
	}
}
