package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/require"
)

const releaseBodySize = 2 << 20

func releaseBodyRequest(path, token, history string, image bool) *http.Request {
	field := "messages"
	if path == "/v1/responses" {
		field = "input"
	}
	content := `"` + strings.Repeat("x ", releaseBodySize/2) + `"`
	if image {
		content = `[{"type":"image_url","image_url":{"url":"data:image/png;base64,` + strings.Repeat("AAAA", releaseBodySize/4) + `"}}]`
	}
	body := []byte(`{"model":"gpt-4o","stream":true,"max_tokens":10,"` + field + `":[` + history + `{"role":"user","content":` + content + `}]}`)
	req := httptest.NewRequest(http.MethodPost, path, &droppingReader{buf: body})
	req.ContentLength = int64(len(body))
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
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
	// ProMan refuses it before anything is sent.
	const serverToolTurn = `{"role":"user","content":"q"},{"role":"assistant","content":[{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"q"}}]},`
	chat := []string{"/v1/chat/completions"}
	all := []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"}
	for _, tc := range []struct {
		name     string
		credType config.ProviderType
		token    string
		failing  config.ProviderType // a credential that answers 503 first, "c" is then the fallback
		history  string              // messages before the large one
		restart  bool                // the first attempt loops in its reasoning
		off      bool
		loopGate bool
		image    bool
		delta    string
		paths    []string
		held     bool
	}{
		{name: "client key to provider", credType: config.ProviderTypeOpenAI, token: "client-key", delta: answerChunk, paths: all},
		{name: "client key to AIR peer", credType: config.ProviderTypeAIR, token: "client-key", delta: answerChunk, paths: chat},
		{name: "inline image", credType: config.ProviderTypeOpenAI, token: "client-key", image: true, delta: answerChunk, paths: chat},
		{name: "fallback after a loop-gated provider", credType: config.ProviderTypeAIR, failing: config.ProviderTypeVLLM, loopGate: true, token: "client-key", delta: answerChunk, paths: chat},
		{name: "fallback after provider", credType: config.ProviderTypeAIR, failing: config.ProviderTypeOpenAI, token: "client-key", delta: answerChunk, paths: all},
		{name: "fallback after AIR peer", credType: config.ProviderTypeAIR, failing: config.ProviderTypeAIR, token: "client-key", delta: answerChunk, paths: chat},
		{name: "fallback for an unsupported request", credType: config.ProviderTypeAIR, failing: config.ProviderTypeProMan, history: serverToolTurn, token: "client-key", delta: answerChunk, paths: chat},
		{name: "fallback, option off", credType: config.ProviderTypeAIR, failing: config.ProviderTypeOpenAI, token: "client-key", off: true, delta: answerChunk, paths: chat, held: true},
		{name: "master key, nothing counted yet", credType: config.ProviderTypeOpenAI, token: "master-key", delta: answerChunk, paths: chat},
		{name: "loop gate, answer started", credType: config.ProviderTypeVLLM, token: "client-key", loopGate: true, delta: answerChunk, paths: chat},
		{name: "loop gate, answer started after a restart", credType: config.ProviderTypeVLLM, token: "client-key", loopGate: true, restart: true, delta: answerChunk, paths: chat},
		{name: "loop gate, still reasoning", credType: config.ProviderTypeVLLM, token: "client-key", loopGate: true, delta: reasoningChunk, paths: chat, held: true},
		{name: "option off", credType: config.ProviderTypeOpenAI, token: "client-key", off: true, delta: answerChunk, paths: chat, held: true},
	} {
		for _, path := range tc.paths {
			t.Run(tc.name+" "+path, func(t *testing.T) {
				credType := tc.credType
				release, answering := make(chan struct{}), make(chan struct{})
				var requests atomic.Int32
				upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					if requests.Add(1) == 1 && tc.restart {
						writeLoopGateEndless(w, r, "looping")
						return
					}
					w.Header().Set("Content-Type", "text/event-stream")
					close(answering)
					_, _ = io.WriteString(w, "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{"+tc.delta+"}}]}\n\n")
					w.(http.Flusher).Flush()
					<-release
					_, _ = io.WriteString(w, "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\ndata: [DONE]\n\n")
				}))
				defer upstream.Close()

				credentials := []config.CredentialConfig{{Name: "c", Type: credType, BaseURL: upstream.URL, APIKey: "provider-key", RPM: 1000, TPM: 100000000}}
				limits := []config.ModelRPMConfig{{Name: "gpt-4o", Model: "gpt-4o", Credential: "c", RPM: 1000, TPM: 100000000}}
				var failed atomic.Int32
				if tc.failing != "" {
					failing := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						_, _ = io.Copy(io.Discard, r.Body)
						failed.Add(1)
						w.WriteHeader(http.StatusServiceUnavailable)
					}))
					defer failing.Close()
					credentials[0].IsFallback = true
					credentials = append(credentials, config.CredentialConfig{Name: "failing", Type: tc.failing, BaseURL: failing.URL, APIKey: "provider-key", RPM: 1000, TPM: 100000000})
					limits = append(limits, config.ModelRPMConfig{Name: "gpt-4o", Model: "gpt-4o", Credential: "failing", RPM: 1000, TPM: 100000000})
				}
				manager := routermodels.New(testhelpers.NewTestLogger(), 100, limits)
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
				before := liveHeap()
				done := make(chan struct{})
				go func() {
					prx.ProxyRequest(recorder, releaseBodyRequest(path, tc.token, tc.history, tc.image))
					close(done)
				}()
				select {
				case <-answering:
				case <-done:
					t.Fatalf("no upstream request: %d %s", recorder.Code, recorder.Body.String())
				}
				select {
				case <-recorder.started:
				case <-time.After(10 * time.Second):
					close(release)
					t.Fatal("the answer did not reach the client")
				}
				during := liveHeap()
				// The transport drops its reader just after the last byte is sent.
				for i := 0; !tc.held && i < 50 && during > before+releaseBodySize/2; i++ {
					time.Sleep(20 * time.Millisecond)
					during = liveHeap()
				}
				close(release)
				<-done
				after := liveHeap()

				require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
				require.Equal(t, tc.failing != "" && tc.history == "", failed.Load() > 0, "the fallback answers after a failure")
				t.Logf("live heap during the stream %d KB, after %d KB", during>>10, after>>10)
				held := int64(during)-int64(after) > releaseBodySize/2
				require.Equal(t, tc.held, held, "request body held while the response streams")
			})
		}
	}
}
