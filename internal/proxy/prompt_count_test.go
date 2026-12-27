package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"weak"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func sampledCount(t *testing.T, body []byte, model string) int {
	t.Helper()
	raw, ok := decodeRequestBody(body)
	require.True(t, ok)
	return estimatePromptTokensBySample(raw, model)
}

func TestPromptEstimateWithoutBody(t *testing.T) {
	cred := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	mistral := &config.CredentialConfig{Name: "m", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.mistral.ai/openai"}
	const marker = 7 // a count no body here has
	sampled := sampledCount(t, releaseTestBody(), releaseTestModel)
	for _, tt := range []struct {
		name  string
		cred  *config.CredentialConfig
		setup func(prx *Proxy, logCtx *RequestLogContext, body []byte)
		want  int
	}{
		{"counted for this body", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, cred, releaseTestModel, body, marker)
		}, marker},
		{"counted for another body of the same size", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, cred, releaseTestModel, bytes.Clone(body), marker)
		}, sampled},
		{"counted for another credential", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, mistral, releaseTestModel, body, marker)
		}, sampled},
		{"counted for another model", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, cred, "gpt-4o", body, marker)
		}, sampled},
		{"counted by the peer", cred, func(_ *Proxy, logCtx *RequestLogContext, _ []byte) {
			logCtx.peerPromptTokens = marker
		}, marker},
		{"not counted", cred, func(*Proxy, *RequestLogContext, []byte) {}, sampled},
	} {
		t.Run(tt.name, func(t *testing.T) {
			prx := releaseTestProxy(true)
			logCtx := &RequestLogContext{Credential: tt.cred}
			body := releaseTestBody()
			tt.setup(prx, logCtx, body)
			prx.setPromptTokensEstimate(logCtx, body, releaseTestModel)
			kept := weak.Make(&body[0])
			body = nil
			runtime.GC()
			runtime.GC()

			assert.Nil(t, kept.Value(), "the estimate must not hold the body")
			assert.Equal(t, tt.want, logCtx.promptTokensEstimate())
			runtime.KeepAlive(logCtx)
		})
	}
}

func TestPromptEstimateOptionOffCountsBody(t *testing.T) {
	prx := releaseTestProxy(false)
	logCtx := &RequestLogContext{Credential: &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}}
	prx.estimateRequestTokens(logCtx, logCtx.Credential, releaseTestModel, releaseTestBody())
	assert.Zero(t, logCtx.promptCount.size)
	prx.setPromptTokensEstimate(logCtx, releaseTestBody(), releaseTestModel)
	assert.Equal(t, estimatePromptTokensForModel(releaseTestBody(), releaseTestModel), logCtx.promptTokensEstimate())
}

func TestReservationRemembersPromptCount(t *testing.T) {
	prx := releaseTestProxy(true)
	first := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	second := &config.CredentialConfig{Name: "b", Type: config.ProviderTypeOpenAI}
	logCtx := &RequestLogContext{}
	body := releaseTestBody()

	tokens, _ := prx.estimateRequestTokens(logCtx, first, releaseTestModel, body)
	assert.True(t, logCtx.promptCount.isFor(first, releaseTestModel, body))
	assert.Equal(t, tokens, logCtx.promptCount.tokens)

	retryBody := bytes.Clone(body)
	prx.estimateRequestTokens(logCtx, second, releaseTestModel, retryBody)
	assert.True(t, logCtx.promptCount.isFor(second, releaseTestModel, retryBody), "a retry's reservation replaces the count")
	assert.False(t, logCtx.promptCount.isFor(first, releaseTestModel, body))
}

func TestAdoptPeerPromptTokens(t *testing.T) {
	for _, tt := range []struct {
		name   string
		peer   bool
		values []string
		want   int
	}{
		{"trusted peer", true, []string{"1234"}, 1234},
		{"not a peer", false, []string{"1234"}, 0},
		{"not a number", true, []string{"many"}, 0},
		{"not positive", true, []string{"-1"}, 0},
		{"absent", true, nil, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			logCtx := &RequestLogContext{IsProxyRequest: tt.peer}
			logCtx.adoptPeerPromptTokens(http.Header{HeaderAIRPromptTokens: tt.values})
			assert.Equal(t, tt.want, logCtx.peerPromptTokens)
		})
	}
}

func TestPromptTokensHeaderReachesOnlyAIRPeers(t *testing.T) {
	const answer = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\ndata: [DONE]\n\n"
	body := bytes.Replace(releaseTestBody(), []byte(`{"model":"`+releaseTestModel+`"`), []byte(`{"model":"gpt-4o","stream":true`), 1)
	counted := strconv.Itoa(sampledCount(t, body, "gpt-4o"))
	for _, tt := range []struct {
		name     string
		credType config.ProviderType
		token    string
		inbound  string
		off      bool
		want     string
	}{
		{"own count to AIR peer", config.ProviderTypeAIR, "client-key", "", false, counted},
		{"own count to provider", config.ProviderTypeOpenAI, "client-key", "", false, ""},
		{"client cannot supply it", config.ProviderTypeAIR, "client-key", "7", false, counted},
		{"client value never relayed", config.ProviderTypeAIR, "client-key", "7", true, ""},
		{"peer count to provider", config.ProviderTypeOpenAI, "master-key", "7", false, ""},
		{"peer count to next AIR peer", config.ProviderTypeAIR, "master-key", "7", false, "7"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := make(chan string, 1)
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				got <- r.Header.Get(HeaderAIRPromptTokens)
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, answer)
			}))
			defer upstream.Close()

			credentials := []config.CredentialConfig{{Name: "c", Type: tt.credType, BaseURL: upstream.URL, APIKey: "provider-key", RPM: 1000, TPM: 100000000}}
			manager := routermodels.New(testhelpers.NewTestLogger(), 100, []config.ModelRPMConfig{{Name: "gpt-4o", Model: "gpt-4o", Credential: "c", RPM: 1000, TPM: 100000000}})
			manager.LoadModelsFromConfig(credentials)
			builder := NewTestProxyBuilder().WithCredentials(credentials...).WithMasterKey("master-key").WithMaxBodySizeMB(16).WithTiktokenEnabled(true)
			builder.config.ModelManager = manager
			prx := builder.Build()
			prx.releaseRequestBody = !tt.off
			prx.LiteLLMDB = &clientAuthTestDB{tokens: map[string]*dbmodels.TokenInfo{"client-key": {Token: "hash"}}}
			prx.keyRateLimitsEnabled = true
			prx.keyRateLimiter = ratelimit.New()
			setTestModelPrice(prx, "gpt-4o", &routermodels.ModelPrice{InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002})

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
			req.Header.Set("Authorization", "Bearer "+tt.token)
			req.Header.Set("Content-Type", "application/json")
			if tt.inbound != "" {
				req.Header.Set(HeaderAIRProxyClient, "1")
				req.Header.Set(HeaderAIRPromptTokens, tt.inbound)
			}
			recorder := httptest.NewRecorder()
			prx.ProxyRequest(recorder, req)

			require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
			assert.Equal(t, tt.want, <-got)
		})
	}
}

func promptHeaderUpstream(t *testing.T, got *string, answer string) *httptest.Server {
	t.Helper()
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		*got = "sent:" + r.Header.Get(HeaderAIRPromptTokens)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, answer)
	}))
	t.Cleanup(upstream.Close)
	return upstream
}

func peerCountRequest(path, body string) *http.Request {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(HeaderAIRProxyClient, "1")
	req.Header.Set(HeaderAIRPromptTokens, "7")
	return req
}

func TestPeerPromptCountDroppedWithStoredHistory(t *testing.T) {
	var got string
	upstream := promptHeaderUpstream(t, &got, `{"id":"r","object":"response","model":"gpt-4","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`)
	cred := proxyCred("peer", upstream.URL, 1)
	cred.Type = config.ProviderTypeAIR
	prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").Build()
	registerTestModel(prx, cred.Name, "gpt-4")
	prx.responseStore = &fakeResponseStore{entry: &responsestore.StoredEntry{
		ResponseID:       "prev",
		CredentialName:   cred.Name,
		AccumulatedInput: json.RawMessage(`[{"role":"user","content":"hello"}]`),
		ResponseJSON:     &responses.Response{ID: "prev", Model: "gpt-4"},
	}}
	for body, want := range map[string]string{
		`{"model":"gpt-4","input":"more"}`:                               "sent:7",
		`{"model":"gpt-4","input":"more","previous_response_id":"prev"}`: "sent:",
	} {
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, peerCountRequest("/v1/responses", body))
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		assert.Equal(t, want, got, body)
	}
}

func TestPeerPromptCountNotSentWithDescribeCall(t *testing.T) {
	var described, answered string
	const answer = `{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
	credentials := []config.CredentialConfig{
		{Name: "vllm", Type: config.ProviderTypeVLLM, BaseURL: promptHeaderUpstream(t, &answered, answer).URL, RPM: 100, TPM: 1000000},
		{Name: "peer", Type: config.ProviderTypeAIR, APIKey: "k", BaseURL: promptHeaderUpstream(t, &described, answer).URL, RPM: 100, TPM: 1000000},
	}
	noVision := false
	manager := routermodels.New(testhelpers.NewTestLogger(), 100, []config.ModelRPMConfig{
		{Name: "glm", Credential: "vllm", RPM: -1, TPM: -1, SupportsVision: &noVision},
		{Name: "qwen-vl", Credential: "peer", RPM: -1, TPM: -1},
	})
	manager.LoadModelsFromConfig(credentials)
	manager.SetCredentials(credentials)
	builder := NewTestProxyBuilder().WithCredentials(credentials...).WithMasterKey("master-key")
	builder.config.ModelManager = manager
	builder.config.VisionFallback = describeFallback()
	prx := builder.Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, peerCountRequest("/v1/chat/completions",
		`{"model":"glm","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"`+visionTestImage+`"}}]}]}`))
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, "sent:", described, "the count is the parent request's")
	assert.Equal(t, "sent:", answered, "a provider never gets it")
}
