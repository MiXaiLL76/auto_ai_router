package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/thoughtsig"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const thoughtSigGeminiChatReply = `{"candidates":[{"content":{"role":"model","parts":[` +
	`{"functionCall":{"name":"lookup","args":{"q":"x"}},"thoughtSignature":"c2lnLWE="}]},"finishReason":"STOP"}],` +
	`"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-3.6-flash"}`

const thoughtSigGeminiChatStream = `data: {"candidates":[{"content":{"role":"model","parts":[` +
	`{"functionCall":{"name":"lookup","args":{"q":"x"}},"thoughtSignature":"c2lnLWE="}]},"finishReason":"STOP"}],` +
	`"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-3.6-flash"}` + "\n\n" +
	"data: [DONE]\n\n"

// thoughtSigGeminiReply builds a response with a chosen thought signature.
func thoughtSigGeminiReply(signature string) string {
	return strings.ReplaceAll(thoughtSigGeminiChatReply, "c2lnLWE=", signature)
}

func thoughtSigGeminiStream(signature string) string {
	return strings.ReplaceAll(thoughtSigGeminiChatStream, "c2lnLWE=", signature)
}

// geminiFunctionCallRequest is a turn replaying a signed function call.
func geminiFunctionCallRequest(model, signature string) string {
	id := converterutil.EncodeToolCallIDWithSignature("call_1", []byte(signature))
	return `{"model":"` + model + `","messages":[` +
		`{"role":"user","content":"look it up"},` +
		`{"role":"assistant","content":null,"tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"lookup","arguments":"{}"}}]},` +
		`{"role":"tool","tool_call_id":"` + id + `","content":"ok"}]}`
}

// TestGeminiThoughtSignature_ChatNonStreamStaysOnIssuingCredential covers the
// core case: a turn replaying a signature goes back to the credential that
// issued it even when another credential of the same platform has better
// priority and the session_id is new.
func TestGeminiThoughtSignature_ChatNonStreamStaysOnIssuingCredential(t *testing.T) {
	for _, tc := range []struct {
		name      string
		streaming bool
	}{
		{"non-stream", false},
		{"stream", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var callsA, callsB atomic.Int32
			signature := "c2lnLWE=" // base64 "sig-a"
			serverA := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				callsA.Add(1)
				if tc.streaming {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, thoughtSigGeminiStream(signature))
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, thoughtSigGeminiReply(signature))
			}))
			defer serverA.Close()
			serverB := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				callsB.Add(1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"other"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`)
			}))
			defer serverB.Close()

			// gem-b has the better priority but starts banned, so the first turn
			// goes to gem-a, which issues the signature.
			credA := config.CredentialConfig{Name: "gem-a", Type: config.ProviderTypeGemini, BaseURL: serverA.URL, APIKey: "key-a", Priority: 2, RPM: -1, TPM: -1}
			credB := config.CredentialConfig{Name: "gem-b", Type: config.ProviderTypeGemini, BaseURL: serverB.URL, APIKey: "key-b", Priority: 1, RPM: -1, TPM: -1}
			prx := NewTestProxyBuilder().WithCredentials(credA, credB).WithMaxProviderRetries(1).WithMasterKey("master-key").Build()
			registerTestModel(prx, credA.Name, "gemini-3.6-flash")
			registerTestModel(prx, credB.Name, "gemini-3.6-flash")
			prx.balancer.AdminBan(credB.Name, "gemini-3.6-flash", time.Minute, "test")

			body := geminiFunctionCallRequest("gemini-3.6-flash", "")
			_ = body
			firstBody := `{"model":"gemini-3.6-flash","stream":` + map[bool]string{true: "true", false: "false"}[tc.streaming] + `,"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}],"messages":[{"role":"user","content":"look it up"}]}`
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(firstBody))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, req)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			require.Equal(t, int32(1), callsA.Load())
			require.Equal(t, int32(0), callsB.Load())
			require.Contains(t, w.Body.String(), converterutil.ThoughtSignatureSeparator, "the signature must reach the client")

			// The signature is now mapped to gem-a. Unban gem-b (better
			// priority) and replay the signed turn with a brand-new session_id.
			prx.balancer.AdminUnban(credB.Name, "gemini-3.6-flash")
			stored, found := prx.thoughtSignatureStore.Get(thoughtsig.Key([]byte("sig-a")))
			require.True(t, found, "the successful response must record the signature")
			assert.Equal(t, "gem-a", stored)

			secondBody := geminiFunctionCallRequest("gemini-3.6-flash", "sig-a")
			if tc.streaming {
				secondBody = strings.Replace(secondBody, `"messages"`, `"stream":true,"messages"`, 1)
			}
			req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(secondBody))
			req2.Header.Set("Authorization", "Bearer master-key")
			req2.Header.Set("Content-Type", "application/json")
			req2.Header.Set("X-Session-ID", "brand-new-session")
			w2 := httptest.NewRecorder()
			prx.ProxyRequest(w2, req2)
			require.Equal(t, http.StatusOK, w2.Code, w2.Body.String())
			assert.Equal(t, int32(2), callsA.Load(), "the signed turn must go to the issuing credential on the first attempt")
			assert.Equal(t, int32(0), callsB.Load(), "the other credential of the same platform must not be tried")
		})
	}
}

// TestGeminiThoughtSignature_ResponsesNonStreamAndStream covers the Responses
// API route on the native Vertex/Gemini converter end to end: the first turn
// issues a signed function call, and the replay of that turn goes to the same
// credential first, in both stream and non-stream mode, with a new session.
func TestGeminiThoughtSignature_ResponsesNonStreamAndStream(t *testing.T) {
	for _, tc := range []struct {
		name      string
		streaming bool
	}{
		{"non-stream", false},
		{"stream", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var callsA, callsB atomic.Int32
			signature := "sig-a"
			serverA := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				callsA.Add(1)
				if tc.streaming {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = io.WriteString(w, thoughtSigGeminiStream("c2lnLWE="))
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, thoughtSigGeminiReply("c2lnLWE="))
			}))
			defer serverA.Close()
			serverB := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				callsB.Add(1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"other"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}}`)
			}))
			defer serverB.Close()

			// gem-b has the better priority but starts banned, so the first turn
			// goes to gem-a, which issues the signature.
			credA := config.CredentialConfig{Name: "gem-a", Type: config.ProviderTypeGemini, BaseURL: serverA.URL, APIKey: "key-a", Priority: 2, RPM: -1, TPM: -1}
			credB := config.CredentialConfig{Name: "gem-b", Type: config.ProviderTypeGemini, BaseURL: serverB.URL, APIKey: "key-b", Priority: 1, RPM: -1, TPM: -1}
			prx := NewTestProxyBuilder().WithCredentials(credA, credB).WithMaxProviderRetries(1).WithMasterKey("master-key").Build()
			registerTestModel(prx, credA.Name, "gemini-3.6-flash")
			registerTestModel(prx, credB.Name, "gemini-3.6-flash")
			prx.balancer.AdminBan(credB.Name, "gemini-3.6-flash", time.Minute, "test")

			firstBody := `{"model":"gemini-3.6-flash","stream":` + map[bool]string{true: "true", false: "false"}[tc.streaming] + `,"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}],"input":[{"role":"user","content":"look it up"}]}`
			req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(firstBody))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, req)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			require.Equal(t, int32(1), callsA.Load())
			require.Equal(t, int32(0), callsB.Load())
			callID := extractCallID(t, w.Body.String())
			require.Contains(t, callID, converterutil.ThoughtSignatureSeparator, "the call_id must carry the signature")

			// Unban gem-b (better priority) and replay the signed turn with a
			// new session: it must still go to gem-a first.
			prx.balancer.AdminUnban(credB.Name, "gemini-3.6-flash")
			stored, found := prx.thoughtSignatureStore.Get(thoughtsig.Key([]byte(signature)))
			require.True(t, found, "the successful response must record the signature")
			assert.Equal(t, "gem-a", stored)

			secondBody := `{"model":"gemini-3.6-flash","stream":` + map[bool]string{true: "true", false: "false"}[tc.streaming] + `,"input":[` +
				`{"role":"user","content":"look it up"},` +
				`{"type":"function_call","call_id":"` + callID + `","name":"lookup","arguments":"{}"},` +
				`{"type":"function_call_output","call_id":"` + callID + `","output":"ok"}]}`
			req2 := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(secondBody))
			req2.Header.Set("Authorization", "Bearer master-key")
			req2.Header.Set("Content-Type", "application/json")
			req2.Header.Set("X-Session-ID", "brand-new-session")
			w2 := httptest.NewRecorder()
			prx.ProxyRequest(w2, req2)
			require.Equal(t, http.StatusOK, w2.Code, w2.Body.String())
			assert.Equal(t, int32(2), callsA.Load(), "signed Responses turn goes to the issuing credential first")
			assert.Equal(t, int32(0), callsB.Load())
		})
	}
}

// extractCallID reads the first call_id a Responses body (JSON or SSE) carries.
func extractCallID(t *testing.T, body string) string {
	t.Helper()
	const marker = `"call_id":"`
	idx := strings.Index(body, marker)
	require.GreaterOrEqual(t, idx, 0, "no call_id in response: %s", body)
	rest := body[idx+len(marker):]
	end := strings.IndexByte(rest, '"')
	require.Greater(t, end, 0)
	return rest[:end]
}

// TestGeminiThoughtSignature_ProjectThenPlatformFallback covers the cascade
// within one platform and proves the other platform is never attempted.
func TestGeminiThoughtSignature_ProjectThenPlatformFallback(t *testing.T) {
	var callsP1, callsP2, callsGemini atomic.Int32
	signature := "sig-a"

	// One test server stands in for every Google host: Vertex URLs differ by
	// project in the path, the Gemini API calls by API key header.
	router := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"access_token":"vertex-token","token_type":"Bearer","expires_in":3600}`)
			return
		}
		switch {
		case strings.Contains(r.URL.Path, "/projects/p1/"):
			callsP1.Add(1)
		case strings.Contains(r.URL.Path, "/projects/p2/"):
			callsP2.Add(1)
		default:
			t.Errorf("unexpected Vertex path %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, thoughtSigGeminiReply("c2lnLWE="))
	}))
	defer router.Close()
	geminiServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		callsGemini.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, thoughtSigGeminiReply("c2lnLWE="))
	}))
	defer geminiServer.Close()

	creds := []config.CredentialConfig{
		{Name: "vertex-p1-a", Type: config.ProviderTypeVertexAI, BaseURL: "http://vertex.invalid", ProjectID: "p1", Location: "global", CredentialsJSON: fakeServiceAccountJSON(t, router.URL+"/token"), Priority: 1, RPM: -1, TPM: -1},
		{Name: "vertex-p1-b", Type: config.ProviderTypeVertexAI, BaseURL: "http://vertex.invalid", ProjectID: "p1", Location: "global", CredentialsJSON: fakeServiceAccountJSON(t, router.URL+"/token"), Priority: 2, RPM: -1, TPM: -1},
		{Name: "vertex-p2", Type: config.ProviderTypeVertexAI, BaseURL: "http://vertex.invalid", ProjectID: "p2", Location: "global", CredentialsJSON: fakeServiceAccountJSON(t, router.URL+"/token"), Priority: 3, RPM: -1, TPM: -1},
		// The Gemini API credential has the best priority: a signed turn must
		// still not move to it.
		{Name: "gemini-1", Type: config.ProviderTypeGemini, BaseURL: geminiServer.URL, APIKey: "key-1", Priority: 0, RPM: -1, TPM: -1},
	}
	prx := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(1).WithMasterKey("master-key").Build()
	for _, cred := range creds {
		registerTestModel(prx, cred.Name, "gemini-3.6-flash")
	}
	target, err := url.Parse(router.URL)
	require.NoError(t, err)
	prx.client = &http.Client{Transport: rewriteHostTransport{target: target}}

	prx.thoughtSignatureStore.Set(thoughtsig.Key([]byte(signature)), "vertex-p1-a")
	secondBody := geminiFunctionCallRequest("gemini-3.6-flash", signature)
	send := func() *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(secondBody))
		req.Header.Set("Authorization", "Bearer master-key")
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, req)
		return w
	}

	w := send()
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), callsP1.Load(), "the issuing credential serves the turn")
	assert.Equal(t, int32(0), callsP2.Load())
	assert.Equal(t, int32(0), callsGemini.Load(), "the other platform must never be attempted")

	// Owner banned: p1's other credential serves.
	prx.balancer.AdminBan("vertex-p1-a", "gemini-3.6-flash", time.Minute, "test")
	w = send()
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(2), callsP1.Load(), "another credential of the issuing project serves")
	assert.Equal(t, int32(0), callsP2.Load())
	assert.Equal(t, int32(0), callsGemini.Load())

	// Whole project banned: another project of the same platform serves.
	prx.balancer.AdminBan("vertex-p1-b", "gemini-3.6-flash", time.Minute, "test")
	w = send()
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), callsP2.Load(), "another project of the same platform serves")
	assert.Equal(t, int32(0), callsGemini.Load())

	// Whole platform banned: the request fails with the ordinary
	// no-credentials status (429, the pool is momentarily over its limit)
	// without touching the Gemini API credential.
	prx.balancer.AdminBan("vertex-p2", "gemini-3.6-flash", time.Minute, "test")
	w = send()
	assert.Equal(t, http.StatusTooManyRequests, w.Code)
	assert.Equal(t, int32(0), callsGemini.Load(), "no cross-platform attempt on a signed turn")
}

func TestGeminiThoughtSignature_UnknownSignatureRoutedAsBefore(t *testing.T) {
	var calls atomic.Int32
	server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, thoughtSigGeminiChatReply)
	}))
	defer server.Close()
	cred := config.CredentialConfig{Name: "gem", Type: config.ProviderTypeGemini, BaseURL: server.URL, APIKey: "key", RPM: -1, TPM: -1}
	prx := NewTestProxyBuilder().WithCredentials(cred).Build()
	registerTestModel(prx, cred.Name, "gemini-3.6-flash")

	body := geminiFunctionCallRequest("gemini-3.6-flash", "never-seen")
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), calls.Load())
	// An unknown signature is routed as before: the ordinary selection ran.
	assert.True(t, prx.thoughtSignatureStore.Len() >= 1)
}

// TestGeminiThoughtSignature_UnaffectedByNonGemini verifies that a signature
// owned by a non-Gemini credential is ignored (routed as before).
func TestGeminiThoughtSignature_UnaffectedByNonGemini(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://openai.invalid", APIKey: "k", RPM: -1, TPM: -1}).
		Build()
	prx.thoughtSignatureStore.Set(thoughtsig.Key([]byte("sig")), "openai")
	logCtx := &RequestLogContext{Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil), Scope: scope.AdminContext()}
	assert.Nil(t, prx.geminiThoughtSignatureRoute(logCtx.Request, logCtx, []byte(geminiFunctionCallRequest("m", "sig"))))
}

func TestThoughtSignaturePlatforms(t *testing.T) {
	assert.Equal(t, config.ProviderTypeVertexAI, geminiThoughtSignaturePlatform(&config.CredentialConfig{Type: config.ProviderTypeVertexAI}))
	assert.Equal(t, config.ProviderTypeGemini, geminiThoughtSignaturePlatform(&config.CredentialConfig{Type: config.ProviderTypeGemini}))
	assert.Equal(t, config.ProviderType(""), geminiThoughtSignaturePlatform(&config.CredentialConfig{Type: config.ProviderTypeOpenAI}))
	assert.Equal(t, config.ProviderType(""), geminiThoughtSignaturePlatform(&config.CredentialConfig{Type: config.ProviderTypeCometAPI, GoogleProtocol: true}))
	assert.Equal(t, "proj-1", geminiThoughtSignatureProject(&config.CredentialConfig{Type: config.ProviderTypeVertexAI, ProjectID: "proj-1"}))
	assert.Equal(t, "key-1", geminiThoughtSignatureProject(&config.CredentialConfig{Type: config.ProviderTypeGemini, APIKey: "key-1"}))
}

// TestGeminiThoughtSignature_RetryStaysWithinPlatform proves the retry cascade
// of a signed turn: a failing owner is replayed on the backup credential of
// the same project, then on another project of the same platform — never on
// the other platform, even when that credential has the best priority.
func TestGeminiThoughtSignature_RetryStaysWithinPlatform(t *testing.T) {
	var callsP1, callsP2, callsGemini atomic.Int32
	signature := "sig-a"

	router := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"access_token":"vertex-token","token_type":"Bearer","expires_in":3600}`)
			return
		}
		switch {
		case strings.Contains(r.URL.Path, "/projects/p1/"):
			callsP1.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = io.WriteString(w, `{"error":{"message":"upstream failed"}}`)
		case strings.Contains(r.URL.Path, "/projects/p2/"):
			callsP2.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, thoughtSigGeminiReply("c2lnLWE="))
		default:
			t.Errorf("unexpected Vertex path %s", r.URL.Path)
		}
	}))
	defer router.Close()
	geminiServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		callsGemini.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, thoughtSigGeminiReply("c2lnLWE="))
	}))
	defer geminiServer.Close()

	creds := []config.CredentialConfig{
		{Name: "vertex-p1-a", Type: config.ProviderTypeVertexAI, BaseURL: "http://vertex.invalid", ProjectID: "p1", Location: "global", CredentialsJSON: fakeServiceAccountJSON(t, router.URL+"/token"), Priority: 1, RPM: -1, TPM: -1},
		{Name: "vertex-p1-b", Type: config.ProviderTypeVertexAI, BaseURL: "http://vertex.invalid", ProjectID: "p1", Location: "global", CredentialsJSON: fakeServiceAccountJSON(t, router.URL+"/token"), Priority: 2, RPM: -1, TPM: -1},
		{Name: "vertex-p2", Type: config.ProviderTypeVertexAI, BaseURL: "http://vertex.invalid", ProjectID: "p2", Location: "global", CredentialsJSON: fakeServiceAccountJSON(t, router.URL+"/token"), Priority: 3, RPM: -1, TPM: -1},
		{Name: "gemini-1", Type: config.ProviderTypeGemini, BaseURL: geminiServer.URL, APIKey: "key-1", Priority: 0, RPM: -1, TPM: -1},
	}
	prx := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(2).WithMasterKey("master-key").Build()
	for _, cred := range creds {
		registerTestModel(prx, cred.Name, "gemini-3.6-flash")
	}
	target, err := url.Parse(router.URL)
	require.NoError(t, err)
	prx.client = &http.Client{Transport: rewriteHostTransport{target: target}}

	prx.thoughtSignatureStore.Set(thoughtsig.Key([]byte(signature)), "vertex-p1-a")
	body := geminiFunctionCallRequest("gemini-3.6-flash", signature)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(2), callsP1.Load(), "both credentials of the issuing project were tried before widening")
	assert.Equal(t, int32(1), callsP2.Load(), "another project of the same platform served")
	assert.Equal(t, int32(0), callsGemini.Load(), "the other platform must never be attempted")
}
