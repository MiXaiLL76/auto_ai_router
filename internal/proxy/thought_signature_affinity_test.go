package proxy

import (
	"encoding/base64"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/thoughtsig"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLocalThoughtSignatureStore_TTL(t *testing.T) {
	now := time.Date(2026, 12, 24, 12, 0, 0, 0, time.UTC)
	store := newLocalThoughtSignatureStore(time.Hour)
	store.now = func() time.Time { return now }

	store.Set("key-1", "cred-a")
	cred, ok := store.Get("key-1")
	require.True(t, ok)
	assert.Equal(t, "cred-a", cred)

	now = now.Add(time.Hour + time.Second)
	_, ok = store.Get("key-1")
	assert.False(t, ok, "expired signature mapping must not route")
	assert.Equal(t, 0, store.Len())
}

func TestRedisThoughtSignatureStore_SharedBetweenReplicas(t *testing.T) {
	kv := newFakeSessionKV()
	a := newRedisThoughtSignatureStoreWithKV(kv, "ru02:", time.Hour, nil)
	b := newRedisThoughtSignatureStoreWithKV(kv, "ru02:", time.Hour, nil)

	a.Set("key-1", "cred-a")
	cred, ok := b.Get("key-1")
	require.True(t, ok)
	assert.Equal(t, "cred-a", cred)
}

func TestRedisThoughtSignatureStore_FallsBackToLocal(t *testing.T) {
	kv := newFakeSessionKV()
	store := newRedisThoughtSignatureStoreWithKV(kv, "ru02:", time.Hour, nil)
	store.Set("key-1", "cred-a")
	kv.setFail(true)
	cred, ok := store.Get("key-1")
	require.True(t, ok, "with Redis down the replica-local copy answers")
	assert.Equal(t, "cred-a", cred)
}

// geminiThoughtSignatureCreds builds two Vertex projects (backup credentials
// in p1, one in p2) and one Gemini API credential.
func geminiThoughtSignatureCreds(vertexP1, geminiAPI string) []config.CredentialConfig {
	return []config.CredentialConfig{
		{Name: "vertex-p1-a", Type: config.ProviderTypeVertexAI, BaseURL: vertexP1, ProjectID: "p1", Location: "global", CredentialsJSON: "{}", RPM: -1, TPM: -1},
		{Name: "vertex-p1-b", Type: config.ProviderTypeVertexAI, BaseURL: vertexP1, ProjectID: "p1", Location: "global", CredentialsJSON: "{}", RPM: -1, TPM: -1},
		{Name: "vertex-p2", Type: config.ProviderTypeVertexAI, BaseURL: vertexP1, ProjectID: "p2", Location: "global", CredentialsJSON: "{}", RPM: -1, TPM: -1},
		{Name: "gemini-1", Type: config.ProviderTypeGemini, BaseURL: geminiAPI, APIKey: "key-1", RPM: -1, TPM: -1},
	}
}

func TestSelectCredentialByThoughtSignature_OwnerFirstRegardlessOfPriority(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(geminiThoughtSignatureCreds("http://vertex.invalid", "http://gemini.invalid")...).
		WithMasterKey("master-key").
		Build()
	for _, name := range []string{"vertex-p1-a", "vertex-p1-b", "vertex-p2", "gemini-1"} {
		registerTestModel(prx, name, "gemini-3.6-flash")
	}
	// Make the issuing credential the lowest priority so only affinity picks it.
	prx.balancer.AdminBan("vertex-p1-b", "gemini-3.6-flash", time.Minute, "test")
	signature := []byte("owner-sig")
	prx.thoughtSignatureStore.Set(thoughtsig.Key(signature), "vertex-p1-b")
	prx.balancer.AdminUnban("vertex-p1-b", "gemini-3.6-flash")

	require.NotNil(t, prx.thoughtSignatureStore)
	prx.thoughtSignatureStore.Set(thoughtsig.Key(signature), "vertex-p1-a")

	body := []byte(`{"model":"gemini-3.6-flash","messages":[{"role":"assistant","tool_calls":[{"id":"` +
		converterutil.EncodeToolCallIDWithSignature("call_1", signature) +
		`","type":"function","function":{"name":"f","arguments":"{}"}}]}]}`)
	logCtx := &RequestLogContext{Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil), Scope: scope.AdminContext()}
	route := prx.geminiThoughtSignatureRoute(logCtx.Request, logCtx, body)
	require.NotNil(t, route)
	exclude := map[string]bool{}
	cred, err := prx.pickThoughtSignatureCredential("gemini-3.6-flash", exclude, logCtx, route)
	require.NoError(t, err)
	assert.Equal(t, "vertex-p1-a", cred.Name)
	assert.Equal(t, CredentialRoutingThoughtSignatureOwner, logCtx.CredentialRoutingReason)
}

func TestSelectCredentialByThoughtSignature_ProjectThenPlatformNoCrossPlatform(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(geminiThoughtSignatureCreds("http://vertex.invalid", "http://gemini.invalid")...).
		WithMasterKey("master-key").
		Build()
	for _, name := range []string{"vertex-p1-a", "vertex-p1-b", "vertex-p2", "gemini-1"} {
		registerTestModel(prx, name, "gemini-3.6-flash")
	}
	owner := prx.balancer.CredentialByName("vertex-p1-a")
	route := &geminiSignatureRoute{owner: owner.Name, platform: owner.Type, project: owner.ProjectID}
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	logCtx := &RequestLogContext{Request: request, Scope: scope.AdminContext()}

	// Owner banned: another credential of the same project goes next.
	prx.balancer.AdminBan("vertex-p1-a", "gemini-3.6-flash", time.Minute, "test")
	cred, err := prx.pickThoughtSignatureCredential("gemini-3.6-flash", map[string]bool{}, logCtx, route)
	require.NoError(t, err)
	assert.Equal(t, "vertex-p1-b", cred.Name)
	assert.Equal(t, CredentialRoutingThoughtSignatureProject, logCtx.CredentialRoutingReason)

	// The whole project banned: another project of the same platform, never Gemini API.
	prx.balancer.AdminBan("vertex-p1-b", "gemini-3.6-flash", time.Minute, "test")
	logCtx.CredentialRoutingReason = ""
	cred, err = prx.pickThoughtSignatureCredential("gemini-3.6-flash", map[string]bool{}, logCtx, route)
	require.NoError(t, err)
	assert.Equal(t, "vertex-p2", cred.Name)
	assert.Equal(t, CredentialRoutingThoughtSignaturePlatform, logCtx.CredentialRoutingReason)

	// The whole platform unavailable: an error, never the other platform.
	prx.balancer.AdminBan("vertex-p2", "gemini-3.6-flash", time.Minute, "test")
	_, err = prx.pickThoughtSignatureCredential("gemini-3.6-flash", map[string]bool{}, logCtx, route)
	require.Error(t, err)
}

func TestSelectCredentialByThoughtSignature_GeminiAPIProjectIsTheKey(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(
			config.CredentialConfig{Name: "gem-a", Type: config.ProviderTypeGemini, BaseURL: "http://gemini.invalid", APIKey: "key-a", RPM: -1, TPM: -1},
			config.CredentialConfig{Name: "gem-a2", Type: config.ProviderTypeGemini, BaseURL: "http://gemini.invalid", APIKey: "key-a", RPM: -1, TPM: -1},
			config.CredentialConfig{Name: "gem-b", Type: config.ProviderTypeGemini, BaseURL: "http://gemini.invalid", APIKey: "key-b", RPM: -1, TPM: -1},
		).
		Build()
	for _, name := range []string{"gem-a", "gem-a2", "gem-b"} {
		registerTestModel(prx, name, "gemini-3.6-flash")
	}
	route := &geminiSignatureRoute{owner: "gem-a", platform: config.ProviderTypeGemini, project: "key-a"}
	logCtx := &RequestLogContext{Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil), Scope: scope.AdminContext()}

	prx.balancer.AdminBan("gem-a", "gemini-3.6-flash", time.Minute, "test")
	cred, err := prx.pickThoughtSignatureCredential("gemini-3.6-flash", map[string]bool{}, logCtx, route)
	require.NoError(t, err)
	assert.Equal(t, "gem-a2", cred.Name)
}

func TestGeminiThoughtSignatureRoute_UnknownOrNonGemini(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(geminiThoughtSignatureCreds("http://vertex.invalid", "http://gemini.invalid")...).
		Build()
	logCtx := &RequestLogContext{Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)}

	unknown := converterutil.EncodeToolCallIDWithSignature("call_1", []byte("unknown-sig"))
	body := []byte(`{"messages":[{"role":"assistant","tool_calls":[{"id":"` + unknown + `","type":"function","function":{"name":"f","arguments":"{}"}}]}]}`)
	assert.Nil(t, prx.geminiThoughtSignatureRoute(logCtx.Request, logCtx, body), "an unknown signature is routed as before")
	assert.Nil(t, prx.geminiThoughtSignatureRoute(logCtx.Request, logCtx, []byte(`{"messages":[{"role":"user","content":"hi"}]}`)))
}

func TestLatestThoughtSignatureExtractsBase64ProviderFields(t *testing.T) {
	// Sanity check that the extraction helper is wired to the constant the proxy uses.
	sig := []byte("sig")
	encoded := base64.StdEncoding.EncodeToString(sig)
	latest := thoughtsig.Latest([]byte(`{"messages":[{"provider_specific_fields":{"thought_signature":"` + encoded + `"}}]}`))
	require.NotNil(t, latest)
	assert.Equal(t, sig, latest.Value)
}

// A failed owner must not be picked again for the next attempt: the retry goes
// to another eligible credential of the same project, even when the owner is
// not yet in the caller's exclusion map.
func TestGeminiThoughtSignature_RetryExcludesFailedCredential(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(geminiThoughtSignatureCreds("http://vertex.invalid", "http://gemini.invalid")...).
		Build()
	for _, name := range []string{"vertex-p1-a", "vertex-p1-b", "vertex-p2", "gemini-1"} {
		registerTestModel(prx, name, "gemini-3.6-flash")
	}
	owner := prx.balancer.CredentialByName("vertex-p1-a")
	route := &geminiSignatureRoute{owner: owner.Name, platform: owner.Type, project: owner.ProjectID}
	logCtx := &RequestLogContext{Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil), Scope: scope.AdminContext()}

	cred, err := route.nextRetry(prx, "gemini-3.6-flash", owner, map[string]bool{}, logCtx)
	require.NoError(t, err)
	assert.Equal(t, "vertex-p1-b", cred.Name, "the failed owner must be excluded from its own retry")
}

// A conversation that carries Gemini signatures but switches to a model the
// Gemini platform does not serve is routed normally (200), not pinned to the
// signature's platform.
func TestGeminiThoughtSignature_ModelServedOnlyByOtherPlatform(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithCredentials(
			config.CredentialConfig{Name: "gem", Type: config.ProviderTypeGemini, BaseURL: "http://gemini.invalid", APIKey: "key-a", RPM: -1, TPM: -1},
			config.CredentialConfig{Name: "claude", Type: config.ProviderTypeAnthropic, BaseURL: "http://anthropic.invalid", APIKey: "key-b", RPM: -1, TPM: -1},
		).
		Build()
	registerTestModel(prx, "gem", "gemini-3.6-flash")
	registerTestModel(prx, "claude", "claude-sonnet-5")
	prx.thoughtSignatureStore.Set(thoughtsig.Key([]byte("sig-a")), "gem")

	logCtx := &RequestLogContext{
		Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil),
		ModelID: "claude-sonnet-5",
		Scope:   scope.AdminContext(),
	}
	assert.Nil(t, prx.geminiThoughtSignatureRoute(logCtx.Request, logCtx, []byte(geminiFunctionCallRequest("claude-sonnet-5", "sig-a"))),
		"a model the Gemini platform does not serve keeps ordinary selection")

	logCtx.ModelID = "gemini-3.6-flash"
	assert.NotNil(t, prx.geminiThoughtSignatureRoute(logCtx.Request, logCtx, []byte(geminiFunctionCallRequest("gemini-3.6-flash", "sig-a"))),
		"a model the Gemini platform serves is pinned to the signature's platform")
}

// Signatures are deduplicated and written in one batch, not one Redis round
// trip per signature.
func TestRedisThoughtSignatureStore_SetManyIsOneCall(t *testing.T) {
	kv := newFakeSessionKV()
	store := newRedisThoughtSignatureStoreWithKV(kv, "ru02:", time.Hour, nil)
	store.SetMany([]string{"k1", "k2", "k3"}, "cred-a")
	assert.Equal(t, 1, kv.callCount(), "one batched write, not one per signature")
	for _, key := range []string{"k1", "k2", "k3"} {
		cred, ok := store.Get(key)
		require.True(t, ok, key)
		assert.Equal(t, "cred-a", cred)
	}
}

func TestRecordThoughtSignatures_Deduplicates(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	logCtx := &RequestLogContext{}
	sink := thoughtsig.NewSink("cred-a")
	sink.Add([]byte("sig-a"))
	sink.Add([]byte("sig-a"))
	sink.Add([]byte("sig-b"))
	logCtx.thoughtSignatureSink = sink
	prx.recordThoughtSignatures(logCtx, "cred-a")
	assert.Equal(t, 2, prx.thoughtSignatureStore.Len())
}
