package proxy

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/require"
)

func credentialDenialRules(keyHash string, models []string, names ...string) []config.KeyCredentialDenial {
	return []config.KeyCredentialDenial{{KeyHash: keyHash, Models: models, Credentials: names}}
}

func TestCredentialDenialIsKeyAndModelScopedIncludingStickyAndAliases(t *testing.T) {
	var mainCalls, reserveCalls, peerCalls atomic.Int32
	var unused atomic.Bool
	mainServer := denylistProvider(t, &mainCalls, &unused)
	reserveServer := denylistProvider(t, &reserveCalls, &unused)
	peerServer := denylistProvider(t, &peerCalls, &unused)
	t.Cleanup(mainServer.Close)
	t.Cleanup(reserveServer.Close)
	t.Cleanup(peerServer.Close)
	main := directDenylistCredential("main", mainServer.URL)
	main.Priority = 1
	reserve := directDenylistCredential("reserve", reserveServer.URL)
	reserve.Priority = 2
	peer := proxyCred("peer", peerServer.URL, 100)
	peer.Priority = 3
	p := NewTestProxyBuilder().WithCredentials(main, reserve, peer).WithSessionSticky(5 * time.Minute).Build()
	info := &dbmodels.TokenInfo{Token: "key-hash", UserID: "user"}
	p.LiteLLMDB = &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"key": info, "control": {Token: "control-hash", UserID: "user"},
	}}
	registerTestModel(p, main.Name, "route-a")
	registerTestModel(p, main.Name, "route-b")
	registerTestModel(p, reserve.Name, "route-a")
	setTestModelPrice(p, "route-a", &routermodels.ModelPrice{})
	p.priceRegistry.Update(map[string]*routermodels.ModelPrice{"route-a": {}, "route-b": {}})
	p.modelManager.SetAcceptedModelAliases(map[string]string{"alias-a": "route-a"})
	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-a", "session").Code)
	require.EqualValues(t, 1, mainCalls.Load())

	p.keyCredentialDenials = credentialDenialRules(info.Token, []string{"route-a"}, main.Name)
	registerTestModel(p, peer.Name, "route-a")
	for _, model := range []string{"route-a", "alias-a"} {
		response := requestCredentialAllowlist(p, "key", model, "session")
		require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	}
	require.EqualValues(t, 1, mainCalls.Load())
	require.EqualValues(t, 2, reserveCalls.Load())
	require.Zero(t, peerCalls.Load())
	// An existing native WS connection may not retain a newly denied credential.
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"model":"route-a","input":"hi"}`))
	request.Header.Set("Authorization", "Bearer key")
	request.Header.Set("Content-Type", "application/json")
	request = request.WithContext(context.WithValue(request.Context(), nativeWSRoutingKey{}, &nativeWSRouting{credential: main.Name}))
	recorder := httptest.NewRecorder()
	p.ProxyRequest(recorder, request)
	require.Equal(t, http.StatusTooManyRequests, recorder.Code)
	require.EqualValues(t, 1, mainCalls.Load())
	require.EqualValues(t, 2, reserveCalls.Load())

	// An alias in policy must also match requests using the canonical name.
	p.keyCredentialDenials = credentialDenialRules(info.Token, []string{"alias-a"}, main.Name)
	// Renaming a key or replacing its metadata cannot remove an infra rule.
	info.KeyName, info.KeyAlias = "renamed", "renamed"
	info.Metadata = map[string]any{"air_route_denials": nil}
	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-a", "").Code)
	require.EqualValues(t, 3, reserveCalls.Load())
	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-b", "").Code)
	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "control", "route-b", "").Code)
	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "control", "route-a", "").Code)
	require.EqualValues(t, 4, mainCalls.Load())

	// A newly available model keeps working without editing the rule.
	registerTestModel(p, main.Name, "route-new")
	p.priceRegistry.Update(map[string]*routermodels.ModelPrice{"route-new": {}})
	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-new", "").Code)
	require.EqualValues(t, 5, mainCalls.Load())
	p.keyCredentialDenials = credentialDenialRules(info.Token, nil, main.Name)
	failure := requestCredentialAllowlist(p, "key", "route-new", "")
	require.NotEqual(t, http.StatusOK, failure.Code)
	require.EqualValues(t, 5, mainCalls.Load())
	require.Zero(t, peerCalls.Load())
}

func TestCredentialDenialPreservesOrganizationMappingAndPrice(t *testing.T) {
	var calls atomic.Int32
	var unused atomic.Bool
	server := denylistProvider(t, &calls, &unused)
	t.Cleanup(server.Close)
	credential := directDenylistCredential("provider", server.URL)
	info := &dbmodels.TokenInfo{Token: "key-hash", UserID: "user", OrganizationID: "org-1", DirectOrganizationID: "org-1"}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"key": info}}
	p := newOrganizationPolicyProxyWithCredential(t, db, []config.OrganizationPolicyConfig{{
		OrganizationID: "org-1", PriceProfileID: "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"public/shared":{"input_cost_per_token":0.001,"output_cost_per_token":0.002},"route-b":{"input_cost_per_token":0.001,"output_cost_per_token":0.002}}`),
		ModelMappings:   map[string]string{"public/shared": "route-b"},
	}}, credential)
	p.keyCredentialDenials = credentialDenialRules(info.Token, []string{"route-b"}, credential.Name)
	response := requestCredentialAllowlist(p, "key", "public/shared", "")
	require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	require.EqualValues(t, 1, calls.Load())
	require.Len(t, db.logs, 1)
	require.InDelta(t, 0.020, db.logs[0].Spend, 1e-9)
	// The public route-b is denied, but public/shared remains available even
	// though its organization mapping uses route-b internally.
	require.NotEqual(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-b", "").Code)
	require.EqualValues(t, 1, calls.Load())
	p.keyCredentialDenials = credentialDenialRules(info.Token, []string{"public/shared"}, credential.Name)
	for _, request := range []struct{ path, body string }{
		{"/v1/chat/completions", `{"model":"public/shared","messages":[]}`},
		{"/v1/messages", `{"model":"public/shared","messages":[],"max_tokens":10}`},
		{"/v1/responses", `{"model":"public/shared","input":"hi"}`},
	} {
		req := httptest.NewRequest(http.MethodPost, request.path, strings.NewReader(request.body))
		req.Header.Set("Authorization", "Bearer key")
		req.Header.Set("Content-Type", "application/json")
		response := httptest.NewRecorder()
		p.ProxyRequest(response, req)
		require.NotEqual(t, http.StatusOK, response.Code, response.Body.String())
		require.EqualValues(t, 1, calls.Load())
	}
}

func TestCredentialDenialPreservesRetryAllowlistAndOrganizationDenylist(t *testing.T) {
	var mainCalls, deniedCalls, reserveCalls atomic.Int32
	var unused atomic.Bool
	mainServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		mainCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":{"message":"unavailable"}}`))
	}))
	deniedServer := denylistProvider(t, &deniedCalls, &unused)
	reserveServer := denylistProvider(t, &reserveCalls, &unused)
	t.Cleanup(mainServer.Close)
	t.Cleanup(deniedServer.Close)
	t.Cleanup(reserveServer.Close)
	main := directDenylistCredential("main", mainServer.URL)
	main.RoutingID, main.Priority = "route-01", 1
	denied := directDenylistCredential("denied", deniedServer.URL)
	denied.RoutingID, denied.Priority = "route-02", 2
	reserve := directDenylistCredential("reserve", reserveServer.URL)
	reserve.RoutingID, reserve.Priority = "route-03", 3
	info := &dbmodels.TokenInfo{Token: "key-hash", UserID: "user", OrganizationID: "org-1", DirectOrganizationID: "org-1",
		Metadata: map[string]any{"allowed_cred": []string{"route-01", "route-02", "route-03"}}}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"key": info}}
	credentials := []config.CredentialConfig{main, denied, reserve}
	p := newLocalDenylistPolicyProxy(t, credentials, db, nil, true)
	p.keyCredentialDenials = credentialDenialRules(info.Token, []string{"route-a"}, denied.Name)
	p.maxProviderRetries = 2
	setTestModelPrice(p, "route-a", &routermodels.ModelPrice{})
	response := requestCredentialAllowlist(p, "key", "route-a", "")
	require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	require.EqualValues(t, 1, mainCalls.Load())
	require.EqualValues(t, 1, reserveCalls.Load())
	require.Zero(t, deniedCalls.Load())

	p = newLocalDenylistPolicyProxy(t, credentials, db, []string{reserve.Name}, true)
	p.keyCredentialDenials = credentialDenialRules(info.Token, []string{"route-a"}, denied.Name)
	p.maxProviderRetries = 2
	setTestModelPrice(p, "route-a", &routermodels.ModelPrice{})
	require.Equal(t, http.StatusInternalServerError, requestCredentialAllowlist(p, "key", "route-a", "").Code)
	require.EqualValues(t, 2, mainCalls.Load())
	require.EqualValues(t, 1, reserveCalls.Load())
	require.Zero(t, deniedCalls.Load())
	info.Metadata["allowed_cred"] = []string{"route-02"}
	require.NotEqual(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-a", "").Code)
	require.EqualValues(t, 2, mainCalls.Load())
	require.EqualValues(t, 1, reserveCalls.Load())
	require.Zero(t, deniedCalls.Load())
}

func TestCredentialDenialConfigListsAndIdentity(t *testing.T) {
	builder := NewTestProxyBuilder()
	builder.config.KeyCredentialDenials = []config.KeyCredentialDenial{
		{KeyHash: "key-hash", Models: []string{"route-a", "route-b"}, Credentials: []string{"first", "second"}},
		{KeyHash: "key-hash", Models: []string{"route-b"}, Credentials: []string{"third"}},
		{KeyHash: "other-hash", Credentials: []string{"other"}},
	}
	p := builder.Build()
	info := &dbmodels.TokenInfo{Token: "key-hash", KeyAlias: "portal"}
	require.ElementsMatch(t, []string{"first", "second"}, p.deniedCredentialNames(info, "route-a"))
	require.ElementsMatch(t, []string{"first", "second", "third"}, p.deniedCredentialNames(info, "route-b"))
	require.Empty(t, p.deniedCredentialNames(info, "new-model"))
	// A different key with the same alias does not inherit the rule.
	require.Empty(t, p.deniedCredentialNames(&dbmodels.TokenInfo{Token: "control", KeyAlias: "portal"}, "route-a"))
	require.Equal(t, []string{"other"}, p.deniedCredentialNames(&dbmodels.TokenInfo{Token: "other-hash"}, "new-model"))
	require.Empty(t, p.deniedCredentialNames(nil, "route-a"))
	info.IsMasterKey = true
	require.Empty(t, p.deniedCredentialNames(info, "route-a"))
}
