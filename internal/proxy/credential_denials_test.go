package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/stretchr/testify/require"
)

func credentialDenialRules(keyHash string, models []string, names ...string) []config.KeyCredentialRule {
	return []config.KeyCredentialRule{{KeyHash: keyHash, Models: models, Credentials: names}}
}

func TestCredentialDenialIsKeyAndModelScopedIncludingStickyAndAliases(t *testing.T) {
	for _, mode := range []string{"deny", "allow-only"} {
		t.Run(mode, func(t *testing.T) { testKeyCredentialPolicyRouting(t, mode) })
	}
}

func testKeyCredentialPolicyRouting(t *testing.T, mode string) {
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
	applyRule := func(models []string) {
		if mode == "deny" {
			p.keyCredentialDenials = credentialDenialRules(info.Token, models, main.Name)
		} else {
			p.keyCredentialAllows = credentialDenialRules(info.Token, models, reserve.Name)
		}
	}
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

	applyRule([]string{"route-a"})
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
	applyRule([]string{"alias-a"})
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
	applyRule(nil)
	failure := requestCredentialAllowlist(p, "key", "route-new", "")
	require.NotEqual(t, http.StatusOK, failure.Code)
	require.EqualValues(t, 5, mainCalls.Load())
	require.Zero(t, peerCalls.Load())
}

func TestCredentialDenialPreservesOrganizationMappingAndPrice(t *testing.T) {
	for _, mode := range []string{"deny", "allow-only"} {
		t.Run(mode, func(t *testing.T) { testKeyCredentialPolicyOrganizationMapping(t, mode) })
	}
}

func testKeyCredentialPolicyOrganizationMapping(t *testing.T, mode string) {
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
	applyRule := func(model string) {
		if mode == "deny" {
			p.keyCredentialDenials = credentialDenialRules(info.Token, []string{model}, credential.Name)
		} else {
			p.keyCredentialAllows = credentialDenialRules(info.Token, []string{model}, "missing-account")
		}
	}
	applyRule("route-b")
	response := requestCredentialAllowlist(p, "key", "public/shared", "")
	require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	require.EqualValues(t, 1, calls.Load())
	require.Len(t, db.logs, 1)
	require.InDelta(t, 0.020, db.logs[0].Spend, 1e-9)
	// The public route-b is denied, but public/shared remains available even
	// though its organization mapping uses route-b internally.
	require.NotEqual(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-b", "").Code)
	require.EqualValues(t, 1, calls.Load())
	applyRule("public/shared")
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
	builder.config.KeyCredentialDenials = []config.KeyCredentialRule{
		{KeyHash: "key-hash", Models: []string{"route-a", "route-b"}, Credentials: []string{"first", "second"}},
		{KeyHash: "key-hash", Models: []string{"route-b"}, Credentials: []string{"third"}},
		{KeyHash: "other-hash", Credentials: []string{"other"}},
	}
	builder.config.KeyCredentialAllows = builder.config.KeyCredentialDenials
	p := builder.Build()
	info := &dbmodels.TokenInfo{Token: "key-hash", KeyAlias: "portal"}
	visibility := p.keyCredentialScope(info, "route-a", scope.PublicContext())
	require.True(t, visibility.AllowsCredentialName("first"))
	require.False(t, visibility.AllowsCredentialName("third"))
	require.False(t, p.keyCredentialScope(info, "route-b", scope.PublicContext()).AllowsCredentialName("first"))
	require.False(t, p.keyCredentialScope(info, "new-model", scope.PublicContext()).HasCredentialRestriction())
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

func TestModelCredentialAllowlistRetriesWithoutEscape(t *testing.T) {
	var mainCalls, reserveCalls, outsideCalls atomic.Int32
	var unused, reserveFails atomic.Bool
	var current atomic.Pointer[Proxy]
	outsideServer := denylistProvider(t, &outsideCalls, &unused)
	t.Cleanup(outsideServer.Close)
	late := directDenylistCredential("late-account", outsideServer.URL)
	late.Priority = 2
	mainServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		mainCalls.Add(1)
		p := current.Load()
		p.balancer.UpdateDBCredentials([]config.CredentialConfig{late})
		registerTestModel(p, late.Name, "route-a")
		w.WriteHeader(http.StatusBadGateway)
	}))
	t.Cleanup(mainServer.Close)
	reserveServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		reserveCalls.Add(1)
		if reserveFails.Load() {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(createMockChatCompletionResponse("test", "route-a", "ok"))
	}))
	t.Cleanup(reserveServer.Close)
	main := directDenylistCredential("main", mainServer.URL)
	main.Priority = 1
	reserve := directDenylistCredential("reserve", reserveServer.URL)
	reserve.Priority = 3
	peer := proxyCred("peer", outsideServer.URL, 100)
	peer.IsFallback = true
	info := &dbmodels.TokenInfo{Token: "key-hash", UserID: "user"}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"key": info, "control": {Token: "control-hash", UserID: "user"},
	}}
	p := newLocalDenylistPolicyProxy(t, []config.CredentialConfig{main, reserve, peer}, db, nil, true)
	current.Store(p)
	p.maxProviderRetries = 3
	setTestModelPrice(p, "route-a", &routermodels.ModelPrice{})
	p.keyCredentialAllows = credentialDenialRules(info.Token, []string{"route-a", "route-b"}, main.Name, reserve.Name)
	response := requestCredentialAllowlist(p, "key", "route-a", "")
	require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	require.EqualValues(t, 1, mainCalls.Load())
	require.EqualValues(t, 1, reserveCalls.Load())
	require.Zero(t, outsideCalls.Load()) // Even the account added during the retry is excluded.

	p.keyCredentialAllows = append(p.keyCredentialAllows, credentialDenialRules(info.Token, []string{"route-a"}, reserve.Name)...)
	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-a", "").Code)
	require.EqualValues(t, 1, mainCalls.Load()) // Matching allowlists intersect.
	require.EqualValues(t, 2, reserveCalls.Load())
	p.keyCredentialDenials = credentialDenialRules(info.Token, []string{"route-a"}, reserve.Name)
	require.NotEqual(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-a", "").Code)
	require.EqualValues(t, 2, reserveCalls.Load()) // Deny wins.
	p.keyCredentialDenials = nil
	p.keyCredentialAllows = p.keyCredentialAllows[:1]
	reserveFails.Store(true)
	require.NotEqual(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-a", "").Code)
	require.EqualValues(t, 2, mainCalls.Load())
	require.EqualValues(t, 3, reserveCalls.Load())
	require.Zero(t, outsideCalls.Load()) // Both permitted accounts failed; no escape.

	require.Equal(t, http.StatusOK, requestCredentialAllowlist(p, "control", "route-a", "").Code)
	require.EqualValues(t, 1, outsideCalls.Load()) // The ordinary cascade still reaches the new account.
	p.keyCredentialAllows = credentialDenialRules(info.Token, []string{"route-a"}, "missing-account", peer.Name)
	require.NotEqual(t, http.StatusOK, requestCredentialAllowlist(p, "key", "route-a", "").Code)
	require.EqualValues(t, 1, outsideCalls.Load()) // Unknown names and proxy hops cannot widen access.
}

func TestCredentialDenialRejectsProxyAddedDuringRequest(t *testing.T) {
	var outsideCalls atomic.Int32
	var unused atomic.Bool
	var current atomic.Pointer[Proxy]
	outside := denylistProvider(t, &outsideCalls, &unused)
	t.Cleanup(outside.Close)
	peer := proxyCred("late-peer", outside.URL, 100)
	peer.IsFallback = true
	peer.ProviderScopeKnown = true
	peer.ProviderScopeExpression = &scope.Expression{Alternatives: []scope.Alternative{{}}}
	provider := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		p := current.Load()
		p.balancer.UpdateDBCredentials([]config.CredentialConfig{peer})
		p.modelManager.SetCredentials(p.balancer.GetCredentialsSnapshot())
		registerTestModel(p, peer.Name, "route-a")
		w.WriteHeader(http.StatusBadGateway)
	}))
	t.Cleanup(provider.Close)
	main := directDenylistCredential("main", provider.URL)
	p := NewTestProxyBuilder().WithCredentials(main).Build()
	current.Store(p)
	p.LiteLLMDB = &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"key": {Token: "key-hash", UserID: "user"},
	}}
	registerTestModel(p, main.Name, "route-a")
	setTestModelPrice(p, "route-a", &routermodels.ModelPrice{})
	p.keyCredentialDenials = credentialDenialRules("key-hash", []string{"route-a"}, "blocked-account")
	response := requestCredentialAllowlist(p, "key", "route-a", "")
	require.NotEqual(t, http.StatusOK, response.Code, response.Body.String())
	require.Zero(t, outsideCalls.Load())
	p.keyCredentialDenials = nil
	response = requestCredentialAllowlist(p, "key", "route-a", "")
	require.Equal(t, http.StatusOK, response.Code, response.Body.String())
	require.EqualValues(t, 1, outsideCalls.Load())
}
