package proxy

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	pricingmodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newKeyDenylistProxy builds a proxy whose balancer has the given credentials
// and whose rate limiter knows each of them for "route-a", with a price so the
// request can be billed.
func newKeyDenylistProxy(t *testing.T, credentials []config.CredentialConfig, db *organizationPolicyTestDB) *Proxy {
	t.Helper()
	builder := NewTestProxyBuilder().WithCredentials(credentials...).WithMasterKey("master-key")
	proxy := builder.Build()
	for _, credential := range credentials {
		registerTestModel(proxy, credential.Name, "route-a")
	}
	proxy.LiteLLMDB = db
	setTestModelPrice(proxy, "route-a", &pricingmodels.ModelPrice{
		InputCostPerToken:  0.001,
		OutputCostPerToken: 0.001,
	})
	return proxy
}

func keyDenylistRequest(t *testing.T, proxy *Proxy, token string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(
		`{"model":"route-a","messages":[{"role":"user","content":"hi"}]}`,
	))
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	proxy.ProxyRequest(w, req)
	return w
}

// A key's own metadata can name a credential to stay off, without an
// organization policy and without pre-assigning routing_id to the credential.
// The exclusion is per identity: another key of the same organization keeps the
// denied credential in rotation.
func TestKeyMetadataCredentialDenylistSkipsNamedCredential(t *testing.T) {
	var deniedCalls, allowedCalls atomic.Int32
	var deniedHeader, allowedHeader atomic.Bool
	deniedProvider := denylistProvider(t, &deniedCalls, &deniedHeader)
	defer deniedProvider.Close()
	allowedProvider := denylistProvider(t, &allowedCalls, &allowedHeader)
	defer allowedProvider.Close()

	deniedCredential := directDenylistCredential("denied-provider", deniedProvider.URL)
	deniedCredential.Weight = 100
	credentials := []config.CredentialConfig{
		deniedCredential,
		directDenylistCredential("allowed-provider", allowedProvider.URL),
	}

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"denying-token": {
			Token: "denying-hash", UserID: "denying-user",
			Metadata: map[string]interface{}{
				"credential_denylist": []interface{}{"denied-provider"},
			},
		},
		"control-token": {
			Token: "control-hash", UserID: "control-user",
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "denying-token").Code)
	assert.Zero(t, deniedCalls.Load(), "the denied credential must not be called")
	assert.Equal(t, int32(1), allowedCalls.Load())

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "control-token").Code)
	assert.Equal(t, int32(1), deniedCalls.Load(), "another key keeps the credential in rotation")
}

// An organization-level entry applies to every key of that organization, and a
// key-level entry adds to it rather than replacing it.
func TestKeyMetadataDenylistAppliesAtOrganizationLevel(t *testing.T) {
	var deniedCalls, allowedCalls atomic.Int32
	var deniedHeader, allowedHeader atomic.Bool
	deniedProvider := denylistProvider(t, &deniedCalls, &deniedHeader)
	defer deniedProvider.Close()
	allowedProvider := denylistProvider(t, &allowedCalls, &allowedHeader)
	defer allowedProvider.Close()

	deniedCredential := directDenylistCredential("denied-provider", deniedProvider.URL)
	deniedCredential.Weight = 100
	credentials := []config.CredentialConfig{
		deniedCredential,
		directDenylistCredential("allowed-provider", allowedProvider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"restricted-token": {
			Token:                "restricted-hash",
			UserID:               "restricted-user",
			DirectOrganizationID: "org-1",
			OrganizationID:       "org-1",
			OrganizationMetadata: map[string]interface{}{
				"credential_denylist": []interface{}{"denied-provider"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "restricted-token").Code)
	assert.Zero(t, deniedCalls.Load(), "the organization-level entry must apply")
	assert.Equal(t, int32(1), allowedCalls.Load())
}

// Denying every credential a model has must fail the request rather than
// silently falling back to one of them.
func TestKeyMetadataDenylistFailsWhenEveryCredentialIsDenied(t *testing.T) {
	var calls atomic.Int32
	var header atomic.Bool
	provider := denylistProvider(t, &calls, &header)
	defer provider.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("only-provider", provider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"blocked-token": {
			Token: "blocked-hash", UserID: "blocked-user",
			Metadata: map[string]interface{}{
				"credential_denylist": []interface{}{"only-provider"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	w := keyDenylistRequest(t, proxy, "blocked-token")
	assert.NotEqual(t, http.StatusOK, w.Code)
	assert.Zero(t, calls.Load(), "no credential may be called")
}

// An entry that names nothing that exists must not disturb routing.
func TestKeyMetadataDenylistIgnoresUnknownNames(t *testing.T) {
	var calls atomic.Int32
	var header atomic.Bool
	provider := denylistProvider(t, &calls, &header)
	defer provider.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("real-provider", provider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"typo-token": {
			Token: "typo-hash", UserID: "typo-user",
			Metadata: map[string]interface{}{
				"credential_denylist": []interface{}{"no-such-credential"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "typo-token").Code)
	assert.Equal(t, int32(1), calls.Load(), "an unknown name changes nothing")
}

// metadata.credential_allowlist permits only the named credentials: everything
// else the model has is skipped, and the named one is used even when another
// has a higher weight.
func TestKeyMetadataCredentialAllowlistPermitsOnlyNamed(t *testing.T) {
	var preferredCalls, permittedCalls atomic.Int32
	var preferredHeader, permittedHeader atomic.Bool
	preferredProvider := denylistProvider(t, &preferredCalls, &preferredHeader)
	defer preferredProvider.Close()
	permittedProvider := denylistProvider(t, &permittedCalls, &permittedHeader)
	defer permittedProvider.Close()

	preferredCredential := directDenylistCredential("preferred-provider", preferredProvider.URL)
	preferredCredential.Weight = 100
	credentials := []config.CredentialConfig{
		preferredCredential,
		directDenylistCredential("permitted-provider", permittedProvider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"limited-token": {
			Token: "limited-hash", UserID: "limited-user",
			Metadata: map[string]interface{}{
				"credential_allowlist": []interface{}{"permitted-provider"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "limited-token").Code)
	assert.Zero(t, preferredCalls.Load(), "the heavier credential is not on the allowlist")
	assert.Equal(t, int32(1), permittedCalls.Load())
}

// A denylist entry wins over an allowlist entry for the same credential: the
// allowlist says "these only", the denylist then removes one of them.
func TestKeyMetadataAllowlistNarrowedByDenylist(t *testing.T) {
	var deniedCalls, allowedCalls atomic.Int32
	var deniedHeader, allowedHeader atomic.Bool
	deniedProvider := denylistProvider(t, &deniedCalls, &deniedHeader)
	defer deniedProvider.Close()
	allowedProvider := denylistProvider(t, &allowedCalls, &allowedHeader)
	defer allowedProvider.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("allowed-provider", allowedProvider.URL),
		directDenylistCredential("denied-provider", deniedProvider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"narrowed-token": {
			Token: "narrowed-hash", UserID: "narrowed-user",
			Metadata: map[string]interface{}{
				"credential_allowlist": []interface{}{"allowed-provider", "denied-provider"},
				"credential_denylist":  []interface{}{"denied-provider"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "narrowed-token").Code)
	assert.Zero(t, deniedCalls.Load())
	assert.Equal(t, int32(1), allowedCalls.Load())
}

// An allowlist naming nothing that exists leaves the identity with no usable
// credential, so the request fails instead of falling back to one anyway.
func TestKeyMetadataAllowlistNamingNothingFails(t *testing.T) {
	var calls atomic.Int32
	var header atomic.Bool
	provider := denylistProvider(t, &calls, &header)
	defer provider.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("real-provider", provider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"typo-token": {
			Token: "typo-hash", UserID: "typo-user",
			Metadata: map[string]interface{}{
				"credential_allowlist": []interface{}{"no-such-credential"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	assert.NotEqual(t, http.StatusOK, keyDenylistRequest(t, proxy, "typo-token").Code)
	assert.Zero(t, calls.Load(), "an allowlist that matches nothing must not widen")
}

func TestKeyMetadataEmptyAllowlistRejectsProxyOnlyRoute(t *testing.T) {
	for _, providerType := range []config.ProviderType{config.ProviderTypeProxy, config.ProviderTypeAIR} {
		t.Run(string(providerType), func(t *testing.T) {
			var calls atomic.Int32
			var header atomic.Bool
			provider := denylistProvider(t, &calls, &header)
			defer provider.Close()

			db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
				"restricted-token": {
					Token: "restricted-hash", UserID: "restricted-user",
					Metadata: map[string]interface{}{
						"credential_allowlist": []interface{}{},
					},
				},
				"unrestricted-token": {Token: "unrestricted-hash", UserID: "unrestricted-user"},
			}}
			credential := proxyCred("gateway", provider.URL, 1)
			credential.Type = providerType
			proxy := newKeyDenylistProxy(t, []config.CredentialConfig{credential}, db)

			require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "unrestricted-token").Code)
			require.Equal(t, int32(1), calls.Load())

			response := keyDenylistRequest(t, proxy, "restricted-token")
			assert.GreaterOrEqual(t, response.Code, http.StatusBadRequest)
			assert.Equal(t, int32(1), calls.Load(), "the restricted request must not reach the gateway")
		})
	}
}

// A proxy-like credential cannot be re-enabled by naming it in an allowlist:
// the peer router applies its own policy, so this router does not speak for it.
func TestKeyMetadataAllowlistDoesNotReenableProxyCredentials(t *testing.T) {
	var directCalls atomic.Int32
	var directHeader atomic.Bool
	directProvider := denylistProvider(t, &directCalls, &directHeader)
	defer directProvider.Close()

	var leafCalls atomic.Int32
	var leafHeader atomic.Bool
	leafProvider := denylistProvider(t, &leafCalls, &leafHeader)
	defer leafProvider.Close()

	proxyCredential := proxyCred("leaf-router", leafProvider.URL, 1)
	credentials := []config.CredentialConfig{
		directDenylistCredential("direct-provider", directProvider.URL),
		proxyCredential,
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"limited-token": {
			Token: "limited-hash", UserID: "limited-user",
			Metadata: map[string]interface{}{
				"credential_allowlist": []interface{}{"direct-provider"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "limited-token").Code)
	assert.Equal(t, int32(1), directCalls.Load())
	assert.Zero(t, leafCalls.Load(), "a proxy credential outside the allowlist stays out")
}

// A denylist entry in different casing than the configured credential still
// excludes it. Before this, the entry validated, looked right, and never
// matched — an access-control bypass that fails silently.
func TestKeyMetadataDenylistMatchesCaseInsensitively(t *testing.T) {
	var deniedCalls, allowedCalls atomic.Int32
	var deniedHeader, allowedHeader atomic.Bool
	deniedProvider := denylistProvider(t, &deniedCalls, &deniedHeader)
	defer deniedProvider.Close()
	allowedProvider := denylistProvider(t, &allowedCalls, &allowedHeader)
	defer allowedProvider.Close()

	deniedCredential := directDenylistCredential("denied-provider", deniedProvider.URL)
	deniedCredential.Weight = 100
	credentials := []config.CredentialConfig{
		deniedCredential,
		directDenylistCredential("allowed-provider", allowedProvider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"denying-token": {
			Token: "denying-hash", UserID: "denying-user",
			Metadata: map[string]interface{}{
				"credential_denylist": []interface{}{"Denied-Provider"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "denying-token").Code)
	assert.Zero(t, deniedCalls.Load(), "different casing must still match")
	assert.Equal(t, int32(1), allowedCalls.Load())
}

// A proxy credential that does not forward the denylist to its peer enforces
// nothing of the sort, so excluding it locally is the only thing keeping the
// request off it. Before this, every proxy-like credential was skipped and a
// denied external gateway kept serving the identity that denied it.
func TestKeyMetadataDenylistExcludesNonForwardingProxyCredential(t *testing.T) {
	var gatewayCalls, directCalls atomic.Int32
	var gatewayHeader, directHeader atomic.Bool
	gatewayProvider := denylistProvider(t, &gatewayCalls, &gatewayHeader)
	defer gatewayProvider.Close()
	directProvider := denylistProvider(t, &directCalls, &directHeader)
	defer directProvider.Close()

	// An external gateway over https is the everyday shape that forwards
	// nothing: carriesCredentialDenylist requires type air, or an http base URL
	// on an in-cluster air-* host.
	gatewayCredential := proxyCred("external-gateway", gatewayProvider.URL, 1)
	gatewayCredential.Weight = 100
	credentials := []config.CredentialConfig{
		gatewayCredential,
		directDenylistCredential("direct-provider", directProvider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"denying-token": {
			Token: "denying-hash", UserID: "denying-user",
			Metadata: map[string]interface{}{
				"credential_denylist": []interface{}{"external-gateway"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "denying-token").Code)
	assert.Zero(t, gatewayCalls.Load(), "a denied non-forwarding proxy must not be reached")
	assert.Equal(t, int32(1), directCalls.Load())
}

// A credential configured with capitals must be excluded whatever casing the
// operator writes. Every exclusion map is keyed by the credential's exact
// name, so an entry normalized to lowercase has to be resolved back before it
// is put in that map. Lowercasing only the stored entry — without this
// resolution — silently excluded nothing.
func TestKeyMetadataDenylistMatchesUppercaseCredentialName(t *testing.T) {
	for _, tc := range []struct {
		name      string
		credName  string
		entryName string
	}{
		{"entry exactly as configured", "Acme-fallback-MAIN_primary", "Acme-fallback-MAIN_primary"},
		{"entry in lower case", "Acme-fallback-MAIN_primary", "acme-fallback-main_primary"},
		{"entry in upper case", "Acme-fallback-MAIN_primary", "ACME-FALLBACK-MAIN_PRIMARY"},
		{"credential all lower, entry upper", "aggregator-01", "AGGREGATOR-01"},
		{"mixed case on both sides", "Reserve-fallback-TWO", "reserve-FALLBACK-two"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var deniedCalls, allowedCalls atomic.Int32
			var deniedHeader, allowedHeader atomic.Bool
			deniedProvider := denylistProvider(t, &deniedCalls, &deniedHeader)
			defer deniedProvider.Close()
			allowedProvider := denylistProvider(t, &allowedCalls, &allowedHeader)
			defer allowedProvider.Close()

			deniedCredential := directDenylistCredential(tc.credName, deniedProvider.URL)
			deniedCredential.Weight = 100
			credentials := []config.CredentialConfig{
				deniedCredential,
				directDenylistCredential("allowed-provider", allowedProvider.URL),
			}
			db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
				"token": {
					Token: "hash", UserID: "user",
					Metadata: map[string]interface{}{
						"credential_denylist": []interface{}{tc.entryName},
					},
				},
			}}
			proxy := newKeyDenylistProxy(t, credentials, db)

			require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "token").Code)
			assert.Zero(t, deniedCalls.Load(), "the entry must exclude %q", tc.credName)
			assert.Equal(t, int32(1), allowedCalls.Load())
		})
	}
}

// The same for the allowlist, which builds its exclusion set from the
// complement and so has to resolve names the same way.
func TestKeyMetadataAllowlistMatchesUppercaseCredentialName(t *testing.T) {
	var permittedCalls, otherCalls atomic.Int32
	var permittedHeader, otherHeader atomic.Bool
	permittedProvider := denylistProvider(t, &permittedCalls, &permittedHeader)
	defer permittedProvider.Close()
	otherProvider := denylistProvider(t, &otherCalls, &otherHeader)
	defer otherProvider.Close()

	otherCredential := directDenylistCredential("Acme-fallback-MAIN_other", otherProvider.URL)
	otherCredential.Weight = 100
	credentials := []config.CredentialConfig{
		otherCredential,
		directDenylistCredential("permitted-provider", permittedProvider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {
			Token: "hash", UserID: "user",
			Metadata: map[string]interface{}{
				"credential_allowlist": []interface{}{"permitted-provider"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "token").Code)
	assert.Zero(t, otherCalls.Load(), "an uppercase credential outside the allowlist stays out")
	assert.Equal(t, int32(1), permittedCalls.Load())
}

// A key-level denylist override replaces the organization's denylist for that
// key instead of adding to it: the inherited entry is no longer excluded for
// the overriding key, while another key of the same organization still is.
func TestKeyMetadataDenylistOverrideReplacesOrganizationList(t *testing.T) {
	var inheritedCalls, otherCalls atomic.Int32
	var inheritedHeader, otherHeader atomic.Bool
	inheritedProvider := denylistProvider(t, &inheritedCalls, &inheritedHeader)
	defer inheritedProvider.Close()
	otherProvider := denylistProvider(t, &otherCalls, &otherHeader)
	defer otherProvider.Close()

	inheritedCredential := directDenylistCredential("inherited-denied", inheritedProvider.URL)
	inheritedCredential.Weight = 100
	credentials := []config.CredentialConfig{
		inheritedCredential,
		directDenylistCredential("other-allowed", otherProvider.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"override-token": {
			Token: "override-hash", UserID: "override-user",
			OrganizationMetadata: map[string]interface{}{
				"credential_denylist": []interface{}{"inherited-denied"},
			},
			Metadata: map[string]interface{}{
				"credential_denylist_override": []interface{}{"other-allowed"},
			},
		},
		"parent-token": {
			Token: "parent-hash", UserID: "parent-user",
			OrganizationMetadata: map[string]interface{}{
				"credential_denylist": []interface{}{"inherited-denied"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "override-token").Code)
	assert.Equal(t, int32(1), inheritedCalls.Load(), "the organization's denylist no longer applies to the overriding key")
	assert.Zero(t, otherCalls.Load(), "the key override denies the credential the organization allowed")

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "parent-token").Code)
	assert.Equal(t, int32(1), inheritedCalls.Load(), "a sibling key keeps the organization denylist")
	assert.Equal(t, int32(1), otherCalls.Load())
}

// A team-level allowlist override wins over the organization's allowlist and is
// itself beaten by a key-level override.
func TestKeyMetadataAllowlistOverridePrecedence(t *testing.T) {
	var callsA, callsB, callsC atomic.Int32
	var headerA, headerB, headerC atomic.Bool
	providerA := denylistProvider(t, &callsA, &headerA)
	defer providerA.Close()
	providerB := denylistProvider(t, &callsB, &headerB)
	defer providerB.Close()
	providerC := denylistProvider(t, &callsC, &headerC)
	defer providerC.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("org-only", providerA.URL),
		directDenylistCredential("team-only", providerB.URL),
		directDenylistCredential("key-only", providerC.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"team-override-token": {
			Token: "team-hash", UserID: "team-user",
			OrganizationMetadata: map[string]interface{}{
				"credential_allowlist": []interface{}{"org-only"},
			},
			TeamMetadata: map[string]interface{}{
				"credential_allowlist_override": []interface{}{"team-only"},
			},
		},
		"key-override-token": {
			Token: "key-hash", UserID: "key-user",
			OrganizationMetadata: map[string]interface{}{
				"credential_allowlist": []interface{}{"org-only"},
			},
			TeamMetadata: map[string]interface{}{
				"credential_allowlist_override": []interface{}{"team-only"},
			},
			Metadata: map[string]interface{}{
				"credential_allowlist_override": []interface{}{"key-only"},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "team-override-token").Code)
	assert.Zero(t, callsA.Load(), "the organization allowlist is replaced by the team override")
	assert.Equal(t, int32(1), callsB.Load())
	assert.Zero(t, callsC.Load())

	require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "key-override-token").Code)
	assert.Zero(t, callsA.Load())
	assert.Equal(t, int32(1), callsB.Load(), "the team override is replaced by the key override")
	assert.Equal(t, int32(1), callsC.Load())
}
