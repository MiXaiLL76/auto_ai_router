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
