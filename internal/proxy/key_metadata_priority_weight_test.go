package proxy

import (
	"net/http"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The identity's metadata can reorder the credential cascade (credential_priority)
// and change the weighted share (credential_weight) per credential - per key, team
// and organization, the most specific level winning per credential.
func TestKeyMetadataPriorityOverrideOrdersCascadeForThatIdentityOnly(t *testing.T) {
	var cheapCalls, premiumCalls atomic.Int32
	var cheapHeader, premiumHeader atomic.Bool
	cheap := denylistProvider(t, &cheapCalls, &cheapHeader)
	defer cheap.Close()
	premium := denylistProvider(t, &premiumCalls, &premiumHeader)
	defer premium.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("cheap", cheap.URL),
		directDenylistCredential("premium", premium.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"prefer-cheap-token": {
			Token:  "prefer-cheap-hash",
			UserID: "user-1",
			Metadata: map[string]interface{}{
				"credential_priority": map[string]interface{}{"cheap": 0, "premium": 10},
			},
		},
		"control-token": {Token: "control-hash", UserID: "user-2"},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	for range 3 {
		require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "prefer-cheap-token").Code)
	}
	assert.Equal(t, int32(3), cheapCalls.Load(), "the key's override puts cheap first for this key")
	assert.Zero(t, premiumCalls.Load())

	// The control key has no override: the default pool alternates.
	beforeCheap, beforePremium := cheapCalls.Load(), premiumCalls.Load()
	for range 4 {
		require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "control-token").Code)
	}
	assert.Equal(t, int32(2), cheapCalls.Load()-beforeCheap, "control alternates evenly")
	assert.Equal(t, int32(2), premiumCalls.Load()-beforePremium)
}

func TestKeyMetadataWeightOverrideChangesShare(t *testing.T) {
	var aCalls, bCalls atomic.Int32
	var aHeader, bHeader atomic.Bool
	a := denylistProvider(t, &aCalls, &aHeader)
	defer a.Close()
	b := denylistProvider(t, &bCalls, &bHeader)
	defer b.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("a", a.URL),
		directDenylistCredential("b", b.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"heavy-a-token": {
			Token:  "heavy-a-hash",
			UserID: "user-1",
			Metadata: map[string]interface{}{
				"credential_weight": map[string]interface{}{"a": 3},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	for range 8 {
		require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "heavy-a-token").Code)
	}
	assert.Equal(t, int32(6), aCalls.Load(), "weight 3 of 4")
	assert.Equal(t, int32(2), bCalls.Load())
}

func TestOrganizationPriorityOverrideAppliesAndKeyWins(t *testing.T) {
	var aCalls, bCalls atomic.Int32
	var aHeader, bHeader atomic.Bool
	a := denylistProvider(t, &aCalls, &aHeader)
	defer a.Close()
	b := denylistProvider(t, &bCalls, &bHeader)
	defer b.Close()

	credentials := []config.CredentialConfig{
		directDenylistCredential("a", a.URL),
		directDenylistCredential("b", b.URL),
	}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		// Organization puts b first; the key flips it back to a for one key.
		"org-token": {
			Token:                "org-hash",
			UserID:               "user-1",
			DirectOrganizationID: "org-1",
			OrganizationID:       "org-1",
			OrganizationMetadata: map[string]interface{}{
				"credential_priority": map[string]interface{}{"a": 5, "b": 0},
			},
		},
		"key-wins-token": {
			Token:                "key-wins-hash",
			UserID:               "user-2",
			DirectOrganizationID: "org-1",
			OrganizationID:       "org-1",
			Metadata: map[string]interface{}{
				"credential_priority": map[string]interface{}{"a": 0, "b": 5},
			},
			OrganizationMetadata: map[string]interface{}{
				"credential_priority": map[string]interface{}{"a": 5, "b": 0},
			},
		},
	}}
	proxy := newKeyDenylistProxy(t, credentials, db)

	for range 2 {
		require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "org-token").Code)
	}
	assert.Equal(t, int32(2), bCalls.Load(), "organization override puts b first")
	assert.Zero(t, aCalls.Load())

	for range 2 {
		require.Equal(t, http.StatusOK, keyDenylistRequest(t, proxy, "key-wins-token").Code)
	}
	assert.Equal(t, int32(2), aCalls.Load(), "key override wins over its organization")
	assert.Equal(t, int32(2), bCalls.Load())
}
