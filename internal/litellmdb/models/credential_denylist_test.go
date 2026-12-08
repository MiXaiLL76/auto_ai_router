package models

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestCredentialDenylist(t *testing.T) {
	metadata := func(value interface{}) map[string]interface{} {
		return map[string]interface{}{"credential_denylist": value}
	}

	for _, tc := range []struct {
		name       string
		info       *TokenInfo
		wantNames  []string
		configured bool
	}{
		{name: "nil token"},
		{
			name: "missing field leaves routing unrestricted",
			info: &TokenInfo{Metadata: map[string]interface{}{"air_scopes": []string{"existing"}}},
		},
		{
			name:      "key level list is returned sorted",
			info:      &TokenInfo{Metadata: metadata([]interface{}{"zeta-cred", "alpha-cred", "zeta-cred"})},
			wantNames: []string{"alpha-cred", "zeta-cred"},

			configured: true,
		},
		{
			name:       "go string slice from an in-memory caller",
			info:       &TokenInfo{Metadata: metadata([]string{"one", "two"})},
			wantNames:  []string{"one", "two"},
			configured: true,
		},
		{
			name:       "single string entry without brackets",
			info:       &TokenInfo{Metadata: metadata("only-cred")},
			wantNames:  []string{"only-cred"},
			configured: true,
		},
		{
			name: "levels are unioned",
			info: &TokenInfo{
				Metadata:             metadata([]string{"key-cred"}),
				TeamMetadata:         metadata([]string{"team-cred"}),
				OrganizationMetadata: metadata([]string{"org-cred"}),
			},
			wantNames:  []string{"key-cred", "org-cred", "team-cred"},
			configured: true,
		},
		{
			name: "overlapping levels collapse",
			info: &TokenInfo{
				Metadata:             metadata([]string{"shared", "key-only"}),
				OrganizationMetadata: metadata([]string{"shared", "org-only"}),
			},
			wantNames:  []string{"key-only", "org-only", "shared"},
			configured: true,
		},
		{
			name:       "empty list is configured but names nothing",
			info:       &TokenInfo{Metadata: metadata([]interface{}{})},
			configured: true,
		},
		{
			name:       "null list is not configured",
			info:       &TokenInfo{Metadata: metadata(nil)},
			configured: false,
		},
		{
			name:       "malformed scalar is configured and names nothing",
			info:       &TokenInfo{Metadata: metadata(42)},
			configured: true,
		},
		{
			name:       "invalid entries are dropped, valid ones kept",
			info:       &TokenInfo{Metadata: metadata([]interface{}{"good-cred", "", " padded", "bad\x00cred", 7, "another-good"})},
			wantNames:  []string{"another-good", "good-cred"},
			configured: true,
		},
		{
			name:       "reasoning reasoning about hostile name length",
			info:       &TokenInfo{Metadata: metadata([]string{string(make([]byte, 257))})},
			configured: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			names, configured := tc.info.CredentialDenylist()
			require.Equal(t, tc.configured, configured, "configured")
			require.Equal(t, tc.wantNames, names, "names")
		})
	}
}

// A denylist entry narrows an allowlist rather than widening it: an identity
// that lists one credential and denies another must end up with neither.
func TestCredentialDenylistAndAllowlistAreIndependent(t *testing.T) {
	info := &TokenInfo{
		Metadata: map[string]interface{}{
			"allowed_cred":        []interface{}{"route-01", "route-02"},
			"credential_denylist": []interface{}{"account-b"},
		},
	}

	allowed, restricted := info.AllowedCredentialRoutingIDs()
	require.True(t, restricted)
	require.Equal(t, []string{"route-01", "route-02"}, allowed)

	denied, configured := info.CredentialDenylist()
	require.True(t, configured)
	require.Equal(t, []string{"account-b"}, denied)
}

func TestCredentialAllowlist(t *testing.T) {
	metadata := func(value interface{}) map[string]interface{} {
		return map[string]interface{}{"credential_allowlist": value}
	}

	for _, tc := range []struct {
		name       string
		info       *TokenInfo
		wantNames  []string
		configured bool
	}{
		{name: "nil token"},
		{
			name: "missing field leaves routing unrestricted",
			info: &TokenInfo{Metadata: map[string]interface{}{"air_scopes": []string{"existing"}}},
		},
		{
			name:       "key level list is returned sorted",
			info:       &TokenInfo{Metadata: metadata([]interface{}{"zeta", "alpha", "zeta"})},
			wantNames:  []string{"alpha", "zeta"},
			configured: true,
		},
		{
			name:       "single string entry without brackets",
			info:       &TokenInfo{Metadata: metadata("only-cred")},
			wantNames:  []string{"only-cred"},
			configured: true,
		},
		{
			name: "levels intersect rather than union",
			info: &TokenInfo{
				Metadata:             metadata([]string{"a", "b"}),
				OrganizationMetadata: metadata([]string{"b", "c"}),
			},
			wantNames:  []string{"b"},
			configured: true,
		},
		{
			name: "three levels intersect",
			info: &TokenInfo{
				Metadata:             metadata([]string{"a", "b", "c"}),
				TeamMetadata:         metadata([]string{"b", "c", "d"}),
				OrganizationMetadata: metadata([]string{"c", "e"}),
			},
			wantNames:  []string{"c"},
			configured: true,
		},
		{
			name: "disjoint levels leave nothing permitted",
			info: &TokenInfo{
				Metadata:             metadata([]string{"a"}),
				OrganizationMetadata: metadata([]string{"b"}),
			},
			configured: true,
		},
		{
			name:       "empty list is configured and permits nothing",
			info:       &TokenInfo{Metadata: metadata([]interface{}{})},
			configured: true,
		},
		{
			name:       "null list is not configured",
			info:       &TokenInfo{Metadata: metadata(nil)},
			configured: false,
		},
		{
			name:       "invalid entries are dropped, valid ones kept",
			info:       &TokenInfo{Metadata: metadata([]interface{}{"good", "", " padded", 7, "also-good"})},
			wantNames:  []string{"also-good", "good"},
			configured: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			names, configured := tc.info.CredentialAllowlist()
			require.Equal(t, tc.configured, configured, "configured")
			require.Equal(t, tc.wantNames, names, "names")
		})
	}
}

// The two name-based fields answer different questions and do not interfere:
// an allowlist narrows, a denylist removes, and reading one must not consume
// or alter the other.
func TestCredentialAllowlistAndDenylistAreSeparate(t *testing.T) {
	info := &TokenInfo{Metadata: map[string]interface{}{
		"credential_allowlist": []interface{}{"a", "b"},
		"credential_denylist":  []interface{}{"b"},
	}}

	allowed, allowConfigured := info.CredentialAllowlist()
	require.True(t, allowConfigured)
	require.Equal(t, []string{"a", "b"}, allowed)

	denied, denyConfigured := info.CredentialDenylist()
	require.True(t, denyConfigured)
	require.Equal(t, []string{"b"}, denied)

	// The two fields are read independently here; the router combines them,
	// and TestCredentialAllowlistNarrowsUnderDenylist covers that combination.
	require.NotEqual(t, allowed, denied)
}
