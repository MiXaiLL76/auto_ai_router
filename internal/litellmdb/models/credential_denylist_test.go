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
			list := tc.info.CredentialDenylist()
			names, configured := list.Names, list.Configured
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

	denied := info.CredentialDenylist()
	require.True(t, denied.Configured)
	require.Equal(t, []string{"account-b"}, denied.Names)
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
			list := tc.info.CredentialAllowlist()
			names, configured := list.Names, list.Configured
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

	allowed := info.CredentialAllowlist()
	require.True(t, allowed.Configured)
	require.Equal(t, []string{"a", "b"}, allowed.Names)

	denied := info.CredentialDenylist()
	require.True(t, denied.Configured)
	require.Equal(t, []string{"b"}, denied.Names)

	// The two fields are read independently here; the router combines them,
	// and TestCredentialAllowlistNarrowsUnderDenylist covers that combination.
	require.NotEqual(t, allowed.Names, denied.Names)
}

// Names are matched case-insensitively: an operator who writes "Aggregator-01"
// while the credential is configured as "aggregator-01" must not get a
// restriction that validates, looks right, and silently never matches.
func TestCredentialDenylistNormalizesCase(t *testing.T) {
	info := &TokenInfo{Metadata: map[string]interface{}{
		"credential_denylist": []interface{}{"Aggregator-01", "SHARED-PROVIDER-KEY-2"},
	}}

	list := info.CredentialDenylist()
	require.True(t, list.Configured)
	require.Equal(t, []string{"aggregator-01", "shared-provider-key-2"}, list.Names)
}

func TestCredentialAllowlistNormalizesCase(t *testing.T) {
	info := &TokenInfo{Metadata: map[string]interface{}{
		"credential_allowlist": []interface{}{"Premium-OpenAI"},
	}}

	list := info.CredentialAllowlist()
	require.True(t, list.Configured)
	require.Equal(t, []string{"premium-openai"}, list.Names)
}

// A value that is not a list at all is reported, so a caller can warn. Without
// the signal the restriction is silently absent and indistinguishable from one
// that works.
func TestCredentialDenylistReportsMalformedLevels(t *testing.T) {
	for _, tc := range []struct {
		name      string
		info      *TokenInfo
		malformed []string
	}{
		{
			name:      "scalar at key level",
			info:      &TokenInfo{Metadata: map[string]interface{}{"credential_denylist": 42}},
			malformed: []string{"key"},
		},
		{
			name: "object at organization level",
			info: &TokenInfo{OrganizationMetadata: map[string]interface{}{
				"credential_denylist": map[string]interface{}{"a": 1},
			}},
			malformed: []string{"organization"},
		},
		{
			name: "two malformed levels",
			info: &TokenInfo{
				Metadata:     map[string]interface{}{"credential_denylist": 42},
				TeamMetadata: map[string]interface{}{"credential_denylist": true},
			},
			malformed: []string{"key", "team"},
		},
		{
			name: "one bad entry in a good list is not malformed",
			info: &TokenInfo{Metadata: map[string]interface{}{
				"credential_denylist": []interface{}{"good", 7},
			}},
		},
		{
			name: "absent field is not malformed",
			info: &TokenInfo{Metadata: map[string]interface{}{}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			list := tc.info.CredentialDenylist()
			require.Equal(t, tc.malformed, list.Malformed)
		})
	}
}

// A malformed allowlist permits nothing, which is the fail-closed half of the
// asymmetry: the level contributes no names, so the identity has no usable
// credential.
func TestCredentialAllowlistMalformedPermitsNothing(t *testing.T) {
	info := &TokenInfo{Metadata: map[string]interface{}{"credential_allowlist": 42}}

	list := info.CredentialAllowlist()
	require.True(t, list.Configured)
	require.Empty(t, list.Names)
	require.Equal(t, []string{"key"}, list.Malformed)
}

func TestCredentialListOverrides(t *testing.T) {
	t.Run("no override keeps the inherited union and intersection", func(t *testing.T) {
		info := &TokenInfo{
			Metadata:             map[string]interface{}{"credential_denylist": []string{"key-cred"}},
			TeamMetadata:         map[string]interface{}{"credential_denylist": []string{"team-cred"}},
			OrganizationMetadata: map[string]interface{}{"credential_denylist": []string{"org-cred"}},
		}
		require.Equal(t, []string{"key-cred", "org-cred", "team-cred"}, info.CredentialDenylist().Names)

		info = &TokenInfo{
			Metadata:             map[string]interface{}{"credential_allowlist": []string{"a", "b"}},
			OrganizationMetadata: map[string]interface{}{"credential_allowlist": []string{"b", "c"}},
		}
		require.Equal(t, []string{"b"}, info.CredentialAllowlist().Names)
	})

	t.Run("a key denylist override replaces the inherited denylist", func(t *testing.T) {
		info := &TokenInfo{
			Metadata: map[string]interface{}{
				"credential_denylist":          []string{"key-cred"},
				"credential_denylist_override": []string{"only-this"},
			},
			TeamMetadata:         map[string]interface{}{"credential_denylist": []string{"team-cred"}},
			OrganizationMetadata: map[string]interface{}{"credential_denylist": []string{"org-cred"}},
		}
		list := info.CredentialDenylist()
		require.True(t, list.Configured)
		require.Equal(t, []string{"only-this"}, list.Names)
	})

	t.Run("a team override beats the organization and is beaten by a key override", func(t *testing.T) {
		info := &TokenInfo{
			TeamMetadata: map[string]interface{}{
				"credential_allowlist_override": []string{"team-a", "team-b"},
			},
			OrganizationMetadata: map[string]interface{}{
				"credential_allowlist":          []string{"org-a"},
				"credential_allowlist_override": []string{"org-only"},
			},
		}
		require.Equal(t, []string{"team-a", "team-b"}, info.CredentialAllowlist().Names)

		info.Metadata = map[string]interface{}{"credential_allowlist_override": []string{"key-only"}}
		require.Equal(t, []string{"key-only"}, info.CredentialAllowlist().Names)
	})

	t.Run("an empty override is configured empty and permits nothing for an allowlist", func(t *testing.T) {
		info := &TokenInfo{
			Metadata:             map[string]interface{}{"credential_allowlist_override": []string{}},
			OrganizationMetadata: map[string]interface{}{"credential_allowlist": []string{"org-a"}},
		}
		list := info.CredentialAllowlist()
		require.True(t, list.Configured)
		require.Empty(t, list.Names)
	})

	t.Run("null override is not configured and falls through", func(t *testing.T) {
		info := &TokenInfo{
			Metadata:             map[string]interface{}{"credential_denylist_override": nil},
			OrganizationMetadata: map[string]interface{}{"credential_denylist": []string{"org-cred"}},
		}
		require.Equal(t, []string{"org-cred"}, info.CredentialDenylist().Names)
	})

	t.Run("malformed denylist override is reported and keeps the inherited denylist", func(t *testing.T) {
		info := &TokenInfo{
			Metadata:             map[string]interface{}{"credential_denylist_override": 42},
			OrganizationMetadata: map[string]interface{}{"credential_denylist": []string{"org-cred"}},
		}
		list := info.CredentialDenylist()
		require.Equal(t, []string{"org-cred"}, list.Names)
		require.Equal(t, []string{"key"}, list.Malformed)
	})

	t.Run("malformed allowlist override fails closed and is reported", func(t *testing.T) {
		info := &TokenInfo{
			Metadata:             map[string]interface{}{"credential_allowlist_override": 42},
			OrganizationMetadata: map[string]interface{}{"credential_allowlist": []string{"org-cred"}},
		}
		list := info.CredentialAllowlist()
		require.True(t, list.Configured)
		require.Empty(t, list.Names)
		require.Equal(t, []string{"key"}, list.Malformed)
	})
}
