package models

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestDeniedCredentialNames(t *testing.T) {
	for _, test := range []struct {
		name, rules string
		want        []string
		invalid     bool
	}{
		{name: "null", rules: `null`},
		{name: "empty", rules: `[]`},
		{name: "all models", rules: `[{"credentials":["provider-b","provider-a","provider-b"]}]`, want: []string{"provider-a", "provider-b"}},
		{name: "matching model", rules: `[{"models":["model-a"],"credentials":["provider-a"]}]`, want: []string{"provider-a"}},
		{name: "other model", rules: `[{"models":["model-b"],"credentials":["provider-a"]}]`},
		{name: "wrong shape", rules: `{}`, invalid: true},
		{name: "null rule", rules: `[null]`, invalid: true},
		{name: "missing routes", rules: `[{"models":["model-a"]}]`, invalid: true},
		{name: "empty models", rules: `[{"models":[],"credentials":["provider-a"]}]`, invalid: true},
		{name: "wildcard", rules: `[{"models":["model-*"],"credentials":["provider-a"]}]`, invalid: true},
		{name: "unknown field", rules: `[{"model":["model-a"],"credentials":["provider-a"]}]`, invalid: true},
		{name: "routing IDs are not accepted", rules: `[{"routing_ids":["route-01"]}]`, invalid: true},
		{name: "empty credential name", rules: `[{"credentials":[""]}]`, invalid: true},
		{name: "padded credential name", rules: `[{"credentials":[" provider-a"]}]`, invalid: true},
		{name: "long credential name", rules: `[{"credentials":["` + strings.Repeat("x", 257) + `"]}]`, invalid: true},
		{name: "invalid unmatched rule", rules: `[{"models":["model-b"],"credentials":["invalid\naccount"]}]`, invalid: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			var rules any
			require.NoError(t, json.Unmarshal([]byte(test.rules), &rules))
			info := &TokenInfo{Metadata: map[string]any{"air_route_denials": rules}}
			names, err := info.DeniedCredentialNames(func(models []string) bool { return slices.Contains(models, "model-a") })
			if test.invalid {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
				require.Equal(t, test.want, names)
			}
		})
	}
}

func TestCredentialDenialsUnionParentsAndRejectOversizedPolicy(t *testing.T) {
	metadata := func(name string) map[string]any {
		return map[string]any{"air_route_denials": []map[string]any{{"credentials": []string{name}}}}
	}
	info := &TokenInfo{OrganizationMetadata: metadata("provider-a"), TeamMetadata: metadata("provider-b"), Metadata: metadata("provider-c")}
	names, err := info.DeniedCredentialNames(nil)
	require.NoError(t, err)
	require.Equal(t, []string{"provider-a", "provider-b", "provider-c"}, names)
	info.Metadata = map[string]any{"air_route_denials": strings.Repeat("x", 64*1024)}
	_, err = info.DeniedCredentialNames(nil)
	require.Error(t, err)
	info.IsMasterKey = true
	names, err = info.DeniedCredentialNames(nil)
	require.NoError(t, err)
	require.Empty(t, names)
}
