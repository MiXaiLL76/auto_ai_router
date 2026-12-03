package models

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestDeniedCredentialRoutingIDs(t *testing.T) {
	for _, test := range []struct {
		name, rules string
		want        []string
		invalid     bool
	}{
		{name: "null", rules: `null`},
		{name: "empty", rules: `[]`},
		{name: "all models", rules: `[{"routing_ids":["route-02","route-01","route-02"]}]`, want: []string{"route-01", "route-02"}},
		{name: "matching model", rules: `[{"models":["model-a"],"routing_ids":["route-01"]}]`, want: []string{"route-01"}},
		{name: "other model", rules: `[{"models":["model-b"],"routing_ids":["route-01"]}]`},
		{name: "wrong shape", rules: `{}`, invalid: true},
		{name: "null rule", rules: `[null]`, invalid: true},
		{name: "missing routes", rules: `[{"models":["model-a"]}]`, invalid: true},
		{name: "empty models", rules: `[{"models":[],"routing_ids":["route-01"]}]`, invalid: true},
		{name: "wildcard", rules: `[{"models":["model-*"],"routing_ids":["route-01"]}]`, invalid: true},
		{name: "unknown field", rules: `[{"model":["model-a"],"routing_ids":["route-01"]}]`, invalid: true},
		{name: "invalid unmatched rule", rules: `[{"models":["model-b"],"routing_ids":["private-account"]}]`, invalid: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			var rules any
			require.NoError(t, json.Unmarshal([]byte(test.rules), &rules))
			info := &TokenInfo{Metadata: map[string]any{"air_route_denials": rules}}
			ids, err := info.DeniedCredentialRoutingIDs(func(models []string) bool { return slices.Contains(models, "model-a") })
			if test.invalid {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
				require.Equal(t, test.want, ids)
			}
		})
	}
}

func TestCredentialDenialsUnionParentsAndRejectOversizedPolicy(t *testing.T) {
	metadata := func(id string) map[string]any {
		return map[string]any{"air_route_denials": []map[string]any{{"routing_ids": []string{id}}}}
	}
	info := &TokenInfo{OrganizationMetadata: metadata("route-01"), TeamMetadata: metadata("route-02"), Metadata: metadata("route-03")}
	ids, err := info.DeniedCredentialRoutingIDs(nil)
	require.NoError(t, err)
	require.Equal(t, []string{"route-01", "route-02", "route-03"}, ids)
	info.Metadata = map[string]any{"air_route_denials": strings.Repeat("x", 64*1024)}
	_, err = info.DeniedCredentialRoutingIDs(nil)
	require.Error(t, err)
	info.IsMasterKey = true
	ids, err = info.DeniedCredentialRoutingIDs(nil)
	require.NoError(t, err)
	require.Empty(t, ids)
}
