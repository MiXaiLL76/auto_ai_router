package scope

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestCredentialNameRestriction(t *testing.T) {
	public := PublicContext()
	first := public.RestrictCredentialNames([]string{"account-a", "account-b"})
	narrowed := first.RestrictCredentialNames([]string{"account-b", "account-c"})
	empty := first.RestrictCredentialNames([]string{"missing"})
	require.True(t, first.AllowsCredentialName("account-a"))
	require.False(t, narrowed.AllowsCredentialName("account-a"))
	require.True(t, narrowed.AllowsCredentialName("account-b"))
	require.False(t, narrowed.AllowsCredentialName("account-c"))
	require.False(t, first.AllowsCredentialName("Account-A"))
	require.True(t, empty.HasScopes())
	require.False(t, empty.AllowsCredentialName("account-a"))
	require.True(t, first.AllowsCredentialID(""))
	require.False(t, first.RestrictCredentialIDs([]string{""}).AllowsCredentialID(""))
	require.NotEqual(t, public.Key(), empty.Key())
	require.NotEqual(t, first.Key(), narrowed.Key())
	require.Equal(t, first.Key(), public.RestrictCredentialNames([]string{"account-b", "account-a"}).Key())
	require.NotEqual(t, public.RestrictCredentialNames([]string{"a", "b"}).Key(), public.RestrictCredentialNames([]string{"a,b"}).Key())
	combined := first.RestrictCredentialIDs([]string{"route-01"})
	require.False(t, combined.AllowsCredentialID("route-02"))
	require.True(t, combined.AllowsCredentialID("route-01"))
	require.False(t, combined.AllowsCredentialName("account-c"))
	require.NotEqual(t, first.Key(), combined.Key())
	require.Equal(t, public.Key(), combined.WithoutCredentialRestriction().Key())
	direct := public.RestrictToDirectCredentials()
	require.True(t, direct.HasCredentialRestriction())
	require.True(t, direct.AllowsCredentialName("new-account"))
	require.True(t, direct.AllowsCredentialID(""))
	require.NotEqual(t, public.Key(), direct.Key())
	require.Equal(t, public.Key(), direct.WithoutCredentialRestriction().Key())
}
