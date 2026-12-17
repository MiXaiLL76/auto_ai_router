package config

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestCredentialGroupPolicyYAML(t *testing.T) {
	var cred CredentialConfig
	require.NoError(t, yaml.Unmarshal([]byte(`
name: lithos-1
type: openai
base_url: https://api.example.com
api_key: key
rpm: 100
group: lithos
group_policy:
  first_token_timeout: 2s
  response_header_timeout: 3.5
  attempt_timeout_ban: 5m
  ban_scope: all
`), &cred))

	assert.Equal(t, "lithos", cred.Group)
	require.NotNil(t, cred.GroupPolicy)
	assert.Equal(t, 2*time.Second, cred.GroupPolicy.FirstTokenTimeout)
	assert.Equal(t, 3500*time.Millisecond, cred.GroupPolicy.ResponseHeaderTimeout)
	assert.Equal(t, 5*time.Minute, cred.GroupPolicy.AttemptTimeoutBan)
	assert.Equal(t, "all", cred.GroupPolicy.BanScope)
	assert.True(t, cred.GroupPolicy.HasTimeoutLimit())

	defaultScope := GroupPolicy{}
	require.NoError(t, yaml.Unmarshal([]byte("ban_scope: \"\"\n"), &defaultScope))
	assert.Equal(t, "model", defaultScope.BanScope)
	assert.False(t, defaultScope.HasTimeoutLimit())
}

func TestCredentialGroupPolicyInvalid(t *testing.T) {
	for _, tc := range []struct {
		name string
		yaml string
		want string
	}{
		{"duration", "name: c\ngroup_policy:\n  first_token_timeout: soon\n", "group_policy.first_token_timeout"},
		{"scope", "name: c\ngroup_policy:\n  ban_scope: team\n", "group_policy.ban_scope"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var cred CredentialConfig
			err := yaml.Unmarshal([]byte(tc.yaml), &cred)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.want)
		})
	}
}

func TestCredentialMultiGroupYAML(t *testing.T) {
	var cred CredentialConfig
	require.NoError(t, yaml.Unmarshal([]byte(`
name: lithos-1
type: openai
base_url: https://api.example.com
api_key: key
groups: [lithos, cheap]
group_policies:
  lithos:
    first_token_timeout: 2s
    attempt_timeout_ban: 5m
  cheap:
    response_header_timeout: 3s
    ban_scope: all
`), &cred))

	require.Equal(t, []string{"lithos", "cheap"}, cred.CredentialGroups())
	assert.Equal(t, "lithos", cred.Group)
	require.NotNil(t, cred.GroupPolicyFor("lithos"))
	assert.Equal(t, 2*time.Second, cred.GroupPolicyFor("lithos").FirstTokenTimeout)
	require.NotNil(t, cred.GroupPolicyFor("cheap"))
	assert.Equal(t, 3*time.Second, cred.GroupPolicyFor("cheap").ResponseHeaderTimeout)
	assert.Equal(t, "all", cred.GroupPolicyFor("cheap").BanScope)
	assert.Nil(t, cred.GroupPolicyFor("missing"))
}
