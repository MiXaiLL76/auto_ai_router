package config

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestKeyCredentialDenialsConfig(t *testing.T) {
	for _, section := range []string{"key_credential_denials", "key_credential_allowlists"} {
		t.Run(section, func(t *testing.T) { testKeyCredentialRulesConfig(t, section) })
	}
}

func testKeyCredentialRulesConfig(t *testing.T, section string) {
	hash := strings.Repeat("a", 64)
	t.Setenv("TEST_DENIAL_KEY_HASH", hash)
	t.Setenv("MISSING_DENIAL_KEY_HASH", "")
	var cfg Config
	require.NoError(t, yaml.Unmarshal([]byte(section+`:
  - key_hash: os.environ/TEST_DENIAL_KEY_HASH
    models: [public/model-a, public/model-b]
    credentials: [provider-a, provider-b]
  - key_hash: os.environ/TEST_DENIAL_KEY_HASH
    credentials: [provider-c]
`), &cfg))
	cfg.Fail2Ban.MaxAttempts, cfg.LiteLLMDB.Enabled = 1, true
	require.NoError(t, cfg.validateAccess())
	rules := cfg.KeyCredentialDenials
	if section == "key_credential_allowlists" {
		rules = cfg.KeyCredentialAllows
	}
	require.Len(t, rules, 2)
	require.Equal(t, hash, rules[0].KeyHash)
	require.Equal(t, []string{"public/model-a", "public/model-b"}, rules[0].Models)
	require.Equal(t, []string{"provider-a", "provider-b"}, rules[0].Credentials)
	require.Nil(t, rules[1].Models)

	for _, fields := range []string{
		"key_hash: invalid\ncredentials: [provider]",
		"key_hash: os.environ/MISSING_DENIAL_KEY_HASH\ncredentials: [provider]",
		"key_hash: " + hash + "\ncredentials: []",
		"key_hash: " + hash + "\ncredentials: [provider]\nmodels: []",
		"key_hash: " + hash + "\ncredentials: [provider]\nmodels: ['public/*']",
		"key_hash: " + hash + "\ncredentials: [' provider']",
		"key_hash: " + hash + "\ncredentials: [provider]\nmodel: public/typo",
		"key_hash: " + hash + "\nkey_hash: " + hash + "\ncredentials: [provider]",
	} {
		t.Run(fields, func(t *testing.T) {
			var invalid Config
			err := yaml.Unmarshal([]byte(section+":\n  - "+strings.ReplaceAll(fields, "\n", "\n    ")), &invalid)
			if err == nil {
				invalid.Fail2Ban.MaxAttempts, invalid.LiteLLMDB.Enabled = 1, true
				err = invalid.validateAccess()
			}
			require.Error(t, err)
		})
	}
}
