package config

import (
	"encoding/hex"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"gopkg.in/yaml.v3"
)

// KeyCredentialDenial is an operator-owned rule in the server configuration.
// KeyHash is the authenticated LiteLLM token's SHA-256, never its mutable alias.
type KeyCredentialDenial struct {
	KeyHash     string   `yaml:"key_hash"`
	Models      []string `yaml:"models,omitempty"`
	Credentials []string `yaml:"credentials"`
}

func (r *KeyCredentialDenial) UnmarshalYAML(node *yaml.Node) error {
	if node.Kind != yaml.MappingNode {
		return fmt.Errorf("key credential denial must be a mapping")
	}
	for i := 0; i < len(node.Content); i += 2 {
		switch node.Content[i].Value {
		case "key_hash", "models", "credentials":
		default:
			return fmt.Errorf("key credential denial: unknown field %q", node.Content[i].Value)
		}
	}
	type rawRule KeyCredentialDenial
	var raw rawRule
	if err := node.Decode(&raw); err != nil {
		return err
	}
	*r = KeyCredentialDenial(raw)
	r.KeyHash = resolveEnvString(r.KeyHash)
	return nil
}

func validateKeyCredentialDenials(rules []KeyCredentialDenial) error {
	if len(rules) > 1024 {
		return fmt.Errorf("key_credential_denials exceeds 1024 rules")
	}
	for i, rule := range rules {
		hash, err := hex.DecodeString(rule.KeyHash)
		if err != nil || len(hash) != 32 || strings.ToLower(rule.KeyHash) != rule.KeyHash {
			return fmt.Errorf("key_credential_denials[%d]: key_hash must be a lowercase SHA-256", i)
		}
		if len(rule.Credentials) == 0 || len(rule.Credentials) > 1024 {
			return fmt.Errorf("key_credential_denials[%d]: credentials must contain 1 to 1024 names", i)
		}
		if (rule.Models != nil && len(rule.Models) == 0) || len(rule.Models) > 1024 {
			return fmt.Errorf("key_credential_denials[%d]: models must be omitted or contain 1 to 1024 names", i)
		}
		for _, model := range rule.Models {
			if model == "" || strings.TrimSpace(model) != model || strings.ContainsAny(model, "*?\r\n\t") {
				return fmt.Errorf("key_credential_denials[%d]: invalid model name", i)
			}
		}
		for _, name := range rule.Credentials {
			if name == "" || len(name) > 256 || strings.TrimSpace(name) != name ||
				!utf8.ValidString(name) || strings.ContainsFunc(name, unicode.IsControl) {
				return fmt.Errorf("key_credential_denials[%d]: invalid credential name", i)
			}
		}
	}
	return nil
}
