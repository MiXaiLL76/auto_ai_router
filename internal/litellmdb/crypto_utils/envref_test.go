package cryptoutils

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
)

// A catalog stores keys as Vault references, not ciphertext. Decrypting a reference must leave it untouched (it is
// resolved later), and must not fail the whole credential.
func TestDecryptLeavesAnEnvReferenceAlone(t *testing.T) {
	ref := "os.environ/KEY01"
	p := &queries.CredentialLiteLLMParams{APIKey: &ref}
	if err := DecryptCredentialLiteLLMParams(p, "master-key"); err != nil {
		t.Fatalf("a reference must not fail decryption: %v", err)
	}
	if *p.APIKey != "os.environ/KEY01" {
		t.Errorf("api_key: %q, want the reference untouched", *p.APIKey)
	}
}

// Ciphertext still decrypts, so the skip did not break the normal path.
func TestDecryptStillDecryptsCiphertext(t *testing.T) {
	const key = "master-key"
	enc, err := EncryptValueHelper("sk-real", key)
	if err != nil {
		t.Fatalf("encrypt: %v", err)
	}
	p := &queries.CredentialLiteLLMParams{APIKey: &enc}
	if err := DecryptCredentialLiteLLMParams(p, key); err != nil {
		t.Fatalf("decrypt: %v", err)
	}
	if *p.APIKey != "sk-real" {
		t.Errorf("api_key: %q, want sk-real", *p.APIKey)
	}
}
