package cryptoutils

import (
	"errors"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
)

// Both shapes sit in one database: LiteLLM encrypts what it writes, and the account catalog projects plain values
// itself. A plain value is not a decrypt failure, and treating it as one is what filled the router's log with
// "Failed to decrypt credential params" on every credential, every sync - there was nothing wrong with the row.
func TestDecryptLeavesTheCatalogsPlainValuesAlone(t *testing.T) {
	base, key, project, location, model :=
		"https://llm.morerouter.com/v1", "sk-ant-plain", "agile-planet-482213-g2", "us-central1", "claude-opus-5"
	p := &queries.CredentialLiteLLMParams{
		APIBase: &base, APIKey: &key, VertexProject: &project, VertexLocation: &location, Model: &model,
	}

	if err := DecryptCredentialLiteLLMParams(p, "master-key"); err != nil {
		t.Fatalf("plain values must not fail decryption: %v", err)
	}
	if *p.APIBase != base || *p.APIKey != key || *p.VertexProject != project || *p.VertexLocation != location || *p.Model != model {
		t.Errorf("a plain value was changed: %+v", p)
	}
}

// A value that is ciphertext and does not open is a real failure: the master key is wrong, or the row was written with
// another one. That must still be reported - the point is to stop reporting the other case, not every case.
func TestDecryptReportsCiphertextThatDoesNotOpen(t *testing.T) {
	enc, err := EncryptValueHelper("", "the-key-that-wrote-it")
	if err != nil {
		t.Fatalf("encrypt: %v", err)
	}
	p := &queries.CredentialLiteLLMParams{APIKey: &enc}

	err = DecryptCredentialLiteLLMParams(p, "a-different-master-key")
	if err == nil {
		t.Fatal("ciphertext under another key must be reported")
	}
	if errors.Is(err, ErrNotCiphertext) {
		t.Errorf("want a decryption failure, got %v", err)
	}
}

func TestDecryptValueHelperSeparatesPlaintextFromCiphertext(t *testing.T) {
	for _, plain := range []string{
		"https://api.openai.example/v1", // a URL: not base64 at all
		"us-central1",                   // a short plain word
		"QUJDREVGR0hJSktMTU5PUA==",      // valid base64, but 16 bytes: no room for a nonce and a tag
	} {
		got, err := DecryptValueHelper(plain, "api_base", "master-key")
		if !errors.Is(err, ErrNotCiphertext) {
			t.Errorf("%q: want ErrNotCiphertext, got %v", plain, err)
		}
		if got != plain {
			t.Errorf("%q: the value must come back unchanged, got %q", plain, got)
		}
	}
}
