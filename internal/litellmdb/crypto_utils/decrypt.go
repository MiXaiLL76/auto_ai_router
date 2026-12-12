// Package cryptoutils decrypts LiteLLM-encrypted credential values.
package cryptoutils

import (
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/secretref"
	"golang.org/x/crypto/nacl/secretbox"
)

func DecryptValue(value []byte, signingKey string) (string, error) {
	if len(value) == 0 {
		return "", nil
	}

	// 1. Получаем 32-байтный ключ через SHA-256 (аналог hashlib.sha256)
	hash := sha256.Sum256([]byte(signingKey))
	var secretKey [32]byte
	copy(secretKey[:], hash[:])

	// 2. В NaCl SecretBox первые 24 байта зашифрованного сообщения — это Nonce (одноразовый код)
	if len(value) < 24 {
		return "", fmt.Errorf("ciphertext too short")
	}

	var nonce [24]byte
	copy(nonce[:], value[:24])
	ciphertext := value[24:]

	// 3. Дешифровка
	// Open расшифровывает и проверяет аутентичность (Poly1305)
	opened, ok := secretbox.Open(nil, ciphertext, &nonce, &secretKey)
	if !ok {
		return "", fmt.Errorf("decryption failed (invalid key or tampered data)")
	}
	return string(opened), nil
}

// ErrNotCiphertext reports a value that is not LiteLLM ciphertext at all - a plaintext written into the table by
// another tool. It is not a failure: the caller keeps the value and acts on it, and there is nothing to log.
//
// Both shapes occur in one database. LiteLLM encrypts what it writes; the account catalog projects its rows itself
// (`account-service`, `services/litellm_rows.py`) and writes the plain values - `api_base` as a URL, `vertex_project`
// as a project id, a model id. Every such field used to fail the base64 decode and be logged as "Failed to decrypt
// credential params" on every credential, every sync, which is noise: there was nothing wrong with the row.
var ErrNotCiphertext = errors.New("value is not ciphertext")

// nonceSize and tagSize are NaCl secretbox's framing, which LiteLLM's format is: 24 bytes of nonce followed by the
// sealed message. A decoded value shorter than both cannot be ciphertext.
const (
	nonceSize = 24
	tagSize   = 16
)

// DecryptValueHelper decrypts a LiteLLM-encrypted value. A value that cannot be ciphertext at all comes back
// unchanged with ErrNotCiphertext: bad base64, or too short to hold a nonce and a tag.
func DecryptValueHelper(value string, key string, signingKey string) (string, error) {
	// Попытка декодирования Base64 (сначала URL-safe, затем Standard)
	decoded, err := base64.URLEncoding.DecodeString(value)
	if err != nil {
		// Если не вышло URL-safe, пробуем стандартный (аналог fallback в Python)
		decoded, err = base64.StdEncoding.DecodeString(value)
		if err != nil {
			return value, ErrNotCiphertext
		}
	}
	if len(decoded) < nonceSize+tagSize {
		return value, ErrNotCiphertext
	}

	// Вызов основной функции дешифровки
	decrypted, err := DecryptValue(decoded, signingKey)
	if err != nil {
		// Valid base64 of at least a nonce and a tag, but it does not open: this is ciphertext, and the master key is
		// wrong (or the row was written with another one). Worth a warning - unlike the plaintext above.
		return "", fmt.Errorf("decrypting %s: %w", key, err)
	}

	return decrypted, nil
}

// DecryptCredentialLiteLLMParams decrypts the encrypted fields of a row in place. A field that is not ciphertext (a
// reference, or a plaintext the catalog wrote) is left as it is and is not an error; every field is tried, so one
// plaintext does not stop the others from being decrypted. The returned error joins only the real failures - a value
// that is ciphertext and does not open, which means the master key is wrong.
func DecryptCredentialLiteLLMParams(params *queries.CredentialLiteLLMParams, signingKey string) error {
	if params == nil {
		return nil
	}

	var failures []error
	decryptField := func(fieldName string, ptr **string) {
		if *ptr == nil || **ptr == "" {
			return
		}
		// A reference the catalog writes is not ciphertext: it names where the value is, and it is resolved later
		// (`config.ResolveEnvString` for `os.environ/`, `secretref.Resolve` for `file:`). Trying to decrypt one only
		// logs a warning per credential, per sync, and - worse - a value that happens to be valid base64 of 24+ bytes
		// would decrypt to garbage or fail as "tampered". Leave it as it is.
		if strings.HasPrefix(**ptr, "os.environ/") || secretref.IsReference(**ptr) {
			return
		}
		decrypted, err := DecryptValueHelper(**ptr, fieldName, signingKey)
		switch {
		case errors.Is(err, ErrNotCiphertext):
			return
		case err != nil:
			failures = append(failures, err)
			return
		}
		*ptr = &decrypted
	}

	decryptField("api_base", &params.APIBase)
	decryptField("api_key", &params.APIKey)
	decryptField("vertex_project", &params.VertexProject)
	decryptField("vertex_location", &params.VertexLocation)
	decryptField("vertex_credentials", &params.VertexCredentials)
	decryptField("custom_llm_provider", &params.CustomLLMProviderName)
	decryptField("model", &params.Model)

	return errors.Join(failures...)
}
