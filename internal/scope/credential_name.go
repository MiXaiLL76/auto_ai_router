package scope

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

const maxCredentialNameBytes = 256

// ValidCredentialName checks a credential name as it may appear in LiteLLM
// metadata. The rules match what the router accepts when serving a credential
// denylist over the wire (see proxy.validCredentialDenylistName): a nonempty
// value under the length cap, no surrounding whitespace, valid UTF-8 and no
// control characters.
//
// Kept here rather than in the proxy package because both the metadata reader
// (litellmdb/models) and the config validator need it, and neither may import
// the proxy.
func ValidCredentialName(name string) bool {
	if name == "" || strings.TrimSpace(name) != name || !utf8.ValidString(name) || len(name) > maxCredentialNameBytes {
		return false
	}
	for _, character := range name {
		if unicode.IsControl(character) {
			return false
		}
	}
	return true
}
