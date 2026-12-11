// Package secretref resolves a credential value that names a file instead of holding a secret itself.
//
// The account catalog (`account-service`) keeps provider keys in Vault and never stores a value. A key it also mounts
// into this router's pod (`k8s/apps/air` in llm-router-org/infra: the Secret `router-catalog-secrets` at
// `/etc/air/secrets`) reaches a LiteLLM row as `file:/etc/air/secrets/<name>`, so the router reads the file instead of
// keeping the key in Postgres - and a rotated key is live after the next snapshot, with no restart.
//
// Only `file:` is resolved here. A plain value, and a future scheme, pass through unchanged: the resolver is on the
// path of every credential, and turning an unknown string into an error would take every existing route down.
package secretref

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

// MaxCredentialSecretBytes is the largest file a credential may be read from (32 KiB). A provider key is a few dozen
// bytes; anything near this bound is a mistake (a JSON blob, a log), not a key, and reading it into memory on every
// snapshot would be a cost with no use.
const MaxCredentialSecretBytes = 32 * 1024

// ReferencePrefix is what a row's value starts with when it names a file.
const ReferencePrefix = "file:"

// DirectoryPrefix is where the catalog's own ExternalSecret is mounted. A `file:` reference must stay inside it:
// the row comes from a database, and a row is not allowed to name `/etc/shadow` or a token file just because it can
// spell a path. Infra's admission policy limits what account-service may write; this is the router's own line.
const DirectoryPrefix = "/etc/air/secrets/"

var (
	// ErrOutsideCatalog is a `file:` path that does not name a file under DirectoryPrefix.
	ErrOutsideCatalog = errors.New("credential file is outside the catalog's directory")
	// ErrMissingFile is a `file:` path that names nothing: the key is not there yet (ESO has not synced it, or the
	// account was removed).
	ErrMissingFile = errors.New("credential file is not there")
)

// IsReference reports whether a value names a file rather than holding a key.
func IsReference(value string) bool {
	return strings.HasPrefix(value, ReferencePrefix)
}

// Resolve returns the value a credential acts on: the file's contents for a `file:` reference, the value itself
// otherwise. A trailing newline is stripped (what a mounted Secret file ends with), the result must be UTF-8, and
// neither the value nor the path appears in an error: the caller logs these.
func Resolve(value string) (string, error) {
	return resolveIn(DirectoryPrefix, value)
}

// resolveIn is Resolve against a stated directory, so a test can build a mount point of its own.
func resolveIn(base, value string) (string, error) {
	if !IsReference(value) {
		return value, nil
	}
	path := strings.TrimPrefix(value, ReferencePrefix)
	if path == "" {
		return "", fmt.Errorf("%w: no path after %q", ErrOutsideCatalog, ReferencePrefix)
	}
	if hasPathTraversal(path) {
		return "", fmt.Errorf("%w: path contains a %q segment", ErrOutsideCatalog, "..")
	}
	clean := filepath.Clean(path)
	// Clean is not enough on its own: `/etc/air/secrets/../../etc/passwd` cleans to `/etc/etc/passwd`, which is outside
	// anyway, but the check belongs on the cleaned path so that a symlinked parent cannot widen it either.
	if !strings.HasPrefix(clean, base) || clean == base {
		return "", fmt.Errorf("%w: not under %s", ErrOutsideCatalog, base)
	}
	info, err := os.Stat(clean)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", ErrMissingFile
		}
		return "", fmt.Errorf("credential file could not be read: %w", errors.Unwrap(err))
	}
	if info.IsDir() {
		return "", fmt.Errorf("%w: it is a directory", ErrOutsideCatalog)
	}
	if info.Size() > MaxCredentialSecretBytes {
		return "", fmt.Errorf("credential file is larger than %d bytes", MaxCredentialSecretBytes)
	}
	data, err := os.ReadFile(clean)
	if err != nil {
		return "", fmt.Errorf("credential file could not be read: %w", errors.Unwrap(err))
	}
	if !utf8.Valid(data) {
		return "", errors.New("credential file is not UTF-8")
	}
	return strings.TrimSuffix(string(data), "\n"), nil
}

// hasPathTraversal reports a `..` segment, before Clean folds it away.
func hasPathTraversal(path string) bool {
	for _, part := range strings.Split(filepath.ToSlash(path), "/") {
		if part == ".." {
			return true
		}
	}
	return false
}
