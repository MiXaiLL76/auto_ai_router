package secretref

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// mounted writes a file into a directory standing in for the catalog's mount point, and returns both.
func mounted(t *testing.T, name, content string) (base, path string) {
	t.Helper()
	base = filepath.Join(t.TempDir(), "secrets") + "/"
	if err := os.MkdirAll(base, 0o755); err != nil {
		t.Fatal(err)
	}
	path = filepath.Join(base, name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return base, path
}

func TestResolveReadsAFileUnderTheCatalogDirectory(t *testing.T) {
	base, path := mounted(t, "morerouter", "sk-live-123\n")

	got, err := resolveIn(base, ReferencePrefix+path)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	// A Secret mounted by kubelet ends with a newline; the provider's key does not have one.
	if got != "sk-live-123" {
		t.Errorf("value = %q, want the file's contents with the newline stripped", got)
	}
}

func TestResolveLeavesEverythingElseAlone(t *testing.T) {
	// The resolver runs on every credential of every sync: a value it does not recognise must pass through, or an
	// existing route goes down with the one that uses `file:`.
	for _, value := range []string{
		"",                   // nothing stated
		"sk-plain-key",       // the key in the row itself
		"os.environ/KEY01",   // the env reference the catalog still writes for infra-declared keys
		"vault:some:api_key", // a scheme this router does not read
	} {
		got, err := Resolve(value)
		if err != nil {
			t.Errorf("Resolve(%q): %v", value, err)
		}
		if got != value {
			t.Errorf("Resolve(%q) = %q, want it unchanged", value, got)
		}
	}
}

func TestResolveRefusesAPathOutsideTheCatalog(t *testing.T) {
	base, _ := mounted(t, "present", "k")

	for _, path := range []string{
		"/etc/passwd",
		"../../../etc/passwd",
		base + "../outside",
		"/etc/air/secretsX/key",
		"",
	} {
		if _, err := resolveIn(base, ReferencePrefix+path); !errors.Is(err, ErrOutsideCatalog) {
			t.Errorf("resolve(%q) = %v, want ErrOutsideCatalog", path, err)
		}
	}
}

func TestResolveReportsAMissingFileAsSuch(t *testing.T) {
	// The distinction is the caller's: a file that is not there yet is a credential to leave out of the snapshot (the
	// next sync may have it), not a fault that stops the pass.
	base, _ := mounted(t, "present", "k")

	_, err := resolveIn(base, ReferencePrefix+base+"not-mounted-yet")
	if !errors.Is(err, ErrMissingFile) {
		t.Errorf("want ErrMissingFile, got %v", err)
	}
}

func TestResolveRefusesADirectoryAndAnOversizedFile(t *testing.T) {
	base, _ := mounted(t, "present", "k")

	if _, err := resolveIn(base, ReferencePrefix+base); err == nil {
		t.Error("the mount point as a path is not a credential file")
	}
	big, path := mounted(t, "big", strings.Repeat("a", MaxCredentialSecretBytes+1))
	if _, err := resolveIn(big, ReferencePrefix+path); err == nil {
		t.Error("a file over the limit must not resolve")
	}
}

func TestResolveKeepsTheValueOutOfAnError(t *testing.T) {
	// The caller logs the error; a path in it would name what the reference exists to keep out of the log.
	base, _ := mounted(t, "present", "k")
	want := base + "ghost"

	_, err := resolveIn(base, ReferencePrefix+want)
	if err == nil {
		t.Fatal("a missing file is an error")
	}
	if strings.Contains(err.Error(), want) {
		t.Errorf("error %q names the path %q", err, want)
	}
}

func TestResolveServiceAccountReadsAVertexMountAndLeavesAPlainPathAlone(t *testing.T) {
	account := `{"type":"service_account","project_id":"p"}`
	base, path := mounted(t, "p.json", account+"\n")

	got, err := resolveServiceAccountIn(base, ReferencePrefix+path)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if got != account {
		t.Errorf("value = %q, want the file's JSON with the newline stripped", got)
	}

	// config.yaml states a plain path, and the token manager opens it as one: the resolver must not touch it.
	plain := "/app/creds/p.json"
	if got, err := resolveServiceAccountIn(base, plain); err != nil || got != plain {
		t.Errorf("resolve(%q) = %q, %v; want it unchanged", plain, got, err)
	}
}

func TestResolveServiceAccountKeepsTheFileInsideItsDirectory(t *testing.T) {
	base, _ := mounted(t, "present", "{}")
	for _, path := range []string{"/etc/passwd", base + "../../outside.json", ""} {
		if _, err := resolveServiceAccountIn(base, ReferencePrefix+path); !errors.Is(err, ErrOutsideCatalog) {
			t.Errorf("resolve(%q) = %v, want ErrOutsideCatalog", path, err)
		}
	}
	if _, err := resolveServiceAccountIn(base, ReferencePrefix+base+"later.json"); !errors.Is(err, ErrMissingFile) {
		t.Errorf("want ErrMissingFile for a file not written yet, got %v", err)
	}
}
