package vaultsecret

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestMain stands in for the pod's own projected ServiceAccount token (ServiceAccountTokenPath),
// which does not exist outside a Kubernetes pod, with a fixture file: the fake Vault server never
// checks its contents.
func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "vaultsecret-test")
	if err != nil {
		panic(err)
	}
	tokenPath := filepath.Join(dir, "token")
	if err := os.WriteFile(tokenPath, []byte("fake-jwt"), 0o600); err != nil {
		panic(err)
	}
	ServiceAccountTokenPath = tokenPath
	code := m.Run()
	os.RemoveAll(dir)
	os.Exit(code)
}

func TestHasRef(t *testing.T) {
	if !HasRef("vault:requesty-main") {
		t.Fatal("expected a vault: prefix to be recognised")
	}
	if HasRef("os.environ/KEY07") {
		t.Fatal("did not expect an os.environ/ reference to be recognised")
	}
}

func TestParseRefDefaultsTheFieldToAPIKey(t *testing.T) {
	path, field, err := parseRef("vault:requesty-main")
	if err != nil {
		t.Fatalf("parseRef: %v", err)
	}
	if path != "requesty-main" || field != "api_key" {
		t.Fatalf("got path=%q field=%q", path, field)
	}
}

func TestParseRefTakesAnExplicitField(t *testing.T) {
	path, field, err := parseRef("vault:vertex-sa-1:json")
	if err != nil {
		t.Fatalf("parseRef: %v", err)
	}
	if path != "vertex-sa-1" || field != "json" {
		t.Fatalf("got path=%q field=%q", path, field)
	}
}

func TestParseRefRejectsAMalformedReference(t *testing.T) {
	for _, ref := range []string{"vault:", "vault::field", "vault:path:", "os.environ/KEY"} {
		if _, _, err := parseRef(ref); err == nil {
			t.Fatalf("expected %q to be rejected", ref)
		}
	}
}

func newFakeVault(t *testing.T, secrets map[string]map[string]string) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/auth/kubernetes/login", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"auth": map[string]any{"client_token": "fake-token"}})
	})
	mux.HandleFunc("/v1/accounts/data/", func(w http.ResponseWriter, r *http.Request) {
		key := r.URL.Path[len("/v1/accounts/data/"):]
		fields, ok := secrets[key]
		if !ok {
			w.WriteHeader(http.StatusNotFound)
			_ = json.NewEncoder(w).Encode(map[string]any{"errors": []string{"no such key"}})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": map[string]any{"data": fields}})
	})
	return httptest.NewServer(mux)
}

func TestResolveReadsTheSecretFromVault(t *testing.T) {
	vault := newFakeVault(t, map[string]map[string]string{"requesty-main": {"api_key": "sk-live-123"}})
	defer vault.Close()

	r, err := New(vault.URL, "router", "accounts", time.Minute, nil)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	value, err := r.Resolve(context.Background(), "vault:requesty-main")
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if value != "sk-live-123" {
		t.Fatalf("got %q", value)
	}
}

func TestResolveReadsTheNamedFieldWhenGiven(t *testing.T) {
	vault := newFakeVault(t, map[string]map[string]string{"vertex-sa-1": {"json": `{"type":"service_account"}`}})
	defer vault.Close()

	r, err := New(vault.URL, "router", "accounts", time.Minute, nil)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	value, err := r.Resolve(context.Background(), "vault:vertex-sa-1:json")
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if value != `{"type":"service_account"}` {
		t.Fatalf("got %q", value)
	}
}

func TestResolveCachesWithinTheTTL(t *testing.T) {
	calls := 0
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/auth/kubernetes/login", func(w http.ResponseWriter, r *http.Request) {
		calls++
		_ = json.NewEncoder(w).Encode(map[string]any{"auth": map[string]any{"client_token": "fake-token"}})
	})
	mux.HandleFunc("/v1/accounts/data/requesty-main", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"data": map[string]any{"data": map[string]string{"api_key": "sk-1"}}})
	})
	vault := httptest.NewServer(mux)
	defer vault.Close()

	r, err := New(vault.URL, "router", "accounts", time.Hour, nil)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	for i := 0; i < 3; i++ {
		if _, err := r.Resolve(context.Background(), "vault:requesty-main"); err != nil {
			t.Fatalf("Resolve #%d: %v", i, err)
		}
	}
	if calls != 1 {
		t.Fatalf("expected exactly one Vault login across three resolves within the TTL, got %d", calls)
	}
}

func TestResolveRefreshesPastTheTTL(t *testing.T) {
	calls := 0
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/auth/kubernetes/login", func(w http.ResponseWriter, r *http.Request) {
		calls++
		_ = json.NewEncoder(w).Encode(map[string]any{"auth": map[string]any{"client_token": "fake-token"}})
	})
	mux.HandleFunc("/v1/accounts/data/requesty-main", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"data": map[string]any{"data": map[string]string{"api_key": "sk-1"}}})
	})
	vault := httptest.NewServer(mux)
	defer vault.Close()

	r, err := New(vault.URL, "router", "accounts", time.Millisecond, nil)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := r.Resolve(context.Background(), "vault:requesty-main"); err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	time.Sleep(5 * time.Millisecond)
	if _, err := r.Resolve(context.Background(), "vault:requesty-main"); err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if calls != 2 {
		t.Fatalf("expected a fresh login once the TTL passed, got %d logins", calls)
	}
}

func TestResolveFailsClearlyWhenTheSecretIsMissing(t *testing.T) {
	vault := newFakeVault(t, map[string]map[string]string{})
	defer vault.Close()

	r, err := New(vault.URL, "router", "accounts", time.Minute, nil)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if _, err := r.Resolve(context.Background(), "vault:does-not-exist"); err == nil {
		t.Fatal("expected an error for a missing secret")
	}
}

func TestNewIsOffWithNoRole(t *testing.T) {
	r, err := New("http://localhost", "", "accounts", time.Minute, nil)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if r != nil {
		t.Fatal("expected a nil Resolver when no role is configured")
	}
}

func TestResolveOnANilResolverFailsRatherThanPanics(t *testing.T) {
	var r *Resolver
	if _, err := r.Resolve(context.Background(), "vault:x"); err == nil {
		t.Fatal("expected an error, not a panic or a silent success")
	}
}
