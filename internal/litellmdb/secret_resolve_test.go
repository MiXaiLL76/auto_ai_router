package litellmdb

import (
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/vaultsecret"
)

// TestMain stands in for the pod's own projected ServiceAccount token
// (vaultsecret.ServiceAccountTokenPath), which does not exist outside a Kubernetes pod, with a
// fixture file: the fake Vault server in these tests never checks its contents.
func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "litellmdb-vault-test")
	if err != nil {
		panic(err)
	}
	tokenPath := filepath.Join(dir, "token")
	if err := os.WriteFile(tokenPath, []byte("fake-jwt"), 0o600); err != nil {
		panic(err)
	}
	vaultsecret.ServiceAccountTokenPath = tokenPath
	code := m.Run()
	os.RemoveAll(dir)
	os.Exit(code)
}

func newFakeVaultServer(t *testing.T, secrets map[string]map[string]string) *httptest.Server {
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
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": map[string]any{"data": fields}})
	})
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	return server
}

func newManagerWithVault(t *testing.T, vault *vaultsecret.Resolver) *DefaultManager {
	t.Helper()
	return &DefaultManager{logger: slog.New(slog.DiscardHandler), vault: vault}
}

func TestResolveCredentialSecretsResolvesAVaultReference(t *testing.T) {
	server := newFakeVaultServer(t, map[string]map[string]string{"requesty-main": {"api_key": "sk-live-123"}})
	vault, err := vaultsecret.New(server.URL, "router", "accounts", time.Minute, nil)
	if err != nil {
		t.Fatalf("vaultsecret.New: %v", err)
	}
	m := newManagerWithVault(t, vault)

	creds := []config.CredentialConfig{{Name: "requesty-main", APIKey: "vault:requesty-main"}}
	m.resolveCredentialSecrets(context.Background(), creds)

	if creds[0].APIKey != "sk-live-123" {
		t.Fatalf("got %q", creds[0].APIKey)
	}
}

func TestResolveCredentialSecretsResolvesAVertexCredentialsJSON(t *testing.T) {
	server := newFakeVaultServer(t, map[string]map[string]string{"vertex-sa-1": {"json": `{"type":"service_account"}`}})
	vault, err := vaultsecret.New(server.URL, "router", "accounts", time.Minute, nil)
	if err != nil {
		t.Fatalf("vaultsecret.New: %v", err)
	}
	m := newManagerWithVault(t, vault)

	creds := []config.CredentialConfig{{Name: "vertex-sa-1", CredentialsJSON: "vault:vertex-sa-1:json"}}
	m.resolveCredentialSecrets(context.Background(), creds)

	if creds[0].CredentialsJSON != `{"type":"service_account"}` {
		t.Fatalf("got %q", creds[0].CredentialsJSON)
	}
}

func TestResolveCredentialSecretsResolvesAnEnvReference(t *testing.T) {
	t.Setenv("MY_ROUTER_KEY", "sk-from-env")
	m := newManagerWithVault(t, nil)

	creds := []config.CredentialConfig{{Name: "legacy", APIKey: "os.environ/MY_ROUTER_KEY"}}
	m.resolveCredentialSecrets(context.Background(), creds)

	if creds[0].APIKey != "sk-from-env" {
		t.Fatalf("got %q", creds[0].APIKey)
	}
}

func TestResolveCredentialSecretsLeavesAnUnresolvableEnvReferenceUntouched(t *testing.T) {
	os.Unsetenv("MY_UNSET_ROUTER_KEY")
	m := newManagerWithVault(t, nil)

	creds := []config.CredentialConfig{{Name: "legacy", APIKey: "os.environ/MY_UNSET_ROUTER_KEY"}}
	m.resolveCredentialSecrets(context.Background(), creds)

	if creds[0].APIKey != "os.environ/MY_UNSET_ROUTER_KEY" {
		t.Fatalf("expected the literal reference to survive an unresolved env var, got %q", creds[0].APIKey)
	}
}

func TestResolveCredentialSecretsLeavesAnUnresolvableVaultReferenceUntouched(t *testing.T) {
	m := newManagerWithVault(t, nil) // no Vault configured

	creds := []config.CredentialConfig{{Name: "db-only", APIKey: "vault:requesty-main"}}
	m.resolveCredentialSecrets(context.Background(), creds)

	if creds[0].APIKey != "vault:requesty-main" {
		t.Fatalf("expected the literal reference to survive with no Vault configured, got %q", creds[0].APIKey)
	}
}

func TestResolveCredentialSecretsLeavesAPlainKeyUntouched(t *testing.T) {
	m := newManagerWithVault(t, nil)

	creds := []config.CredentialConfig{{Name: "already-resolved", APIKey: "sk-already-a-real-key"}}
	m.resolveCredentialSecrets(context.Background(), creds)

	if creds[0].APIKey != "sk-already-a-real-key" {
		t.Fatalf("expected an already-plain key to pass through unchanged, got %q", creds[0].APIKey)
	}
}
