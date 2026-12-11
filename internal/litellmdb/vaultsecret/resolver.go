// Package vaultsecret resolves a credential's "vault:<path>[:<field>]" reference straight from
// Vault's own KV-v2 mount, instead of the "os.environ/<VAR>" indirection a credential needs an infra
// PR to mount. A credential that lives only in account-service's catalog (no infra declaration of its
// own) has no other way to reach its key: account-service's own snapshot never carries the value
// itself (its services/snapshot.py docstring: "No secret value is ever in a snapshot"), only the
// path and the field, which is exactly what this package takes.
//
// Vault is reached as little as possible: a resolved value is cached for Config.VaultCacheTTL, so the
// DB model table sync loop (every LitellmDBSyncInterval, by default 1m) does not log in and read Vault
// again on every tick for every credential -- the same idea infra's own ExternalSecrets use (each has
// its own refreshInterval, decoupled from how often a pod reads the Secret they resolve into), and the
// same shape as this router's own vertexTokens-style caches elsewhere (health-service's prober.go
// caches a Vertex OAuth2 token the same way, "so a probe does not re-exchange the token every
// interval").
package vaultsecret

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"sync"
	"time"

	vaultapi "github.com/hashicorp/vault/api"
)

// Prefix marks a credential value this package resolves ("vault:<path>" or "vault:<path>:<field>",
// field defaulting to "api_key").
const Prefix = "vault:"

// ServiceAccountTokenPath is where Kubernetes projects this pod's own ServiceAccount JWT -- the proof
// of identity Vault's "auth/kubernetes/login" takes (infra's vault-backup CronJob logs in the same
// way, infra's k8s/vault/backup.ts).
var ServiceAccountTokenPath = "/var/run/secrets/kubernetes.io/serviceaccount/token"

// Resolver resolves "vault:" references, caching each by its own TTL.
type Resolver struct {
	client *vaultapi.Client
	role   string
	mount  string
	ttl    time.Duration
	logger *slog.Logger
	cache  sync.Map // key: "path:field" -> cacheEntry
}

type cacheEntry struct {
	value    string
	resolved time.Time
}

// New builds a Resolver. The Vault client reads VAULT_ADDR/VAULT_CACERT from the environment the same
// way the CLI does; addr, when non-empty, overrides that. Returns (nil, nil) when role is empty: the
// feature is off, and HasRef/Resolve calls on a nil *Resolver below are safe no-ops that leave a
// "vault:" reference unresolved (logged, not fatal) rather than panicking.
func New(addr, role, mount string, ttl time.Duration, logger *slog.Logger) (*Resolver, error) {
	if role == "" {
		return nil, nil
	}
	client, err := vaultapi.NewClient(vaultapi.DefaultConfig())
	if err != nil {
		return nil, fmt.Errorf("vault client: %w", err)
	}
	if addr != "" {
		if err := client.SetAddress(addr); err != nil {
			return nil, fmt.Errorf("vault address: %w", err)
		}
	}
	return &Resolver{client: client, role: role, mount: mount, ttl: ttl, logger: logger}, nil
}

// HasRef reports whether value is a "vault:" reference this Resolver should resolve.
func HasRef(value string) bool {
	return strings.HasPrefix(value, Prefix)
}

// Resolve returns ref's secret value, from cache when still fresh. A nil Resolver (Vault access not
// configured) or any failure (login, read, missing field) returns an error and leaves the caller to
// keep the literal reference rather than crash a whole sync cycle over one credential.
func (r *Resolver) Resolve(ctx context.Context, ref string) (string, error) {
	if r == nil {
		return "", fmt.Errorf("vault resolver not configured (litellm_db.vault_role is empty)")
	}
	path, field, err := parseRef(ref)
	if err != nil {
		return "", err
	}
	key := path + ":" + field
	if entry, ok := r.cache.Load(key); ok {
		cached := entry.(cacheEntry)
		if time.Since(cached.resolved) < r.ttl {
			return cached.value, nil
		}
	}
	value, err := r.readSecret(ctx, path, field)
	if err != nil {
		return "", err
	}
	r.cache.Store(key, cacheEntry{value: value, resolved: time.Now()})
	return value, nil
}

// parseRef splits "vault:<path>" or "vault:<path>:<field>" into its path and field (default "api_key").
func parseRef(ref string) (path, field string, err error) {
	rest, ok := strings.CutPrefix(ref, Prefix)
	if !ok || rest == "" {
		return "", "", fmt.Errorf("not a %q reference: %q", Prefix, ref)
	}
	if p, f, found := strings.Cut(rest, ":"); found {
		if p == "" || f == "" {
			return "", "", fmt.Errorf("malformed vault reference: %q", ref)
		}
		return p, f, nil
	}
	return rest, "api_key", nil
}

// readSecret logs in to Vault's Kubernetes auth method with this pod's own projected ServiceAccount
// token and reads one field of one KV-v2 secret under r.mount.
func (r *Resolver) readSecret(ctx context.Context, path, field string) (string, error) {
	token, err := r.login(ctx)
	if err != nil {
		return "", fmt.Errorf("vault login: %w", err)
	}
	clone, err := r.client.Clone()
	if err != nil {
		return "", err
	}
	clone.SetToken(token)
	secret, err := clone.Logical().ReadWithContext(ctx, fmt.Sprintf("%s/data/%s", r.mount, path))
	if err != nil {
		return "", err
	}
	if secret == nil || secret.Data == nil {
		return "", fmt.Errorf("no such secret: %s", path)
	}
	data, ok := secret.Data["data"].(map[string]any)
	if !ok {
		return "", fmt.Errorf("unexpected secret shape at %s", path)
	}
	value, ok := data[field].(string)
	if !ok || value == "" {
		return "", fmt.Errorf("field %q missing at %s", field, path)
	}
	return value, nil
}

func (r *Resolver) login(ctx context.Context) (string, error) {
	jwt, err := os.ReadFile(ServiceAccountTokenPath)
	if err != nil {
		return "", fmt.Errorf("reading service account token: %w", err)
	}
	secret, err := r.client.Logical().WriteWithContext(ctx, "auth/kubernetes/login", map[string]any{
		"jwt":  string(jwt),
		"role": r.role,
	})
	if err != nil {
		return "", err
	}
	if secret == nil || secret.Auth == nil || secret.Auth.ClientToken == "" {
		return "", fmt.Errorf("vault login returned no client token")
	}
	return secret.Auth.ClientToken, nil
}
