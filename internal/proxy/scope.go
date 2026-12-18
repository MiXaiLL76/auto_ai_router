package proxy

import (
	"errors"
	"net/http"
	"strings"

	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/scope"
)

const liteLLMMasterKeyIdentity = "litellm-master-key"

var (
	errInvalidScopeAuth      = errors.New("invalid authorization")
	errNoPermittedCredential = errors.New("no permitted route available")
)

func (p *Proxy) ScopeContextForRequest(r *http.Request) (scope.Context, error) {
	token, credentialState := extractClientToken(r)
	if credentialState == clientCredentialMissing {
		return scope.PublicContext(), nil
	}
	if credentialState == clientCredentialMalformed {
		return scope.PublicContext(), errInvalidScopeAuth
	}
	if p.isMasterKey(token) {
		return scope.AdminContext(), nil
	}
	if !p.isLiteLLMHealthy() {
		return scope.PublicContext(), errInvalidScopeAuth
	}

	tokenInfo, err := p.LiteLLMDB.ValidateToken(r.Context(), token)
	if err != nil {
		return scope.PublicContext(), err
	}
	return scopeContextFromTokenInfo(tokenInfo), nil
}

// scopeContextFromTokenInfo derives a token's scope from its own metadata
// UNIONED with its team's and organization's metadata: a scope granted (or
// denied) at any level applies, so an admin can flip a feature on for a
// whole team/org without touching every key's metadata individually. A
// token with no air_scopes set at ANY of the three levels keeps the
// original key/alias-namespace fallback below, unchanged.
func scopeContextFromTokenInfo(info *dbmodels.TokenInfo) scope.Context {
	if info == nil {
		return scope.PublicContext()
	}
	if isLiteLLMMasterTokenInfo(info) {
		return scope.AdminContext()
	}

	allowed := unionScopeLists(
		metadataScopes(info.Metadata, "air_scopes", "air_scope"),
		metadataScopes(info.TeamMetadata, "air_scopes", "air_scope"),
		metadataScopes(info.OrganizationMetadata, "air_scopes", "air_scope"),
	)
	if len(allowed) == 0 {
		allowed = append(allowed, info.KeyName)
		if info.KeyName == "" {
			allowed = append(allowed, info.KeyAlias)
		}
	}

	deniedKeys := []string{"air_denied_scopes", "air_denied_scope", "air_forbidden_scopes", "air_forbidden_scope"}
	denied := unionScopeLists(
		metadataScopes(info.Metadata, deniedKeys...),
		metadataScopes(info.TeamMetadata, deniedKeys...),
		metadataScopes(info.OrganizationMetadata, deniedKeys...),
	)

	visibility := scope.NewContext(allowed, denied)
	// Per-credential cascade overrides from the key/team/organization metadata:
	// priority and weight are routing preferences, not restrictions, so they
	// ride on the scope context without narrowing what the identity may reach.
	// This is the single parse per request; the malformed levels travel with the
	// scope so the request path warns without reading the metadata again.
	priority := info.CredentialPriorityOverrides()
	weight := info.CredentialWeightOverrides()
	visibility = visibility.WithCredentialOverrides(priority.Values, weight.Values, priority.Malformed, weight.Malformed)
	if ids, restricted := info.AllowedCredentialRoutingIDs(); restricted {
		return visibility.RestrictCredentialIDs(ids)
	}
	return visibility
}

// unionScopeLists merges scope lists, preserving first-seen order and
// dropping duplicates.
func unionScopeLists(lists ...[]string) []string {
	var out []string
	seen := make(map[string]struct{})
	for _, list := range lists {
		for _, v := range list {
			if _, ok := seen[v]; ok {
				continue
			}
			seen[v] = struct{}{}
			out = append(out, v)
		}
	}
	return out
}

// ScopeContextFromTokenInfo derives the model/credential visibility scope from
// an identity that has already passed the shared client authentication path.
// Public endpoints use this to avoid validating the same token twice.
func ScopeContextFromTokenInfo(info *dbmodels.TokenInfo) scope.Context {
	return scopeContextFromTokenInfo(info)
}

func isLiteLLMMasterTokenInfo(info *dbmodels.TokenInfo) bool {
	return info != nil && info.IsMasterKey
}

func metadataScopes(metadata map[string]interface{}, keys ...string) []string {
	for _, key := range keys {
		value, ok := metadata[key]
		if !ok {
			continue
		}
		scopes := scopeValues(value)
		if len(scopes) > 0 {
			return scopes
		}
	}
	return nil
}

func scopeValues(value interface{}) []string {
	switch v := value.(type) {
	case string:
		return splitScopeString(v)
	case []string:
		return v
	case []interface{}:
		values := make([]string, 0, len(v))
		for _, item := range v {
			if s, ok := item.(string); ok {
				values = append(values, s)
			}
		}
		return values
	default:
		return nil
	}
}

func splitScopeString(value string) []string {
	if !strings.Contains(value, ",") {
		return []string{value}
	}
	parts := strings.Split(value, ",")
	values := make([]string, 0, len(parts))
	for _, part := range parts {
		values = append(values, strings.TrimSpace(part))
	}
	return values
}
