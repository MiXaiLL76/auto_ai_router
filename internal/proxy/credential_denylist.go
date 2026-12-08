package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/config"
)

const (
	HeaderAIRCredentialDenylist = "Air-Credential-Denylist" //nolint:gosec // G101 header name

	maxCredentialDenylistEntries = 1024
	maxCredentialNameBytes       = 256
	maxCredentialDenylistBytes   = 64 * 1024
)

var errInvalidCredentialDenylist = errors.New("invalid AIR credential denylist")

type credentialDenylistContextKey struct{}

type credentialDenylistContext struct {
	markerPresent bool
	inboundValues []string
	effective     []string
}

func captureCredentialDenylist(r *http.Request, markerPresent bool) *http.Request {
	values := append([]string(nil), r.Header.Values(HeaderAIRCredentialDenylist)...)
	r.Header.Del(HeaderAIRCredentialDenylist)
	state := credentialDenylistContext{
		markerPresent: markerPresent,
		inboundValues: values,
	}
	return r.WithContext(context.WithValue(r.Context(), credentialDenylistContextKey{}, state))
}

func credentialDenylistState(ctx context.Context) credentialDenylistContext {
	state, _ := ctx.Value(credentialDenylistContextKey{}).(credentialDenylistContext)
	return state
}

func withEffectiveCredentialDenylist(r *http.Request, values []string) *http.Request {
	state := credentialDenylistState(r.Context())
	state.effective = append([]string(nil), values...)
	return r.WithContext(context.WithValue(r.Context(), credentialDenylistContextKey{}, state))
}

func effectiveCredentialDenylist(ctx context.Context) []string {
	state := credentialDenylistState(ctx)
	return append([]string(nil), state.effective...)
}

func trustedInboundCredentialDenylist(ctx context.Context, masterKeyAuthenticated bool) ([]string, error) {
	state := credentialDenylistState(ctx)
	if !state.markerPresent || !masterKeyAuthenticated || len(state.inboundValues) == 0 {
		return nil, nil
	}
	if len(state.inboundValues) != 1 {
		return nil, errInvalidCredentialDenylist
	}
	return parseCredentialDenylist(state.inboundValues[0])
}

func parseCredentialDenylist(value string) ([]string, error) {
	if value == "" || len(value) > maxCredentialDenylistBytes {
		return nil, errInvalidCredentialDenylist
	}
	decoder := json.NewDecoder(strings.NewReader(value))
	var names []string
	if err := decoder.Decode(&names); err != nil {
		return nil, errInvalidCredentialDenylist
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return nil, errInvalidCredentialDenylist
	}
	if len(names) > maxCredentialDenylistEntries {
		return nil, errInvalidCredentialDenylist
	}
	seen := make(map[string]struct{}, len(names))
	result := make([]string, 0, len(names))
	for _, name := range names {
		if !validCredentialDenylistName(name) {
			return nil, errInvalidCredentialDenylist
		}
		if _, exists := seen[name]; exists {
			continue
		}
		seen[name] = struct{}{}
		result = append(result, name)
	}
	sort.Strings(result)
	return result, nil
}

func validCredentialDenylistName(name string) bool {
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

func mergeCredentialDenylists(lists ...[]string) []string {
	seen := make(map[string]struct{})
	for _, list := range lists {
		for _, name := range list {
			seen[name] = struct{}{}
		}
	}
	result := make([]string, 0, len(seen))
	for name := range seen {
		result = append(result, name)
	}
	sort.Strings(result)
	return result
}

func setCredentialDenylistHeader(header http.Header, denylist []string) error {
	if len(denylist) == 0 {
		return nil
	}
	if len(denylist) > maxCredentialDenylistEntries {
		return errInvalidCredentialDenylist
	}
	for _, name := range denylist {
		if !validCredentialDenylistName(name) {
			return errInvalidCredentialDenylist
		}
	}
	value, err := json.Marshal(denylist)
	if err != nil || len(value) > maxCredentialDenylistBytes || bytes.ContainsAny(value, "\r\n") {
		return errors.New("serialize AIR credential denylist")
	}
	header.Set(HeaderAIRCredentialDenylist, string(value))
	return nil
}

func carriesCredentialDenylist(credential *config.CredentialConfig) bool {
	if credential == nil {
		return false
	}
	if credential.Type == config.ProviderTypeAIR {
		return true
	}
	if credential.Type != config.ProviderTypeProxy {
		return false
	}
	parsed, err := url.Parse(credential.BaseURL)
	if err != nil || parsed.Scheme != "http" {
		return false
	}
	host := strings.ToLower(parsed.Hostname())
	if !strings.HasPrefix(host, "air-") {
		return false
	}
	labels := strings.Split(host, ".")
	return len(labels) == 1 ||
		len(labels) == 2 && labels[1] == "production" ||
		strings.HasSuffix(host, ".svc") ||
		strings.HasSuffix(host, ".svc.cluster.local")
}

// credentialsOutsideAllowlist turns a metadata credential allowlist into the
// exclusion list the balancer already understands: every direct credential the
// identity did not name. Keeping one exclusion list rather than teaching the
// balancer a second, positive filter means the allowlist inherits the retry,
// fallback, sticky-session and ban behaviour the denylist already has.
//
// Proxy-like credentials are left out, matching VisibleTo: a routing-ID
// restriction also refuses them, because the peer router applies its own
// policy to the request it receives and this router cannot speak for it. An
// allowlist naming a proxy credential therefore does not re-enable it.
//
// The names are matched exactly and case-sensitively, like every other
// credential reference in the router. A name that matches nothing simply
// contributes no exclusion; an allowlist that matches no credential at all
// leaves every direct credential excluded, which fails the request rather
// than silently widening it.
func (p *Proxy) credentialsOutsideAllowlist(allowed []string) []string {
	allowedSet := make(map[string]struct{}, len(allowed))
	for _, name := range allowed {
		allowedSet[strings.ToLower(name)] = struct{}{}
	}
	excluded := p.balancer.CredentialNamesMatching(func(credential *config.CredentialConfig) bool {
		if credential.IsProxyLike() {
			return false
		}
		_, permitted := allowedSet[strings.ToLower(credential.Name)]
		return !permitted
	})
	return excluded
}

// warnMalformedCredentialRestriction reports a metadata field that was present
// but not a usable list. Without this the restriction is silently absent, and
// nothing distinguishes "the operator configured it and it is working" from
// "the operator configured it and it was ignored" — the exact question that
// costs an afternoon to answer from the outside.
//
// Logged once per request rather than once per key: the value lives in the
// authentication cache, so a per-key throttle would need state this path does
// not have, and a request that routes under a broken restriction is worth a
// line each time until it is fixed.
func (p *Proxy) warnMalformedCredentialRestriction(ctx context.Context, logCtx *RequestLogContext, field string, levels []string) {
	if len(levels) == 0 {
		return
	}
	p.logger.WarnContext(ctx, "Credential restriction metadata is not a usable list; ignoring that level",
		"field", field,
		"levels", levels,
		"request_id", logCtx.RequestID,
	)
}
