package models

import (
	"slices"

	"github.com/mixaill76/auto_ai_router/internal/scope"
)

// CredentialAllowlistMetadataField is the LiteLLM metadata key that names the
// only provider credentials an identity may be routed to. It is the positive
// counterpart of CredentialDenylistMetadataField and, like it, names
// credentials by their configured names rather than by routing_id, so an
// operator does not have to pre-assign routing_id to take part.
//
// Prefer allowed_cred (see credential_routing.go) when account names must not
// appear in the metadata column: that field carries neutral IDs and fails
// closed. This one exists for the case where the operator is willing to keep
// names in metadata and wants an allowlist without the routing_id bookkeeping.
const CredentialAllowlistMetadataField = "credential_allowlist"

// CredentialDenylistMetadataField is the LiteLLM metadata key that names
// provider credentials an identity must not be routed to. Unlike
// allowed_cred (see credential_routing.go), the values here are the
// credentials' own configured names, not neutral routing IDs: an operator
// listing an account by name does not have to pre-assign routing_id to every
// credential that may later need excluding.
//
// The field is read from the key's own metadata and its team's and
// organization's metadata, and the three lists are unioned: excluding an
// account at organization level must keep every key of that organization off
// it regardless of what an individual key sets. A denylist entry narrows an
// allowlist — allowed_cred still applies on top.
const CredentialDenylistMetadataField = "credential_denylist"

// CredentialDenylist returns the union of the credential names excluded by the
// key, its team and its organization. The second result reports whether any of
// the three levels carried the field at all, so a caller can tell "nothing
// configured" from "configured empty", which are different answers for an
// operator wondering why a restriction is not taking effect.
//
// An absent, empty or null list at a level contributes nothing. A malformed
// value is reported as present with no usable names: the identity is left
// unrestricted rather than silently locked out of every credential because a
// customer wrote a string where a list was expected. Invalid individual
// entries are dropped, keeping the well-formed rest — the opposite of
// allowed_cred, which fails closed, because a denylist that fails closed would
// deny every credential on one typo.
func (t *TokenInfo) CredentialDenylist() ([]string, bool) {
	if t == nil {
		return nil, false
	}

	return credentialNameList(t, CredentialDenylistMetadataField, false)
}

// CredentialAllowlist returns the credentials an identity may be routed to,
// or "no restriction" when none of the levels carries the field. The second
// result reports whether any level configured it.
//
// The levels intersect, not union: an allowlist is a permission, and a
// permission granted at one level must not be widened by another. A key that
// lists two credentials under an organization that lists one ends up with the
// one credential both agree on. An empty list at a level therefore restricts
// the identity to nothing, which is what "allow only these, and there are
// none" means.
//
// The field fails open per entry for the same reason the denylist does — a
// typo must not hand out a credential the operator meant to withhold, but it
// also must not lock an identity out of everything. An operator who needs
// fail-closed semantics with neutral IDs uses allowed_cred instead.
func (t *TokenInfo) CredentialAllowlist() ([]string, bool) {
	if t == nil {
		return nil, false
	}

	return credentialNameList(t, CredentialAllowlistMetadataField, true)
}

// credentialNameList reads one credential-name field from the key's, team's
// and organization's metadata. With intersect false the levels are unioned,
// with intersect true they are intersected; either way the result is sorted
// and deduplicated, and the second result reports whether any level
// configured the field.
func credentialNameList(t *TokenInfo, field string, intersect bool) ([]string, bool) {
	var names []string
	configured := false
	first := true
	for _, metadata := range []map[string]interface{}{t.Metadata, t.TeamMetadata, t.OrganizationMetadata} {
		value, ok := metadata[field]
		if !ok || value == nil {
			continue
		}
		configured = true
		level := credentialDenylistNames(value)
		if !intersect {
			names = append(names, level...)
			continue
		}
		if first {
			names = level
			first = false
			continue
		}
		names = intersectCredentialNames(names, level)
	}
	if len(names) == 0 {
		return nil, configured
	}
	slices.Sort(names)
	return slices.Compact(names), configured
}

// intersectCredentialNames keeps the names present in both lists.
func intersectCredentialNames(left, right []string) []string {
	if len(left) == 0 || len(right) == 0 {
		return nil
	}
	present := make(map[string]struct{}, len(right))
	for _, name := range right {
		present[name] = struct{}{}
	}
	kept := make([]string, 0, len(left))
	for _, name := range left {
		if _, ok := present[name]; ok {
			kept = append(kept, name)
		}
	}
	return kept
}

// credentialDenylistNames accepts the shapes a LiteLLM metadata column can
// arrive in ([]interface{} from JSON, []string from an in-memory caller, a
// single string for an operator who wrote one entry without the brackets) and
// returns the well-formed credential names among them.
func credentialDenylistNames(value interface{}) []string {
	switch list := value.(type) {
	case string:
		if scope.ValidCredentialName(list) {
			return []string{list}
		}
		return nil
	case []string:
		names := make([]string, 0, len(list))
		for _, name := range list {
			if scope.ValidCredentialName(name) {
				names = append(names, name)
			}
		}
		return names
	case []interface{}:
		names := make([]string, 0, len(list))
		for _, item := range list {
			name, ok := item.(string)
			if !ok || !scope.ValidCredentialName(name) {
				continue
			}
			names = append(names, name)
		}
		return names
	default:
		return nil
	}
}
