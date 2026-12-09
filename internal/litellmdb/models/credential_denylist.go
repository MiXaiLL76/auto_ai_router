package models

import (
	"slices"
	"strings"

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
const CredentialAllowlistMetadataField = "credential_allowlist" //nolint:gosec // G101: a metadata field name, not a credential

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
const CredentialDenylistMetadataField = "credential_denylist" //nolint:gosec // G101: a metadata field name, not a credential

// CredentialNameList is one identity's credential restriction read from
// metadata, with the two answers an operator needs to tell a working
// restriction from a broken one.
type CredentialNameList struct {
	// Names are the well-formed entries, lowercased and sorted, ready to be
	// matched against credential names case-insensitively.
	Names []string

	// Configured reports whether any level carried the field at all, so a
	// caller can tell "nothing configured" from "configured empty".
	Configured bool

	// Malformed names the levels whose value was not a usable list at all —
	// a number, an object, a bare map. It is empty when every present value
	// was a string or a list of strings, including when individual entries
	// had to be dropped.
	//
	// A caller that only routes does not need this: a malformed value leaves
	// the identity unrestricted, which is the documented behaviour. A caller
	// that can warn — the request path, an admin check — should, because
	// otherwise the restriction is silently absent and nothing distinguishes
	// it from one that is working.
	Malformed []string
}

// CredentialDenylist returns the union of the credential names excluded by the
// key, its team and its organization.
//
// An absent or null list at a level contributes nothing. A malformed value is
// reported as configured with no usable names and named in Malformed: the
// identity is left unrestricted rather than silently locked out of every
// credential because a customer wrote a string where a list was expected.
// Invalid individual entries are dropped, keeping the well-formed rest — the
// opposite of allowed_cred, which fails closed, because a denylist that fails
// closed would deny every credential on one typo.
func (t *TokenInfo) CredentialDenylist() CredentialNameList {
	return credentialNameList(t, CredentialDenylistMetadataField, false)
}

// CredentialAllowlist returns the credentials an identity may be routed to.
//
// The levels intersect, not union: an allowlist is a permission, and a
// permission granted at one level must not be widened by another. A key that
// lists two credentials under an organization that lists one ends up with the
// one credential both agree on. An empty list at a level therefore restricts
// the identity to nothing, which is what "allow only these, and there are
// none" means.
//
// Malformed is reported the same way as for the denylist, but its effect
// differs: a malformed level contributes no names, so an identity whose only
// allowlist value is malformed ends up permitted nothing and fails closed. An
// operator who needs that behaviour with neutral IDs uses allowed_cred
// instead.
func (t *TokenInfo) CredentialAllowlist() CredentialNameList {
	return credentialNameList(t, CredentialAllowlistMetadataField, true)
}

// credentialNameList reads one credential-name field from the key's, team's
// and organization's metadata. With intersect false the levels are unioned,
// with intersect true they are intersected.
func credentialNameList(t *TokenInfo, field string, intersect bool) CredentialNameList {
	if t == nil {
		return CredentialNameList{}
	}

	result := CredentialNameList{}
	var names []string
	first := true
	for _, level := range []struct {
		name     string
		metadata map[string]interface{}
	}{
		{"key", t.Metadata},
		{"team", t.TeamMetadata},
		{"organization", t.OrganizationMetadata},
	} {
		value, ok := level.metadata[field]
		if !ok || value == nil {
			continue
		}
		result.Configured = true
		levelNames, wellFormed := credentialNames(value)
		if !wellFormed {
			result.Malformed = append(result.Malformed, level.name)
			levelNames = nil
		}
		if !intersect {
			names = append(names, levelNames...)
			continue
		}
		if first {
			names = levelNames
			first = false
			continue
		}
		names = intersectCredentialNames(names, levelNames)
	}
	if len(names) > 0 {
		slices.Sort(names)
		result.Names = slices.Compact(names)
	}
	return result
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

// credentialNames accepts the shapes a LiteLLM metadata column can arrive in
// ([]interface{} from JSON, []string from an in-memory caller, a single string
// for an operator who wrote one entry without the brackets) and returns the
// well-formed credential names among them, lowercased.
//
// The second result reports whether the value was a usable shape at all. A
// list with one bad entry is still well formed: that entry is dropped and the
// rest are returned.
func credentialNames(value interface{}) ([]string, bool) {
	var raw []string
	switch list := value.(type) {
	case string:
		raw = []string{list}
	case []string:
		raw = list
	case []interface{}:
		raw = make([]string, 0, len(list))
		for _, item := range list {
			name, ok := item.(string)
			if !ok {
				continue
			}
			raw = append(raw, name)
		}
	default:
		return nil, false
	}
	names := make([]string, 0, len(raw))
	for _, name := range raw {
		if scope.ValidCredentialName(name) {
			names = append(names, strings.ToLower(name))
		}
	}
	return names, true
}
