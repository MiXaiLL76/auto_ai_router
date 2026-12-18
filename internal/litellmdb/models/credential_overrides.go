package models

import (
	"encoding/json"
	"slices"
	"strconv"
	"strings"
)

// CredentialPriorityMetadataField and CredentialWeightMetadataField name the
// metadata keys that override, per credential, the cascade the identity's
// requests are routed through.
//
// The two are maps from a credential's configured name to an integer:
//
//	{
//	  "credential_priority": { "cheap-gateway": 10, "premium-openai": 200 },
//	  "credential_weight":   { "cheap-gateway": 3 }
//	}
//
// They are read from the key's own metadata, its team's and its organization's,
// and the levels combine by precedence, not by union: the key's value wins over
// its team's, which wins over its organization's, and a credential a level does
// not name falls through to the next level and finally to the router's own
// cascade (the learned upstream tier, `models[].priority`, then the
// credential's `priority`/`weight`). That is what lets an operator shape one
// cascade for an organization, a different one for a team inside it, and a
// third for a single key.
//
// A priority value is a group number: lower is tried first, 0 is the default
// group. A weight value is a positive smooth-weighted-round-robin share.
// Neither applies to proxy/AIR credentials' priority (the upstream node owns
// that cascade) nor to fallback credentials' priority (they are pinned last);
// weights apply to every credential.
const (
	CredentialPriorityMetadataField = "credential_priority" //nolint:gosec // G101: a metadata field name, not a credential
	CredentialWeightMetadataField   = "credential_weight"   //nolint:gosec // G101: a metadata field name, not a credential
)

// CredentialIntOverrides is one integer field read from the key's, team's and
// organization's metadata, already resolved by precedence.
type CredentialIntOverrides struct {
	// Values maps a lowercased credential name to the winning override.
	Values map[string]int

	// Configured reports whether any level carried the field at all.
	Configured bool

	// Malformed names the levels whose value could not be used as a whole (a
	// number, a list, a string) or carried an unusable entry. A caller that can
	// warn should: like the credential-name fields, a malformed override is
	// ignored rather than failing the request.
	Malformed []string
}

// Lookup returns the override for a credential, matched case-insensitively.
func (o CredentialIntOverrides) Lookup(name string) (int, bool) {
	if len(o.Values) == 0 {
		return 0, false
	}
	value, ok := o.Values[strings.ToLower(name)]
	return value, ok
}

// CredentialPriorityOverrides returns the per-credential priority groups the
// identity's key, team and organization state, resolved key -> team ->
// organization (the first level naming a credential wins).
func (t *TokenInfo) CredentialPriorityOverrides() CredentialIntOverrides {
	return credentialIntOverrides(t, CredentialPriorityMetadataField, 0, false)
}

// CredentialWeightOverrides returns the per-credential weights the identity's
// key, team and organization state, resolved key -> team -> organization.
func (t *TokenInfo) CredentialWeightOverrides() CredentialIntOverrides {
	return credentialIntOverrides(t, CredentialWeightMetadataField, 1, true)
}

// credentialIntOverrides reads one integer map from the three metadata levels.
// When positive is true a value of zero is refused (a weight of zero would
// silently remove a credential from the rotation); priorities accept zero, the
// default group.
func credentialIntOverrides(t *TokenInfo, field string, minimum int, positive bool) CredentialIntOverrides {
	result := CredentialIntOverrides{}
	if t == nil {
		return result
	}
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
		entries, wellFormed := credentialIntValues(value, minimum, positive)
		if !wellFormed {
			result.Malformed = append(result.Malformed, level.name)
			continue
		}
		if len(entries) < objectSize(value) {
			// Some entries were dropped: the level stays usable, but the
			// operator has to know a number was ignored.
			result.Malformed = append(result.Malformed, level.name)
		}
		if result.Values == nil {
			result.Values = make(map[string]int, len(entries))
		}
		for name, number := range entries {
			// Key is read first and wins: a later (broader) level never
			// overwrites a value an earlier one stated.
			if _, exists := result.Values[name]; exists {
				continue
			}
			result.Values[name] = number
		}
	}
	return result
}

// objectSize reports how many entries a metadata value states, or 0 when it is
// not an object at all. Used only to tell "one bad entry was dropped" from
// "every entry was well formed".
func objectSize(value interface{}) int {
	switch object := value.(type) {
	case map[string]interface{}:
		return len(object)
	case map[string]int:
		return len(object)
	default:
		return 0
	}
}

// credentialIntValues accepts the shapes a metadata column arrives in (a JSON
// object decodes to map[string]interface{} with float64 numbers; an in-memory
// caller may hand a map[string]int) and returns the well-formed entries,
// keyed by lowercased credential name.
//
// The second result reports whether the value was an object at all.
func credentialIntValues(value interface{}, minimum int, positive bool) (map[string]int, bool) {
	entries := make(map[string]int)
	switch object := value.(type) {
	case map[string]int:
		for name, number := range object {
			if !credentialIntEntry(name, number, minimum, positive) {
				continue
			}
			entries[strings.ToLower(strings.TrimSpace(name))] = number
		}
		return entries, true
	case map[string]interface{}:
		for name, raw := range object {
			number, ok := metadataInt(raw)
			if !ok || !credentialIntEntry(name, number, minimum, positive) {
				continue
			}
			entries[strings.ToLower(strings.TrimSpace(name))] = number
		}
		return entries, true
	default:
		return nil, false
	}
}

// credentialIntEntry reports whether one name/number pair is usable.
func credentialIntEntry(name string, number, minimum int, positive bool) bool {
	if strings.TrimSpace(name) == "" || strings.TrimSpace(name) != name {
		return false
	}
	if positive {
		return number > 0
	}
	return number >= minimum
}

// metadataInt reads an integer from a decoded JSON value. Only an integral
// number is accepted: a fraction, a string or a bool is a typo, not a value.
func metadataInt(value interface{}) (int, bool) {
	switch number := value.(type) {
	case int:
		return number, true
	case int32:
		return int(number), true
	case int64:
		return int(number), true
	case float64:
		if number != float64(int(number)) {
			return 0, false
		}
		return int(number), true
	case json.Number:
		parsed, err := strconv.Atoi(string(number))
		if err != nil {
			return 0, false
		}
		return parsed, true
	default:
		return 0, false
	}
}

// MergeCredentialIntOverrides combines the priority and weight maps into the
// two maps a scope.Context carries, without the per-field precedence (already
// applied by the callers).
func MergeCredentialIntOverrides(priority, weight CredentialIntOverrides) (map[string]int, map[string]int) {
	return priority.Values, weight.Values
}

// SortedCredentialNames returns the names of an override map, sorted, so a log
// line or a key is deterministic.
func SortedCredentialNames(values map[string]int) []string {
	names := make([]string, 0, len(values))
	for name := range values {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}
