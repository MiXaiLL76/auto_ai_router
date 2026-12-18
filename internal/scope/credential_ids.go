package scope

import (
	"regexp"
	"strings"
)

var credentialRoutingIDPattern = regexp.MustCompile(`^route-[0-9]{1,12}$`)

// WithoutCredentialRestriction preserves existing diagnostic visibility
// without correlating the routing IDs in metadata with account names.
func (c Context) WithoutCredentialRestriction() Context {
	c.credentialIDs = nil
	c.credentialNames = nil
	return c
}

// ValidCredentialRoutingID checks the syntax of provider-neutral routing labels.
func ValidCredentialRoutingID(id string) bool {
	return credentialRoutingIDPattern.MatchString(id)
}

// RestrictCredentialIDs narrows credential visibility without changing ordinary scopes.
// Calling it with no IDs explicitly removes access to all credentials.
func (c Context) RestrictCredentialIDs(ids []string) Context {
	allowed := make(map[string]struct{}, len(ids))
	for _, id := range ids {
		if c.AllowsCredentialID(id) {
			allowed[id] = struct{}{}
		}
	}
	c.credentialIDs = allowed
	return c
}

func (c Context) HasCredentialRestriction() bool {
	return c.credentialIDs != nil || c.credentialNames != nil
}

func (c Context) AllowsCredentialID(id string) bool {
	if c.credentialIDs == nil {
		return true
	}
	if id == "" {
		return false
	}
	_, allowed := c.credentialIDs[id]
	return allowed
}

// WithCredentialPriority attaches per-credential priority-group overrides from
// the identity's metadata (keys are credential names, matched case-insensitively).
func (c Context) WithCredentialPriority(values map[string]int) Context {
	if len(values) == 0 {
		return c
	}
	normalized := make(map[string]int, len(values))
	for name, value := range values {
		if key := strings.ToLower(strings.TrimSpace(name)); key != "" {
			normalized[key] = value
		}
	}
	c.credentialPriority = normalized
	return c
}

// WithCredentialWeight attaches per-credential weight overrides from the
// identity's metadata (keys are credential names, matched case-insensitively).
func (c Context) WithCredentialWeight(values map[string]int) Context {
	if len(values) == 0 {
		return c
	}
	normalized := make(map[string]int, len(values))
	for name, value := range values {
		if key := strings.ToLower(strings.TrimSpace(name)); key != "" {
			normalized[key] = value
		}
	}
	c.credentialWeight = normalized
	return c
}

// CredentialPriorityFor returns the identity's priority-group override for a
// credential, if it has one.
func (c Context) CredentialPriorityFor(name string) (int, bool) {
	if len(c.credentialPriority) == 0 {
		return 0, false
	}
	value, ok := c.credentialPriority[strings.ToLower(strings.TrimSpace(name))]
	return value, ok
}

// CredentialWeightFor returns the identity's weight override for a credential,
// if it has one.
func (c Context) CredentialWeightFor(name string) (int, bool) {
	if len(c.credentialWeight) == 0 {
		return 0, false
	}
	value, ok := c.credentialWeight[strings.ToLower(strings.TrimSpace(name))]
	return value, ok
}

// WithCredentialOverrides attaches both per-credential override maps and the
// levels whose metadata value was malformed when they were read.
func (c Context) WithCredentialOverrides(
	priority, weight map[string]int,
	priorityMalformed, weightMalformed []string,
) Context {
	c = c.WithCredentialPriority(priority).WithCredentialWeight(weight)
	if len(priorityMalformed) > 0 {
		c.credentialPriorityMalformed = append([]string(nil), priorityMalformed...)
	}
	if len(weightMalformed) > 0 {
		c.credentialWeightMalformed = append([]string(nil), weightMalformed...)
	}
	return c
}

// CredentialPriorityMalformed names the metadata levels whose priority override
// value was unusable (empty when every present value was well formed).
func (c Context) CredentialPriorityMalformed() []string { return c.credentialPriorityMalformed }

// CredentialWeightMalformed names the metadata levels whose weight override
// value was unusable (empty when every present value was well formed).
func (c Context) CredentialWeightMalformed() []string { return c.credentialWeightMalformed }

// HasCredentialOverrides reports whether the context carries priority or
// weight overrides. They are not restrictions (HasCredentialRestriction stays
// false), so callers that ask "is anything narrowed" are unaffected.
func (c Context) HasCredentialOverrides() bool {
	return len(c.credentialPriority) > 0 || len(c.credentialWeight) > 0
}
