package scope

import "regexp"

var credentialRoutingIDPattern = regexp.MustCompile(`^route-[0-9]{1,12}$`)

// WithoutCredentialRestriction preserves existing diagnostic visibility
// without correlating the routing IDs in metadata with account names.
func (c Context) WithoutCredentialRestriction() Context {
	c.credentialIDs = nil
	c.credentialNames = nil
	c.directOnly = false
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
	return c.credentialIDs != nil || c.credentialNames != nil || c.directOnly
}

// RestrictToDirectCredentials excludes remote routers without restricting account names.
func (c Context) RestrictToDirectCredentials() Context {
	c.directOnly = true
	return c
}

func (c Context) AllowsCredentialID(id string) bool {
	if c.credentialIDs == nil {
		return true
	}
	_, allowed := c.credentialIDs[id]
	return id != "" && allowed
}

// RestrictCredentialNames intersects operator allowlists using exact account names.
func (c Context) RestrictCredentialNames(names []string) Context {
	allowed := make(map[string]struct{}, len(names))
	for _, name := range names {
		if c.AllowsCredentialName(name) {
			allowed[name] = struct{}{}
		}
	}
	c.credentialNames = allowed
	return c
}

func (c Context) AllowsCredentialName(name string) bool {
	if c.credentialNames == nil {
		return true
	}
	_, allowed := c.credentialNames[name]
	return allowed
}
