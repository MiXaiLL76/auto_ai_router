package models

import "sync/atomic"

// DBOrganizationPolicy pairs a DB-sourced *OrganizationPolicy with
// staleness, the same contract PriceProfileVersion uses for price
// profiles: Stale marks an entry this sync could not refresh (its
// air_org_policy row disappeared, failed to decode, or failed validation --
// BuildDBOrganizationPolicies only returns organizations that resolved
// cleanly this cycle), without dropping it outright. A transient sync
// failure must not silently revert a DB-only organization to "no policy",
// which would look identical to it never having existed rather than to a
// sync hiccup.
type DBOrganizationPolicy struct {
	Policy *OrganizationPolicy
	Stale  bool
}

// OrganizationPolicyStore holds the DB-sourced (air_org_policy) half of the
// organization policy registry. On its own it never takes effect on the
// request path -- MergeOrganizationPolicies combines it with the
// config.yaml-loaded registry, and config.yaml always wins for an
// organization id both define, so a DB row can only add an organization
// that client.ts does not already configure.
type OrganizationPolicyStore struct {
	snapshot atomic.Pointer[map[string]DBOrganizationPolicy]
}

// NewOrganizationPolicyStore returns a store with no DB-sourced policies.
// Policy and Snapshot are safe to call before the first Replace.
func NewOrganizationPolicyStore() *OrganizationPolicyStore {
	s := &OrganizationPolicyStore{}
	empty := make(map[string]DBOrganizationPolicy)
	s.snapshot.Store(&empty)
	return s
}

// Replace installs policies as this sync cycle's DB-sourced organizations.
// An organization id present in policies becomes fresh (Stale: false); one
// the store was already holding but that policies omits is kept, marked
// Stale instead of removed -- see DBOrganizationPolicy's doc comment.
func (s *OrganizationPolicyStore) Replace(policies map[string]*OrganizationPolicy) {
	previous := *s.snapshot.Load()
	next := make(map[string]DBOrganizationPolicy, len(previous)+len(policies))
	for organizationID, entry := range previous {
		entry.Stale = true
		next[organizationID] = entry
	}
	for organizationID, policy := range policies {
		next[organizationID] = DBOrganizationPolicy{Policy: policy}
	}
	s.snapshot.Store(&next)
}

// Policy returns the DB-sourced policy for organizationID (Stale or not --
// see MergeOrganizationPolicies for why a Stale entry must still be
// served), or false if there is none at all.
func (s *OrganizationPolicyStore) Policy(organizationID string) (*OrganizationPolicy, bool) {
	entry, ok := (*s.snapshot.Load())[organizationID]
	if !ok {
		return nil, false
	}
	return entry.Policy, true
}

// Snapshot returns every DB-sourced policy this store currently holds,
// Stale ones included.
func (s *OrganizationPolicyStore) Snapshot() map[string]DBOrganizationPolicy {
	return *s.snapshot.Load()
}

// MergeOrganizationPolicies combines the config.yaml-loaded organization
// policies with the DB-sourced ones from air_org_policy: for any
// organization id static already defines, static always wins -- client.ts
// stays the source of truth for an organization it already configures, and
// is never silently overridden by a database row. A DB-sourced policy is
// added only for an organization id static does not have, so a brand-new
// organization can be defined purely through the database, without a
// client.ts entry.
//
// A Stale DB-sourced policy is installed exactly the same as a fresh one --
// it is NOT excluded. A DB-only organization has no file fallback: if a
// Stale entry were skipped, a transient failure to rebuild it (the price
// profile not loaded yet, a mapping target briefly not routable after a
// model-table sync, one bad decode) would make the organization vanish
// from the live registry for that cycle, and effectiveOrganizationPolicy
// (internal/proxy/organization_policy.go) would then find no policy at all
// -- fail-open: the request proceeds with none of that organization's
// model allowlist, credential denylist, or custom pricing enforced. Serving
// the last successfully-built policy (even if its prices are a cycle
// behind) keeps every restriction enforced across the hiccup; only
// BuildDBOrganizationPolicies' own refusal to confirm a policy built from a
// Stale price profile (see its "is stale" error in organization_policy_db.go)
// prevents a transiently-stale price *profile* from being read as this
// cycle's confirmed-fresh organization policy in the first place.
func MergeOrganizationPolicies(static *OrganizationPolicyRegistry, dbStore *OrganizationPolicyStore) *OrganizationPolicyRegistry {
	merged := NewOrganizationPolicyRegistry()
	if static != nil {
		for organizationID, policy := range static.byOrganization {
			merged.byOrganization[organizationID] = policy
		}
	}
	if dbStore != nil {
		for organizationID, entry := range dbStore.Snapshot() {
			if _, exists := merged.byOrganization[organizationID]; exists {
				continue
			}
			merged.byOrganization[organizationID] = entry.Policy
		}
	}
	return merged
}
