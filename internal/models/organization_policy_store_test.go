package models

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestOrganizationPolicyStore_ReplaceMarksMissingEntriesStale: the same
// contract PriceProfileStore.Replace gives price profiles -- an
// organization this cycle's map omits is kept, marked Stale, not dropped,
// and Policy keeps returning it (Stale or not; see MergeOrganizationPolicies'
// doc comment on why a DB-only organization's restrictions must stay
// enforced across a transient sync failure rather than fail open).
func TestOrganizationPolicyStore_ReplaceMarksMissingEntriesStale(t *testing.T) {
	store := NewOrganizationPolicyStore()
	first := &OrganizationPolicy{OrganizationID: "org-1"}
	store.Replace(map[string]*OrganizationPolicy{"org-1": first})

	policy, ok := store.Policy("org-1")
	assert.True(t, ok)
	assert.Same(t, first, policy)

	// A sync that no longer reports org-1 must not make it vanish outright.
	store.Replace(map[string]*OrganizationPolicy{})

	policy, ok = store.Policy("org-1")
	assert.True(t, ok, "Policy must keep serving a Stale entry, not just Snapshot")
	assert.Same(t, first, policy)
	snapshot := store.Snapshot()
	entry, exists := snapshot["org-1"]
	assert.True(t, exists, "Replace must keep the entry, only mark it Stale")
	assert.True(t, entry.Stale)
	assert.Same(t, first, entry.Policy)
}

// TestOrganizationPolicyStore_ReplaceRefreshesStaleEntries: an organization
// that reappears in a later sync must become fresh again.
func TestOrganizationPolicyStore_ReplaceRefreshesStaleEntries(t *testing.T) {
	store := NewOrganizationPolicyStore()
	store.Replace(map[string]*OrganizationPolicy{"org-1": {OrganizationID: "org-1"}})
	store.Replace(map[string]*OrganizationPolicy{})
	snapshot := store.Snapshot()
	assert.True(t, snapshot["org-1"].Stale, "sanity: org-1 must be Stale before the refresh")

	refreshed := &OrganizationPolicy{OrganizationID: "org-1"}
	store.Replace(map[string]*OrganizationPolicy{"org-1": refreshed})

	policy, ok := store.Policy("org-1")
	assert.True(t, ok)
	assert.Same(t, refreshed, policy)
	assert.False(t, store.Snapshot()["org-1"].Stale)
}

// TestMergeOrganizationPolicies_StaticWinsOnConflict: an organization id
// config.yaml already defines must never be overridden by a DB row -- the
// database only fills gaps client.ts doesn't already have an entry for.
func TestMergeOrganizationPolicies_StaticWinsOnConflict(t *testing.T) {
	static := NewOrganizationPolicyRegistry()
	staticPolicy := &OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "file-profile"}
	static.byOrganization["org-1"] = staticPolicy

	dbStore := NewOrganizationPolicyStore()
	dbStore.Replace(map[string]*OrganizationPolicy{"org-1": {OrganizationID: "org-1", PriceProfileID: "db-profile"}})

	merged := MergeOrganizationPolicies(static, dbStore)

	policy, ok := merged.Policy("org-1")
	assert.True(t, ok)
	assert.Same(t, staticPolicy, policy, "config.yaml's policy must win over the DB-sourced one")
}

// TestMergeOrganizationPolicies_DBAddsNewOrganization: a DB-only
// organization (no client.ts entry) must be reachable through the merged
// registry -- this is the entire point of the DB org-policy feed.
func TestMergeOrganizationPolicies_DBAddsNewOrganization(t *testing.T) {
	static := NewOrganizationPolicyRegistry()
	dbStore := NewOrganizationPolicyStore()
	dbPolicy := &OrganizationPolicy{OrganizationID: "org-db-only", PriceProfileID: "db-profile"}
	dbStore.Replace(map[string]*OrganizationPolicy{"org-db-only": dbPolicy})

	merged := MergeOrganizationPolicies(static, dbStore)

	policy, ok := merged.Policy("org-db-only")
	assert.True(t, ok)
	assert.Same(t, dbPolicy, policy)
}

// TestMergeOrganizationPolicies_ServesStaleDBEntries is a Qodo-flagged
// regression: a Stale DB-sourced policy (the row disappeared, failed to
// decode, or failed validation on the latest sync) must still be served,
// not excluded. A DB-only organization has no static (config.yaml)
// fallback -- excluding it would make effectiveOrganizationPolicy
// (internal/proxy/organization_policy.go) find no policy at all for that
// organization's keys, and the request would proceed with none of its
// model allowlist, credential denylist, or custom pricing enforced: a
// transient sync hiccup failing open into unrestricted access instead of
// continuing to enforce the last successfully-built policy.
func TestMergeOrganizationPolicies_ServesStaleDBEntries(t *testing.T) {
	static := NewOrganizationPolicyRegistry()
	dbStore := NewOrganizationPolicyStore()
	dbPolicy := &OrganizationPolicy{OrganizationID: "org-db-only"}
	dbStore.Replace(map[string]*OrganizationPolicy{"org-db-only": dbPolicy})
	dbStore.Replace(map[string]*OrganizationPolicy{}) // org-db-only is now Stale

	merged := MergeOrganizationPolicies(static, dbStore)

	policy, ok := merged.Policy("org-db-only")
	assert.True(t, ok, "a Stale DB-sourced policy must still be served -- see MergeOrganizationPolicies' doc comment")
	assert.Same(t, dbPolicy, policy)
}
