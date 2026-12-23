package models

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestOrganizationPolicyStore_ReplaceMarksMissingEntriesStale: the same
// contract PriceProfileStore.Replace gives price profiles -- an
// organization this cycle's map omits is kept, marked Stale, not dropped.
func TestOrganizationPolicyStore_ReplaceMarksMissingEntriesStale(t *testing.T) {
	store := NewOrganizationPolicyStore()
	first := &OrganizationPolicy{OrganizationID: "org-1"}
	store.Replace(map[string]*OrganizationPolicy{"org-1": first})

	policy, ok := store.Policy("org-1")
	assert.True(t, ok)
	assert.Same(t, first, policy)

	// A sync that no longer reports org-1 must not make it vanish outright.
	store.Replace(map[string]*OrganizationPolicy{})

	_, ok = store.Policy("org-1")
	assert.False(t, ok, "a Stale entry must not be returned by Policy")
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
	_, ok := store.Policy("org-1")
	assert.False(t, ok)

	refreshed := &OrganizationPolicy{OrganizationID: "org-1"}
	store.Replace(map[string]*OrganizationPolicy{"org-1": refreshed})

	policy, ok := store.Policy("org-1")
	assert.True(t, ok)
	assert.Same(t, refreshed, policy)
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

// TestMergeOrganizationPolicies_ExcludesStaleDBEntries: a Stale DB-sourced
// policy (the row disappeared, or the last sync couldn't rebuild it) must
// not be served -- falling silently back to "no organization" would be
// wrong here too, but that is exactly what a DB-only organization having no
// static fallback means; the safety is that Stale is excluded rather than
// served as if it were still fresh.
func TestMergeOrganizationPolicies_ExcludesStaleDBEntries(t *testing.T) {
	static := NewOrganizationPolicyRegistry()
	dbStore := NewOrganizationPolicyStore()
	dbStore.Replace(map[string]*OrganizationPolicy{"org-db-only": {OrganizationID: "org-db-only"}})
	dbStore.Replace(map[string]*OrganizationPolicy{}) // org-db-only is now Stale

	merged := MergeOrganizationPolicies(static, dbStore)

	_, ok := merged.Policy("org-db-only")
	assert.False(t, ok, "a Stale DB-sourced policy must not be served")
}
