package models

import "sync/atomic"

// PriceProfileVersion is one price profile's currently active snapshot: the
// version and SHA-256 it was read under (for /health and audit), and the
// prices themselves.
type PriceProfileVersion struct {
	Version string
	SHA256  string
	Prices  map[string]*ModelPrice
	// Stale is true when this snapshot was not refreshed by the most recent
	// Replace call -- the last sync found nothing usable for this profile
	// (a dangling current_version pointer, a rejected payload), so this is
	// a carried-over value, not confirmation that it is still correct now.
	// A caller about to bill a real request from this profile (as opposed
	// to a shadow-mode comparison, which stays useful either way) should
	// treat Stale as "not currently available" and fall back instead of
	// serving an indefinitely-old rate.
	Stale bool
}

// PriceProfileStore holds every price profile this router has read from the
// database, keyed by profile_id. A whole new map is swapped in atomically on
// each sync: a reader never observes a mix of an old and a new snapshot, and
// readers never block a sync in progress or each other.
//
// The store takes no dependency on how profiles are read (litellmdb's row
// shapes): the caller (the sync loop) translates what it fetched into
// PriceProfileVersion before calling Replace, so this package stays free of
// a litellmdb import.
type PriceProfileStore struct {
	snapshot atomic.Pointer[map[string]PriceProfileVersion]
}

// NewPriceProfileStore returns an empty store. Price and Snapshot are safe to
// call before the first Replace; they simply find nothing.
func NewPriceProfileStore() *PriceProfileStore {
	s := &PriceProfileStore{}
	empty := map[string]PriceProfileVersion{}
	s.snapshot.Store(&empty)
	return s
}

// Replace merges profiles into the store's snapshot: a profile named here
// overwrites its previous value (Stale cleared, since this cycle refreshed
// it), but a profile the caller omits (this sync found no usable current
// version for it -- a bad row, a dangling pointer, a transient read
// failure) keeps whatever it last successfully resolved to, marked Stale,
// rather than disappearing. This is the "an invalid version is skipped;
// the last valid snapshot stays in memory" guarantee applied per profile,
// not just per version: one profile's bad sync must not blank out every
// profile just because they were read in the same cycle -- while still
// telling a caller that is about to bill from it that it did not actually
// come from the latest sync.
func (s *PriceProfileStore) Replace(profiles map[string]PriceProfileVersion) {
	previous := *s.snapshot.Load()
	next := make(map[string]PriceProfileVersion, len(previous)+len(profiles))
	for id, version := range previous {
		version.Stale = true
		next[id] = version
	}
	for id, version := range profiles {
		version.Stale = false
		next[id] = version
	}
	s.snapshot.Store(&next)
}

// Price looks up one model's price within this profile snapshot, using the
// same exact-then-normalized lookup as OrganizationPolicy.Price.
func (v PriceProfileVersion) Price(modelID string) (*ModelPrice, bool) {
	return LookupProfilePrice(v.Prices, modelID)
}

// ResolvePrice resolves the first candidate with a price row in this profile
// snapshot and returns the key of the row that matched (see
// LookupProfilePriceKey).
func (v PriceProfileVersion) ResolvePrice(candidates ...string) (string, *ModelPrice) {
	return resolveProfilePrice(v.Prices, candidates...)
}

// Price looks up one model's price within one profile.
func (s *PriceProfileStore) Price(profileID, modelID string) (*ModelPrice, bool) {
	snapshot := *s.snapshot.Load()
	profile, ok := snapshot[profileID]
	if !ok {
		return nil, false
	}
	return profile.Price(modelID)
}

// ResolvePrice resolves the first candidate with a price row within one
// profile and returns the key of the row that matched.
func (s *PriceProfileStore) ResolvePrice(profileID string, candidates ...string) (string, *ModelPrice) {
	snapshot := *s.snapshot.Load()
	profile, ok := snapshot[profileID]
	if !ok {
		return "", nil
	}
	return profile.ResolvePrice(candidates...)
}

// Profile returns one profile's current version and SHA-256, for /health
// and audit.
func (s *PriceProfileStore) Profile(profileID string) (PriceProfileVersion, bool) {
	snapshot := *s.snapshot.Load()
	profile, ok := snapshot[profileID]
	return profile, ok
}

// Snapshot returns every profile currently held. The caller must treat the
// result as read-only: it is the same map readers are using concurrently.
func (s *PriceProfileStore) Snapshot() map[string]PriceProfileVersion {
	return *s.snapshot.Load()
}
