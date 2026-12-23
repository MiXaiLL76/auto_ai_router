package models

import "sync/atomic"

// PriceProfileVersion is one price profile's currently active snapshot: the
// version and SHA-256 it was read under (for /health and audit), and the
// prices themselves.
type PriceProfileVersion struct {
	Version string
	SHA256  string
	Prices  map[string]*ModelPrice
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
// overwrites its previous value, but a profile the caller omits (this sync
// found no usable current version for it -- a bad row, a dangling pointer,
// a transient read failure) keeps whatever it last successfully resolved
// to, rather than disappearing. This is the "an invalid version is skipped;
// the last valid snapshot stays in memory" guarantee applied per profile,
// not just per version: one profile's bad sync must not blank out every
// profile just because they were read in the same cycle.
func (s *PriceProfileStore) Replace(profiles map[string]PriceProfileVersion) {
	previous := *s.snapshot.Load()
	next := make(map[string]PriceProfileVersion, len(previous)+len(profiles))
	for id, version := range previous {
		next[id] = version
	}
	for id, version := range profiles {
		next[id] = version
	}
	s.snapshot.Store(&next)
}

// Price looks up one model's price within one profile.
func (s *PriceProfileStore) Price(profileID, modelID string) (*ModelPrice, bool) {
	snapshot := *s.snapshot.Load()
	profile, ok := snapshot[profileID]
	if !ok {
		return nil, false
	}
	price, ok := profile.Prices[modelID]
	return price, ok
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
