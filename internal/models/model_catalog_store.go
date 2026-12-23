package models

import "sync/atomic"

// ModelCatalog is one version of the catalog this router has read from the
// database: the public-facing aliasing and surface the account-service
// catalog defines, independently of config.yaml's static sections.
type ModelCatalog struct {
	Version string
	// SHA256 is the digest of the exact air_model_catalog:<version> payload
	// bytes this catalog was decoded from, surfaced on /health (see
	// internal/proxy/health.go) so an operator can confirm the version
	// actually installed matches what account-service most recently wrote.
	SHA256             string
	ModelAlias         map[string]string
	AcceptedModelAlias map[string]string
	ClientModelIDs     []string
}

// ModelCatalogStore holds the single current catalog version. A new version
// is swapped in atomically; a reader never observes a partially-applied
// catalog.
//
// There is only one current catalog (unlike price profiles, there is no
// per-id fan-out), so staying on the previous version when a sync finds
// nothing usable is the caller's job: it simply does not call Replace that
// cycle, and the store goes on serving what it already has.
type ModelCatalogStore struct {
	current atomic.Pointer[ModelCatalog]
}

// NewModelCatalogStore returns a store with an empty catalog (every field
// zero). Current is safe to call before the first Replace.
func NewModelCatalogStore() *ModelCatalogStore {
	s := &ModelCatalogStore{}
	s.current.Store(&ModelCatalog{})
	return s
}

// Replace installs catalog as the current version.
func (s *ModelCatalogStore) Replace(catalog ModelCatalog) {
	next := catalog
	s.current.Store(&next)
}

// Current returns the catalog version currently in effect.
func (s *ModelCatalogStore) Current() ModelCatalog {
	return *s.current.Load()
}
