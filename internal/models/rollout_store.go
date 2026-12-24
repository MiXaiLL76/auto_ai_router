package models

import "sync/atomic"

// rolloutPair is prices and catalog's rollout stages together, so a reader
// of one never observes it paired with a stale value of the other.
type rolloutPair struct {
	Prices  Rollout
	Catalog Rollout
}

// RolloutStore holds the current air_rollout row: the prices and catalog
// rollout stages, replaced together atomically on each sync.
type RolloutStore struct {
	current atomic.Pointer[rolloutPair]
}

// NewRolloutStore returns a store whose stages are both the zero Rollout
// (Mode "", which Rollout.UseDB and Rollout.Shadow treat as off) -- safe to
// read before the first Replace.
func NewRolloutStore() *RolloutStore {
	s := &RolloutStore{}
	s.current.Store(&rolloutPair{})
	return s
}

// Replace installs prices and catalog as the current rollout stages.
func (s *RolloutStore) Replace(prices, catalog Rollout) {
	s.current.Store(&rolloutPair{Prices: prices, Catalog: catalog})
}

// Prices returns the current rollout stage for prices.
func (s *RolloutStore) Prices() Rollout {
	return s.current.Load().Prices
}

// Catalog returns the current rollout stage for the model catalog.
func (s *RolloutStore) Catalog() Rollout {
	return s.current.Load().Catalog
}
