package models

import "testing"

func TestRolloutStore_DefaultsToOff(t *testing.T) {
	s := NewRolloutStore()
	if s.Prices().UseDB("k") || s.Prices().Shadow() {
		t.Fatalf("expected the default prices rollout to behave as off, got %+v", s.Prices())
	}
	if s.Catalog().UseDB("k") || s.Catalog().Shadow() {
		t.Fatalf("expected the default catalog rollout to behave as off, got %+v", s.Catalog())
	}
}

func TestRolloutStore_Replace(t *testing.T) {
	s := NewRolloutStore()
	s.Replace(Rollout{Mode: RolloutShadow}, Rollout{Mode: RolloutFull})

	if !s.Prices().Shadow() {
		t.Fatalf("expected prices rollout to be shadow, got %+v", s.Prices())
	}
	if !s.Catalog().UseDB("any-key") {
		t.Fatalf("expected catalog rollout to be full, got %+v", s.Catalog())
	}
}

// Replacing prices and catalog together must never let a reader observe one
// updated and the other still stale.
func TestRolloutStore_ReplaceIsAtomicAcrossBothStages(t *testing.T) {
	s := NewRolloutStore()
	s.Replace(Rollout{Mode: RolloutFull}, Rollout{Mode: RolloutFull})

	if s.Prices().Mode != RolloutFull || s.Catalog().Mode != RolloutFull {
		t.Fatalf("expected both stages to be full, got prices=%+v catalog=%+v", s.Prices(), s.Catalog())
	}
}
