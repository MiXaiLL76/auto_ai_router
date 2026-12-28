package models

import "testing"

func TestPriceProfileStore_EmptyBeforeReplace(t *testing.T) {
	s := NewPriceProfileStore()
	if _, ok := s.Price("default", "openai/gpt-5.2"); ok {
		t.Fatal("expected no price before any Replace")
	}
	if snap := s.Snapshot(); len(snap) != 0 {
		t.Fatalf("expected an empty snapshot, got %d entries", len(snap))
	}
}

func TestPriceProfileStore_ReplaceAndLookup(t *testing.T) {
	s := NewPriceProfileStore()
	price := &ModelPrice{InputCostPerToken: 0.00000125}
	s.Replace(map[string]PriceProfileVersion{
		"default": {Version: "v1", SHA256: "abc", Prices: map[string]*ModelPrice{"openai/gpt-5.2": price}},
	})

	got, ok := s.Price("default", "openai/gpt-5.2")
	if !ok || got != price {
		t.Fatalf("expected to find the price just installed, got %v, %v", got, ok)
	}
	if _, ok := s.Price("default", "no-such-model"); ok {
		t.Fatal("expected no price for an unknown model")
	}
	if _, ok := s.Price("no-such-profile", "openai/gpt-5.2"); ok {
		t.Fatal("expected no price for an unknown profile")
	}

	profile, ok := s.Profile("default")
	if !ok || profile.Version != "v1" || profile.SHA256 != "abc" {
		t.Fatalf("unexpected profile info: %+v, %v", profile, ok)
	}
	if profile.Stale {
		t.Fatal("a profile just refreshed by Replace must not be marked Stale")
	}
}

// A profile omitted from a later Replace call (its current sync found no
// usable version for it) must keep serving its last good value, not
// disappear: an invalid version is logged and skipped upstream, but the
// store itself must not blank out a profile just because one sync cycle
// didn't carry it.
func TestPriceProfileStore_OmittedProfileKeepsPreviousValue(t *testing.T) {
	s := NewPriceProfileStore()
	first := &ModelPrice{InputCostPerToken: 1}
	second := &ModelPrice{InputCostPerToken: 2}
	s.Replace(map[string]PriceProfileVersion{
		"a": {Version: "v1", Prices: map[string]*ModelPrice{"m": first}},
		"b": {Version: "v1", Prices: map[string]*ModelPrice{"m": second}},
	})

	// Next sync only has a fresh version of "a"; "b" found nothing usable.
	s.Replace(map[string]PriceProfileVersion{
		"a": {Version: "v2", Prices: map[string]*ModelPrice{"m": first}},
	})

	profileB, ok := s.Profile("b")
	if !ok || profileB.Version != "v1" {
		t.Fatalf("expected profile b to keep its last good version, got %+v, %v", profileB, ok)
	}
	if !profileB.Stale {
		t.Fatal("expected profile b, carried over from an earlier sync, to be marked Stale")
	}
	profileA, ok := s.Profile("a")
	if !ok || profileA.Version != "v2" {
		t.Fatalf("expected profile a to have the new version, got %+v, %v", profileA, ok)
	}
	if profileA.Stale {
		t.Fatal("expected profile a, refreshed this cycle, to not be marked Stale")
	}

	// A profile can recover: once a later sync refreshes it again, Stale
	// must clear.
	s.Replace(map[string]PriceProfileVersion{
		"b": {Version: "v2", Prices: map[string]*ModelPrice{"m": second}},
	})
	profileB, ok = s.Profile("b")
	if !ok || profileB.Stale {
		t.Fatalf("expected profile b to no longer be Stale after a sync refreshed it, got %+v, %v", profileB, ok)
	}
}

func TestPriceProfileStore_ReplaceOverwritesSameProfile(t *testing.T) {
	s := NewPriceProfileStore()
	s.Replace(map[string]PriceProfileVersion{"a": {Version: "v1"}})
	s.Replace(map[string]PriceProfileVersion{"a": {Version: "v2"}})

	profile, ok := s.Profile("a")
	if !ok || profile.Version != "v2" {
		t.Fatalf("expected the newer version to win, got %+v, %v", profile, ok)
	}
}

// A DB price profile keyed by bare model names must price the
// provider-prefixed public names clients send, using the same
// exact-then-normalized lookup as the default price registry.
func TestPriceProfileStore_PriceUsesNormalizedFallback(t *testing.T) {
	s := NewPriceProfileStore()
	bare := &ModelPrice{InputCostPerToken: 0.5}
	exact := &ModelPrice{InputCostPerToken: 0.75}
	s.Replace(map[string]PriceProfileVersion{
		"default": {Version: "v1", Prices: map[string]*ModelPrice{
			"glm-5.3-flash":      bare,
			"z-ai/glm-5.3-flash": exact,
		}},
	})

	got, ok := s.Price("default", "z-ai/glm-5.3-flash")
	if !ok || got != exact {
		t.Fatalf("expected the exact key to win, got %v, %v", got, ok)
	}
	got, ok = s.Price("default", "other/glm-5.3-flash")
	if !ok || got != bare {
		t.Fatalf("expected the normalized bare key fallback, got %v, %v", got, ok)
	}
}
