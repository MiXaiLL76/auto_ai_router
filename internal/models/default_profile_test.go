package models

import (
	"testing"
	"time"
)

func TestDefaultProfilePublication(t *testing.T) {
	registry := NewModelPriceRegistry()
	store := NewPriceProfileStore()
	rollout := NewRolloutStore()
	registry.BindDefaultProfile(store, rollout, "default")
	fallback := &ModelPrice{InputCostPerToken: 1}
	registry.Update(map[string]*ModelPrice{"model": fallback})
	if registry.GetPrice("model") != nil {
		t.Fatal("uninitialized rollout used a file price")
	}
	publish := func(version string, rate float64) {
		store.Replace(map[string]PriceProfileVersion{"default": {Version: version, SHA256: "digest-" + version, Prices: map[string]*ModelPrice{"model": {InputCostPerToken: rate}}}})
	}
	rollout.Replace(Rollout{Mode: RolloutFull}, Rollout{})
	if registry.GetPrice("model") != nil {
		t.Fatal("cold start used a file price")
	}
	publish("v1", 2)
	for _, mode := range []RolloutMode{RolloutOff, RolloutShadow, RolloutCanary, "Full", "unknown"} {
		rollout.Replace(Rollout{Mode: mode}, Rollout{})
		if registry.GetPrice("model") != fallback {
			t.Fatal(mode)
		}
	}
	rollout.Replace(Rollout{Mode: RolloutFull}, Rollout{})
	pinned := registry.BillingPrices("", "", "")
	registry.Update(map[string]*ModelPrice{"model": fallback})
	publish("v2", 3)
	if registry.GetPrice("model").InputCostPerToken != 3 {
		t.Fatal("missing publication")
	}
	store.Replace(nil)
	_, old := pinned.Lookup("model")
	if old.InputCostPerToken != 2 || pinned.Version != "v1" || pinned.ProfileID != "default" || pinned.SHA256 != "digest-v1" {
		t.Fatal("request lost its original tariff")
	}
	if registry.GetPrice("model").InputCostPerToken != 3 {
		t.Fatal("lost the last verified DB generation")
	}
}

func TestDefaultProfileOverrides(t *testing.T) {
	var overrides priceOverrides
	if err := overrides.UnmarshalJSON([]byte(`{
 "organizations":{"org":{"model":{"input_cost_per_token":2,"output_cost_per_token":3,"cache_read_input_token_cost":4}}},
 "teams":{"team":{"model":{"input_cost_per_token":5,"output_cost_per_token":6}}},
 "keys":{"key":{"model":{"input_cost_per_token":0},"file-only":{"input_cost_per_token":9}}}
 }`)); err != nil {
		t.Fatal(err)
	}
	registry := NewModelPriceRegistry()
	registry.update(map[string]*ModelPrice{"file-only": {InputCostPerToken: 10}}, overrides)
	store := NewPriceProfileStore()
	rollout := NewRolloutStore()
	registry.BindDefaultProfile(store, rollout, "default")
	base := &ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1}
	store.Replace(map[string]PriceProfileVersion{"default": {Version: "v1", Prices: map[string]*ModelPrice{"model": base}}})
	for _, mode := range []RolloutMode{RolloutFull, RolloutCanary} {
		rollout.Replace(Rollout{Mode: mode, DBPercentBP: 10000}, Rollout{})
		snapshot := registry.BillingPrices("org", "team", "key")
		_, price, _ := snapshot.LookupAt(time.Time{}, "model")
		custom, _ := snapshot.ApplyAt(time.Time{}, "model", &ModelPrice{InputCostPerToken: 11})
		for _, got := range []*ModelPrice{price, custom} {
			if got == nil || got.InputCostPerToken != 0 || got.OutputCostPerToken != 6 || got.CacheReadInputTokenCost != 4 {
				t.Fatalf("%s: wrong organization, team or key overrides: %+v", mode, got)
			}
		}
		if _, missing := snapshot.Lookup("file-only"); missing != nil {
			t.Fatal("override exposed a missing DB model")
		}
		if _, original := registry.BillingPrices("", "", "").Lookup("model"); original != base || original.InputCostPerToken != 1 {
			t.Fatal("override modified shared price")
		}
	}
}
