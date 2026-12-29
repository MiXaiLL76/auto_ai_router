package models

import "testing"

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
	for _, mode := range []RolloutMode{RolloutOff, RolloutShadow, RolloutCanary} {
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
