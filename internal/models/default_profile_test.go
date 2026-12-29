package models

import "testing"

func TestDefaultProfilePublication(t *testing.T) {
	registry := NewModelPriceRegistry()
	store := NewPriceProfileStore()
	registry.BindDefaultProfile(store, "default")
	fallback := &ModelPrice{InputCostPerToken: 1}
	registry.Update(map[string]*ModelPrice{"model": fallback})
	if registry.GetPrice("model") != fallback {
		t.Fatal("missing startup fallback")
	}
	publish := func(version string, rate float64) {
		store.Replace(map[string]PriceProfileVersion{"default": {Version: version, SHA256: "digest-" + version, Prices: map[string]*ModelPrice{"model": {InputCostPerToken: rate}}}})
	}
	publish("v1", 2)
	pinned := registry.BillingPrices("", "", "")
	registry.Update(map[string]*ModelPrice{"model": fallback})
	publish("v2", 3)
	store.Replace(nil)
	_, old := pinned.Lookup("model")
	if old.InputCostPerToken != 2 || pinned.Version != "v1" || pinned.ProfileID != "default" || pinned.SHA256 != "digest-v1" {
		t.Fatal("request lost its original tariff")
	}
	if registry.GetPrice("model").InputCostPerToken != 3 {
		t.Fatal("lost last valid publication")
	}
}
