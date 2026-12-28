package models

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestParseToolPricesReadsTheMoonshotPrices checks that the tool price
// document is read as it is written.
func TestParseToolPricesReadsTheMoonshotPrices(t *testing.T) {
	document := `{
		"tool_prices": {
			"moonshot": {
				"search_cost_per_call": 0.013,
				"search_pro_cost_per_call": 0.013,
				"fetch_cost_per_call": 0.013,
				"rate": 1.3
			}
		}
	}`
	doc, err := ParseToolPrices([]byte(document))
	if err != nil {
		t.Fatalf("ParseToolPrices: %v", err)
	}
	prices, ok := doc.MoonshotToolPrices()
	if !ok {
		t.Fatal("the document does not name Moonshot")
	}
	if prices.SearchCostPerCall != 0.013 ||
		prices.SearchProCostPerCall != 0.013 ||
		prices.FetchCostPerCall != 0.013 {
		t.Errorf("unexpected prices: %+v", prices)
	}
	if prices.Rate != 1.3 {
		t.Errorf("the rate = %v, want 1.3", prices.Rate)
	}
}

// TestParseToolPricesRejectsNegativePrices checks the validation: a
// negative price would silently refund the client.
func TestParseToolPricesRejectsNegativePrices(t *testing.T) {
	document := `{"tool_prices":{"moonshot":{"search_cost_per_call":-0.013}}}`
	if _, err := ParseToolPrices([]byte(document)); err == nil {
		t.Error("a negative price must be rejected")
	}
}

// TestParseToolPricesAcceptsAnEmptyDocument checks that a document without
// Moonshot is valid: the tools are simply free.
func TestParseToolPricesAcceptsAnEmptyDocument(t *testing.T) {
	doc, err := ParseToolPrices([]byte(`{"tool_prices":{}}`))
	if err != nil {
		t.Fatalf("ParseToolPrices: %v", err)
	}
	if _, ok := doc.MoonshotToolPrices(); ok {
		t.Error("an empty document must not name Moonshot")
	}
}

// TestLoadToolPricesReadsTheFile checks the loader.
func TestLoadToolPricesReadsTheFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "tool_prices.json")
	document := `{"tool_prices":{"moonshot":{"search_cost_per_call":0.013,"search_pro_cost_per_call":0.013,"fetch_cost_per_call":0.013,"rate":1.3}}}`
	if err := os.WriteFile(path, []byte(document), 0o600); err != nil {
		t.Fatalf("writing the document: %v", err)
	}
	doc, err := LoadToolPrices(path)
	if err != nil {
		t.Fatalf("LoadToolPrices: %v", err)
	}
	prices, ok := doc.MoonshotToolPrices()
	if !ok {
		t.Fatal("the document does not name Moonshot")
	}
	if prices.SearchCostPerCall != 0.013 {
		t.Errorf("the search price = %v, want 0.013", prices.SearchCostPerCall)
	}
}

// TestLoadToolPricesWithoutAPathIsEmpty checks that an unconfigured path is
// not an error: the tools are simply free.
func TestLoadToolPricesWithoutAPathIsEmpty(t *testing.T) {
	doc, err := LoadToolPrices("")
	if err != nil {
		t.Fatalf("LoadToolPrices: %v", err)
	}
	if doc != nil {
		t.Errorf("an absent path must load nothing, got %+v", doc)
	}
}

// TestMoonshotToolPricesRideOnTheModelRow checks that the router's own tool
// prices reach the model's row, so the ordinary cost calculation prices the
// router's calls like any other tool charge -- and only for Moonshot's own
// models.
func TestMoonshotToolPricesRideOnTheModelRow(t *testing.T) {
	registry := NewModelPriceRegistry()
	registry.SetMoonshotToolPrices(&ToolPricesProvider{
		SearchCostPerCall:    0.013,
		SearchProCostPerCall: 0.013,
		FetchCostPerCall:     0.013,
		Rate:                 1.3,
	})
	registry.Update(map[string]*ModelPrice{
		"kimi-k2": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6},
		"gpt-4o":  {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6},
	})

	kimi := registry.GetPrice("kimi-k2")
	if kimi == nil {
		t.Fatal("the registry has no kimi-k2")
	}
	if kimi.ToolCostPerCall[ToolMoonshotSearch] != 0.013 ||
		kimi.ToolCostPerCall[ToolMoonshotSearchPro] != 0.013 ||
		kimi.ToolCostPerCall[ToolMoonshotFetch] != 0.013 {
		t.Errorf("the Moonshot tool prices did not reach the model's row: %+v", kimi.ToolCostPerCall)
	}

	other := registry.GetPrice("gpt-4o")
	if other == nil {
		t.Fatal("the registry has no gpt-4o")
	}
	if other.ToolCostPerCall[ToolMoonshotSearch] != 0 {
		t.Errorf("another provider's model got Moonshot's tool prices: %+v", other.ToolCostPerCall)
	}
}

// TestMoonshotToolPricesSurviveTheDBMerge checks the other path the prices
// take: a price row that comes from the database must carry them too, or a
// database-sourced Moonshot model would price the router's calls at zero.
func TestMoonshotToolPricesSurviveTheDBMerge(t *testing.T) {
	registry := NewModelPriceRegistry()
	registry.SetMoonshotToolPrices(&ToolPricesProvider{
		SearchCostPerCall:    0.013,
		SearchProCostPerCall: 0.013,
		FetchCostPerCall:     0.013,
	})
	registry.MergeDB(map[string]*ModelPrice{
		"kimi-k2": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6},
	})
	kimi := registry.GetPrice("kimi-k2")
	if kimi == nil {
		t.Fatal("the registry has no kimi-k2")
	}
	if kimi.ToolCostPerCall[ToolMoonshotSearch] != 0.013 {
		t.Errorf("the Moonshot tool prices did not survive the DB merge: %+v", kimi.ToolCostPerCall)
	}
}

// TestMoonshotToolCallsArePriced checks the cost calculation: the router's
// own calls are priced by their count, and the counters are the billable
// ones.
func TestMoonshotToolCallsArePriced(t *testing.T) {
	registry := NewModelPriceRegistry()
	registry.SetMoonshotToolPrices(&ToolPricesProvider{
		SearchCostPerCall:    0.013,
		SearchProCostPerCall: 0.013,
		FetchCostPerCall:     0.013,
	})
	registry.Update(map[string]*ModelPrice{
		"kimi-k2": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6},
	})
	price := registry.GetPrice("kimi-k2")
	if price == nil {
		t.Fatal("the registry has no kimi-k2")
	}

	usage := &converter.TokenUsage{
		PromptTokens:              100,
		CompletionTokens:          20,
		MoonshotSearchRequests:    1,
		MoonshotSearchProRequests: 1,
		MoonshotFetchRequests:     1,
	}
	costs := CalculateTokenCosts(usage, price)
	if diff := costs.MoonshotSearchCost - 0.013; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("the search cost = %v, want 0.013", costs.MoonshotSearchCost)
	}
	if diff := costs.MoonshotSearchProCost - 0.013; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("the search_pro cost = %v, want 0.013", costs.MoonshotSearchProCost)
	}
	if diff := costs.MoonshotFetchCost - 0.013; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("the fetch cost = %v, want 0.013", costs.MoonshotFetchCost)
	}
	// The three tools enter the total once, through the tool usage cost.
	wantToolCost := 0.039
	if diff := costs.ToolUsageCost - wantToolCost; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("the tool usage cost = %v, want %v", costs.ToolUsageCost, wantToolCost)
	}
	wantTotal := 100*1e-6 + 20*2e-6 + wantToolCost
	if diff := costs.TotalCost - wantTotal; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("the total cost = %v, want %v", costs.TotalCost, wantTotal)
	}
}

// TestApplyProfileMoonshotToolPrices checks that the router's own Moonshot
// tool prices reach organization-profile rows (org tariff files and DB price
// profiles, which never pass through ModelPriceRegistry.Update/MergeDB) --
// otherwise a DB-priced organization's Moonshot Search/Fetch calls bill at
// zero. An explicit price on the profile row wins over the router-wide
// default, and another provider's model is left untouched.
func TestApplyProfileMoonshotToolPrices(t *testing.T) {
	prices := map[string]*ModelPrice{
		"kimi-k3.1-pro": {InputCostPerToken: 2.6e-6, OutputCostPerToken: 1.3e-5},
		"kimi-k3": {
			InputCostPerToken: 1e-6,
			ToolCostPerCall:   map[string]float64{ToolMoonshotSearch: 0.02},
		},
		"gpt-4o": {InputCostPerToken: 1e-6},
	}
	ApplyProfileMoonshotToolPrices(prices, &ToolPricesProvider{
		SearchCostPerCall:    0.013,
		SearchProCostPerCall: 0.013,
		FetchCostPerCall:     0.013,
	})

	pro := prices["kimi-k3.1-pro"]
	if pro.ToolCostPerCall[ToolMoonshotSearch] != 0.013 ||
		pro.ToolCostPerCall[ToolMoonshotSearchPro] != 0.013 ||
		pro.ToolCostPerCall[ToolMoonshotFetch] != 0.013 {
		t.Errorf("the Moonshot tool prices did not reach the profile row: %+v", pro.ToolCostPerCall)
	}
	costs := CalculateTokenCosts(&converter.TokenUsage{
		PromptTokens:           100,
		CompletionTokens:       20,
		MoonshotSearchRequests: 1,
	}, pro)
	if diff := costs.MoonshotSearchCost - 0.013; diff > 1e-9 || diff < -1e-9 {
		t.Errorf("the search cost = %v, want 0.013", costs.MoonshotSearchCost)
	}

	k3 := prices["kimi-k3"]
	if k3.ToolCostPerCall[ToolMoonshotSearch] != 0.02 {
		t.Errorf("an explicit profile price was overwritten: %+v", k3.ToolCostPerCall)
	}
	if k3.ToolCostPerCall[ToolMoonshotSearchPro] != 0.013 || k3.ToolCostPerCall[ToolMoonshotFetch] != 0.013 {
		t.Errorf("the missing Moonshot tool prices were not filled in: %+v", k3.ToolCostPerCall)
	}

	other := prices["gpt-4o"]
	if other.ToolCostPerCall[ToolMoonshotSearch] != 0 {
		t.Errorf("another provider's model got Moonshot's tool prices: %+v", other.ToolCostPerCall)
	}
}

// TestApplyProfileMoonshotToolPricesSurviveSchedule: a window row is a full
// copy of the base row, precomputed by the strict decoder before the router's
// Moonshot tool prices are applied. Applying them to the base row alone left
// every scheduled window billing the tools at zero. Regression for the
// reviewer-found case: a kimi row with a pricing_schedule and one Basic
// search + one Pro search + one fetch must cost $0.039 in the active window.
func TestApplyProfileMoonshotToolPricesSurviveSchedule(t *testing.T) {
	prices, _, err := DecodeStrictPriceProfile([]byte(`{"kimi-k3":{
		"input_cost_per_token":0.000001,
		"pricing_schedule":[{"name":"daily","start_utc":"00:00","end_utc":"24:00","input_cost_per_token":0.000002}]
	}}`), "price profile")
	require.NoError(t, err)

	ApplyProfileMoonshotToolPrices(prices, &ToolPricesProvider{
		SearchCostPerCall:    0.013,
		SearchProCostPerCall: 0.013,
		FetchCostPerCall:     0.013,
	})

	row, window := prices["kimi-k3"].PriceAt(time.Date(2026, 12, 28, 12, 0, 0, 0, time.UTC))
	require.Equal(t, "daily", window)
	require.InDelta(t, 0.000002, row.InputCostPerToken, 1e-12, "the window's own rate still applies")

	costs := CalculateTokenCosts(&converter.TokenUsage{
		MoonshotSearchRequests:    1,
		MoonshotSearchProRequests: 1,
		MoonshotFetchRequests:     1,
	}, row)
	assert.InDelta(t, 0.039, costs.TotalCost, 1e-9)
}

// TestMoonshotToolsWithoutPricesAreFree checks the other end: a router with
// no tool price document charges nothing for its own calls, rather than
// inventing a price.
func TestMoonshotToolsWithoutPricesAreFree(t *testing.T) {
	registry := NewModelPriceRegistry()
	registry.Update(map[string]*ModelPrice{
		"kimi-k2": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6},
	})
	price := registry.GetPrice("kimi-k2")
	if price == nil {
		t.Fatal("the registry has no kimi-k2")
	}
	usage := &converter.TokenUsage{
		PromptTokens:           100,
		CompletionTokens:       20,
		MoonshotSearchRequests: 1,
	}
	costs := CalculateTokenCosts(usage, price)
	if costs.MoonshotSearchCost != 0 {
		t.Errorf("the search cost = %v, want 0 (no price document)", costs.MoonshotSearchCost)
	}
}
