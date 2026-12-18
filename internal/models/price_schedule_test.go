package models

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The schedule format is infra's: UTC hours, optional weekdays (mon..sun),
// every hour of the week covered by exactly one window. Window override fields
// replace the base row's fields while the window applies.

func TestPriceAt_ScheduleWindowOverridesRates(t *testing.T) {
	raw := `{"deepseek/deepseek-v4-flash-0731":{
		"input_cost_per_token":7.5152e-07,
		"output_cost_per_token":2.25456e-06,
		"cache_read_input_token_cost":7.5152e-08,
		"pricing_schedule":[
			{"name":"peak","start_utc":"00:00","end_utc":"14:00","input_cost_per_token":4e-07,"output_cost_per_token":1.2e-06},
			{"name":"off-peak","start_utc":"14:00","end_utc":"24:00","input_cost_per_token":2e-07,"output_cost_per_token":6e-07,"cache_read_input_token_cost":2e-08}
		]
	}}`
	var prices map[string]*ModelPrice
	require.NoError(t, json.Unmarshal([]byte(raw), &prices))
	require.NoError(t, preparePricingSchedule(prices["deepseek/deepseek-v4-flash-0731"]))
	price := prices["deepseek/deepseek-v4-flash-0731"]

	at := func(hour int) time.Time {
		return time.Date(2026, 12, 18, hour, 30, 0, 0, time.UTC) // a Friday
	}
	// 00:00-14:00: peak overrides input/output; cache read stays the base rate.
	peak, window := price.PriceAt(at(5))
	assert.Equal(t, "peak", window)
	assert.Equal(t, 4e-07, peak.InputCostPerToken)
	assert.Equal(t, 1.2e-06, peak.OutputCostPerToken)
	assert.Equal(t, 7.5152e-08, peak.CacheReadInputTokenCost)
	// The base row itself is untouched.
	assert.Equal(t, 7.5152e-07, price.InputCostPerToken)
	// 14:00-24:00: off-peak overrides all three fields.
	offPeak, window := price.PriceAt(at(14))
	assert.Equal(t, "off-peak", window)
	assert.Equal(t, 2e-07, offPeak.InputCostPerToken)
	assert.Equal(t, 6e-07, offPeak.OutputCostPerToken)
	assert.Equal(t, 2e-08, offPeak.CacheReadInputTokenCost)
	// 13:59 is still peak, 23:59 still off-peak.
	_, window = price.PriceAt(time.Date(2026, 12, 18, 13, 59, 59, 0, time.UTC))
	assert.Equal(t, "peak", window)
	_, window = price.PriceAt(time.Date(2026, 12, 18, 23, 59, 59, 0, time.UTC))
	assert.Equal(t, "off-peak", window)
}

func TestPriceAt_WeekdayWindows(t *testing.T) {
	raw := `{"model":{
		"input_cost_per_token":1e-6,
		"pricing_schedule":[
			{"name":"weekday-day","start_utc":"00:00","end_utc":"12:00","days":["mon","tue","wed","thu","fri"]},
			{"name":"weekday-night","start_utc":"12:00","end_utc":"00:00","days":["mon","tue","wed","thu","fri"]},
			{"name":"weekend","start_utc":"00:00","end_utc":"24:00","days":["sat","sun"]}
		]
	}}`
	var prices map[string]*ModelPrice
	require.NoError(t, json.Unmarshal([]byte(raw), &prices))
	require.NoError(t, preparePricingSchedule(prices["model"]))
	price := prices["model"]

	// Friday 11:59 UTC -> weekday-day; Friday 12:00 -> weekday-night (the
	// window crossing midnight covers the rest of the weekday).
	_, window := price.PriceAt(time.Date(2026, 12, 18, 11, 59, 0, 0, time.UTC))
	assert.Equal(t, "weekday-day", window)
	_, window = price.PriceAt(time.Date(2026, 12, 18, 12, 0, 0, 0, time.UTC))
	assert.Equal(t, "weekday-night", window)
	// Saturday and Sunday (2026-12-19, 2026-12-20) are the single weekend window.
	_, window = price.PriceAt(time.Date(2026, 12, 19, 3, 0, 0, 0, time.UTC))
	assert.Equal(t, "weekend", window)
	_, window = price.PriceAt(time.Date(2026, 12, 20, 23, 0, 0, 0, time.UTC))
	assert.Equal(t, "weekend", window)
	// Monday 00:00 is weekday-day again.
	_, window = price.PriceAt(time.Date(2026, 12, 21, 0, 0, 0, 0, time.UTC))
	assert.Equal(t, "weekday-day", window)
}

func TestPriceAt_NoScheduleReturnsRow(t *testing.T) {
	price := &ModelPrice{InputCostPerToken: 1e-6}
	got, window := price.PriceAt(time.Now())
	assert.Same(t, price, got)
	assert.Empty(t, window)
	var nilPrice *ModelPrice
	got, window = nilPrice.PriceAt(time.Now())
	assert.Nil(t, got)
	assert.Empty(t, window)
}

func TestPreparePricingSchedule_Validation(t *testing.T) {
	tests := []struct {
		name    string
		sched   string
		wantErr string
	}{
		{
			name:  "wraps past midnight",
			sched: `[{"name":"a","start_utc":"22:00","end_utc":"06:00"},{"name":"b","start_utc":"06:00","end_utc":"22:00"}]`,
		},
		{
			name:  "end 00:00 means midnight",
			sched: `[{"name":"a","start_utc":"00:00","end_utc":"00:00"}]`,
		},
		{
			name:    "gap in coverage",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"12:00"}]`,
			wantErr: "is not covered",
		},
		{
			name:    "overlap",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"12:00"},{"name":"b","start_utc":"12:00","end_utc":"24:00"},{"name":"c","start_utc":"23:00","end_utc":"24:00"}]`,
			wantErr: "covered by both",
		},
		{
			name:    "duplicate window name",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"12:00"},{"name":"a","start_utc":"12:00","end_utc":"24:00"}]`,
			wantErr: "declared more than once",
		},
		{
			name:    "non-hour boundary",
			sched:   `[{"name":"a","start_utc":"00:30","end_utc":"24:00"}]`,
			wantErr: "full hour",
		},
		{
			name:    "bad hour",
			sched:   `[{"name":"a","start_utc":"25:00","end_utc":"24:00"}]`,
			wantErr: "out of 00..24",
		},
		{
			name:    "unknown weekday",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"24:00","days":["mon","funday"]}]`,
			wantErr: "only mon",
		},
		{
			name:    "weekday listed twice",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"24:00","days":["mon","mon"]}]`,
			wantErr: "listed twice",
		},
		{
			name:    "empty days list",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"24:00","days":[]}]`,
			wantErr: "non-empty list of weekdays",
		},
		{
			name:    "empty name",
			sched:   `[{"name":"","start_utc":"00:00","end_utc":"24:00"}]`,
			wantErr: "non-empty name",
		},
		{
			name:    "unknown override field",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"24:00","made_up_price":1}]`,
			wantErr: `unknown price field "made_up_price"`,
		},
		{
			name:    "nested schedule override is rejected",
			sched:   `[{"name":"a","start_utc":"00:00","end_utc":"24:00","pricing_schedule":[]}]`,
			wantErr: `unknown price field "pricing_schedule"`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := `{"m":{"input_cost_per_token":1e-6,"pricing_schedule":` + tt.sched + `}}`
			var prices map[string]*ModelPrice
			require.NoError(t, json.Unmarshal([]byte(raw), &prices))
			err := preparePricingSchedule(prices["m"])
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

func TestLoadModelPrices_InvalidScheduleIsDroppedNotFatal(t *testing.T) {
	// A broken schedule on one model must not reject the whole price file; the
	// model keeps its base rates and loses the schedule.
	filePath := writePolicyPrices(t, `{
		"m-broken": {"input_cost_per_token":1e-6, "pricing_schedule":[{"name":"a","start_utc":"00:00","end_utc":"12:00"}]},
		"m-ok": {"input_cost_per_token":2e-6}
	}`)
	registry := NewModelPriceRegistry()
	prices, err := LoadModelPrices(filePath)
	require.NoError(t, err)
	registry.Update(prices)

	broken := registry.GetPrice("m-broken")
	require.NotNil(t, broken)
	assert.Equal(t, 1e-6, broken.InputCostPerToken)
	assert.Empty(t, broken.PricingSchedule, "the invalid schedule is dropped")
	got, window := registry.GetPriceAt("m-broken", time.Now())
	assert.Same(t, broken, got)
	assert.Empty(t, window)
	assert.Equal(t, 2e-6, registry.GetPrice("m-ok").InputCostPerToken)
}

func TestModelPriceRegistry_GetPriceAtAndAnyAt(t *testing.T) {
	registry := NewModelPriceRegistry()
	registry.Update(map[string]*ModelPrice{
		"public/a": {
			InputCostPerToken: 1e-6,
			PricingSchedule: []PriceScheduleWindow{
				{Name: "day", StartUTC: "00:00", EndUTC: "12:00", Override: map[string]json.RawMessage{"input_cost_per_token": json.RawMessage("2e-6")}},
				{Name: "night", StartUTC: "12:00", EndUTC: "00:00", Override: map[string]json.RawMessage{"input_cost_per_token": json.RawMessage("3e-6")}},
			},
		},
	})

	day := time.Date(2026, 12, 18, 9, 0, 0, 0, time.UTC)
	night := time.Date(2026, 12, 18, 21, 0, 0, 0, time.UTC)

	got, window := registry.GetPriceAt("public/a", day)
	require.NotNil(t, got)
	assert.Equal(t, "day", window)
	assert.Equal(t, 2e-6, got.InputCostPerToken)

	got, window = registry.GetPriceAt("public/a", night)
	require.NotNil(t, got)
	assert.Equal(t, "night", window)
	assert.Equal(t, 3e-6, got.InputCostPerToken)

	matched, got, window := registry.GetPriceAnyAt(day, "PUBLIC/A")
	assert.Equal(t, "PUBLIC/A", matched)
	require.NotNil(t, got)
	assert.Equal(t, "day", window)
	assert.Equal(t, 2e-6, got.InputCostPerToken)

	_, got, window = registry.GetPriceAnyAt(day, "missing")
	assert.Nil(t, got)
	assert.Empty(t, window)
}

func TestScheduleWindowCanOverrideRateAndAnyModelRuleField(t *testing.T) {
	// infra's default/client_a schedules override `rate` alongside rates, so a
	// window override must accept every ModelPrice field, not only the rate
	// fields modelPriceJSONFields marks as price fields.
	raw := `{"m":{
		"input_cost_per_token":1e-6,"rate":1.3,
		"pricing_schedule":[
			{"name":"a","start_utc":"00:00","end_utc":"12:00","rate":1.5},
			{"name":"b","start_utc":"12:00","end_utc":"00:00","rate":1.1}
		]
	}}`
	var prices map[string]*ModelPrice
	require.NoError(t, json.Unmarshal([]byte(raw), &prices))
	require.NoError(t, preparePricingSchedule(prices["m"]))
	price := prices["m"]
	day, window := price.PriceAt(time.Date(2026, 12, 18, 6, 0, 0, 0, time.UTC))
	assert.Equal(t, "a", window)
	assert.Equal(t, 1.5, day.Rate)
	assert.Equal(t, 1e-6, day.InputCostPerToken)
	night, _ := price.PriceAt(time.Date(2026, 12, 18, 18, 0, 0, 0, time.UTC))
	assert.Equal(t, 1.1, night.Rate)
	assert.Equal(t, 1.3, price.Rate, "the base row keeps its own rate")
}

// The $overrides mechanism (per-org/team/key price patches) is an upstream
// feature; a schedule window must resolve first and personal overrides then
// patch the effective row (schedule base + override), not the other way round.
func TestScheduleWithBillingPricesOverrides(t *testing.T) {
	registry := NewModelPriceRegistry()
	doc := writePolicyPrices(t, `{
		"m": {
			"input_cost_per_token": 1e-6,
			"output_cost_per_token": 2e-6,
			"pricing_schedule": [
				{"name": "day", "start_utc": "00:00", "end_utc": "12:00", "input_cost_per_token": 3e-6},
				{"name": "night", "start_utc": "12:00", "end_utc": "00:00", "input_cost_per_token": 4e-6}
			]
		},
		"$overrides": {"organizations": {"org-1": {"m": {"output_cost_per_token": 9e-6}}}}
	}`)
	_, err := registry.LoadPriceDocument(doc)
	require.NoError(t, err)

	day := time.Date(2026, 12, 18, 6, 0, 0, 0, time.UTC)
	night := time.Date(2026, 12, 18, 18, 0, 0, 0, time.UTC)

	prices := registry.BillingPrices("org-1", "", "")
	_, gotDay, window := prices.LookupAt(day, "m")
	require.NotNil(t, gotDay)
	assert.Equal(t, "day", window)
	assert.Equal(t, 3e-6, gotDay.InputCostPerToken, "schedule window applies")
	assert.Equal(t, 9e-6, gotDay.OutputCostPerToken, "org override applies on top")

	_, gotNight, window := prices.LookupAt(night, "m")
	require.NotNil(t, gotNight)
	assert.Equal(t, "night", window)
	assert.Equal(t, 4e-6, gotNight.InputCostPerToken)
	assert.Equal(t, 9e-6, gotNight.OutputCostPerToken)

	// Another org has no override: schedule rates only.
	other := registry.BillingPrices("org-2", "", "")
	_, gotOther, _ := other.LookupAt(day, "m")
	require.NotNil(t, gotOther)
	assert.Equal(t, 3e-6, gotOther.InputCostPerToken)
	assert.Equal(t, 2e-6, gotOther.OutputCostPerToken)

	// ApplyAt (the organization tariff path): schedule then override.
	base := registry.GetPrice("m")
	applied, window := prices.ApplyAt(day, "m", base)
	require.NotNil(t, applied)
	assert.Equal(t, "day", window)
	assert.Equal(t, 3e-6, applied.InputCostPerToken)
	assert.Equal(t, 9e-6, applied.OutputCostPerToken)
}
