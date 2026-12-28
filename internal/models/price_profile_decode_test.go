package models

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A strict price profile / organization tariff row need not repeat
// litellm_provider: the strict decoder must infer it from the key the same
// way the lenient price-file loader (normalizeModelPrices) does, or
// provider-specific billing rules silently stop firing for those rows.
//
// Regression: big_bank's DB price profile row for gemini-3.1-pro-preview
// omitted litellm_provider, so a >200k prompt was billed at the base rate
// ($0.5227716) instead of Gemini's full-session 200k long-context rate
// ($1.0427872).
func TestDecodeStrictPriceProfile_InfersProviderForGemini200kTier(t *testing.T) {
	data := []byte(`{"gemini-3.1-pro-preview":{
		"input_cost_per_token":2.6e-6,
		"input_cost_per_token_above_200k_tokens":5.2e-6,
		"output_cost_per_token":1.56e-5,
		"output_cost_per_token_above_200k_tokens":2.34e-5,
		"cache_read_input_token_cost":2.6e-7,
		"cache_read_input_token_cost_above_200k_tokens":5.2e-7
	}}`)
	prices, _, err := DecodeStrictPriceProfile(data, "price profile")
	require.NoError(t, err)
	price := prices["gemini-3.1-pro-preview"]
	require.NotNil(t, price)
	assert.Equal(t, "gemini", price.LiteLLMProvider)

	costs := CalculateTokenCosts(&converter.TokenUsage{
		PromptTokens:     200527,
		CompletionTokens: 2,
	}, price)
	// 200527 * $5.2e-6 + 2 * $2.34e-5 = $1.0427872
	assert.InDelta(t, 1.0427872, costs.TotalCost, 1e-9)
}

func TestDecodeStrictPriceProfile_ProviderInference(t *testing.T) {
	data := []byte(`{
		"google/gemini-3.5-flash":{"input_cost_per_token":1},
		"z-ai/glm-5.3-flash":{"input_cost_per_token":1,"litellm_provider":"openrouter"},
		"custom-model":{"input_cost_per_token":1}
	}`)
	prices, _, err := DecodeStrictPriceProfile(data, "price profile")
	require.NoError(t, err)
	assert.Equal(t, "google", prices["google/gemini-3.5-flash"].LiteLLMProvider,
		"a provider-prefixed key infers its provider when the row omits it")
	assert.Equal(t, "openrouter", prices["z-ai/glm-5.3-flash"].LiteLLMProvider,
		"an explicit litellm_provider always wins")
	assert.Equal(t, "", prices["custom-model"].LiteLLMProvider,
		"an unambiguous prefix is required; no guess otherwise")
}

// A price profile row may price the router's own Moonshot tools explicitly;
// the strict decoder must accept those tool keys (the same ones the default
// registry's tool price document injects into Moonshot model rows).
func TestDecodeStrictPriceProfile_AcceptsMoonshotToolPrices(t *testing.T) {
	data := []byte(`{"kimi-k3.1-pro":{"input_cost_per_token":1,"tool_cost_per_call":{
		"moonshot_search":0.013,"moonshot_search_pro":0.013,"moonshot_fetch":0.013
	}}}`)
	prices, _, err := DecodeStrictPriceProfile(data, "price profile")
	require.NoError(t, err)
	price := prices["kimi-k3.1-pro"]
	require.NotNil(t, price)
	assert.Equal(t, 0.013, price.ToolCostPerCall[ToolMoonshotSearch])
	assert.Equal(t, 0.013, price.ToolCostPerCall[ToolMoonshotSearchPro])
	assert.Equal(t, 0.013, price.ToolCostPerCall[ToolMoonshotFetch])

	// The alias-conflict check applies to these keys too.
	_, _, err = DecodeStrictPriceProfile([]byte(`{"kimi-k3":{"input_cost_per_token":1,"tool_cost_per_call":{"moonshot_search":0.01,"moonshot_search":0.02}}}`), "price profile")
	require.Error(t, err, "duplicate JSON keys are still rejected")
}

func TestDecodeStrictPriceProfile_Valid(t *testing.T) {
	data := []byte(`{"openai/gpt-5.2":{"input_cost_per_token":0.00000125,"output_cost_per_token":0.00001}}`)
	prices, sha256hex, err := DecodeStrictPriceProfile(data, "organization tariff")
	require.NoError(t, err)
	require.Contains(t, prices, "openai/gpt-5.2")
	assert.InDelta(t, 0.00000125, prices["openai/gpt-5.2"].InputCostPerToken, 1e-12)

	sum := sha256.Sum256(data)
	assert.Equal(t, hex.EncodeToString(sum[:]), sha256hex)
}

func TestDecodeStrictPriceProfile_RejectsSameWayAsOrganizationTariff(t *testing.T) {
	tests := []struct {
		name string
		data string
		want string
	}{
		{"duplicate key", `{"public/a":{"input_cost_per_token":0},"public/a":{"output_cost_per_token":0}}`, "duplicate JSON key"},
		{"unknown field", `{"public/a":{"unexpected":1}}`, "unknown price field"},
		{"null row", `{"public/a":null}`, "null price row"},
		{"empty row", `{"public/a":{}}`, "empty price row"},
		{"trailing data", `{"public/a":{"input_cost_per_token":0}}{}`, "trailing data"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := DecodeStrictPriceProfile([]byte(tt.data), "organization tariff")
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.want)
		})
	}
}

// TestDecodeStrictPriceProfile_ErrorsUseTheCallersLabel: the decoder is
// shared between org-tariff files and air_price_profile database rows, so
// its errors must name whichever one the caller says it is, not hardcode
// one source into a decoder that now serves two.
func TestDecodeStrictPriceProfile_ErrorsUseTheCallersLabel(t *testing.T) {
	tests := []struct {
		name string
		data string
		want string
	}{
		{"unknown field", `{"public/a":{"unexpected":1}}`, `price profile "public/a": unknown price field "unexpected"`},
		{"null row", `{"public/a":null}`, `price profile "public/a": null price row`},
		{"trailing data", `{"public/a":{"input_cost_per_token":0}}{}`, "price profile JSON contains trailing data"},
		{
			"dangling image_generation_tool_model",
			`{"public/a":{"input_cost_per_token":0,"image_generation_tool_model":"public/b"}}`,
			`price profile "public/a": image_generation_tool_model "public/b" has no price row in this profile`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := DecodeStrictPriceProfile([]byte(tt.data), "price profile")
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.want)
			assert.NotContains(t, err.Error(), "organization tariff",
				"a database price-profile row's error must not claim to be an organization tariff file")
		})
	}
}

// A Qodo-flagged regression: a row carrying only pricing_schedule (no other
// price field) used to pass the "no recognized price field" check, because
// pricing_schedule was counted as if it were itself a price, the way rate
// and litellm_provider deliberately are not.
func TestDecodeStrictPriceProfile_ScheduleOnlyRowIsRejected(t *testing.T) {
	data := []byte(`{"public/a":{"pricing_schedule":[
		{"name":"all-day","start_utc":"00:00","end_utc":"00:00","input_cost_per_token":1}
	]}}`)
	_, _, err := DecodeStrictPriceProfile(data, "price profile")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "no recognized price field")
}

// A Qodo-flagged regression: decodeStrictPriceRow never called
// preparePricingSchedule, so an org-tariff/DB-profile row with an invalid
// schedule (a gap, an overlap, or a malformed override) reached PriceAt
// through its unprepared, best-effort fallback instead of being rejected at
// publish/sync time the way the registry's own strict decode otherwise
// promises.
func TestDecodeStrictPriceProfile_InvalidScheduleIsRejectedNotSilentlyAccepted(t *testing.T) {
	tests := []struct {
		name string
		data string
		want string
	}{
		{
			"gap in coverage",
			`{"public/a":{"input_cost_per_token":1,"pricing_schedule":[
				{"name":"day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":1}
			]}}`,
			"is not covered",
		},
		{
			"overlap",
			`{"public/a":{"input_cost_per_token":1,"pricing_schedule":[
				{"name":"day","start_utc":"00:00","end_utc":"00:00","input_cost_per_token":1},
				{"name":"also-day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":2}
			]}}`,
			"covered by both",
		},
		{
			"window override targets an unknown field",
			`{"public/a":{"input_cost_per_token":1,"pricing_schedule":[
				{"name":"all-day","start_utc":"00:00","end_utc":"00:00","made_up_field":1}
			]}}`,
			`pricing_schedule window "all-day"`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := DecodeStrictPriceProfile([]byte(tt.data), "price profile")
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.want)
		})
	}
}

// A valid, fully-covered schedule still decodes and prepares cleanly (the
// companion positive case to the rejection tests above).
func TestDecodeStrictPriceProfile_ValidScheduleIsAccepted(t *testing.T) {
	data := []byte(`{"public/a":{"input_cost_per_token":1,"pricing_schedule":[
		{"name":"day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":1},
		{"name":"night","start_utc":"18:00","end_utc":"06:00","input_cost_per_token":0.5}
	]}}`)
	prices, _, err := DecodeStrictPriceProfile(data, "price profile")
	require.NoError(t, err)
	resolved, window := prices["public/a"].PriceAt(time.Date(2026, 1, 5, 20, 0, 0, 0, time.UTC)) // a Monday, 20:00 UTC -> night
	assert.Equal(t, "night", window)
	assert.InDelta(t, 0.5, resolved.InputCostPerToken, 1e-12)
}

// A Qodo-flagged High finding: resolveScheduleWindow checked override field
// names and JSON types but not the semantic rules a strict row is held to -
// a window could carry a negative tool charge or an unsupported tool key
// and still reach billing.
func TestDecodeStrictPriceProfile_WindowOverrideCannotBypassSemanticValidation(t *testing.T) {
	tests := []struct {
		name string
		data string
		want string
	}{
		{
			"negative tool charge",
			`{"public/a":{"input_cost_per_token":1,"tool_cost_per_call":{"fetch":0.01},"pricing_schedule":[
				{"name":"all-day","start_utc":"00:00","end_utc":"00:00","tool_cost_per_call":{"fetch":-0.01}}
			]}}`,
			`pricing_schedule window "all-day"`,
		},
		{
			"unsupported tool key",
			`{"public/a":{"input_cost_per_token":1,"pricing_schedule":[
				{"name":"all-day","start_utc":"00:00","end_utc":"00:00","tool_cost_per_call":{"made_up_tool":0.01}}
			]}}`,
			`pricing_schedule window "all-day"`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := DecodeStrictPriceProfile([]byte(tt.data), "price profile")
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.want)
		})
	}
}

// A Qodo-flagged High finding: a schedule window's own override can change
// image_generation_tool_model, but only the base row's reference was ever
// checked against the profile - a window naming a bad reference reached
// billing unrejected.
func TestDecodeStrictPriceProfile_WindowImageToolReferenceIsValidated(t *testing.T) {
	data := []byte(`{
		"public/a":{"input_cost_per_token":1,"image_generation_tool_model":"public/b","pricing_schedule":[
			{"name":"all-day","start_utc":"00:00","end_utc":"00:00","image_generation_tool_model":"public/does-not-exist"}
		]},
		"public/b":{"input_cost_per_token":1}
	}`)
	_, _, err := DecodeStrictPriceProfile(data, "price profile")
	require.Error(t, err)
	assert.Contains(t, err.Error(), `pricing_schedule window "all-day"`)
	assert.Contains(t, err.Error(), `image_generation_tool_model "public/does-not-exist" has no price row`)
}

// A Qodo-flagged High finding: when an unprepared row's ad-hoc PriceAt
// fallback cannot resolve a window (a malformed override that only this
// best-effort path - not the strict decoder - encounters), it must bill the
// undiscounted base row without naming a window whose rates were never
// actually applied. Built by hand, bypassing the decoder, since the decoder
// itself now rejects this row before it could ever reach PriceAt unprepared.
func TestPriceAt_UnresolvableWindowReportsNoWindow(t *testing.T) {
	price := &ModelPrice{
		InputCostPerToken: 1,
		PricingSchedule: []PriceScheduleWindow{{
			Name:     "all-day",
			StartUTC: "00:00",
			EndUTC:   "00:00",
			Override: map[string]json.RawMessage{"made_up_field": json.RawMessage("1")},
		}},
	}
	resolved, window := price.PriceAt(time.Date(2026, 1, 5, 12, 0, 0, 0, time.UTC))
	assert.Equal(t, "", window, "a window whose rates could not be resolved must not be reported as having applied")
	assert.Same(t, price, resolved, "billing falls back to the undiscounted base row")
}
