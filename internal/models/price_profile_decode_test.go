package models

import (
	"crypto/sha256"
	"encoding/hex"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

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
