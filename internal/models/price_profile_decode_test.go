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
	prices, sha256hex, err := DecodeStrictPriceProfile(data)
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
			_, _, err := DecodeStrictPriceProfile([]byte(tt.data))
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.want)
		})
	}
}
