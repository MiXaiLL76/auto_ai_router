package modeltable

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func sha256Hex(data string) string {
	sum := sha256.Sum256([]byte(data))
	return hex.EncodeToString(sum[:])
}

func versionedRow(payload string) json.RawMessage {
	data, _ := json.Marshal(queries.AirVersionedPayload{SHA256: sha256Hex(payload), Payload: payload})
	return data
}

func TestBuildAirConfig_EmptyInput(t *testing.T) {
	result := buildAirConfig(nil)
	assert.Empty(t, result.PriceProfiles)
	assert.Empty(t, result.ModelCatalog)
	assert.Empty(t, result.OrgPolicies)
	assert.Empty(t, result.CatalogVersion)
	assert.Empty(t, result.Errors)
}

func TestBuildAirConfig_PriceProfileVersionAndPointer(t *testing.T) {
	payload := `{"openai/gpt-5.2":{"input_cost_per_token":0.00000125}}`
	rows := []queries.AirConfigRow{
		{ParamName: "air_price_profile:default:v1", ParamValue: versionedRow(payload)},
		{ParamName: "air_price_profile:default", ParamValue: json.RawMessage(`{"current_version":"v1"}`)},
	}

	result := buildAirConfig(rows)
	require.Empty(t, result.Errors)
	require.Contains(t, result.PriceProfiles, "default")
	profile := result.PriceProfiles["default"]
	assert.Equal(t, "v1", profile.CurrentVersion)
	require.Contains(t, profile.Versions, "v1")
	version := profile.Versions["v1"]
	assert.Equal(t, sha256Hex(payload), version.SHA256)
	require.Contains(t, version.Prices, "openai/gpt-5.2")
	assert.InDelta(t, 0.00000125, version.Prices["openai/gpt-5.2"].InputCostPerToken, 1e-12)
}

func TestBuildAirConfig_SHA256Mismatch(t *testing.T) {
	payload := `{"openai/gpt-5.2":{"input_cost_per_token":0.00000125}}`
	bad, _ := json.Marshal(queries.AirVersionedPayload{SHA256: "deadbeef", Payload: payload})
	rows := []queries.AirConfigRow{
		{ParamName: "air_price_profile:default:v1", ParamValue: bad},
	}

	result := buildAirConfig(rows)
	assert.Empty(t, result.PriceProfiles["default"].Versions)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "sha256 mismatch")
}

func TestBuildAirConfig_InvalidPayloadRejectedByStrictDecoder(t *testing.T) {
	// Duplicate JSON key: the same rule loadStrictOrganizationPriceProfile enforces.
	payload := `{"public/a":{"input_cost_per_token":0},"public/a":{"output_cost_per_token":0}}`
	rows := []queries.AirConfigRow{
		{ParamName: "air_price_profile:default:v1", ParamValue: versionedRow(payload)},
	}

	result := buildAirConfig(rows)
	assert.Empty(t, result.PriceProfiles["default"].Versions)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "duplicate JSON key")
}

func TestBuildAirConfig_BrokenRowJSONIsSkippedNotFatal(t *testing.T) {
	goodPayload := `{"openai/gpt-5.2":{"input_cost_per_token":0.00000125}}`
	rows := []queries.AirConfigRow{
		{ParamName: "air_price_profile:default:v1", ParamValue: versionedRow(goodPayload)},
		{ParamName: "air_price_profile:default:v2", ParamValue: json.RawMessage(`{not json`)},
	}

	result := buildAirConfig(rows)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "air_price_profile:default:v2")
	require.Contains(t, result.PriceProfiles["default"].Versions, "v1")
	assert.NotContains(t, result.PriceProfiles["default"].Versions, "v2")
}

func TestBuildAirConfig_ModelCatalog(t *testing.T) {
	payload := `{"model_alias":{"gpt-4":"openai/gpt-4"},"accepted_model_alias":{"gpt4":"gpt-4"},"client_model_ids":["gpt-4"],"org_mappings":{"org-1":{"public/a":"openai/gpt-4"}}}`
	rows := []queries.AirConfigRow{
		{ParamName: "air_model_catalog:v1", ParamValue: versionedRow(payload)},
		{ParamName: "air_model_catalog", ParamValue: json.RawMessage(`{"current_version":"v1"}`)},
	}

	result := buildAirConfig(rows)
	require.Empty(t, result.Errors)
	assert.Equal(t, "v1", result.CatalogVersion)
	require.Contains(t, result.ModelCatalog, "v1")
	catalog := result.ModelCatalog["v1"]
	assert.Equal(t, "openai/gpt-4", catalog.ModelAlias["gpt-4"])
	assert.Equal(t, []string{"gpt-4"}, catalog.ClientModelIDs)
	assert.Equal(t, "openai/gpt-4", catalog.OrgMappings["org-1"]["public/a"])
}

func TestBuildAirConfig_OrgPolicyAndRollout(t *testing.T) {
	rows := []queries.AirConfigRow{
		{ParamName: "air_org_policy:org-1", ParamValue: json.RawMessage(`{"price_profile_id":"default","model_allowlist":["public/a"],"model_mappings":{"public/a":"openai/gpt-4"}}`)},
		{ParamName: "air_rollout", ParamValue: json.RawMessage(`{"prices":{"mode":"shadow"},"catalog":{"mode":"off"}}`)},
	}

	result := buildAirConfig(rows)
	require.Empty(t, result.Errors)
	require.Contains(t, result.OrgPolicies, "org-1")
	policy := result.OrgPolicies["org-1"]
	assert.Equal(t, "default", policy.PriceProfileID)
	assert.Equal(t, []string{"public/a"}, policy.ModelAllowlist)
	assert.Equal(t, "openai/gpt-4", policy.ModelMappings["public/a"])
	assert.Equal(t, "shadow", result.Rollout.Prices.Mode)
	assert.Equal(t, "off", result.Rollout.Catalog.Mode)
}

func TestBuildAirConfig_UnrecognizedRowIsReportedNotFatal(t *testing.T) {
	rows := []queries.AirConfigRow{
		{ParamName: "air_something_unknown", ParamValue: json.RawMessage(`{}`)},
		{ParamName: "air_rollout", ParamValue: json.RawMessage(`{"prices":{"mode":"off"},"catalog":{"mode":"off"}}`)},
	}

	result := buildAirConfig(rows)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "air_something_unknown")
	assert.Equal(t, "off", result.Rollout.Prices.Mode)
}
