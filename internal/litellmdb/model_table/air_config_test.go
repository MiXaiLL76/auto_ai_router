package modeltable

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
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

// TestBuildAirConfig_PriceErrorNamesADatabaseRowNotATariffFile: the strict
// price decoder is shared with org-tariff files (models.DecodeStrictPriceProfile),
// so its errors must say "price profile" for an air_price_profile row, not
// "organization tariff" -- an operator reading AirConfigRows.Errors while
// diagnosing a sync failure must not be pointed at the wrong kind of source.
func TestBuildAirConfig_PriceErrorNamesADatabaseRowNotATariffFile(t *testing.T) {
	payload := `{"openai/gpt-5.2":{"bogus_field":1}}`
	rows := []queries.AirConfigRow{
		{ParamName: "air_price_profile:default:v1", ParamValue: versionedRow(payload)},
	}

	result := buildAirConfig(rows)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], `price profile "openai/gpt-5.2": unknown price field "bogus_field"`)
	assert.NotContains(t, result.Errors[0].Error(), "organization tariff")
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
	payload := `{"model_alias":{"gpt-4":"openai/gpt-4"},"accepted_model_alias":{"gpt4":"gpt-4"},"client_model_ids":["gpt-4"]}`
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
	assert.Equal(t, sha256Hex(payload), catalog.SHA256, "the verified digest of the payload must be kept, not just checked and discarded")
}

func TestBuildAirConfig_OrgPolicyAndRollout(t *testing.T) {
	rows := []queries.AirConfigRow{
		{ParamName: "air_org_policy:org-1", ParamValue: json.RawMessage(`{"price_profile_id":"default","model_allowlist":["public/a"],"allowlist_set":true,"model_mappings":{"public/a":"openai/gpt-4"},"credential_denylist":["cred-a"],"vat_included":true}`)},
		{ParamName: "air_rollout", ParamValue: json.RawMessage(`{"prices":{"mode":"shadow"},"catalog":{"mode":"off"}}`)},
	}

	result := buildAirConfig(rows)
	require.Empty(t, result.Errors)
	require.Contains(t, result.OrgPolicies, "org-1")
	policy := result.OrgPolicies["org-1"]
	assert.Equal(t, "default", policy.PriceProfileID)
	assert.Equal(t, []string{"public/a"}, policy.ModelAllowlist)
	assert.True(t, policy.AllowlistSet)
	assert.Equal(t, "openai/gpt-4", policy.ModelMappings["public/a"])
	assert.Equal(t, []string{"cred-a"}, policy.CredentialDenylist)
	assert.True(t, policy.VATIncluded)
	assert.Equal(t, "shadow", result.Rollout.Prices.Mode)
	assert.Equal(t, "off", result.Rollout.Catalog.Mode)
}

func TestBuildAirConfig_OrgPolicyResponseCostInBodyAndAllowlistSetFalse(t *testing.T) {
	// A policy that only opts into response_cost_in_body (no model_allowlist
	// key at all) must keep AllowlistSet false: "no model_allowlist" and
	// "model_allowlist: []" are different things (see wbOrg's client.ts policy).
	rows := []queries.AirConfigRow{
		{ParamName: "air_org_policy:org-1", ParamValue: json.RawMessage(`{"response_cost_in_body":true,"vat_included":true}`)},
	}

	result := buildAirConfig(rows)
	require.Empty(t, result.Errors)
	require.Contains(t, result.OrgPolicies, "org-1")
	policy := result.OrgPolicies["org-1"]
	assert.True(t, policy.ReturnResponseCostInBody)
	assert.False(t, policy.AllowlistSet)
	assert.Empty(t, policy.ModelAllowlist)
	assert.True(t, policy.VATIncluded, "vat_included must apply even with no price_profile_id at all")
}

func TestBuildAirConfig_OrgPolicyRejectsUnknownField(t *testing.T) {
	rows := []queries.AirConfigRow{
		{ParamName: "air_org_policy:org-1", ParamValue: json.RawMessage(`{"return_response_cost_in_body":true}`)},
	}

	result := buildAirConfig(rows)
	assert.NotContains(t, result.OrgPolicies, "org-1")
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "return_response_cost_in_body")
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

// TestBuildAirConfig_ModelCatalogRequiresClientModelIDs: a catalog payload
// that omits client_model_ids (or sets it to null) must be rejected, not
// applied. ApplyDBModelCatalog is wholesale and a nil boundary reads as "not
// configured", which would lift config.yaml's deny-all client_model_ids
// boundary and expose every backend model id. In the DB catalog the field is
// always set, so an omitted one is a writer bug, rejected like a bad sha256.
func TestBuildAirConfig_ModelCatalogRequiresClientModelIDs(t *testing.T) {
	cases := map[string]string{
		"omitted": `{"model_alias":{"gpt-4":"openai/gpt-4"},"accepted_model_alias":{}}`,
		"null":    `{"model_alias":{"gpt-4":"openai/gpt-4"},"accepted_model_alias":{},"client_model_ids":null}`,
	}
	for name, payload := range cases {
		t.Run(name, func(t *testing.T) {
			rows := []queries.AirConfigRow{
				{ParamName: "air_model_catalog:v1", ParamValue: versionedRow(payload)},
				{ParamName: "air_model_catalog", ParamValue: json.RawMessage(`{"current_version":"v1"}`)},
			}
			result := buildAirConfig(rows)
			assert.Empty(t, result.ModelCatalog, "a payload without client_model_ids must not be usable")
			assert.Empty(t, result.CatalogVersion, "the pointer must not resolve to a rejected version")
			joined := fmt.Sprint(result.Errors)
			assert.ErrorContains(t, errors.New(joined), "client_model_ids")
		})
	}
}

// TestBuildAirConfig_ModelCatalogClientModelIDsOnlyIsEnough: only
// client_model_ids is mandatory. A payload without the two alias maps is a
// valid catalog (no aliases) and must decode, and an explicit empty list is
// a valid deny-all boundary -- not "not configured".
func TestBuildAirConfig_ModelCatalogClientModelIDsOnlyIsEnough(t *testing.T) {
	for name, payload := range map[string]string{
		"aliases omitted, ids present": `{"client_model_ids":["gpt-4"]}`,
		"empty list is deny-all":       `{"client_model_ids":[]}`,
	} {
		t.Run(name, func(t *testing.T) {
			rows := []queries.AirConfigRow{
				{ParamName: "air_model_catalog:v1", ParamValue: versionedRow(payload)},
				{ParamName: "air_model_catalog", ParamValue: json.RawMessage(`{"current_version":"v1"}`)},
			}
			result := buildAirConfig(rows)
			require.Empty(t, result.Errors)
			assert.Equal(t, "v1", result.CatalogVersion)
			require.Contains(t, result.ModelCatalog, "v1")
			assert.NotNil(t, result.ModelCatalog["v1"].ClientModelIDs, "a decoded catalog must carry a client_model_ids slice, non-nil even when empty")
		})
	}
}

func TestBuildAirConfig_ModelCatalogRejectsUnknownField(t *testing.T) {
	payload := `{"model_alias":{"gpt-4":"openai/gpt-4"},"unexpected_field":true}`
	rows := []queries.AirConfigRow{
		{ParamName: "air_model_catalog:v1", ParamValue: versionedRow(payload)},
	}

	result := buildAirConfig(rows)
	assert.Empty(t, result.ModelCatalog)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "unexpected_field")
}

func TestBuildAirConfig_RolloutPartialDecodeDoesNotLeakIntoResult(t *testing.T) {
	// "prices" would decode fine on its own; "catalog.mode" is the wrong
	// type, so the whole row fails. encoding/json still sets fields as it
	// parses, so decoding straight into a shared struct would leave
	// Prices.Mode = "shadow" behind despite the row being reported as
	// skipped.
	rows := []queries.AirConfigRow{
		{ParamName: "air_rollout", ParamValue: json.RawMessage(`{"prices":{"mode":"shadow"},"catalog":{"mode":123}}`)},
	}

	result := buildAirConfig(rows)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "air_rollout")
	assert.Equal(t, queries.AirRollout{}, result.Rollout, "a row that failed partway through decoding must not leave partial fields behind")
	assert.True(t, result.RolloutInvalid, "callers must be able to tell a bad row apart from no rollout configured")
}

func TestBuildAirConfig_ValidRolloutIsNotFlaggedInvalid(t *testing.T) {
	rows := []queries.AirConfigRow{
		{ParamName: "air_rollout", ParamValue: json.RawMessage(`{"prices":{"mode":"shadow"},"catalog":{"mode":"off"}}`)},
	}

	result := buildAirConfig(rows)
	require.Empty(t, result.Errors)
	assert.False(t, result.RolloutInvalid)
	assert.Equal(t, "shadow", result.Rollout.Prices.Mode)
}

func TestBuildAirConfig_NoRolloutRowIsNotFlaggedInvalid(t *testing.T) {
	result := buildAirConfig(nil)
	assert.False(t, result.RolloutInvalid, "a deployment that never configured air_rollout is not an invalid-row condition")
	assert.Equal(t, queries.AirRollout{}, result.Rollout)
}

func TestBuildAirConfig_DanglingPriceProfilePointerIsReported(t *testing.T) {
	rows := []queries.AirConfigRow{
		{ParamName: "air_price_profile:default", ParamValue: json.RawMessage(`{"current_version":"v404"}`)},
	}

	result := buildAirConfig(rows)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "v404")
	profile, ok := result.PriceProfiles["default"]
	require.True(t, ok, "a pointer-only profile is still recorded, just with no current version")
	assert.Empty(t, profile.CurrentVersion)
	assert.NotNil(t, profile.Versions)
	assert.Empty(t, profile.Versions)
}

func TestBuildAirConfig_DanglingModelCatalogPointerIsReported(t *testing.T) {
	rows := []queries.AirConfigRow{
		{ParamName: "air_model_catalog", ParamValue: json.RawMessage(`{"current_version":"v404"}`)},
	}

	result := buildAirConfig(rows)
	require.Len(t, result.Errors, 1)
	assert.ErrorContains(t, result.Errors[0], "v404")
	assert.Empty(t, result.CatalogVersion)
}

func TestBuildAirConfig_PriceProfilePointerToRejectedVersionIsNotCurrent(t *testing.T) {
	payload := `{"openai/gpt-5.2":{"input_cost_per_token":0.00000125}}`
	bad, _ := json.Marshal(queries.AirVersionedPayload{SHA256: "deadbeef", Payload: payload})
	rows := []queries.AirConfigRow{
		{ParamName: "air_price_profile:default:v1", ParamValue: bad},
		{ParamName: "air_price_profile:default", ParamValue: json.RawMessage(`{"current_version":"v1"}`)},
	}

	result := buildAirConfig(rows)
	// Two errors: the rejected version row, and the pointer that now names
	// a version nothing decoded successfully.
	require.Len(t, result.Errors, 2)
	assert.Empty(t, result.PriceProfiles["default"].CurrentVersion)
}
