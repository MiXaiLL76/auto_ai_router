package queries

import "encoding/json"

// QueryAirConfig reads every row this router owns in LiteLLM_Config: the
// air_* prefix (price profiles, the model catalog, per-organization
// policies, and the prices/catalog rollout switch). LiteLLM's own rows
// (router_settings, general_settings, ...) never match this filter, so this
// query is independent of whatever else writes to the table.
const QueryAirConfig = `SELECT param_name, param_value FROM public."LiteLLM_Config" WHERE param_name LIKE 'air\_%'`

// AirConfigRow is one row of LiteLLM_Config whose param_name starts with "air_".
type AirConfigRow struct {
	ParamName  string
	ParamValue json.RawMessage
}

// AirVersionedPayload is the shape of a versioned air_price_profile:<id>:<v>
// or air_model_catalog:<v> row: the exact payload bytes (as a JSON string,
// so round-tripping through JSONB cannot reformat them) plus their SHA-256,
// so a reader can tell whether the payload still matches the digest taken
// when the version was written.
type AirVersionedPayload struct {
	SHA256  string `json:"sha256"`
	Payload string `json:"payload"`
}

// AirPointer is the shape of an air_price_profile:<id> or air_model_catalog
// pointer row: which version is current.
type AirPointer struct {
	CurrentVersion string `json:"current_version"`
}

// AirOrgPolicy is the shape of an air_org_policy:<org_id> row.
type AirOrgPolicy struct {
	PriceProfileID            string            `json:"price_profile_id"`
	ModelAllowlist            []string          `json:"model_allowlist"`
	ModelMappings             map[string]string `json:"model_mappings"`
	ResponseCostMode          string            `json:"response_cost_mode"`
	ReturnResponseCostInBody  bool              `json:"return_response_cost_in_body"`
	DisableAutoCacheControl   bool              `json:"disable_auto_cache_control"`
	DisableForceStreamForTTFT bool              `json:"disable_force_stream_for_ttft"`
}

// AirRolloutMode is one component (prices or catalog) of the air_rollout row.
type AirRolloutMode struct {
	Mode        string `json:"mode"`
	DBPercentBP int    `json:"db_percent_bp,omitempty"`
}

// AirRollout is the shape of the air_rollout row: the rollout stage for
// prices and for the model catalog, set independently.
type AirRollout struct {
	Prices  AirRolloutMode `json:"prices"`
	Catalog AirRolloutMode `json:"catalog"`
}

// AirModelCatalogPayload is the decoded content of an air_model_catalog:<v>
// row's payload string.
type AirModelCatalogPayload struct {
	ModelAlias         map[string]string            `json:"model_alias"`
	AcceptedModelAlias map[string]string            `json:"accepted_model_alias"`
	ClientModelIDs     []string                     `json:"client_model_ids"`
	OrgMappings        map[string]map[string]string `json:"org_mappings"`
}
