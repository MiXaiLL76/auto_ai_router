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

// AirOrgPolicy is the shape of an air_org_policy:<org_id> row: every field
// of config.OrganizationPolicyConfig that infra's client.ts organization_policies
// entries actually set today, except ModelPricesLink (superseded by
// PriceProfileID plus the price itself living in air_price_profile).
type AirOrgPolicy struct {
	PriceProfileID string   `json:"price_profile_id"`
	ModelAllowlist []string `json:"model_allowlist"`
	// AllowlistSet mirrors config.OrganizationPolicyConfig.AllowlistSet: whether
	// model_allowlist was set at all, independently of whether the list itself
	// is empty. Without it, an explicit "deny every model" (model_allowlist: [])
	// would be indistinguishable from "no restriction" (the key absent).
	AllowlistSet              bool              `json:"allowlist_set"`
	ModelMappings             map[string]string `json:"model_mappings"`
	CredentialDenylist        []string          `json:"credential_denylist"`
	ResponseCostMode          string            `json:"response_cost_mode"`
	ReturnResponseCostInBody  bool              `json:"response_cost_in_body"`
	DisableAutoCacheControl   bool              `json:"disable_auto_cache_control"`
	DisableForceStreamForTTFT bool              `json:"disable_force_stream_for_ttft"`
	// VATIncluded marks every request this organization is billed for as
	// including VAT, independently of PriceProfileID: the organization's own
	// tax treatment has nothing to do with whether it has custom pricing.
	VATIncluded bool `json:"vat_included"`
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
// row's payload string: model_alias, accepted_model_alias and
// client_model_ids, the catalog-wide fields infra's client.ts sets today.
// Per-organization model_mappings is not duplicated here: it already lives
// in the owning organization's air_org_policy row.
type AirModelCatalogPayload struct {
	ModelAlias         map[string]string `json:"model_alias"`
	AcceptedModelAlias map[string]string `json:"accepted_model_alias"`
	ClientModelIDs     []string          `json:"client_model_ids"`
}
