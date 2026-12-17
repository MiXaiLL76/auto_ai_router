// Package queries holds the SQL queries used against the LiteLLM database.
package queries

const QueryCredentialsTable = `SELECT credential_id, credential_name, credential_values, credential_info FROM public."LiteLLM_CredentialsTable"` //nolint:gosec // G101: false positive — SQL statement text, not a credential

// CredentialLiteLLMParams содержит параметры аутентификации для различных провайдеров
type CredentialLiteLLMParams struct {
	APIKey  *string `json:"api_key,omitempty"`
	APIBase *string `json:"api_base,omitempty"`

	// VERTEX AI
	VertexProject     *string `json:"vertex_project,omitempty"`
	VertexLocation    *string `json:"vertex_location,omitempty"`
	VertexCredentials *string `json:"vertex_credentials,omitempty"`

	// Custom
	Model                 *string `json:"model,omitempty"`
	CustomLLMProviderName *string `json:"custom_llm_provider,omitempty"`
}

type CredentialLiteLLMInfo struct {
	CustomLLMProvider  *string  `json:"custom_llm_provider,omitempty"`
	AirScopes          []string `json:"air_scopes,omitempty"`
	AirDeniedScopes    []string `json:"air_denied_scopes,omitempty"`
	AirForbiddenScopes []string `json:"air_forbidden_scopes,omitempty"`
	AirReasoningOnly   bool     `json:"air_reasoning_only,omitempty"`

	// The catalog's own credential fields (the account-service `CatalogCredential`), which LiteLLM has no column
	// for. Spelled `air_*` like the scopes above so LiteLLM's UI shows them as foreign keys it will not edit.
	// They are pointers so "absent" (inherit the router's default) stays distinct from a stated zero/false.
	AirAuthType         *string `json:"air_auth_type,omitempty"`
	AirRoutingID        *string `json:"air_routing_id,omitempty"`
	AirPriority         *int    `json:"air_priority,omitempty"`
	AirFallbackPriority *int    `json:"air_fallback_priority,omitempty"`
	AirWeight           *int    `json:"air_weight,omitempty"`
	AirIsFallback       *bool   `json:"air_is_fallback,omitempty"`
	AirRPM              *int    `json:"air_rpm,omitempty"`
	AirTPM              *int    `json:"air_tpm,omitempty"`
	// AirGroup is the catalog account's group (CatalogGroup.id) and AirGroupPolicy the shared timeout rule projected
	// from account-service. They travel in credential_info because a group is an account-level entity LiteLLM has no
	// row for.
	AirGroup       *string         `json:"air_group,omitempty"`
	AirGroupPolicy *AirGroupPolicy `json:"air_group_policy,omitempty"`
	// AirGroups/AirGroupPolicies carry every group the account belongs to; AirGroup/AirGroupPolicy keep the
	// first group for older builds.
	AirGroups         []string                  `json:"air_groups,omitempty"`
	AirGroupPolicies  map[string]AirGroupPolicy `json:"air_group_policies,omitempty"`
	AirSystemOne      *bool                     `json:"air_system_one,omitempty"`
	AirDeepseekTools  *bool                     `json:"air_deepseek_tools,omitempty"`
	AirMoonshotTools  *bool                     `json:"air_moonshot_tools,omitempty"`
	AirGoogleProto    *bool                     `json:"air_google_proto,omitempty"`
	AirOpenAIProto    *bool                     `json:"air_openai_proto,omitempty"`
	AirProbeMaxTokens *int                      `json:"air_probe_max_tokens,omitempty"`
	// AirCredentialsFile is a Vertex service account's path, as config.yaml's `credentials_file` states it (the
	// router reads the file, it does not hold the JSON). LiteLLM's `vertex_credentials` is the JSON inline; a
	// catalog that keeps the key in a mounted file uses this instead, so a Vertex route is identical to infra's.
	AirCredentialsFile *string `json:"air_credentials_file,omitempty"`
	// Budgets: DurationField, not *string - see its own doc (queries.DurationField). A row that holds the
	// bare number of seconds parses the same as the quoted string, and any other shape leaves the field
	// unset rather than failing the row.
	AirResponseHeader    *DurationField    `json:"air_response_header_timeout,omitempty"`
	AirFirstTokenTimeout *DurationField    `json:"air_first_token_timeout,omitempty"`
	AirCommitDeadline    *DurationField    `json:"air_commit_deadline,omitempty"`
	AirAttemptReserve    *DurationField    `json:"air_attempt_reserve,omitempty"`
	AirDrainTimeout      *DurationField    `json:"air_drain_timeout,omitempty"`
	AirAttemptTimeoutBan *DurationField    `json:"air_attempt_timeout_ban,omitempty"`
	AirDrainOnAbort      *bool             `json:"air_drain_upstream_on_abort,omitempty"`
	AirRequestHeaders    map[string]string `json:"air_request_headers,omitempty"`
	// AirProxyURL is the credential's egress exit, a router-level field with no LiteLLM column. It lives here, on
	// the credential, not on a deployment's params: one credential serves many models through the same exit.
	AirProxyURL *string `json:"air_proxy_url,omitempty"`
	// The catalog's metadata, so the panel's view survives the move: why a row is out of rotation, the person's
	// own switch, and its position in the router's list.
	AirActive         *bool   `json:"air_active,omitempty"`
	AirDisabledReason *string `json:"air_disabled_reason,omitempty"`
	AirDisabledUntil  *string `json:"air_disabled_until,omitempty"`
	AirNote           *string `json:"air_note,omitempty"`
	AirPosition       *int    `json:"air_position,omitempty"`
}

// AirGroupPolicy is the `air_group_policy` object account-service writes into credential_info. Budgets use
// DurationField so a quoted duration or a bare seconds number both parse, as on the credential itself.
type AirGroupPolicy struct {
	FirstTokenTimeout     *DurationField `json:"first_token_timeout,omitempty"`
	ResponseHeaderTimeout *DurationField `json:"response_header_timeout,omitempty"`
	AttemptTimeoutBan     *DurationField `json:"attempt_timeout_ban,omitempty"`
	BanScope              string         `json:"ban_scope,omitempty"`
}

type CredentialTable struct {
	CredentialID     *string                  `json:"credential_id,omitempty"`
	CredentialName   *string                  `json:"credential_name,omitempty"`
	CredentialParams *CredentialLiteLLMParams `json:"credential_values,omitempty"`
	CredentialInfo   *CredentialLiteLLMInfo   `json:"credential_info,omitempty"`
}
