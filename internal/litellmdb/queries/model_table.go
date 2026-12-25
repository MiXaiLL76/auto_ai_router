package queries

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"strconv"
)

const QueryProxyModelTable = `SELECT model_id, model_name, litellm_params, model_info FROM public."LiteLLM_ProxyModelTable"`

// QueryProxyModelTableWithBlocked also reads the blocked flag that newer LiteLLM
// schemas add to the table. Databases from before that migration lack the column;
// the loader falls back to QueryProxyModelTable when this query fails with an
// undefined_column error.
const QueryProxyModelTableWithBlocked = `SELECT model_id, model_name, litellm_params, model_info, blocked FROM public."LiteLLM_ProxyModelTable"`

// QueryRouterSettings reads the router_settings row of LiteLLM_Config, where the
// proxy keeps model_group_alias and fallbacks.
const QueryRouterSettings = `SELECT param_value FROM public."LiteLLM_Config" WHERE param_name = 'router_settings'`

// https://github.com/BerriAI/litellm/blob/v1.80.13.rc.1/litellm/types/router.py

// CustomPricingLiteLLMParams содержит настройки стоимости для токенов, времени и медиафайлов
type CustomPricingLiteLLMParams struct {
	InputCostPerToken                 *float64 `json:"input_cost_per_token,omitempty"`
	OutputCostPerToken                *float64 `json:"output_cost_per_token,omitempty"`
	OutputCostPerTokenAbove32kTokens  *float64 `json:"output_cost_per_token_above_32k_tokens,omitempty"`
	OutputCostPerTokenAbove100kTokens *float64 `json:"output_cost_per_token_above_100k_tokens,omitempty"`
	OutputCostPerTokenAbove128kTokens *float64 `json:"output_cost_per_token_above_128k_tokens,omitempty"`
	OutputCostPerTokenAbove200kTokens *float64 `json:"output_cost_per_token_above_200k_tokens,omitempty"`
	OutputCostPerTokenAbove256kTokens *float64 `json:"output_cost_per_token_above_256k_tokens,omitempty"`
	OutputCostPerTokenAbove272kTokens *float64 `json:"output_cost_per_token_above_272k_tokens,omitempty"`
	OutputCostPerTokenAbove512kTokens *float64 `json:"output_cost_per_token_above_512k_tokens,omitempty"`

	InputCostPerSecond  *float64 `json:"input_cost_per_second,omitempty"`
	OutputCostPerSecond *float64 `json:"output_cost_per_second,omitempty"`

	// Гибкие настройки стоимости (Flex/Priority/Cache)
	CacheReadInputTokenCost                            *float64 `json:"cache_read_input_token_cost,omitempty"`
	CacheCreationInputTokenCost                        *float64 `json:"cache_creation_input_token_cost,omitempty"`
	CacheReadInputTokenCostAbove32kTokens              *float64 `json:"cache_read_input_token_cost_above_32k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove32kTokens          *float64 `json:"cache_creation_input_token_cost_above_32k_tokens,omitempty"`
	CacheReadInputTokenCostAbove100kTokens             *float64 `json:"cache_read_input_token_cost_above_100k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove100kTokens         *float64 `json:"cache_creation_input_token_cost_above_100k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove1hrAbove100kTokens *float64 `json:"cache_creation_input_token_cost_above_1hr_above_100k_tokens,omitempty"`
	CacheReadInputTokenCostAbove128kTokens             *float64 `json:"cache_read_input_token_cost_above_128k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove128kTokens         *float64 `json:"cache_creation_input_token_cost_above_128k_tokens,omitempty"`
	CacheReadInputTokenCostAbove200kTokens             *float64 `json:"cache_read_input_token_cost_above_200k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove200kTokens         *float64 `json:"cache_creation_input_token_cost_above_200k_tokens,omitempty"`
	CacheReadInputTokenCostAbove256kTokens             *float64 `json:"cache_read_input_token_cost_above_256k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove256kTokens         *float64 `json:"cache_creation_input_token_cost_above_256k_tokens,omitempty"`
	CacheReadInputTokenCostAbove512kTokens             *float64 `json:"cache_read_input_token_cost_above_512k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove512kTokens         *float64 `json:"cache_creation_input_token_cost_above_512k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove1hr                *float64 `json:"cache_creation_input_token_cost_above_1hr,omitempty"`
	CacheCreationInputTokenCostAbove1hrAbove200kTokens *float64 `json:"cache_creation_input_token_cost_above_1hr_above_200k_tokens,omitempty"`
	CacheReadInputTokenCostAbove272kTokens             *float64 `json:"cache_read_input_token_cost_above_272k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove272kTokens         *float64 `json:"cache_creation_input_token_cost_above_272k_tokens,omitempty"`
	CacheCreationInputTokenCost12h                     *float64 `json:"cache_creation_input_token_cost_12h,omitempty"`
	CacheCreationInputTokenCost12hAbove272kTokens      *float64 `json:"cache_creation_input_token_cost_12h_above_272k_tokens,omitempty"`
	CacheReadInputAudioTokenCost                       *float64 `json:"cache_read_input_audio_token_cost,omitempty"`

	// Alibaba/Qwen Explicit Cache Read has its own tariff, separate from
	// Implicit Cache Read (cache_read_input_token_cost). See ModelPrice.
	ExplicitCacheReadInputTokenCost          *float64 `json:"explicit_cache_read_input_token_cost,omitempty"`
	ExplicitCacheReadInputTokenCostAbove32k  *float64 `json:"explicit_cache_read_input_token_cost_above_32k_tokens,omitempty"`
	ExplicitCacheReadInputTokenCostAbove128k *float64 `json:"explicit_cache_read_input_token_cost_above_128k_tokens,omitempty"`
	ExplicitCacheReadInputTokenCostAbove256k *float64 `json:"explicit_cache_read_input_token_cost_above_256k_tokens,omitempty"`

	InputCostPerTokenAbove32kTokens  *float64 `json:"input_cost_per_token_above_32k_tokens,omitempty"`
	InputCostPerTokenAbove100kTokens *float64 `json:"input_cost_per_token_above_100k_tokens,omitempty"`
	InputCostPerTokenAbove128kTokens *float64 `json:"input_cost_per_token_above_128k_tokens,omitempty"`
	InputCostPerTokenAbove200kTokens *float64 `json:"input_cost_per_token_above_200k_tokens,omitempty"`
	InputCostPerTokenAbove256kTokens *float64 `json:"input_cost_per_token_above_256k_tokens,omitempty"`
	InputCostPerTokenAbove272kTokens *float64 `json:"input_cost_per_token_above_272k_tokens,omitempty"`
	InputCostPerTokenAbove512kTokens *float64 `json:"input_cost_per_token_above_512k_tokens,omitempty"`

	InputCostPerAudioToken                    *float64 `json:"input_cost_per_audio_token,omitempty"`
	InputCostPerAudioPerSecond                *float64 `json:"input_cost_per_audio_per_second,omitempty"`
	InputCostPerAudioPerSecondAbove128kTokens *float64 `json:"input_cost_per_audio_per_second_above_128k_tokens,omitempty"`
	OutputCostPerAudioToken                   *float64 `json:"output_cost_per_audio_token,omitempty"`
	OutputCostPerAudioPerSecond               *float64 `json:"output_cost_per_audio_per_second,omitempty"`

	InputCostPerVideoPerSecond                 *float64 `json:"input_cost_per_video_per_second,omitempty"`
	InputCostPerVideoPerSecondAbove128kTokens  *float64 `json:"input_cost_per_video_per_second_above_128k_tokens,omitempty"`
	InputCostPerVideoPerSecondAbove15sInterval *float64 `json:"input_cost_per_video_per_second_above_15s_interval,omitempty"`
	InputCostPerVideoPerSecondAbove8sInterval  *float64 `json:"input_cost_per_video_per_second_above_8s_interval,omitempty"`
	OutputCostPerVideoPerSecond                *float64 `json:"output_cost_per_video_per_second,omitempty"`
	// InputCostPerVideoToken is an AIR extension: input video tokens priced
	// apart from image tokens (Gemini Embedding 2).
	InputCostPerVideoToken *float64 `json:"input_cost_per_video_token,omitempty"`

	InputCostPerImage                *float64           `json:"input_cost_per_image,omitempty"`
	InputCostPerImageAbove128kTokens *float64           `json:"input_cost_per_image_above_128k_tokens,omitempty"`
	InputCostPerImageToken           *float64           `json:"input_cost_per_image_token,omitempty"`
	OutputCostPerImage               *float64           `json:"output_cost_per_image,omitempty"`
	OutputCostPerImageToken          *float64           `json:"output_cost_per_image_token,omitempty"`
	OutputCostPerReasoningToken      *float64           `json:"output_cost_per_reasoning_token,omitempty"`
	SearchContextCostPerQuery        map[string]float64 `json:"search_context_cost_per_query,omitempty"`
	WebSearchBillingUnit             *string            `json:"web_search_billing_unit,omitempty"`

	// Built-in server-side tools and billing modes (xAI). See ModelPrice.
	ToolCostPerCall           map[string]float64 `json:"tool_cost_per_call,omitempty"`
	XSearchCostPerPost        *float64           `json:"x_search_cost_per_post,omitempty"`
	XSearchCostPerProfile     *float64           `json:"x_search_cost_per_profile,omitempty"`
	ImageGenerationToolModel  *string            `json:"image_generation_tool_model,omitempty"`
	LongContextPricingMode    *string            `json:"long_context_pricing_mode,omitempty"`
	ReasoningTokensAccounting *string            `json:"reasoning_tokens_accounting,omitempty"`
}

// GenericLiteLLMParams
type GenericLiteLLMParams struct {
	// Встраивание родительских структур (предполагается, что они определены)
	CredentialLiteLLMParams
	CustomPricingLiteLLMParams

	CustomLLMProvider *string `json:"custom_llm_provider,omitempty"`
	CredentialName    *string `json:"credential_name,omitempty"`
	// LiteLLMCredentialName is the key LiteLLM actually stores in litellm_params
	// to bind a deployment to a LiteLLM_CredentialsTable row (types/router.py
	// LiteLLM_Params.litellm_credential_name). It is encrypted like the other
	// secrets. CredentialName is kept as a legacy spelling.
	LiteLLMCredentialName *string `json:"litellm_credential_name,omitempty"`
	TPM                   *int    `json:"tpm,omitempty"`
	RPM                   *int    `json:"rpm,omitempty"`

	// Per-deployment default request params. LiteLLM merges litellm_params under
	// the request kwargs, so a client-supplied value always wins. AIR applies
	// them to vLLM deployments only (see DefaultRequestParams).
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
	Temperature        *float64       `json:"temperature,omitempty"`
	TopP               *float64       `json:"top_p,omitempty"`
	TopK               *float64       `json:"top_k,omitempty"`
	MinP               *float64       `json:"min_p,omitempty"`
	PresencePenalty    *float64       `json:"presence_penalty,omitempty"`
	FrequencyPenalty   *float64       `json:"frequency_penalty,omitempty"`
	RepetitionPenalty  *float64       `json:"repetition_penalty,omitempty"`
	// Integer params keep their literal: a float64 round trip corrupts a seed above 2^53.
	MaxTokens *json.Number `json:"max_tokens,omitempty"`
	Seed      *json.Number `json:"seed,omitempty"`

	// The catalog's route fields LiteLLM has no column for, carried in litellm_params beside the rest (a
	// deployment's params ARE the route). `air_*`, as the credential's own additions are, so LiteLLM's UI shows
	// them as foreign keys it does not edit. Pointers keep "absent" (inherit) distinct from a stated 0/false.
	AirWeight *int `json:"air_weight,omitempty"`
	// AirPriority is the per-(model, credential) primary-selection priority group
	// override, the catalog equivalent of config.yaml's models[].priority. Pointer: a
	// stated 0 (the default group) must not read as "absent".
	AirPriority    *int    `json:"air_priority,omitempty"`
	AirServiceTier *string `json:"air_service_tier,omitempty"`
	// Budgets: DurationField, not *string, so a row that holds the bare number of seconds (the contract's
	// doc allows it) parses the same as the quoted string, and a shape that is neither one leaves the
	// field unset instead of failing the row (see DurationField's own doc).
	AirResponseHeaderTimeout *DurationField `json:"air_response_header_timeout,omitempty"`
	AirFirstTokenTimeout     *DurationField `json:"air_first_token_timeout,omitempty"`
	AirCommitDeadline        *DurationField `json:"air_commit_deadline,omitempty"`
	AirAttemptReserve        *DurationField `json:"air_attempt_reserve,omitempty"`
	AirDrainTimeout          *DurationField `json:"air_drain_timeout,omitempty"`
	AirAttemptTimeoutBan     *DurationField `json:"air_attempt_timeout_ban,omitempty"`
	// AirDrainOnAbort mirrors CredentialLiteLLMInfo's own air_drain_upstream_on_abort (the catalog's
	// CatalogCredentialModel carries it per model, like infra's own Model type does); absent means inherit
	// the credential's/server's setting, so this is a pointer too.
	AirDrainOnAbort *bool `json:"air_drain_upstream_on_abort,omitempty"`
	// Tri-state in the router (nil = auto-detect), so pointers.
	AirPassthroughResponses *bool `json:"air_passthrough_responses,omitempty"`
	AirPassthroughMessages  *bool `json:"air_passthrough_messages,omitempty"`
	AirWebSocketResponses   *bool `json:"air_websocket_responses,omitempty"`
	AirSupportsVision       *bool `json:"air_supports_vision,omitempty"`
	// Media capabilities of the (model, credential) pair: nil = not stated (the
	// credential is routed as before), false = excluded for requests that need
	// the capability. Same tri-state convention as AirSupportsVision.
	AirSupportsAudioInput  *bool             `json:"air_supports_audio_input,omitempty"`
	AirSupportsVideoClient *bool             `json:"air_supports_video_client,omitempty"`
	AirSupportsVideoServer *bool             `json:"air_supports_video_server,omitempty"`
	AirReasoningEffortMap  map[string]string `json:"air_reasoning_effort_map,omitempty"`
	AirMessagesReasoning   json.RawMessage   `json:"air_messages_reasoning,omitempty"`

	ModelInfo map[string]interface{} `json:"model_info,omitempty"`

	// InlineProvider is a deployment's own connection details, as LiteLLM nests them: `api_key` here is not a
	// string but an object of the same names the credential's values use
	// (`{"api_key": "…", "api_base": "https://…", "vertex_project": "…"}`), so the typed fields above do not decode
	// it. UnmarshalJSON collects it; it is set only when litellm_params.api_key is an object.
	InlineProvider map[string]string `json:"-"`
}

// UnmarshalJSON decodes litellm_params and reads `api_key` by its shape, because LiteLLM uses one field for two
// things:
//
//   - a string is the deployment's key, and belongs in APIKey like any other field;
//   - an object is the provider block LiteLLM nests for a deployment with no credential row
//     (`{"api_key": "…", "api_base": "…", "vertex_project": "…"}`), which the typed string field cannot hold. It is
//     kept in InlineProvider.
//
// The typed field cannot decode this itself: `api_key` arrives here as a shadowing field, and encoding/json drops a
// deeper field of the same name entirely, so the embedded APIKey would stay nil for a string too. Hence the explicit
// decode. Any other shape (a number, an array) is an error, as it was before this method existed.
func (p *GenericLiteLLMParams) UnmarshalJSON(data []byte) error {
	type plain GenericLiteLLMParams // no methods: the default decoding below
	var raw struct {
		plain
		APIKey json.RawMessage `json:"api_key"`
		// Decoded separately: one malformed optional route field must not fail the whole
		// deployment (and, through pgx's strict JSON decode, the entire query — one bad row
		// would drop every model). An unusable value leaves only that field unset.
		AirWeight              json.RawMessage `json:"air_weight"`
		AirPriority            json.RawMessage `json:"air_priority"`
		AirServiceTier         json.RawMessage `json:"air_service_tier"`
		AirSupportsVision      json.RawMessage `json:"air_supports_vision"`
		AirSupportsAudioInput  json.RawMessage `json:"air_supports_audio_input"`
		AirSupportsVideoClient json.RawMessage `json:"air_supports_video_client"`
		AirSupportsVideoServer json.RawMessage `json:"air_supports_video_server"`
		AirWebSocketResponses  json.RawMessage `json:"air_websocket_responses"`
		AirDrainOnAbort        json.RawMessage `json:"air_drain_upstream_on_abort"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	*p = GenericLiteLLMParams(raw.plain)
	p.AirWeight = lenientInt(raw.AirWeight)
	p.AirPriority = lenientInt(raw.AirPriority)
	p.AirSupportsVision = lenientBool(raw.AirSupportsVision)
	p.AirSupportsAudioInput = lenientBool(raw.AirSupportsAudioInput)
	p.AirSupportsVideoClient = lenientBool(raw.AirSupportsVideoClient)
	p.AirSupportsVideoServer = lenientBool(raw.AirSupportsVideoServer)
	p.AirWebSocketResponses = lenientBool(raw.AirWebSocketResponses)
	p.AirDrainOnAbort = lenientBool(raw.AirDrainOnAbort)
	p.AirServiceTier = lenientString(raw.AirServiceTier)

	trimmed := bytes.TrimSpace(raw.APIKey)
	switch {
	case len(trimmed) == 0 || string(trimmed) == "null":
		return nil
	case trimmed[0] == '{':
		inline := make(map[string]any, 8)
		if err := json.Unmarshal(trimmed, &inline); err != nil {
			return fmt.Errorf("litellm_params.api_key: %w", err)
		}
		p.InlineProvider = make(map[string]string, len(inline))
		for key, value := range inline {
			if s, ok := value.(string); ok {
				p.InlineProvider[key] = s
			}
		}
		return nil
	case trimmed[0] == '"':
		var key string
		if err := json.Unmarshal(trimmed, &key); err != nil {
			return fmt.Errorf("litellm_params.api_key: %w", err)
		}
		// No field of this name on GenericLiteLLMParams itself - the embedded one is the key; the shadowing above is
		// local to the decoding struct, and is what made the field arrive nil.
		p.APIKey = &key
		return nil
	default:
		return fmt.Errorf("litellm_params.api_key: want a string or an object, got %s", trimmed)
	}
}

// lenientInt decodes an optional route field into an *int, returning nil (unset) for an
// absent, null, or unusable value. The decision is made on the JSON number literal, not on
// its float64 rounding: `20.0` and `2e1` are the same stated tier as `20`, while
// `20.0000000000000001` or `9007199254740993.5` are not integers and must stay unset
// instead of rounding into one.
func lenientInt(raw json.RawMessage) *int {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return nil
	}
	// Reject quoted numeric strings up front: json.Number has an underlying string kind
	// and the decoder happily fills it from a JSON string, which would turn "0" / "500"
	// into real overrides while any other string type is ignored. A JSON number starts
	// with '-' or a digit.
	if trimmed[0] != '-' && (trimmed[0] < '0' || trimmed[0] > '9') {
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	var num json.Number
	if err := dec.Decode(&num); err != nil || dec.InputOffset() != int64(len(trimmed)) {
		return nil
	}
	var v int64
	if i, err := strconv.ParseInt(num.String(), 10, 64); err == nil {
		v = i
	} else {
		r, ok := new(big.Rat).SetString(num.String())
		if !ok || !r.IsInt() || !r.Num().IsInt64() {
			return nil
		}
		v = r.Num().Int64()
	}
	if v < math.MinInt32 || v > math.MaxInt32 {
		return nil
	}
	n := int(v)
	return &n
}

// lenientBool is lenientInt for tri-state booleans.
func lenientBool(raw json.RawMessage) *bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return nil
	}
	var b bool
	if err := json.Unmarshal(trimmed, &b); err != nil {
		return nil
	}
	return &b
}

// lenientString is lenientInt for optional strings.
func lenientString(raw json.RawMessage) *string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return nil
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err != nil {
		return nil
	}
	return &s
}

// EffectiveCredentialName returns the credential this deployment is bound to,
// preferring LiteLLM's litellm_credential_name over the legacy credential_name.
func (p *GenericLiteLLMParams) EffectiveCredentialName() string {
	if p == nil {
		return ""
	}
	if p.LiteLLMCredentialName != nil && *p.LiteLLMCredentialName != "" {
		return *p.LiteLLMCredentialName
	}
	if p.CredentialName != nil {
		return *p.CredentialName
	}
	return ""
}

// DefaultRequestParams returns the deployment's default request-body params as a
// JSON-ready map (only the keys that are set), or nil when there are none.
func (p *GenericLiteLLMParams) DefaultRequestParams() map[string]any {
	if p == nil {
		return nil
	}
	out := make(map[string]any)
	if len(p.ChatTemplateKwargs) > 0 {
		out["chat_template_kwargs"] = p.ChatTemplateKwargs
	}
	for key, val := range map[string]*float64{
		"temperature":        p.Temperature,
		"top_p":              p.TopP,
		"top_k":              p.TopK,
		"min_p":              p.MinP,
		"presence_penalty":   p.PresencePenalty,
		"frequency_penalty":  p.FrequencyPenalty,
		"repetition_penalty": p.RepetitionPenalty,
	} {
		if val != nil {
			out[key] = *val
		}
	}
	for key, val := range map[string]*json.Number{
		"max_tokens": p.MaxTokens,
		"seed":       p.Seed,
	} {
		if val != nil {
			out[key] = *val
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

type ModelTable struct {
	ModelID   *string                `json:"model_id,omitempty"`
	ModelName *string                `json:"model_name,omitempty"`
	LlmParams *GenericLiteLLMParams  `json:"litellm_params,omitempty"`
	ModelInfo map[string]interface{} `json:"model_info,omitempty"`
	// Blocked mirrors LiteLLM_ProxyModelTable.blocked; a blocked deployment must
	// not serve traffic. False when the column does not exist.
	Blocked bool `json:"blocked,omitempty"`
}

// Mode returns model_info.mode ("chat", "embedding", "rerank", ...) or "".
func (m ModelTable) Mode() string {
	mode, _ := m.ModelInfo["mode"].(string)
	return mode
}

// SupportsVision returns model_info.supports_vision, or nil when it is absent or
// not a boolean.
func (m ModelTable) SupportsVision() *bool {
	if v, ok := m.ModelInfo["supports_vision"].(bool); ok {
		return &v
	}
	return nil
}

// RouterSettings is the subset of LiteLLM_Config.router_settings AIR imports.
type RouterSettings struct {
	// ModelGroupAlias maps a client-facing name to the model group it resolves to.
	ModelGroupAlias map[string]string
	// Fallbacks maps a model group to the groups LiteLLM falls back to, in order.
	Fallbacks map[string][]string
}
