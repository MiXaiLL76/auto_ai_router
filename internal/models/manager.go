// Package models manages the router's model catalog, aliases, pricing and routing metadata.
package models

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	lru "github.com/hashicorp/golang-lru/v2"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/utils"
)

var (
	errProxyHealthModelMetadataUnavailable = errors.New("proxy health model metadata unavailable")
	errProxyCredentialChanged              = errors.New("proxy credential changed during refresh")
)

// ModelPrice contains pricing information for a single model
type ModelPrice struct {
	// sourceRow is the folded, provider-qualified key from the price document.
	sourceRow string

	// Regular tokens (input/output)
	InputCostPerToken  float64 `json:"input_cost_per_token"`
	OutputCostPerToken float64 `json:"output_cost_per_token"`

	// Tiered pricing: tokens above 200k threshold billed at a different rate
	InputCostPerTokenAbove200k  float64 `json:"input_cost_per_token_above_200k_tokens,omitempty"`
	OutputCostPerTokenAbove200k float64 `json:"output_cost_per_token_above_200k_tokens,omitempty"`
	InputCostPerTokenAbove272k  float64 `json:"input_cost_per_token_above_272k_tokens,omitempty"`
	OutputCostPerTokenAbove272k float64 `json:"output_cost_per_token_above_272k_tokens,omitempty"`

	// Full-session tiered pricing (Alibaba Cloud style): once the prompt
	// exceeds the threshold, the entire request is billed at that tier's
	// rate rather than only the tokens beyond it. Same semantics as the
	// 272k tier above, generalised to more brackets.
	InputCostPerTokenAbove32k           float64 `json:"input_cost_per_token_above_32k_tokens,omitempty"`
	OutputCostPerTokenAbove32k          float64 `json:"output_cost_per_token_above_32k_tokens,omitempty"`
	CacheReadInputTokenCostAbove32k     float64 `json:"cache_read_input_token_cost_above_32k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove32k float64 `json:"cache_creation_input_token_cost_above_32k_tokens,omitempty"`

	// 100k tier (Claude Haiku 5.5): once the prompt exceeds 100,000 tokens the
	// whole request moves to a second rate card. Unlike the other full-session
	// tiers it prices 1-hour cache writes separately from 5-minute ones.
	InputCostPerTokenAbove100k                   float64 `json:"input_cost_per_token_above_100k_tokens,omitempty"`
	OutputCostPerTokenAbove100k                  float64 `json:"output_cost_per_token_above_100k_tokens,omitempty"`
	CacheReadInputTokenCostAbove100k             float64 `json:"cache_read_input_token_cost_above_100k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove100k         float64 `json:"cache_creation_input_token_cost_above_100k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove1hrAbove100k float64 `json:"cache_creation_input_token_cost_above_1hr_above_100k_tokens,omitempty"`

	InputCostPerTokenAbove128k           float64 `json:"input_cost_per_token_above_128k_tokens,omitempty"`
	OutputCostPerTokenAbove128k          float64 `json:"output_cost_per_token_above_128k_tokens,omitempty"`
	CacheReadInputTokenCostAbove128k     float64 `json:"cache_read_input_token_cost_above_128k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove128k float64 `json:"cache_creation_input_token_cost_above_128k_tokens,omitempty"`

	InputCostPerTokenAbove256k           float64 `json:"input_cost_per_token_above_256k_tokens,omitempty"`
	OutputCostPerTokenAbove256k          float64 `json:"output_cost_per_token_above_256k_tokens,omitempty"`
	CacheReadInputTokenCostAbove256k     float64 `json:"cache_read_input_token_cost_above_256k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove256k float64 `json:"cache_creation_input_token_cost_above_256k_tokens,omitempty"`

	InputCostPerTokenAbove512k           float64 `json:"input_cost_per_token_above_512k_tokens,omitempty"`
	OutputCostPerTokenAbove512k          float64 `json:"output_cost_per_token_above_512k_tokens,omitempty"`
	CacheReadInputTokenCostAbove512k     float64 `json:"cache_read_input_token_cost_above_512k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove512k float64 `json:"cache_creation_input_token_cost_above_512k_tokens,omitempty"`

	// Audio tokens (can be more specific than regular tokens)
	InputCostPerAudioToken  float64 `json:"input_cost_per_audio_token,omitempty"`
	OutputCostPerAudioToken float64 `json:"output_cost_per_audio_token,omitempty"`

	// Image tokens (can be more specific than regular tokens)
	InputCostPerImageToken  float64 `json:"input_cost_per_image_token,omitempty"`
	OutputCostPerImageToken float64 `json:"output_cost_per_image_token,omitempty"`

	// Input video tokens. Falls back to the image rate, then the regular input
	// rate, which is how video was billed while it shared the image counter.
	InputCostPerVideoToken float64 `json:"input_cost_per_video_token,omitempty"`

	// Reasoning tokens (deep thinking models)
	OutputCostPerReasoningToken float64 `json:"output_cost_per_reasoning_token,omitempty"`

	// ReasoningTokensAdditive selects which reasoning-token counting semantics
	// this model's upstream uses. Default (false) is "included": ReasoningTokens
	// is already part of CompletionTokens, as OpenAI o-series and GLM report it
	// (CalculateTokenCosts subtracts it back out before pricing the regular
	// output tokens, then prices it again at the reasoning rate). true is
	// "additive": the upstream reports ReasoningTokens on top of CompletionTokens
	// (observed on Grok), so it must not be subtracted from CompletionTokens when
	// deriving regular output tokens, or those tokens would be priced as neither
	// output nor reasoning. Defaults to false so existing models are unaffected.
	ReasoningTokensAdditive bool `json:"reasoning_tokens_additive,omitempty"`

	// ReasoningTokensAccounting set to ReasoningTokensAccountingAuto decides
	// the semantics above per response instead, from the provider's own
	// total_tokens (see converter.TokenUsage.ReasoningAccounting): one price
	// row is shared by every credential serving the model, and xAI reports
	// reasoning on top of completion_tokens while aggregators such as Requesty
	// fold it in, so a fixed flag would misbill one of the two routes.
	// Responses that do not settle it fall back to ReasoningTokensAdditive.
	ReasoningTokensAccounting string `json:"reasoning_tokens_accounting,omitempty"`

	// LongContextPricingMode opts the model into a long-context billing rule
	// beyond the provider defaults. LongContextFullRequest200kInclusive bills
	// the whole request (input, cached input, output and reasoning) at the
	// *_above_200k_tokens rates once the prompt reaches 200k tokens — at
	// exactly 200,000 too — as xAI does. Empty keeps the default 200k handling.
	LongContextPricingMode string `json:"long_context_pricing_mode,omitempty"`

	// Cached/Prediction tokens
	OutputCostPerCachedToken                     float64 `json:"output_cost_per_cached_token,omitempty"`
	InputCostPerCachedToken                      float64 `json:"input_cost_per_cached_token,omitempty"`
	CacheReadInputTokenCost                      float64 `json:"cache_read_input_token_cost,omitempty"`
	CacheReadInputTokensFree                     bool    `json:"cache_read_input_tokens_free,omitempty"`
	CacheCreationInputTokenCost                  float64 `json:"cache_creation_input_token_cost,omitempty"`
	CacheReadInputTokenCostAbove200k             float64 `json:"cache_read_input_token_cost_above_200k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove200k         float64 `json:"cache_creation_input_token_cost_above_200k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove1hr          float64 `json:"cache_creation_input_token_cost_above_1hr,omitempty"`
	CacheCreationInputTokenCostAbove1hrAbove200k float64 `json:"cache_creation_input_token_cost_above_1hr_above_200k_tokens,omitempty"`
	CacheReadInputTokenCostAbove272k             float64 `json:"cache_read_input_token_cost_above_272k_tokens,omitempty"`
	CacheCreationInputTokenCostAbove272k         float64 `json:"cache_creation_input_token_cost_above_272k_tokens,omitempty"`
	// 12-hour cache-retention writes (OpenAI's prompt_cache_retention:"12h")
	// are a separate tier from the 30m/1h writes and priced apart; the
	// _above_272k rate is the same tier once the prompt crosses the
	// long-context threshold. A request may carry both a 30m and a 12h write at
	// once, so the tiers bill independently rather than one rate by top TTL.
	CacheCreationInputTokenCost12h          float64 `json:"cache_creation_input_token_cost_12h,omitempty"`
	CacheCreationInputTokenCost12hAbove272k float64 `json:"cache_creation_input_token_cost_12h_above_272k_tokens,omitempty"`
	// Explicit Cache (Alibaba/Qwen) read tokens are billed at their own rate,
	// separate from Implicit Cache Read (cache_read_input_token_cost). A request
	// runs in explicit cache mode when usage.prompt_tokens_details.cache_type ==
	// "ephemeral"; per-model support for explicit vs implicit cache is independent
	// — a model may price one and not the other. Each tier field is filled only
	// for the tiers the model actually offers: with no tier field configured the
	// base rate applies; with no base rate the request falls back to implicit
	// cache read pricing (never to free).
	ExplicitCacheReadInputTokenCost          float64 `json:"explicit_cache_read_input_token_cost,omitempty"`
	ExplicitCacheReadInputTokenCostAbove32k  float64 `json:"explicit_cache_read_input_token_cost_above_32k_tokens,omitempty"`
	ExplicitCacheReadInputTokenCostAbove128k float64 `json:"explicit_cache_read_input_token_cost_above_128k_tokens,omitempty"`
	ExplicitCacheReadInputTokenCostAbove256k float64 `json:"explicit_cache_read_input_token_cost_above_256k_tokens,omitempty"`
	CacheReadInputAudioTokenCost             float64 `json:"cache_read_input_audio_token_cost,omitempty"`
	OutputCostPerPredictionToken             float64 `json:"output_cost_per_prediction_token,omitempty"`

	// Vision/Images cost per image (not per token)
	OutputCostPerImage float64 `json:"output_cost_per_image,omitempty"`

	// Per-image pricing refinements for /v1/images/generations and /v1/images/edits.
	// OutputCostPerImageTiers prices each delivered image by the first tier
	// matching the operation, request parameters and image size;
	// OutputCostPerImage remains the price when no tier matches.
	OutputCostPerImageTiers ImagePriceTiers `json:"output_cost_per_image_tiers,omitempty"`
	// ImageRequestDefaults are the values assumed for request parameters the
	// client omitted (e.g. the provider's default resolution or quality).
	ImageRequestDefaults        ImageRequestParams `json:"image_request_defaults,omitempty"`
	InputCostPerImage           float64            `json:"input_cost_per_image,omitempty"`
	InputImagesFreePerRequest   int                `json:"input_images_free_per_request,omitempty"`
	OutputCostPerVideoPerSecond float64            `json:"output_cost_per_video_per_second,omitempty"`

	// Built-in web search tool pricing. Values are per query/call, keyed by
	// search_context_size_low|medium|high in LiteLLM's price format.
	SearchContextCostPerQuery map[string]float64 `json:"search_context_cost_per_query,omitempty"`
	WebSearchBillingUnit      string             `json:"web_search_billing_unit,omitempty"`
	LiteLLMProvider           string             `json:"litellm_provider,omitempty"`

	// Other built-in server-side tools (xAI), billed per unit on top of tokens.
	// ToolCostPerCall maps a tool to its price per successful call; keys are
	// code_execution, attachment_search and collections_search, with the
	// aliases code_interpreter, document_search and file_search accepted for
	// them (a tool is priced once even when both names are present).
	ToolCostPerCall map[string]float64 `json:"tool_cost_per_call,omitempty"`
	// X Search is billed per fetched item rather than per call: every post
	// (parent and quoted posts included) and every user profile it returned.
	XSearchCostPerPost    float64 `json:"x_search_cost_per_post,omitempty"`
	XSearchCostPerProfile float64 `json:"x_search_cost_per_profile,omitempty"`
	// ImageGenerationToolModel names the price row (from the same price source)
	// that prices images produced by a built-in image_generation tool, e.g.
	// grok-imagine-image-2.0. Without it such images are not billed.
	ImageGenerationToolModel string `json:"image_generation_tool_model,omitempty"`

	// Rate is a per-model markup/discount multiplier some price profiles carry
	// (e.g. a provider markup applied upstream of these prices). It is parsed
	// and preserved so strict tariff JSON decoding does not reject it, but it
	// is not yet applied anywhere in cost calculation.
	Rate float64 `json:"rate,omitempty"`

	// PricingSchedule holds the time-of-day windows of a price list row: UTC
	// hours (and optional weekdays) and the price fields that differ while
	// each window is in effect. The infra price lists write it, and the router
	// resolves the window at request time (PriceAt) instead of relying on
	// pre-rendered files.
	PricingSchedule []PriceScheduleWindow `json:"pricing_schedule,omitempty"`

	// scheduleWindows caches the effective row of each pricing_schedule window,
	// prepared when the price is loaded (preparePricingSchedule).
	scheduleWindows map[string]*ModelPrice
	// scheduleSlots is the window name of each of the week's 168 UTC hours
	// (monday 00:00 first), when the schedule was prepared.
	scheduleSlots []string
}

// ModelPriceRegistry stores and manages cached model prices
type ModelPriceRegistry struct {
	defaultProfiles  *PriceProfileStore
	defaultRollout   *RolloutStore
	defaultProfileID string
	overrides        priceOverrides
	mu               sync.RWMutex
	prices           map[string]*ModelPrice // key: normalized model name
	lastUpdate       time.Time
	// moonshotToolPrices are the router's own Moonshot tool prices, from the
	// tool price document. They are the price of the provider's search API
	// calls, apart from the model's tokens, and they do not belong to any
	// one model's row -- every Moonshot model is billed the same for them.
	moonshotToolPrices *ToolPricesProvider
}

// NewModelPriceRegistry creates a new price registry
func NewModelPriceRegistry() *ModelPriceRegistry {
	return &ModelPriceRegistry{
		prices: make(map[string]*ModelPrice),
	}
}

// BindDefaultProfile selects a versioned default tariff. Only requests outside
// the database rollout use the legacy registry.
func (r *ModelPriceRegistry) BindDefaultProfile(store *PriceProfileStore, rollout *RolloutStore, id string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.defaultProfiles, r.defaultProfileID = store, id
	r.defaultRollout = rollout
}

// snapshotLocked keeps prices and their audit identity on the same generation.
// Replace retains the last valid version on malformed or missing pointers.
func (r *ModelPriceRegistry) snapshotLocked(key string) BillingPrices {
	if r.defaultProfiles != nil {
		stage := r.defaultRollout.Prices()
		switch stage.Mode {
		case RolloutOff, RolloutShadow, RolloutCanary, RolloutFull:
			if !stage.UseDB(key) {
				return BillingPrices{prices: r.prices}
			}
		default:
			// A cold start without a valid rollout must not silently enable file rates.
			return BillingPrices{}
		}
		if v, ok := r.defaultProfiles.Profile(r.defaultProfileID); ok && len(v.Prices) > 0 {
			return BillingPrices{prices: v.Prices, ProfileID: r.defaultProfileID, Version: v.Version, SHA256: v.SHA256}
		}
		// Missing on cold start: the billing guard must reject unpriced requests.
		return BillingPrices{}
	}
	return BillingPrices{prices: r.prices}
}

// GetPrice returns the price for a model, or nil if not found. Tries the
// raw (case/whitespace-folded, unsplit) key before the normalized
// (provider-prefix-stripped) one, matching GetPriceAny's two-pass priority
// so the two functions never disagree about which entry a given name
// resolves to.
func (r *ModelPriceRegistry) GetPrice(modelName string) *ModelPrice {
	_, price := r.GetPriceAny(modelName)
	return price
}

// GetPriceAny looks up prices for multiple candidate model names under a
// single read lock, returning the first match in the given priority order.
// This avoids a concurrent Update() straddling two map generations, which
// can happen when callers issue separate GetPrice calls per candidate.
//
// Each candidate is tried in full — raw lowercase key first (no prefix
// stripping, so an explicit entry like "google/gemini-3-flash-preview-
// highlimits" is found before any normalised fallback), then the
// NormalizeModelName (provider-prefix-stripped) key — before moving on to
// the next candidate. This preserves the caller's priority order (e.g.
// publicModelID > modelID > realModelID) exactly: a higher-priority
// candidate's normalised match always wins over a lower-priority candidate's
// raw match. Trying every candidate's raw key before any candidate's
// normalised key would let a coincidental raw hit on a low-priority
// candidate (realModelID, the literal provider model name, is especially
// likely to double as a raw price-file key) shadow the correct match on a
// higher-priority one.
func (r *ModelPriceRegistry) GetPriceAny(modelNames ...string) (string, *ModelPrice) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	snapshot := r.snapshotLocked("")
	return snapshot.Lookup(modelNames...)
}

// Update safely updates the registry with new prices
func (r *ModelPriceRegistry) Update(prices map[string]*ModelPrice) { r.update(prices, nil) }
func (r *ModelPriceRegistry) update(prices map[string]*ModelPrice, overrides priceOverrides) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.overrides = overrides
	r.prices = make(map[string]*ModelPrice)
	for k, v := range prices {
		// The router's own tool prices ride along on the model's row, so
		// the ordinary cost calculation prices them like any other tool
		// charge.
		v = r.applyMoonshotToolPrices(k, v)
		v = prepareLoadedPrice(k, v)
		r.prices[k] = v
		// Store raw lowercase key so that provider-prefixed model names
		// (e.g. "openrouter/gpt-5-mini") can be matched in GetPriceAny's
		// first pass before normalisation strips the prefix.
		raw := strings.ToLower(strings.TrimSpace(k))
		r.prices[raw] = v
	}
	r.lastUpdate = utils.NowUTC()
}

// SetMoonshotToolPrices sets the router's own Moonshot tool prices, from the
// tool price document.
//
// They are stored apart from the model rows on purpose: the price of a
// search call is the provider's, not the model's, and every Moonshot model
// is billed the same for it. A nil document leaves the tools free.
func (r *ModelPriceRegistry) SetMoonshotToolPrices(prices *ToolPricesProvider) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if prices == nil {
		r.moonshotToolPrices = nil
		return
	}
	r.moonshotToolPrices = prices
}

// MoonshotToolPrices returns the router's own Moonshot tool prices, and
// whether they are known at all.
func (r *ModelPriceRegistry) MoonshotToolPrices() (*ToolPricesProvider, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.moonshotToolPrices == nil {
		return nil, false
	}
	prices := *r.moonshotToolPrices
	return &prices, true
}

// applyMoonshotToolPrices copies the registry's Moonshot tool prices into
// the model's own row, so the ordinary cost calculation prices the router's
// tool calls like any other tool charge.
//
// Only Moonshot's own models are touched: the router's Moonshot calls happen
// only on a Moonshot credential, and another provider's model must not be
// billed for them.
//
// The caller holds the registry's lock, so the prices are read straight from
// the field -- taking the lock again here would deadlock.
func (r *ModelPriceRegistry) applyMoonshotToolPrices(modelName string, price *ModelPrice) *ModelPrice {
	if price == nil || r.moonshotToolPrices == nil {
		return price
	}
	return applyMoonshotToolPricesToRow(modelName, price, *r.moonshotToolPrices)
}

// applyMoonshotToolPricesToRow is applyMoonshotToolPrices for a row that the
// caller owns (organization tariffs / DB price profiles, whose rows are not
// in the default registry). It copies the prices into the row's own
// ToolCostPerCall map, the same place the built-in tools' prices live, and
// leaves another provider's models untouched.
func applyMoonshotToolPricesToRow(modelName string, price *ModelPrice, prices ToolPricesProvider) *ModelPrice {
	if price == nil {
		return price
	}
	if !isMoonshotModelName(modelName) {
		return price
	}
	row := *price
	row.ToolCostPerCall = maps.Clone(price.ToolCostPerCall)
	price = &row
	if price.ToolCostPerCall == nil {
		price.ToolCostPerCall = make(map[string]float64, 3)
	}
	price.ToolCostPerCall[ToolMoonshotSearch] = prices.SearchCostPerCall
	price.ToolCostPerCall[ToolMoonshotSearchPro] = prices.SearchProCostPerCall
	price.ToolCostPerCall[ToolMoonshotFetch] = prices.FetchCostPerCall
	return price
}

// isMoonshotModelName reports whether the model is one of Moonshot's own
// (a kimi model), which is what the router's search adapter serves.
func isMoonshotModelName(modelName string) bool {
	lowered := strings.ToLower(strings.TrimSpace(modelName))
	return strings.Contains(lowered, "kimi") || strings.Contains(lowered, "moonshot")
}

// MergeDB applies DB-sourced prices on top of the existing registry without
// removing prices that came from the file-based price list.
// DB prices take precedence for models that appear in both sources.
//
// A DB override only ever replaces the exact key it names (plus that key's
// own raw/lowercased form) — it deliberately does NOT sweep the registry for
// other keys that merely share a normalized form. A price entry deliberately
// keyed "provider/model" (e.g. "openrouter/gpt-5-mini", or any alias that
// needs a price distinct from its canonical model — see
// "gemini-3-flash-preview-highlimits" in client_a.libsonnet) is independent
// of the plain model it happens to normalize to; an override for the plain
// model must not silently leak into it. If a DB-sourced override is meant
// to apply to such an alias too, the DB record must name that alias's exact
// key itself.
func (r *ModelPriceRegistry) MergeDB(dbPrices map[string]*ModelPrice) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.prices = maps.Clone(r.prices)
	for k, v := range dbPrices {
		// The router's own tool prices ride along on the model's row here
		// too, the same way they do in Update: a DB-sourced price must not
		// lose them.
		v = r.applyMoonshotToolPrices(k, v)
		v = prepareLoadedPrice(k, v)
		r.prices[k] = v
		// Store raw lowercase key (same logic as Update) so that DB-sourced
		// provider-prefixed entries are also findable in GetPriceAny pass 1.
		raw := strings.ToLower(strings.TrimSpace(k))
		r.prices[raw] = v
	}
	r.lastUpdate = utils.NowUTC()
}

// LastUpdate returns the time of last successful update
func (r *ModelPriceRegistry) LastUpdate() time.Time {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.lastUpdate
}

// Count returns the number of models in the registry
func (r *ModelPriceRegistry) Count() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.snapshotLocked("").prices)
}

// Model represents a single model from OpenAI API
type Model struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created,omitempty"`
	OwnedBy string `json:"owned_by,omitempty"`
}

// ModelsResponse represents the response from /v1/models endpoint
type ModelsResponse struct {
	Object string  `json:"object"`
	Data   []Model `json:"data"`
}

// ModelLimits stores RPM and TPM limits for a model
type ModelLimits struct {
	RPM    int
	TPM    int
	Weight int // Weighted round-robin weight (0 = unset, falls back to credential default / 1)
	// Priority is the per-(model, credential) primary-selection priority group
	// override (models[].priority / air_priority). nil = unset, inherit the
	// credential's priority. A pointer because 0 is a real group (the default),
	// not a sentinel for "unset".
	Priority   *int
	Credential string // If set, limits apply only to this credential
}

type ScopeMetadata struct {
	Scopes          []string
	DeniedScopes    []string
	ScopeExpression *scope.Expression
}

// remoteModelCache stores cached remote models with expiration time
type remoteModelCache struct {
	credential    config.CredentialConfig
	models        []Model
	scopeSnapshot *remoteScopeSnapshot
	// health is the raw upstream /health response this snapshot was built from, kept
	// so the single periodic poller (modelupdate.UpdateAllProxyCredentials) can run
	// limit/priority sync (proxy.UpdateStatsFromHealth) off the same fetch instead of
	// polling /health a second time. nil for the /v1/models legacy fallback path.
	health    *httputil.ProxyHealthResponse
	expiresAt time.Time
}

type remoteScopeSnapshot struct {
	providerScopes ScopeMetadata
	modelScopes    map[string]ScopeMetadata
	modelWeights   map[string]int
	scopeKnown     bool
}

// allModelsCache stores cached result of GetAllModels
type allModelsCache struct {
	response  ModelsResponse
	expiresAt time.Time
}

const (
	allModelsCacheTTL        = 3 * time.Second
	scopedAllModelsCacheSize = 256
)

// credScoped holds per-model overrides that are either bound to one credential
// or apply to every credential (the "" key). It is the one representation
// behind reasoning_effort_map, loop_gate, response_header_timeout and
// attempt_timeout_ban, so the lookup rule (credential-specific entry first,
// then the credential-less fallback) cannot drift between them.
type credScoped[T any] map[string]map[string]T

// get returns the override bound to credential, else the override without a
// credential, else the zero value of T.
func (c credScoped[T]) get(alias, credential string) T {
	byCred := c[alias]
	if v, ok := byCred[credential]; ok {
		return v
	}
	return byCred[""]
}

// set records an override for alias, bound to credential ("" = every
// credential).
func (c credScoped[T]) set(alias, credential string, value T) {
	if c[alias] == nil {
		c[alias] = make(map[string]T)
	}
	c[alias][credential] = value
}

// Manager handles model discovery and mapping
type Manager struct {
	mu                          sync.RWMutex
	credentialModels            map[string][]string          // credential name -> list of model IDs
	allModels                   []Model                      // deduplicated list of all models
	modelToCredentials          map[string][]string          // model ID -> list of credential names
	modelLimits                 map[string][]ModelLimits     // model ID -> limits (may have multiple entries for different credentials)
	staticModelLimits           map[string][]ModelLimits     // immutable snapshot of limits from config.yaml (never modified after New())
	staticModelRealNames        map[string]string            // immutable snapshot of global real names from config.yaml
	staticModelRealNamesPerCred map[string]map[string]string // immutable snapshot of per-credential real names: credential -> alias -> real name
	// websocket_responses has no credential at its one read site (proxy_websocket.go decides whether to go
	// native before a credential is picked for the request), so it stays a plain per-alias map: true if any
	// credential of the alias ever states it, by design (see applyModelOverrides below), not a per-credential
	// lookup like the two below it.
	modelWebSocketResponses         map[string]bool
	modelRealtime                   map[string]string          // model name -> realtime protocol id (config.RealtimeProtocolQwen / RealtimeProtocolGemini)
	modelRealtimeMaxDuration        map[string]time.Duration   // model name -> cap on one realtime session (0 = default)
	modelRealtimeConflicts          map[string]bool            // model name -> two credentials state different realtime protocols for it
	staticModelRealtime             map[string]string          // immutable snapshot of the realtime protocols from config.yaml
	staticModelRealtimeMaxDuration  map[string]time.Duration   // immutable snapshot of the session caps from config.yaml
	staticModelRealtimeConflicts    map[string]bool            // immutable snapshot of the protocol conflicts from config.yaml
	modelPassthroughResponses       credScoped[*bool]          // alias -> credential ("" = every credential) -> explicit passthrough_responses override (nil = auto)
	modelPassthroughMessages        credScoped[*bool]          // alias -> credential ("" = every credential) -> explicit passthrough_messages override (nil = provider default)
	modelResponsesOnly              map[string]bool            // model name -> true if only /v1/responses is accepted upstream (responses_only: true), for entries with no specific credential
	modelResponsesOnlyPerCred       map[string]map[string]bool // credential -> model name -> true (for credential-specific responses_only entries -- the same alias can be served by another credential that doesn't need it)
	staticModelResponsesOnly        map[string]bool            // immutable snapshot of modelResponsesOnly from config.yaml (never modified after New())
	staticModelResponsesOnlyPerCred map[string]map[string]bool // immutable snapshot of modelResponsesOnlyPerCred from config.yaml
	// The per-model overrides config.yaml sets, snapshotted so UpdateDBModels can rebuild them as
	// static + DB on every sync. They are credScoped like their live counterparts, so the same alias
	// can carry a different value per credential.
	staticModelServiceTiers            credScoped[string]
	staticModelReasoningEffortMaps     credScoped[*config.ReasoningEffortMap]
	staticModelMessagesReasoning       credScoped[*config.MessagesReasoning]
	staticModelResponseHeaderTimeouts  credScoped[time.Duration]
	staticModelAttemptTimeoutBans      credScoped[time.Duration]
	staticModelFirstTokenTimeouts      credScoped[time.Duration]
	staticModelDrainUpstreamOnAbort    credScoped[bool]
	staticModelDrainTimeouts           credScoped[time.Duration]
	staticModelCommitDeadlines         credScoped[time.Duration]
	staticModelAttemptReserves         credScoped[time.Duration]
	staticModelLoopGates               credScoped[*config.LoopGateOverride]
	staticModelPassthroughResponses    credScoped[*bool]
	staticModelPassthroughMessages     credScoped[*bool]
	staticModelAudioInputSupport       credScoped[*bool]
	staticModelVideoClientSupport      credScoped[*bool]
	staticModelVideoServerSupport      credScoped[*bool]
	staticModelWebSocketResponses      map[string]bool
	dynamicModelWeights                map[string]map[string]int                          // model ID -> credential -> weight learned from upstream /health
	dynamicModelPriorities             map[string]map[string]int                          // model ID -> credential -> priority learned from upstream /health (scalar; MIN of live tiers when tiers exist)
	dynamicModelPriorityTiers          map[string]map[string][]httputil.ModelPriorityTier // model ID -> proxy/AIR credential -> per-priority-tier breakdown learned from upstream /health
	dynamicModelSourceCreds            map[string]map[string]string                       // model ID -> local (proxy/AIR) credential -> real upstream credential name learned from /health
	dynamicModelScopes                 map[string]map[string]ScopeMetadata
	dbModelNames                       map[string]bool                        // model names that were loaded from LiteLLM DB (for hot-reload diffing)
	modelAliases                       map[string]string                      // effective alias -> real model name: staticModelAliases, or dbModelAliases while catalogOverrideActive
	staticModelAliases                 map[string]string                      // model_alias from config.yaml
	clientModelIDs                     map[string]struct{}                    // effective exact advertised canonical client IDs
	clientModelSurfaceConfigured       bool                                   // effective: distinguishes an omitted boundary from an explicit empty boundary
	staticClientModelIDs               []string                               // client_model_ids from config.yaml
	staticClientModelSurfaceConfigured bool                                   // true if config.yaml set client_model_ids
	publicModelAliases                 map[string]string                      // effective client alias -> canonical LiteLLM public deployment identity
	staticPublicModelAliases           map[string]string                      // public_model_alias from config; wins over the DB ones
	dbPublicModelAliases               map[string]string                      // LiteLLM router_settings.model_group_alias
	acceptedModelAliases               map[string]string                      // effective accepted client alias -> canonical model, hidden from discovery
	staticAcceptedModelAliases         map[string]string                      // accepted_model_alias from config.yaml
	catalogOverrideActive              bool                                   // true once air_rollout.catalog reached "full" and ApplyDBModelCatalog installed a catalog (see model_catalog_override.go)
	dbCatalogVersion                   string                                 // air_model_catalog version currently installed by ApplyDBModelCatalog; empty when catalogOverrideActive is false
	dbModelAliases                     map[string]string                      // model_alias from the air_model_catalog row; only in effect while catalogOverrideActive
	dbAcceptedModelAliases             map[string]string                      // accepted_model_alias from the air_model_catalog row; only in effect while catalogOverrideActive
	dbClientModelIDs                   []string                               // client_model_ids from the air_model_catalog row (nil = not configured); only in effect while catalogOverrideActive
	externalModelIDs                   map[string]struct{}                    // client-visible models handled outside the inference balancer
	modelRealNames                     map[string]string                      // alias name -> real model name (global, no specific credential)
	modelRealNamesPerCred              map[string]map[string]string           // credential -> alias -> real model name (for credential-specific entries)
	modelDefaultParams                 map[string]map[string]map[string]any   // credential -> alias -> request-body defaults (DB-sourced vLLM deployments only)
	modelServiceTiers                  credScoped[string]                     // alias -> credential -> service_tier from config.yaml
	modelReasoningEffortMaps           credScoped[*config.ReasoningEffortMap] // alias -> credential ("" = every credential) -> reasoning_effort_map
	modelMessagesReasoning             credScoped[*config.MessagesReasoning]  // alias -> credential -> air_messages_reasoning from the catalog
	modelLoopGates                     credScoped[*config.LoopGateOverride]   // alias -> credential ("" = every credential) -> loop_gate from config.yaml
	modelResponseHeaderTimeouts        credScoped[time.Duration]              // alias -> credential ("" = every credential) -> response_header_timeout from config.yaml
	modelAttemptTimeoutBans            credScoped[time.Duration]              // alias -> credential ("" = every credential) -> attempt_timeout_ban from config.yaml
	modelFirstTokenTimeouts            credScoped[time.Duration]              // alias -> credential ("" = every credential) -> first_token_timeout from config.yaml
	modelDrainUpstreamOnAbort          credScoped[bool]                       // alias -> credential ("" = every credential) -> drain_upstream_on_abort from config.yaml
	modelDrainTimeouts                 credScoped[time.Duration]              // alias -> credential ("" = every credential) -> drain_timeout from config.yaml
	modelCommitDeadlines               credScoped[time.Duration]              // alias -> credential ("" = every credential) -> commit_deadline from config.yaml
	modelAttemptReserves               credScoped[time.Duration]              // alias -> credential ("" = every credential) -> attempt_reserve from config.yaml
	modelAudioInputSupport             credScoped[*bool]                      // alias -> credential -> supports_audio_input (nil = not stated)
	modelVideoClientSupport            credScoped[*bool]                      // alias -> credential -> supports_video_client (nil = not stated)
	modelVideoServerSupport            credScoped[*bool]                      // alias -> credential -> supports_video_server (nil = not stated)
	staticVisionSupport                map[string]bool                        // model name -> supports_vision from config.yaml
	modelVisionSupport                 map[string]bool                        // model name -> effective supports_vision (static + DB model_info)
	credentialMappingsReady            bool                                   // true after static/DB credential mappings have been initialized
	defaultModelsRPM                   int                                    // default RPM for models
	logger                             *slog.Logger
	credentials                        []config.CredentialConfig // credentials for fetching remote models
	credentialsConfigured              bool
	remoteModelsCache                  map[string]remoteModelCache        // cache for remote models per credential (credentialName -> cache)
	cacheExpiration                    time.Duration                      // how long to cache remote models (default 5 minutes)
	allModelsCache                     allModelsCache                     // cached result of GetAllModels (3 second TTL)
	scopedAllModelsCache               *lru.Cache[string, allModelsCache] // cached scoped /v1/models responses
}

// modelOverrides is where a model's per-model settings live: the maps on the Manager that the
// proxy's Get* methods read. Grouping them lets one function fill them from config.yaml and from a
// DB row alike -- before, the DB path silently dropped every one of them but a handful, because
// only the config.yaml loop ever set these maps.
type modelOverrides struct {
	serviceTiers           credScoped[string]
	reasoningEffortMaps    credScoped[*config.ReasoningEffortMap]
	messagesReasoning      credScoped[*config.MessagesReasoning]
	loopGates              credScoped[*config.LoopGateOverride]
	responseHeaderTimeouts credScoped[time.Duration]
	attemptTimeoutBans     credScoped[time.Duration]
	firstTokenTimeouts     credScoped[time.Duration]
	drainUpstreamOnAbort   credScoped[bool]
	drainTimeouts          credScoped[time.Duration]
	commitDeadlines        credScoped[time.Duration]
	attemptReserves        credScoped[time.Duration]
	passthroughResponses   credScoped[*bool]
	passthroughMessages    credScoped[*bool]
	audioInputSupport      credScoped[*bool]
	videoClientSupport     credScoped[*bool]
	videoServerSupport     credScoped[*bool]
	// Not credScoped - see modelWebSocketResponses's own comment on the Manager struct.
	webSocketResponses map[string]bool
	// Not credScoped - a model is served over one realtime protocol, and the
	// protocol is a property of the model, not of the credential serving it.
	// realtimeConflicts records a model whose credentials state different
	// protocols: the router speaks one protocol per session, so such a
	// model is refused over realtime instead of being served by whichever
	// protocol happened to be written last.
	realtime            map[string]string
	realtimeMaxDuration map[string]time.Duration
	realtimeConflicts   map[string]bool
}

// applyModelOverrides records what one model states, keyed by its alias and credential. A field
// the entry leaves unset is not written, so the map's absence keeps meaning "inherit".
func applyModelOverrides(o modelOverrides, model config.ModelRPMConfig) {
	if model.ServiceTier != "" {
		o.serviceTiers.set(model.Name, model.Credential, model.ServiceTier)
	}
	if model.ReasoningEffortMap != nil {
		o.reasoningEffortMaps.set(model.Name, model.Credential, model.ReasoningEffortMap)
	}
	if model.MessagesReasoning != nil {
		o.messagesReasoning.set(model.Name, model.Credential, model.MessagesReasoning)
	}
	if model.LoopGate != nil {
		o.loopGates.set(model.Name, model.Credential, model.LoopGate)
	}
	if model.ResponseHeaderTimeout != 0 {
		o.responseHeaderTimeouts.set(model.Name, model.Credential, model.ResponseHeaderTimeout)
	}
	if model.AttemptTimeoutBan != 0 {
		o.attemptTimeoutBans.set(model.Name, model.Credential, model.AttemptTimeoutBan)
	}
	if model.FirstTokenTimeout != 0 {
		o.firstTokenTimeouts.set(model.Name, model.Credential, model.FirstTokenTimeout)
	}
	if model.DrainUpstreamOnAbortSet {
		o.drainUpstreamOnAbort.set(model.Name, model.Credential, model.DrainUpstreamOnAbort)
	}
	if model.DrainTimeout != 0 {
		o.drainTimeouts.set(model.Name, model.Credential, model.DrainTimeout)
	}
	if model.CommitDeadline != 0 {
		o.commitDeadlines.set(model.Name, model.Credential, model.CommitDeadline)
	}
	if model.AttemptReserve != 0 {
		o.attemptReserves.set(model.Name, model.Credential, model.AttemptReserve)
	}
	// Explicit passthrough overrides are pointers: nil means "let the provider/auto-detect decide". Scoped
	// per credential like the durations above - two credentials sharing an alias may disagree (one wire
	// protocol passes a Responses/Messages body through as-is, another on the same alias needs the usual
	// conversion), and a plain model-name map used to let whichever row a sync happened to read last (the
	// SQL carries no ORDER BY) decide for both.
	if model.PassthroughResponses != nil {
		o.passthroughResponses.set(model.Name, model.Credential, model.PassthroughResponses)
	}
	if model.PassthroughMessages != nil {
		o.passthroughMessages.set(model.Name, model.Credential, model.PassthroughMessages)
	}
	// Media capabilities are per (model, credential), never folded onto the model
	// name: one credential of an alias can accept audio or video while another
	// (e.g. an Azure deployment of the same model) does not.
	if model.SupportsAudioInput != nil {
		o.audioInputSupport.set(model.Name, model.Credential, model.SupportsAudioInput)
	}
	if model.SupportsVideoClient != nil {
		o.videoClientSupport.set(model.Name, model.Credential, model.SupportsVideoClient)
	}
	if model.SupportsVideoServer != nil {
		o.videoServerSupport.set(model.Name, model.Credential, model.SupportsVideoServer)
	}
	// Not credential-scoped - see modelWebSocketResponses's own comment: true if any credential of the
	// alias ever states it, since the one call site (proxy_websocket.go) decides before a credential is
	// chosen. The write is one-directional (never cleared back to false) so the result stays the same
	// regardless of the rows' read order, the one part of this that an undefined SQL order could affect.
	if model.WebSocketResponses {
		o.webSocketResponses[model.Name] = true
	}
	// A realtime model is served over one protocol; the cap on one session
	// belongs to the model as well.
	//
	// Two credentials may serve the same model name, and they may state
	// different protocols. The router speaks the provider's native protocol
	// per session, so it cannot pick one: the conflict is recorded and the
	// model is refused over realtime until it is resolved (the first
	// protocol stays in the map, the conflict is what the read site sees).
	if model.Realtime != "" {
		existing, known := o.realtime[model.Name]
		switch {
		case !known:
			o.realtime[model.Name] = model.Realtime
		case existing != model.Realtime:
			o.realtimeConflicts[model.Name] = true
		}
	}
	if model.MaxSessionDuration > 0 {
		o.realtimeMaxDuration[model.Name] = model.MaxSessionDuration
	}
}

// copyOverrides deep-copies a credScoped map so a rebuild never edits the snapshot it starts from.
func copyOverrides[V any](src credScoped[V]) credScoped[V] {
	out := make(credScoped[V], len(src))
	for alias, byCred := range src {
		inner := make(map[string]V, len(byCred))
		for cred, value := range byCred {
			inner[cred] = value
		}
		out[alias] = inner
	}
	return out
}

// websocket's own snapshot copy stays maps.Clone(m.modelWebSocketResponses) at its two call sites below -
// a plain map[string]bool needs no deep copy helper.

// New creates a new model manager
func New(logger *slog.Logger, defaultModelsRPM int, staticModels []config.ModelRPMConfig) *Manager {
	m := &Manager{
		credentialModels:                  make(map[string][]string),
		allModels:                         make([]Model, 0),
		modelToCredentials:                make(map[string][]string),
		modelLimits:                       make(map[string][]ModelLimits),
		staticModelLimits:                 make(map[string][]ModelLimits),
		staticModelRealNames:              make(map[string]string),
		staticModelRealNamesPerCred:       make(map[string]map[string]string),
		dbModelNames:                      make(map[string]bool),
		modelAliases:                      make(map[string]string),
		staticModelAliases:                make(map[string]string),
		clientModelIDs:                    make(map[string]struct{}),
		publicModelAliases:                make(map[string]string),
		staticPublicModelAliases:          make(map[string]string),
		dbPublicModelAliases:              make(map[string]string),
		acceptedModelAliases:              make(map[string]string),
		staticAcceptedModelAliases:        make(map[string]string),
		externalModelIDs:                  make(map[string]struct{}),
		modelRealNames:                    make(map[string]string),
		modelRealNamesPerCred:             make(map[string]map[string]string),
		modelDefaultParams:                make(map[string]map[string]map[string]any),
		modelServiceTiers:                 make(credScoped[string]),
		modelReasoningEffortMaps:          make(credScoped[*config.ReasoningEffortMap]), // alias -> credential ("" = every credential) -> reasoning_effort_map
		modelMessagesReasoning:            make(credScoped[*config.MessagesReasoning]),  // alias -> credential -> air_messages_reasoning from the catalog
		modelLoopGates:                    make(credScoped[*config.LoopGateOverride]),
		modelResponseHeaderTimeouts:       make(credScoped[time.Duration]),
		modelAttemptTimeoutBans:           make(credScoped[time.Duration]),
		modelFirstTokenTimeouts:           make(credScoped[time.Duration]),
		modelDrainUpstreamOnAbort:         make(credScoped[bool]),
		modelDrainTimeouts:                make(credScoped[time.Duration]),
		modelCommitDeadlines:              make(credScoped[time.Duration]),
		modelAttemptReserves:              make(credScoped[time.Duration]),
		staticVisionSupport:               collectVisionSupport(staticModels),
		modelWebSocketResponses:           make(map[string]bool),
		modelRealtime:                     make(map[string]string),
		modelRealtimeMaxDuration:          make(map[string]time.Duration),
		modelRealtimeConflicts:            make(map[string]bool),
		modelPassthroughResponses:         make(credScoped[*bool]),
		modelPassthroughMessages:          make(credScoped[*bool]),
		modelAudioInputSupport:            make(credScoped[*bool]),
		modelVideoClientSupport:           make(credScoped[*bool]),
		modelVideoServerSupport:           make(credScoped[*bool]),
		modelResponsesOnly:                make(map[string]bool),
		modelResponsesOnlyPerCred:         make(map[string]map[string]bool),
		staticModelResponsesOnly:          make(map[string]bool),
		staticModelServiceTiers:           make(credScoped[string]),
		staticModelReasoningEffortMaps:    make(credScoped[*config.ReasoningEffortMap]),
		staticModelMessagesReasoning:      make(credScoped[*config.MessagesReasoning]),
		staticModelResponseHeaderTimeouts: make(credScoped[time.Duration]),
		staticModelAttemptTimeoutBans:     make(credScoped[time.Duration]),
		staticModelFirstTokenTimeouts:     make(credScoped[time.Duration]),
		staticModelDrainUpstreamOnAbort:   make(credScoped[bool]),
		staticModelDrainTimeouts:          make(credScoped[time.Duration]),
		staticModelCommitDeadlines:        make(credScoped[time.Duration]),
		staticModelAttemptReserves:        make(credScoped[time.Duration]),
		staticModelLoopGates:              make(credScoped[*config.LoopGateOverride]),
		staticModelPassthroughResponses:   make(credScoped[*bool]),
		staticModelPassthroughMessages:    make(credScoped[*bool]),
		staticModelAudioInputSupport:      make(credScoped[*bool]),
		staticModelVideoClientSupport:     make(credScoped[*bool]),
		staticModelVideoServerSupport:     make(credScoped[*bool]),
		staticModelWebSocketResponses:     make(map[string]bool),
		staticModelRealtime:               make(map[string]string),
		staticModelRealtimeMaxDuration:    make(map[string]time.Duration),
		staticModelRealtimeConflicts:      make(map[string]bool),
		staticModelResponsesOnlyPerCred:   make(map[string]map[string]bool),
		dynamicModelWeights:               make(map[string]map[string]int),
		dynamicModelPriorities:            make(map[string]map[string]int),
		dynamicModelPriorityTiers:         make(map[string]map[string][]httputil.ModelPriorityTier),
		dynamicModelSourceCreds:           make(map[string]map[string]string),
		dynamicModelScopes:                make(map[string]map[string]ScopeMetadata),
		defaultModelsRPM:                  defaultModelsRPM,
		logger:                            logger,
		credentials:                       make([]config.CredentialConfig, 0),
		remoteModelsCache:                 make(map[string]remoteModelCache),
		cacheExpiration:                   5 * time.Minute, // Default cache TTL: 5 minutes
		scopedAllModelsCache:              newScopedAllModelsCache(),
	}

	// Load static models from config.yaml
	// One view of the live maps, so the shared apply function fills the same places the proxy reads.
	overridesStatic := modelOverrides{
		serviceTiers:           m.modelServiceTiers,
		reasoningEffortMaps:    m.modelReasoningEffortMaps,
		messagesReasoning:      m.modelMessagesReasoning,
		loopGates:              m.modelLoopGates,
		responseHeaderTimeouts: m.modelResponseHeaderTimeouts,
		attemptTimeoutBans:     m.modelAttemptTimeoutBans,
		firstTokenTimeouts:     m.modelFirstTokenTimeouts,
		drainUpstreamOnAbort:   m.modelDrainUpstreamOnAbort,
		drainTimeouts:          m.modelDrainTimeouts,
		commitDeadlines:        m.modelCommitDeadlines,
		attemptReserves:        m.modelAttemptReserves,
		passthroughResponses:   m.modelPassthroughResponses,
		passthroughMessages:    m.modelPassthroughMessages,
		audioInputSupport:      m.modelAudioInputSupport,
		videoClientSupport:     m.modelVideoClientSupport,
		videoServerSupport:     m.modelVideoServerSupport,
		webSocketResponses:     m.modelWebSocketResponses,
		realtime:               m.modelRealtime,
		realtimeMaxDuration:    m.modelRealtimeMaxDuration,
		realtimeConflicts:      m.modelRealtimeConflicts,
	}
	if len(staticModels) > 0 {
		logger.Info("Loading static models from config.yaml", "models_count", len(staticModels))
		for _, staticModel := range staticModels {
			m.modelLimits[staticModel.Name] = append(m.modelLimits[staticModel.Name], ModelLimits{
				RPM:        staticModel.RPM,
				TPM:        staticModel.TPM,
				Weight:     staticModel.Weight,
				Priority:   staticModel.Priority,
				Credential: staticModel.Credential,
			})
			// Register real model name mapping if Model field differs from Name.
			// Credential-specific entries go into the per-credential map so that the
			// same alias (e.g. "claude-haiku-4.5") can map to a different real name on
			// each provider (e.g. Bedrock vs OpenRouter) without overwriting each other.
			if staticModel.Model != "" && staticModel.Model != staticModel.Name {
				if staticModel.Credential != "" {
					if m.modelRealNamesPerCred[staticModel.Credential] == nil {
						m.modelRealNamesPerCred[staticModel.Credential] = make(map[string]string)
					}
					m.modelRealNamesPerCred[staticModel.Credential][staticModel.Name] = staticModel.Model
				} else {
					m.modelRealNames[staticModel.Name] = staticModel.Model
				}
				logger.Debug("Registered model real name",
					"alias", staticModel.Name,
					"real", staticModel.Model,
					"credential", staticModel.Credential)
			}
			applyModelOverrides(overridesStatic, staticModel)
			if staticModel.ResponsesOnly {
				if staticModel.Credential != "" {
					if m.modelResponsesOnlyPerCred[staticModel.Credential] == nil {
						m.modelResponsesOnlyPerCred[staticModel.Credential] = make(map[string]bool)
					}
					m.modelResponsesOnlyPerCred[staticModel.Credential][staticModel.Name] = true
				} else {
					m.modelResponsesOnly[staticModel.Name] = true
				}
				logger.Debug("Registered responses_only model",
					"model", staticModel.Name, "credential", staticModel.Credential)
			}
			logger.Debug("Added static model from config.yaml",
				"model", staticModel.Name,
				"real_model", staticModel.Model,
				"credential", staticModel.Credential,
				"rpm", staticModel.RPM,
				"tpm", staticModel.TPM)
		}
	}

	m.modelVisionSupport = maps.Clone(m.staticVisionSupport)

	// Snapshot the static-only model limits so UpdateDBModels can always
	// restore them when rebuilding after a DB sync cycle.
	for k, v := range m.modelLimits {
		m.staticModelLimits[k] = append([]ModelLimits(nil), v...)
	}
	for k, v := range m.modelRealNames {
		m.staticModelRealNames[k] = v
	}
	for cred, names := range m.modelRealNamesPerCred {
		snapshot := make(map[string]string, len(names))
		for alias, realName := range names {
			snapshot[alias] = realName
		}
		m.staticModelRealNamesPerCred[cred] = snapshot
	}
	for k, v := range m.modelResponsesOnly {
		m.staticModelResponsesOnly[k] = v
	}
	for cred, names := range m.modelResponsesOnlyPerCred {
		snapshot := make(map[string]bool, len(names))
		for alias, v := range names {
			snapshot[alias] = v
		}
		m.staticModelResponsesOnlyPerCred[cred] = snapshot
	}
	// The per-model overrides, snapshotted so a DB sync rebuilds them as static + DB (UpdateDBModels).
	m.staticModelServiceTiers = copyOverrides(m.modelServiceTiers)
	m.staticModelReasoningEffortMaps = copyOverrides(m.modelReasoningEffortMaps)
	m.staticModelMessagesReasoning = copyOverrides(m.modelMessagesReasoning)
	m.staticModelResponseHeaderTimeouts = copyOverrides(m.modelResponseHeaderTimeouts)
	m.staticModelAttemptTimeoutBans = copyOverrides(m.modelAttemptTimeoutBans)
	m.staticModelFirstTokenTimeouts = copyOverrides(m.modelFirstTokenTimeouts)
	m.staticModelDrainUpstreamOnAbort = copyOverrides(m.modelDrainUpstreamOnAbort)
	m.staticModelDrainTimeouts = copyOverrides(m.modelDrainTimeouts)
	m.staticModelCommitDeadlines = copyOverrides(m.modelCommitDeadlines)
	m.staticModelAttemptReserves = copyOverrides(m.modelAttemptReserves)
	m.staticModelLoopGates = copyOverrides(m.modelLoopGates)
	m.staticModelPassthroughResponses = copyOverrides(m.modelPassthroughResponses)
	m.staticModelPassthroughMessages = copyOverrides(m.modelPassthroughMessages)
	m.staticModelAudioInputSupport = copyOverrides(m.modelAudioInputSupport)
	m.staticModelVideoClientSupport = copyOverrides(m.modelVideoClientSupport)
	m.staticModelVideoServerSupport = copyOverrides(m.modelVideoServerSupport)
	m.staticModelWebSocketResponses = maps.Clone(m.modelWebSocketResponses)
	m.staticModelRealtime = maps.Clone(m.modelRealtime)
	m.staticModelRealtimeMaxDuration = maps.Clone(m.modelRealtimeMaxDuration)
	m.staticModelRealtimeConflicts = maps.Clone(m.modelRealtimeConflicts)

	return m
}

// GetRealModelName returns the global real model name for a given alias (from models[].model
// config entries that have no specific credential). Returns (alias, false) if not found.
func (m *Manager) GetRealModelName(alias string) (string, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if realName, ok := m.modelRealNames[alias]; ok {
		return realName, true
	}
	return alias, false
}

// GetRealModelNameForCredential returns the real model name for a given alias and credential.
// It checks the per-credential map first (for entries with a specific credential in config),
// then falls back to the global map (entries without a credential).
// Returns (alias, false) if no real name mapping is configured for this combination.
func (m *Manager) GetRealModelNameForCredential(alias, credential string) (string, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if names, ok := m.modelRealNamesPerCred[credential]; ok {
		if realName, ok := names[alias]; ok {
			return realName, true
		}
	}
	if realName, ok := m.modelRealNames[alias]; ok {
		return realName, true
	}
	return alias, false
}

// GetRealModelNamesForModel returns every distinct real model name configured
// for modelID: the global models[].model value first, then credential-specific
// entries for each credential serving the model. Price resolution uses the
// full list so a tariff keyed by a deployment name prices the model no matter
// which credential ends up selected.
func (m *Manager) GetRealModelNamesForModel(modelID string) []string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.realModelNamesForModelLocked(modelID)
}

// realModelNamesForModelLocked is GetRealModelNamesForModel without taking
// m.mu. The caller already holds it, read or write.
func (m *Manager) realModelNamesForModelLocked(modelID string) []string {
	var names []string
	seen := make(map[string]struct{})
	add := func(name string) {
		if name == "" {
			return
		}
		if _, ok := seen[name]; ok {
			return
		}
		seen[name] = struct{}{}
		names = append(names, name)
	}
	if realName, ok := m.modelRealNames[modelID]; ok {
		add(realName)
	}
	creds := m.modelToCredentials[modelID]
	if len(creds) == 0 {
		// A manager whose per-credential real names were populated without
		// modelToCredentials still exposes them; visit credentials in a stable
		// order so the candidate chain stays deterministic.
		for cred := range m.modelRealNamesPerCred {
			creds = append(creds, cred)
		}
		slices.Sort(creds)
	}
	for _, cred := range creds {
		if namesByAlias, ok := m.modelRealNamesPerCred[cred]; ok {
			if realName, ok := namesByAlias[modelID]; ok {
				add(realName)
			}
		}
	}
	return names
}

// GetDefaultParamsForCredential returns the request-body defaults configured for a
// model alias served by a credential (LiteLLM deployment litellm_params such as
// chat_template_kwargs or temperature). The returned map is shared and must be
// treated as read-only. Returns nil when the deployment has none.
func (m *Manager) GetDefaultParamsForCredential(alias, credential string) map[string]any {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelDefaultParams[credential][alias]
}

// collectVisionSupport folds the supports_vision flags of model entries into one
// value per model name (see foldVisionSupport).
func collectVisionSupport(entries []config.ModelRPMConfig) map[string]bool {
	support := make(map[string]bool)
	for _, entry := range entries {
		if entry.SupportsVision != nil {
			foldVisionSupport(support, entry.Name, *entry.SupportsVision)
		}
	}
	return support
}

// foldVisionSupport records one supports_vision flag for name. A name is served by
// every entry that carries it, config.yaml and database alike, so one explicit false
// makes the whole name non-vision: a request could land on that deployment.
func foldVisionSupport(support map[string]bool, name string, supported bool) {
	if current, seen := support[name]; seen && !current {
		return
	}
	support[name] = supported
}

// SupportsVision reports whether modelID accepts image inputs. known is false when
// no configuration entry declares supports_vision for the model; such models get
// images forwarded unchanged.
func (m *Manager) SupportsVision(modelID string) (supported, known bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	supported, known = m.modelVisionSupport[modelID]
	return supported, known
}

// GetSupportsAudioInput returns the supports_audio_input flag of the (alias,
// credential) pair. nil means the pair never declared it and requests that carry
// audio are routed to the credential as before; false excludes the credential
// from such requests.
func (m *Manager) GetSupportsAudioInput(alias, credential string) *bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelAudioInputSupport.get(alias, credential)
}

// GetSupportsVideoClient returns the supports_video_client flag of the (alias,
// credential) pair (nil = not stated; false excludes the credential from
// client-mode video requests).
func (m *Manager) GetSupportsVideoClient(alias, credential string) *bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelVideoClientSupport.get(alias, credential)
}

// GetSupportsVideoServer returns the supports_video_server flag of the (alias,
// credential) pair (nil = not stated; false excludes the credential from
// server-mode video requests).
func (m *Manager) GetSupportsVideoServer(alias, credential string) *bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelVideoServerSupport.get(alias, credential)
}

// GetServiceTier returns the tier configured for this exact model and credential.
func (m *Manager) GetServiceTier(alias, credential string) string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelServiceTiers[alias][credential]
}

// GetReasoningEffortMap returns the reasoning_effort_map configured for a model
// alias served by a credential: the entry bound to that credential, else the
// entry without a credential. nil when the model has none.
func (m *Manager) GetReasoningEffortMap(alias, credential string) *config.ReasoningEffortMap {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelReasoningEffortMaps.get(alias, credential)
}

// GetMessagesReasoning returns the thinking overrides for the selected route.
func (m *Manager) GetMessagesReasoning(alias, credential string) *config.MessagesReasoning {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelMessagesReasoning.get(alias, credential)
}

// GetLoopGateOverride returns the loop_gate block configured for a model alias
// served by a credential: the entry bound to that credential, else the entry
// without a credential. nil when the model has none.
func (m *Manager) GetLoopGateOverride(alias, credential string) *config.LoopGateOverride {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelLoopGates.get(alias, credential)
}

// GetResponseHeaderTimeout returns the per-model response_header_timeout
// configured for a model alias served by a credential: the entry bound to that
// credential, else the entry without a credential. Zero means the model has no
// override of its own and the caller falls through to the credential's value
// and then the server-level default. A negative value is a real override: it
// opts this model out even when the credential/server default is positive.
func (m *Manager) GetResponseHeaderTimeout(alias, credential string) time.Duration {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelResponseHeaderTimeouts.get(alias, credential)
}

// GetAttemptTimeoutBan returns the per-model ban duration applied after an
// attempt-timeout miss (response_header_timeout fired) on a model alias served
// by a credential: the entry bound to that credential, else the entry without a
// credential. Zero means the model has no override and the caller falls through
// to the credential's value and then the built-in default. A negative value is
// a real override: it disables the ban for this model.
func (m *Manager) GetAttemptTimeoutBan(alias, credential string) time.Duration {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelAttemptTimeoutBans.get(alias, credential)
}

// GetFirstTokenTimeout returns the per-model first_token_timeout configured for
// a model alias served by a credential: the entry bound to that credential,
// else the entry without a credential. Zero means the model has no override of
// its own and the caller falls through to the credential's value and then the
// server-level default. A negative value is a real override: it opts this model
// out even when the credential/server default is positive.
func (m *Manager) GetFirstTokenTimeout(alias, credential string) time.Duration {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelFirstTokenTimeouts.get(alias, credential)
}

// GetDrainUpstreamOnAbort returns the per-model drain_upstream_on_abort override
// for a model alias served by a credential, and whether the model set it at all
// (a bool alone cannot tell "unset" from "false"). The entry bound to that
// credential wins over the entry without a credential; when neither is set the
// caller falls through to the credential's value and then the server default.
func (m *Manager) GetDrainUpstreamOnAbort(alias, credential string) (bool, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	byCred := m.modelDrainUpstreamOnAbort[alias]
	if v, ok := byCred[credential]; ok {
		return v, true
	}
	v, ok := byCred[""]
	return v, ok
}

// GetDrainTimeout returns the per-model drain_timeout configured for a model
// alias served by a credential: the entry bound to that credential, else the
// entry without a credential. Zero means the model has no override of its own
// and the caller falls through to the credential's value and then the
// server-level default.
func (m *Manager) GetDrainTimeout(alias, credential string) time.Duration {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelDrainTimeouts.get(alias, credential)
}

// GetCommitDeadline returns the per-model commit_deadline configured for a model
// alias served by a credential: the entry bound to that credential, else the
// entry without a credential. Zero means the model has no override of its own
// and the caller falls through to the credential's value and then the
// server-level default.
func (m *Manager) GetCommitDeadline(alias, credential string) time.Duration {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelCommitDeadlines.get(alias, credential)
}

// GetAttemptReserve returns the per-model attempt_reserve configured for a model
// alias served by a credential: the entry bound to that credential, else the
// entry without a credential. Zero means the model has no override of its own
// and the caller falls through to the credential's value and then the
// server-level default.
func (m *Manager) GetAttemptReserve(alias, credential string) time.Duration {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelAttemptReserves.get(alias, credential)
}

// GetAliasesForCredentialRealModel returns route-visible model IDs on a
// credential that resolve to the same provider-facing model name.
func (m *Manager) GetAliasesForCredentialRealModel(credential, realModel string) []string {
	if realModel == "" {
		return nil
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	aliases := make([]string, 0)
	seen := make(map[string]struct{})
	for _, alias := range m.credentialModels[credential] {
		resolved := alias
		resolvedPerCredential := false
		if names, ok := m.modelRealNamesPerCred[credential]; ok {
			if realName, ok := names[alias]; ok {
				resolved = realName
				resolvedPerCredential = true
			}
		}
		if !resolvedPerCredential {
			if realName, ok := m.modelRealNames[alias]; ok {
				resolved = realName
			}
		}
		if resolved != realModel {
			continue
		}
		if _, ok := seen[alias]; ok {
			continue
		}
		seen[alias] = struct{}{}
		aliases = append(aliases, alias)
	}
	slices.Sort(aliases)
	return aliases
}

// GetAliasesForModel returns every alias — across all credentials that serve
// modelID — that resolves to the same provider-facing realModelID. Unlike
// GetAliasesForCredentialRealModel this doesn't require a credential to already
// be picked, which matters for callers (e.g. key model-allow-list enforcement)
// that run before credential selection.
func (m *Manager) GetAliasesForModel(modelID, realModelID string) []string {
	aliases := []string{modelID}
	if realModelID == "" {
		return aliases
	}
	seen := map[string]struct{}{modelID: {}}
	for _, credential := range m.GetCredentialsForModel(modelID) {
		for _, alias := range m.GetAliasesForCredentialRealModel(credential, realModelID) {
			if _, ok := seen[alias]; ok {
				continue
			}
			seen[alias] = struct{}{}
			aliases = append(aliases, alias)
		}
	}
	return aliases
}

func (m *Manager) publicModelAliasTargetActiveLocked(target string) bool {
	_, active := m.clientCanonicalRouteTargetLocked(target)
	return active
}

// responsesAPIModelPrefixes lists model name substrings that natively support
// the /v1/responses endpoint.  Checked case-insensitively via strings.Contains.
// Source: https://platform.openai.com/docs/api-reference/responses
var responsesAPIModelPrefixes = []string{
	"codex",
	"gpt-4o",
	"gpt-4.1",
	"gpt-5",
	"gpt-6",
	"o1",
	"o3",
	"o4",
}

// isNativeResponsesModel returns true when modelID matches any known prefix
// that supports the native /v1/responses endpoint.
func isNativeResponsesModel(modelID string) bool {
	lower := strings.ToLower(modelID)
	for _, prefix := range responsesAPIModelPrefixes {
		if strings.Contains(lower, prefix) {
			return true
		}
	}
	return false
}

// providerPassthroughDefaults maps provider types to their default passthrough behaviour.
// OpenAI, vLLM and Proxy natively support /v1/responses so they default to true.
// Vertex AI and Anthropic use the native ProviderResponses converter (Phase 4) instead.
var providerPassthroughDefaults = map[config.ProviderType]bool{
	config.ProviderTypeOpenAI:    true,
	config.ProviderTypeProxy:     true,
	config.ProviderTypeAIR:       true,
	config.ProviderTypeVLLM:      true,
	config.ProviderTypeVertexAI:  false,
	config.ProviderTypeGemini:    false,
	config.ProviderTypeAnthropic: false,
	config.ProviderTypeCometAPI:  false,
	config.ProviderTypeProMan:    false,
	config.ProviderTypeBedrock:   false,
}

func (m *Manager) IsWebSocketResponses(modelID string) bool {
	if canonical, alias, err := m.ResolvePublicModelAlias(modelID); err == nil && alias {
		modelID = canonical
	}
	if resolved, alias := m.ResolveAlias(modelID); alias {
		modelID = resolved
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelWebSocketResponses[modelID]
}

// RealtimeProtocol reports the provider's native realtime protocol of the
// model (config.RealtimeProtocolQwen / config.RealtimeProtocolGemini) and
// whether the model is served over a realtime session at all.
//
// A realtime model is only reachable on GET /v1/realtime: it has no
// request/response shape, so the router cannot answer it on the HTTP
// endpoints.
//
// A model whose credentials state different protocols is not served over
// realtime at all: the router speaks one protocol per session and would
// have to guess which one the selected credential speaks.
func (m *Manager) RealtimeProtocol(modelID string) (string, bool) {
	modelID = m.resolveRealtimeModelID(modelID)
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.modelRealtimeConflicts[modelID] {
		return "", false
	}
	protocol, ok := m.modelRealtime[modelID]
	return protocol, ok
}

// IsRealtime reports whether the model is served over a realtime session.
func (m *Manager) IsRealtime(modelID string) bool {
	_, ok := m.RealtimeProtocol(modelID)
	return ok
}

// RealtimeProtocolConflict reports whether the model's credentials state
// different realtime protocols. Such a model is refused over realtime: the
// caller gets a distinct message instead of the generic "not a realtime
// model" one.
func (m *Manager) RealtimeProtocolConflict(modelID string) bool {
	modelID = m.resolveRealtimeModelID(modelID)
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelRealtimeConflicts[modelID]
}

// RealtimeMaxSessionDuration reports the cap on one realtime session of the
// model. Zero means the default (config.DefaultRealtimeMaxSessionDuration).
func (m *Manager) RealtimeMaxSessionDuration(modelID string) time.Duration {
	modelID = m.resolveRealtimeModelID(modelID)
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelRealtimeMaxDuration[modelID]
}

// resolveRealtimeModelID maps a client-facing model name to the configured
// model name the realtime registry is keyed by: the public alias target
// first, then the model alias.
func (m *Manager) resolveRealtimeModelID(modelID string) string {
	if canonical, alias, err := m.ResolvePublicModelAlias(modelID); err == nil && alias {
		modelID = canonical
	}
	if resolved, alias := m.ResolveAlias(modelID); alias {
		modelID = resolved
	}
	return modelID
}

// IsPassthroughResponses reports whether Responses API requests for modelID
// should be forwarded to the provider's native /v1/responses endpoint as-is,
// without converting to Chat Completions format.
//
// Priority:
//  1. Explicit config override (passthrough_responses: true/false in models[])
//  2. Auto-detect: true for models in responsesAPIModelPrefixes
func (m *Manager) IsPassthroughResponses(modelID string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if v := m.modelPassthroughResponses.get(modelID, ""); v != nil {
		return *v
	}
	return isNativeResponsesModel(modelID)
}

// IsPassthroughResponsesForProvider reports whether Responses API requests for modelID on the given
// credential (and its provider) should use the native /v1/responses passthrough.
//
// Priority:
//  1. Explicit config override, scoped to credential first then the credential-less entry
//     (passthrough_responses: true/false in models[]) - two credentials sharing an alias may answer this
//     differently (one speaks OpenAI's Responses wire natively, another on the same alias needs the usual
//     conversion), so credential wins over a plain model-name lookup the same way
//     IsResponsesOnlyForCredential's does.
//  2. Provider default (openai=true, others=false)
//  3. Auto-detect by model name prefix
func (m *Manager) IsPassthroughResponsesForProvider(modelID, credential string, providerType config.ProviderType) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if v := m.modelPassthroughResponses.get(modelID, credential); v != nil {
		return *v
	}
	if def, ok := providerPassthroughDefaults[providerType]; ok {
		return def
	}
	return isNativeResponsesModel(modelID)
}

// HasPassthroughResponsesOverride reports whether modelID has an explicit passthrough_responses override
// on credential (or a credential-less one for every credential of the alias) - see
// IsPassthroughResponsesForProvider's own comment on the scoping.
func (m *Manager) HasPassthroughResponsesOverride(modelID, credential string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.modelPassthroughResponses.get(modelID, credential) != nil
}

// IsResponsesOnlyForCredential reports whether modelID's upstream only
// accepts the Responses API (responses_only: true in models[]) *on the given
// credential* and must never be sent a /v1/chat/completions request
// directly. No auto-detection: false unless explicitly configured, since
// (unlike PassthroughResponses) there is no reliable way to infer this from
// the model name alone.
//
// Scoped per credential -- same reasoning as GetRealModelNameForCredential:
// the same public alias can be served by several credentials across
// different providers (e.g. an OpenAI deployment that is Responses-API-
// exclusive, and an OpenRouter/Azure credential for the same alias that
// isn't), and only the credential(s) the flag was actually set on should be
// routed through the Responses API conversion.
func (m *Manager) IsResponsesOnlyForCredential(modelID, credential string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if per, ok := m.modelResponsesOnlyPerCred[credential]; ok {
		if v, ok := per[modelID]; ok {
			return v
		}
	}
	return m.modelResponsesOnly[modelID]
}

// IsPassthroughMessagesForProvider reports whether /v1/messages requests for modelID
// on the given provider should be forwarded to the provider's native /v1/messages
// endpoint as-is, instead of the Messages->Chat->Messages round trip.
//
// Priority:
//  1. Explicit config override (passthrough_messages: true/false in models[])
//  2. Provider default: true for Anthropic and for a plain CometAPI credential.
//     Callers pass cred.EffectiveProviderType(), so a CometAPI credential running
//     in openai_proto (ProviderTypeOpenAI) or google_proto (ProviderTypeGemini)
//     mode already reports a non-Anthropic wire protocol here and defaults to
//     false — /v1/messages is converted to that provider's format instead.
//
// Bedrock, Vertex AI and Gemini never pass through: their converters can't send a native
// Messages body nor read their answer as one, so an override can't turn it on for them.
//
// The override is scoped to credential first, then the credential-less entry - the same reasoning as
// IsPassthroughResponsesForProvider: two credentials sharing an alias may need different wire handling.
func (m *Manager) IsPassthroughMessagesForProvider(modelID, credential string, providerType config.ProviderType) bool {
	switch providerType {
	case config.ProviderTypeBedrock, config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		return false
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	if v := m.modelPassthroughMessages.get(modelID, credential); v != nil {
		return *v
	}
	switch providerType {
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI:
		return true
	default:
		return false
	}
}

// SetCredentials sets the credentials for fetching remote models from proxies
func (m *Manager) SetCredentials(credentials []config.CredentialConfig) {
	m.mu.Lock()
	defer m.mu.Unlock()

	previous := make(map[string]config.CredentialConfig, len(m.credentials))
	for _, credential := range m.credentials {
		previous[credential.Name] = credential
	}
	next := append(make([]config.CredentialConfig, 0, len(credentials)), credentials...)
	active := make(map[string]bool, len(next))
	for i := range next {
		active[next[i].Name] = true
		old, ok := previous[next[i].Name]
		if ok && next[i].SameProviderIdentity(old) {
			next[i].ProviderScopes = append([]string(nil), old.ProviderScopes...)
			next[i].ProviderDeniedScopes = append([]string(nil), old.ProviderDeniedScopes...)
			next[i].ProviderScopeExpression = scope.NormalizeExpression(old.ProviderScopeExpression)
			next[i].ProviderScopeKnown = old.ProviderScopeKnown
			continue
		}
		delete(m.remoteModelsCache, next[i].Name)
		if ok && next[i].IsProxyLike() && next[i].ProviderScopeExpression == nil &&
			len(next[i].ProviderScopes) == 0 && len(next[i].ProviderDeniedScopes) == 0 {
			next[i].ProviderScopeExpression = scope.FalseExpression()
		}
	}
	for credentialName := range m.remoteModelsCache {
		if !active[credentialName] {
			delete(m.remoteModelsCache, credentialName)
		}
	}
	m.credentials = next
	m.credentialsConfigured = true
	m.allModels = nil
	m.invalidateAllModelsCachesLocked()
}

// SetModelAliases sets the model alias map (alias -> real model name) this
// router serves from config.yaml's model_alias. It is the effective map
// unless a DB catalog override is active (see ApplyDBModelCatalog in
// model_catalog_override.go), in which case it stays the fallback that
// ClearDBModelCatalogOverride reverts to.
func (m *Manager) SetModelAliases(aliases map[string]string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.staticModelAliases = make(map[string]string, len(aliases))
	for alias, target := range aliases {
		if alias == target {
			m.logger.Warn("Model alias points to itself, skipping", "alias", alias)
			continue
		}
		m.staticModelAliases[alias] = target
		m.logger.Info("Registered model alias", "alias", alias, "target", target)
	}
	m.rebuildModelCatalogLocked()
}

// SetClientModelIDs installs an explicit product boundary between identifiers
// accepted from an ordinary client and internal/provider routing names, from
// config.yaml's client_model_ids. Calling this method with an empty slice
// intentionally creates a deny-all boundary; not calling it preserves the
// legacy inferred model surface. It is the effective boundary unless a DB
// catalog override is active (see ApplyDBModelCatalog in
// model_catalog_override.go), in which case it stays the fallback that
// ClearDBModelCatalogOverride reverts to.
func (m *Manager) SetClientModelIDs(modelIDs []string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.staticClientModelSurfaceConfigured = true
	m.staticClientModelIDs = make([]string, 0, len(modelIDs))
	for _, modelID := range modelIDs {
		if modelID == "" {
			m.logger.Warn("Invalid client model ID, skipping")
			continue
		}
		m.staticClientModelIDs = append(m.staticClientModelIDs, modelID)
	}
	m.rebuildModelCatalogLocked()
}

// SetPublicModelAliases configures client-visible aliases that share the
// deployment identity of an exact LiteLLM public model. This mapping is kept
// separate from model_alias: model_alias translates a routable public model to
// its provider backend, while public_model_alias translates an additional
// client name to that canonical public model. Combining the two maps would
// create cycles for common short backend names (for example
// gpt-4.1 -> openai/gpt-4.1 -> gpt-4.1).
func (m *Manager) SetPublicModelAliases(aliases map[string]string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.staticPublicModelAliases = make(map[string]string, len(aliases))
	for alias, target := range aliases {
		if alias == "" || target == "" || alias == target {
			m.logger.Warn("Invalid public model alias, skipping", "alias", alias, "target", target)
			continue
		}
		m.staticPublicModelAliases[alias] = target
		m.logger.Info("Registered public model alias", "alias", alias, "target", target)
	}
	m.rebuildPublicModelAliasesLocked()
}

// SetDBPublicModelAliases replaces the aliases imported from LiteLLM
// router_settings.model_group_alias. Like a LiteLLM alias they resolve to the target
// group before routing, so both names share the target's credentials, limits and
// balancer state. An alias that names a routable model is ignored (the real model
// wins), and a configured public_model_alias of the same name wins over the DB one.
// It is called on every DB sync, so an unchanged set does nothing.
func (m *Manager) SetDBPublicModelAliases(aliases map[string]string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	next := make(map[string]string, len(aliases))
	for alias, target := range aliases {
		if alias == "" || target == "" || alias == target {
			continue
		}
		if len(m.modelToCredentials[alias]) > 0 {
			m.logger.Debug("DB model group alias ignored: a routable model with that name exists",
				"alias", alias, "target", target)
			continue
		}
		next[alias] = target
	}
	if maps.Equal(next, m.dbPublicModelAliases) {
		return
	}
	for alias, target := range next {
		if previous, ok := m.dbPublicModelAliases[alias]; !ok || previous != target {
			m.logger.Info("Registered DB model group alias", "alias", alias, "target", target)
		}
	}
	for alias := range m.dbPublicModelAliases {
		if _, ok := next[alias]; !ok {
			m.logger.Info("Removed DB model group alias", "alias", alias)
		}
	}
	m.dbPublicModelAliases = next
	m.rebuildPublicModelAliasesLocked()
}

// rebuildPublicModelAliasesLocked recomputes the effective alias map (DB aliases
// overlaid by configured ones) and drops every cache derived from it.
func (m *Manager) rebuildPublicModelAliasesLocked() {
	effective := make(map[string]string, len(m.dbPublicModelAliases)+len(m.staticPublicModelAliases))
	maps.Copy(effective, m.dbPublicModelAliases)
	maps.Copy(effective, m.staticPublicModelAliases)
	m.publicModelAliases = effective
	m.allModels = nil
	m.invalidateAllModelsCachesLocked()
}

// SetAcceptedModelAliases sets the accepted-alias map (hidden from
// discovery) from config.yaml's accepted_model_alias. It is the effective
// map unless a DB catalog override is active (see ApplyDBModelCatalog in
// model_catalog_override.go), in which case it stays the fallback that
// ClearDBModelCatalogOverride reverts to.
func (m *Manager) SetAcceptedModelAliases(aliases map[string]string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.staticAcceptedModelAliases = make(map[string]string, len(aliases))
	for alias, target := range aliases {
		if alias == "" || target == "" || alias == target {
			m.logger.Warn("Invalid accepted model alias, skipping", "alias", alias, "target", target)
			continue
		}
		m.staticAcceptedModelAliases[alias] = target
		m.logger.Info("Registered accepted model alias", "alias", alias, "target", target)
	}
	m.rebuildModelCatalogLocked()
}

// SetExternalModelIDs registers models served outside the inference balancer.
// They remain part of model discovery and organization policy validation but
// never receive credential mappings.
func (m *Manager) SetExternalModelIDs(modelIDs []string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.externalModelIDs = make(map[string]struct{}, len(modelIDs))
	for _, modelID := range modelIDs {
		modelID = strings.TrimSpace(modelID)
		if modelID != "" {
			m.externalModelIDs[modelID] = struct{}{}
		}
	}
	m.allModels = nil
	m.invalidateAllModelsCachesLocked()
}

func (m *Manager) clientAliasTargetLocked(modelID string) (string, bool, bool) {
	publicTarget, publicConfigured := m.publicModelAliases[modelID]
	acceptedTarget, acceptedConfigured := m.acceptedModelAliases[modelID]
	if publicConfigured && acceptedConfigured && publicTarget != acceptedTarget {
		return modelID, true, false
	}
	if publicConfigured {
		return publicTarget, true, true
	}
	if acceptedConfigured {
		return acceptedTarget, true, true
	}
	return modelID, false, true
}

func (m *Manager) IsClientModelIDRoutable(modelID string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if _, external := m.externalModelIDs[modelID]; external {
		return true
	}
	if target, aliased, unambiguous := m.clientAliasTargetLocked(modelID); aliased {
		if !unambiguous || !m.publicModelAliasTargetActiveLocked(target) {
			return false
		}
		if m.clientModelSurfaceConfigured {
			_, allowed := m.clientModelIDs[target]
			return allowed
		}
		return true
	}
	if m.clientModelSurfaceConfigured {
		if _, allowed := m.clientModelIDs[modelID]; !allowed {
			return false
		}
	}
	_, routable := m.clientCanonicalRouteTargetLocked(modelID)
	return routable
}

func (m *Manager) ResolvePublicModelAlias(modelID string) (string, bool, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	target, aliased, unambiguous := m.clientAliasTargetLocked(modelID)
	if !aliased {
		return modelID, false, nil
	}
	if !unambiguous || !m.publicModelAliasTargetActiveLocked(target) {
		return modelID, false, fmt.Errorf("public model alias %q is not routable", modelID)
	}
	return target, true, nil
}

func (m *Manager) clientCanonicalRouteTargetLocked(modelID string) (string, bool) {
	if _, external := m.externalModelIDs[modelID]; external {
		return modelID, true
	}
	if len(m.modelToCredentials[modelID]) > 0 {
		return modelID, true
	}
	target, aliased := m.modelAliases[modelID]
	if aliased && isActiveModelAlias(
		modelID,
		target,
		len(m.modelToCredentials[target]) > 0,
		m.modelAliases,
	) {
		return target, true
	}
	return modelID, false
}

// ResolveAlias resolves a model alias to the real model name.
// Returns the resolved model name and true if it was an alias, or the original name and false otherwise.
func (m *Manager) ResolveAlias(modelID string) (string, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if resolved, ok := m.modelAliases[modelID]; ok {
		return resolved, true
	}
	return modelID, false
}

// isActiveModelAlias is the shared activation rule for catalog projection and
// model-scope equivalence. Routability belongs to the immediate target; alias
// keys are not recursively made routable by another active alias.
func isActiveModelAlias(alias, target string, targetRoutable bool, aliases map[string]string) bool {
	if alias == "" || target == "" || !targetRoutable {
		return false
	}
	configuredTarget, configured := aliases[alias]
	if !configured || configuredTarget != target {
		return false
	}
	return !modelAliasPathHasCycle(alias, aliases)
}

func modelAliasPathHasCycle(start string, aliases map[string]string) bool {
	seen := make(map[string]struct{}, len(aliases))
	current := start
	for {
		if _, repeated := seen[current]; repeated {
			return true
		}
		seen[current] = struct{}{}

		next, isAlias := aliases[current]
		if !isAlias {
			return false
		}
		current = next
	}
}

// modelScopePatternMatch implements LiteLLM's '*' model-scope wildcard while
// treating every other byte literally. This deliberately avoids turning DB
// allowlists into regular expressions.
func modelScopePatternMatch(model, pattern string) bool {
	modelIndex, patternIndex := 0, 0
	starIndex, starModelIndex := -1, 0
	for modelIndex < len(model) {
		if patternIndex < len(pattern) && pattern[patternIndex] != '*' && pattern[patternIndex] == model[modelIndex] {
			modelIndex++
			patternIndex++
			continue
		}
		if patternIndex < len(pattern) && pattern[patternIndex] == '*' {
			starIndex = patternIndex
			starModelIndex = modelIndex
			patternIndex++
			continue
		}
		if starIndex < 0 {
			return false
		}
		patternIndex = starIndex + 1
		starModelIndex++
		modelIndex = starModelIndex
	}
	for patternIndex < len(pattern) && pattern[patternIndex] == '*' {
		patternIndex++
	}
	return patternIndex == len(pattern)
}

func modelScopeEntryAllows(modelID, allowedModelID string) bool {
	if allowedModelID == "*" || allowedModelID == "all-proxy-models" || modelID == allowedModelID {
		return true
	}
	return strings.ContainsRune(allowedModelID, '*') && modelScopePatternMatch(modelID, allowedModelID)
}

func modelScopeProviderPrefix(modelID string) (string, bool) {
	separator := strings.IndexByte(modelID, '/')
	if separator <= 0 {
		return "", false
	}
	prefix := modelID[:separator]
	if prefix == "google" {
		return "vertex_ai", true
	}
	return prefix, true
}

func (m *Manager) liteLLMProviderPrefixForShortModelLocked(modelID string) (string, bool) {
	if len(m.modelToCredentials[modelID]) == 0 {
		return "", false
	}

	prefix := ""
	for publicModel, backendModel := range m.modelAliases {
		if backendModel != modelID {
			continue
		}
		candidate, ok := modelScopeProviderPrefix(publicModel)
		if !ok {
			continue
		}
		if prefix == "" {
			prefix = candidate
			continue
		}
		if prefix != candidate {
			return "", false
		}
	}
	return prefix, prefix != ""
}

func scopeAllowsAnyModelID(modelIDs []string, allowedModelIDs []string) bool {
	for _, modelID := range modelIDs {
		for _, allowedModelID := range allowedModelIDs {
			if modelScopeEntryAllows(modelID, allowedModelID) {
				return true
			}
		}
	}
	return false
}

func scopeAllowsProviderQualifiedWildcard(modelID string, allowedModelIDs []string) bool {
	for _, allowedModelID := range allowedModelIDs {
		// LiteLLM's provider-qualified fallback exists only for wildcard
		// patterns. An exact entry such as openai/gpt-4o-mini must not widen
		// access to the distinct short request ID gpt-4o-mini.
		if strings.ContainsRune(allowedModelID, '*') && modelScopeEntryAllows(modelID, allowedModelID) {
			return true
		}
	}
	return false
}

// IsModelIDAllowedByScope is the shared model-scope predicate for discovery
// and inference. An empty scope means all models, matching LiteLLM semantics.
// A request alias may inherit permission from its configured target, but the
// reverse is forbidden: AIR's internal routing target must not gain permission
// merely because a DB scope contains the client-visible alias.
func (m *Manager) IsModelIDAllowedByScope(modelID string, allowedModelIDs []string) bool {
	if len(allowedModelIDs) == 0 {
		return true
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	requestIDs := []string{modelID}
	if target, isClientAlias, unambiguous := m.clientAliasTargetLocked(modelID); isClientAlias {
		if !unambiguous || !m.publicModelAliasTargetActiveLocked(target) {
			return false
		}
		requestIDs = append(requestIDs, target)
	}
	if target, isAlias := m.modelAliases[modelID]; isAlias && isActiveModelAlias(
		modelID,
		target,
		len(m.modelToCredentials[target]) > 0,
		m.modelAliases,
	) {
		requestIDs = append(requestIDs, target)
	}
	if scopeAllowsAnyModelID(requestIDs, allowedModelIDs) {
		return true
	}

	// LiteLLM also evaluates provider-qualified wildcard patterns for short
	// model IDs. Infer provider identity from the pinned LiteLLM model registry,
	// while requiring unambiguous routing metadata. Unknown IDs, missing
	// credentials and mixed transports all fail closed.
	for _, requestID := range requestIDs {
		if strings.ContainsRune(requestID, '/') {
			continue
		}
		prefix, ok := m.liteLLMProviderPrefixForShortModelLocked(requestID)
		if !ok {
			continue
		}
		if scopeAllowsProviderQualifiedWildcard(prefix+"/"+requestID, allowedModelIDs) {
			return true
		}
	}
	return false
}

// addModelToMaps adds model to credential mapping, avoiding duplicates using sets
func addModelToMaps(
	credentialModels map[string][]string,
	modelToCredentials map[string][]string,
	credentialModelsSet map[string]map[string]bool,
	modelToCredentialsSet map[string]map[string]bool,
	credName, modelName string,
) {
	// Initialize sets if needed
	if credentialModelsSet[credName] == nil {
		credentialModelsSet[credName] = make(map[string]bool)
	}
	if modelToCredentialsSet[modelName] == nil {
		modelToCredentialsSet[modelName] = make(map[string]bool)
	}

	// Add to credentialModels if not present
	if !credentialModelsSet[credName][modelName] {
		credentialModels[credName] = append(credentialModels[credName], modelName)
		credentialModelsSet[credName][modelName] = true
	}

	// Add to modelToCredentials if not present
	if !modelToCredentialsSet[modelName][credName] {
		modelToCredentials[modelName] = append(modelToCredentials[modelName], credName)
		modelToCredentialsSet[modelName][credName] = true
	}
}

// LoadModelsFromConfig loads credential-specific models from static config
// This should be called once during initialization
func (m *Manager) LoadModelsFromConfig(credentials []config.CredentialConfig) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.credentialMappingsReady = true

	if len(m.modelLimits) == 0 {
		m.allModels = nil
		m.invalidateAllModelsCachesLocked()
		m.logger.Debug("No models in config to load")
		return
	}

	// Create map of credential names for validation
	credNames := make(map[string]bool)
	for _, cred := range credentials {
		credNames[cred.Name] = true
	}

	// Create sets for efficient duplicate checking
	credentialModelsSet := make(map[string]map[string]bool)
	modelToCredentialsSet := make(map[string]map[string]bool)

	credentialSpecificCount := 0
	globalModelsCount := 0

	// Process each model from static config
	for modelName, limits := range m.modelLimits {
		for _, limit := range limits {
			if limit.Credential != "" {
				// Model is specific to a credential
				if !credNames[limit.Credential] {
					m.logger.Warn("Model references non-existent credential",
						"model", modelName,
						"credential", limit.Credential,
					)
					continue
				}

				addModelToMaps(
					m.credentialModels,
					m.modelToCredentials,
					credentialModelsSet,
					modelToCredentialsSet,
					limit.Credential,
					modelName,
				)

				credentialSpecificCount++

				m.logger.Debug("Registered credential-specific model",
					"model", modelName,
					"credential", limit.Credential,
				)
			} else {
				// Model is global (no credential specified)
				// Map to all credentials
				for credName := range credNames {
					addModelToMaps(
						m.credentialModels,
						m.modelToCredentials,
						credentialModelsSet,
						modelToCredentialsSet,
						credName,
						modelName,
					)
				}

				globalModelsCount++
				m.logger.Debug("Registered global model mapping",
					"model", modelName,
				)
			}
		}
	}

	// Register non-proxy credentials that have no models with an explicit empty list.
	// HasModel has a fallback "return true" for credentials not present in credentialModels;
	// that fallback is intentional for proxy credentials whose model list is fetched dynamically,
	// but it incorrectly allows non-proxy credentials (e.g. openai_backup with no models:)
	// to match any model when static models are configured for other credentials.
	for _, cred := range credentials {
		if cred.IsProxyLike() {
			continue // proxy/AIR models are fetched dynamically via GetAllModels
		}
		if _, exists := m.credentialModels[cred.Name]; !exists {
			m.credentialModels[cred.Name] = []string{}
			m.logger.Debug("Registered non-proxy credential with no models",
				"credential", cred.Name,
				"type", cred.Type,
			)
		}
	}

	m.logger.Info("Loaded models from config",
		"credential_specific", credentialSpecificCount,
		"global_models", globalModelsCount,
	)
	m.allModels = nil
	m.invalidateAllModelsCachesLocked()
}

// UpdateDBModels atomically replaces DB-sourced model limits and credential mappings.
// Static models (from config.yaml snapshot) are always preserved.
//
// staticCreds is the YAML-only credential list. It is used as the "global" target when a
// model has no specific credential — ensuring that synthetic DB credentials (db-model-*)
// are never accidentally assigned to unrelated global models.
//
// allCreds is the complete list (static + DB) used solely for validating explicit credential
// references (checking that a named credential actually exists).
func (m *Manager) UpdateDBModels(dbModels []config.ModelRPMConfig, staticCreds []config.CredentialConfig, allCreds []config.CredentialConfig) {
	m.mu.Lock()
	defer m.mu.Unlock()

	// 1. Rebuild modelLimits = static snapshot + new DB entries.
	//    Starting from the static snapshot guarantees that removing a DB model never
	//    destroys static limits for a model with the same name.
	newLimits := make(map[string][]ModelLimits, len(m.staticModelLimits)+len(dbModels))
	for k, v := range m.staticModelLimits {
		newLimits[k] = append([]ModelLimits(nil), v...)
	}

	// 2. Rebuild modelRealNames = static snapshot + new DB real names.
	newRealNames := make(map[string]string, len(m.staticModelRealNames)+len(dbModels))
	for k, v := range m.staticModelRealNames {
		newRealNames[k] = v
	}

	// 2b. Rebuild modelRealNamesPerCred = static snapshot + new DB per-credential real names.
	newRealNamesPerCred := make(map[string]map[string]string, len(m.staticModelRealNamesPerCred))
	for cred, names := range m.staticModelRealNamesPerCred {
		snapshot := make(map[string]string, len(names))
		for alias, realName := range names {
			snapshot[alias] = realName
		}
		newRealNamesPerCred[cred] = snapshot
	}

	// 2c. Rebuild modelResponsesOnly/modelResponsesOnlyPerCred = static snapshot + DB
	//     entries (model_info.mode == "responses" in model_table.go). Same reasoning as
	//     the real-name maps above: without this, a DB-sourced model (the primary "AIR
	//     instead of LiteLLM" deployment shape) whose upstream only accepts /v1/responses
	//     never gets converted and every request to it 400s.
	newResponsesOnly := make(map[string]bool, len(m.staticModelResponsesOnly)+len(dbModels))
	for k, v := range m.staticModelResponsesOnly {
		newResponsesOnly[k] = v
	}
	newResponsesOnlyPerCred := make(map[string]map[string]bool, len(m.staticModelResponsesOnlyPerCred))
	for cred, names := range m.staticModelResponsesOnlyPerCred {
		snapshot := make(map[string]bool, len(names))
		for alias, v := range names {
			snapshot[alias] = v
		}
		newResponsesOnlyPerCred[cred] = snapshot
	}

	// 3. Apply DB model data.
	newDBNames := make(map[string]bool, len(dbModels))
	newDefaultParams := make(map[string]map[string]map[string]any)
	for _, dm := range dbModels {
		if len(dm.DefaultParams) > 0 && dm.Credential != "" {
			if newDefaultParams[dm.Credential] == nil {
				newDefaultParams[dm.Credential] = make(map[string]map[string]any)
			}
			newDefaultParams[dm.Credential][dm.Name] = dm.DefaultParams
		}
		newLimits[dm.Name] = append(newLimits[dm.Name], ModelLimits{
			RPM:        dm.RPM,
			TPM:        dm.TPM,
			Weight:     dm.Weight,
			Priority:   dm.Priority,
			Credential: dm.Credential,
		})
		// Only apply DB real name if not already defined in static config.
		// Static YAML takes priority: model_table sync must not override
		// explicitly configured models[].model mappings.
		if dm.Model != "" && dm.Model != dm.Name {
			if dm.Credential != "" {
				staticCred := m.staticModelRealNamesPerCred[dm.Credential]
				if _, isStatic := staticCred[dm.Name]; !isStatic {
					if newRealNamesPerCred[dm.Credential] == nil {
						newRealNamesPerCred[dm.Credential] = make(map[string]string)
					}
					newRealNamesPerCred[dm.Credential][dm.Name] = dm.Model
				}
			} else {
				if _, isStatic := m.staticModelRealNames[dm.Name]; !isStatic {
					newRealNames[dm.Name] = dm.Model
				}
			}
		}
		if dm.ResponsesOnly {
			if dm.Credential != "" {
				if newResponsesOnlyPerCred[dm.Credential] == nil {
					newResponsesOnlyPerCred[dm.Credential] = make(map[string]bool)
				}
				newResponsesOnlyPerCred[dm.Credential][dm.Name] = true
			} else {
				newResponsesOnly[dm.Name] = true
			}
		}
		newDBNames[dm.Name] = true
	}

	// 3b. Rebuild the per-model overrides = static snapshot + DB entries. These are exactly the
	//     fields applyAirModelParams fills from a row's air_* keys (service_tier, the budgets,
	//     drain_upstream_on_abort, the passthrough switches), and before this the proxy's Get*
	//     methods never saw a DB-sourced value: only the config.yaml loop in New() set these maps.
	//     Rebuilding from the snapshot rather than adding on top is what lets a removed DB row go
	//     away again -- the same rule the limits and real-name maps above follow.
	newOverrides := modelOverrides{
		serviceTiers:           copyOverrides(m.staticModelServiceTiers),
		reasoningEffortMaps:    copyOverrides(m.staticModelReasoningEffortMaps),
		messagesReasoning:      copyOverrides(m.staticModelMessagesReasoning),
		loopGates:              copyOverrides(m.staticModelLoopGates), // no DB-sourced loop gate; static only
		responseHeaderTimeouts: copyOverrides(m.staticModelResponseHeaderTimeouts),
		attemptTimeoutBans:     copyOverrides(m.staticModelAttemptTimeoutBans),
		firstTokenTimeouts:     copyOverrides(m.staticModelFirstTokenTimeouts),
		drainUpstreamOnAbort:   copyOverrides(m.staticModelDrainUpstreamOnAbort),
		drainTimeouts:          copyOverrides(m.staticModelDrainTimeouts),
		commitDeadlines:        copyOverrides(m.staticModelCommitDeadlines),
		attemptReserves:        copyOverrides(m.staticModelAttemptReserves),
		passthroughResponses:   copyOverrides(m.staticModelPassthroughResponses),
		passthroughMessages:    copyOverrides(m.staticModelPassthroughMessages),
		audioInputSupport:      copyOverrides(m.staticModelAudioInputSupport),
		videoClientSupport:     copyOverrides(m.staticModelVideoClientSupport),
		videoServerSupport:     copyOverrides(m.staticModelVideoServerSupport),
		webSocketResponses:     maps.Clone(m.staticModelWebSocketResponses),
		realtime:               maps.Clone(m.staticModelRealtime),
		realtimeMaxDuration:    maps.Clone(m.staticModelRealtimeMaxDuration),
		realtimeConflicts:      maps.Clone(m.staticModelRealtimeConflicts),
	}
	for _, dm := range dbModels {
		applyModelOverrides(newOverrides, dm)
	}

	m.modelLimits = newLimits
	m.modelRealNames = newRealNames
	m.modelRealNamesPerCred = newRealNamesPerCred
	m.dbModelNames = newDBNames
	m.modelDefaultParams = newDefaultParams
	newVisionSupport := collectVisionSupport(dbModels)
	for name, supported := range m.staticVisionSupport {
		foldVisionSupport(newVisionSupport, name, supported)
	}
	m.modelVisionSupport = newVisionSupport
	m.modelResponsesOnly = newResponsesOnly
	m.modelResponsesOnlyPerCred = newResponsesOnlyPerCred
	m.modelServiceTiers = newOverrides.serviceTiers
	m.modelReasoningEffortMaps = newOverrides.reasoningEffortMaps
	m.modelMessagesReasoning = newOverrides.messagesReasoning
	m.modelResponseHeaderTimeouts = newOverrides.responseHeaderTimeouts
	m.modelAttemptTimeoutBans = newOverrides.attemptTimeoutBans
	m.modelFirstTokenTimeouts = newOverrides.firstTokenTimeouts
	m.modelDrainUpstreamOnAbort = newOverrides.drainUpstreamOnAbort
	m.modelDrainTimeouts = newOverrides.drainTimeouts
	m.modelCommitDeadlines = newOverrides.commitDeadlines
	m.modelAttemptReserves = newOverrides.attemptReserves
	m.modelLoopGates = newOverrides.loopGates
	m.modelPassthroughResponses = newOverrides.passthroughResponses
	m.modelPassthroughMessages = newOverrides.passthroughMessages
	m.modelAudioInputSupport = newOverrides.audioInputSupport
	m.modelVideoClientSupport = newOverrides.videoClientSupport
	m.modelVideoServerSupport = newOverrides.videoServerSupport
	m.modelWebSocketResponses = newOverrides.webSocketResponses
	m.modelRealtime = newOverrides.realtime
	m.modelRealtimeMaxDuration = newOverrides.realtimeMaxDuration
	m.modelRealtimeConflicts = newOverrides.realtimeConflicts

	// 4. Rebuild ALL credential↔model mappings from the merged modelLimits.
	//    Proxy-fetched entries (from GetAllModels) are discarded but auto-refresh
	//    on the next GetAllModels call (3-second cache).
	//
	//    allCredNames: full set for validating explicit credential references.
	//    staticCredNames: YAML-only set used when a model has no specific credential so
	//    that synthetic DB credentials (db-model-*) are not mapped to unrelated models.
	allCredNames := make(map[string]bool, len(allCreds))
	for _, c := range allCreds {
		allCredNames[c.Name] = true
	}
	staticCredNames := make(map[string]bool, len(staticCreds))
	for _, c := range staticCreds {
		staticCredNames[c.Name] = true
	}
	nonSyntheticCredNames := make(map[string]bool, len(allCreds))
	for _, c := range allCreds {
		if !strings.HasPrefix(c.Name, "db-model-") {
			nonSyntheticCredNames[c.Name] = true
		}
	}

	newCredentialModels := make(map[string][]string)
	newModelToCredentials := make(map[string][]string)
	credentialModelsSet := make(map[string]map[string]bool)
	modelToCredentialsSet := make(map[string]map[string]bool)

	for modelName, limits := range m.modelLimits {
		for _, limit := range limits {
			if limit.Credential != "" {
				if !allCredNames[limit.Credential] {
					m.logger.Warn("Model references unknown credential",
						"model", modelName, "credential", limit.Credential)
					continue
				}
				addModelToMaps(newCredentialModels, newModelToCredentials,
					credentialModelsSet, modelToCredentialsSet,
					limit.Credential, modelName)
			} else {
				// No specific credential: map to YAML-only (static) credentials.
				// If there are no static creds (DB-only setup), map to non-synthetic
				// DB credentials and still avoid db-model-* synthetic ones.
				credTargets := staticCredNames
				if len(credTargets) == 0 {
					credTargets = nonSyntheticCredNames
				}
				for credName := range credTargets {
					addModelToMaps(newCredentialModels, newModelToCredentials,
						credentialModelsSet, modelToCredentialsSet,
						credName, modelName)
				}
			}
		}
	}

	// Register non-proxy credentials with no models — same logic as in LoadModelsFromConfig.
	for _, c := range allCreds {
		if c.IsProxyLike() {
			continue
		}
		if _, exists := newCredentialModels[c.Name]; !exists {
			newCredentialModels[c.Name] = []string{}
		}
	}

	// Preserve proxy credential model entries populated by AddModel/UpdateAllProxyCredentials.
	// Proxy models are not in modelLimits so the rebuild above omits them. Without this,
	// every DB sync cycle wipes dynamically-fetched proxy model data and causes routing gaps
	// until the next UpdateAllProxyCredentials tick.
	for _, c := range allCreds {
		if !c.IsProxyLike() {
			continue
		}
		if oldModels, ok := m.credentialModels[c.Name]; ok && len(oldModels) > 0 {
			newCredentialModels[c.Name] = append([]string(nil), oldModels...)
			// Restore modelToCredentials entries for this proxy credential.
			for _, modelID := range oldModels {
				if modelToCredentialsSet[modelID] == nil {
					modelToCredentialsSet[modelID] = make(map[string]bool)
				}
				if !modelToCredentialsSet[modelID][c.Name] {
					newModelToCredentials[modelID] = append(newModelToCredentials[modelID], c.Name)
					modelToCredentialsSet[modelID][c.Name] = true
				}
			}
		}
	}

	m.credentialModels = newCredentialModels
	m.modelToCredentials = newModelToCredentials
	m.credentialMappingsReady = true

	// 5. Invalidate caches so next GetAllModels rebuilds from the updated modelLimits.
	m.allModels = nil
	m.invalidateAllModelsCachesLocked()

	m.logger.Info("DB model data updated",
		"db_models", len(m.dbModelNames),
		"total_model_limits", len(m.modelLimits),
	)
}

// GetAllModels returns all unique models across all credentials with caching
func (m *Manager) GetAllModels() ModelsResponse {
	// Check cache first (fast path without holding full lock)
	m.mu.RLock()
	if !m.allModelsCache.expiresAt.IsZero() && utils.NowUTC().Before(m.allModelsCache.expiresAt) {
		// Copy response and its Data slice while holding lock to prevent TOCTOU
		// and to avoid sharing the backing array with callers.
		cachedData := append([]Model(nil), m.allModelsCache.response.Data...)
		cachedObject := m.allModelsCache.response.Object
		m.mu.RUnlock()
		m.logger.Debug("Returning cached all models",
			"models_count", len(cachedData),
		)
		return ModelsResponse{Object: cachedObject, Data: cachedData}
	}

	var models []Model
	modelMap := make(map[string]bool)
	allModelsSnapshot := append([]Model(nil), m.allModels...)
	routableModels := make(map[string]struct{}, len(m.modelToCredentials)+len(m.externalModelIDs))
	for modelID, credentialNames := range m.modelToCredentials {
		if len(credentialNames) > 0 {
			routableModels[modelID] = struct{}{}
		}
	}
	for modelID := range m.externalModelIDs {
		routableModels[modelID] = struct{}{}
	}
	credentialMappingsReady := m.credentialMappingsReady
	// Add static models first (configured in model_limits)
	if len(m.modelLimits) > 0 {
		models = make([]Model, 0, len(m.modelLimits)+len(allModelsSnapshot))
		for modelName := range m.modelLimits {
			if credentialMappingsReady {
				if _, routable := routableModels[modelName]; !routable {
					continue
				}
			}
			models = append(models, Model{
				ID:      modelName,
				Object:  "model",
				Created: converterutil.GetCurrentTimestamp(),
				OwnedBy: "system",
			})
			modelMap[modelName] = true
		}
	} else {
		models = make([]Model, 0, len(allModelsSnapshot))
	}
	// Also add models from credential config (allModels)
	for _, model := range allModelsSnapshot {
		if credentialMappingsReady {
			if _, routable := routableModels[model.ID]; !routable {
				continue
			}
		}
		if !modelMap[model.ID] {
			models = append(models, model)
			modelMap[model.ID] = true
		}
	}

	// Make a copy of credentials for fetching remote models
	credentials := make([]config.CredentialConfig, len(m.credentials))
	copy(credentials, m.credentials)

	m.mu.RUnlock()

	// Add models from proxy credentials only (not from other provider types)
	modelUpdates := make(map[string][]string) // model -> credentials to add
	successfullyFetched := make(map[string]bool)
	for _, cred := range credentials {
		// Skip non-remote-router credentials - we only fetch models from proxy/AIR credentials.
		if !cred.IsProxyLike() {
			m.logger.Debug("Skipping model fetch for non-proxy-like credential",
				"credential", cred.Name,
				"type", cred.Type,
			)
			continue
		}

		m.logger.Debug("Fetching models from proxy credential",
			"credential", cred.Name,
		)
		remoteModels, err := m.GetRemoteModelsWithError(context.Background(), &cred)
		if err != nil {
			m.logger.Warn("Failed to fetch models from proxy during full model list refresh",
				"credential", cred.Name,
				"error", err,
			)
			continue
		}
		successfullyFetched[cred.Name] = true
		m.logger.Debug("Got models from proxy",
			"credential", cred.Name,
			"remote_models_count", len(remoteModels),
			"current_total", len(models),
		)
		added := 0
		for _, model := range remoteModels {
			// Always record credential→model mapping for ALL credentials that support this model
			// (not just the first one that returned it)
			modelUpdates[model.ID] = append(modelUpdates[model.ID], cred.Name)
			routableModels[model.ID] = struct{}{}
			if !modelMap[model.ID] {
				models = append(models, model)
				modelMap[model.ID] = true
				added++
			}
		}
		m.logger.Debug("Processed proxy models",
			"credential", cred.Name,
			"added", added,
			"duplicates", len(remoteModels)-added,
			"total_now", len(models),
		)
	}

	// Keep the routable/discovered IDs internally. Public projection is applied
	// only after the refreshed credential mappings are installed under the lock;
	// doing it earlier lets the reconciliation step re-introduce backend IDs.
	internalModels := append([]Model(nil), models...)
	response := ModelsResponse{Object: "list", Data: internalModels}

	// Update cache and modelToCredentials atomically
	m.mu.Lock()
	defer m.mu.Unlock()

	// Replace mappings only for proxy credentials whose refresh succeeded.
	// Failed fetches retain their previous mappings to avoid transient false denies.
	if len(successfullyFetched) > 0 {
		for modelID, creds := range m.modelToCredentials {
			kept := make([]string, 0, len(creds))
			for _, credential := range creds {
				if !successfullyFetched[credential] {
					kept = append(kept, credential)
				}
			}
			if len(kept) == 0 {
				delete(m.modelToCredentials, modelID)
			} else {
				m.modelToCredentials[modelID] = kept
			}
		}
	}
	for modelID, creds := range modelUpdates {
		m.modelToCredentials[modelID] = append(m.modelToCredentials[modelID], creds...)
	}

	currentCredentials := make(map[string]bool, len(m.credentials))
	for _, credential := range m.credentials {
		currentCredentials[credential.Name] = true
	}
	if !m.credentialsConfigured {
		// LoadModelsFromConfig is also a supported standalone initialization
		// path in embedders/tests. In that mode the mapping itself is the only
		// authoritative credential inventory.
		for credentialName := range m.credentialModels {
			currentCredentials[credentialName] = true
		}
	}
	internalResponse := m.currentModelsLocked(response, currentCredentials)
	internalModels = internalResponse.Data
	response = internalResponse

	// Cache a copy so the cached backing array is independent from the returned response.
	m.allModelsCache = allModelsCache{
		response: ModelsResponse{
			Object: response.Object,
			Data:   append([]Model(nil), response.Data...),
		},
		expiresAt: utils.NowUTC().Add(allModelsCacheTTL),
	}
	m.allModels = append([]Model(nil), internalModels...)
	m.invalidateScopedAllModelsCacheLocked()

	return response
}

func (m *Manager) GetClientModels() ModelsResponse {
	response := m.GetAllModels()
	m.mu.RLock()
	defer m.mu.RUnlock()
	response.Data = m.projectClientModelCatalogLocked(response.Data)
	return response
}

func (m *Manager) GetAllModelsScoped(visibility scope.Context) ModelsResponse {
	if response, ok := m.getCachedScopedAllModels(visibility); ok {
		return response
	}
	response := m.getAllModelsScoped(visibility)

	m.mu.Lock()
	defer m.mu.Unlock()

	visibleCreds := m.visibleCredentialNamesLocked(visibility)
	response = m.currentModelsLocked(response, visibleCreds)
	filtered := make([]Model, 0, len(response.Data))
	for _, model := range response.Data {
		if m.modelVisibleLocked(model.ID, visibleCreds, visibility) {
			filtered = append(filtered, model)
		}
	}
	scopedResponse := ModelsResponse{
		Object: response.Object,
		Data:   m.projectClientModelCatalogLocked(filtered),
	}
	m.scopedAllModelsCache.Add(m.scopedAllModelsCacheKeyLocked(visibility), allModelsCache{
		response:  copyModelsResponse(scopedResponse),
		expiresAt: utils.NowUTC().Add(allModelsCacheTTL),
	})
	return scopedResponse
}

func (m *Manager) getCachedScopedAllModels(visibility scope.Context) (ModelsResponse, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	cacheKey := m.scopedAllModelsCacheKeyLocked(visibility)
	cached, ok := m.scopedAllModelsCache.Get(cacheKey)
	if !ok || cached.expiresAt.IsZero() || !utils.NowUTC().Before(cached.expiresAt) {
		if ok {
			m.scopedAllModelsCache.Remove(cacheKey)
		}
		return ModelsResponse{}, false
	}
	return copyModelsResponse(cached.response), true
}

func (m *Manager) scopedAllModelsCacheKeyLocked(visibility scope.Context) string {
	credentialNames := make([]string, 0, len(m.credentials))
	for _, cred := range m.credentials {
		if cred.VisibleTo(visibility) {
			credentialNames = append(credentialNames, cred.Name)
		}
	}
	slices.Sort(credentialNames)
	return visibility.Key() + "|c:" + strings.Join(credentialNames, "\x00")
}

func copyModelsResponse(response ModelsResponse) ModelsResponse {
	return ModelsResponse{
		Object: response.Object,
		Data:   append([]Model(nil), response.Data...),
	}
}

func newScopedAllModelsCache() *lru.Cache[string, allModelsCache] {
	cache, err := lru.New[string, allModelsCache](scopedAllModelsCacheSize)
	if err != nil {
		panic(fmt.Sprintf("models: failed to create scoped models cache: %v", err))
	}
	return cache
}

func (m *Manager) invalidateScopedAllModelsCacheLocked() {
	m.scopedAllModelsCache.Purge()
}

func (m *Manager) currentModelsLocked(response ModelsResponse, visibleCredentials map[string]bool) ModelsResponse {
	metadata := make(map[string]Model, len(response.Data)+len(m.allModels))
	for _, model := range m.allModels {
		if model.ID != "" {
			metadata[model.ID] = model
		}
	}
	for _, model := range response.Data {
		if model.ID != "" {
			metadata[model.ID] = model
		}
	}
	candidateIDs := make(map[string]struct{}, len(metadata))
	appendCandidate := func(modelID string) {
		if modelID == "" {
			return
		}
		if m.credentialMappingsReady {
			visible := false
			for _, credentialName := range m.modelToCredentials[modelID] {
				if visibleCredentials[credentialName] {
					visible = true
					break
				}
			}
			if !visible {
				return
			}
		}
		candidateIDs[modelID] = struct{}{}
	}
	for modelID := range m.modelLimits {
		appendCandidate(modelID)
	}
	for _, model := range m.allModels {
		appendCandidate(model.ID)
	}
	for credentialName := range visibleCredentials {
		for _, modelID := range m.credentialModels[credentialName] {
			appendCandidate(modelID)
		}
	}
	modelIDs := make([]string, 0, len(candidateIDs))
	for modelID := range candidateIDs {
		modelIDs = append(modelIDs, modelID)
	}
	slices.Sort(modelIDs)
	models := make([]Model, 0, len(modelIDs))
	for _, modelID := range modelIDs {
		model, ok := metadata[modelID]
		if !ok {
			model = Model{ID: modelID, Object: "model", Created: converterutil.GetCurrentTimestamp(), OwnedBy: "system"}
		}
		models = append(models, model)
	}
	return ModelsResponse{Object: response.Object, Data: models}
}

// projectClientModelCatalogLocked is the single public boundary used by both
// unscoped and key-scoped discovery. Its input must already contain only
// internal models visible through the selected credentials/scopes.
func (m *Manager) projectClientModelCatalogLocked(internalModels []Model) []Model {
	activePublicAliases := make(map[string]string, len(m.publicModelAliases))
	for alias, target := range m.publicModelAliases {
		if m.publicModelAliasTargetActiveLocked(target) {
			activePublicAliases[alias] = target
		}
	}
	var models []Model
	if m.clientModelSurfaceConfigured {
		clientModelIDs := make(map[string]struct{}, len(m.clientModelIDs))
		for modelID := range m.clientModelIDs {
			clientModelIDs[modelID] = struct{}{}
		}
		models = projectConfiguredClientModelCatalog(
			internalModels,
			clientModelIDs,
			m.modelAliases,
			activePublicAliases,
		)
	} else {
		models = projectPublicModelCatalog(internalModels, m.modelAliases)
		models = projectCanonicalPublicAliases(models, activePublicAliases)
	}
	return hideAcceptedModelAliases(models, m.acceptedModelAliases)
}

func hideAcceptedModelAliases(models []Model, aliases map[string]string) []Model {
	if len(aliases) == 0 {
		return models
	}
	visible := make([]Model, 0, len(models))
	for _, model := range models {
		if _, hidden := aliases[model.ID]; !hidden {
			visible = append(visible, model)
		}
	}
	return visible
}

func (m *Manager) invalidateAllModelsCachesLocked() {
	m.allModelsCache = allModelsCache{}
	m.invalidateScopedAllModelsCacheLocked()
}

func (m *Manager) getAllModelsScoped(visibility scope.Context) ModelsResponse {
	m.mu.RLock()

	var models []Model
	modelMap := make(map[string]bool)
	allModelsSnapshot := append([]Model(nil), m.allModels...)
	if len(m.modelLimits) > 0 {
		models = make([]Model, 0, len(m.modelLimits)+len(allModelsSnapshot))
		for modelName := range m.modelLimits {
			models = append(models, Model{
				ID:      modelName,
				Object:  "model",
				Created: converterutil.GetCurrentTimestamp(),
				OwnedBy: "system",
			})
			modelMap[modelName] = true
		}
	} else {
		models = make([]Model, 0, len(allModelsSnapshot))
	}
	for _, model := range allModelsSnapshot {
		if !modelMap[model.ID] {
			models = append(models, model)
			modelMap[model.ID] = true
		}
	}

	credentials := make([]config.CredentialConfig, 0, len(m.credentials))
	for _, cred := range m.credentials {
		if cred.VisibleTo(visibility) {
			credentials = append(credentials, cred)
		}
	}

	m.mu.RUnlock()

	for _, cred := range credentials {
		if !cred.IsProxyLike() {
			continue
		}
		remoteModels, err := m.GetRemoteModelsWithError(context.Background(), &cred)
		if err != nil {
			m.logger.Warn("Failed to fetch models from visible proxy during scoped model list refresh",
				"credential", cred.Name,
				"error", err,
			)
			continue
		}
		for _, model := range remoteModels {
			if !modelMap[model.ID] {
				models = append(models, model)
				modelMap[model.ID] = true
			}
		}
	}

	return ModelsResponse{Object: "list", Data: models}
}

// projectConfiguredClientModelCatalog emits only configured client IDs and active public aliases.
func projectConfiguredClientModelCatalog(
	internalModels []Model,
	clientModelIDs map[string]struct{},
	modelAliases map[string]string,
	publicModelAliases map[string]string,
) []Model {
	internalByID := make(map[string]Model, len(internalModels))
	availableTargets := make(map[string]struct{}, len(internalModels))
	for _, model := range internalModels {
		if model.ID == "" {
			continue
		}
		if _, exists := internalByID[model.ID]; !exists {
			internalByID[model.ID] = model
			availableTargets[model.ID] = struct{}{}
		}
	}
	activeAliases := activePublicModelAliases(availableTargets, modelAliases)
	publicByID := make(map[string]Model, len(clientModelIDs)+len(publicModelAliases))
	for modelID := range clientModelIDs {
		model, direct := internalByID[modelID]
		if !direct {
			target, active := activeAliases[modelID]
			if !active {
				continue
			}
			model = internalByID[target]
		}
		model.ID = modelID
		publicByID[modelID] = model
	}
	for alias, target := range publicModelAliases {
		targetModel, targetVisible := publicByID[target]
		if !targetVisible {
			continue
		}
		targetModel.ID = alias
		publicByID[alias] = targetModel
	}
	result := make([]Model, 0, len(publicByID))
	for _, model := range publicByID {
		result = append(result, model)
	}
	slices.SortFunc(result, func(left, right Model) int {
		return strings.Compare(left.ID, right.ID)
	})
	return result
}

func projectCanonicalPublicAliases(models []Model, aliases map[string]string) []Model {
	byID := make(map[string]Model, len(models)+len(aliases))
	for _, model := range models {
		if model.ID != "" {
			byID[model.ID] = model
		}
	}
	for alias, target := range aliases {
		if alias == "" || target == "" {
			continue
		}
		targetModel, targetVisible := byID[target]
		if !targetVisible {
			continue
		}
		if _, alreadyVisible := byID[alias]; alreadyVisible {
			continue
		}
		targetModel.ID = alias
		byID[alias] = targetModel
	}
	result := make([]Model, 0, len(byID))
	for _, model := range byID {
		result = append(result, model)
	}
	slices.SortFunc(result, func(left, right Model) int {
		return strings.Compare(left.ID, right.ID)
	})
	return result
}

// projectPublicModelCatalog augments routable model IDs with configured public
// aliases. Targets remain visible because LiteLLM exposes both a configured
// public model and its accepted short alias. Orphan aliases are ignored, so an
// alias cannot make an unrelated/unroutable model visible.
func projectPublicModelCatalog(internalModels []Model, aliases map[string]string) []Model {
	internalByID := make(map[string]Model, len(internalModels))
	availableTargets := make(map[string]struct{}, len(internalModels))
	for _, model := range internalModels {
		if model.ID == "" {
			continue
		}
		if _, exists := internalByID[model.ID]; !exists {
			internalByID[model.ID] = model
			availableTargets[model.ID] = struct{}{}
		}
	}

	activeAliases := activePublicModelAliases(availableTargets, aliases)

	publicByID := make(map[string]Model, len(internalByID)+len(aliases))
	for id, model := range internalByID {
		publicByID[id] = model
	}
	for alias, target := range activeAliases {
		targetModel := internalByID[target]
		targetModel.ID = alias
		publicByID[alias] = targetModel
	}

	publicModels := make([]Model, 0, len(publicByID))
	for _, model := range publicByID {
		publicModels = append(publicModels, model)
	}
	slices.SortFunc(publicModels, func(left, right Model) int {
		return strings.Compare(left.ID, right.ID)
	})
	return publicModels
}

// activePublicModelAliases applies the shared public-catalog rule used by both
// /v1/models variants: empty/orphan aliases are ignored, and only aliases for
// already-routable targets are activated.
func activePublicModelAliases(availableTargets map[string]struct{}, aliases map[string]string) map[string]string {
	activeAliases := make(map[string]string, len(aliases))
	for alias, target := range aliases {
		_, targetRoutable := availableTargets[target]
		if !isActiveModelAlias(alias, target, targetRoutable, aliases) {
			continue
		}
		activeAliases[alias] = target
	}
	return activeAliases
}

// GetCredentialsForModel returns list of credential names that support the given model
// Works with both fetched models (when enabled=true) and config-loaded models (when enabled=false)
func (m *Manager) GetCredentialsForModel(modelID string) []string {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Check modelToCredentials map (populated by both loadModelsFromConfig and FetchModels)
	creds, ok := m.modelToCredentials[modelID]
	if !ok {
		return nil
	}

	// Return a copy to avoid race conditions
	result := make([]string, len(creds))
	copy(result, creds)
	return result
}

// hasModelInCredentials checks if modelID is assigned to credentialName in modelToCredentials map
func hasModelInCredentials(modelToCredentials map[string][]string, modelID, credentialName string) (bool, bool) {
	creds, modelExists := modelToCredentials[modelID]
	if !modelExists {
		return false, false // Model doesn't exist in map
	}

	for _, cred := range creds {
		if cred == credentialName {
			return true, true // Model exists and credential matches
		}
	}

	return false, true // Model exists but credential doesn't match
}

// HasModel checks if a credential supports a specific model
func (m *Manager) HasModel(credentialName, modelID string) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.hasModelLocked(credentialName, modelID)
}

func (m *Manager) HasModelScoped(credentialName, modelID string, visibility scope.Context) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if !m.hasModelLocked(credentialName, modelID) {
		return false
	}
	return m.modelScopeAllowsLocked(modelID, credentialName, visibility)
}

func (m *Manager) GetModelScopeExpressionForCredential(modelID, credentialName string) *scope.Expression {
	m.mu.RLock()
	defer m.mu.RUnlock()

	metadata, ok := m.dynamicModelScopes[modelID][credentialName]
	if !ok {
		return nil
	}
	if metadata.ScopeExpression != nil {
		return scope.NormalizeExpression(metadata.ScopeExpression)
	}
	return scope.FromScopes(metadata.Scopes, metadata.DeniedScopes)
}

func (m *Manager) hasModelLocked(credentialName, modelID string) bool {
	// Check modelToCredentials map
	hasModel, modelExists := hasModelInCredentials(m.modelToCredentials, modelID, credentialName)
	if hasModel {
		return true
	}
	if modelExists {
		// Model exists but not for this credential
		return false
	}

	// Model not found in modelToCredentials
	// Check if we have any models configured
	hasStaticModels := len(m.modelLimits) > 0
	credentialExists := false

	// Check credentialModels map
	if models, ok := m.credentialModels[credentialName]; ok {
		credentialExists = true
		for _, model := range models {
			if model == modelID {
				return true
			}
		}
		// Credential has a non-empty registered model list (static or dynamic via AddModel)
		// but the requested model isn't in it — deny authoritatively.
		if len(models) > 0 {
			return false
		}
		// len==0: credential was registered with an explicit empty list (non-proxy cred with
		// no model config); fall through to the hasStaticModels check below.
	}

	// If we have static models configured and credential exists but model not found - deny
	if hasStaticModels && credentialExists {
		return false
	}

	// If credential doesn't exist, allow (fallback behavior)
	// If no models configured, allow all (fallback behavior)
	return true
}

// AddModel adds a model to the credential mapping (used for dynamically loaded models from proxy)
func (m *Manager) AddModel(credentialName, modelID string) {
	m.mu.Lock()
	defer m.mu.Unlock()

	// Add to credentialModels
	if !m.contains(m.credentialModels[credentialName], modelID) {
		m.credentialModels[credentialName] = append(m.credentialModels[credentialName], modelID)
	}

	// Add to modelToCredentials
	if !m.contains(m.modelToCredentials[modelID], credentialName) {
		m.modelToCredentials[modelID] = append(m.modelToCredentials[modelID], credentialName)
	}
	m.credentialMappingsReady = true
	m.invalidateScopedAllModelsCacheLocked()
}

// ReplaceModelsForCredential replaces the dynamic proxy-discovered model list
// for a credential with a fresh upstream snapshot. Static/DB model mappings are
// preserved so explicit local configuration still takes precedence.
func (m *Manager) ReplaceModelsForCredential(credentialName string, modelIDs []string) {
	if credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.replaceModelsForCredentialLocked(credentialName, modelIDs)
}

func (m *Manager) replaceModelsForCredentialLocked(credentialName string, modelIDs []string) {
	desiredSet := make(map[string]bool, len(modelIDs))
	desired := make([]string, 0, len(modelIDs))
	for _, modelID := range modelIDs {
		if modelID == "" || desiredSet[modelID] {
			continue
		}
		desiredSet[modelID] = true
		desired = append(desired, modelID)
	}

	configured := make([]string, 0)
	for modelID := range m.modelLimits {
		if desiredSet[modelID] || !m.isConfiguredForCredentialLocked(modelID, credentialName) {
			continue
		}
		configured = append(configured, modelID)
	}
	slices.Sort(configured)

	replacement := append([]string(nil), desired...)
	replacement = append(replacement, configured...)
	m.credentialModels[credentialName] = replacement

	for modelID, creds := range m.modelToCredentials {
		kept := creds[:0]
		for _, cred := range creds {
			if cred != credentialName {
				kept = append(kept, cred)
			}
		}
		if len(kept) == 0 {
			delete(m.modelToCredentials, modelID)
		} else {
			m.modelToCredentials[modelID] = kept
		}
	}

	for _, modelID := range replacement {
		if !m.contains(m.modelToCredentials[modelID], credentialName) {
			m.modelToCredentials[modelID] = append(m.modelToCredentials[modelID], credentialName)
		}
	}
	m.credentialMappingsReady = true

	m.allModels = nil
	m.invalidateAllModelsCachesLocked()
}

// SetModelWeightForCredential stores a dynamic model-level weight learned from a proxy
// upstream. Static config/DB model weights still take precedence when present.
func (m *Manager) SetModelWeightForCredential(modelID, credentialName string, weight int) {
	if modelID == "" || credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if weight <= 0 {
		if weights, ok := m.dynamicModelWeights[modelID]; ok {
			delete(weights, credentialName)
			if len(weights) == 0 {
				delete(m.dynamicModelWeights, modelID)
			}
		}
		return
	}

	if m.dynamicModelWeights[modelID] == nil {
		m.dynamicModelWeights[modelID] = make(map[string]int)
	}
	m.dynamicModelWeights[modelID][credentialName] = weight
}

// ReplaceModelWeightsForCredential replaces all dynamic health-derived weights
// for a credential with a fresh upstream snapshot.
func (m *Manager) ReplaceModelWeightsForCredential(credentialName string, weights map[string]int) {
	if credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.replaceModelWeightsForCredentialLocked(credentialName, weights)
}

func (m *Manager) replaceModelWeightsForCredentialLocked(credentialName string, weights map[string]int) {
	for modelID, credentialWeights := range m.dynamicModelWeights {
		delete(credentialWeights, credentialName)
		if len(credentialWeights) == 0 {
			delete(m.dynamicModelWeights, modelID)
		}
	}

	for modelID, weight := range weights {
		if modelID == "" || weight <= 0 {
			continue
		}
		if m.dynamicModelWeights[modelID] == nil {
			m.dynamicModelWeights[modelID] = make(map[string]int)
		}
		m.dynamicModelWeights[modelID][credentialName] = weight
	}
}

// SetModelPriorityForCredential stores a dynamic model-level priority learned from a
// proxy upstream's /health response (see EffectiveHealthPriority /
// updateModelLimits in internal/proxy/remote.go). The static config/DB override for the
// same pair is a separate channel (GetConfiguredModelPriorityForCredential, read from
// ModelLimits), and the balancer applies the learned value first — a proxy/AIR
// credential's tier reflects the upstream node it fronts, so a configured model priority
// is ignored for proxy/AIR credentials.
func (m *Manager) SetModelPriorityForCredential(modelID, credentialName string, priority int) {
	if modelID == "" || credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	// This per-key setter (no production caller today — the poller uses
	// ReplaceModelPrioritiesForCredential, which DOES store a learned 0) keeps its
	// historical "<= 0 clears the entry" behavior: without a companion "unset" call there
	// is no other way to drop a stale entry through this path. Callers that need to tell
	// "learned 0" from "nothing learned" use LearnedModelPriorityForCredential.
	if priority <= 0 {
		if priorities, ok := m.dynamicModelPriorities[modelID]; ok {
			delete(priorities, credentialName)
			if len(priorities) == 0 {
				delete(m.dynamicModelPriorities, modelID)
			}
		}
		return
	}

	if m.dynamicModelPriorities[modelID] == nil {
		m.dynamicModelPriorities[modelID] = make(map[string]int)
	}
	m.dynamicModelPriorities[modelID][credentialName] = priority
}

// ReplaceModelPrioritiesForCredential replaces all dynamic health-derived priorities
// for a credential with a fresh upstream snapshot. A learned priority of 0 (the upstream
// serves the model in its best group) is a real, authoritative value and IS stored —
// only a missing entry means "nothing learned" (read back via
// LearnedModelPriorityForCredential's ok flag).
func (m *Manager) ReplaceModelPrioritiesForCredential(credentialName string, priorities map[string]int) {
	if credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.replaceModelPrioritiesForCredentialLocked(credentialName, priorities)
}

func (m *Manager) replaceModelPrioritiesForCredentialLocked(credentialName string, priorities map[string]int) {
	for modelID, credentialPriorities := range m.dynamicModelPriorities {
		delete(credentialPriorities, credentialName)
		if len(credentialPriorities) == 0 {
			delete(m.dynamicModelPriorities, modelID)
		}
	}

	for modelID, priority := range priorities {
		// priority 0 is a real learned value (best group) and is kept — only a genuinely
		// invalid negative priority is dropped. "Nothing learned" is the absence of an
		// entry, not a zero.
		if modelID == "" || priority < 0 {
			continue
		}
		if m.dynamicModelPriorities[modelID] == nil {
			m.dynamicModelPriorities[modelID] = make(map[string]int)
		}
		m.dynamicModelPriorities[modelID][credentialName] = priority
	}
}

// ReplaceModelPriorityTiersForCredential replaces the per-priority-tier breakdown a
// proxy/AIR credential learned from its upstream /health with a fresh snapshot. The
// balancer expands a proxy credential into one candidate per tier (each its own primary
// priority group + local cumulative-capacity gate); Design B, review_158 item 3.
func (m *Manager) ReplaceModelPriorityTiersForCredential(credentialName string, tiers map[string][]httputil.ModelPriorityTier) {
	if credentialName == "" {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.replaceModelPriorityTiersForCredentialLocked(credentialName, tiers)
}

func (m *Manager) replaceModelPriorityTiersForCredentialLocked(credentialName string, tiers map[string][]httputil.ModelPriorityTier) {
	for modelID, credTiers := range m.dynamicModelPriorityTiers {
		delete(credTiers, credentialName)
		if len(credTiers) == 0 {
			delete(m.dynamicModelPriorityTiers, modelID)
		}
	}

	for modelID, list := range tiers {
		if modelID == "" || len(list) == 0 {
			continue
		}
		cp := make([]httputil.ModelPriorityTier, len(list))
		copy(cp, list)
		if m.dynamicModelPriorityTiers[modelID] == nil {
			m.dynamicModelPriorityTiers[modelID] = make(map[string][]httputil.ModelPriorityTier)
		}
		m.dynamicModelPriorityTiers[modelID][credentialName] = cp
	}
}

// GetModelPriorityTiersForCredential returns the learned per-priority-tier breakdown for
// a (model, proxy/AIR credential) pair, sorted ascending by priority, or nil when none
// has been learned (the caller then treats the credential as a single implicit tier from
// its scalar priority). The returned slice is a copy — safe for the caller to hold.
//
// The stored slice is already sorted ascending by priority at build time
// (proxy.buildModelPriorityTiers), so this only needs to copy for isolation, not re-sort.
func (m *Manager) GetModelPriorityTiersForCredential(modelID, credentialName string) []httputil.ModelPriorityTier {
	m.mu.RLock()
	defer m.mu.RUnlock()
	byCred, ok := m.dynamicModelPriorityTiers[modelID]
	if !ok {
		return nil
	}
	list, ok := byCred[credentialName]
	if !ok || len(list) == 0 {
		return nil
	}
	cp := make([]httputil.ModelPriorityTier, len(list))
	copy(cp, list)
	return cp
}

// SetModelSourceCredentialForCredential stores which real (leaf) credential is
// actually serving a model behind a proxy/AIR credential, learned from that
// upstream's own /health response (ModelHealthStats.Credential there). Purely
// for display (e.g. the webui showing "mock2" instead of "router2" in the
// credential column) — it never feeds routing decisions.
func (m *Manager) SetModelSourceCredentialForCredential(modelID, credentialName, sourceCredential string) {
	if modelID == "" || credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	if sourceCredential == "" {
		if creds, ok := m.dynamicModelSourceCreds[modelID]; ok {
			delete(creds, credentialName)
			if len(creds) == 0 {
				delete(m.dynamicModelSourceCreds, modelID)
			}
		}
		return
	}

	if m.dynamicModelSourceCreds[modelID] == nil {
		m.dynamicModelSourceCreds[modelID] = make(map[string]string)
	}
	m.dynamicModelSourceCreds[modelID][credentialName] = sourceCredential
}

// ReplaceModelSourceCredentialsForCredential replaces all dynamic health-derived
// source-credential names for a credential with a fresh upstream snapshot.
func (m *Manager) ReplaceModelSourceCredentialsForCredential(credentialName string, sourceCredentials map[string]string) {
	if credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	for modelID, creds := range m.dynamicModelSourceCreds {
		delete(creds, credentialName)
		if len(creds) == 0 {
			delete(m.dynamicModelSourceCreds, modelID)
		}
	}

	for modelID, sourceCredential := range sourceCredentials {
		if modelID == "" || sourceCredential == "" {
			continue
		}
		if m.dynamicModelSourceCreds[modelID] == nil {
			m.dynamicModelSourceCreds[modelID] = make(map[string]string)
		}
		m.dynamicModelSourceCreds[modelID][credentialName] = sourceCredential
	}
}

// GetModelSourceCredentialForCredential returns the real upstream credential name
// learned for a (model, local credential) pair, or "" when nothing was learned
// (e.g. credentialName isn't proxy-like, or no /health poll has landed yet).
func (m *Manager) GetModelSourceCredentialForCredential(modelID, credentialName string) string {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if creds, ok := m.dynamicModelSourceCreds[modelID]; ok {
		return creds[credentialName]
	}
	return ""
}

func (m *Manager) ReplaceModelScopesForCredential(credentialName string, scopes map[string]ScopeMetadata) {
	if credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.replaceModelScopesForCredentialLocked(credentialName, scopes)
}

func (m *Manager) replaceModelScopesForCredentialLocked(credentialName string, scopes map[string]ScopeMetadata) {
	for modelID, credentialScopes := range m.dynamicModelScopes {
		delete(credentialScopes, credentialName)
		if len(credentialScopes) == 0 {
			delete(m.dynamicModelScopes, modelID)
		}
	}

	for modelID, metadata := range scopes {
		if modelID == "" {
			continue
		}
		metadata.Scopes = scope.NormalizeList(metadata.Scopes)
		metadata.DeniedScopes = scope.NormalizeList(metadata.DeniedScopes)
		metadata.ScopeExpression = scope.NormalizeExpression(metadata.ScopeExpression)
		if len(metadata.Scopes) == 0 && len(metadata.DeniedScopes) == 0 && metadata.ScopeExpression == nil {
			continue
		}
		if m.dynamicModelScopes[modelID] == nil {
			m.dynamicModelScopes[modelID] = make(map[string]ScopeMetadata)
		}
		m.dynamicModelScopes[modelID][credentialName] = metadata
	}
	m.invalidateScopedAllModelsCacheLocked()
}

func (m *Manager) UpdateProviderScopesForCredential(credentialName string, metadata ScopeMetadata) {
	if credentialName == "" {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.updateProviderScopesForCredentialLocked(credentialName, metadata, true)
}

func (m *Manager) updateProviderScopesForCredentialLocked(credentialName string, metadata ScopeMetadata, known bool) {
	for i := range m.credentials {
		if m.credentials[i].Name != credentialName {
			continue
		}
		m.credentials[i].ProviderScopes = scope.NormalizeList(metadata.Scopes)
		m.credentials[i].ProviderDeniedScopes = scope.NormalizeList(metadata.DeniedScopes)
		m.credentials[i].ProviderScopeExpression = scope.NormalizeExpression(metadata.ScopeExpression)
		m.credentials[i].ProviderScopeKnown = known
		m.invalidateScopedAllModelsCacheLocked()
		return
	}
}

// CopyProviderScopeMetadata copies learned scope metadata into a credential snapshot.
func (m *Manager) CopyProviderScopeMetadata(cred *config.CredentialConfig) bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	for i := range m.credentials {
		current := &m.credentials[i]
		if current.Name != cred.Name || !cred.SameProviderIdentity(*current) {
			continue
		}
		cred.ProviderScopes = append([]string(nil), current.ProviderScopes...)
		cred.ProviderDeniedScopes = append([]string(nil), current.ProviderDeniedScopes...)
		cred.ProviderScopeExpression = scope.NormalizeExpression(current.ProviderScopeExpression)
		cred.ProviderScopeKnown = current.ProviderScopeKnown
		return true
	}
	return false
}

func (m *Manager) applyRemoteScopeSnapshot(
	cred *config.CredentialConfig,
	models []Model,
	snapshot *remoteScopeSnapshot,
) bool {
	if snapshot == nil {
		return true
	}
	cloned := cloneRemoteScopeSnapshot(snapshot)
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.applyRemoteScopeSnapshotLocked(cred, models, cloned)
}

func (m *Manager) applyRemoteScopeSnapshotAndCache(
	cred *config.CredentialConfig,
	models []Model,
	snapshot *remoteScopeSnapshot,
	health *httputil.ProxyHealthResponse,
) bool {
	cloned := cloneRemoteScopeSnapshot(snapshot)
	cachedModels := append([]Model(nil), models...)
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.applyRemoteScopeSnapshotLocked(cred, cachedModels, cloned) {
		return false
	}
	m.remoteModelsCache[cred.Name] = remoteModelCache{
		credential:    *cred,
		models:        cachedModels,
		scopeSnapshot: cloneRemoteScopeSnapshot(cloned),
		health:        health,
		expiresAt:     utils.NowUTC().Add(m.cacheExpiration),
	}
	return true
}

// CachedRemoteHealth returns the raw upstream /health response last fetched for a
// proxy/AIR credential, or nil when nothing is cached (or the last refresh used the
// /v1/models legacy fallback). Used by modelupdate.UpdateAllProxyCredentials to run
// proxy.UpdateStatsFromHealth off the same fetch that populated the model snapshot,
// so the periodic sync hits each upstream's /health exactly once per cycle.
func (m *Manager) CachedRemoteHealth(credentialName string) *httputil.ProxyHealthResponse {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if cached, ok := m.remoteModelsCache[credentialName]; ok {
		return cached.health
	}
	return nil
}

func (m *Manager) applyRemoteScopeSnapshotLocked(
	cred *config.CredentialConfig,
	models []Model,
	snapshot *remoteScopeSnapshot,
) bool {
	found := false
	for i := range m.credentials {
		if m.credentials[i].Name != cred.Name {
			continue
		}
		found = true
		if !cred.SameProviderIdentity(m.credentials[i]) {
			return false
		}
	}
	if m.credentialsConfigured && !found {
		return false
	}
	modelIDs := remoteModelIDs(models)
	m.updateProviderScopesForCredentialLocked(cred.Name, snapshot.providerScopes, snapshot.scopeKnown)
	m.replaceModelScopesForCredentialLocked(cred.Name, snapshot.modelScopes)
	m.replaceModelsForCredentialLocked(cred.Name, modelIDs)
	m.replaceModelWeightsForCredentialLocked(cred.Name, snapshot.modelWeights)
	return true
}

func cloneRemoteScopeSnapshot(snapshot *remoteScopeSnapshot) *remoteScopeSnapshot {
	if snapshot == nil {
		return nil
	}
	return &remoteScopeSnapshot{
		providerScopes: cloneScopeMetadata(snapshot.providerScopes),
		modelScopes:    cloneModelScopes(snapshot.modelScopes),
		modelWeights:   cloneModelWeights(snapshot.modelWeights),
		scopeKnown:     snapshot.scopeKnown,
	}
}

func cloneScopeMetadata(metadata ScopeMetadata) ScopeMetadata {
	return ScopeMetadata{
		Scopes:          append([]string(nil), metadata.Scopes...),
		DeniedScopes:    append([]string(nil), metadata.DeniedScopes...),
		ScopeExpression: scope.NormalizeExpression(metadata.ScopeExpression),
	}
}

func cloneModelScopes(modelScopes map[string]ScopeMetadata) map[string]ScopeMetadata {
	cloned := make(map[string]ScopeMetadata, len(modelScopes))
	for modelID, metadata := range modelScopes {
		cloned[modelID] = cloneScopeMetadata(metadata)
	}
	return cloned
}

func cloneModelWeights(modelWeights map[string]int) map[string]int {
	cloned := make(map[string]int, len(modelWeights))
	for modelID, weight := range modelWeights {
		cloned[modelID] = weight
	}
	return cloned
}

func (m *Manager) isConfiguredForCredentialLocked(modelID, credentialName string) bool {
	for _, limit := range m.modelLimits[modelID] {
		if limit.Credential == "" || limit.Credential == credentialName {
			return true
		}
	}
	return false
}

// contains checks if a string slice contains a value
func (m *Manager) contains(slice []string, value string) bool {
	for _, item := range slice {
		if item == value {
			return true
		}
	}
	return false
}

// IsEnabled returns whether model filtering should be used.
// Returns true when static model limits are configured OR when dynamic proxy
// model data has been fetched (modelToCredentials is non-empty). This ensures
// that chain setups without a static models: section still benefit from
// per-credential model filtering once proxy model lists are discovered.
func (m *Manager) IsEnabled() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	return len(m.modelLimits) > 0 || len(m.modelToCredentials) > 0
}

// findLimit searches for a limit value with optional credential filtering
// The fieldFunc extracts the value from ModelLimits (e.g., func(ml) ml.RPM)
// The convertFunc optionally transforms the value (e.g., convert 0 to -1 for TPM)
func findLimit(limits []ModelLimits, credentialName string, fieldFunc func(*ModelLimits) int, convertFunc func(int) int) (int, bool) {
	if credentialName != "" {
		// Look for credential-specific limit first
		for i := range limits {
			if limits[i].Credential == credentialName {
				value := fieldFunc(&limits[i])
				return convertFunc(value), true
			}
		}
	}

	// Fall back to global limit (no credential specified)
	for i := range limits {
		if limits[i].Credential == "" {
			value := fieldFunc(&limits[i])
			return convertFunc(value), true
		}
	}

	// If only credential-specific limits exist and no credential specified, return first one
	if credentialName == "" && len(limits) > 0 {
		value := fieldFunc(&limits[0])
		return convertFunc(value), true
	}

	return 0, false
}

// findRPMLimit searches for RPM limit with optional credential filtering
// Returns -1 for unlimited (when RPM is 0 or not set), same semantics as findTPMLimit.
func findRPMLimit(limits []ModelLimits, credentialName string) (int, bool) {
	convertRPM := func(v int) int {
		if v == 0 {
			return -1 // 0 means unlimited
		}
		return v
	}
	return findLimit(limits, credentialName, func(ml *ModelLimits) int { return ml.RPM }, convertRPM)
}

// GetModelRPM returns RPM limit for a specific model
func (m *Manager) GetModelRPM(modelID string) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	limits, ok := m.modelLimits[modelID]
	if !ok {
		return m.defaultModelsRPM
	}

	if rpm, found := findRPMLimit(limits, ""); found {
		return rpm
	}

	return m.defaultModelsRPM
}

// GetModelRPMForCredential returns RPM limit for a specific model and credential
func (m *Manager) GetModelRPMForCredential(modelID, credentialName string) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	limits, ok := m.modelLimits[modelID]
	if !ok {
		return m.defaultModelsRPM
	}

	if rpm, found := findRPMLimit(limits, credentialName); found {
		return rpm
	}

	return m.defaultModelsRPM
}

// findWeightLimit searches for a configured weighted round-robin weight with optional
// credential filtering. Weight 0 means unset, so it must not block fallback to a global
// model weight.
func findWeightLimit(limits []ModelLimits, credentialName string) (int, bool) {
	if credentialName != "" {
		for i := range limits {
			if limits[i].Credential == credentialName && limits[i].Weight > 0 {
				return limits[i].Weight, true
			}
		}
	}

	for i := range limits {
		if limits[i].Credential == "" && limits[i].Weight > 0 {
			return limits[i].Weight, true
		}
	}

	if credentialName == "" {
		for i := range limits {
			if limits[i].Weight > 0 {
				return limits[i].Weight, true
			}
		}
	}

	return 0, false
}

// findPriorityLimit searches for a configured per-(model, credential) priority group
// override, mirroring findWeightLimit's resolution order: explicit (model, credential)
// entry, then a global model entry (Credential == ""), then any entry when the caller
// did not name a credential. nil means unset (0 is a real group, so it cannot be the
// sentinel).
func findPriorityLimit(limits []ModelLimits, credentialName string) (int, bool) {
	if credentialName != "" {
		for i := range limits {
			if limits[i].Credential == credentialName && limits[i].Priority != nil {
				return *limits[i].Priority, true
			}
		}
	}

	for i := range limits {
		if limits[i].Credential == "" && limits[i].Priority != nil {
			return *limits[i].Priority, true
		}
	}

	if credentialName == "" {
		for i := range limits {
			if limits[i].Priority != nil {
				return *limits[i].Priority, true
			}
		}
	}

	return 0, false
}

// GetModelWeightForCredential returns the configured weight for a (model, credential) pair.
// Returns 0 when no model-level weight is configured.
func (m *Manager) GetModelWeightForCredential(modelID, credentialName string) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if limits, ok := m.modelLimits[modelID]; ok {
		if weight, found := findWeightLimit(limits, credentialName); found {
			return weight
		}
	}

	if weights, ok := m.dynamicModelWeights[modelID]; ok {
		if weight := weights[credentialName]; weight > 0 {
			return weight
		}
	}

	return 0
}

// GetConfiguredModelPriorityForCredential returns the configured per-(model, credential)
// primary-selection priority group override (models[].priority in config.yaml,
// air_priority from the catalog), plus a flag that is false when the model entry does not
// set one. This is the static override, not the upstream-learned priority of a proxy/AIR
// credential (see LearnedModelPriorityForCredential); the balancer resolves the full
// chain: learned proxy tier -> this override -> the credential's own priority.
func (m *Manager) GetConfiguredModelPriorityForCredential(modelID, credentialName string) (int, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if limits, ok := m.modelLimits[modelID]; ok {
		if priority, found := findPriorityLimit(limits, credentialName); found {
			return priority, true
		}
	}

	return 0, false
}

// GetModelPriorityForCredential returns the dynamic (health-derived) priority for a
// (model, credential) pair, learned from an upstream proxy's /health response, or 0 when
// nothing has been learned. It cannot distinguish "nothing learned" from "learned 0" —
// callers that must tell the two apart (to choose between the learned value and the
// credential's own static priority: field) use LearnedModelPriorityForCredential instead.
// This variant stays for the dashboard's display fallback and existing call sites where
// 0-either-way is acceptable.
func (m *Manager) GetModelPriorityForCredential(modelID, credentialName string) int {
	p, _ := m.LearnedModelPriorityForCredential(modelID, credentialName)
	return p
}

// LearnedModelPriorityForCredential is GetModelPriorityForCredential plus an explicit
// "was anything learned" flag. A proxy/AIR credential can legitimately learn priority 0
// (its upstream serves the model in the best group), and that is authoritative: callers
// choosing between the learned value and the credential's static priority: field
// (balancer.primaryPriority / effectivePriority, and the /health dashboard) must use the
// learned 0 and NOT fall through to the static field. ok is false only when neither a
// scalar priority nor a per-tier breakdown has been learned for this pair.
//
// When a per-tier breakdown exists (GetModelPriorityTiersForCredential) the value is the
// lowest priority among the tiers currently live; when no tier is live it is the WORST
// (highest) priority across all tiers, matching the scalar path's trackWorstPriority
// (internal/proxy/remote.go) so a fully-exhausted multi-tier proxy does not advertise its
// cheapest tier to the local balancer or the next router in the chain. The balancer itself
// uses the full tier list (candidate expansion); this scalar is for the dashboard and the
// pre-Design-B fallback path.
func (m *Manager) LearnedModelPriorityForCredential(modelID, credentialName string) (int, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if byCred, ok := m.dynamicModelPriorityTiers[modelID]; ok {
		if tiers, ok := byCred[credentialName]; ok && len(tiers) > 0 {
			bestLive, haveLive, worstAny := 0, false, 0
			for i, t := range tiers {
				if i == 0 || t.Priority > worstAny {
					worstAny = t.Priority
				}
				if httputil.ModelPriorityTierLive(t) && (!haveLive || t.Priority < bestLive) {
					bestLive, haveLive = t.Priority, true
				}
			}
			if haveLive {
				return bestLive, true
			}
			return worstAny, true
		}
	}

	if priorities, ok := m.dynamicModelPriorities[modelID]; ok {
		if p, ok := priorities[credentialName]; ok {
			return p, true
		}
	}

	return 0, false
}

// findTPMLimit searches for TPM limit with optional credential filtering
// Returns -1 for unlimited (when TPM is 0 or not set)
func findTPMLimit(limits []ModelLimits, credentialName string) (int, bool) {
	convertTPM := func(v int) int {
		if v == 0 {
			return -1 // 0 means unlimited
		}
		return v
	}
	return findLimit(limits, credentialName, func(ml *ModelLimits) int { return ml.TPM }, convertTPM)
}

// GetModelTPM returns TPM limit for a specific model
func (m *Manager) GetModelTPM(modelID string) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	limits, ok := m.modelLimits[modelID]
	if !ok {
		return -1 // Unlimited by default
	}

	if tpm, found := findTPMLimit(limits, ""); found {
		return tpm
	}

	return -1
}

// GetModelTPMForCredential returns TPM limit for a specific model and credential
func (m *Manager) GetModelTPMForCredential(modelID, credentialName string) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	limits, ok := m.modelLimits[modelID]
	if !ok {
		return -1 // Unlimited by default
	}

	if tpm, found := findTPMLimit(limits, credentialName); found {
		return tpm
	}

	return -1
}

// GetAllModelsWithAccessGroups returns all models in "provider/model-id" format,
// used when the caller requests ?include_model_access_groups=True.
// Each (provider, model) pair appears at most once in the response.
func (m *Manager) GetAllModelsWithAccessGroups() ModelsResponse {
	return m.GetAllModelsWithAccessGroupsScoped(scope.AdminContext())
}

func (m *Manager) GetAllModelsWithAccessGroupsScoped(visibility scope.Context) ModelsResponse {
	m.mu.RLock()
	explicitClientSurface := m.clientModelSurfaceConfigured
	m.mu.RUnlock()
	if explicitClientSurface {
		// Provider access-group projection is an administrative view over
		// internal routes. Once a product surface is explicit, returning that
		// projection would re-introduce backend IDs through a query parameter.
		return m.GetAllModelsScoped(visibility)
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	credProvider := make(map[string]string, len(m.credentials))
	for _, cred := range m.credentials {
		if !cred.VisibleTo(visibility) {
			continue
		}
		prefix, ok := config.LiteLLMProviderPrefix[cred.Type]
		if !ok {
			prefix = string(cred.Type)
		}
		credProvider[cred.Name] = prefix
	}

	availableTargets := make(map[string]struct{}, len(m.modelToCredentials))
	for modelID, credentialNames := range m.modelToCredentials {
		if len(credentialNames) > 0 {
			availableTargets[modelID] = struct{}{}
		}
	}
	activeAliases := activePublicModelAliases(availableTargets, m.modelAliases)
	activeDeploymentAliases := make(map[string]string, len(m.publicModelAliases))
	for alias, target := range m.publicModelAliases {
		if m.publicModelAliasTargetActiveLocked(target) {
			activeDeploymentAliases[alias] = target
		}
	}

	// An alias is listed for a key only when the key could see the alias target
	// itself: the alias must not widen the scoped view onto foreign models.
	aliasTargetVisible := func(target string) bool {
		routeTarget, active := m.clientCanonicalRouteTargetLocked(target)
		if !active {
			return false
		}
		for _, credName := range m.modelToCredentials[routeTarget] {
			if _, visible := credProvider[credName]; !visible {
				continue
			}
			if m.modelScopeAllowsLocked(routeTarget, credName, visibility) {
				return true
			}
		}
		return false
	}

	seen := make(map[string]bool)
	result := make([]Model, 0, len(m.modelToCredentials)+len(activeAliases)+len(activeDeploymentAliases))

	for modelID, creds := range m.modelToCredentials {
		for _, credName := range creds {
			prefix, ok := credProvider[credName]
			if !ok {
				continue
			}
			if !m.modelScopeAllowsLocked(modelID, credName, visibility) {
				continue
			}
			prefixedID := modelID
			if !strings.HasPrefix(modelID, prefix+"/") {
				prefixedID = prefix + "/" + modelID
			}
			if seen[prefixedID] {
				continue
			}
			seen[prefixedID] = true
			result = append(result, Model{
				ID:      prefixedID,
				Object:  "model",
				Created: converterutil.GetCurrentTimestamp(),
				OwnedBy: prefix,
			})
		}
	}
	for alias, target := range activeAliases {
		if seen[alias] || !aliasTargetVisible(target) {
			continue
		}
		seen[alias] = true
		result = append(result, Model{
			ID:      alias,
			Object:  "model",
			Created: converterutil.GetCurrentTimestamp(),
			OwnedBy: "system",
		})
	}
	for alias, target := range activeDeploymentAliases {
		if seen[alias] || !aliasTargetVisible(target) {
			continue
		}
		seen[alias] = true
		result = append(result, Model{
			ID:      alias,
			Object:  "model",
			Created: converterutil.GetCurrentTimestamp(),
			OwnedBy: "system",
		})
	}
	slices.SortFunc(result, func(left, right Model) int {
		return strings.Compare(left.ID, right.ID)
	})

	return ModelsResponse{Object: "list", Data: result}
}

func (m *Manager) visibleCredentialNamesLocked(visibility scope.Context) map[string]bool {
	result := make(map[string]bool, len(m.credentials))
	for _, cred := range m.credentials {
		if cred.VisibleTo(visibility) {
			result[cred.Name] = true
		}
	}
	return result
}

func (m *Manager) modelVisibleLocked(modelID string, visibleCreds map[string]bool, visibility scope.Context) bool {
	if _, external := m.externalModelIDs[modelID]; external {
		return true
	}
	if len(visibleCreds) == 0 {
		return false
	}
	creds, ok := m.modelToCredentials[modelID]
	if !ok {
		return true
	}
	for _, cred := range creds {
		if visibleCreds[cred] && m.modelScopeAllowsLocked(modelID, cred, visibility) {
			return true
		}
	}
	return false
}

func (m *Manager) modelScopeAllowsLocked(modelID, credentialName string, visibility scope.Context) bool {
	if scopedCreds, ok := m.dynamicModelScopes[modelID]; ok {
		if metadata, ok := scopedCreds[credentialName]; ok {
			if metadata.ScopeExpression != nil {
				return visibility.AllowsExpression(metadata.ScopeExpression)
			}
			return visibility.Allows(metadata.Scopes, metadata.DeniedScopes)
		}
	}
	return true
}

// GetModelsForCredential returns all models available for a specific credential.
//
// Behavior:
//   - If the credential has explicitly configured models, returns those models
//   - If the credential is unknown but global models exist (with empty Credential field),
//     returns global models as a fallback for backward compatibility
//   - Returns empty slice if no models are found for the credential
//
// Note: This fallback behavior (returning global models for unknown credentials)
// differs from HasModel() which does not have this fallback behavior.
// For new code, prefer using HasModel() for stricter credential validation.
func (m *Manager) GetModelsForCredential(credentialName string) []Model {
	m.mu.RLock()
	modelIDs := make([]string, 0)
	seen := make(map[string]bool)
	for modelID, creds := range m.modelToCredentials {
		for _, cred := range creds {
			if cred == credentialName {
				if !seen[modelID] {
					modelIDs = append(modelIDs, modelID)
					seen[modelID] = true
				}
				break
			}
		}
	}

	// Preserve legacy behavior: unknown credentials still get global models
	if len(modelIDs) == 0 && len(m.modelLimits) > 0 {
		for modelName, limits := range m.modelLimits {
			for _, limit := range limits {
				if limit.Credential == "" {
					if !seen[modelName] {
						modelIDs = append(modelIDs, modelName)
						seen[modelName] = true
					}
					break
				}
			}
		}
	}

	if len(modelIDs) == 0 {
		m.mu.RUnlock()
		return nil
	}

	allModelsSnapshot := append([]Model(nil), m.allModels...)
	m.mu.RUnlock()

	modelLookup := make(map[string]Model, len(allModelsSnapshot))
	for _, model := range allModelsSnapshot {
		modelLookup[model.ID] = model
	}

	result := make([]Model, 0, len(modelIDs))
	for _, modelID := range modelIDs {
		if model, ok := modelLookup[modelID]; ok {
			result = append(result, model)
			continue
		}
		result = append(result, Model{
			ID:      modelID,
			Object:  "model",
			Created: converterutil.GetCurrentTimestamp(),
			OwnedBy: "system",
		})
	}

	return result
}

// GetRemoteModels fetches models from a remote proxy credential with caching.
//
// Deprecated: use GetRemoteModelsWithError to handle upstream fetch errors explicitly.
func (m *Manager) GetRemoteModels(cred *config.CredentialConfig) []Model {
	models, err := m.GetRemoteModelsWithError(context.Background(), cred)
	if err != nil {
		return nil
	}
	return models
}

// GetRemoteModelsWithError fetches models from a remote proxy credential with caching.
// Returns explicit error when remote fetch fails.
func (m *Manager) GetRemoteModelsWithError(ctx context.Context, cred *config.CredentialConfig) ([]Model, error) {
	return m.getRemoteModelsWithError(ctx, cred, false)
}

// RefreshRemoteModelsWithError is the periodic poller's entry point
// (modelupdate.UpdateAllProxyCredentials): it always re-fetches the upstream /health,
// bypassing the read-through cache that GetRemoteModelsWithError serves request-path
// callers from, so limits / current usage / learned priority stay fresh on every 30s
// tick rather than only every cache-TTL. The freshly fetched /health is still written to
// the cache (and exposed via CachedRemoteHealth for the limit/priority sync).
func (m *Manager) RefreshRemoteModelsWithError(ctx context.Context, cred *config.CredentialConfig) ([]Model, error) {
	return m.getRemoteModelsWithError(ctx, cred, true)
}

func (m *Manager) getRemoteModelsWithError(ctx context.Context, cred *config.CredentialConfig, skipCache bool) ([]Model, error) {
	if !cred.IsProxyLike() {
		return nil, nil
	}

	// Check cache first (request-path callers only; the periodic poller forces a refresh).
	m.mu.RLock()
	if cached, ok := m.remoteModelsCache[cred.Name]; !skipCache && ok && cred.SameProviderIdentity(cached.credential) &&
		!cached.expiresAt.IsZero() && utils.NowUTC().Before(cached.expiresAt) {
		cachedModels := append([]Model(nil), cached.models...)
		cachedSnapshot := cloneRemoteScopeSnapshot(cached.scopeSnapshot)
		cachedCount := len(cachedModels)
		expiresIn := time.Until(cached.expiresAt).Seconds()
		m.mu.RUnlock()
		if !m.applyRemoteScopeSnapshot(cred, cachedModels, cachedSnapshot) {
			return nil, errProxyCredentialChanged
		}
		m.logger.Debug("Using cached remote models",
			"credential", cred.Name,
			"models_count", cachedCount,
			"expires_in", expiresIn,
		)
		return cachedModels, nil
	}
	m.mu.RUnlock()

	m.logger.Debug("Fetching remote models from proxy",
		"credential", cred.Name,
		"base_url", cred.BaseURL,
	)

	models, snapshot, health, err := m.fetchRemoteModelsFromHealth(ctx, cred)
	if err != nil {
		if !isLegacyProxyHealthError(err) || !m.providerScopeAllowsLegacyFallback(cred) {
			m.failClosedUnknownRemoteScope(cred)
			return nil, err
		}

		m.logger.Debug("Proxy health metadata unavailable; falling back to /v1/models",
			"credential", cred.Name,
			"error", err,
		)
		var modelsResp ModelsResponse
		if err := httputil.FetchJSONFromProxy(ctx, cred, "/v1/models", m.logger, &modelsResp); err != nil {
			m.failClosedUnknownRemoteScope(cred)
			m.logger.Error("Failed to fetch remote models",
				"credential", cred.Name,
				"error", err,
			)
			return nil, err
		}
		models = modelsResp.Data
		snapshot = &remoteScopeSnapshot{
			providerScopes: scopeMetadataFromExpression(scope.FromScopes(nil, nil)),
			modelScopes:    map[string]ScopeMetadata{},
			modelWeights:   map[string]int{},
			scopeKnown:     true,
		}
		health = nil
	}

	if !m.applyRemoteScopeSnapshotAndCache(cred, models, snapshot, health) {
		return nil, errProxyCredentialChanged
	}

	m.logger.Debug("Cached remote models",
		"credential", cred.Name,
		"models_count", len(models),
		"expires_in", m.cacheExpiration.Seconds(),
	)

	return models, nil
}

func (m *Manager) fetchRemoteModelsFromHealth(
	ctx context.Context,
	cred *config.CredentialConfig,
) ([]Model, *remoteScopeSnapshot, *httputil.ProxyHealthResponse, error) {
	var health httputil.ProxyHealthResponse
	if err := httputil.FetchJSONFromProxy(ctx, cred, "/health", m.logger, &health); err != nil {
		return nil, nil, nil, err
	}

	if health.Credentials == nil || health.Models == nil {
		return nil, nil, nil, errProxyHealthModelMetadataUnavailable
	}

	providerScopes := AggregateProviderScopesFromHealth(&health, cred.IsFallback)
	modelScopes := AggregateModelScopesFromHealth(&health, cred.IsFallback)

	modelsByID := make(map[string]Model)
	modelWeightsByID := make(map[string]int)
	for _, modelStats := range health.Models {
		credStats, ok := health.Credentials[modelStats.Credential]
		if !ok {
			continue
		}
		// For a non-fallback connection: skip upstream credentials marked as fallback
		// (they are reserved for fallback traffic and must not serve primary requests).
		// For a fallback connection: include ALL upstream credentials regardless of their
		// fallback status — use whatever the upstream can offer as a last resort.
		if !cred.IsFallback && credStats.IsFallback {
			continue
		}
		if modelStats.Model == "" {
			continue
		}
		modelWeightsByID[modelStats.Model] += httputil.EffectiveHealthWeight(modelStats, credStats)
		if _, exists := modelsByID[modelStats.Model]; exists {
			continue
		}
		modelsByID[modelStats.Model] = Model{
			ID:      modelStats.Model,
			Object:  "model",
			OwnedBy: credStats.Type,
		}
	}

	models := make([]Model, 0, len(modelsByID))
	for _, model := range modelsByID {
		models = append(models, model)
	}
	slices.SortFunc(models, func(a, b Model) int {
		return strings.Compare(a.ID, b.ID)
	})

	return models, &remoteScopeSnapshot{
		providerScopes: providerScopes,
		modelScopes:    modelScopes,
		modelWeights:   modelWeightsByID,
		scopeKnown:     true,
	}, &health, nil
}

func isLegacyProxyHealthError(err error) bool {
	if errors.Is(err, errProxyHealthModelMetadataUnavailable) {
		return true
	}
	var statusErr *httputil.ProxyStatusError
	if !errors.As(err, &statusErr) {
		return false
	}
	return statusErr.StatusCode == http.StatusNotFound || statusErr.StatusCode == http.StatusMethodNotAllowed
}

func (m *Manager) providerScopeAllowsLegacyFallback(cred *config.CredentialConfig) bool {
	current := *cred
	m.CopyProviderScopeMetadata(&current)
	if !current.ProviderScopeKnown {
		return true
	}
	expression := scope.NormalizeExpression(current.ProviderScopeExpression)
	if expression == nil {
		return len(current.ProviderScopes) == 0 && len(current.ProviderDeniedScopes) == 0
	}
	for _, alternative := range expression.Alternatives {
		if len(alternative.Requirements) == 0 && len(alternative.DeniedScopes) == 0 {
			return true
		}
	}
	return false
}

func (m *Manager) failClosedUnknownRemoteScope(cred *config.CredentialConfig) {
	current := *cred
	m.CopyProviderScopeMetadata(&current)
	if current.ProviderScopeKnown {
		return
	}
	m.applyRemoteScopeSnapshot(cred, nil, &remoteScopeSnapshot{
		providerScopes: scopeMetadataFromExpression(scope.FalseExpression()),
		modelScopes:    map[string]ScopeMetadata{},
		modelWeights:   map[string]int{},
	})
}

func remoteModelIDs(models []Model) []string {
	ids := make([]string, 0, len(models))
	for _, model := range models {
		if model.ID != "" {
			ids = append(ids, model.ID)
		}
	}
	return ids
}
