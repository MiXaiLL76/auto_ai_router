package models

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"reflect"
	"slices"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/utils"
)

type OrganizationPolicyRegistry struct {
	byOrganization map[string]*OrganizationPolicy
}

type OrganizationPolicy struct {
	OrganizationID  string
	PriceProfileID  string
	ModelPricesLink string
	ProfileSHA256   string
	// ProfileVersion is the air_price_profile version this policy's prices
	// were snapshotted from -- set only for a DB-sourced policy (see
	// BuildDBOrganizationPolicies in organization_policy_db.go), empty for
	// a config.yaml one, which has no notion of a version at all.
	ProfileVersion string
	AllowlistSet   bool
	// ResponseCostMode selects how much of the request's billed cost this
	// organization receives in the response headers: off, total (X-Total-Cost),
	// or breakdown (X-Total-Cost and X-Cost-Breakdown).
	ResponseCostMode config.ResponseCostMode
	// ReturnResponseCostInBody adds the same cost to the response body's
	// "usage" object instead (see config.OrganizationPolicyConfig's own doc
	// comment) -- independent of ResponseCostMode, and the only one of the
	// two that also works for streaming responses.
	ReturnResponseCostInBody bool
	// VATIncluded marks every request this organization is billed for as
	// including VAT -- independent of PriceProfileID/dbSourced, since the
	// organization's own tax treatment has nothing to do with which upstream
	// provider served a request. Exported like ReturnResponseCostInBody
	// (for direct construction in tests and simple call sites); prefer the
	// nil-safe IncludesVAT() wherever the policy itself might be nil.
	VATIncluded bool

	allowlist                 map[string]struct{}
	mappings                  map[string]string
	prices                    map[string]*ModelPrice
	credentialDenylist        []string
	disableAutoCacheControl   bool
	disableForceStreamForTTFT bool
	// dbSourced is set only by BuildDBOrganizationPolicies, when it
	// resolved this policy's prices from a DB-sourced air_price_profile
	// (as opposed to ModelPricesLink's file). An explicit flag rather than
	// inferring it from ModelPricesLink being empty: any OrganizationPolicy
	// built directly (a hand-built test fixture, or future code) without
	// setting ModelPricesLink would otherwise be misread as DB-sourced too.
	dbSourced bool
}

type OrganizationModelResolution struct {
	PublicModelID    string
	CanonicalModelID string
	ModelID          string
	RealModelID      string
	// MatchedPriceKey is the key of the organization profile row that priced
	// this model -- the folded source row (trimmed, lowercased) for a decoded
	// profile, or the map key for a hand-built one. It is what $overrides are
	// keyed on and what billing records as the price model name.
	MatchedPriceKey string
	// PriceModelID is kept for compatibility; it remains PublicModelID.
	PriceModelID string
	// PriceCandidates is the ordered chain of model names the profile was
	// searched under: public, canonical, routed, real, and every
	// credential-specific real model name for the routed model.
	PriceCandidates []string
	ModelPrice      *ModelPrice
	// IsPublicAlias is true when PublicModelID was resolved through a LiteLLM
	// public model alias (router_settings.model_group_alias), as opposed to being
	// used directly or through an organization ModelMappings entry. The caller
	// uses it to record the alias, not its target, as the spend model group.
	IsPublicAlias bool
}

type OrganizationPolicyLoadOptions struct {
	LiteLLMDBEnabled      bool
	LiteLLMDBRequired     bool
	DisableSpendLogsWrite bool
	// MoonshotToolPrices is the router's own Moonshot Search/Fetch tool
	// price table (from the tool price document, see ToolPricesConfig). It
	// is copied onto every Moonshot model row of an organization's own
	// tariff/profile (see applyProfileMoonshotToolPrices), the same way
	// ModelPriceRegistry.Update/MergeDB copy it onto the default registry's
	// rows -- an organization whose prices come from its own profile (the
	// file tariff, or a DB-sourced air_price_profile) never passes through
	// Update/MergeDB, so without this its Moonshot Search/Fetch calls would
	// be billed at zero. Nil leaves the tools free, matching the default
	// registry with no tool price document.
	MoonshotToolPrices *ToolPricesProvider
}

// ApplyProfileMoonshotToolPrices copies prices.MoonshotToolPrices onto any
// Moonshot model rows in a profile's price map. Rows already carrying their
// own explicit Moonshot tool price for a tool (tool_cost_per_call) keep it:
// an explicit price on the organization's profile wins over the router-wide
// default. The map is mutated in place and returned.
func ApplyProfileMoonshotToolPrices(prices map[string]*ModelPrice, pricesCfg *ToolPricesProvider) map[string]*ModelPrice {
	return applyProfileMoonshotToolPrices(prices, OrganizationPolicyLoadOptions{MoonshotToolPrices: pricesCfg})
}

// applyProfileMoonshotToolPrices copies opts.MoonshotToolPrices onto any
// Moonshot model rows in prices. A row that already carries an explicit
// price for one of the Moonshot tools (tool_cost_per_call) keeps it -- an
// organization's own profile beats the router-wide default.
func applyProfileMoonshotToolPrices(prices map[string]*ModelPrice, opts OrganizationPolicyLoadOptions) map[string]*ModelPrice {
	if opts.MoonshotToolPrices == nil {
		return prices
	}
	for modelName, price := range prices {
		if price == nil || !isMoonshotModelName(modelName) {
			continue
		}
		row := *price
		row.ToolCostPerCall = maps.Clone(price.ToolCostPerCall)
		if row.ToolCostPerCall == nil {
			row.ToolCostPerCall = make(map[string]float64, 3)
		}
		setIfAbsent := func(key string, value float64) {
			if _, exists := row.ToolCostPerCall[key]; !exists {
				row.ToolCostPerCall[key] = value
			}
		}
		setIfAbsent(ToolMoonshotSearch, opts.MoonshotToolPrices.SearchCostPerCall)
		setIfAbsent(ToolMoonshotSearchPro, opts.MoonshotToolPrices.SearchProCostPerCall)
		setIfAbsent(ToolMoonshotFetch, opts.MoonshotToolPrices.FetchCostPerCall)
		// A row's pricing_schedule windows were precomputed from the row as
		// it was decoded, before these tool prices existed; a window row is a
		// full copy of the base row, so it would otherwise bill the Moonshot
		// tools at zero. Drop the stale precomputation and rebuild it from
		// this row, exactly as the strict decoder does. A schedule that fails
		// to rebuild should be impossible here (it decoded strictly a moment
		// ago), so leave the base row untouched rather than dropping prices.
		if len(row.PricingSchedule) > 0 {
			row.scheduleWindows = nil
			row.scheduleSlots = nil
			if err := preparePricingSchedule(&row); err != nil {
				continue
			}
		}
		prices[modelName] = &row
	}
	return prices
}

// Several organizations routinely share one model_prices_link / price
// profile. Load, parse, duplicate-key scan and SHA-256 each distinct link
// only once; the resulting price map is read-only after construction, so it
// is safe to share across policies.
type loadedProfile struct {
	prices   map[string]*ModelPrice
	identity profileIdentity
}

func NewOrganizationPolicyRegistry() *OrganizationPolicyRegistry {
	return &OrganizationPolicyRegistry{byOrganization: make(map[string]*OrganizationPolicy)}
}

func LoadOrganizationPolicies(
	policies []config.OrganizationPolicyConfig,
	manager *Manager,
	opts OrganizationPolicyLoadOptions,
) (*OrganizationPolicyRegistry, error) {
	registry := NewOrganizationPolicyRegistry()
	if len(policies) == 0 {
		return registry, nil
	}
	if !opts.LiteLLMDBEnabled || !opts.LiteLLMDBRequired || opts.DisableSpendLogsWrite {
		return nil, fmt.Errorf("organization policies require litellm_db.enabled=true, litellm_db.is_required=true, and litellm_db.disable_spend_logs_write=false")
	}
	if manager == nil {
		return nil, fmt.Errorf("organization policies require a model manager")
	}
	if err := config.ValidateOrganizationPolicies(policies); err != nil {
		return nil, err
	}

	profileByLink := make(map[string]loadedProfile, len(policies))

	profiles := make(map[string]profileIdentity)
	for _, cfg := range policies {
		if cfg.PriceProfileID == "" {
			registry.byOrganization[cfg.OrganizationID] = &OrganizationPolicy{
				OrganizationID:            cfg.OrganizationID,
				ResponseCostMode:          cfg.ResponseCostMode,
				ReturnResponseCostInBody:  cfg.ReturnResponseCostInBody,
				credentialDenylist:        append([]string(nil), cfg.CredentialDenylist...),
				disableAutoCacheControl:   cfg.DisableAutoCacheControl,
				disableForceStreamForTTFT: cfg.DisableForceStreamForTTFT,
				VATIncluded:               cfg.VATIncluded,
			}
			continue
		}
		loaded, cached := profileByLink[cfg.ModelPricesLink]
		if !cached {
			priceRows, identity, err := loadStrictOrganizationPriceProfile(cfg.PriceProfileID, cfg.ModelPricesLink)
			if err != nil {
				return nil, fmt.Errorf("organization policy %q: %w", cfg.OrganizationID, err)
			}
			priceRows = applyProfileMoonshotToolPrices(priceRows, opts)
			loaded = loadedProfile{prices: priceRows, identity: identity}
			profileByLink[cfg.ModelPricesLink] = loaded
		}
		priceRows := loaded.prices
		identity := loaded.identity
		identity.id = cfg.PriceProfileID
		if previous, exists := profiles[cfg.PriceProfileID]; exists && previous != identity {
			return nil, fmt.Errorf("organization policy %q: profile %q has conflicting source or digest", cfg.OrganizationID, cfg.PriceProfileID)
		}
		profiles[cfg.PriceProfileID] = identity

		policy := &OrganizationPolicy{
			OrganizationID:            cfg.OrganizationID,
			PriceProfileID:            cfg.PriceProfileID,
			ModelPricesLink:           cfg.ModelPricesLink,
			ProfileSHA256:             identity.sha256,
			AllowlistSet:              cfg.AllowlistSet,
			ResponseCostMode:          cfg.ResponseCostMode,
			ReturnResponseCostInBody:  cfg.ReturnResponseCostInBody,
			allowlist:                 make(map[string]struct{}, len(cfg.ModelAllowlist)),
			mappings:                  make(map[string]string, len(cfg.ModelMappings)),
			prices:                    priceRows,
			credentialDenylist:        append([]string(nil), cfg.CredentialDenylist...),
			disableAutoCacheControl:   cfg.DisableAutoCacheControl,
			disableForceStreamForTTFT: cfg.DisableForceStreamForTTFT,
			VATIncluded:               cfg.VATIncluded,
		}
		for _, modelID := range cfg.ModelAllowlist {
			policy.allowlist[modelID] = struct{}{}
		}
		for source, target := range cfg.ModelMappings {
			policy.mappings[source] = target
			if _, ok := manager.ResolveOrganizationMappingTarget(target); !ok {
				return nil, fmt.Errorf("organization policy %q: model mapping %q target %q is not an active direct route or active model_alias", cfg.OrganizationID, source, target)
			}
		}
		if cfg.AllowlistSet {
			for _, modelID := range cfg.ModelAllowlist {
				if !policy.inSurface(manager, modelID) {
					return nil, fmt.Errorf("organization policy %q: allowlisted model %q is not routable", cfg.OrganizationID, modelID)
				}
				if resolution, err := manager.ResolveOrganizationModel(policy, modelID); err != nil || resolution.ModelPrice == nil {
					return nil, fmt.Errorf("organization policy %q: allowlisted model %q has no profile price", cfg.OrganizationID, modelID)
				}
			}
		}
		registry.byOrganization[policy.OrganizationID] = policy
	}
	return registry, nil
}

func (p *OrganizationPolicy) HasCustomPricing() bool {
	return p != nil && p.PriceProfileID != ""
}

// DBSourced reports whether this policy's prices came from a DB-sourced
// air_price_profile (BuildDBOrganizationPolicies), rather than a
// model_prices_link file (LoadOrganizationPolicies) or not being
// custom-priced at all. Used by effectiveOrganizationPrice to label a
// DB-only organization's billed price as "db" (with its ProfileVersion)
// even outside canary/full's live priceProfileStore lookup, instead of
// mislabeling it "file" with no version.
func (p *OrganizationPolicy) DBSourced() bool {
	return p != nil && p.dbSourced
}

// ReturnsResponseCost reports whether this organization opted into receiving the
// request's billed cost in the response headers (X-Total-Cost, and the breakdown
// for the breakdown mode).
func (p *OrganizationPolicy) ReturnsResponseCost() bool {
	return p != nil && p.ResponseCostMode != "" && p.ResponseCostMode != config.ResponseCostModeOff
}

// ReturnsCostBreakdown reports whether this organization opted into the full
// per-component breakdown (X-Cost-Breakdown) in addition to X-Total-Cost.
func (p *OrganizationPolicy) ReturnsCostBreakdown() bool {
	return p != nil && p.ResponseCostMode == config.ResponseCostModeBreakdown
}

// ReturnsCostInBody reports whether this organization opted into having the
// final, margin-adjusted request cost added to the response body's "usage"
// object (usage.cost / response.usage.cost), OpenRouter-style. Independent
// of ReturnsResponseCost/ReturnsCostBreakdown, which gate the header form.
func (p *OrganizationPolicy) ReturnsCostInBody() bool {
	return p != nil && p.ReturnResponseCostInBody
}

func (p *OrganizationPolicy) CredentialDenylist() []string {
	if p == nil || len(p.credentialDenylist) == 0 {
		return nil
	}
	return append([]string(nil), p.credentialDenylist...)
}

// DisablesAutoCacheControl reports whether this organization opted out of the
// router's automatic Anthropic prompt-cache cache_control injection
// (session_sticky_auto_cache_control's per-request effect, see
// orchestrator.go's InjectCacheControl call). A nil policy never disables it.
func (p *OrganizationPolicy) DisablesAutoCacheControl() bool {
	return p != nil && p.disableAutoCacheControl
}

// DisablesForceStreamForTTFT reports whether this organization opted out of
// the server's force_stream_for_ttft toggle (see Proxy.applyForceStream). A
// nil policy never disables it.
func (p *OrganizationPolicy) DisablesForceStreamForTTFT() bool {
	return p != nil && p.disableForceStreamForTTFT
}

// IncludesVAT reports whether this organization's billed requests include
// VAT (vat_included), independently of whether it has custom pricing at
// all. A nil policy never includes it.
func (p *OrganizationPolicy) IncludesVAT() bool {
	return p != nil && p.VATIncluded
}

func (r *OrganizationPolicyRegistry) Empty() bool {
	return r == nil || len(r.byOrganization) == 0
}

func (r *OrganizationPolicyRegistry) HasOrganization(organizationID string) bool {
	if r == nil {
		return false
	}
	_, ok := r.byOrganization[strings.TrimSpace(organizationID)]
	return ok
}

func (r *OrganizationPolicyRegistry) Policy(organizationID string) (*OrganizationPolicy, bool) {
	if r == nil {
		return nil, false
	}
	policy, ok := r.byOrganization[strings.TrimSpace(organizationID)]
	return policy, ok
}

func (p *OrganizationPolicy) MappingTarget(modelID string) (string, bool) {
	if p == nil {
		return "", false
	}
	target, ok := p.mappings[modelID]
	return target, ok
}

// LookupProfilePriceKey looks a model price up in an organization tariff or
// price-profile map and reports the key of the row that matched. It mirrors
// the global price registry's two-pass lookup: the raw key (trimmed,
// lowercased) first, then the normalized model name (provider prefix
// stripped, e.g. "glm-5.3-flash" for "z-ai/glm-5.3-flash"). It only ever
// reads the organization's own map, never the global registry.
//
// matchedKey is the row's folded source row (price.sourceRow) when it carries
// one -- the key $overrides and billing metadata are keyed on -- and the map
// key that matched otherwise (hand-built maps and tests).
func LookupProfilePriceKey(prices map[string]*ModelPrice, modelID string) (string, *ModelPrice, bool) {
	if len(prices) == 0 {
		return "", nil, false
	}
	modelID = strings.TrimSpace(modelID)
	if modelID == "" {
		return "", nil, false
	}
	try := func(key string) (string, *ModelPrice, bool) {
		price, ok := prices[key]
		if !ok || price == nil {
			return "", nil, false
		}
		if price.sourceRow != "" {
			return price.sourceRow, price, true
		}
		return key, price, true
	}
	if matchedKey, price, ok := try(modelID); ok {
		return matchedKey, price, true
	}
	raw := strings.ToLower(modelID)
	if raw != modelID {
		if matchedKey, price, ok := try(raw); ok {
			return matchedKey, price, true
		}
	}
	normalized := NormalizeModelName(modelID)
	if normalized == "" || normalized == modelID || normalized == raw {
		return "", nil, false
	}
	return try(normalized)
}

// LookupProfilePrice is LookupProfilePriceKey without the matched key.
func LookupProfilePrice(prices map[string]*ModelPrice, modelID string) (*ModelPrice, bool) {
	_, price, ok := LookupProfilePriceKey(prices, modelID)
	return price, ok
}

// resolveProfilePrice tries candidates in priority order, returning the first
// candidate that has a price row in the map together with the key of the row
// that matched (see LookupProfilePriceKey).
func resolveProfilePrice(prices map[string]*ModelPrice, candidates ...string) (string, *ModelPrice) {
	for _, candidate := range candidates {
		if matchedKey, price, ok := LookupProfilePriceKey(prices, candidate); ok {
			return matchedKey, price
		}
	}
	return "", nil
}

// Price returns the organization's own price row for modelID: an exact key
// match first, then the normalized name (provider prefix stripped), so a
// profile keyed by bare model names prices the provider-prefixed public names
// clients send (e.g. "glm-5.3-flash" for "z-ai/glm-5.3-flash").
func (p *OrganizationPolicy) Price(modelID string) (*ModelPrice, bool) {
	if p == nil {
		return nil, false
	}
	return LookupProfilePrice(p.prices, modelID)
}

// ResolvePrice tries candidates in priority order (normally the request's
// public, canonical, routed and real model IDs) and returns the first
// candidate that has a price row in this organization's profile.
func (p *OrganizationPolicy) ResolvePrice(candidates ...string) (string, *ModelPrice) {
	if p == nil {
		return "", nil
	}
	return resolveProfilePrice(p.prices, candidates...)
}

func (p *OrganizationPolicy) CacheKey() string {
	if p == nil {
		return ""
	}
	return p.OrganizationID + "|" + p.PriceProfileID + "|" + p.ProfileSHA256
}

func (p *OrganizationPolicy) inSurface(manager *Manager, publicID string) bool {
	if p == nil || manager == nil {
		return false
	}
	if p.AllowlistSet {
		if _, ok := p.allowlist[publicID]; !ok {
			return false
		}
	}
	if _, ok := p.mappings[publicID]; ok {
		return true
	}
	return manager.IsClientModelIDRoutable(publicID)
}

func (m *Manager) ResolveOrganizationModel(policy *OrganizationPolicy, publicID string) (OrganizationModelResolution, error) {
	if policy == nil {
		return OrganizationModelResolution{}, fmt.Errorf("organization policy is required")
	}
	publicID = strings.TrimSpace(publicID)
	if !policy.inSurface(m, publicID) {
		return OrganizationModelResolution{}, ErrOrganizationModelNotFound
	}

	canonicalID := publicID
	if target, mapped := policy.MappingTarget(publicID); mapped {
		resolved, active := m.ResolveOrganizationMappingTarget(target)
		if !active {
			return OrganizationModelResolution{}, ErrOrganizationModelNotFound
		}
		canonicalID = target
		publicRouteID := resolved
		realID := publicRouteID
		if realName, ok := m.GetRealModelName(publicRouteID); ok {
			realID = realName
		}
		candidates := appendOrganizationPriceCandidate(nil, publicID)
		candidates = appendOrganizationPriceCandidate(candidates, canonicalID)
		candidates = appendOrganizationPriceCandidate(candidates, publicRouteID)
		candidates = appendOrganizationPriceCandidate(candidates, realID)
		for _, realName := range m.GetRealModelNamesForModel(publicRouteID) {
			candidates = appendOrganizationPriceCandidate(candidates, realName)
		}
		matchedKey, price := policy.ResolvePrice(candidates...)
		return OrganizationModelResolution{
			PublicModelID:    publicID,
			CanonicalModelID: canonicalID,
			ModelID:          publicRouteID,
			RealModelID:      realID,
			MatchedPriceKey:  matchedKey,
			PriceModelID:     publicID,
			PriceCandidates:  candidates,
			ModelPrice:       price,
		}, nil
	}

	resolvedCanonical, isAlias, err := m.ResolvePublicModelAlias(publicID)
	if err != nil {
		return OrganizationModelResolution{}, ErrOrganizationModelNotFound
	}
	if isAlias {
		canonicalID = resolvedCanonical
	}
	modelID := canonicalID
	if resolved, isModelAlias := m.ResolveAlias(modelID); isModelAlias {
		modelID = resolved
	}
	realID := modelID
	if realName, ok := m.GetRealModelName(modelID); ok {
		realID = realName
	}
	candidates := appendOrganizationPriceCandidate(nil, publicID)
	candidates = appendOrganizationPriceCandidate(candidates, canonicalID)
	candidates = appendOrganizationPriceCandidate(candidates, modelID)
	candidates = appendOrganizationPriceCandidate(candidates, realID)
	for _, realName := range m.GetRealModelNamesForModel(modelID) {
		candidates = appendOrganizationPriceCandidate(candidates, realName)
	}
	matchedKey, price := policy.ResolvePrice(candidates...)
	return OrganizationModelResolution{
		PublicModelID:    publicID,
		CanonicalModelID: canonicalID,
		ModelID:          modelID,
		RealModelID:      realID,
		MatchedPriceKey:  matchedKey,
		PriceModelID:     publicID,
		PriceCandidates:  candidates,
		ModelPrice:       price,
		IsPublicAlias:    isAlias,
	}, nil
}

// appendOrganizationPriceCandidate appends name to an ordered organization
// price candidate chain, skipping empty and already-present entries so the
// priority order (public, canonical, routed, real, credential-specific real)
// stays deterministic without duplicates.
func appendOrganizationPriceCandidate(candidates []string, name string) []string {
	name = strings.TrimSpace(name)
	if name == "" {
		return candidates
	}
	for _, existing := range candidates {
		if existing == name {
			return candidates
		}
	}
	return append(candidates, name)
}

func (m *Manager) ResolveOrganizationModelScoped(
	policy *OrganizationPolicy,
	publicID string,
	visibility scope.Context,
) (OrganizationModelResolution, error) {
	resolution, err := m.ResolveOrganizationModel(policy, publicID)
	if err != nil {
		return OrganizationModelResolution{}, err
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	if !m.modelVisibleInScopeLocked(resolution.ModelID, visibility) {
		return OrganizationModelResolution{}, ErrOrganizationModelNotFound
	}
	return resolution, nil
}

func (m *Manager) ResolveOrganizationMappingTarget(target string) (string, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if _, ok := m.publicModelAliases[target]; ok {
		return "", false
	}
	if _, ok := m.acceptedModelAliases[target]; ok {
		return "", false
	}
	return m.clientCanonicalRouteTargetLocked(target)
}

func (m *Manager) IsAnyModelIDAllowedByScope(candidates []string, allowedModelIDs []string) bool {
	for _, candidate := range candidates {
		if m.IsModelIDAllowedByScope(candidate, allowedModelIDs) {
			return true
		}
	}
	return false
}

func (m *Manager) GetAllModelsScopedForOrganization(visibility scope.Context, policy *OrganizationPolicy) ModelsResponse {
	if !policy.HasCustomPricing() {
		return m.GetAllModelsScoped(visibility)
	}
	if response, ok := m.getCachedScopedAllModelsForOrganization(visibility, policy); ok {
		return response
	}
	response := m.GetAllModelsScoped(visibility)
	projected := m.projectOrganizationCatalog(response, visibility, policy)
	m.mu.Lock()
	defer m.mu.Unlock()
	m.scopedAllModelsCache.Add(m.scopedAllModelsCacheKeyForOrganizationLocked(visibility, policy), allModelsCache{
		response:  copyModelsResponse(projected),
		expiresAt: utils.NowUTC().Add(allModelsCacheTTL),
	})
	return projected
}

// GetAllModelsWithAccessGroupsScopedForOrganization preserves the global catalog
// behavior unless a custom tariff defines the organization model surface.
// Custom tariff policies exclude provider access groups to keep internal routes
// out of the organization catalog.
func (m *Manager) GetAllModelsWithAccessGroupsScopedForOrganization(visibility scope.Context, policy *OrganizationPolicy) ModelsResponse {
	if !policy.HasCustomPricing() {
		return m.GetAllModelsWithAccessGroupsScoped(visibility)
	}
	return m.GetAllModelsScopedForOrganization(visibility, policy)
}

func (m *Manager) getCachedScopedAllModelsForOrganization(visibility scope.Context, policy *OrganizationPolicy) (ModelsResponse, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	cacheKey := m.scopedAllModelsCacheKeyForOrganizationLocked(visibility, policy)
	cached, ok := m.scopedAllModelsCache.Get(cacheKey)
	if !ok || cached.expiresAt.IsZero() || !utils.NowUTC().Before(cached.expiresAt) {
		if ok {
			m.scopedAllModelsCache.Remove(cacheKey)
		}
		return ModelsResponse{}, false
	}
	return copyModelsResponse(cached.response), true
}

func (m *Manager) scopedAllModelsCacheKeyForOrganizationLocked(visibility scope.Context, policy *OrganizationPolicy) string {
	return m.scopedAllModelsCacheKeyLocked(visibility) + "|op:" + policy.CacheKey()
}

// organizationModelPricedLocked reports whether the organization's profile
// has a price for publicID via the same candidate chain
// ResolveOrganizationModel uses: public, canonical, routed, real and
// credential-specific real model IDs. The caller holds m.mu.
func (m *Manager) organizationModelPricedLocked(policy *OrganizationPolicy, publicID string) bool {
	_, price := policy.ResolvePrice(m.organizationPriceCandidatesLocked(policy, publicID)...)
	return price != nil
}

// organizationPriceCandidatesLocked builds the ordered organization price
// candidate chain for publicID without taking m.mu (the caller already holds
// it, read or write). It mirrors ResolveOrganizationModel's chain so catalog
// projection, pricing and admission always agree.
func (m *Manager) organizationPriceCandidatesLocked(policy *OrganizationPolicy, publicID string) []string {
	candidates := appendOrganizationPriceCandidate(nil, publicID)
	if target, mapped := policy.MappingTarget(publicID); mapped {
		candidates = appendOrganizationPriceCandidate(candidates, target)
		if routeID, active := m.resolveOrganizationMappingTargetLocked(target); active {
			candidates = appendOrganizationPriceCandidate(candidates, routeID)
			for _, realName := range m.realModelNamesForModelLocked(routeID) {
				candidates = appendOrganizationPriceCandidate(candidates, realName)
			}
		}
		return candidates
	}
	canonicalID := publicID
	if resolved, isAlias, unambiguous := m.clientAliasTargetLocked(publicID); isAlias && unambiguous {
		canonicalID = resolved
		candidates = appendOrganizationPriceCandidate(candidates, resolved)
	}
	modelID := canonicalID
	if resolved, ok := m.modelAliases[modelID]; ok {
		modelID = resolved
		candidates = appendOrganizationPriceCandidate(candidates, resolved)
	}
	for _, realName := range m.realModelNamesForModelLocked(modelID) {
		candidates = appendOrganizationPriceCandidate(candidates, realName)
	}
	return candidates
}

func (m *Manager) projectOrganizationCatalog(response ModelsResponse, visibility scope.Context, policy *OrganizationPolicy) ModelsResponse {
	if policy == nil {
		return response
	}
	m.mu.RLock()
	defer m.mu.RUnlock()

	// globalByID indexes every model reachable in this scope by its real
	// internal id so a mapped entry can borrow created/owned_by from the route
	// it points at. response.Data is keyed by public/client id, which is not
	// the route id returned by resolveOrganizationMappingTargetLocked.
	globalByID := make(map[string]Model, len(m.allModels)+len(response.Data))
	for _, model := range m.allModels {
		if model.ID != "" {
			globalByID[model.ID] = model
		}
	}
	for _, model := range response.Data {
		if model.ID != "" {
			globalByID[model.ID] = model
		}
	}

	publicByID := make(map[string]Model, len(response.Data)+len(policy.mappings))
	for _, model := range response.Data {
		if !policy.allowlistAdmitsLocked(model.ID) {
			continue
		}
		if !m.organizationModelPricedLocked(policy, model.ID) {
			continue
		}
		publicByID[model.ID] = model
	}
	for modelID := range m.externalModelIDs {
		if !policy.allowlistAdmitsLocked(modelID) {
			continue
		}
		if !m.organizationModelPricedLocked(policy, modelID) {
			continue
		}
		publicByID[modelID] = Model{
			ID:      modelID,
			Object:  "model",
			Created: converterutil.GetCurrentTimestamp(),
			OwnedBy: "system",
		}
	}
	for source, target := range policy.mappings {
		if policy.AllowlistSet {
			if _, ok := policy.allowlist[source]; !ok {
				continue
			}
		}
		routeID, active := m.resolveOrganizationMappingTargetLocked(target)
		if !active || !m.modelVisibleInScopeLocked(routeID, visibility) {
			continue
		}
		if _, price := policy.ResolvePrice(m.organizationPriceCandidatesLocked(policy, source)...); price == nil {
			continue
		}
		model := Model{ID: source, Object: "model", OwnedBy: "system"}
		if sourceModel, ok := globalByID[routeID]; ok {
			model = sourceModel
			model.ID = source
		} else if sourceModel, ok := globalByID[target]; ok {
			model = sourceModel
			model.ID = source
		}
		if model.Object == "" {
			model.Object = "model"
		}
		publicByID[source] = model
	}

	result := make([]Model, 0, len(publicByID))
	for _, model := range publicByID {
		result = append(result, model)
	}
	slices.SortFunc(result, func(left, right Model) int {
		return strings.Compare(left.ID, right.ID)
	})
	return ModelsResponse{Object: response.Object, Data: result}
}

// allowlistAdmitsLocked is only the allowlist gate: it returns true for any id
// when no allowlist is configured. It is NOT a lock-held twin of inSurface and
// performs no mapping/routability check, so callers must pass ids that are
// already known to be routable (projectOrganizationCatalog feeds it entries
// straight from the routable global catalog).
func (p *OrganizationPolicy) allowlistAdmitsLocked(publicID string) bool {
	if p.AllowlistSet {
		_, ok := p.allowlist[publicID]
		return ok
	}
	return true
}

func (m *Manager) resolveOrganizationMappingTargetLocked(target string) (string, bool) {
	if _, ok := m.publicModelAliases[target]; ok {
		return "", false
	}
	if _, ok := m.acceptedModelAliases[target]; ok {
		return "", false
	}
	return m.clientCanonicalRouteTargetLocked(target)
}

func (m *Manager) modelVisibleInScopeLocked(modelID string, visibility scope.Context) bool {
	visibleCreds := m.visibleCredentialNamesLocked(visibility)
	return m.modelVisibleLocked(modelID, visibleCreds, visibility)
}

var (
	ErrOrganizationModelNotFound    = errors.New("organization model not found")
	ErrOrganizationPriceUnavailable = errors.New("organization price unavailable")
)

type profileIdentity struct {
	id     string
	source string
	sha256 string
}

func loadStrictOrganizationPriceProfile(profileID, link string) (map[string]*ModelPrice, profileIdentity, error) {
	data, err := LoadModelPriceBytes(link)
	if err != nil {
		return nil, profileIdentity{}, err
	}
	prices, sha256hex, err := DecodeStrictPriceProfile(data, "organization tariff")
	if err != nil {
		return nil, profileIdentity{}, err
	}
	return prices, profileIdentity{id: profileID, source: link, sha256: sha256hex}, nil
}

func ensureJSONEOF(label string, decoder *json.Decoder) error {
	if decoder == nil {
		return nil
	}
	if err := decoder.Decode(&struct{}{}); err != io.EOF {
		return fmt.Errorf("%s JSON contains trailing data", label)
	}
	return nil
}

func decodeStrictPriceRow(label, modelID string, row json.RawMessage) (*ModelPrice, error) {
	if bytes.Equal(bytes.TrimSpace(row), []byte("null")) {
		return nil, fmt.Errorf("%s %q: null price row", label, modelID)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(row, &fields); err != nil {
		return nil, fmt.Errorf("%s %q: price row must be an object: %w", label, modelID, err)
	}
	if len(fields) == 0 {
		return nil, fmt.Errorf("%s %q: empty price row", label, modelID)
	}
	known := modelPriceJSONFields()
	for field := range fields {
		if _, ok := known[field]; !ok {
			return nil, fmt.Errorf("%s %q: unknown price field %q", label, modelID, field)
		}
	}
	var price ModelPrice
	decoder := json.NewDecoder(bytes.NewReader(row))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&price); err != nil {
		return nil, fmt.Errorf("%s %q: %w", label, modelID, err)
	}
	if err := validateStrictImagePricing(fields, &price); err != nil {
		return nil, fmt.Errorf("%s %q: %w", label, modelID, err)
	}
	// This endpoint has no token or model charges. Both final USD prices
	// must be present in one row, and cannot be used on generative models.
	if modelID == "yandex-search" {
		rates := price.ToolCostPerCall
		valid := func(v float64) bool { return v > 0 && !math.IsInf(v, 0) }
		if len(fields) != 1 || len(rates) != 2 || !valid(rates["web_sync_day"]) || !valid(rates["web_sync_night"]) {
			return nil, fmt.Errorf("%s %q: expected only positive web_sync_day and web_sync_night in tool_cost_per_call", label, modelID)
		}
	} else if err := validateStrictToolAndModePricing(&price); err != nil {
		return nil, fmt.Errorf("%s %q: %w", label, modelID, err)
	}
	// A profile row need not repeat the provider: most rows (in a DB profile
	// or an org tariff file) omit litellm_provider and rely on the price
	// file loader's key-based inference. Without the same inference here,
	// billing rules that key off the provider -- Gemini's full-session 200k
	// tier in price_calculator.go, for one -- never fire for those rows and
	// the request is billed as if it were another provider's model. Fill it
	// only when the row left it empty; an explicit value always wins.
	if price.LiteLLMProvider == "" {
		if slash := strings.IndexByte(modelID, '/'); slash > 0 {
			price.LiteLLMProvider = modelID[:slash]
		} else {
			price.LiteLLMProvider = inferProviderFromModelName(modelID)
		}
	}
	// Unlike the lenient price-file loader (prepareLoadedPrice, which drops an
	// invalid schedule with a warning rather than failing the whole row), a
	// strict tariff/profile row rejects outright: a human publishing through
	// the admin UI is the best time to catch a bad schedule, and a strict row
	// reaching PriceAt unprepared would fall back to ad-hoc per-request
	// matching with no overlap/gap guarantee.
	if len(price.PricingSchedule) > 0 {
		if err := preparePricingSchedule(&price); err != nil {
			return nil, fmt.Errorf("%s %q: %w", label, modelID, err)
		}
	}
	hasPriceField := false
	for field := range fields {
		if known[field] {
			hasPriceField = true
			break
		}
	}
	if !hasPriceField {
		return nil, fmt.Errorf("%s %q: no recognized price field", label, modelID)
	}
	return &price, nil
}

func modelPriceJSONFields() map[string]bool {
	result := make(map[string]bool)
	t := reflect.TypeOf(ModelPrice{})
	for i := 0; i < t.NumField(); i++ {
		tag := t.Field(i).Tag.Get("json")
		name, _, _ := strings.Cut(tag, ",")
		if name == "" || name == "-" {
			continue
		}
		isPriceField := name != "litellm_provider" && name != "reasoning_tokens_additive" && name != "web_search_billing_unit" &&
			name != "image_request_defaults" && name != "input_images_free_per_request" && name != "rate" &&
			name != "reasoning_tokens_accounting" && name != "long_context_pricing_mode" && name != "image_generation_tool_model" &&
			name != "pricing_schedule"
		result[name] = isPriceField
	}
	return result
}

// validateStrictToolAndModePricing rejects values the lenient price-file
// loader would silently ignore: an unknown mode keeps the default billing,
// an unknown tool key is never charged, and a tool priced under both its
// canonical name and its alias at different prices is ambiguous.
func validateStrictToolAndModePricing(price *ModelPrice) error {
	if mode := strings.TrimSpace(price.LongContextPricingMode); mode != "" && !strings.EqualFold(mode, LongContextFullRequest200kInclusive) {
		return fmt.Errorf("long_context_pricing_mode %q is not supported (only %q)", mode, LongContextFullRequest200kInclusive)
	}
	if accounting := strings.TrimSpace(price.ReasoningTokensAccounting); accounting != "" && !strings.EqualFold(accounting, ReasoningTokensAccountingAuto) {
		return fmt.Errorf("reasoning_tokens_accounting %q is not supported (only %q)", accounting, ReasoningTokensAccountingAuto)
	}
	for tool, cost := range price.ToolCostPerCall {
		canonical, isAlias := toolCostAliases[tool]
		if !isAlias {
			canonical = tool
		}
		if canonical != ToolCodeExecution && canonical != ToolAttachmentSearch &&
			canonical != ToolCollectionsSearch && canonical != ToolWebFetch &&
			canonical != ToolMoonshotSearch && canonical != ToolMoonshotSearchPro &&
			canonical != ToolMoonshotFetch {
			return fmt.Errorf("tool_cost_per_call: unknown tool %q", tool)
		}
		if cost < 0 {
			return fmt.Errorf("tool_cost_per_call[%q] must not be negative", tool)
		}
		if isAlias {
			if canonicalCost, ok := price.ToolCostPerCall[canonical]; ok && canonicalCost != cost {
				return fmt.Errorf("tool_cost_per_call prices %q and its alias %q differently", canonical, tool)
			}
		}
	}
	if price.XSearchCostPerPost < 0 || price.XSearchCostPerProfile < 0 {
		return errors.New("x_search_cost_per_post and x_search_cost_per_profile must not be negative")
	}
	return nil
}

// validateStrictPriceReferences rejects a row naming a price row the profile
// does not have: a misspelled image_generation_tool_model would leave every
// image of that tool unbilled. References resolve through the same
// exact-then-normalized lookup the profile itself uses, so a reference matches
// the same row any other lookup would.
func validateStrictPriceReferences(label string, prices map[string]*ModelPrice, rows []decodedProfileRow) error {
	checkReference := func(modelID, selfKey, context, reference string) error {
		reference = strings.TrimSpace(reference)
		if reference == "" {
			return nil
		}
		matchedKey, _, ok := LookupProfilePriceKey(prices, reference)
		if ok && matchedKey == selfKey {
			return fmt.Errorf("%s %q%s: image_generation_tool_model must name another price row", label, modelID, context)
		}
		if !ok {
			return fmt.Errorf("%s %q%s: image_generation_tool_model %q has no price row in this profile",
				label, modelID, context, reference)
		}
		return nil
	}
	for _, row := range rows {
		selfKey := row.price.sourceRow
		if selfKey == "" {
			selfKey = strings.ToLower(strings.TrimSpace(row.modelID))
		}
		if err := checkReference(row.modelID, selfKey, "", row.price.ImageGenerationToolModel); err != nil {
			return err
		}
		// A schedule window's own override can change image_generation_tool_model
		// too (resolveScheduleWindow lets it override any ModelPrice field); the
		// base row's reference being valid says nothing about the window's.
		for window, resolved := range row.price.scheduleWindows {
			context := fmt.Sprintf(" pricing_schedule window %q", window)
			if err := checkReference(row.modelID, selfKey, context, resolved.ImageGenerationToolModel); err != nil {
				return err
			}
		}
	}
	return nil
}

func rejectDuplicateJSONKeys(data []byte) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	type frame struct {
		object    bool
		keys      map[string]struct{}
		expectKey bool
	}
	var stack []frame
	completeValue := func() {
		if len(stack) > 0 && stack[len(stack)-1].object && !stack[len(stack)-1].expectKey {
			stack[len(stack)-1].expectKey = true
		}
	}
	for {
		token, err := decoder.Token()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		switch value := token.(type) {
		case json.Delim:
			switch value {
			case '{':
				stack = append(stack, frame{object: true, keys: map[string]struct{}{}, expectKey: true})
			case '}':
				stack = stack[:len(stack)-1]
				completeValue()
			case '[':
				stack = append(stack, frame{})
			case ']':
				stack = stack[:len(stack)-1]
				completeValue()
			}
		case string:
			if len(stack) == 0 || !stack[len(stack)-1].object {
				completeValue()
				continue
			}
			top := &stack[len(stack)-1]
			if top.expectKey {
				if _, exists := top.keys[value]; exists {
					return fmt.Errorf("duplicate JSON key %q", value)
				}
				top.keys[value] = struct{}{}
				top.expectKey = false
			} else {
				top.expectKey = true
			}
		default:
			completeValue()
		}
	}
}
