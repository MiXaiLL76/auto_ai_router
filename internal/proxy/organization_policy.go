package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
)

func (p *Proxy) effectiveOrganizationPolicy(info *dbmodels.TokenInfo) (*routermodels.OrganizationPolicy, string, bool) {
	if p == nil || info == nil || info.IsMasterKey {
		return nil, "", false
	}
	registry := p.organizationPolicies.Load()
	if registry == nil || registry.Empty() {
		return nil, "", false
	}

	// Only the token's own organization counts as a direct organization here.
	// info.OrganizationID is documented as "resolved from token or team", so it
	// must not be used as a fallback: a team-derived organization would then be
	// admitted through the direct branch and skip the TeamDangling /
	// TeamOrganizationDangling checks below.
	directOrg := info.DirectOrganizationID
	if directOrg != "" {
		policy, ok := registry.Policy(directOrg)
		if !ok {
			return nil, "", false
		}
		if info.DirectOrganizationDangling {
			return nil, directOrg, true
		}
		return policy, directOrg, false
	}

	teamOrg := info.TeamOrganizationID
	if teamOrg == "" {
		return nil, "", false
	}
	policy, ok := registry.Policy(teamOrg)
	if !ok {
		return nil, "", false
	}
	if info.TeamDangling || info.TeamOrganizationDangling {
		return nil, teamOrg, true
	}
	return policy, teamOrg, false
}

func (p *Proxy) OrganizationPolicyForTokenInfo(info *dbmodels.TokenInfo) (*routermodels.OrganizationPolicy, bool) {
	policy, _, dangling := p.effectiveOrganizationPolicy(info)
	return policy, dangling
}

func (p *Proxy) selectOrganizationPolicy(w http.ResponseWriter, logCtx *RequestLogContext) (*routermodels.OrganizationPolicy, bool) {
	policy, organizationID, dangling := p.effectiveOrganizationPolicy(logCtx.TokenInfo)
	if dangling {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusForbidden
		logCtx.ErrorMsg = "Organization not available"
		logCtx.Logged = true
		WriteErrorForbidden(w, "Forbidden")
		return nil, false
	}
	if policy == nil {
		return nil, true
	}
	logCtx.OrganizationPolicy = policy
	logCtx.BillingProfileID = policy.PriceProfileID
	logCtx.BillingProfileSHA256 = policy.ProfileSHA256
	logCtx.BillingOrganizationID = organizationID
	if logCtx.TokenInfo != nil && logCtx.TokenInfo.OrganizationID != organizationID {
		logCtx.TokenInfo = logCtx.TokenInfo.Clone()
		logCtx.TokenInfo.OrganizationID = organizationID
	}
	return policy, true
}

func (p *Proxy) admitOrganizationModel(
	w http.ResponseWriter,
	r *http.Request,
	body []byte,
	publicModelID string,
	logCtx *RequestLogContext,
) ([]byte, string, string, bool) {
	policy, ok := p.selectOrganizationPolicy(w, logCtx)
	if !ok {
		return nil, "", "", false
	}
	if !policy.HasCustomPricing() {
		return body, "", "", true
	}

	if !p.admitCustomOrganizationModel(w, r, publicModelID, logCtx) {
		return nil, "", "", false
	}
	// The public → canonical → model → real chain always lands on RealModelID
	// (each replacement overwrites the model field unconditionally), so rewrite
	// the body once instead of parsing and re-serializing it up to three times.
	if logCtx.RealModelID != publicModelID {
		body = replaceModelInBodyPreserveContentType(body, r.Header.Get("Content-Type"), publicModelID, logCtx.RealModelID)
	}

	return body, logCtx.ModelID, logCtx.RealModelID, true
}

// admitCustomOrganizationModel applies the selected organization's catalog,
// mappings and price profile before HTTP or WebSocket provider selection.
func (p *Proxy) admitCustomOrganizationModel(w http.ResponseWriter, r *http.Request, publicModelID string, logCtx *RequestLogContext) bool {
	policy := logCtx.OrganizationPolicy
	resolution, err := p.modelManager.ResolveOrganizationModelScoped(policy, publicModelID, logCtx.Scope)
	if err != nil {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusNotFound
		logCtx.ErrorMsg = fmt.Sprintf("Model %s not found", publicModelID)
		logCtx.Logged = true
		WriteErrorNotFound(w, logCtx.ErrorMsg)
		return false
	}

	candidates := modelNameCandidates(resolution.PublicModelID, resolution.CanonicalModelID, resolution.ModelID)
	if !p.isAnyModelAllowedForToken(logCtx.TokenInfo, candidates) {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusForbidden
		logCtx.ErrorMsg = "Model not allowed"
		WriteErrorForbidden(w, "Model not allowed")
		return false
	}
	if resolution.ModelPrice == nil {
		// Log and count the refusal: this path sets Logged below, so the
		// request never reaches spend logging, and without a line here a
		// misconfigured tariff profile shows up only as a bare 503 to the
		// client with nothing in the router logs or request metrics.
		p.logger.ErrorContext(r.Context(), "Organization model pricing unavailable",
			"organization_id", policy.OrganizationID,
			"price_profile_id", policy.PriceProfileID,
			"model", publicModelID,
			"resolved_model_id", resolution.ModelID,
			"real_model_id", resolution.RealModelID,
			"path", r.URL.Path,
			"request_id", logCtx.RequestID,
		)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusServiceUnavailable
		logCtx.ErrorMsg = "model pricing unavailable"
		logCtx.Logged = true
		p.metrics.RecordRequest("", r.URL.Path, publicModelID, http.StatusServiceUnavailable, time.Since(logCtx.StartTime))
		WriteErrorServiceUnavailable(w, "Model pricing unavailable")
		return false
	}

	logCtx.PublicModelID = resolution.PublicModelID
	logCtx.CanonicalModelID = resolution.CanonicalModelID
	logCtx.ModelID = resolution.ModelID
	if resolution.IsPublicAlias {
		// Mirrors the non-custom-pricing path (orchestrator.go's ResolvePublicModelAlias
		// branch): the alias, not its target, must be recorded as the spend model group.
		logCtx.PublicAliasID = resolution.PublicModelID
	}
	logCtx.RealModelID = resolution.RealModelID
	resolvedPrice, window, source := p.resolveOrganizationPriceAt(r.Context(), logCtx, policy, keyHashForPricing(logCtx.TokenInfo), resolution.PriceModelID, resolution.ModelPrice)
	logCtx.setBillingPrice(resolution.PriceModelID, resolvedPrice, window)
	applyPriceSourceToLogCtx(logCtx, source)

	return true
}

// resolveOrganizationPriceAt computes the price, pricing_schedule window,
// and price-source metadata for priceModelID - the shape every org-price
// dispatch surface needs once its own authorization checks pass
// (admitOrganizationModel for chat/image, videoPrice for video jobs): a
// non-nil policy goes through effectiveOrganizationPrice's shadow/canary/
// full rollout decision and then applies this request's own override layer
// at `at`; a nil policy is a plain file-sourced lookup among candidates.
// Kept in one place so a future change to how pricing_schedule or a new
// rollout mode interacts with organization pricing is made once instead of
// once per calling surface - see PR #546 review: billing_price_window
// needed a separate follow-up fix here and at video.go specifically because
// the two surfaces had independently duplicated this.
//
// basePrice is the already-resolved candidate row a non-nil policy prices;
// candidates are the names to look up when policy is nil. Whether policy is
// nil here (as opposed to non-nil but HasCustomPricing()==false) is each
// caller's own authorization decision made beforehand - admitOrganizationModel
// never reaches this call with a policy that lacks custom pricing (it
// returns earlier in that case), and videoPrice branches on policy != nil
// the same way before calling in with either a real policy or nil. This
// helper mirrors whichever branch the caller already took; it does not
// re-decide it.
func (p *Proxy) resolveOrganizationPriceAt(
	ctx context.Context,
	logCtx *RequestLogContext,
	policy *routermodels.OrganizationPolicy,
	keyHash string,
	priceModelID string,
	basePrice *routermodels.ModelPrice,
	candidates ...string,
) (*routermodels.ModelPrice, string, priceSourceInfo) {
	at := logCtx.priceInstant()
	snapshot := p.requestBillingPrices(logCtx)
	if policy != nil {
		effectivePrice, source := p.effectiveOrganizationPrice(ctx, policy, keyHash, priceModelID, basePrice)
		resolved, window := snapshot.ApplyAt(at, priceModelID, effectivePrice)
		return resolved, window, source
	}
	_, resolved, window := snapshot.LookupAt(at, candidates...)
	return resolved, window, priceSourceInfo{Source: priceSourceFile}
}

// applyPriceSourceToLogCtx records which price actually billed the request.
// BillingProfileID/BillingProfileSHA256 are set in selectOrganizationPolicy
// from the organization's file-loaded profile, before the price itself is
// resolved; when source is "db" they must be overwritten here, or spend
// metadata would keep claiming the file checksum for a charge that came
// from a different payload entirely.
func applyPriceSourceToLogCtx(logCtx *RequestLogContext, source priceSourceInfo) {
	logCtx.BillingPriceSource = source.Source
	logCtx.BillingPriceLive = source.Live
	if source.Source != priceSourceDB {
		return
	}
	logCtx.BillingProfileSHA256 = source.SHA256
	logCtx.BillingProfileVersion = source.Version
}

// keyHashForPricing names the request for canary's stable per-key bucketing
// (Rollout.UseDB): the verification token's own hash, so one key's traffic
// never flaps between the file and DB price sources as the rollout
// percentage or other keys change. Empty for a nil TokenInfo -- UseDB still
// buckets it deterministically, just not usefully; that case has no
// organization policy to begin with.
func keyHashForPricing(info *dbmodels.TokenInfo) string {
	if info == nil {
		return ""
	}
	return info.Token
}

// priceShadowComparisonWarnings and priceSourceFallbackWarnings hold the
// (profile, DB version, model, outcome) tuples already warned about, so one
// mismatched or not-yet-migrated profile logs once instead of on every
// request for the whole rollout window -- the same reasoning and mechanism
// as missingPriceReferenceWarnings above. A new DB profile version or a
// changed file-side ProfileSHA256 is a different key, so it is free to warn
// again: the discrepancy may be a different one now. They are two separate
// maps (not one shared by both outcomes) only so a profile that disagreed
// in shadow and later, in canary, still has nothing in the DB gets its own
// fresh warning for the new situation.
var (
	priceShadowComparisonWarnings sync.Map
	priceSourceFallbackWarnings   sync.Map
)

const (
	priceSourceFile = "file"
	priceSourceDB   = "db"
)

// priceSourceInfo identifies which price actually billed a request: the
// file-sourced organization tariff (the default), a DB-only organization's
// own baseline (its policy snapshot, Live: false), or a specific version of
// the DB-sourced price profile once canary/full selects it live (Live:
// true). Callers record this on audit trails (spend metadata, video
// settlement) instead of always claiming the file source, so the recorded
// checksum always matches whatever rate was actually charged; Live tells
// billingPriceResolver whether an ImageGenerationToolModel reference must
// follow a live priceProfileStore lookup or stay on the same snapshot the
// base price came from (see RequestLogContext.BillingPriceLive's doc
// comment on why mixing the two is a bug, not a simplification).
type priceSourceInfo struct {
	Source  string // priceSourceFile or priceSourceDB
	Version string // the DB price-profile version; empty for the file source
	SHA256  string // digest of whichever side was actually billed
	Live    bool   // true only when Source is priceSourceDB because of a live priceProfileStore lookup this call
}

// effectiveOrganizationPrice decides which price actually bills this
// request. While the air_rollout row's prices stage is "shadow"
// (Rollout.Shadow), it never changes what's billed: filePrice is returned
// unchanged, and logPriceShadowComparison only compares the DB-sourced
// price against it and logs a disagreement. Outside shadow,
// Rollout.UseDB(keyHash) decides per request -- a stable bucket for canary,
// always for full -- whether to bill from the DB-sourced price profile
// instead of the baseline. A model the DB profile has no price for, or
// whose profile is Stale (the most recent sync could not refresh it -- see
// PriceProfileStore.Replace), falls back to the baseline price (logged
// once; see priceSourceFallbackWarnings) rather than leaving the request
// unbilled or billing an indefinitely-old DB rate that no longer reflects
// the latest completed sync.
//
// "Baseline" (filePrice/baselineSource below) is not always file-sourced:
// for a DB-only organization (policy.DBSourced(), built by
// BuildDBOrganizationPolicies from an air_org_policy row with no
// model_prices_link at all), filePrice is that policy's own price
// snapshot -- itself DB-derived -- and baselineSource is labeled
// priceSourceDB (with the snapshot's version/digest, Live: false) so
// spend metadata never claims a database organization's charge came from a
// file tariff with no version. A config.yaml organization's baseline stays
// priceSourceFile exactly as before.
func (p *Proxy) effectiveOrganizationPrice(ctx context.Context, policy *routermodels.OrganizationPolicy, keyHash, priceModelID string, filePrice *routermodels.ModelPrice) (*routermodels.ModelPrice, priceSourceInfo) {
	baselineSource := priceSourceInfo{Source: priceSourceFile}
	if policy != nil {
		baselineSource.SHA256 = policy.ProfileSHA256
		if policy.DBSourced() {
			baselineSource.Source = priceSourceDB
			baselineSource.Version = policy.ProfileVersion
		}
	}
	if p.priceProfileStore == nil || p.rolloutStore == nil || policy == nil || policy.PriceProfileID == "" {
		return filePrice, baselineSource
	}
	rollout := p.rolloutStore.Prices()
	if rollout.Shadow() {
		p.logPriceShadowComparison(ctx, policy, priceModelID, filePrice)
		return filePrice, baselineSource
	}
	if !rollout.UseDB(keyHash) {
		return filePrice, baselineSource
	}
	fields := []any{
		"organization_id", policy.OrganizationID,
		"price_profile_id", policy.PriceProfileID,
		"model_id", priceModelID,
	}
	dbProfile, ok := p.priceProfileStore.Profile(policy.PriceProfileID)
	if !ok {
		p.warnPriceEventOnce(ctx, &priceSourceFallbackWarnings, "missing-profile", policy, "", priceModelID,
			"Price source: no DB price profile, billing from file", fields)
		return filePrice, baselineSource
	}
	if dbProfile.Stale {
		p.warnPriceEventOnce(ctx, &priceSourceFallbackWarnings, "stale-profile", policy, dbProfile.Version, priceModelID,
			"Price source: DB price profile is stale (not refreshed by the latest sync), billing from file", fields)
		return filePrice, baselineSource
	}
	dbPrice, ok := dbProfile.Price(priceModelID)
	if !ok {
		p.warnPriceEventOnce(ctx, &priceSourceFallbackWarnings, "missing-price", policy, dbProfile.Version, priceModelID,
			"Price source: no DB price for this model, billing from file", fields)
		return filePrice, baselineSource
	}
	return dbPrice, priceSourceInfo{Source: priceSourceDB, Version: dbProfile.Version, SHA256: dbProfile.SHA256, Live: true}
}

// logPriceShadowComparison compares the file-sourced price this request was
// just billed from against the DB-sourced price profile, and logs (once per
// distinct outcome; see priceShadowComparisonWarnings) when they disagree.
// Called only from effectiveOrganizationPrice's shadow branch, so it never
// changes what the request is billed.
//
// The comparison itself (modelPricesEqual) is cached by (profile, file SHA,
// DB version, model) in priceShadowComparisonResults: a scheduled model's
// equality check resolves and marshals a row at every hour of the week, and
// every admitted request during the shadow window would otherwise redo that
// work from scratch even though the same profile/file pair already agreed.
// A new DB version or a changed file SHA is a different key, so it is free
// to be compared fresh - the discrepancy may be a different one now.
func (p *Proxy) logPriceShadowComparison(ctx context.Context, policy *routermodels.OrganizationPolicy, priceModelID string, filePrice *routermodels.ModelPrice) {
	dbProfile, ok := p.priceProfileStore.Profile(policy.PriceProfileID)
	fields := []any{
		"organization_id", policy.OrganizationID,
		"price_profile_id", policy.PriceProfileID,
		"model_id", priceModelID,
	}
	if !ok {
		p.warnPriceEventOnce(ctx, &priceShadowComparisonWarnings, "missing-profile", policy, "", priceModelID,
			"Price shadow comparison: no DB price profile", fields)
		return
	}
	dbPrice, ok := dbProfile.Price(priceModelID)
	if !ok {
		p.warnPriceEventOnce(ctx, &priceShadowComparisonWarnings, "missing-price", policy, dbProfile.Version, priceModelID,
			"Price shadow comparison: no DB price for this model", fields)
		return
	}
	if !p.cachedModelPricesEqual(policy, dbProfile.Version, priceModelID, filePrice, dbPrice) {
		p.warnPriceEventOnce(ctx, &priceShadowComparisonWarnings, "disagree", policy, dbProfile.Version, priceModelID,
			"Price shadow comparison: file and DB prices disagree", append(fields, "file_price", filePrice, "db_price", dbPrice))
		return
	}
	p.logger.DebugContext(ctx, "Price shadow comparison: file and DB prices agree", fields...)
}

// priceShadowComparisonResults caches modelPricesEqual's result by (profile,
// file SHA, DB version, model), the same key shape warnPriceEventOnce's dedup
// already uses, so repeated requests for an unchanged profile/file pair do
// not re-resolve and re-marshal a scheduled model's rows at every hour of
// the week for no new information.
//
// Every price-profile sync (a new DB version, or a changed file SHA) adds a
// fresh set of keys that the old ones can never be looked up under again -
// a long-running router accumulates them forever otherwise, with nothing in
// this map ever evicted. Rather than track per-key staleness (the key
// carries no timestamp, and nothing else here observes a sync completing),
// cap the map at a generous size and reset it wholesale once that's
// exceeded: a reset only costs a round of cache misses - modelPricesEqual
// is re-run, not a wrong result - so an approximate, racy count is fine.
var (
	priceShadowComparisonResults      sync.Map
	priceShadowComparisonResultsCount atomic.Int64
	// priceShadowComparisonResultsMaxEntries is a var, not a const, only so a
	// test can shrink it to force the reset path without manufacturing
	// thousands of distinct keys.
	priceShadowComparisonResultsMaxEntries int64 = 10_000
)

func (p *Proxy) cachedModelPricesEqual(policy *routermodels.OrganizationPolicy, dbVersion, modelID string, filePrice, dbPrice *routermodels.ModelPrice) bool {
	key := strings.Join([]string{policy.PriceProfileID, policy.ProfileSHA256, dbVersion, modelID}, "\x00")
	if cached, ok := priceShadowComparisonResults.Load(key); ok {
		return cached.(bool)
	}
	equal := modelPricesEqual(filePrice, dbPrice)
	if _, loaded := priceShadowComparisonResults.LoadOrStore(key, equal); !loaded {
		if priceShadowComparisonResultsCount.Add(1) > priceShadowComparisonResultsMaxEntries {
			priceShadowComparisonResults.Range(func(k, _ any) bool {
				priceShadowComparisonResults.Delete(k)
				return true
			})
			priceShadowComparisonResultsCount.Store(0)
		}
	}
	return equal
}

// warnPriceEventOnce logs message at Warn the first time this exact
// (profile, file SHA, DB version, model, outcome) tuple is seen in store,
// and is a silent no-op on every later request that repeats it.
func (p *Proxy) warnPriceEventOnce(ctx context.Context, store *sync.Map, outcome string, policy *routermodels.OrganizationPolicy, dbVersion, modelID string, message string, fields []any) {
	key := strings.Join([]string{policy.PriceProfileID, policy.ProfileSHA256, dbVersion, modelID, outcome}, "\x00")
	if _, warned := store.LoadOrStore(key, struct{}{}); warned {
		return
	}
	p.logger.WarnContext(ctx, message+" (logged once)", fields...)
}

// modelPricesEqual compares two prices for billing purposes: it must treat
// a nil map/slice field (the file source never set it) as equal to an
// explicit empty one (the DB payload set it to {}/[]), since both bill
// identically. reflect.DeepEqual would not: it distinguishes nil from
// empty, so one tariff omitting tool_cost_per_call and the other setting it
// to {} would otherwise log a disagreement despite neither ever charging a
// tool. Every ModelPrice field relevant to billing has an "omitempty" JSON
// tag that already folds nil and empty collections into the same omitted
// output, so marshaling both sides and comparing the bytes normalizes this
// for every such field at once, present or future, without listing them.
//
// A pricing_schedule needs its own comparison first: comparing the raw
// schedules byte-for-byte would false-positive on two numerically identical
// windows written differently (1e-6 vs 0.000001), and comparing the base
// rows alone would ignore the schedule entirely. Instead, when either side
// has one, both are resolved at every hour of the week and the *resolved*
// rows are compared slot by slot - safe to recurse into modelPriceBytesEqual
// since a resolved row has its own PricingSchedule cleared.
func modelPricesEqual(a, b *routermodels.ModelPrice) bool {
	if a == nil || b == nil {
		return a == b
	}
	if len(a.PricingSchedule) == 0 && len(b.PricingSchedule) == 0 {
		return modelPriceBytesEqual(a, b)
	}
	for slot := range routermodels.WeekHours {
		at := scheduleWeekAnchor.Add(time.Duration(slot) * time.Hour)
		ra, _ := a.PriceAt(at)
		rb, _ := b.PriceAt(at)
		if !modelPriceBytesEqual(ra, rb) {
			return false
		}
	}
	return true
}

// scheduleWeekAnchor is Monday 00:00 UTC of an arbitrary reference week, used
// only to generate the week's routermodels.WeekHours instants for
// modelPricesEqual's slot-by-slot comparison - the calendar date is
// irrelevant, PriceAt only reads the weekday and hour off it.
var scheduleWeekAnchor = func() time.Time {
	ref := time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC)
	return ref.AddDate(0, 0, -routermodels.MondayIndex(ref.Weekday()))
}()

func modelPriceBytesEqual(a, b *routermodels.ModelPrice) bool {
	if a == nil || b == nil {
		return a == b
	}
	aJSON, aErr := json.Marshal(a)
	bJSON, bErr := json.Marshal(b)
	if aErr != nil || bErr != nil {
		return false
	}
	return bytes.Equal(aJSON, bJSON)
}

func (p *Proxy) IsOrganizationModelAllowedForToken(
	tokenInfo *dbmodels.TokenInfo,
	policy *routermodels.OrganizationPolicy,
	publicModelID string,
) bool {
	if p == nil || p.modelManager == nil || policy == nil {
		return false
	}
	if !policy.HasCustomPricing() {
		return p.IsModelAllowedForToken(tokenInfo, publicModelID)
	}
	resolution, err := p.modelManager.ResolveOrganizationModel(policy, publicModelID)
	if err != nil {
		return false
	}
	return p.isAnyModelAllowedForToken(tokenInfo, modelNameCandidates(resolution.PublicModelID, resolution.CanonicalModelID, resolution.ModelID))
}

func (p *Proxy) resolveRetryBillingPrice(
	logCtx *RequestLogContext,
	publicModelID string,
	modelID string,
	realModelID string,
) (string, *routermodels.ModelPrice, string) {
	if logCtx != nil && logCtx.OrganizationPolicy.HasCustomPricing() {
		return logCtx.PriceModelID, logCtx.ModelPrice, logCtx.PriceWindow
	}
	id, price, window := p.requestBillingPrices(logCtx).LookupAt(logCtx.priceInstant(), publicModelID, modelID, realModelID)
	if price == nil {
		return modelID, nil, ""
	}
	return id, price, window
}

func replaceModelInBodyPreserveContentType(body []byte, contentType, oldModel, newModel string) []byte {
	if oldModel == "" || newModel == "" || oldModel == newModel {
		return body
	}
	if replaced, err := replaceRequestModel(body, contentType, newModel); err == nil {
		return replaced
	}
	return body
}

func modelNameCandidates(publicModelID, canonicalModelID, modelID string) []string {
	return []string{publicModelID, canonicalModelID, modelID}
}

func (p *Proxy) isAnyModelAllowedForToken(tokenInfo *dbmodels.TokenInfo, candidates []string) bool {
	if tokenInfo == nil || !p.strictAllTeamModelsACL {
		return true
	}
	var matcher dbmodels.ModelScopeMatcher
	if p.modelManager != nil {
		matcher = func(_ string, allowedModels []string) bool {
			return p.modelManager.IsAnyModelIDAllowedByScope(candidates, allowedModels)
		}
	}
	return tokenInfo.IsModelAllowedByPolicy(candidates[0], matcher, dbmodels.ModelAccessPolicy{
		StrictAllTeamModelsACL: true,
	})
}
