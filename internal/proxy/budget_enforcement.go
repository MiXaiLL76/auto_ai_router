package proxy

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
)

type reservedEntity struct {
	key    string
	amount float64
}

type budgetLevel struct {
	entity    string
	level     dbmodels.BudgetLevel
	window    string // budget_duration of a key budget window, empty for the other levels
	maxBudget *float64
	dbSpend   float64
	rpm       *int64
	tpm       *int64
}

func entityKind(entity string) string {
	if kind, _, ok := strings.Cut(entity, ":"); ok {
		return kind
	}
	return "key"
}

// budgetExceededMessage is the client-facing text of a 402 budget refusal.
// The key's own limit gets its own wording so a client can tell it from a
// limit of the key's holder, and a key budget window names its duration
// ("Key 1d budget exceeded"); every level above the key keeps the
// long-standing "Budget exceeded".
func budgetExceededMessage(level dbmodels.BudgetLevel, window string) string {
	switch {
	case level == dbmodels.BudgetLevelKey && window != "":
		return "Key " + window + " budget exceeded"
	case level == dbmodels.BudgetLevelKey:
		return "Key budget exceeded"
	default:
		return "Budget exceeded"
	}
}

func dereferenceFloat(value *float64) float64 {
	if value == nil {
		return 0
	}
	return *value
}

func limitOrUnlimited(value *int64) int {
	if value == nil {
		return -1
	}
	return int(*value)
}

// budgetLevels mirrors LiteLLM's independently enforced token, user (UserLimited),
// team, organization, and membership hierarchy.
func budgetLevels(info *dbmodels.TokenInfo) []budgetLevel {
	if info == nil {
		return nil
	}
	levels := []budgetLevel{{
		entity:    "token:" + info.Token,
		level:     dbmodels.BudgetLevelKey,
		maxBudget: info.MaxBudget,
		dbSpend:   info.Spend,
		rpm:       info.RPMLimit,
		tpm:       info.TPMLimit,
	}}
	levels = append(levels, budgetWindowLevels(info)...)
	if info.UserLimited() && info.UserID != "" {
		levels = append(levels, budgetLevel{
			entity:    "user:" + info.UserID,
			level:     dbmodels.BudgetLevelUser,
			maxBudget: info.UserMaxBudget,
			dbSpend:   dereferenceFloat(info.UserSpend),
			rpm:       info.UserRPMLimit,
			tpm:       info.UserTPMLimit,
		})
	}
	if info.TeamID != "" {
		levels = append(levels, budgetLevel{
			entity:    "team:" + info.TeamID,
			level:     dbmodels.BudgetLevelTeam,
			maxBudget: info.TeamMaxBudget,
			dbSpend:   dereferenceFloat(info.TeamSpend),
			rpm:       info.TeamRPMLimit,
			tpm:       info.TeamTPMLimit,
		})
	}
	if info.OrganizationID != "" {
		levels = append(levels, budgetLevel{
			entity:    "org:" + info.OrganizationID,
			level:     dbmodels.BudgetLevelOrganization,
			maxBudget: info.OrgMaxBudget,
			dbSpend:   dereferenceFloat(info.OrgSpend),
			rpm:       info.OrgRPMLimit,
			tpm:       info.OrgTPMLimit,
		})
	}
	if info.TeamID != "" && info.UserID != "" {
		levels = append(levels, budgetLevel{
			entity:    "teammember:" + info.TeamID + ":" + info.UserID,
			level:     dbmodels.BudgetLevelTeamMember,
			maxBudget: info.TeamMemberMaxBudget,
			dbSpend:   dereferenceFloat(info.TeamMemberSpend),
			rpm:       info.TeamMemberRPMLimit,
			tpm:       info.TeamMemberTPMLimit,
		})
	}
	if info.OrganizationID != "" && info.UserID != "" {
		levels = append(levels, budgetLevel{
			entity:    "orgmember:" + info.OrganizationID + ":" + info.UserID,
			level:     dbmodels.BudgetLevelOrganizationMember,
			maxBudget: info.OrgMemberMaxBudget,
			dbSpend:   dereferenceFloat(info.OrgMemberSpend),
			rpm:       info.OrgMemberRPMLimit,
			tpm:       info.OrgMemberTPMLimit,
		})
	}
	return levels
}

// budgetWindowLevels are the key's budget windows, each a level of its own.
// The counter is named after the window's start, so a new window starts a
// new counter instead of resetting one.
func budgetWindowLevels(info *dbmodels.TokenInfo) []budgetLevel {
	var levels []budgetLevel
	for _, window := range info.BudgetWindows {
		if window.Start.IsZero() {
			continue
		}
		levels = append(levels, budgetLevel{
			entity:    "token:" + info.Token + ":window:" + window.Duration + ":" + strconv.FormatInt(window.Start.Unix(), 10),
			level:     dbmodels.BudgetLevelKey,
			window:    window.Duration,
			maxBudget: &window.MaxBudget,
			dbSpend:   window.Spend,
		})
	}
	return levels
}

var completionTokenLimitFields = [...]string{"max_completion_tokens", "max_tokens", "max_output_tokens"}

type completionTokenLimits [len(completionTokenLimitFields)]float64

func (p *Proxy) estimateCompletionTokens(body []byte) int {
	return p.completionTokensForLimits(scanCompletionTokenLimits(body))
}

func (p *Proxy) estimateCompletionTokensFromRaw(raw map[string]interface{}) int {
	var limits completionTokenLimits
	for i, key := range completionTokenLimitFields {
		limits[i], _ = raw[key].(float64)
	}
	return p.completionTokensForLimits(limits)
}

func (p *Proxy) completionTokensForLimits(limits completionTokenLimits) int {
	for _, limit := range limits {
		if limit > 0 {
			return int(limit)
		}
	}
	if p.defaultEstimatedCompletionTokens > 0 {
		return p.defaultEstimatedCompletionTokens
	}
	return 1000
}

// Scan the request in place. Walking numeric tokens also preserves the
// full decoder's rejection of out-of-range floats in unrelated fields.
func scanCompletionTokenLimits(body []byte) completionTokenLimits {
	decoder := jsontext.NewDecoder(bytes.NewBuffer(body), jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true))
	if token, err := decoder.ReadToken(); err != nil || token.Kind() != '{' {
		return completionTokenLimits{}
	}
	var limits completionTokenLimits
	for decoder.PeekKind() != '}' {
		key, err := decoder.ReadToken()
		if err != nil {
			return completionTokenLimits{}
		}
		index := slices.Index(completionTokenLimitFields[:], key.String())
		value, err := readCompletionLimitValue(decoder)
		if err != nil {
			return completionTokenLimits{}
		}
		if index >= 0 {
			limits[index] = value
		}
	}
	if _, err := decoder.ReadToken(); err != nil {
		return completionTokenLimits{}
	}
	if _, err := decoder.ReadToken(); err != io.EOF {
		return completionTokenLimits{}
	}
	return limits
}

func readCompletionLimitValue(decoder *jsontext.Decoder) (float64, error) {
	value, err := decoder.ReadToken()
	if err != nil {
		return 0, err
	}
	if value.Kind() == jsontext.KindNumber {
		return value.Float()
	}
	for decoder.StackDepth() > 1 {
		token, err := decoder.ReadToken()
		if err != nil {
			return 0, err
		}
		if token.Kind() == jsontext.KindNumber {
			if _, err := token.Float(); err != nil {
				return 0, err
			}
		}
	}
	return 0, nil
}

func (p *Proxy) estimateRequestCost(logCtx *RequestLogContext, publicModelID, modelID, realModelID string, body []byte) (float64, bool) {
	if p.priceRegistry == nil {
		return 0, false
	}
	// Mirror final billing: reserve against the client-facing model price first,
	// then fall back to the provider-facing real model if the alias is unpriced.
	// Cached via logCtx so logSpendToLiteLLMDB reuses this exact resolution.
	_, modelPrice := p.resolveBillingPrice(logCtx, publicModelID, modelID, realModelID)
	if modelPrice == nil {
		return 0, false
	}
	promptTokens, completionTokens := p.estimateRequestTokens(logCtx, logCtx.Credential, realModelID, body)
	usage := &converter.TokenUsage{
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
	}
	costs := modelPrice.CalculateCosts(usage)
	if costs == nil {
		return 0, false
	}
	logCtx.applyCostMargin(costs)
	return costs.TotalCost, true
}

// estimateRequestTokens counts the prompt and completion tokens the request to
// cred is reserved for. The prompt count depends on the destination (see
// promptBodyForEstimate), so a retry on another route can need a different
// reservation for the same client body. A body that is not JSON -- a multipart
// image edit, for one -- has no prompt count to read, but still reserves the
// default completion estimate, as it always did.
func (p *Proxy) estimateRequestTokens(logCtx *RequestLogContext, cred *config.CredentialConfig, realModelID string, body []byte) (promptTokens, completionTokens int) {
	// With local tokenization disabled, reserve for completion tokens only.
	if !p.tiktokenEnabled {
		return 0, p.estimateCompletionTokens(body)
	}
	raw, decoded := decodeRequestBody(promptBodyForEstimate(cred, realModelID, body))
	if decoded {
		promptTokens = estimatePromptTokensBySample(raw, realModelID)
		p.rememberPromptCount(logCtx, cred, realModelID, body, promptTokens)
	}
	promptTokens = addNativeWSHistoryTokens(logCtx.Context(), promptTokens)
	completionTokens = p.estimateCompletionTokensFromRaw(raw)
	return promptTokens, completionTokens
}

func (p *Proxy) spendTrackingEnabled() bool {
	return p.postgresSpendTrackingEnabled() ||
		p.kafkaLog != nil && p.kafkaLog.IsEnabled()
}

func (p *Proxy) postgresSpendTrackingEnabled() bool {
	if p.LiteLLMDB == nil || !p.LiteLLMDB.IsEnabled() {
		return false
	}
	manager, ok := p.LiteLLMDB.(interface{ SpendLoggingEnabled() bool })
	if !ok {
		return true
	}
	return manager.SpendLoggingEnabled()
}

// checkModelPriceAvailable resolves and caches the billing price for modelID
// on logCtx and, when spend tracking is enabled and no price exists, fails
// the request closed with a 503 instead of letting it reach a provider.
//
// This must be called from every path that can actually forward a request to
// a provider or a fallback proxy — not just from enforceBudgetAndRateLimits —
// because applyCredentialCompatibilityRouting's TryFallbackProxy branch can
// forward and return before enforceBudgetAndRateLimits ever runs. See PR
// #96/#115 follow-up review TODO 1.
func (p *Proxy) checkModelPriceAvailable(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	modelID string,
	realModelID string,
) bool {
	publicModelID := modelID
	if logCtx != nil && logCtx.PublicModelID != "" {
		publicModelID = logCtx.PublicModelID
	}
	priceModelID, modelPrice := lookupBillingModelPrice(p.priceRegistry, publicModelID, modelID, realModelID)
	if logCtx != nil {
		priceModelID, modelPrice = p.resolveBillingPrice(logCtx, publicModelID, modelID, realModelID)
	}
	if modelPrice == nil && p.spendTrackingEnabled() {
		requestID := ""
		if logCtx != nil {
			requestID = logCtx.RequestID
		}
		p.logger.ErrorContext(r.Context(), "Model price unavailable; request rejected",
			"error_code", http.StatusServiceUnavailable,
			"model", modelID,
			"real_model", realModelID,
			"request_id", requestID)
		if logCtx != nil {
			logCtx.Status = "failure"
			logCtx.HTTPStatus = http.StatusServiceUnavailable
			logCtx.ErrorMsg = "model pricing unavailable"
		}
		WriteErrorServiceUnavailable(w, "Model pricing unavailable")
		return false
	}
	if logCtx != nil {
		logCtx.ModelPrice = modelPrice
		logCtx.PriceModelID = priceModelID
	}
	return true
}

func (p *Proxy) enforceBudgetAndRateLimits(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	modelID string,
	realModelID string,
	body []byte,
) bool {
	if !p.checkModelPriceAvailable(w, r, logCtx, modelID, realModelID) {
		return false
	}
	if logCtx == nil || logCtx.Scope.Admin || logCtx.TokenInfo == nil {
		return true
	}
	budgetEnabled := p.budgetReservationEnabled && p.budgetReserver != nil
	rateEnabled := p.keyRateLimitsEnabled && p.keyRateLimiter != nil
	if !budgetEnabled && !rateEnabled {
		return true
	}

	levels := budgetLevels(logCtx.TokenInfo)
	estimatedCost, costKnown := p.estimateRequestCost(logCtx, logCtx.PublicModelID, modelID, realModelID, body)
	if budgetEnabled && !costKnown {
		p.logger.DebugContext(r.Context(), "Budget reservation skipped: model price unavailable", "model", modelID)
	}

	if budgetEnabled && costKnown {
		for _, level := range levels {
			if level.maxBudget == nil {
				continue
			}
			allowed, err := p.budgetReserver.TryReserve(
				r.Context(), level.entity, level.dbSpend, estimatedCost, *level.maxBudget,
			)
			if err != nil {
				// Preserve the existing PostgreSQL auth check as the fallback when
				// Redis is unavailable; availability wins over the race hardening.
				p.logger.WarnContext(r.Context(), "Budget reservation unavailable; request allowed",
					"entity_kind", entityKind(level.entity), "error", err)
				continue
			}
			if !allowed {
				p.releaseBudgetReservations(r.Context(), logCtx)
				logCtx.Status = "failure"
				logCtx.HTTPStatus = http.StatusPaymentRequired
				logCtx.ErrorMsg = "budget exceeded (" + level.entity + ")"
				WriteErrorPaymentRequired(w, budgetExceededMessage(level.level, level.window))
				return false
			}
			logCtx.reservedEntities = append(logCtx.reservedEntities, reservedEntity{
				key: level.entity, amount: estimatedCost,
			})
		}
	}

	if rateEnabled {
		for _, level := range levels {
			if level.rpm == nil && level.tpm == nil {
				continue
			}
			rpm := limitOrUnlimited(level.rpm)
			tpm := limitOrUnlimited(level.tpm)
			p.keyRateLimiter.AddCredentialWithTPM(level.entity, rpm, tpm)
			if !p.keyRateLimiter.TryAllowAllCtx(r.Context(), level.entity, "") {
				p.releaseBudgetReservations(r.Context(), logCtx)
				logCtx.Status = "failure"
				logCtx.HTTPStatus = http.StatusTooManyRequests
				logCtx.ErrorMsg = "rate limit exceeded (" + level.entity + ")"
				WriteErrorRateLimit(w, "Rate limit exceeded for "+entityKind(level.entity))
				return false
			}
			if tpm >= 0 {
				logCtx.rateLimitedTPMEntities = append(logCtx.rateLimitedTPMEntities, level.entity)
			}
		}
	}
	return true
}

// adjustReservationForRetry re-reserves the difference when a retry moves the
// request to a route whose estimated cost differs (the reserved amount was
// estimated for the first route: Z.AI, for one, counts the history reasoning
// the reserve was made without). A positive delta is reserved atomically; a
// negative one only moves the tracked amount, and is released by the final
// reconciliation. RPM is not touched: the retry candidate already took its own
// rate-limit slot at selection time.
//
// This is the legacy, request-terminating shape: on a budget decline it writes
// the 402 and drops the reservation of this request immediately, the same way
// it always has. It is used in two places now: when StrictBudgetRetryDecline
// opts back into that legacy behavior wholesale, and as the final step when
// the retry pool is genuinely exhausted (see budgetCoversRetry's doc comment
// for why skipping over a decline, not declining on it, is the default).
func (p *Proxy) adjustReservationForRetry(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	body []byte,
) bool {
	// logCtx already carries this candidate's price here: the legacy path calls
	// adjustReservationForRetry only after useRetryCredential applied it. nil
	// lets budgetCoversRetry fall back to logCtx's cached price.
	ok, decline := p.budgetCoversRetry(r, logCtx, cred, modelID, realModelID, body, nil)
	if ok {
		return true
	}
	p.declineRetryForBudget(w, r, logCtx, decline)
	return false
}

// budgetRetryDecline carries what adjustReservationForRetry/declineRetryForBudget
// need to report a budget-caused retry decline, once the caller has decided this
// really is the end of the road (see budgetCoversRetry).
type budgetRetryDecline struct {
	entityKey string
	level     dbmodels.BudgetLevel
	window    string
	needed    float64
}

// budgetCoversRetry is adjustReservationForRetry's pure check: it reserves the
// top-up exactly the same way, but never writes a response or releases this
// request's reservation on its own. A Qodo-flagged Confirmed finding on #515:
// the original adjustReservationForRetry wrote the 402 and ended the request
// on the FIRST candidate whose extra reservation failed, even when a cheaper
// candidate remained in the retry pool and had never been tried -- a retryable
// failure (this account couldn't take it) was treated as a terminal one. The
// call sites now use this pure check to skip such a candidate and keep trying
// the pool, falling through to adjustReservationForRetry's legacy
// decline-immediately behavior only once the pool is genuinely exhausted (no
// more candidates at all) or when StrictBudgetRetryDecline opts back into the
// old behavior for an instant rollback.
//
// Returns (true, zero value) when the retry may proceed (including every
// early-return case that was always a no-op: no logCtx/admin/reservations
// disabled/no price/no cost). Returns (false, decline) when this candidate's
// top-up was refused; decline carries what the caller needs to report it, if
// it chooses to.
func (p *Proxy) budgetCoversRetry(
	r *http.Request,
	logCtx *RequestLogContext,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	body []byte,
	candidatePrice *routermodels.ModelPrice,
) (bool, budgetRetryDecline) {
	if logCtx == nil || logCtx.TokenInfo == nil || logCtx.Scope.Admin {
		return true, budgetRetryDecline{}
	}
	if !p.budgetReservationEnabled || p.budgetReserver == nil || len(logCtx.reservedEntities) == 0 {
		return true, budgetRetryDecline{}
	}
	publicModelID := logCtx.PublicModelID
	if publicModelID == "" {
		publicModelID = modelID
	}
	// The candidate's own price, carried on its credentialPreparedRequest by
	// nextCrossTypeRetryCredential/nextRetryCredential. resolveBillingPrice
	// below is NOT usable here: it caches the first route's price on logCtx
	// (billingPriceResolved), and the candidate's price is only written into
	// logCtx once it is actually used - so resolving through it would price
	// the retry by the PREVIOUS route's tariff (a dearer candidate passed a
	// check it should have failed). nil falls back to logCtx's cached price
	// for callers (the legacy strict path) that already applied it.
	modelPrice := candidatePrice
	if modelPrice == nil {
		_, modelPrice = p.resolveBillingPrice(logCtx, publicModelID, modelID, realModelID)
	}
	if modelPrice == nil {
		return true, budgetRetryDecline{}
	}
	promptTokens, completionTokens := p.estimateRequestTokens(logCtx, cred, realModelID, body)
	costs := modelPrice.CalculateCosts(&converter.TokenUsage{
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
	})
	if costs == nil {
		return true, budgetRetryDecline{}
	}
	// Margin as the CANDIDATE route sees it (its provider and real model), not
	// the previous route's: see applyCostMarginFor.
	logCtx.applyCostMarginFor(cred, realModelID, costs)
	needed := costs.TotalCost

	reserved := make(map[string]float64, len(logCtx.reservedEntities))
	for _, entity := range logCtx.reservedEntities {
		reserved[entity.key] += entity.amount
	}
	for i := range logCtx.reservedEntities {
		entity := &logCtx.reservedEntities[i]
		delta := needed - reserved[entity.key]
		if delta < 0 {
			// The retry route is cheaper than the one reserved for. The release
			// waits for the final reconciliation, which subtracts down to the
			// true cost anyway: an early decrement is a second operation that
			// can fail after the server applied it, and no local flag can tell
			// that apart from one that never left -- guessing either way makes
			// the final subtraction wrong. Holding the larger amount until then
			// is the conservative side: it blocks budget only while this request
			// is still running.
			continue
		}
		if delta == 0 {
			continue
		}
		level, found := reservationLevel(logCtx.TokenInfo, entity.key)
		if !found {
			continue
		}
		allowed, err := p.budgetReserver.TryReserve(
			r.Context(), entity.key, level.dbSpend, delta, *level.maxBudget,
		)
		if err != nil {
			p.logger.WarnContext(r.Context(), "Budget top-up unavailable; retry allowed",
				"entity_kind", entityKind(entity.key), "error", err)
			continue
		}
		if !allowed {
			p.logger.WarnContext(r.Context(), "Retry route refused: budget cannot cover the higher estimate",
				"credential", cred.Name, "model", modelID,
				"reserved", entity.amount, "needed", needed,
				"entity_kind", entityKind(entity.key), "request_id", logCtx.RequestID)
			return false, budgetRetryDecline{
				entityKey: entity.key,
				level:     level.level,
				window:    level.window,
				needed:    needed,
			}
		}
		entity.amount += delta
		reserved[entity.key] = needed
	}
	return true, budgetRetryDecline{}
}

// declineRetryForBudget is budgetCoversRetry's failure side effects, applied
// once a caller has decided a decline really does end the request (the retry
// pool is exhausted, or StrictBudgetRetryDecline asked for the legacy
// immediate-decline behavior): release this request's whole reservation and
// write the 402, the same way adjustReservationForRetry always has.
func (p *Proxy) declineRetryForBudget(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	decline budgetRetryDecline,
) {
	p.releaseBudgetReservations(r.Context(), logCtx)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusPaymentRequired
	logCtx.ErrorMsg = "budget exceeded (" + decline.entityKey + ")"
	WriteErrorPaymentRequired(w, budgetExceededMessage(decline.level, decline.window))
}

// reservationLevel finds the budget level behind a reserved entity key, for the
// limits a top-up has to respect.
func reservationLevel(info *dbmodels.TokenInfo, entity string) (budgetLevel, bool) {
	for _, level := range budgetLevels(info) {
		if level.entity == entity && level.maxBudget != nil {
			return level, true
		}
	}
	return budgetLevel{}, false
}

func (p *Proxy) releaseBudgetReservations(ctx context.Context, logCtx *RequestLogContext) {
	if p.budgetReserver == nil || logCtx == nil {
		return
	}
	for _, entity := range logCtx.reservedEntities {
		if err := p.budgetReserver.Reconcile(ctx, entity.key, -entity.amount); err != nil {
			p.logger.WarnContext(ctx, "Failed to release budget reservation",
				"entity_kind", entityKind(entity.key), "error", err)
		}
	}
	logCtx.reservedEntities = nil
}

func (p *Proxy) reconcileBudgetAndRateLimits(logCtx *RequestLogContext, actualCost float64) {
	if logCtx == nil || logCtx.budgetReconciled {
		return
	}
	logCtx.budgetReconciled = true
	if len(logCtx.reservedEntities) == 0 && len(logCtx.rateLimitedTPMEntities) == 0 {
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if p.budgetReserver != nil {
		for _, entity := range logCtx.reservedEntities {
			if err := p.budgetReserver.Reconcile(ctx, entity.key, actualCost-entity.amount); err != nil {
				p.logger.WarnContext(ctx, "Failed to reconcile budget reservation",
					"entity_kind", entityKind(entity.key), "error", err)
			}
		}
	}
	if p.keyRateLimiter != nil && logCtx.TokenUsage != nil {
		tokens := logCtx.TokenUsage.Total()
		for _, entity := range logCtx.rateLimitedTPMEntities {
			p.keyRateLimiter.ConsumeTokensCtx(ctx, entity, tokens)
		}
	}
}
