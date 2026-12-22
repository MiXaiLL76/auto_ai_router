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
)

type reservedEntity struct {
	key    string
	amount float64
}

// pendingRelease is a retry-time release that has not been confirmed applied.
// The final reconciliation retries it with the same operation ID, so a call that
// did land after all is not subtracted twice.
type pendingRelease struct {
	key         string
	delta       float64
	operationID string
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
// negative one is released. RPM is not touched: the retry candidate already
// took its own rate-limit slot at selection time.
//
// Returns false, having written the 402 and released every reservation of this
// request, when the remaining budget cannot cover the more expensive route --
// the request is not sent there.
//
// A failed release of a negative delta is tracked as applied: see the comment at
// that branch.
func (p *Proxy) adjustReservationForRetry(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	body []byte,
) bool {
	if logCtx == nil || logCtx.TokenInfo == nil || logCtx.Scope.Admin {
		return true
	}
	if !p.budgetReservationEnabled || p.budgetReserver == nil || len(logCtx.reservedEntities) == 0 {
		return true
	}
	publicModelID := logCtx.PublicModelID
	if publicModelID == "" {
		publicModelID = modelID
	}
	// Price and token count as the retry route sees them; the resolution is
	// already cached on logCtx by nextCrossTypeRetryCredential.
	_, modelPrice := p.resolveBillingPrice(logCtx, publicModelID, modelID, realModelID)
	if modelPrice == nil {
		return true
	}
	promptTokens, completionTokens := p.estimateRequestTokens(logCtx, cred, realModelID, body)
	costs := modelPrice.CalculateCosts(&converter.TokenUsage{
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
	})
	if costs == nil {
		return true
	}
	logCtx.applyCostMargin(costs)
	needed := costs.TotalCost

	reserved := make(map[string]float64, len(logCtx.reservedEntities))
	for _, entity := range logCtx.reservedEntities {
		reserved[entity.key] += entity.amount
	}
	for i := range logCtx.reservedEntities {
		entity := &logCtx.reservedEntities[i]
		delta := needed - reserved[entity.key]
		if delta < 0 {
			// The retry route is cheaper than the one reserved for: hold back
			// only what it needs, so a long stream does not keep budget the
			// request will not use.
			//
			// The release is idempotent per (request, entity, amount), so a
			// failed call can be retried without subtracting twice. Until it is
			// known to have landed, the tracked amount keeps the larger figure
			// and the release waits for the final reconciliation: an unapplied
			// release must not let the final subtraction take the difference
			// twice, and guessing "applied" would leave the counter too high
			// with nothing left to correct it.
			opID := releaseOpID(logCtx, entity.key, delta)
			if err := p.budgetReserver.ReconcileOnce(r.Context(), entity.key, delta, opID); err != nil {
				p.logger.WarnContext(r.Context(), "Failed to reduce the retry reservation; retrying at final reconciliation",
					"entity_kind", entityKind(entity.key), "error", err)
				logCtx.pendingReleases = append(logCtx.pendingReleases, pendingRelease{
					key: entity.key, delta: delta, operationID: opID,
				})
				continue
			}
			entity.amount += delta
			reserved[entity.key] = needed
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
			p.releaseBudgetReservations(r.Context(), logCtx)
			logCtx.Status = "failure"
			logCtx.HTTPStatus = http.StatusPaymentRequired
			logCtx.ErrorMsg = "budget exceeded (" + entity.key + ")"
			WriteErrorPaymentRequired(w, budgetExceededMessage(level.level, level.window))
			return false
		}
		entity.amount += delta
		reserved[entity.key] = needed
	}
	return true
}

// releaseOpID names one retry-time release for the idempotent path: the same
// request, entity and amount map to the same ID, so a retry of the call cannot
// subtract twice.
func releaseOpID(logCtx *RequestLogContext, entity string, delta float64) string {
	return "retry-release:" + logCtx.EventID + ":" + entity + ":" + strconv.FormatFloat(delta, 'f', -1, 64)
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
	if len(logCtx.reservedEntities) == 0 && len(logCtx.pendingReleases) == 0 && len(logCtx.rateLimitedTPMEntities) == 0 {
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if p.budgetReserver != nil {
		// Retry the unconfirmed reductions first, idempotently: a release that
		// did land after all is a no-op here, so the final subtraction below
		// still sees the amounts the counter really holds.
		released := make(map[string]float64, len(logCtx.pendingReleases))
		for _, release := range logCtx.pendingReleases {
			if err := p.budgetReserver.ReconcileOnce(ctx, release.key, release.delta, release.operationID); err != nil {
				p.logger.WarnContext(ctx, "Failed to reduce the reservation at final reconciliation",
					"entity_kind", entityKind(release.key), "error", err)
				continue
			}
			released[release.key] += release.delta
		}
		logCtx.pendingReleases = nil
		for _, entity := range logCtx.reservedEntities {
			// The entity.amount was never reduced for a pending release, so take
			// whatever of it did land off the target before reconciling.
			if err := p.budgetReserver.Reconcile(ctx, entity.key, actualCost-entity.amount-released[entity.key]); err != nil {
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
