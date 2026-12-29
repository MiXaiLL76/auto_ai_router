package proxy

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/models"
)

// lookupBillingModelPrice resolves the price row to bill a request against.
// Candidates are tried strictly in the order publicModelID, modelID,
// realModelID (client-facing alias first, provider deployment name last) —
// callers must preserve this argument order, since it IS the priority
// contract; passing the strings in a different order silently changes which
// price wins.
//
// The underlying GetPriceAny tries each candidate in full (exact raw-lowercase
// key, then normalised/prefix-stripped key) before moving to the next
// candidate, so a higher-priority candidate's normalised match always wins
// over a lower-priority candidate's raw match — e.g. a provider-prefixed
// publicModelID whose normalised form collides with a cheaper sibling (e.g.
// "openrouter/gpt-5-mini" → "gpt-5-mini") is still found before falling
// through to modelID, while explicit raw entries like
// "google/gemini-3-flash-preview-highlimits" still win over the normalised
// fallback for that same candidate.
func lookupBillingModelPrice(registry *models.ModelPriceRegistry, publicModelID, modelID, realModelID string) (string, *models.ModelPrice) {
	return lookupBillingModelPriceAt(registry, time.Time{}, publicModelID, modelID, realModelID)
}

// lookupBillingModelPriceAt is lookupBillingModelPrice with a pricing_schedule
// resolved at `at` (UTC). A zero `at` means "now".
func lookupBillingModelPriceAt(registry *models.ModelPriceRegistry, at time.Time, publicModelID, modelID, realModelID string) (string, *models.ModelPrice) {
	id, price, _ := lookupBillingModelPriceWindowAt(registry, at, publicModelID, modelID, realModelID)
	return id, price
}

// lookupBillingModelPriceWindowAt is lookupBillingModelPriceAt that also
// reports the pricing_schedule window that applied ("" without a schedule).
func lookupBillingModelPriceWindowAt(registry *models.ModelPriceRegistry, at time.Time, publicModelID, modelID, realModelID string) (string, *models.ModelPrice, string) {
	if registry == nil {
		return modelID, nil, ""
	}

	if realModelID == modelID {
		realModelID = ""
	}

	if at.IsZero() {
		at = time.Now().UTC()
	}
	if matchedID, modelPrice := registry.GetPriceAny(publicModelID, modelID, realModelID); modelPrice != nil {
		resolved, window := modelPrice.PriceAt(at)
		return matchedID, resolved, window
	}

	return modelID, nil, ""
}

// missingPriceReferenceMaxWarnings bounds missingPriceReferenceWarnings, which
// is reset once it is exceeded: an image model's name comes from the
// provider's answer, which may repeat whatever the client asked for. It is a
// var only so a test can shrink it.
var (
	missingPriceReferenceCount       atomic.Int64
	missingPriceReferenceMaxWarnings int64 = 1000
)

// unpricedImageToolWarnings holds the price source and billed model pairs
// whose image_generation tool usage was already reported as not charged.
var unpricedImageToolWarnings sync.Map

// missingPriceReferenceWarnings holds the price source and referenced model
// pairs already reported missing, so a misconfigured row is logged once
// rather than on every request using it. The spend rows still carry the
// unbilled usage (e.g. image_tool_generations with a zero image_tool_cost).
var missingPriceReferenceWarnings sync.Map

// billingPriceResolver looks up price rows that the billed row refers to by
// name (ModelPrice.ImageGenerationToolModel), or that the answer names as
// the image tool's model, in the same price source the request is billed
// from, so one request never mixes two tariffs: a live priceProfileStore
// lookup only when the base price itself came from one this request
// (logCtx.BillingPriceLive -- canary/full actually selected the DB profile
// live; see RequestLogContext.BillingPriceLive's doc comment), the
// organization's own price snapshot otherwise -- which for a DB-only
// organization (logCtx.BillingPriceSource == priceSourceDB but not Live) is
// itself DB-derived, just not re-queried live -- or the default price list
// for everyone else. Looking the reference up live while the base price came
// from a snapshot (or vice versa) could land the two on different profile
// versions and silently undercharge or mischarge a referenced row that only
// exists, or exists at a different rate, on the other side.
func (p *Proxy) billingPriceResolver(logCtx *RequestLogContext) models.PriceResolver {
	// One version of a live profile answers every lookup of the request: a
	// refresh between two of them could leave neither row priced.
	var live models.PriceProfileVersion
	fromLive := logCtx != nil && logCtx.OrganizationPolicy.HasCustomPricing() && logCtx.BillingPriceSource == priceSourceDB && logCtx.BillingPriceLive && p.priceProfileStore != nil
	if fromLive {
		live, _ = p.priceProfileStore.Profile(logCtx.OrganizationPolicy.PriceProfileID)
	}
	return func(modelID string) *models.ModelPrice {
		var price *models.ModelPrice
		var matchedKey, window string
		snapshot := p.requestBillingPrices(logCtx)
		at := logCtx.priceInstant()
		priceSource := "default"
		switch {
		case fromLive:
			matchedKey, price = live.ResolvePrice(modelID)
			price, window = snapshot.ApplyAt(at, matchedKey, price)
			priceSource = logCtx.OrganizationPolicy.PriceProfileID + "@" + logCtx.BillingProfileVersion
		case logCtx != nil && logCtx.OrganizationPolicy.HasCustomPricing():
			matchedKey, price = logCtx.OrganizationPolicy.ResolvePrice(modelID)
			price, window = snapshot.ApplyAt(at, matchedKey, price)
			priceSource = logCtx.OrganizationPolicy.CacheKey()
		case p.priceRegistry != nil:
			matchedKey, price, window = snapshot.LookupAt(at, modelID)
		}
		if logCtx != nil {
			logCtx.ToolPriceWindow = window
			logCtx.ToolPriceModelID = matchedKey
		}
		if price != nil || p.logger == nil {
			return price
		}
		if _, warned := missingPriceReferenceWarnings.LoadOrStore(priceSource+"\x00"+modelID, struct{}{}); !warned {
			if missingPriceReferenceCount.Add(1) > missingPriceReferenceMaxWarnings {
				missingPriceReferenceWarnings.Clear()
				missingPriceReferenceCount.Store(0)
			}
			args := []any{"referenced_model", modelID, "price_source", priceSource}
			if logCtx != nil {
				args = append(args, "model", logCtx.ModelID, "request_id", logCtx.RequestID)
			}
			p.logger.Warn("Referenced price row not found; the usage is billed at another row's tariff or not charged (logged once)", args...)
		}
		return nil
	}
}

// warnUnpricedImageTool reports an image_generation tool that drew something
// no price row covered, so that images given away do not stay unnoticed.
func (p *Proxy) warnUnpricedImageTool(logCtx *RequestLogContext, priceModelID, reference string, usage *converter.TokenUsage, costs *converter.TokenCosts) {
	if p.logger == nil || !usage.UsedImageTool() || costs.ImageGenerationToolCost > 0 {
		return
	}
	key := logCtx.BillingProfileID + "\x00" + priceModelID
	if _, warned := unpricedImageToolWarnings.LoadOrStore(key, struct{}{}); warned {
		return
	}
	p.logger.Warn("image_generation tool usage is not charged: no price row covers it (logged once)",
		"model", priceModelID, "image_model", usage.ImageToolTokens.Model, "image_generation_tool_model", reference,
		"request_id", logCtx.RequestID)
}

// billingModelPrice returns the price row a request is billed by: the one
// resolved for it, or the one the registry has for it now; nil when there is
// none.
func (p *Proxy) billingModelPrice(logCtx *RequestLogContext) (string, *models.ModelPrice) {
	if logCtx.ModelPrice != nil {
		return logCtx.PriceModelID, logCtx.ModelPrice
	}
	return p.resolveBillingPrice(logCtx, logCtx.PublicModelID, logCtx.ModelID, logCtx.RealModelID)
}

// resolveBillingPrice resolves and caches the billing price on logCtx so that
// budget reservation (called once per request, before the provider call) and
// final spend logging (called once per request, after the response) agree on
// the exact same price row instead of independently re-querying the price
// registry — which could otherwise straddle a concurrent registry reload and
// bill the reservation and the final spend log against different prices.
func (p *Proxy) resolveBillingPrice(logCtx *RequestLogContext, publicModelID, modelID, realModelID string) (string, *models.ModelPrice) {
	if logCtx != nil && logCtx.billingPriceResolved {
		return logCtx.billingPriceModelID, logCtx.billingPrice
	}
	priceModelID, modelPrice, window, source := p.resolveRetryBillingPriceWithSource(logCtx, publicModelID, modelID, realModelID)
	applyPriceSourceToLogCtx(logCtx, source)
	if modelPrice == nil {
		priceModelID = modelID
	}
	logCtx.billingPriceResolved = true
	logCtx.billingPriceModelID = priceModelID
	logCtx.billingPrice = modelPrice
	logCtx.PriceWindow = window
	return priceModelID, modelPrice
}

func (p *Proxy) requestBillingPrices(ctx *RequestLogContext) *models.BillingPrices {
	if ctx == nil {
		return p.priceRegistry.BillingPrices("", "", "")
	}
	if ctx.billingPrices != nil {
		return ctx.billingPrices
	}
	var org, team, key string
	if info := ctx.TokenInfo; info != nil && !info.IsMasterKey {
		key = info.Token
		if !info.TeamDangling {
			team = info.TeamID
		}
		if info.DirectOrganizationID != "" {
			if !info.DirectOrganizationDangling {
				org = info.DirectOrganizationID
			}
		} else if !info.TeamDangling && !info.TeamOrganizationDangling {
			org = info.TeamOrganizationID
		}
	}
	ctx.billingPrices = p.priceRegistry.BillingPrices(org, team, key)
	return ctx.billingPrices
}

// setBillingPrice sets every field a resolved billing price touches -
// ModelPrice, PriceModelID, PriceWindow, and the billingPrice* cache fields
// resolveBillingPrice populates - as one call. A retry credential switch (or
// a later restore of an earlier attempt's remembered price) needs all six
// fields to move together; two independent call sites once hand-copied this
// same six-field block and both had to be fixed by hand when PriceWindow was
// added (see PR #546 review), which is exactly the kind of edit a third
// copy is liable to get wrong again.
func (l *RequestLogContext) setBillingPrice(modelID string, price *models.ModelPrice, window string) {
	l.PriceModelID = modelID
	l.ModelPrice = price
	l.PriceWindow = window
	l.billingPriceResolved = true
	l.billingPriceModelID = modelID
	l.billingPrice = price
}

// priceInstant returns the UTC instant pricing_schedule windows are resolved
// at for this request. The first call freezes it on logCtx so every price
// lookup of one request (budget estimate, retry, final spend) sees the same
// window; without a request context it is "now".
func (l *RequestLogContext) priceInstant() time.Time {
	if l == nil {
		return time.Now().UTC()
	}
	if !l.priceAt.IsZero() {
		return l.priceAt
	}
	if !l.StartTime.IsZero() {
		l.priceAt = l.StartTime.UTC()
		return l.priceAt
	}
	l.priceAt = time.Now().UTC()
	return l.priceAt
}
