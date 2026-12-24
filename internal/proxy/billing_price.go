package proxy

import (
	"sync"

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
	if registry == nil {
		return modelID, nil
	}

	if realModelID == modelID {
		realModelID = ""
	}

	if matchedID, modelPrice := registry.GetPriceAny(publicModelID, modelID, realModelID); modelPrice != nil {
		return matchedID, modelPrice
	}

	return modelID, nil
}

// missingPriceReferenceWarnings holds the price source and referenced model
// pairs already reported missing, so a misconfigured row is logged once
// rather than on every request using it. The spend rows still carry the
// unbilled usage (e.g. image_tool_generations with a zero image_tool_cost).
var missingPriceReferenceWarnings sync.Map

// billingPriceResolver looks up price rows that the billed row refers to by
// name (ModelPrice.ImageGenerationToolModel) in the same price source the
// request is billed from, so one request never mixes two tariffs: a live
// priceProfileStore lookup only when the base price itself came from one
// this request (logCtx.BillingPriceLive -- canary/full actually selected
// the DB profile live; see RequestLogContext.BillingPriceLive's doc
// comment), the organization's own price snapshot otherwise -- which for a
// DB-only organization (logCtx.BillingPriceSource == priceSourceDB but not
// Live) is itself DB-derived, just not re-queried live -- or the default
// price list for everyone else. Looking the reference up live while the
// base price came from a snapshot (or vice versa) could land the two on
// different profile versions and silently undercharge or mischarge a
// referenced row that only exists, or exists at a different rate, on the
// other side.
func (p *Proxy) billingPriceResolver(logCtx *RequestLogContext) models.PriceResolver {
	return func(modelID string) *models.ModelPrice {
		var price *models.ModelPrice
		snapshot := p.requestBillingPrices(logCtx)
		priceSource := "default"
		switch {
		case logCtx != nil && logCtx.OrganizationPolicy.HasCustomPricing() && logCtx.BillingPriceSource == priceSourceDB && logCtx.BillingPriceLive && p.priceProfileStore != nil:
			price, _ = p.priceProfileStore.Price(logCtx.OrganizationPolicy.PriceProfileID, modelID)
			price = snapshot.Apply(modelID, price)
			priceSource = logCtx.OrganizationPolicy.PriceProfileID + "@" + logCtx.BillingProfileVersion
		case logCtx != nil && logCtx.OrganizationPolicy.HasCustomPricing():
			price, _ = logCtx.OrganizationPolicy.Price(modelID)
			price = snapshot.Apply(modelID, price)
			priceSource = logCtx.OrganizationPolicy.CacheKey()
		case p.priceRegistry != nil:
			_, price = snapshot.Lookup(modelID)
		}
		if price != nil || p.logger == nil {
			return price
		}
		if _, warned := missingPriceReferenceWarnings.LoadOrStore(priceSource+"\x00"+modelID, struct{}{}); !warned {
			args := []any{"referenced_model", modelID, "price_source", priceSource}
			if logCtx != nil {
				args = append(args, "model", logCtx.ModelID, "request_id", logCtx.RequestID)
			}
			p.logger.Warn("Referenced price row not found; usage billed at its tariff is not charged (logged once)", args...)
		}
		return nil
	}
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
	if logCtx.billingPriceResolved {
		return logCtx.billingPriceModelID, logCtx.billingPrice
	}
	priceModelID, modelPrice := p.requestBillingPrices(logCtx).Lookup(publicModelID, modelID, realModelID)
	if modelPrice == nil {
		priceModelID = modelID
	}
	logCtx.billingPriceResolved = true
	logCtx.billingPriceModelID = priceModelID
	logCtx.billingPrice = modelPrice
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
