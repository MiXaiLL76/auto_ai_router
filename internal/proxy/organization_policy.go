package proxy

import (
	"fmt"
	"net/http"

	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func (p *Proxy) effectiveOrganizationPolicy(info *dbmodels.TokenInfo) (*routermodels.OrganizationPolicy, string, bool) {
	if p == nil || p.organizationPolicies == nil || p.organizationPolicies.Empty() || info == nil || info.IsMasterKey {
		return nil, "", false
	}

	// Only the token's own organization counts as a direct organization here.
	// info.OrganizationID is documented as "resolved from token or team", so it
	// must not be used as a fallback: a team-derived organization would then be
	// admitted through the direct branch and skip the TeamDangling /
	// TeamOrganizationDangling checks below.
	directOrg := info.DirectOrganizationID
	if directOrg != "" {
		policy, ok := p.organizationPolicies.Policy(directOrg)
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
	policy, ok := p.organizationPolicies.Policy(teamOrg)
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
	body *reqbody.Body,
	publicModelID string,
	logCtx *RequestLogContext,
) (string, string, bool) {
	policy, ok := p.selectOrganizationPolicy(w, logCtx)
	if !ok {
		return "", "", false
	}
	if !policy.HasCustomPricing() {
		return "", "", true
	}

	resolution, err := p.modelManager.ResolveOrganizationModelScoped(policy, publicModelID, logCtx.Scope)
	if err != nil {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusNotFound
		logCtx.ErrorMsg = fmt.Sprintf("Model %s not found", publicModelID)
		logCtx.Logged = true
		WriteErrorNotFound(w, logCtx.ErrorMsg)
		return "", "", false
	}

	candidates := modelNameCandidates(resolution.PublicModelID, resolution.CanonicalModelID, resolution.ModelID)
	if !p.isAnyModelAllowedForToken(logCtx.TokenInfo, candidates) {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusForbidden
		logCtx.ErrorMsg = "Model not allowed"
		WriteErrorForbidden(w, "Model not allowed")
		return "", "", false
	}
	if resolution.ModelPrice == nil {
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusServiceUnavailable
		logCtx.ErrorMsg = "model pricing unavailable"
		logCtx.Logged = true
		WriteErrorServiceUnavailable(w, "Model pricing unavailable")
		return "", "", false
	}

	// The public → canonical → model → real chain always lands on RealModelID
	// (each replacement overwrites the model field unconditionally), so rewrite
	// the body once instead of parsing and re-serializing it up to three times.
	if resolution.RealModelID != publicModelID {
		replaceModelInBodyPreserveContentTypeBody(body, r.Header.Get("Content-Type"), publicModelID, resolution.RealModelID)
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
	logCtx.PriceModelID = resolution.PriceModelID
	logCtx.ModelPrice = p.requestBillingPrices(logCtx).Apply(resolution.PriceModelID, resolution.ModelPrice)
	logCtx.billingPriceResolved = true
	logCtx.billingPriceModelID = resolution.PriceModelID
	logCtx.billingPrice = logCtx.ModelPrice

	return resolution.ModelID, resolution.RealModelID, true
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
) (string, *routermodels.ModelPrice) {
	if logCtx != nil && logCtx.OrganizationPolicy.HasCustomPricing() {
		return logCtx.PriceModelID, logCtx.ModelPrice
	}
	id, price := p.requestBillingPrices(logCtx).Lookup(publicModelID, modelID, realModelID)
	if price == nil {
		return modelID, nil
	}
	return id, price
}

// replaceModelInBodyPreserveContentTypeBody sets the model of b to newModel unless either model is empty or they are equal.
func replaceModelInBodyPreserveContentTypeBody(b *reqbody.Body, contentType, oldModel, newModel string) {
	if oldModel == "" || newModel == "" || oldModel == newModel {
		return
	}
	_ = replaceRequestModelBody(b, contentType, newModel)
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
