package proxy

import (
	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/scope"
)

func (p *Proxy) matchingCredentialRules(info *dbmodels.TokenInfo, publicModelID string, rules []config.KeyCredentialRule) [][]string {
	if info == nil || info.IsMasterKey {
		return nil
	}
	canonical := func(model string) string {
		if p.modelManager != nil {
			if target, alias, err := p.modelManager.ResolvePublicModelAlias(model); err == nil && alias {
				return target
			}
		}
		return model
	}
	requested := canonical(publicModelID)
	var matched [][]string
	for _, rule := range rules {
		if rule.KeyHash != info.Token {
			continue
		}
		matches := rule.Models == nil
		for _, model := range rule.Models {
			if canonical(model) == requested {
				matches = true
				break
			}
		}
		if matches {
			matched = append(matched, rule.Credentials)
		}
	}
	return matched
}

func (p *Proxy) deniedCredentialNames(info *dbmodels.TokenInfo, model string) []string {
	var denied []string
	for _, names := range p.matchingCredentialRules(info, model, p.keyCredentialDenials) {
		denied = append(denied, names...)
	}
	return denied
}

func (p *Proxy) keyCredentialScope(info *dbmodels.TokenInfo, model string, visibility scope.Context) scope.Context {
	for _, names := range p.matchingCredentialRules(info, model, p.keyCredentialAllows) {
		visibility = visibility.RestrictCredentialNames(names)
	}
	return visibility
}

func (p *Proxy) credentialDenialExclusions(logCtx *RequestLogContext) map[string]bool {
	names := p.deniedCredentialNames(logCtx.TokenInfo, logCtx.PublicModelID)
	if len(names) == 0 {
		return nil
	}
	excluded := make(map[string]bool, len(names))
	for _, name := range names {
		excluded[name] = true
	}
	// Like allowed_cred, this policy is local: a peer or generic proxy
	// cannot guarantee which provider account will serve the request.
	for _, credential := range p.balancer.GetProxyCredentials() {
		excluded[credential.Name] = true
	}
	return excluded
}
