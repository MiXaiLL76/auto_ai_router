package proxy

import dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"

func (p *Proxy) deniedCredentialNames(info *dbmodels.TokenInfo, publicModelID string) ([]string, error) {
	canonical := func(model string) string {
		if p.modelManager != nil {
			if target, alias, err := p.modelManager.ResolvePublicModelAlias(model); err == nil && alias {
				return target
			}
		}
		return model
	}
	requested := canonical(publicModelID)
	return info.DeniedCredentialNames(func(models []string) bool {
		for _, model := range models {
			if canonical(model) == requested {
				return true
			}
		}
		return false
	})
}

func (p *Proxy) credentialDenialExclusions(logCtx *RequestLogContext) (map[string]bool, error) {
	names, err := p.deniedCredentialNames(logCtx.TokenInfo, logCtx.PublicModelID)
	if err != nil || len(names) == 0 {
		return nil, err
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
	return excluded, nil
}
