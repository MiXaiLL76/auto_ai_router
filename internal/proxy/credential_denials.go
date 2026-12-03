package proxy

import (
	"slices"

	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
)

func (p *Proxy) deniedCredentialRoutingIDs(info *dbmodels.TokenInfo, modelIDs ...string) ([]string, error) {
	canonical := func(model string) string {
		if p.modelManager != nil {
			if target, alias, err := p.modelManager.ResolvePublicModelAlias(model); err == nil && alias {
				return target
			}
		}
		return model
	}
	return info.DeniedCredentialRoutingIDs(func(models []string) bool {
		for _, model := range models {
			for _, candidate := range modelIDs {
				if canonical(model) == canonical(candidate) {
					return true
				}
			}
		}
		return false
	})
}

func (p *Proxy) credentialDenialExclusions(logCtx *RequestLogContext, modelID string) (map[string]bool, error) {
	ids, err := p.deniedCredentialRoutingIDs(logCtx.TokenInfo,
		logCtx.PublicModelID, logCtx.CanonicalModelID, logCtx.publicAliasTarget, modelID)
	if err != nil || len(ids) == 0 {
		return nil, err
	}
	excluded := make(map[string]bool)
	for _, credential := range p.balancer.GetCredentialsSnapshot() {
		// Like allowed_cred, this policy is local: a peer or generic proxy
		// cannot guarantee which provider account will serve the request.
		if credential.IsProxyLike() || slices.Contains(ids, credential.RoutingID) {
			excluded[credential.Name] = true
		}
	}
	return excluded, nil
}
