package proxy

import (
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
)

type messagesToolFieldsKey struct{}

const noAsyncToolsRoute = "No route for this model supports async tools. Choose another model or use synchronous tools."

// Narrow the existing scope so sticky requests, retries and fallback proxies
// all use the same compatible routes, without changing ordinary tool calls.
func (p *Proxy) admitAsyncTools(w http.ResponseWriter, logCtx *RequestLogContext, modelID, realModelID string, excluded map[string]bool) bool {
	if !p.isConfiguredModel(modelID) {
		return true // Preserve the usual unknown-model response.
	}
	allowed := p.balancer.CredentialNamesMatching(func(cred *config.CredentialConfig) bool {
		if cred.Type != config.ProviderTypeAnthropic && cred.Type != config.ProviderTypeBedrock {
			return false
		}
		if excluded[cred.Name] || !cred.VisibleTo(logCtx.Scope) {
			return false
		}
		manager := p.modelManager
		if manager != nil && manager.IsEnabled() && !manager.HasModelScoped(cred.Name, modelID, logCtx.Scope) {
			return false
		}
		resolved := realModelID
		if cred.Type == config.ProviderTypeBedrock && manager != nil {
			if name, ok := manager.GetRealModelNameForCredential(modelID, cred.Name); ok {
				resolved = name
			}
		}
		return p.supportsAsyncTools(cred, modelID, resolved)
	})
	if len(allowed) == 0 {
		logCtx.Status, logCtx.HTTPStatus, logCtx.ErrorMsg = "failure", http.StatusBadRequest, noAsyncToolsRoute
		WriteErrorBadRequest(w, noAsyncToolsRoute)
		return false
	}
	logCtx.Scope = logCtx.Scope.RestrictCredentialNames(allowed)
	return true
}

func (p *Proxy) supportsAsyncTools(cred *config.CredentialConfig, modelID, realModelID string) bool {
	switch cred.Type {
	case config.ProviderTypeBedrock:
		return converter.IsAnthropicBedrockModel(realModelID)
	case config.ProviderTypeAnthropic:
		return p.modelManager != nil && p.modelManager.IsPassthroughMessagesForProvider(modelID, cred.Name, cred.Type)
	default:
		return false
	}
}
