package proxy

import (
	"errors"
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/config"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// messagesReasoningExclusions returns the credentials whose Messages reasoning
// profile forbids thinking: disabled. They are skipped when selecting a route
// for such a request, just like reasoning-only credentials on a non-reasoning
// turn: another route of the same model may allow disabled thinking.
func (p *Proxy) messagesReasoningExclusions(modelID string, disabled bool) map[string]bool {
	if !disabled || p.modelManager == nil {
		return nil
	}
	names := p.balancer.CredentialNamesMatching(func(cred *config.CredentialConfig) bool {
		profile := p.modelManager.GetMessagesReasoning(modelID, cred.Name)
		return profile != nil && profile.AllowDisabled != nil && !*profile.AllowDisabled
	})
	if len(names) == 0 {
		return nil
	}
	excluded := make(map[string]bool, len(names))
	for _, name := range names {
		excluded[name] = true
	}
	return excluded
}

// admitMessagesReasoning rejects, before a credential is picked, a request to
// disable thinking when every permitted route of the model forbids it. When
// at least one route allows it, the incompatible ones are excluded from
// selection and that route serves the request.
func (p *Proxy) admitMessagesReasoning(
	w http.ResponseWriter,
	logCtx *RequestLogContext,
	modelID string,
	disabled bool,
	excluded, forbidden map[string]bool,
) bool {
	if !disabled || len(forbidden) == 0 || p.modelManager == nil || !p.isConfiguredModel(modelID) {
		return true
	}
	candidates := p.modelManager.GetCredentialsForModel(modelID)
	if len(candidates) == 0 {
		return true
	}
	hasPermittedRoute := false
	for _, name := range candidates {
		if excluded[name] {
			continue
		}
		cred := p.balancer.CredentialByName(name)
		if cred == nil || !cred.VisibleTo(logCtx.Scope) {
			continue
		}
		if p.modelManager.IsEnabled() && !p.modelManager.HasModelScoped(name, modelID, logCtx.Scope) {
			continue
		}
		hasPermittedRoute = true
		if !forbidden[name] {
			return true
		}
	}
	// Leave an empty pool to the normal routing error path.
	if !hasPermittedRoute {
		return true
	}
	validationErr := &converterutil.RequestValidationError{
		Param:   "thinking.type",
		Message: anthropicconv.MessagesReasoningDisabledMessage,
	}
	p.logger.WarnContext(logCtx.Context(), "Request rejected: thinking cannot be disabled on any route of the model",
		"error_code", http.StatusBadRequest,
		"model", modelID,
		"error", validationErr,
		"request_id", logCtx.RequestID,
	)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusBadRequest
	logCtx.ErrorMsg = validationErr.Error()
	writeValidationError(w, validationErr, validationErr.Error())
	return false
}

// isMessagesReasoningDisabledError reports whether prepErr is the route
// profile's refusal of thinking: disabled. A retry candidate that forbids it
// is skipped (another route may allow it) instead of ending the cascade.
func isMessagesReasoningDisabledError(err error) bool {
	var validationErr *converterutil.RequestValidationError
	if !errors.As(err, &validationErr) {
		return false
	}
	return validationErr.Param == "thinking.type" && validationErr.Message == anthropicconv.MessagesReasoningDisabledMessage
}
