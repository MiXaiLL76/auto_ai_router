package proxy

import (
	"fmt"
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
)

// admitImageEdit returns the credentials that an image edit may not use: those with
// image_edits_via_generations, when /v1/images/generations cannot express the edit,
// such as one with a mask. If the model has no other credential, the edit is refused
// before any is picked.
func (p *Proxy) admitImageEdit(w http.ResponseWriter, r *http.Request, logCtx *RequestLogContext, modelID string, body []byte, excluded map[string]bool) (unfit []string, ok bool) {
	if r.URL.Path != "/v1/images/edits" || !p.isConfiguredModel(modelID) {
		return nil, true
	}
	credentials := func(viaGenerations bool) []string {
		return p.balancer.CredentialNamesMatching(func(cred *config.CredentialConfig) bool {
			if cred.ImageEditsViaGenerations != viaGenerations || excluded[cred.Name] || !cred.VisibleTo(logCtx.Scope) {
				return false
			}
			return p.modelManager == nil || !p.modelManager.IsEnabled() || p.modelManager.HasModelScoped(cred.Name, modelID, logCtx.Scope)
		})
	}
	unfit = credentials(true)
	if len(unfit) == 0 {
		return nil, true
	}
	param, problem := openai.ImageEditNeedsNativeEndpoint(body, r.Header.Get("Content-Type"))
	if problem == "" {
		return nil, true
	}
	if len(credentials(false)) == 0 {
		validationErr := &converterutil.RequestValidationError{
			Param:   param,
			Message: fmt.Sprintf("Model %s: no credential accepts an image edit with %s", modelID, problem),
		}
		p.logger.WarnContext(r.Context(), "Request rejected: image edit not supported by the model's credentials",
			"error_code", http.StatusBadRequest,
			"model", modelID,
			"error", validationErr,
			"request_id", logCtx.RequestID,
		)
		logCtx.Status, logCtx.HTTPStatus, logCtx.ErrorMsg = "failure", http.StatusBadRequest, validationErr.Message
		writeValidationError(w, validationErr, validationErr.Message)
		return nil, false
	}
	return unfit, true
}
