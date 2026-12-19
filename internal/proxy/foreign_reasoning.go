package proxy

import (
	"bytes"
	"context"
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
)

var invalidEncryptedContentCode = []byte(`"invalid_encrypted_content"`)

// reasoningRoute: only owner gets the conversation's encrypted reasoning, and nobody once it is refused.
type reasoningRoute struct {
	owner   string
	refused bool
}

type reasoningRouteKey struct{}

func withReasoningRoute(r *http.Request, owner string) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), reasoningRouteKey{}, &reasoningRoute{owner: owner}))
}

func reasoningRouteFrom(ctx context.Context) *reasoningRoute {
	route, _ := ctx.Value(reasoningRouteKey{}).(*reasoningRoute)
	return route
}

// conversationOwner is the account the conversation's reasoning most likely came from.
func conversationOwner(preferredCredentialName string, logCtx *RequestLogContext, chosen string) string {
	if preferredCredentialName != "" {
		return preferredCredentialName
	}
	if logCtx.stickyBoundCredential != "" {
		return logCtx.stickyBoundCredential
	}
	return chosen
}

// dropForeignReasoning cleans a passthrough body for a non-owner account; AIR peers decide on their own.
func (req *credentialPreparedRequest) dropForeignReasoning(ctx context.Context, cred *config.CredentialConfig) {
	route := reasoningRouteFrom(ctx)
	if route == nil || !req.passthroughResponses || cred.IsProxyLike() || (route.owner == cred.Name && !route.refused) {
		return
	}
	if body, changed := responses.DropReasoningHistory(req.body); changed {
		req.body = body
	}
}

// isForeignReasoningRejection reads an error body or a stream's first error event.
func isForeignReasoningRejection(statusCode int, body []byte) bool {
	return statusCode >= http.StatusBadRequest && bytes.Contains(body, invalidEncryptedContentCode)
}

// retryAfterForeignReasoning makes the first refusal retry, refusing account included, without the reasoning.
func retryAfterForeignReasoning(r *http.Request, cred *config.CredentialConfig, statusCode int, body []byte, triedCreds map[string]bool) bool {
	route := reasoningRouteFrom(r.Context())
	if route == nil || route.refused || !isForeignReasoningRejection(statusCode, body) {
		return false
	}
	route.refused = true
	delete(triedCreds, cred.Name)
	return true
}
