package proxy

import (
	"context"
	"net/http"
	"slices"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

// errCodeInvalidEncryptedContent is how an account refuses reasoning that
// another account encrypted.
const errCodeInvalidEncryptedContent = "invalid_encrypted_content"

// reasoningRoute says which account may get a Responses conversation's
// encrypted reasoning: the one that served the conversation, and none once an
// account refused it.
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

// conversationOwner is the account the conversation's reasoning came from: the
// account of previous_response_id, else the one the session is bound to, else
// the first one chosen for the request.
func conversationOwner(preferredCredentialName string, logCtx *RequestLogContext, chosen string) string {
	if preferredCredentialName != "" {
		return preferredCredentialName
	}
	if logCtx.stickyBoundCredential != "" {
		return logCtx.stickyBoundCredential
	}
	return chosen
}

// dropForeignReasoning removes the account-bound reasoning
// (responses.DropReasoningHistory) from a body that goes as it is to a
// provider account the reasoning cannot go to. An AIR peer, fallback included,
// gets proxyBody untouched: it chooses its own account and decides there.
func (req *credentialPreparedRequest) dropForeignReasoning(ctx context.Context, cred *config.CredentialConfig) {
	route := reasoningRouteFrom(ctx)
	if route == nil || !req.passthroughResponses || cred.IsProxyLike() || (route.owner == cred.Name && !route.refused) {
		return
	}
	if body, changed := responses.DropReasoningHistory(req.body); changed {
		req.body = body
	}
}

func isForeignReasoningRejection(statusCode int, body []byte) bool {
	if statusCode != http.StatusBadRequest || len(body) == 0 {
		return false
	}
	if len(body) > maxRetryBodyScan {
		body = body[:maxRetryBodyScan]
	}
	info, ok := upstreamerror.ExtractProviderErrorInfo(body)
	return ok && slices.Contains(info.Codes, errCodeInvalidEncryptedContent)
}

// retryAfterForeignReasoning answers the first refusal of the history's
// encrypted reasoning: the next attempts go without it, and the refusing
// account is offered to the retry again.
func retryAfterForeignReasoning(r *http.Request, cred *config.CredentialConfig, statusCode int, body []byte, triedCreds map[string]bool) bool {
	route := reasoningRouteFrom(r.Context())
	if route == nil || route.refused || !isForeignReasoningRejection(statusCode, body) {
		return false
	}
	route.refused = true
	delete(triedCreds, cred.Name)
	return true
}
