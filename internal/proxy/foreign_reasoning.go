package proxy

import (
	"bytes"
	"context"
	"net/http"
	"slices"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
)

// foreignHistoryRefusals are the ways a provider refuses history another account produced.
var foreignHistoryRefusals = [][]byte{
	[]byte(`"invalid_encrypted_content"`),
	[]byte("`reasoning_text` in the thinking mode must be passed back"),
	[]byte("created under a different Azure OpenAI resource"),
	[]byte("Expected an ID that begins with"),
	[]byte("without its required 'reasoning' item"),
	[]byte("Item with id 'rs_"),
}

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

// dropForeignReasoning cleans the Responses body cred is sent: the proxy body for a proxy, the passthrough body for a provider.
func (req *credentialPreparedRequest) dropForeignReasoning(ctx context.Context, cred *config.CredentialConfig, deepSeek bool) {
	switch {
	case cred.IsProxyLike():
		req.proxyBody = withoutForeignReasoning(ctx, cred, req.proxyBody, deepSeek)
	case req.passthroughResponses:
		req.body = withoutForeignReasoning(ctx, cred, req.body, deepSeek)
	}
}

// withoutForeignReasoning returns the Responses body cred may receive; the conversation's account and an AIR peer get it whole.
// DeepSeek asks another account for the reasoning text of the tool calls instead, so it is filled in.
func withoutForeignReasoning(ctx context.Context, cred *config.CredentialConfig, body []byte, deepSeek bool) []byte {
	route := reasoningRouteFrom(ctx)
	if route == nil || cred.Type == config.ProviderTypeAIR || (route.owner == cred.Name && !route.refused) {
		return body
	}
	body = responses.DropReasoningHistory(body)
	if deepSeek {
		body = responses.FillReasoningText(body)
	}
	return body
}

// retryAfterForeignReasoning makes the first refusal retry, refusing account included, without the reasoning.
// Known issue: a refusal a stream sends after response.created is not retried unless first_token_timeout is set,
// and one a proxy sends inside a stream is not retried at all.
func retryAfterForeignReasoning(r *http.Request, cred *config.CredentialConfig, statusCode int, body []byte, triedCreds map[string]bool) bool {
	route := reasoningRouteFrom(r.Context())
	if route == nil || route.refused || statusCode < http.StatusBadRequest {
		return false
	}
	if !slices.ContainsFunc(foreignHistoryRefusals, func(refusal []byte) bool { return bytes.Contains(body, refusal) }) {
		return false
	}
	route.refused = true
	delete(triedCreds, cred.Name)
	return true
}
