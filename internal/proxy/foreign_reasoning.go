package proxy

import (
	"bytes"
	"context"
	"net/http"
	"regexp"
	"slices"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// foreignHistoryRefusals are the ways a provider refuses history another account produced.
var foreignHistoryRefusals = [][]byte{
	[]byte(`"invalid_encrypted_content"`),
	[]byte("`reasoning_text` in the thinking mode must be passed back"),
	[]byte("created under a different Azure OpenAI resource"),
	[]byte("without its required 'reasoning' item"),
	[]byte("Item with id 'rs_"),
	[]byte("thought signature."),
}

// Match the provider's wrong-prefix diagnostic for a top-level Responses input item ID.
var foreignInputIDRefusal = regexp.MustCompile(`Invalid 'input\[[0-9]+\]\.id': .* Expected an ID that begins with '`)

// reasoningRoute: only owner gets what the conversation's account bound to itself, and nobody once it is refused.
// responses: the client sent a Responses body; cleanable: whether cleaning the body sent to this account would change it, nil when it may not be cleaned.
type reasoningRoute struct {
	owner     string
	responses bool
	cleanable func() bool
	refused   bool
}

func (route *reasoningRoute) owns(cred *config.CredentialConfig) bool {
	return route.owner == cred.Name && !route.refused
}

type reasoningRouteKey struct{}

func withReasoningRoute(r *http.Request, owner string, responses bool) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), reasoningRouteKey{}, &reasoningRoute{owner: owner, responses: responses}))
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

// cleanForeignHistory leaves in the body cred is sent only the history cred can read: Responses reasoning in the
// client's body for a proxy and in the passthrough or converted one for a provider, Gemini signatures elsewhere.
func (req *credentialPreparedRequest) cleanForeignHistory(ctx context.Context, cred *config.CredentialConfig, deepSeek bool) {
	if route := reasoningRouteFrom(ctx); route != nil {
		route.cleanable = nil
	}
	switch {
	case cred.IsProxyLike():
		req.proxyBody = clientBodyWithoutForeignReasoning(ctx, cred, req.proxyBody, deepSeek)
	case req.passthroughResponses || req.convertedToResponses:
		req.body = withoutForeignReasoning(ctx, cred, req.body, deepSeek)
	default:
		req.body = withoutForeignSignatures(ctx, cred, req.body)
	}
}

// clientBodyWithoutForeignReasoning is withoutForeignReasoning for the body the client sent, a Responses one only on /v1/responses.
func clientBodyWithoutForeignReasoning(ctx context.Context, cred *config.CredentialConfig, body *reqbody.Body, deepSeek bool) *reqbody.Body {
	if route := reasoningRouteFrom(ctx); route == nil || !route.responses {
		return body
	}
	return withoutForeignReasoning(ctx, cred, body, deepSeek)
}

// withoutForeignReasoning returns the Responses body cred may receive; the conversation's account and an AIR peer get it whole.
// DeepSeek asks another account for the reasoning text of the tool calls instead, so it is filled in.
func withoutForeignReasoning(ctx context.Context, cred *config.CredentialConfig, body *reqbody.Body, deepSeek bool) *reqbody.Body {
	route := reasoningRouteFrom(ctx)
	if route == nil {
		return body
	}
	route.cleanable = nil
	if cred.Type == config.ProviderTypeAIR {
		return body
	}
	return route.bodyForAccount(cred, body, func(body *reqbody.Body) *reqbody.Body {
		body = responses.DropReasoningHistory(body)
		if deepSeek {
			body = responses.FillReasoningText(body)
		}
		return body
	})
}

// withoutForeignSignatures removes Gemini signatures from tool calls and text history.
func withoutForeignSignatures(ctx context.Context, cred *config.CredentialConfig, body *reqbody.Body) *reqbody.Body {
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		route := reasoningRouteFrom(ctx)
		if route == nil {
			return body
		}
		return route.bodyForAccount(cred, body, converterutil.StripHistoryThoughtSignatures)
	}
	return body
}

// bodyForAccount leaves the conversation's account its body as is: whether clean changes it is found out only after a refusal.
func (route *reasoningRoute) bodyForAccount(cred *config.CredentialConfig, body *reqbody.Body, clean func(*reqbody.Body) *reqbody.Body) *reqbody.Body {
	if route.owns(cred) {
		route.cleanable = func() bool { return clean(body) != body }
		return body
	}
	return clean(body)
}

// retryProxyAfterForeignReasoning inspects the initial SSE bytes while the
// client response can still be retried. Other streams keep the bytes read by the peek.
// The wait for them is as long as the relay's own: until the client leaves.
func (p *Proxy) retryProxyAfterForeignReasoning(r *http.Request, cred *config.CredentialConfig, resp *ProxyResponse, triedCreds map[string]bool) bool {
	route := reasoningRouteFrom(r.Context())
	if cred.Type != config.ProviderTypeProxy || route == nil || route.refused || route.cleanable == nil {
		return false
	}
	if !resp.IsStreaming {
		return retryAfterForeignReasoning(r, cred, resp.StatusCode, resp.Body, triedCreds)
	}

	stream := &http.Response{Body: resp.StreamBody}
	payload := peekStreamStartError(stream)
	resp.StreamBody = stream.Body
	if payload == "" {
		return false
	}

	status := statusCodeFromProviderStreamError(payload)
	body := []byte(payload)
	if !retryAfterForeignReasoning(r, cred, status, body, triedCreds) {
		return false
	}
	_ = resp.StreamBody.Close()
	resp.StreamBody = nil
	resp.IsStreaming = false
	// forwardToProxy has already counted a non-200 attempt.
	if resp.StatusCode == http.StatusOK {
		p.metrics.RecordCredentialAttemptError(cred.Name)
	}
	resp.StatusCode = status
	resp.Body = body
	resp.Headers.Set("Content-Type", "application/json")
	resp.Headers.Del("Content-Length")
	dropRepresentationIntegrityHeaders(resp.Headers)
	return true
}

// retryAfterForeignReasoning makes the first refusal retry, refusing account included, without the reasoning.
// A stream can only be retried while the response is uncommitted.
func retryAfterForeignReasoning(r *http.Request, cred *config.CredentialConfig, statusCode int, body []byte, triedCreds map[string]bool) bool {
	route := reasoningRouteFrom(r.Context())
	if route == nil || route.refused || route.cleanable == nil || statusCode < http.StatusBadRequest {
		return false
	}
	if !foreignInputIDRefusal.Match(body) && !slices.ContainsFunc(foreignHistoryRefusals, func(refusal []byte) bool { return bytes.Contains(body, refusal) }) {
		return false
	}
	if !route.cleanable() {
		return false
	}
	route.refused = true
	delete(triedCreds, cred.Name)
	return true
}
