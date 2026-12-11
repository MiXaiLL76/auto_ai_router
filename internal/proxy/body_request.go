package proxy

import (
	"bytes"
	"context"
	"mime"
	"net/http"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	promanutils "github.com/mixaill76/auto_ai_router/internal/converter/proman/utils"
	"github.com/mixaill76/auto_ai_router/internal/deepseektools"
	"github.com/mixaill76/auto_ai_router/internal/loopgate"
	"github.com/mixaill76/auto_ai_router/internal/moonshottools"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// replaceModel sets the top-level model of b to newModel when it is oldModel.
func replaceModel(b *reqbody.Body, oldModel, newModel string) {
	if b == nil {
		return
	}
	if current, ok := b.String("model"); ok && current == oldModel {
		setModel(b, newModel)
	}
}

// replaceRequestModelBody sets the model of a JSON or multipart request body b.
func replaceRequestModelBody(b *reqbody.Body, contentType, modelID string) error {
	if b == nil {
		return nil
	}
	mediaType, params, err := mime.ParseMediaType(contentType)
	if err == nil && strings.EqualFold(mediaType, "multipart/form-data") {
		return b.Apply(nil, func(body []byte) ([]byte, error) {
			return replaceMultipartRequestModel(body, params["boundary"], modelID)
		})
	}
	if current, ok := b.String("model"); ok && current != modelID {
		setModel(b, modelID)
	}
	return nil
}

// setStreamTrueBody is setStreamTrue as edits of b.
func setStreamTrueBody(b *reqbody.Body) {
	if b == nil {
		return
	}
	_ = b.Apply(nil, func(body []byte) ([]byte, error) { return setStreamTrue(body), nil })
}

// injectStreamOptionsBody is injectStreamOptions as edits of b.
func injectStreamOptionsBody(b *reqbody.Body) {
	if b == nil {
		return
	}
	_ = b.Apply(nil, func(body []byte) ([]byte, error) { return injectStreamOptions(body), nil })
}

// normalizeDeveloperRoleBody is openai.NormalizeDeveloperRole as edits of b.
func normalizeDeveloperRoleBody(b *reqbody.Body) {
	if b == nil || !b.Contains(`"developer"`) {
		return
	}
	_ = b.Apply(nil, func(body []byte) ([]byte, error) { return openai.NormalizeDeveloperRole(body), nil })
}

// stripThoughtSignaturesBody is stripThoughtSignaturesForCredential as edits of b.
func stripThoughtSignaturesBody(b *reqbody.Body, providerType config.ProviderType) {
	switch providerType {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini, config.ProviderTypeAIR:
		return
	}
	if b == nil || !b.Contains(converterutil.ThoughtSignatureSeparator) && !b.Contains("thought_signature") {
		return
	}
	_ = b.Apply(nil, func(body []byte) ([]byte, error) {
		return stripThoughtSignaturesForCredential(body, providerType), nil
	})
}

// applyAnthropicDefaultMaxTokensBody is applyAnthropicDefaultMaxTokens as edits of b.
func (p *Proxy) applyAnthropicDefaultMaxTokensBody(cred *config.CredentialConfig, prepared *orchestratedRequest, realModelID string, b *reqbody.Body) {
	if b == nil || !anthropicDefaultMaxTokensApplies(cred, prepared, realModelID) {
		return
	}
	_ = b.Apply(nil, func(body []byte) ([]byte, error) {
		return p.applyAnthropicDefaultMaxTokens(cred, prepared, realModelID, body), nil
	})
}

// forceWebSearchResultsBody asks for web search results on a chat completions request b forwarded as-is to a remote router.
func forceWebSearchResultsBody(path string, b *reqbody.Body) {
	if b == nil || !isChatCompletionsPath(path) || !b.Contains(`"web_search"`) {
		return
	}
	_ = b.Apply(nil, func(body []byte) ([]byte, error) { return openai.ForceWebSearchResults(body), nil })
}

// webSearchResultsHiddenFromClientBody is webSearchResultsHiddenFromClient of b.
func webSearchResultsHiddenFromClientBody(path string, b *reqbody.Body) bool {
	return b != nil && isChatCompletionsPath(path) && webSearchHiddenBody(b)
}

// applyLiteLLMRequestCompatibilityBody is applyLiteLLMRequestCompatibility as edits of b; it reports a change.
func applyLiteLLMRequestCompatibilityBody(path string, b *reqbody.Body) bool {
	if path != "/v1/embeddings" {
		return false
	}
	changed := false
	_ = b.Apply(nil, func(body []byte) ([]byte, error) {
		out := applyLiteLLMRequestCompatibility(path, body)
		changed = !bytes.Equal(out, body)
		return out, nil
	})
	return changed
}

// routerRunsBuiltInToolsBody reports whether the router would run a built-in tool of request b, the Moonshot adapter's or DeepSeek's.
func (p *Proxy) routerRunsBuiltInToolsBody(modelID string, cred *config.CredentialConfig, b *reqbody.Body) bool {
	if b == nil {
		return false
	}
	if p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) &&
		moonshottools.HasBuiltInTool(b.Bytes()) {
		return true
	}
	if p.deepSeekToolsEnabled && deepSeekToolsEnabledFor(modelID, cred) &&
		deepseektools.HasBuiltInTool(b.Bytes()) {
		return true
	}
	return false
}

// routerToolLoopPossible reports whether a streamed answer of modelID through cred may run the router's tool loop.
func (p *Proxy) routerToolLoopPossible(modelID string, cred *config.CredentialConfig) bool {
	return (p.deepSeekToolsEnabled && deepSeekToolsEnabledFor(modelID, cred)) ||
		(p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred))
}

// withForcedStreamKeyScanBody is withForcedStreamKeyScan of b.
func withForcedStreamKeyScanBody(r *http.Request, b *reqbody.Body) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), forcedStreamKeysContextKey{}, b != nil && forcedStreamKeysBody(b)))
}

// forcedStreamBlockerForAttemptBody is forcedStreamBlockerForAttempt of b.
func forcedStreamBlockerForAttemptBody(ctx context.Context, b *reqbody.Body, added map[string]any) string {
	if has, known := ctx.Value(forcedStreamKeysContextKey{}).(bool); known && !has {
		_, bestOf := added["best_of"]
		_, beam := added["use_beam_search"]
		if !bestOf && !beam {
			return ""
		}
	}
	return forcedStreamBlocker(bodyBytes(b))
}

// bindPromptSessionBody is bindPromptSession of b.
func (p *Proxy) bindPromptSessionBody(logCtx *RequestLogContext, b *reqbody.Body) {
	if !p.stickyPromptHash || p.sessionStore == nil || logCtx.SessionID != "" ||
		b == nil || !b.Contains(`"cache_control"`) {
		return
	}
	p.bindPromptSession(logCtx, b.Bytes())
}

// applyVisionFallbackToBaseBody is applyVisionFallbackToBase of b; a rewrite is a view derived from b.
func (p *Proxy) applyVisionFallbackToBaseBody(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	b *reqbody.Body,
	modelID string,
	format visionBodyFormat,
) (*reqbody.Body, bool) {
	if p.modelManager == nil || b == nil || (!b.Contains("image") && !b.Contains(visionMarkerNeedle)) {
		return nil, true
	}
	out, ok := p.applyVisionFallbackToBase(w, r, logCtx, b.Bytes(), modelID, format)
	if !ok || out == nil {
		return nil, ok
	}
	return b.Derive(out), true
}

// unsupportedCredentialRequestBody is unsupportedCredentialRequest of b.
func unsupportedCredentialRequestBody(cred *config.CredentialConfig, b *reqbody.Body, selectedModel string) (string, string) {
	if !promanutils.IsCredential(cred) {
		return "", ""
	}
	return unsupportedCredentialRequest(cred, bodyBytes(b), selectedModel)
}

// systemOneRequestBytes is the request body systemOneUsage estimates from: nil unless it would read it.
func (p *Proxy) systemOneRequestBytes(logCtx *RequestLogContext, b *reqbody.Body) []byte {
	if logCtx == nil || !logCtx.IsSystemOne || !p.tiktokenEnabled || b == nil {
		return nil
	}
	return b.Bytes()
}

// deriveBody returns b when out is in, the bytes of b, and otherwise a view of out derived from b.
func deriveBody(b *reqbody.Body, in, out []byte) *reqbody.Body {
	if len(out) == len(in) && (len(in) == 0 || &out[0] == &in[0]) {
		return b
	}
	return b.Derive(out)
}

// stepBody wraps a body built by a router-run tool loop step.
func stepBody(body []byte) *reqbody.Body {
	return reqbody.FromBytes(body, nil)
}

// heldBytes returns the bytes of b and pins them past Commit until the request body is released.
func heldBytes(b *reqbody.Body) []byte {
	if b == nil {
		return nil
	}
	data := b.Bytes()
	b.Hold()
	return data
}

// loopGateUpstreamView is loopGateUpstreamBody as edits of b.
func (p *Proxy) loopGateUpstreamView(ctx context.Context, logCtx *RequestLogContext, cred *config.CredentialConfig, modelID string, streaming bool, b *reqbody.Body) *loopGateForcedStream {
	if logCtx.loopGateFormat != loopgate.FormatChat || logCtx.loopGateSettings.Mode != config.LoopGateEnforce {
		logCtx.loopGateStripUsage = false
		return nil
	}
	if b == nil {
		_, forced := p.loopGateUpstreamBody(ctx, logCtx, cred, modelID, streaming, nil)
		return forced
	}
	var forced *loopGateForcedStream
	_ = b.Apply(nil, func(body []byte) ([]byte, error) {
		out, f := p.loopGateUpstreamBody(ctx, logCtx, cred, modelID, streaming, body)
		forced = f
		return out, nil
	})
	return forced
}

// simulatesNonStream reports whether a stream with status answers a non-streaming client through handleSimulatedNonStream.
func (p *Proxy) simulatesNonStream(prepared *orchestratedRequest, streaming bool, status int) bool {
	chatResponse := p.forceStreamForTTFT && !streaming && !prepared.nativeResponses && !prepared.passthroughResponses
	return (chatResponse || prepared.forcedNativeNonStream || prepared.forcedPassthroughNonStream) &&
		status >= http.StatusOK && status < http.StatusMultipleChoices
}

// armProxyStreamEstimate arms the prompt estimate the proxy stream handler of a response with status reads.
func (p *Proxy) armProxyStreamEstimate(logCtx *RequestLogContext, prepared *orchestratedRequest, status int, body, proxyBody *reqbody.Body, modelID, realModelID string) {
	switch {
	case prepared.convertedMessages && status >= http.StatusOK && status < http.StatusMultipleChoices,
		prepared.convertedResp, prepared.passthroughResponses:
		p.setPromptTokensEstimate(logCtx, body, realModelID)
	default:
		tokenizerModelID := realModelID
		if tokenizerModelID == "" {
			tokenizerModelID = modelID
		}
		p.setPromptTokensEstimate(logCtx, proxyBody, tokenizerModelID)
	}
}

// closeRequestBody closes the client's request body.
func (p *Proxy) closeRequestBody(r *http.Request) {
	if closeErr := r.Body.Close(); closeErr != nil {
		p.logger.WarnContext(r.Context(), "Failed to close request body", "error", closeErr)
	}
}

// cloneBody returns a clone of b, or an empty view when b is nil.
func cloneBody(b *reqbody.Body) *reqbody.Body {
	if b == nil {
		return reqbody.FromBytes(nil, nil)
	}
	return b.Clone()
}

// bodyBytes returns the bytes of b, nil when b is nil.
func bodyBytes(b *reqbody.Body) []byte {
	if b == nil {
		return nil
	}
	return b.Bytes()
}
