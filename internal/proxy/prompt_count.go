package proxy

import (
	"net/http"
	"strconv"
	"weak"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
)

// HeaderAIRPromptTokens carries the prompt count of a request to an AIR peer.
const HeaderAIRPromptTokens = "Air-Prompt-Tokens" //nolint:gosec // G101: HTTP header name, not a credential

// promptCount is a sampled prompt count. It holds for that very body, sent to
// that credential and model: the count depends on all three.
type promptCount struct {
	tokens int
	body   weak.Pointer[byte]
	size   int
	cred   *config.CredentialConfig
	model  string
}

func (c promptCount) isFor(cred *config.CredentialConfig, model string, body []byte) bool {
	return c.size > 0 && c.size == len(body) && c.body == weak.Make(&body[0]) && c.cred == cred && c.model == model
}

func (p *Proxy) rememberPromptCount(logCtx *RequestLogContext, cred *config.CredentialConfig, model string, body []byte, tokens int) {
	if logCtx == nil || !p.releasesBody(body) {
		return
	}
	logCtx.promptCount = promptCount{tokens: tokens, body: weak.Make(&body[0]), size: len(body), cred: cred, model: model}
}

// promptCountWithoutBody returns the prompt tokens of a body about to be released: the
// reservation's count, the sending AIR peer's, or a new sample. ok is false when the body must be kept.
func (p *Proxy) promptCountWithoutBody(logCtx *RequestLogContext, model string, body []byte) (tokens int, ok bool) {
	if !p.releasesBody(body) {
		return 0, false
	}
	cred := logCtx.Credential
	if logCtx.promptCount.isFor(cred, model, body) {
		return logCtx.promptCount.tokens, true
	}
	// The peer counted the body as it sent it, without this destination's reasoning move.
	if logCtx.peerPromptTokens > 0 && cred != nil &&
		!converter.MovesReasoningToReasoningContent(cred.EffectiveProviderType(), cred.BaseURL) {
		return logCtx.peerPromptTokens, true
	}
	raw, decoded := decodeRequestBody(promptBodyForEstimate(cred, model, body))
	if !decoded {
		return 0, false
	}
	tokens = estimatePromptTokensBySample(raw, model)
	p.rememberPromptCount(logCtx, cred, model, body, tokens)
	return tokens, true
}

// adoptPeerPromptTokens takes the prompt count of a trusted AIR peer.
func (logCtx *RequestLogContext) adoptPeerPromptTokens(header http.Header) {
	values := header.Values(HeaderAIRPromptTokens)
	if !logCtx.IsProxyRequest || len(values) != 1 {
		return
	}
	if tokens, err := strconv.Atoi(values[0]); err == nil && tokens > 0 {
		logCtx.peerPromptTokens = tokens
	}
}

// setPromptTokensHeader sends the prompt count known for cred to an AIR peer.
func setPromptTokensHeader(header http.Header, cred *config.CredentialConfig, logCtx *RequestLogContext) {
	if logCtx == nil || !carriesCredentialDenylist(cred) {
		return
	}
	tokens := logCtx.peerPromptTokens
	if logCtx.promptCount.size > 0 && logCtx.promptCount.cred == cred {
		tokens = logCtx.promptCount.tokens
	}
	if tokens > 0 {
		header.Set(HeaderAIRPromptTokens, strconv.Itoa(tokens))
	}
}
