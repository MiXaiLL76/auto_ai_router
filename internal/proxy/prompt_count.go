package proxy

import (
	"net/http"
	"strconv"
	"weak"

	"github.com/mixaill76/auto_ai_router/internal/config"
)

// HeaderAIRPromptTokens carries the sampled prompt count of a request to an AIR peer.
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
	if logCtx.peerPromptTokens > 0 {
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

// adoptPeerPromptTokens takes the prompt count of a trusted AIR peer. It holds until this
// router rewrites the prompt (see setBaseBody in orchestrateRequest).
func (logCtx *RequestLogContext) adoptPeerPromptTokens(header http.Header) {
	if !logCtx.IsProxyRequest {
		return
	}
	if tokens, err := strconv.Atoi(header.Get(HeaderAIRPromptTokens)); err == nil && tokens > 0 {
		logCtx.peerPromptTokens = tokens
	}
}

// setPromptTokensHeader sends the known prompt count to an AIR peer. The peer uses it only as
// an estimate, so a count made for another credential of this request will do.
func setPromptTokensHeader(header http.Header, cred *config.CredentialConfig, logCtx *RequestLogContext) {
	if logCtx == nil || cred.Type != config.ProviderTypeAIR {
		return
	}
	tokens := logCtx.promptCount.tokens
	if tokens == 0 {
		tokens = logCtx.peerPromptTokens
	}
	if tokens > 0 {
		header.Set(HeaderAIRPromptTokens, strconv.Itoa(tokens))
	}
}
