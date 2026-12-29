package proxy

import (
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func stripThoughtSignaturesForCredential(body *reqbody.Body, providerType config.ProviderType) *reqbody.Body {
	switch providerType {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini, config.ProviderTypeAIR:
		return body
	default:
		return converterutil.StripThoughtSignatures(body)
	}
}
