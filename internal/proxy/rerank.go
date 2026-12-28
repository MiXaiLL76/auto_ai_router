package proxy

import (
	"context"
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/converter"
)

// rerankPath is the rerank endpoint of OpenAI-compatible servers such as vLLM.
// A request carries the model, a query and the documents to score against it;
// the reply carries results (index, relevance_score and, unless turned off,
// the document) and usage. There is no chat shape and no streaming: the body
// goes upstream as is, only the model id is swapped, and the reply comes back
// with only the model it names changed.
const rerankPath = "/v1/rerank"

func isRerankPath(path string) bool {
	return path == rerankPath
}

// admitRerankRequest rejects stream:true on /v1/rerank before a credential is
// picked: a rerank reply is one JSON document, and the streaming path would
// wait for a first token that never comes.
func (p *Proxy) admitRerankRequest(w http.ResponseWriter, logCtx *RequestLogContext, modelID string, streaming bool) bool {
	if !logCtx.IsRerank || !streaming {
		return true
	}
	return p.rejectEndpointRequest(w, logCtx, modelID, "stream is not supported by the rerank API")
}

// rerankUsage settles the token count of a rerank reply. A rerank request has
// input tokens only. vLLM reports them as usage.prompt_tokens next to
// total_tokens; its releases from before that field, and other servers, report
// total_tokens alone, which is no prompt count to the usage reader, so the
// reply would feed the TPM and still be billed as free. That total is billed
// as input. A successful reply without any usage is billed on the request's
// prompt estimate instead of passing as a free call, and logged; with no
// requestBody at hand the request's armed estimate is used. Every other
// request is returned unchanged.
func (p *Proxy) rerankUsage(
	ctx context.Context,
	logCtx *RequestLogContext,
	credName string,
	statusCode int,
	requestBody []byte,
	realModelID string,
	tokens int,
	usage *converter.TokenUsage,
) (int, *converter.TokenUsage) {
	if logCtx == nil || !logCtx.IsRerank || statusCode < http.StatusOK || statusCode >= http.StatusMultipleChoices {
		return tokens, usage
	}
	if usage.Total() == 0 && tokens > 0 {
		billed := converter.TokenUsage{}
		if usage != nil {
			billed = *usage
		}
		billed.PromptTokens = tokens
		usage = &billed
	}
	if usage.Total() == 0 {
		usage = p.promptEstimateUsage(ctx, logCtx, "Rerank reply carries no usage, billing the request's prompt estimate",
			credName, requestBody, realModelID, usage)
	}
	if tokens <= 0 {
		tokens = usage.Total()
	}
	return tokens, usage
}
