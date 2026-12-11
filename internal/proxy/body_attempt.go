package proxy

import (
	"bytes"
	"encoding/json/jsontext"
	"net/http"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/config"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/moonshottools"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// Top-level fields each rule of an attempt reads or writes.
var (
	dropEmptyToolsFields          = []string{"tools", "tool_choice", "parallel_tool_calls"}
	reasoningEffortFields         = []string{"reasoning_effort", "chat_template_kwargs", "reasoning"}
	chatReasoningParamFields      = []string{"max_tokens", "max_completion_tokens", "logprobs", "top_logprobs", "temperature", "top_p", "frequency_penalty", "presence_penalty", "reasoning_effort", "reasoning"}
	responsesReasoningParamFields = []string{"reasoning", "temperature", "top_p", "top_logprobs", "include"}
	tokenLimitFields              = []string{"max_tokens", "max_completion_tokens", "max_output_tokens"}
	streamFields                  = []string{"stream", "stream_options"}
)

// sanitizeClientParamsBody is sanitizeClientParams as edits of b, the body req sends.
func (p *Proxy) sanitizeClientParamsBody(r *http.Request, modelID string, cred *config.CredentialConfig, req credentialPreparedRequest, b *reqbody.Body) {
	chatShaped := strings.HasSuffix(req.path, "/chat/completions")
	if cred.IsProxyLike() ||
		(!chatShaped && !req.passthroughResponses && !req.nativeResponses && !req.convertedToResponses) {
		return
	}
	if tools, ok := b.Field("tools"); ok && isEmptyJSONArray(tools) {
		_ = b.Apply(dropEmptyToolsFields, bodyRule(openai.DropEmptyTools))
	}
	if p.modelManager != nil {
		if effortMap := p.modelManager.GetReasoningEffortMap(modelID, cred.Name); effortMap != nil {
			_ = b.Apply(reasoningEffortFields, func(body []byte) ([]byte, error) {
				return openai.MapReasoningEffort(body, func(v string) (string, bool) {
					mapped, changed := effortMap.Resolve(v)
					if changed {
						p.logger.DebugContext(r.Context(), "Rewrote reasoning effort via reasoning_effort_map",
							"model", modelID, "credential", cred.Name, "from", v, "to", mapped)
					}
					return mapped, changed
				}), nil
			})
		}
	}
	if openai.IsReasoningModel(req.realModelID) {
		if chatShaped {
			_ = b.Apply(chatReasoningParamFields, func(body []byte) ([]byte, error) {
				return openai.ReplaceBodyParam(req.realModelID, body), nil
			})
		} else {
			_ = b.Apply(responsesReasoningParamFields, func(body []byte) ([]byte, error) {
				return openai.ReplaceResponsesBodyParam(req.realModelID, body), nil
			})
		}
	}
	if p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) {
		_ = b.Apply(nil, func(body []byte) ([]byte, error) {
			rewritten, plan, rewriteErr := moonshottools.RewriteRequest(body)
			switch {
			case rewriteErr != nil:
				p.logger.WarnContext(r.Context(), "Could not rewrite the built-in search tools for the router-run adapter",
					"model", modelID, "credential", cred.Name, "error", rewriteErr)
			case plan != nil:
				p.logger.DebugContext(r.Context(), "Router will run the built-in search/fetch tools itself",
					"model", modelID, "credential", cred.Name, "plan", describeMoonshotToolPlan(plan))
				return rewritten, nil
			}
			return body, nil
		})
	}
	if p.deepSeekToolsEnabled && deepSeekToolsEnabledFor(modelID, cred) {
		_ = b.Apply(nil, func(body []byte) ([]byte, error) {
			return p.applyDeepSeekToolTools(r, modelID, cred, body), nil
		})
	}
}

// defaultParamsBody is openai.ApplyDefaultParams as edits of b.
func defaultParamsBody(b *reqbody.Body, defaults map[string]any) {
	if len(defaults) == 0 {
		return
	}
	names := make([]string, 0, len(defaults)+len(tokenLimitFields))
	for key := range defaults {
		names = append(names, key)
	}
	names = append(names, tokenLimitFields...)
	_ = b.Apply(names, func(body []byte) ([]byte, error) {
		return openai.ApplyDefaultParams(body, defaults), nil
	})
}

// forceStreamBody is forcedStreamRequestBody as edits of b.
func forceStreamBody(b *reqbody.Body, opts forcedStreamOptions) bool {
	ok := false
	_ = b.Apply(streamFields, func(body []byte) ([]byte, error) {
		var out []byte
		out, ok = forcedStreamRequestBody(body, opts)
		return out, nil
	})
	return ok
}

// cacheControlOutcomeBody is anthropicconv.InjectCacheControlOutcome as edits of b.
func cacheControlOutcomeBody(b *reqbody.Body) anthropicconv.CacheControlOutcome {
	if anthropicconv.ClientSuppliedCacheControlBody(b) {
		return anthropicconv.CacheControlClientSupplied
	}
	outcome := anthropicconv.CacheControlNone
	_ = b.Apply(nil, func(body []byte) ([]byte, error) {
		var out []byte
		out, outcome = anthropicconv.InjectCacheControlOutcome(body)
		return out, nil
	})
	return outcome
}

// bodyRule adapts a request rule that cannot fail to Apply.
func bodyRule(rule func([]byte) []byte) func([]byte) ([]byte, error) {
	return func(body []byte) ([]byte, error) { return rule(body), nil }
}

// isEmptyJSONArray reports whether v is an array without elements.
func isEmptyJSONArray(v jsontext.Value) bool {
	return v.Kind() == '[' && len(bytes.Trim(v[1:len(v)-1], " \t\r\n")) == 0
}
