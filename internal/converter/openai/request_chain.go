package openai

import "github.com/mixaill76/auto_ai_router/internal/reqbody"

// RequestRules and ClientParamRules each apply a run of small rules in one go:
// every rule works on the same set of top-level members, and the body is written
// back once -- or not at all when no rule had anything to do.

// RequestRules is the run of rules ProviderConverter.RequestFrom applies to
// a request bound for an OpenAI-wire-protocol destination. Each field turns
// one rule on; the order of application is fixed and is the field order.
type RequestRules struct {
	// ChatTools applies convertWebSearchToolsFields, then forceWebSearchResultsFields.
	// For Chat Completions bodies only.
	ChatTools bool
	// AllowDeepSeekNative keeps DeepSeek's own server tools
	// (deepseek_web_search, deepseek_read_url) on a credential that runs them
	// (deepseek_tools + a DeepSeek model).
	AllowDeepSeekNative bool
	// StripCacheSalt removes cacheSaltFields.
	StripCacheSalt bool
	// StreamOptionsIncludeUsageOnly applies rebuildStreamOptionsFields.
	StreamOptionsIncludeUsageOnly bool
	// StripOpenRouterOnlyFields removes openRouterOnlyFields.
	StripOpenRouterOnlyFields bool
	// StripVLLMOnlySamplingParams removes vllmOnlySamplingParams.
	StripVLLMOnlySamplingParams bool
	// StripContextManagement removes context_management, a field of Anthropic's
	// Messages API and of the Responses API that the conversions to Chat
	// Completions copy.
	StripContextManagement bool
	// StripStreamOptions removes stream_options altogether, for the native
	// Anthropic Messages API: it has no such concept, answers 400 to the field
	// ("stream_options: Extra inputs are not permitted") and always reports the
	// usage of a stream.
	StripStreamOptions bool
}

// Apply applies the enabled rules to body.
func (r RequestRules) Apply(body *reqbody.Body) *reqbody.Body {
	if r == (RequestRules{}) {
		return body
	}
	obj := body.Object()
	if obj == nil {
		return body
	}
	fields := obj.Fields
	remove := func(names ...string) {
		for _, name := range names {
			delete(fields, name)
		}
	}
	if r.ChatTools {
		convertWebSearchToolsFields(fields, r.AllowDeepSeekNative)
		forceWebSearchResultsFields(fields, true)
	}
	if r.StripCacheSalt {
		remove(cacheSaltFields...)
	}
	if r.StreamOptionsIncludeUsageOnly {
		rebuildStreamOptionsFields(fields)
	}
	if r.StripOpenRouterOnlyFields {
		remove(openRouterOnlyFields...)
	}
	if r.StripVLLMOnlySamplingParams {
		remove(vllmOnlySamplingParams...)
	}
	if r.StripContextManagement {
		remove("context_management")
	}
	if r.StripStreamOptions {
		remove("stream_options")
	}
	return body.Encode(obj)
}

// ClientParamRules is the run of client-parameter rules the proxy applies
// before a request is converted for its destination: dropEmptyToolsFields,
// then mapReasoningEffortFields, then the reasoning-model parameter rules.
type ClientParamRules struct {
	// ModelID is the provider's model name, for the reasoning-model rules.
	ModelID string
	// MapEffort, when set, is mapReasoningEffortFields' resolver.
	MapEffort func(string) (string, bool)
	// Chat selects replaceBodyParamFields (a Chat Completions body); otherwise
	// replaceResponsesBodyParamFields (a Responses API body).
	Chat bool
}

// Apply applies the rules to body.
func (r ClientParamRules) Apply(body *reqbody.Body) *reqbody.Body {
	obj := body.Object()
	if obj == nil {
		return body
	}
	dropEmptyToolsFields(obj.Fields)
	mapReasoningEffortFields(obj.Fields, r.MapEffort)
	if r.Chat {
		replaceBodyParamFields(r.ModelID, obj.Fields)
	} else {
		replaceResponsesBodyParamFields(r.ModelID, obj.Fields)
	}
	return body.Encode(obj)
}
