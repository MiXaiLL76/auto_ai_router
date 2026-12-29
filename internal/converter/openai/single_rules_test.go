package openai

import (
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// The rules of RequestRules and ClientParamRules one at a time, on bytes.

func applyRules(body []byte, rules RequestRules) []byte {
	return rules.Apply(reqbody.Parse(body)).Bytes()
}

func editFields(body []byte, edit func(map[string]json.RawMessage)) []byte {
	b := reqbody.Parse(body)
	obj := b.Object()
	if obj == nil {
		return b.Bytes()
	}
	edit(obj.Fields)
	return b.Encode(obj).Bytes()
}

func UpdateJSONField(body []byte, mapping ModelParamsMapping) []byte {
	return editFields(body, func(fields map[string]json.RawMessage) { applyMapping(fields, mapping) })
}

func StripResponseFormat(body []byte) []byte {
	return UpdateJSONField(body, ModelParamsMapping{KeysToRemove: []string{"response_format"}})
}

func StripCacheSalt(body []byte) []byte {
	return applyRules(body, RequestRules{StripCacheSalt: true})
}

func StripStreamOptions(body []byte) []byte {
	return applyRules(body, RequestRules{StripStreamOptions: true})
}

func StripOpenRouterOnlyFields(body []byte) []byte {
	return applyRules(body, RequestRules{StripOpenRouterOnlyFields: true})
}

func StripVLLMOnlySamplingParams(body []byte) []byte {
	return applyRules(body, RequestRules{StripVLLMOnlySamplingParams: true})
}

func StripContextManagement(body []byte) []byte {
	return applyRules(body, RequestRules{StripContextManagement: true})
}

func RebuildStreamOptionsIncludeUsageOnly(body []byte) []byte {
	return applyRules(body, RequestRules{StreamOptionsIncludeUsageOnly: true})
}

func ConvertWebSearchTools(body []byte) []byte {
	return ConvertWebSearchToolsForModel(body, false)
}

func ConvertWebSearchToolsForModel(body []byte, allowDeepSeekNative bool) []byte {
	return editFields(body, func(fields map[string]json.RawMessage) { convertWebSearchToolsFields(fields, allowDeepSeekNative) })
}

func DropEmptyTools(body []byte) []byte {
	return editFields(body, func(fields map[string]json.RawMessage) { dropEmptyToolsFields(fields) })
}

func MapReasoningEffort(body []byte, resolve func(string) (string, bool)) []byte {
	return editFields(body, func(fields map[string]json.RawMessage) { mapReasoningEffortFields(fields, resolve) })
}

func ReplaceBodyParam(modelID string, body []byte) []byte {
	return editFields(body, func(fields map[string]json.RawMessage) { replaceBodyParamFields(modelID, fields) })
}

func ReplaceResponsesBodyParam(modelID string, body []byte) []byte {
	return editFields(body, func(fields map[string]json.RawMessage) { replaceResponsesBodyParamFields(modelID, fields) })
}

// Every rule of a run on its own, in the order Apply takes them.

func (r RequestRules) applyOneByOne(body []byte) []byte {
	for _, rule := range []RequestRules{
		{ChatTools: r.ChatTools, AllowDeepSeekNative: r.ChatTools && r.AllowDeepSeekNative},
		{StripCacheSalt: r.StripCacheSalt},
		{StreamOptionsIncludeUsageOnly: r.StreamOptionsIncludeUsageOnly},
		{StripOpenRouterOnlyFields: r.StripOpenRouterOnlyFields},
		{StripVLLMOnlySamplingParams: r.StripVLLMOnlySamplingParams},
		{StripContextManagement: r.StripContextManagement},
		{StripStreamOptions: r.StripStreamOptions},
	} {
		body = applyRules(body, rule)
	}
	return body
}

func (r ClientParamRules) applyOneByOne(body []byte) []byte {
	body = DropEmptyTools(body)
	if r.MapEffort != nil {
		body = MapReasoningEffort(body, r.MapEffort)
	}
	if r.Chat {
		return ReplaceBodyParam(r.ModelID, body)
	}
	return ReplaceResponsesBodyParam(r.ModelID, body)
}
