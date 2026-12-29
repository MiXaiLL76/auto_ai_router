package openai

import (
	"bytes"
	"encoding/json"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// ModelParamsMapping defines parameter transformations for a model family.
type ModelParamsMapping struct {
	// KeysToReplace maps old parameter names to new ones (e.g., "max_tokens" → "max_completion_tokens").
	// Replacement is skipped if the new key already exists in the request body.
	KeysToReplace map[string]string
	// KeysToRemove lists parameters to strip from the request body.
	KeysToRemove []string
}

// applyMapping renames mapping.KeysToReplace and removes mapping.KeysToRemove in data.
func applyMapping[V any](data map[string]V, mapping ModelParamsMapping) {
	// 1. Replace keys (rename parameters)
	for oldKey, newKey := range mapping.KeysToReplace {
		if val, ok := data[oldKey]; ok {
			// Only replace if the target key is NOT already present.
			// This prevents overwriting an explicitly set max_completion_tokens
			// when max_tokens is also provided.
			if _, exists := data[newKey]; !exists {
				data[newKey] = val
			}
			delete(data, oldKey)
		}
	}

	// 2. Remove unsupported keys
	for _, key := range mapping.KeysToRemove {
		delete(data, key)
	}
}

// ReplaceModelInBody replaces the "model" field value in a JSON body.
// Uses byte-level replacement of `"model":"oldValue"` to avoid full
// re-serialization in the common case. json.Marshal never escapes a forward
// slash, so this fast path only matches when the body encodes the model
// string the same way -- a client (or intermediary) that escapes it as
// "openai\/gpt-5.5" instead of "openai/gpt-5.5" is equally valid JSON but
// won't byte-match. Falls back to a real (but still shallow, no
// messages/tools re-encoding cost beyond a single top-level pass) parse of
// just the "model" field so an alternate valid encoding can't silently skip
// the rewrite -- which would otherwise forward the client-facing alias
// instead of the resolved real model name to the upstream, which then 400s
// "model not found" for a name it never heard of.
//
// The fast path only runs when `"model"` appears exactly once: with two or
// more occurrences (a client sending a duplicate top-level key, not valid
// per a strict JSON grammar but accepted and resolved last-value-wins by
// every real parser, this one's own fallback included), bytes.Replace's
// count=1 would touch only the first occurrence and leave a second, stale
// "model" value in the body -- the one that would actually win once
// whatever's on the other end parses it. Falling back to the parse-based
// path there produces a single, unambiguous "model" key instead.
func ReplaceModelInBody(body []byte, oldModel, newModel string) []byte {
	oldToken, _ := json.Marshal(oldModel) //nolint:errcheck // json.Marshal on a plain string never fails //
	newToken, _ := json.Marshal(newModel) //nolint:errcheck // json.Marshal on a plain string never fails //

	if bytes.Count(body, quotedModelKeyBytes) == 1 {
		// Replace "model":"oldModel" → "model":"newModel"
		// Handles both with and without spaces after colon
		patterns := [][]byte{
			append([]byte(`"model":`), oldToken...),
			append([]byte(`"model": `), oldToken...),
		}
		replacements := [][]byte{
			append([]byte(`"model":`), newToken...),
			append([]byte(`"model": `), newToken...),
		}

		for i, pattern := range patterns {
			if bytes.Contains(body, pattern) {
				return bytes.Replace(body, pattern, replacements[i], 1)
			}
		}
	}

	return replaceModelFieldViaParse(body, oldModel, newToken)
}

// ReplaceModel is ReplaceModelInBody for a request body.
func ReplaceModel(body *reqbody.Body, oldModel, newModel string) *reqbody.Body {
	if current, ok := jsonscan.String(body.Raw("model")); !ok || current != oldModel {
		return body
	}
	newToken, _ := json.Marshal(newModel) //nolint:errcheck // json.Marshal on a plain string never fails //
	return body.Set("model", newToken)
}

var quotedModelKeyBytes = []byte(`"model"`)

// replaceModelFieldViaParse is ReplaceModelInBody's fallback for a body whose
// "model" field is present but encoded differently than json.Marshal would
// produce (e.g. an escaped forward slash). A shallow map[string]json.RawMessage
// pass is enough: every other field (messages, tools, ...) is carried through
// untouched as raw bytes, so this doesn't pay to re-parse or re-encode them.
func replaceModelFieldViaParse(body []byte, oldModel string, newToken []byte) []byte {
	obj, ok := jsonscan.ParseObject(body)
	if !ok {
		return body
	}
	raw, ok := obj.Fields["model"]
	if !ok {
		return body
	}
	var current string
	if err := json.Unmarshal(raw, &current); err != nil || current != oldModel {
		return body
	}
	obj.Fields["model"] = newToken
	return obj.Encode()
}

// defaultParamSynonymGroups lists sets of request keys that set the same value. A
// client that sent any member of a group has already chosen it, so a default keyed
// on another member must not be added too: max_tokens next to max_completion_tokens
// is ambiguous for the server. Grouped (rather than keyed one-directionally) so the
// check works regardless of which spelling the default itself happens to use.
var defaultParamSynonymGroups = [][]string{
	{"max_tokens", "max_completion_tokens", "max_output_tokens"},
}

// ResponsesDefaultParams returns defaults with its Chat Completions token-limit keys
// (max_tokens / max_completion_tokens) renamed to the Responses API's max_output_tokens,
// for applying a deployment's defaults to a /v1/responses body. Without the rename the
// limit would land under a key the Responses API does not read. defaults is not modified.
func ResponsesDefaultParams(defaults map[string]any) map[string]any {
	limit, hasLimit := defaults["max_completion_tokens"]
	if !hasLimit {
		limit, hasLimit = defaults["max_tokens"]
	}
	if !hasLimit {
		return defaults
	}
	out := make(map[string]any, len(defaults))
	for k, v := range defaults {
		if k != "max_tokens" && k != "max_completion_tokens" {
			out[k] = v
		}
	}
	if _, ok := out["max_output_tokens"]; !ok {
		out["max_output_tokens"] = limit
	}
	return out
}

// ApplyDefaultParams sets each key of defaults that is absent from the top level of a
// JSON request body, leaving every key the client sent untouched. It mirrors LiteLLM,
// where a deployment's litellm_params are merged under the request kwargs. Values
// already in the body keep their exact bytes; the body is returned as is when there is
// nothing to add or it is not a JSON object.
func ApplyDefaultParams(body *reqbody.Body, defaults map[string]any) *reqbody.Body {
	obj := body.Object()
	if len(defaults) == 0 || obj == nil {
		return body
	}
	for key, value := range defaults {
		if clientSetParam(obj.Fields, key) {
			continue
		}
		if raw, err := json.Marshal(value); err == nil {
			obj.Fields[key] = raw
		}
	}
	return body.Encode(obj)
}

// clientSetParam reports whether the request already carries key or a synonym of it.
func clientSetParam(top map[string]json.RawMessage, key string) bool {
	if _, present := top[key]; present {
		return true
	}
	for _, group := range defaultParamSynonymGroups {
		if !slices.Contains(group, key) {
			continue
		}
		for _, synonym := range group {
			if synonym == key {
				continue
			}
			if _, present := top[synonym]; present {
				return true
			}
		}
	}
	return false
}

// --- OpenAI reasoning model parameter rules ---

// reasoningModelFamilies lists the OpenAI reasoning model families. They take
// max_completion_tokens instead of max_tokens, and accept samplingParams only while
// reasoning is off (see reasoningOff).
var reasoningModelFamilies = []string{"o1", "o3", "o4", "gpt-5", "gpt-6"}

// samplingParams are the Chat Completions params OpenAI reasoning models reject with
// 400 while reasoning is on.
var samplingParams = []string{
	"temperature",
	"top_p",
	"frequency_penalty",
	"presence_penalty",
}

// chatLogprobsParams are dropped from Chat Completions bodies for reasoning models
// regardless of the reasoning effort.
var chatLogprobsParams = []string{"logprobs", "top_logprobs"}

// responsesSamplingParams are the Responses API params reasoning models reject while
// reasoning is on. The Responses API has no penalties and requests logprobs through
// include (see responsesLogprobsInclude).
var responsesSamplingParams = []string{"temperature", "top_p", "top_logprobs"}

const responsesLogprobsInclude = "message.output_text.logprobs"

// Bedrock's OpenAI model IDs carry the provider as a dot-separated namespace,
// optionally behind a region/profile prefix (global, us, eu, ...):
//
//	openai.gpt-6-luna
//	global.openai.gpt-6-luna
//	us.openai.gpt-5.6-sol
//	openai.gpt-oss-120b-1:0
//
// bedrockOpenAIPrefixPattern drops the namespace and profile. The profile is a
// single dot-separated segment such as "global", "us" or "us-gov".
var bedrockOpenAIPrefixPattern = regexp.MustCompile(`^(?:[a-z0-9-]+\.)?openai\.`)

// bedrockOpenAIVersionPattern drops the "-<version>:<minor>" suffix Bedrock
// puts on its OpenAI model IDs: "gpt-oss-120b-1:0" names gpt-oss-120b.
var bedrockOpenAIVersionPattern = regexp.MustCompile(`-(?:v)?\d+:\d+$`)

// NormalizeModelName returns the bare model name from an ID under any provider
// spelling: slash prefixes ("openai/gpt-5", "vertex/o3"), colon prefixes
// ("openai:gpt-5"), Bedrock's dot-separated namespace with an optional profile
// ("global.openai.gpt-6-luna"), Bedrock's version suffix
// ("openai.gpt-oss-120b-1:0"), and the "-chat"/"_chat" suffixes.
func NormalizeModelName(modelID string) string {
	modelID = strings.ToLower(strings.TrimSpace(modelID))

	// Strip provider prefix: "openai/gpt-5" → "gpt-5", "vertex/o3" → "o3"
	if idx := strings.LastIndex(modelID, "/"); idx >= 0 {
		modelID = modelID[idx+1:]
	}

	// Strip Bedrock's OpenAI namespace and version: "global.openai.gpt-6-luna"
	// → "gpt-6-luna", "openai.gpt-oss-120b-1:0" → "gpt-oss-120b". The colon
	// below is a LiteLLM provider separator, not Bedrock's version marker, so
	// a Bedrock id skips it; another provider's id keeps its own spelling.
	if stripped := bedrockOpenAIPrefixPattern.ReplaceAllString(modelID, ""); stripped != modelID {
		modelID = bedrockOpenAIVersionPattern.ReplaceAllString(stripped, "")
	} else if !strings.HasPrefix(modelID, "ft:") {
		// Fine-tuned IDs ("ft:gpt-3.5-turbo-0125:org-id") carry colons of their
		// own; stripping to the last one would leave just the org id and lose
		// the base model the tokenizer selection needs.
		// Strip provider prefix with colon: "openai:gpt-5" → "gpt-5"
		if idx := strings.LastIndex(modelID, ":"); idx >= 0 {
			modelID = modelID[idx+1:]
		}
	}

	// Strip known suffixes: "_chat", "-chat"
	modelID = strings.TrimSuffix(modelID, "_chat")
	modelID = strings.TrimSuffix(modelID, "-chat")

	return modelID
}

// extractBaseModelName strips provider prefixes and known suffixes from a model ID.
// Examples:
//
//	"openai/gpt-5"                  → "gpt-5"
//	"openai:gpt-5"                  → "gpt-5"
//	"global.openai.gpt-6-luna"      → "gpt-6-luna"
//	"us.openai.gpt-5.6-sol"         → "gpt-5.6-sol"
//	"openai.gpt-oss-120b-1:0"       → "gpt-oss-120b"
//	"gpt-5_chat"                    → "gpt-5"
//	"gpt-5-chat"                    → "gpt-5"
//	"provider/o3-mini"              → "o3-mini"
//	"gpt-4o"                        → "gpt-4o"
func extractBaseModelName(modelID string) string {
	return NormalizeModelName(modelID)
}

// matchModelFamily checks if modelID belongs to a given model family.
// Strips provider prefixes and suffixes before matching.
// Matches: exact name ("o1"), or name followed by "-" or "." ("o1-mini", "gpt-5.1").
func matchModelFamily(modelID, family string) bool {
	base := extractBaseModelName(modelID)
	if base == family {
		return true
	}
	return strings.HasPrefix(base, family+"-") || strings.HasPrefix(base, family+".")
}

// IsReasoningModel reports whether modelID belongs to one of reasoningModelFamilies.
func IsReasoningModel(modelID string) bool {
	for _, family := range reasoningModelFamilies {
		if matchModelFamily(modelID, family) {
			return true
		}
	}
	return false
}

// SupportsReasoningEffortNone reports whether effort "none" turns reasoning off
// for modelID (GPT-5.1+, GPT-6, Qwen4 Max/35B-A3B) rather than being a value to
// drop. The GPT codex, pro, chat and astra variants reject it.
func SupportsReasoningEffortNone(modelID string) bool {
	if matchModelFamily(modelID, "qwen4-35b-a3b") || matchModelFamily(modelID, "qwen4-max") {
		return true
	}
	// DeepSeek's flash model takes reasoning_effort "none" (Responses:
	// reasoning.effort) to turn thinking off: a plain web search instead of
	// deep thinking search. Other DeepSeek models (chat, reasoner) do not
	// document it, so they keep the previous value.
	if IsDeepSeekFlashModelID(modelID) {
		return true
	}
	lower := strings.ToLower(modelID)
	for _, variant := range []string{"codex", "-pro", "chat", "astra"} {
		if strings.Contains(lower, variant) {
			return false
		}
	}
	if matchModelFamily(modelID, "gpt-6") {
		return true
	}
	minor, ok := gpt5MinorVersion(modelID)
	return ok && minor >= 1
}

// nonReasoningModelFamilies do not reason, and their own API answers 400 to any
// reasoning_effort, "none" included.
var nonReasoningModelFamilies = []string{"gpt-4o", "gpt-4.1", "codestral", "voxtral", "mistral-large-2512"}

// RejectsReasoningEffort reports whether modelID belongs to one of
// nonReasoningModelFamilies or to Ministral, except its reasoning variants.
func RejectsReasoningEffort(modelID string) bool {
	if matchModelFamily(modelID, "ministral") {
		return !strings.Contains(extractBaseModelName(modelID), "reasoning")
	}
	for _, family := range nonReasoningModelFamilies {
		if matchModelFamily(modelID, family) {
			return true
		}
	}
	return false
}

// gpt5MinorVersion returns N for a GPT-5.N model ID ("gpt-5.4-mini" → 4).
func gpt5MinorVersion(modelID string) (int, bool) {
	rest, ok := strings.CutPrefix(extractBaseModelName(modelID), "gpt-5.")
	if !ok {
		return 0, false
	}
	end := 0
	for end < len(rest) && rest[end] >= '0' && rest[end] <= '9' {
		end++
	}
	minor, err := strconv.Atoi(rest[:end])
	return minor, err == nil
}

// defaultsToEffortNone reports whether modelID runs with reasoning off when the request
// sets no effort: GPT-5.1 to 5.4 default to "none", later models to "medium" or above.
func defaultsToEffortNone(modelID string) bool {
	minor, ok := gpt5MinorVersion(modelID)
	return ok && minor >= 1 && minor <= 4
}

// reasoningOff reports whether a request to a reasoning model runs with reasoning off,
// the only state in which the model accepts sampling params. effort is the request's
// reasoning effort as decoded from JSON, nil when absent; without one the model's
// default effort decides.
func reasoningOff(modelID string, effort any) bool {
	if !SupportsReasoningEffortNone(modelID) {
		return false
	}
	switch v := effort.(type) {
	case nil:
		return defaultsToEffortNone(modelID)
	case string:
		if v == "" {
			return defaultsToEffortNone(modelID)
		}
		return v == "none"
	}
	return false
}

// chatReasoningEffort returns the effort a Chat Completions body carries: the
// top-level reasoning_effort, else the nested reasoning.effort (the same fields
// mapReasoningEffortFields rewrites). nil when neither is set.
func chatReasoningEffort(data map[string]json.RawMessage) any {
	var effort any
	if raw, ok := data["reasoning_effort"]; ok {
		_ = json.Unmarshal(raw, &effort)
	}
	if effort != nil {
		return effort
	}
	var reasoning struct {
		Effort any `json:"effort"`
	}
	if raw, ok := data["reasoning"]; ok {
		_ = json.Unmarshal(raw, &reasoning)
	}
	return reasoning.Effort
}

// replaceBodyParamFields applies the reasoning model rules to a Chat Completions
// request's top-level members: it renames max_tokens to max_completion_tokens, drops
// chatLogprobsParams, and drops samplingParams unless the request runs with reasoning
// off. Requests for other models are left as they are.
func replaceBodyParamFields(modelID string, data map[string]json.RawMessage) {
	if !IsReasoningModel(modelID) {
		return
	}
	mapping := ModelParamsMapping{
		KeysToReplace: map[string]string{"max_tokens": "max_completion_tokens"},
		KeysToRemove:  chatLogprobsParams,
	}
	if !reasoningOff(modelID, chatReasoningEffort(data)) {
		mapping.KeysToRemove = slices.Concat(chatLogprobsParams, samplingParams)
	}
	applyMapping(data, mapping)
}

// NormalizeDeveloperRole downgrades a "developer"-role Chat Completions message
// to "system" — the same rename the Responses→Chat converter already applies
// (see converter/responses.convertMessage), but for requests that arrive
// already Chat-Completions-shaped and never go through that converter (a
// client calling /v1/chat/completions directly, or one of the OpenAI SDKs
// that emits "developer" for reasoning models). "developer" is OpenAI's own
// rename of "system"; most Chat Completions providers reached through this
// generic path (DeepSeek and other OpenAI-compatible backends) only
// recognize the classic role set and reject "developer" outright. Returns
// body unchanged if there's no "messages" array or nothing to rename.
func NormalizeDeveloperRole(body *reqbody.Body) *reqbody.Body {
	if !body.Contains("developer") {
		return body
	}
	return body.EditItems("messages", func(item jsonscan.Item) []byte {
		if role, _ := jsonscan.String(item.Role()); role != "developer" {
			return item.Raw
		}
		message, _ := jsonscan.ScanTop(item.Raw)
		return message.Rewrite(jsonscan.Edit{Name: "role", Raw: []byte(`"system"`)})
	})
}

// DeepSeekNativeWebSearchTool and DeepSeekNativeReadURLTool are the type names
// of DeepSeek's own server tools (api-docs.deepseek.com/guides/web_tools):
// executed inside the DeepSeek service, billed as tokens only.
const (
	DeepSeekNativeWebSearchTool = "deepseek_web_search"
	DeepSeekNativeReadURLTool   = "deepseek_read_url"
)

// IsDeepSeekNativeTool reports whether a tool type is one of DeepSeek's
// native server tools.
func IsDeepSeekNativeTool(toolType string) bool {
	return toolType == DeepSeekNativeWebSearchTool || toolType == DeepSeekNativeReadURLTool
}

// IsDeepSeekFlashModelID reports whether a model id names DeepSeek's flash
// model (deepseek-flash, deepseek-flash-1214, deepseek/deepseek-v4.1-flash-1214):
// the only family whose own web tools and reasoning_effort "none" the router
// relies on.
func IsDeepSeekFlashModelID(modelID string) bool {
	base := strings.ToLower(extractBaseModelName(modelID))
	return strings.HasPrefix(base, "deepseek") && strings.Contains(base, "flash")
}

// HasDeepSeekNativeTool reports whether a Chat Completions request body
// declares one of DeepSeek's native server tools.
func HasDeepSeekNativeTool(body *reqbody.Body) bool {
	if !body.Contains(DeepSeekNativeWebSearchTool) && !body.Contains(DeepSeekNativeReadURLTool) {
		return false
	}
	return hasDeepSeekNativeToolField(body.Raw("tools"))
}

// hasDeepSeekNativeToolField inspects a decoded tools field.
func hasDeepSeekNativeToolField(raw json.RawMessage) bool {
	var tools []struct {
		Type string `json:"type"`
	}
	if json.Unmarshal(raw, &tools) != nil {
		return false
	}
	for _, tool := range tools {
		if IsDeepSeekNativeTool(tool.Type) {
			return true
		}
	}
	return false
}

// convertWebSearchToolsFields normalises non-function tools in the top-level
// members of an OpenAI Chat Completions request.
//
//   - For OpenAI search-preview models, web_search / web_search_preview are
//     converted to the legacy top-level web_search_options parameter
//     (supported options copied from the built-in tool).
//   - For every other model, web_search / web_search_preview tools and any
//     tool_choice referencing them are passed through unchanged. The router
//     must not silently remove a requested capability; the selected upstream
//     owns validation of its Chat Completions tool contract.
//   - All other non-function tools (computer_use, google_search_retrieval,
//     code_execution, etc.) are dropped for every vendor; they have no
//     Chat Completions equivalent and would cause a 400 upstream.
//   - If a non-function tool_choice remains after tools are filtered, it is
//     also removed so the provider defaults to "auto" (unless it references
//     a preserved web_search tool, see above).
//
// With allowDeepSeekNative, on a credential that can run them (deepseek_tools +
// a DeepSeek model), deepseek_web_search and deepseek_read_url are passed
// through instead of being dropped, and the built-in web_search /
// web_search_preview / web_fetch tools and web_search_options go away (DeepSeek
// rejects them together with the native tools).
//
// It reports whether it changed the members; when it does not, they are left
// exactly as they were.
func convertWebSearchToolsFields(fields map[string]json.RawMessage, allowDeepSeekNative bool) bool {
	// The four fields the rules read, decoded as a whole-body decode would
	// have decoded them.
	data := make(map[string]any, 4)
	for _, key := range [...]string{"model", "tools", "tool_choice", "web_search_options"} {
		raw, present := fields[key]
		if !present {
			continue
		}
		var value any
		if err := json.Unmarshal(raw, &value); err != nil {
			return false
		}
		data[key] = value
	}
	if !convertWebSearchToolsIn(data, allowDeepSeekNative) {
		return false
	}
	// tools and web_search_options are rebuilt by the rules and written back
	// in their new form; tool_choice is only ever removed.
	encoded := make(map[string]json.RawMessage, 2)
	for _, key := range [...]string{"tools", "web_search_options"} {
		if value, present := data[key]; present {
			raw, err := json.Marshal(value)
			if err != nil {
				return false
			}
			encoded[key] = raw
		}
	}
	for _, key := range [...]string{"tools", "web_search_options"} {
		if raw, present := encoded[key]; present {
			fields[key] = raw
		} else {
			delete(fields, key)
		}
	}
	if _, kept := data["tool_choice"]; !kept {
		delete(fields, "tool_choice")
	}
	return true
}

// convertWebSearchToolsIn applies the rules of convertWebSearchToolsFields to
// the decoded fields they read and reports whether they changed anything.
func convertWebSearchToolsIn(data map[string]any, allowDeepSeekNative bool) bool {
	modelID, _ := data["model"].(string)
	preserveWebSearch := !isOpenAIModel(modelID) || !isWebSearchModel(modelID)

	toolsRaw, ok := data["tools"]
	if !ok {
		// No tools array; still clean up a stray non-function tool_choice.
		return dropNonFunctionToolChoice(data, preserveWebSearch)
	}
	toolsArr, ok := toolsRaw.([]any)
	if !ok {
		return false
	}

	nativePresent := false
	if allowDeepSeekNative {
		for _, t := range toolsArr {
			if toolMap, ok := t.(map[string]any); ok {
				if toolType, _ := toolMap["type"].(string); IsDeepSeekNativeTool(toolType) {
					nativePresent = true
					break
				}
			}
		}
	}

	var retainedTools []any
	var webSearchOptions map[string]any
	hasWebSearch := false
	nonFunctionDropped := false

	for _, t := range toolsArr {
		toolMap, ok := t.(map[string]any)
		if !ok {
			retainedTools = append(retainedTools, t)
			continue
		}
		toolType, _ := toolMap["type"].(string)
		switch toolType {
		case DeepSeekNativeWebSearchTool, DeepSeekNativeReadURLTool:
			if allowDeepSeekNative {
				// DeepSeek runs these inside the request; pass them through.
				retainedTools = append(retainedTools, t)
				continue
			}
			nonFunctionDropped = true
		case "web_search", "web_search_preview":
			if nativePresent {
				// DeepSeek rejects the built-in web search together with its
				// native tools.
				nonFunctionDropped = true
				continue
			}
			if preserveWebSearch {
				// Non-legacy model: leave the built-in tool as-is and let the
				// selected upstream validate its own tool contract.
				retainedTools = append(retainedTools, t)
				continue
			}
			hasWebSearch = true
			nonFunctionDropped = true
			if webSearchOptions == nil {
				webSearchOptions = make(map[string]any)
			}
			for _, key := range []string{"search_context_size", "user_location"} {
				if value, exists := toolMap[key]; exists {
					if _, alreadySet := webSearchOptions[key]; !alreadySet {
						webSearchOptions[key] = value
					}
				}
			}
		case "function":
			retainedTools = append(retainedTools, t)
		default:
			// computer_use, text_editor, bash, google_search_retrieval,
			// code_execution, etc. — not supported by OpenAI Chat Completions.
			nonFunctionDropped = true
		}
	}

	if !hasWebSearch && !nonFunctionDropped {
		// Nothing in the tools changed -- but a native-tool request still
		// needs two cleanups before it can reach DeepSeek: the built-in
		// web_search_options goes, and a tool_choice naming a native tool
		// (or another non-function) is dropped (DeepSeek answers 400 for
		// tool_choice: `deepseek_web_search` cannot be forced).
		changed := false
		if nativePresent {
			if _, exists := data["web_search_options"]; exists {
				delete(data, "web_search_options")
				changed = true
			}
			if dropNonFunctionToolChoice(data, false) {
				changed = true
			}
		}
		return changed
	}

	if nativePresent {
		// The native tools are free inside DeepSeek: drop the adapter's
		// built-in tool options so the request has one tool contract.
		delete(data, "web_search_options")
	} else if hasWebSearch && isWebSearchModel(modelID) {
		if existing, ok := data["web_search_options"].(map[string]any); ok {
			for key, value := range webSearchOptions {
				if _, exists := existing[key]; !exists {
					existing[key] = value
				}
			}
		} else if _, exists := data["web_search_options"]; !exists {
			data["web_search_options"] = webSearchOptions
		}
	}

	if len(retainedTools) > 0 {
		data["tools"] = retainedTools
	} else {
		delete(data, "tools")
		delete(data, "tool_choice")
	}

	// If tool_choice still references a non-function built-in, remove it.
	// With the native tools present, a web_search tool_choice would name a
	// tool this request no longer carries, so it goes too.
	dropNonFunctionToolChoice(data, preserveWebSearch && !nativePresent)
	return true
}

func isWebSearchModel(modelID string) bool {
	return strings.Contains(strings.ToLower(modelID), "search-preview")
}

// isOpenAIModel reports whether modelID belongs to a real OpenAI model
// family (gpt-*, chatgpt-*, o1/o3/o4). OpenAI-specific request quirks (the
// web_search "-search-preview" naming convention, web_search_options
// rewrite) only apply to these — every other model reaching this converter
// is an OpenAI-compatible but otherwise unrelated vendor (xAI/Grok, etc.)
// plugged into the same provider slot.
func isOpenAIModel(modelID string) bool {
	base := extractBaseModelName(modelID)
	// "gpt-oss" is OpenAI's open-weight model family, commonly served by
	// non-OpenAI inference providers (Groq, Together, etc.) through this same
	// OpenAI-compatible converter slot — it must not be treated as a real
	// OpenAI-hosted model just because its name starts with "gpt".
	if strings.HasPrefix(base, "gpt-oss") {
		return false
	}
	if strings.HasPrefix(base, "gpt") || strings.HasPrefix(base, "chatgpt") {
		return true
	}
	for _, family := range []string{"o1", "o3", "o4"} {
		if matchModelFamily(modelID, family) {
			return true
		}
	}
	return false
}

// dropNonFunctionToolChoice removes tool_choice from data if it is a
// map-style object whose type is not "function". When preserveWebSearch is
// true, a tool_choice referencing web_search/web_search_preview is left in
// place instead. Returns true if removed.
func dropNonFunctionToolChoice(data map[string]any, preserveWebSearch bool) bool {
	tc, ok := data["tool_choice"].(map[string]any)
	if !ok {
		return false
	}
	tcType, _ := tc["type"].(string)
	if tcType == "function" {
		return false
	}
	if preserveWebSearch && (tcType == "web_search" || tcType == "web_search_preview") {
		return false
	}
	delete(data, "tool_choice")
	return true
}

// IsGptImage1Model reports whether the given model ID belongs to the gpt-image-1 family.
// This family does not support the response_format parameter in /v1/images/generations.
func IsGptImage1Model(modelID string) bool {
	return matchModelFamily(modelID, "gpt-image-1")
}

// cacheSaltFields are the LiteLLM/router-only fields a client may send.
//
// Neither is part of OpenAI's own Chat Completions API, and strict
// OpenAI-wire-protocol servers reject them with a 400 -- cache_salt as
// "Unknown parameter: 'cache_salt'." (confirmed directly against
// api.openai.com), litellm_provider as "Unrecognized request argument
// supplied: litellm_provider" (seen on a strict OpenAI-compatible Azure
// deployment). cache_salt is a LiteLLM convention for partitioning prompt
// caching; litellm_provider is LiteLLM's own pricing/provider tag (it drives
// THIS router's price lookup, never the upstream). Both are router metadata,
// not something the model reads, so relaying them only risks a 400. Only
// self-hosted vLLM is confirmed to actually support cache_salt, for its own
// prefix-cache partitioning (see ProviderConverter.shouldStripCacheSalt).
var cacheSaltFields = []string{"cache_salt", "litellm_provider"}

var streamOptionsIncludeUsageOnly = json.RawMessage(`{"include_usage":true}`)

// rebuildStreamOptionsFields replaces the stream_options object
// with exactly {"include_usage": true} when present, discarding any other
// keys. The ingress sanitizer guarantees stream_options exists with
// include_usage=true for every streaming Chat Completions request but
// otherwise preserves whatever the client sent (e.g. vLLM's
// continuous_usage_stats extension) -- that's fine for a genuine self-hosted
// vLLM destination, which understands the key, but api.openai.com and other
// strict OpenAI-compatible servers reject an unrecognized key outright with
// a 400 ("stream_options: Extra inputs are not permitted").
func rebuildStreamOptionsFields(fields map[string]json.RawMessage) {
	if _, exists := fields["stream_options"]; exists {
		fields["stream_options"] = streamOptionsIncludeUsageOnly
	}
}

// IsOpenRouterHost reports whether baseURL points at OpenRouter's own API
// (openrouter.ai or a subdomain), as opposed to a third-party server that
// merely speaks the OpenAI-compatible wire protocol (a remote AIR gateway,
// Requesty, self-hosted vLLM) -- credentials of type "openai" cover all of
// these here, since AIR's provider Type field only records the wire
// protocol, not who actually operates the endpoint.
func IsOpenRouterHost(baseURL string) bool {
	host, _, ok := parseBaseURL(baseURL)
	return ok && (host == "openrouter.ai" || strings.HasSuffix(host, ".openrouter.ai"))
}

// IsMistralOpenAIEndpoint reports whether baseURL points at Mistral's
// OpenAI-compatible endpoint, https://api.mistral.ai/openai, with or without
// /v1. It validates the assistant messages of the history strictly (see
// ReasoningToReasoningContent). Mistral's native endpoint, without /openai,
// speaks its own format and is not matched.
func IsMistralOpenAIEndpoint(baseURL string) bool {
	host, path, ok := parseBaseURL(baseURL)
	path = strings.TrimSuffix(path, "/")
	return ok && host == "api.mistral.ai" && (path == "/openai" || path == "/openai/v1")
}

// IsZAIOpenAIEndpoint reports whether baseURL points at Z.AI's (Zhipu GLM)
// OpenAI-compatible endpoint, https://api.z.ai/api/paas/v4. Z.AI reads the
// reasoning of the previous assistant turns from reasoning_content only: a
// thinking_blocks field is ignored and the reasoning is not counted in the
// input (see ReasoningToReasoningContentKeepBlocks).
func IsZAIOpenAIEndpoint(baseURL string) bool {
	host, _, ok := parseBaseURL(baseURL)
	return ok && host == "api.z.ai"
}

// IsZAICodingEndpoint reports whether baseURL points at Z.AI's Coding Plan
// endpoint, https://api.z.ai/api/coding/paas/v4. It serves the same models as
// the standard API endpoint but keeps the history's reasoning by default on
// older models too (see ZAIPreservesHistoryReasoning).
func IsZAICodingEndpoint(baseURL string) bool {
	host, path, ok := parseBaseURL(baseURL)
	return ok && host == "api.z.ai" && strings.HasPrefix(strings.TrimSuffix(path, "/")+"/", "/api/coding/")
}

// azureOpenAIHostSuffixes are the host names an Azure resource serves OpenAI
// models on.
var azureOpenAIHostSuffixes = []string{".openai.azure.com", ".cognitiveservices.azure.com", ".services.ai.azure.com"}

// RejectsContextManagement reports whether the Chat Completions endpoint at
// baseURL answers 400 to a context_management field, whatever its value:
// OpenAI, regional hosts included, Azure OpenAI ("Unknown parameter:
// 'context_management'") and Mistral ("Extra inputs are not permitted"). Other
// servers ignore the field or, like LiteLLM in front of a Claude model, act on
// it.
func RejectsContextManagement(baseURL string) bool {
	host, _, ok := parseBaseURL(baseURL)
	if !ok {
		return false
	}
	return host == "api.openai.com" || strings.HasSuffix(host, ".api.openai.com") ||
		slices.ContainsFunc(azureOpenAIHostSuffixes, func(suffix string) bool { return strings.HasSuffix(host, suffix) }) ||
		IsMistralOpenAIEndpoint(baseURL)
}

var zaiGLMVersionPattern = regexp.MustCompile(`^glm-(\d+)(?:\.(\d+))?`)

// ZAIPreservesHistoryReasoning reports whether the request the router is about
// to send to a Z.AI endpoint at baseURL keeps the reasoning_content of the
// earlier assistant turns in the model's context. Z.AI enables that
// ("preserved thinking") by default from GLM-5.4 on, on every endpoint;
// earlier models enable it only on the Coding Plan endpoint, and on the
// standard API it is off unless the request asks for it with
// thinking.clear_thinking: false. A model above GLM-5.4 in the same numbering
// (GLM-6.x, GLM-10.x) is newer, so it is read as preserving too.
//
// The prompt estimate uses this to decide whether the reasoning it moved into
// reasoning_content is billed input: Z.AI drops it for a request that does not
// preserve it, and reserving for it would reject a request that fits the
// budget. The request itself always carries the reasoning (see
// ReasoningToReasoningContentKeepBlocks) -- only the count is narrowed here.
//
// A body that states thinking.clear_thinking decides for itself: false keeps
// the history whatever the model and endpoint, true asks Z.AI to clear it even
// where it would keep it by default. Without that field, an unparsed or absent
// thinking object and a model the pattern does not match both leave the
// defaults above.
func ZAIPreservesHistoryReasoning(baseURL, model string, body *reqbody.Body) bool {
	if clearThinking, present := zaiClearThinking(body); present {
		return !clearThinking
	}
	if major, minor, ok := zaiGLMVersion(model); ok && (major > 5 || major == 5 && minor >= 4) {
		return true
	}
	return IsZAICodingEndpoint(baseURL)
}

// zaiClearThinking reads thinking.clear_thinking out of the body. present is
// false when the body has no boolean clear_thinking (no thinking object, no
// such field, or a non-boolean value).
func zaiClearThinking(body *reqbody.Body) (value, present bool) {
	var thinking struct {
		ClearThinking *bool `json:"clear_thinking"`
	}
	if json.Unmarshal(body.Raw("thinking"), &thinking) != nil || thinking.ClearThinking == nil {
		return false, false
	}
	return *thinking.ClearThinking, true
}

// zaiGLMVersion reads the generation number out of a Z.AI model id: "glm-5.4",
// "GLM-5", a vendor prefix ("z-ai/glm-5.4") and a suffix ("glm-5.4-air") all
// read alike. A model without a generation returns ok=false.
func zaiGLMVersion(model string) (major, minor int, ok bool) {
	lower := strings.ToLower(strings.TrimSpace(model))
	if slash := strings.LastIndexByte(lower, '/'); slash >= 0 {
		lower = lower[slash+1:]
	}
	match := zaiGLMVersionPattern.FindStringSubmatch(lower)
	if match == nil {
		return 0, 0, false
	}
	major, err := strconv.Atoi(match[1])
	if err != nil {
		return 0, 0, false
	}
	if match[2] != "" {
		minor, _ = strconv.Atoi(match[2])
	}
	return major, minor, true
}

// parseBaseURL returns the lowercased host and the path of a credential's
// base_url; one written without a scheme is read as https.
func parseBaseURL(baseURL string) (host, path string, ok bool) {
	trimmed := strings.TrimSpace(baseURL)
	if trimmed == "" {
		return "", "", false
	}
	u, err := url.Parse(trimmed)
	if err != nil || u.Hostname() == "" {
		u, err = url.Parse("https://" + trimmed)
		if err != nil {
			return "", "", false
		}
	}
	return strings.TrimSuffix(strings.ToLower(u.Hostname()), "."), u.Path, true
}

// ReasoningToReasoningContent moves the reasoning of every assistant message
// into reasoning_content and drops thinking_blocks and reasoning. Mistral
// rejects both fields on a message ("Extra inputs are not permitted"; for
// reasoning: "use reasoning_content"), yet the Messages conversion puts an
// Anthropic client's earlier thinking into thinking_blocks. Mistral asks for
// that reasoning to be replayed, not dropped, and its OpenAI-compatible
// endpoint reads it from reasoning_content. A message that already has
// reasoning_content keeps it. A message left with no content, tool call,
// refusal or reasoning (its thinking was redacted or empty) is dropped:
// Mistral rejects such an assistant message. Other fields and messages are left as they are.
//
// Only a message that names one of the two fields is decoded, and only a changed
// message is re-encoded.
func ReasoningToReasoningContent(body *reqbody.Body) *reqbody.Body {
	return rewriteReasoningContent(body, true)
}

// ReasoningToReasoningContentKeepBlocks adds reasoning_content to every
// assistant message that carries thinking_blocks (or reasoning) and keeps
// those fields as they are. Z.AI ignores thinking_blocks (a Messages client's
// history reasoning is not counted in the input without reasoning_content),
// while a later round trip to Claude still needs the blocks whole. A message
// that already has reasoning_content keeps it, and nothing is dropped.
func ReasoningToReasoningContentKeepBlocks(body *reqbody.Body) *reqbody.Body {
	return rewriteReasoningContent(body, false)
}

// DropReasoningContent removes reasoning_content from every assistant message.
// It is how the prompt estimate stops counting history reasoning a Z.AI
// request does not preserve (see ZAIPreservesHistoryReasoning); the request
// itself keeps the field.
func DropReasoningContent(body *reqbody.Body) *reqbody.Body {
	if !body.Contains("reasoning_content") {
		return body
	}
	return body.EditItems("messages", func(item jsonscan.Item) []byte {
		if role, _ := jsonscan.String(item.Role()); role != "assistant" || !bytes.Contains(item.Raw, []byte("reasoning_content")) {
			return item.Raw
		}
		message, _ := jsonscan.ScanTop(item.Raw)
		if !message.Has("reasoning_content") {
			return item.Raw
		}
		return message.Rewrite(jsonscan.Edit{Name: "reasoning_content"})
	})
}

var (
	thinkingBlocksKey = []byte(`"thinking_blocks"`)
	reasoningKey      = []byte(`"reasoning"`)
)

func rewriteReasoningContent(body *reqbody.Body, dropBlocks bool) *reqbody.Body {
	if !body.Contains(string(thinkingBlocksKey)) && !body.Contains(string(reasoningKey)) {
		return body
	}
	return body.EditItems("messages", func(item jsonscan.Item) []byte {
		if role, _ := jsonscan.String(item.Role()); role != "assistant" {
			return item.Raw
		}
		if !bytes.Contains(item.Raw, thinkingBlocksKey) && !bytes.Contains(item.Raw, reasoningKey) {
			return item.Raw
		}
		message, _ := jsonscan.ParseObject(item.Raw)
		if !moveReasoningToReasoningContent(message.Fields, dropBlocks) {
			return item.Raw
		}
		if dropBlocks && isEmptyAssistantMessage(message.Fields) {
			return nil
		}
		return message.Encode()
	})
}

// moveReasoningToReasoningContent applies the move to one message and reports
// whether it changed it: an assistant message with thinking_blocks or
// reasoning. dropBlocks drops those fields once their text is in
// reasoning_content; otherwise they stay.
func moveReasoningToReasoningContent(message map[string]json.RawMessage, dropBlocks bool) bool {
	var role string
	_ = json.Unmarshal(message["role"], &role)
	_, hasBlocks := message["thinking_blocks"]
	_, hasReasoning := message["reasoning"]
	if role != "assistant" || !hasBlocks && !hasReasoning {
		return false
	}
	var current string
	_ = json.Unmarshal(message["reasoning_content"], &current)
	changed := false
	if current == "" {
		if text := thinkingBlocksText(message["thinking_blocks"]); text != "" {
			current = text
		} else {
			_ = json.Unmarshal(message["reasoning"], &current)
		}
		if current != "" {
			message["reasoning_content"], _ = json.Marshal(current)
			changed = true
		}
	}
	if !dropBlocks {
		return changed
	}
	delete(message, "thinking_blocks")
	delete(message, "reasoning")
	return true
}

// thinkingBlocksText joins the text of a thinking_blocks field with a blank
// line, as the Responses conversion joins separate reasoning items: the
// thinking of an Anthropic entry and the summary of a responses_reasoning
// entry (the Responses conversion's own). A redacted_thinking entry and an
// encrypted reasoning carry no text, and an entry of another shape is skipped.
func thinkingBlocksText(raw json.RawMessage) string {
	var entries []json.RawMessage
	if err := json.Unmarshal(raw, &entries); err != nil {
		return ""
	}
	var texts []string
	for _, entry := range entries {
		var block struct {
			Type     string `json:"type"`
			Thinking string `json:"thinking"`
			Summary  []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"summary"`
		}
		if json.Unmarshal(entry, &block) != nil {
			continue
		}
		switch block.Type {
		case "thinking":
			if block.Thinking != "" {
				texts = append(texts, block.Thinking)
			}
		case "responses_reasoning":
			for _, part := range block.Summary {
				if part.Type == "summary_text" && part.Text != "" {
					texts = append(texts, part.Text)
				}
			}
		}
	}
	return strings.Join(texts, "\n\n")
}

// isEmptyAssistantMessage reports whether message has no content, tool call,
// refusal or reasoning left.
func isEmptyAssistantMessage(message map[string]json.RawMessage) bool {
	for _, field := range []string{"content", "tool_calls", "function_call", "refusal", "reasoning_content"} {
		var value any
		if json.Unmarshal(message[field], &value) != nil {
			continue // absent
		}
		switch v := value.(type) {
		case nil:
		case string:
			if v != "" {
				return false
			}
		case []any:
			if len(v) > 0 {
				return false
			}
		default:
			return false
		}
	}
	return true
}

var cacheControlKey = []byte(`"cache_control"`)

// StripCacheControl removes Anthropic's cache_control markers from a Chat
// Completions body: on the request, a message, a content part, a tool call, a
// tool and the function of either. Mistral rejects the field in each of these
// places ("Extra inputs are not permitted"), a null one included, and caches a
// repeated prefix without it. Nothing deeper is touched: a tool's parameters
// may name a property cache_control, and a tool call's arguments are the
// model's own text.
func StripCacheControl(body *reqbody.Body) *reqbody.Body {
	if !body.Contains(`"cache_control"`) {
		return body
	}
	obj := body.Object()
	if obj == nil {
		return body
	}
	fromFunction := func(tool map[string]json.RawMessage) {
		if function, ok := withoutCacheControl(tool["function"], nil); ok {
			tool["function"] = function
		}
	}
	delete(obj.Fields, "cache_control")
	stripCacheControlItems(obj.Fields, "messages", func(message map[string]json.RawMessage) {
		stripCacheControlItems(message, "content", nil)
		stripCacheControlItems(message, "tool_calls", fromFunction)
	})
	stripCacheControlItems(obj.Fields, "tools", fromFunction)
	return body.Encode(obj)
}

// withoutCacheControl removes cache_control from one raw object, lets nested
// clean the members that may hold it too, and reports whether anything changed.
func withoutCacheControl(raw []byte, nested func(fields map[string]json.RawMessage)) ([]byte, bool) {
	if !bytes.Contains(raw, cacheControlKey) {
		return raw, false
	}
	obj, ok := jsonscan.ParseObject(raw)
	if !ok {
		return raw, false
	}
	delete(obj.Fields, "cache_control")
	if nested != nil {
		nested(obj.Fields)
	}
	if !obj.Changed() {
		return raw, false
	}
	return obj.Encode(), true
}

// stripCacheControlItems applies withoutCacheControl to each object of the
// array fields[name].
func stripCacheControlItems(fields map[string]json.RawMessage, name string, nested func(map[string]json.RawMessage)) {
	items, ok := jsonscan.ScanArray(fields[name])
	if !ok {
		return // absent or not an array
	}
	changed := false
	for i, item := range items {
		if stripped, ok := withoutCacheControl(item, nested); ok {
			items[i], changed = stripped, true
		}
	}
	if changed {
		fields[name] = jsonscan.JoinArray(items)
	}
}

// openRouterOnlyFields are genuine OpenRouter-only request parameters --
// `plugins` enables OpenRouter's paid web-search plugin, `provider` picks or
// orders which upstream vendor OpenRouter routes the request to -- that no
// other OpenAI-wire-protocol server is confirmed to understand. A strict
// server rejects an unrecognized field outright with a 400; a lenient one
// just ignores it, which for `plugins` is worse than an error: the client
// asked (and may be billed) for a feature that silently never ran.
var openRouterOnlyFields = []string{"plugins", "provider"}

// vllmOnlySamplingParams are vLLM/HF-generate sampling extensions, not part of
// OpenAI's own Chat Completions API -- AIR itself supports configuring them as
// per-model defaults for vLLM deployments (see litellmdb
// ChatTemplateKwargs/RepetitionPenalty), but every other OpenAI-wire-protocol
// destination is confirmed to reject all three outright with a 400 ("Unknown
// parameter: '<field>'.", confirmed directly against api.openai.com), same as
// cache_salt/stream_options/plugins.
var vllmOnlySamplingParams = []string{"chat_template_kwargs", "repetition_penalty", "length_penalty"}

// replaceResponsesBodyParamFields applies the reasoning model rules to a Responses
// API request's top-level members: unless the request runs with reasoning off it drops
// responsesSamplingParams and the logprobs include value. Requests for other models are
// left as they are.
func replaceResponsesBodyParamFields(modelID string, data map[string]json.RawMessage) {
	if !IsReasoningModel(modelID) {
		return
	}
	var reasoning struct {
		Effort any `json:"effort"`
	}
	if raw, ok := data["reasoning"]; ok {
		_ = json.Unmarshal(raw, &reasoning) // a non-object reasoning leaves the effort unset
	}
	if reasoningOff(modelID, reasoning.Effort) {
		return
	}
	// The include list is worked out before anything is removed, so the
	// members are changed together or not at all.
	var include []string
	var newInclude json.RawMessage
	dropInclude := false
	if json.Unmarshal(data["include"], &include) == nil {
		filtered := make([]string, 0, len(include))
		for _, item := range include {
			if item != responsesLogprobsInclude {
				filtered = append(filtered, item)
			}
		}
		if len(filtered) != len(include) {
			if len(filtered) == 0 {
				dropInclude = true
			} else {
				encoded, err := json.Marshal(filtered)
				if err != nil {
					return
				}
				newInclude = encoded
			}
		}
	}
	for _, key := range responsesSamplingParams {
		delete(data, key)
	}
	switch {
	case dropInclude:
		delete(data, "include")
	case newInclude != nil:
		data["include"] = newInclude
	}
}
