package openai

import (
	"encoding/json"
)

// Previous, whole-body implementations of the rules: the reference in tests.

// normalizeDeveloperRoleDecode applies the same rename by decoding the whole
// body and encoding it again.
func normalizeDeveloperRoleDecode(body []byte) []byte {
	var data map[string]any
	if err := json.Unmarshal(body, &data); err != nil {
		return body
	}

	messagesRaw, ok := data["messages"]
	if !ok {
		return body
	}
	messages, ok := messagesRaw.([]any)
	if !ok {
		return body
	}

	changed := false
	for _, m := range messages {
		msg, ok := m.(map[string]any)
		if !ok {
			continue
		}
		if role, ok := msg["role"].(string); ok && role == "developer" {
			msg["role"] = "system"
			changed = true
		}
	}
	if !changed {
		return body
	}

	result, err := json.Marshal(data)
	if err != nil {
		return body
	}
	return result
}

// convertWebSearchToolsDecode applies the same rules by decoding the whole
// body and encoding it again.
func convertWebSearchToolsDecode(body []byte) []byte {
	return convertWebSearchToolsDecodeForModel(body, false)
}

func convertWebSearchToolsDecodeForModel(body []byte, allowDeepSeekNative bool) []byte {
	var data map[string]any
	if err := json.Unmarshal(body, &data); err != nil {
		return body
	}
	if !convertWebSearchToolsInForModel(data, allowDeepSeekNative) {
		return body
	}
	result, err := json.Marshal(data)
	if err != nil {
		return body
	}
	return result
}

// convertWebSearchToolsIn applies ConvertWebSearchTools' rules to a decoded
// request (or to just the four fields the rules read) and reports whether
// they changed anything.
func convertWebSearchToolsInForModel(data map[string]any, allowDeepSeekNative bool) bool {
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
