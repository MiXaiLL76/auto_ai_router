package responses

import (
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
)

// The previous, whole-body implementation of PrepareCodexPassthrough: the reference in tests.

// prepareCodexPassthroughDecode applies the same rules by decoding the whole
// body and encoding it again.
func prepareCodexPassthroughDecode(body []byte, prevEntryHandled bool) []byte {
	var raw map[string]interface{}
	if err := json.Unmarshal(body, &raw); err != nil {
		return body
	}

	// 1 & 2. Strip proxy-internal and conditionally previous_response_id.
	delete(raw, "store")
	delete(raw, "metadata")
	delete(raw, "ttl")
	if prevEntryHandled {
		delete(raw, "previous_response_id")
	}

	// 3. Normalize input: single dict → one-element array.
	if inputVal, ok := raw["input"]; ok {
		if inputMap, ok := inputVal.(map[string]interface{}); ok {
			raw["input"] = []interface{}{inputMap}
		}
	}

	// 4. Normalize instructions: array → plain string (native API requires string).
	if instVal, ok := raw["instructions"]; ok {
		if instArr, ok := instVal.([]interface{}); ok {
			if text := ExtractInstructionsText(instArr); text != "" {
				raw["instructions"] = text
			} else {
				delete(raw, "instructions")
			}
		}
	}

	// 4.5. Drop reasoning.effort="none" for native passthrough: non-reasoning
	// models such as gpt-4o-mini reject reasoning.effort. Models that take "none"
	// keep it, as omitting effort there means the default effort.
	if reasoningVal, ok := raw["reasoning"]; ok {
		if reasoningMap, ok := reasoningVal.(map[string]interface{}); ok {
			model, _ := raw["model"].(string)
			if effort, ok := reasoningMap["effort"].(string); ok && effort == "none" && !openai.SupportsReasoningEffortNone(model) {
				delete(raw, "reasoning")
			}
		}
	}

	// 5. Normalize tools: nested Chat Completions function format → flat Responses API format.
	// Input:  {type:"function", function:{name:"...", description:"...", parameters:{...}}}
	// Output: {type:"function", name:"...", description:"...", parameters:{...}}
	// Empty tools array is removed — some providers reject tools:[].
	if toolsVal, ok := raw["tools"]; ok {
		if toolsArr, ok := toolsVal.([]interface{}); ok {
			if len(toolsArr) == 0 {
				delete(raw, "tools")
				additionalTools, _ := raw["additional_tools"].([]interface{})
				if len(additionalTools) == 0 {
					delete(raw, "tool_choice")
				}
			} else {
				normalized := make([]interface{}, len(toolsArr))
				for i, t := range toolsArr {
					toolMap, ok := t.(map[string]interface{})
					if !ok {
						normalized[i] = t
						continue
					}
					if toolMap["type"] == "function" {
						if funcDef, ok := toolMap["function"].(map[string]interface{}); ok {
							flat := make(map[string]interface{}, len(toolMap)+len(funcDef))
							for k, v := range toolMap {
								if k != "function" {
									flat[k] = v
								}
							}
							for k, v := range funcDef {
								flat[k] = v
							}
							normalized[i] = flat
							continue
						}
					}
					normalized[i] = t
				}
				raw["tools"] = normalized
			}
		}
	}

	// 6. Convert compaction items to user messages.
	// OpenAI's native Responses API does not support type:"compaction" items.
	// Convert them to standard user messages carrying the compacted context summary.
	if inputVal, ok := raw["input"]; ok {
		if inputArr, ok := inputVal.([]interface{}); ok {
			out := make([]interface{}, 0, len(inputArr))
			changed := false
			for _, item := range inputArr {
				itemMap, ok := item.(map[string]interface{})
				if !ok || itemMap["type"] != "compaction" {
					out = append(out, item)
					continue
				}
				changed = true
				ec, _ := itemMap["encrypted_content"].(string)
				if ec != "" {
					out = append(out, map[string]interface{}{
						"type": "message",
						"role": "user",
						"content": []interface{}{
							map[string]interface{}{
								"type": "input_text",
								"text": "[Conversation context summary]: " + ec,
							},
						},
					})
				}
				// Skip empty compaction items
			}
			if changed {
				raw["input"] = out
			}
		}
	}

	// 7. Normalize reasoning items so they satisfy OpenAI's native validation
	// ("Invalid 'summary': summary is required and must be a list for reasoning").
	// Some upstream client SDKs / synthetic replays echo reasoning items back using
	// a non-standard {"content": [{"type": "reasoning_text", "text": "..."}]} shape
	// instead of the documented {"summary": [{"type": "summary_text", "text": "..."}]}
	// shape. Passthrough forwards the body mostly as-is, so without this the
	// malformed item reaches the provider unmodified and the whole request is
	// rejected — recover a valid summary from "content" when possible.
	//
	// A "summary" key that is already a list — even an empty one — already
	// satisfies "must be a list" and is left untouched. Older stored history
	// and client input can carry encrypted reasoning without a summary. Use an
	// empty list when there is no text to recover. Drop items with neither a
	// usable summary nor encrypted_content.
	if inputVal, ok := raw["input"]; ok {
		if inputArr, ok := inputVal.([]interface{}); ok {
			out := make([]interface{}, 0, len(inputArr))
			changed := false
			for _, item := range inputArr {
				itemMap, ok := item.(map[string]interface{})
				if !ok || itemMap["type"] != "reasoning" {
					out = append(out, item)
					continue
				}
				if _, ok := itemMap["summary"].([]interface{}); ok {
					out = append(out, item)
					continue
				}
				var recovered []interface{}
				if content, ok := itemMap["content"].([]interface{}); ok {
					for _, c := range content {
						cm, ok := c.(map[string]interface{})
						if !ok {
							continue
						}
						if text, _ := cm["text"].(string); text != "" {
							recovered = append(recovered, map[string]interface{}{
								"type": "summary_text",
								"text": text,
							})
						}
					}
				}
				if len(recovered) > 0 {
					changed = true
					itemMap["summary"] = recovered
					delete(itemMap, "content")
					out = append(out, itemMap)
					continue
				}
				if ec, ok := itemMap["encrypted_content"].(string); ok && ec != "" {
					changed = true
					itemMap["summary"] = []interface{}{}
					out = append(out, item)
					continue
				}
				// Genuinely nothing useful — drop rather than forward broken.
				changed = true
			}
			if changed {
				raw["input"] = out
			}
		}
	}

	// 8. Normalize input_audio parts: older flat {data, format} → audio_url.
	normalizeCodexInputAudio(raw)

	result, err := json.Marshal(raw)
	if err != nil {
		return body
	}
	return result
}

// normalizeCodexInputAudio applies rule 8 by whole-body decode: message items'
// input_audio parts in the flat or nested form become the audio_url form, and
// standalone audio items become user messages.
func normalizeCodexInputAudio(raw map[string]interface{}) {
	inputArr, ok := raw["input"].([]interface{})
	if !ok {
		return
	}
	for i, item := range inputArr {
		itemMap, ok := item.(map[string]interface{})
		if !ok {
			continue
		}
		if itemMap["type"] == "input_audio" {
			if message, changed := codexAudioMessage(itemMap); changed {
				inputArr[i] = message
			}
			continue
		}
		content, ok := itemMap["content"].([]interface{})
		if !ok {
			continue
		}
		for _, part := range content {
			if partMap, ok := part.(map[string]interface{}); ok {
				normalizeAudioPartMap(partMap)
			}
		}
	}
}
