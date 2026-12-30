package anthropic

import (
	"encoding/json"
	"strings"

	converterutil "github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// SamplingRemoved reports whether the Claude model rejects the sampling parameters
// temperature / top_p / top_k. Anthropic removed these starting with Claude Opus 4.7 —
// setting any of them to a non-default value returns a 400 (see the Claude migration
// guide, "Remove sampling parameters"). Opus 4.6 / Sonnet 4.6 and earlier still accept
// them. We drop them for the affected models so an OpenAI-style temperature=0 does not
// break the request on an Anthropic-wire route (e.g. a CometAPI / Bedrock backend).
//
// The version test mirrors isAdaptiveThinkingModel (same claudeVersionPattern) so the two
// classifiers stay in lockstep as new models ship. This matters because adaptive thinking
// forces temperature=1.0: any model new enough for adaptive thinking must also drop
// sampling, or that forced temperature would 400. The one exception is the 4.6 generation,
// which is adaptive yet still accepts sampling — hence the 4.7 threshold here vs 4.6 in
// isAdaptiveThinkingModel. We drop for major >= 5 (any family), Opus/Sonnet/Haiku/Fable
// 4.7+, and every Mythos.
func SamplingRemoved(model string) bool {
	lower := strings.ToLower(model)
	// Mythos carries no numeric version in claudeVersionPattern; treat every Mythos as
	// new-gen, matching isAdaptiveThinkingModel's short-circuit.
	if strings.Contains(lower, "mythos") {
		return true
	}
	// 4.x: sampling removed from 4.7 onward (4.6 still accepts it). claudeVersion reads a
	// date suffix as no minor, so such a bare-4 id is treated as old.
	_, major, minor, ok := claudeVersion(lower)
	return ok && (major >= 5 || major == 4 && minor >= 7)
}

// OpenAIToAnthropic converts an OpenAI Chat Completions request body to Anthropic Messages API
// format.  The model parameter overrides the model field in the request body when non-empty.
// isRealAnthropicBackend tells the thinking-disable safeguard below whether this request is
// actually going to Anthropic (ProviderTypeAnthropic, including Bedrock) as opposed to a
// multi-vendor gateway (CometAPI, ProMan) that may proxy the Anthropic-shaped request to an
// entirely different backend model — the caller knows this from its own routing decision,
// which is a reliable signal, unlike guessing from the model name.
//
// Unsupported OpenAI parameters (silently ignored):
//   - n: Anthropic does not support multiple candidates per request
//   - frequency_penalty / presence_penalty / logit_bias: no Anthropic equivalent
//   - seed: no Anthropic equivalent
//   - response_format: json_schema uses native Structured Outputs (output_config.format);
//     json_object falls back to a system-prompt instruction
//   - logprobs: not supported
//   - modalities: Anthropic is text-only
//   - service_tier / store: not supported
//   - parallel_tool_calls: Anthropic always allows parallel tool calls
//   - prediction / verbosity / prompt_cache_key: not supported
func OpenAIToAnthropic(openAIBody []byte, model string, isRealAnthropicBackend bool, budget *converterutil.ImageFetchBudget) ([]byte, error) {
	var req openai.OpenAIRequest
	if err := json.Unmarshal(openAIBody, &req); err != nil {
		return nil, converterutil.RequestJSONValidationError(err)
	}

	// Resolve model: caller-supplied parameter takes precedence.
	if model == "" {
		model = req.Model
	}

	// max_tokens is mandatory in Anthropic; default to 4096.
	maxTokens := 4096
	if req.MaxTokens != nil {
		maxTokens = *req.MaxTokens
	}
	if req.MaxCompletionTokens != nil {
		maxTokens = *req.MaxCompletionTokens
	}

	anthropicReq := AnthropicRequest{
		Model:     model,
		MaxTokens: maxTokens,
		Stream:    req.Stream,
	}

	// Sampling params (temperature / top_p / top_k) are dropped for models that
	// no longer accept them (Claude Opus 4.7+ — see SamplingRemoved).
	dropSampling := SamplingRemoved(model)

	// Temperature
	if req.Temperature != nil && !dropSampling {
		anthropicReq.Temperature = req.Temperature
	}

	// TopP
	if req.TopP != nil && !dropSampling {
		anthropicReq.TopP = req.TopP
	}

	// TopK (Anthropic extension, passed via extra_body)
	if req.ExtraBody != nil && !dropSampling {
		if topK, ok := req.ExtraBody["top_k"].(float64); ok {
			v := int(topK)
			anthropicReq.TopK = &v
		}
	}

	// Stop sequences
	if req.Stop != nil {
		switch stop := req.Stop.(type) {
		case string:
			anthropicReq.StopSequences = []string{stop}
		case []interface{}:
			for _, s := range stop {
				if str, ok := s.(string); ok {
					anthropicReq.StopSequences = append(anthropicReq.StopSequences, str)
				}
			}
		}
	}

	// Thinking / reasoning config.
	// Prefer req.Thinking (direct Anthropic-style param), then extra_body["thinking"],
	// then fall back to OpenAI reasoning effort mapping.
	var thinkingParam interface{}
	if req.ExtraBody != nil {
		thinkingParam = req.ExtraBody["thinking"]
	}
	if req.Thinking != nil {
		thinkingParam = req.Thinking
	}
	reasoningEffort := openAIReasoningEffort(req)
	tc, oc := mapThinkingConfig(thinkingParam, reasoningEffort, anthropicReq.Model)
	effort := ""
	if oc != nil {
		effort = oc.Effort
	}
	if err := validateBetweenTools(tc, effort); err != nil {
		return nil, err
	}
	if err := validateThinkingOffEffort(tc, effort, anthropicReq.Model); err != nil {
		return nil, err
	}
	if tc != nil {
		anthropicReq.Thinking = tc
		anthropicReq.OutputConfig = oc
		maxTokens, betas, temp := applyThinkingSideEffects(tc, oc, anthropicReq.Model, anthropicReq.MaxTokens, anthropicReq.AnthropicBeta)
		anthropicReq.MaxTokens = maxTokens
		anthropicReq.AnthropicBeta = betas
		// Do not re-introduce temperature on models that reject sampling params.
		if temp != nil && !dropSampling {
			anthropicReq.Temperature = temp
		}
	} else if !isRealAnthropicBackend {
		// This Anthropic-shaped request may be handled by a real Claude model
		// (ProviderTypeAnthropic) or proxied by a multi-vendor gateway
		// (CometAPI, ProMan) to an entirely different backend model. For
		// Claude, omitting "thinking" already means off. Other vendors don't
		// share that convention — e.g. Gemini models default to autonomous
		// "medium" thinking when no config is given, silently burning the
		// token budget on invisible reasoning and truncating the visible
		// answer (mirrors the same default-off safeguard the Vertex
		// converter applies via disableThinkingConfig). Send an explicit
		// disable so every backend gets the same unambiguous signal.
		// Claude models that can't run without thinking get none (nil): see thinkingOff.
		anthropicReq.Thinking = thinkingOff(model, "")
	}

	// user → metadata.user_id
	if req.User != "" {
		anthropicReq.Metadata = &AnthropicMetadata{UserID: req.User}
	}

	// Tools
	if len(req.Tools) > 0 {
		anthropicReq.Tools = convertOpenAIToolsToAnthropic(req.Tools)
	}

	// Tool choice: map standard OpenAI format first, then let extra_body override
	// with Anthropic-native format (e.g. {"type":"allowed_tools",...}).
	if req.ToolChoice != nil {
		anthropicReq.ToolChoice = mapToolChoice(req.ToolChoice)
	}
	if req.ExtraBody != nil {
		if tc, ok := req.ExtraBody["tool_choice"]; ok && tc != nil {
			anthropicReq.ToolChoice = tc
		}
	}

	// allowed_tools is not supported by Bedrock/Anthropic API.
	// Convert it by filtering the tools array to only the allowed subset,
	// then replacing tool_choice with {"type": mode} (auto or any).
	if tc, ok := anthropicReq.ToolChoice.(map[string]interface{}); ok {
		if tc["type"] == "allowed_tools" {
			anthropicReq.ToolChoice, anthropicReq.Tools = expandAllowedTools(tc, anthropicReq.Tools)
		}
	}

	// anthropic_beta from extra_body (e.g. ["prompt-caching-2024-07-31"])
	if req.ExtraBody != nil {
		if beta, ok := req.ExtraBody["anthropic_beta"].([]interface{}); ok {
			for _, b := range beta {
				if s, ok := b.(string); ok {
					anthropicReq.AnthropicBeta = append(anthropicReq.AnthropicBeta, s)
				}
			}
		}
	}

	// Messages (system messages are extracted to the top-level system field)
	systemContent, messages, err := convertOpenAIMessagesToAnthropic(req.Messages, budget)
	if err != nil {
		return nil, err
	}
	anthropicReq.Messages = messages
	if systemContent != nil {
		anthropicReq.System = systemContent
	}

	// response_format is handled last, once System holds its final value, so
	// the json_object fallback below can append to the real system prompt
	// instead of being clobbered by it.
	//
	// json_schema uses Claude's native Structured Outputs (output_config.format):
	// the API itself constrains generation to the schema, unlike a system-prompt
	// instruction the model is merely asked to follow. json_object carries no
	// schema for output_config to enforce, so it falls back to the same prompt
	// instruction used when a json_schema request is missing its schema.
	if req.ResponseFormat != nil {
		if rfMap, ok := req.ResponseFormat.(map[string]interface{}); ok {
			rfType, _ := rfMap["type"].(string)
			var schema interface{}
			if jsonSchema, ok := rfMap["json_schema"].(map[string]interface{}); ok {
				schema = jsonSchema["schema"]
			}
			ApplyJSONResponseFormat(&anthropicReq, rfType, schema)
		}
	}

	return json.Marshal(anthropicReq)
}

// ApplyJSONResponseFormat maps an OpenAI-style JSON response format type and schema onto req.
func ApplyJSONResponseFormat(req *AnthropicRequest, formatType string, schema interface{}) {
	if formatType == "json_schema" && schema != nil {
		if nonstandardKeywordsRejected(req.Model) {
			schema = dropNonstandardKeywords(schema, true)
		}
		if req.OutputConfig == nil {
			req.OutputConfig = &AnthropicOutputConfig{}
		}
		req.OutputConfig.Format = &AnthropicJSONOutputFormat{
			Type:   "json_schema",
			Schema: normalizeSchemaForAnthropicOutput(schema),
		}
		return
	}
	if formatType != "json_object" && formatType != "json_schema" {
		return
	}
	jsonInstruction := buildJSONResponseInstruction()
	if systemContent, ok := req.System.(string); ok {
		req.System = systemContent + jsonInstruction
	} else if req.System == nil {
		req.System = strings.TrimPrefix(jsonInstruction, "\n\n")
	}
}

// nonstandardKeywordsRejected reports whether model answers a JSON output schema
// with a keyword outside JSON Schema (OpenAPI's "nullable", a custom "x-order")
// with a 400: Claude models later than 5.5. Older ones accept such keywords on a
// field and ignore them.
func nonstandardKeywordsRejected(model string) bool {
	_, major, minor, ok := claudeVersion(model)
	return ok && (major > 5 || major == 5 && minor >= 6)
}

// dropNonstandardKeywords returns a copy of schema without OpenAPI and "x-"
// keywords. "nullable": true becomes an anyOf with {"type": "null"}: a type list
// with "null" is a 400 next to "enum". The root keeps its place for "$ref" and is
// never nullable. Names under "properties", "$defs", "patternProperties" and
// similar maps are the client's own, not keywords. Every container that holds
// sub-schemas (combinators, item lists, conditional and assertion keywords) is
// walked, so a keyword nested in one of them cannot survive to the 400.
func dropNonstandardKeywords(schema any, root bool) any {
	node, ok := schema.(map[string]interface{})
	if !ok {
		return schema
	}
	out := make(map[string]interface{}, len(node))
	for k, v := range node {
		switch k {
		case "nullable", "example", "discriminator", "xml", "externalDocs":
			continue
		case "properties", "$defs", "definitions", "patternProperties", "dependentSchemas", "dependencies":
			if named, isMap := v.(map[string]interface{}); isMap {
				copied := make(map[string]interface{}, len(named))
				for name, sub := range named {
					copied[name] = dropNonstandardKeywords(sub, false)
				}
				v = copied
			}
		case "anyOf", "allOf", "oneOf", "prefixItems", "items":
			switch list := v.(type) {
			case []interface{}:
				copied := make([]interface{}, len(list))
				for i, sub := range list {
					copied[i] = dropNonstandardKeywords(sub, false)
				}
				v = copied
			case map[string]interface{}:
				v = dropNonstandardKeywords(list, false)
			}
		case "not", "if", "then", "else", "contains", "propertyNames",
			"additionalProperties", "additionalItems",
			"unevaluatedProperties", "unevaluatedItems", "contentSchema":
			v = dropNonstandardKeywords(v, false)
		default:
			if strings.HasPrefix(k, "x-") {
				continue
			}
		}
		out[k] = v
	}
	if nullable, _ := node["nullable"].(bool); nullable && !root {
		return map[string]interface{}{"anyOf": []interface{}{out, map[string]interface{}{"type": "null"}}}
	}
	return out
}

// normalizeSchemaForAnthropicOutput returns a deep copy of schema with three
// fixups applied to every node, needed before Anthropic's native Structured
// Outputs (output_config.format.schema) will accept an OpenAI-shaped
// response_format.json_schema:
//
//  1. "additionalProperties": false is added to every object-typed node that
//     doesn't already set the key. Anthropic requires this explicitly on
//     every object node -- confirmed live: "output_config.format.schema: For
//     'object' type, 'additionalProperties' must be explicitly set to
//     false" -- unlike OpenAI, which only requires it when the client opts
//     into strict:true and otherwise tolerates its absence. A client's
//     schema built for OpenAI's non-strict json_schema mode (or any schema
//     that simply omits the key) would 400 outright without this.
//
//  2. A "type" array (JSON Schema's union-type syntax, e.g. ["string",
//     "null"] for a nullable field) is dropped whenever the same node also
//     has an "enum". Confirmed live: Anthropic's validator rejects every
//     enum value against a union type as a whole instead of accepting a
//     value that matches any member -- "Invalid schema: Enum value
//     'derailment' does not match declared type '['string', 'null']'" --
//     even though "derailment" plainly satisfies the "string" half of the
//     union. "enum" is already fully self-describing (including null as an
//     explicit member, as OpenAI's own nullable-enum convention does), so
//     dropping the redundant "type" array loses nothing. A single-string
//     "type" alongside "enum" is left alone -- only the array/union form
//     breaks Anthropic's validator.
//
//  3. "minimum"/"maximum" are dropped from any "number" or "integer" node.
//     Confirmed live: "output_config.format.schema: For 'number' type,
//     properties maximum, minimum are not supported" -- Anthropic's
//     Structured Outputs schema support is a narrower subset of JSON Schema
//     than OpenAI's; range bounds on numeric types aren't in it. Applied to
//     "integer" too on the same reasoning even though only "number" is
//     confirmed live, since both are numeric and share the same keywords in
//     JSON Schema.
//
// All three fixups only ever fill in or remove what OpenAI's own contract
// leaves optional or Anthropic simply doesn't support; an explicit
// "additionalProperties" the client already set (false, true, or a nested
// schema) is always left untouched.
//
// A node counts as object-typed for fixup 1 when its "type" is (or
// includes) "object", or -- since JSON Schema doesn't require "type" to be
// present -- when it has a "properties" key at all, a near-universal
// real-world signal even without an explicit type.
func normalizeSchemaForAnthropicOutput(schema any) any {
	switch node := schema.(type) {
	case map[string]interface{}:
		out := make(map[string]interface{}, len(node))
		for k, v := range node {
			out[k] = normalizeSchemaForAnthropicOutput(v)
		}
		if _, hasAdditionalProperties := out["additionalProperties"]; !hasAdditionalProperties && isObjectSchemaNode(node) {
			out["additionalProperties"] = false
		}
		if _, hasEnum := out["enum"]; hasEnum {
			if _, typeIsUnion := out["type"].([]interface{}); typeIsUnion {
				delete(out, "type")
			}
		}
		if isNumericSchemaNode(node) {
			delete(out, "minimum")
			delete(out, "maximum")
		}
		return out
	case []interface{}:
		out := make([]interface{}, len(node))
		for i, v := range node {
			out[i] = normalizeSchemaForAnthropicOutput(v)
		}
		return out
	default:
		return schema
	}
}

func isNumericSchemaNode(node map[string]interface{}) bool {
	t, _ := node["type"].(string)
	return t == "number" || t == "integer"
}

func isObjectSchemaNode(node map[string]interface{}) bool {
	if _, hasProperties := node["properties"]; hasProperties {
		return true
	}
	switch t := node["type"].(type) {
	case string:
		return t == "object"
	case []interface{}:
		for _, v := range t {
			if s, _ := v.(string); s == "object" {
				return true
			}
		}
	}
	return false
}

// buildJSONResponseInstruction builds the system-prompt fallback for requests
// with no schema to natively enforce: plain "json_object", or a malformed
// json_schema request missing its schema.
func buildJSONResponseInstruction() string {
	return "\n\nYou must respond with valid JSON only." +
		" Respond with raw JSON only: no markdown code fences (no ``` before or after " +
		"the JSON), no commentary, no text outside the JSON object."
}

func openAIReasoningEffort(req openai.OpenAIRequest) string {
	effort := req.ReasoningEffort
	if req.ExtraBody != nil {
		if nested := reasoningObjectEffort(req.ExtraBody["reasoning"]); nested != "" {
			effort = nested
		}
	}
	if nested := reasoningObjectEffort(req.Reasoning); nested != "" {
		effort = nested
	}
	return effort
}

func reasoningObjectEffort(value interface{}) string {
	reasoning, ok := value.(map[string]interface{})
	if !ok {
		return ""
	}
	effort, _ := reasoning["effort"].(string)
	return strings.TrimSpace(effort)
}

// convertOpenAIMessagesToAnthropic converts the OpenAI messages array to Anthropic format.
// System / developer messages are aggregated into the top-level system field.
// Tool result messages become user-role messages containing tool_result blocks.
// Returns (systemContent, messages).
func convertOpenAIMessagesToAnthropic(openAIMessages []openai.OpenAIMessage, budget *converterutil.ImageFetchBudget) (interface{}, []AnthropicMessage, error) {
	var allSystemBlocks []ContentBlock
	var messages []AnthropicMessage

	for _, msg := range openAIMessages {
		switch msg.Role {
		case "system", "developer":
			sysBlocks := extractSystemBlocks(msg.Content)
			allSystemBlocks = append(allSystemBlocks, sysBlocks...)

		case "user":
			blocks, err := convertOpenAIContentToAnthropic(msg.Content, budget)
			if err != nil {
				return nil, nil, err
			}
			if len(blocks) > 0 {
				messages = append(messages, AnthropicMessage{
					Role:    "user",
					Content: blocks,
				})
			}

		case "assistant":
			var blocks []ContentBlock
			for _, thinking := range msg.ThinkingBlocks {
				if thinking.Type != "thinking" && thinking.Type != "redacted_thinking" {
					continue
				}
				blocks = append(blocks, ContentBlock{
					Type:         thinking.Type,
					Thinking:     thinking.Thinking,
					Signature:    thinking.Signature,
					Data:         thinking.Data,
					CacheControl: thinking.CacheControl,
				})
			}
			textBlocks, err := convertOpenAIContentToAnthropic(msg.Content, budget)
			if err != nil {
				return nil, nil, err
			}
			if len(textBlocks) > 0 {
				blocks = append(blocks, textBlocks...)
			}
			if len(msg.ToolCalls) > 0 {
				toolBlocks := convertToolCallsToAnthropicContent(msg.ToolCalls)
				blocks = append(blocks, toolBlocks...)
			}
			if len(blocks) > 0 {
				messages = append(messages, AnthropicMessage{
					Role:    "assistant",
					Content: blocks,
				})
			}

		case "tool":
			// OpenAI: {role:"tool", tool_call_id:"...", content:"..."}
			// Anthropic: user message with a tool_result block.
			toolUseID := msg.ToolCallID
			if toolUseID == "" {
				toolUseID = msg.Name
			}
			resultContent, err := convertOpenAIContentToAnthropic(msg.Content, budget)
			if err != nil {
				return nil, nil, err
			}
			if len(resultContent) == 0 {
				resultContent = []ContentBlock{{Type: "text", Text: ""}}
			}
			toolResult := ContentBlock{
				Type:      "tool_result",
				ToolUseID: toolUseID,
				Content:   resultContent,
			}
			if marker, ok := asEphemeralCacheControl(msg.CacheControl); ok {
				toolResult.CacheControl = marker
			}
			// Only the last part marks the same boundary as the whole tool result.
			last := &resultContent[len(resultContent)-1]
			if marker, ok := asEphemeralCacheControl(last.CacheControl); ok {
				if toolResult.CacheControl == nil {
					toolResult.CacheControl = marker
				}
				last.CacheControl = nil
			}
			messages = append(messages, AnthropicMessage{
				Role:    "user",
				Content: []ContentBlock{toolResult},
			})
		}
	}

	var systemContent interface{}
	if len(allSystemBlocks) > 0 {
		hasCacheControl := false
		for _, b := range allSystemBlocks {
			if b.CacheControl != nil {
				hasCacheControl = true
				break
			}
		}
		if hasCacheControl {
			systemContent = allSystemBlocks
		} else {
			texts := make([]string, 0, len(allSystemBlocks))
			for _, b := range allSystemBlocks {
				if b.Text != "" {
					texts = append(texts, b.Text)
				}
			}
			if len(texts) > 0 {
				systemContent = strings.Join(texts, "\n")
			}
		}
	}

	// Merge consecutive same-role messages into a single message.
	messages = mergeConsecutiveSameRole(messages)

	return systemContent, messages, nil
}

// mergeConsecutiveSameRole merges consecutive messages with the same role
// into a single message. Anthropic rejects requests with consecutive
// same-role messages (e.g. two user messages in a row).
func mergeConsecutiveSameRole(messages []AnthropicMessage) []AnthropicMessage {
	if len(messages) <= 1 {
		return messages
	}
	merged := make([]AnthropicMessage, 0, len(messages))
	for _, msg := range messages {
		blocks := toContentBlocks(msg.Content)
		if len(merged) > 0 && merged[len(merged)-1].Role == msg.Role {
			// Append blocks to previous message
			prevBlocks := toContentBlocks(merged[len(merged)-1].Content)
			prevBlocks = append(prevBlocks, blocks...)
			merged[len(merged)-1].Content = prevBlocks
		} else {
			merged = append(merged, AnthropicMessage{
				Role:    msg.Role,
				Content: blocks,
			})
		}
	}
	return merged
}

// toContentBlocks normalises a message Content value (string or []ContentBlock)
// into a []ContentBlock slice.
func toContentBlocks(content interface{}) []ContentBlock {
	switch c := content.(type) {
	case []ContentBlock:
		return c
	case string:
		if c == "" {
			return nil
		}
		return []ContentBlock{{Type: "text", Text: c}}
	}
	return nil
}

// OpenAIToBedrock converts an OpenAI Chat Completions request body to AWS Bedrock Runtime
// format. It reuses the Anthropic converter and then:
//   - Removes the "model" field (Bedrock gets model from the URL path)
//   - Adds "anthropic_version": "bedrock-2023-05-31"
func OpenAIToBedrock(openAIBody []byte, model string, budget *converterutil.ImageFetchBudget) ([]byte, error) {
	// Bedrock only ever serves Anthropic models here (converter.go gates this call
	// behind IsAnthropicBedrockModel), so the thinking-disable safeguard in
	// OpenAIToAnthropic never needs to fire.
	anthropicBody, err := OpenAIToAnthropic(openAIBody, model, true, budget)
	if err != nil {
		return nil, err
	}

	out, err := MessagesToBedrock(reqbody.New(anthropicBody))
	return out.Bytes(), err
}

// MessagesToBedrock moves model and streaming selection to the InvokeModel URL.
// Keep the conversation and tool definitions intact, including repeated tool IDs.
func MessagesToBedrock(body *reqbody.Body) (*reqbody.Body, error) {
	if body.Top() == nil {
		return nil, converterutil.NewRequestValidationError("messages", "Invalid Messages request")
	}
	return body.Edit(
		jsonscan.Edit{Name: "model"},
		jsonscan.Edit{Name: "stream"},
		jsonscan.Edit{Name: "stream_options"},
		jsonscan.Edit{Name: "anthropic_version", Raw: []byte(`"bedrock-2023-05-31"`)},
	), nil
}

// extractSystemBlocks extracts system/developer message content into ContentBlocks,
// preserving cache_control markers for Anthropic prompt caching.
func extractSystemBlocks(content interface{}) []ContentBlock {
	switch c := content.(type) {
	case string:
		if c != "" {
			return []ContentBlock{{Type: "text", Text: c}}
		}
	case []interface{}:
		var blocks []ContentBlock
		for _, block := range c {
			blockMap, ok := block.(map[string]interface{})
			if !ok {
				continue
			}
			if blockMap["type"] == "text" {
				text, _ := blockMap["text"].(string)
				cb := ContentBlock{Type: "text", Text: text}
				cb.CacheControl = blockMap["cache_control"]
				blocks = append(blocks, cb)
			}
		}
		return blocks
	}
	return nil
}
