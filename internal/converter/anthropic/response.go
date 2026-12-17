package anthropic

import (
	"encoding/json"
	"fmt"
	"strings"

	converterutil "github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// chatThinkingBlock is the thinking_blocks entry a Chat client gets for a thinking or
// redacted_thinking block, to echo back on the next turn (convertOpenAIMessagesToAnthropic),
// or nil for a block that can't be echoed: Anthropic rejects a thinking block without
// its signature. index is the entry's position in the message's thinking_blocks; a
// stream sends one entry per chunk, and stream accumulators such as the OpenAI SDK's
// merge list entries by index and fail on entries without one.
//
// A Chat message keeps thinking, text and tool calls in separate fields, so the echo
// replays every thinking block first: a turn that interleaved them (Sonnet 5.5 progress
// notes between text and tool calls) comes back reordered, and its text joined.
func chatThinkingBlock(block ContentBlock, index int) map[string]interface{} {
	switch {
	case block.Type == "thinking" && block.Signature != "":
		return map[string]interface{}{"index": index, "type": "thinking", "thinking": block.Thinking, "signature": block.Signature}
	case block.Type == "redacted_thinking" && block.Data != "":
		return map[string]interface{}{"index": index, "type": "redacted_thinking", "data": block.Data}
	}
	return nil
}

// AnthropicToOpenAI converts an Anthropic Messages API response body to OpenAI
// Chat Completions response format.
func AnthropicToOpenAI(anthropicBody []byte, model string) ([]byte, error) {
	return AnthropicToOpenAIStops(nil, anthropicBody, model)
}

// AnthropicToOpenAIStops is AnthropicToOpenAI, recording what ended the answer
// (stop_reason, stop_details.category) in stops. The provider's own values are
// read from the body as parsed here, so nothing is decoded a second time.
func AnthropicToOpenAIStops(stops *stopinfo.Sink, anthropicBody []byte, model string) ([]byte, error) {
	var anthropicResp AnthropicResponse
	if err := json.Unmarshal(anthropicBody, &anthropicResp); err != nil {
		return nil, fmt.Errorf("failed to parse Anthropic response: %w", err)
	}
	observeAnthropicStop(stops, anthropicResp.StopReason, anthropicResp.StopDetails)

	openAIResp := openai.OpenAIResponse{
		ID:      openAIChatCompletionID(anthropicResp.ID),
		Object:  "chat.completion",
		Created: converterutil.GetCurrentTimestamp(),
		Model:   model,
		Choices: make([]openai.OpenAIChoice, 0),
	}

	// Translate content blocks to OpenAI message fields.
	var textParts []string // collect text parts separately, join with separator
	var reasoningContent string
	var thinkingBlocks []map[string]interface{}
	var toolCalls []openai.OpenAIToolCall
	webSearchRequests := 0

	for _, block := range anthropicResp.Content {
		switch block.Type {
		case "text":
			if block.Text != "" {
				textParts = append(textParts, block.Text)
			}
		case "thinking", "redacted_thinking":
			reasoningContent += block.Thinking
			if entry := chatThinkingBlock(block, len(thinkingBlocks)); entry != nil {
				thinkingBlocks = append(thinkingBlocks, entry)
			}
		case "server_tool_use":
			// Server-side tool calls are executed by the provider and have no OpenAI
			// equivalent to surface, but they are billable. Count them so a provider that
			// omits server_tool_use from usage is still charged for the work it did.
			if isWebSearchToolName(block.Name) {
				webSearchRequests++
			}
		case "tool_use":
			if block.Input == nil {
				// Truncated mid-call (usually max_tokens): Anthropic sent the tool_use
				// block header before the JSON args finished, so there's no real input
				// to report. Don't fabricate a {} placeholder call -- same rule as every
				// other provider route (see vertex/response.go): let finish_reason carry
				// the truncation signal instead of synthesizing data the model never sent.
				continue
			}
			argsJSON := "{}"
			if data, err := json.Marshal(block.Input); err == nil {
				argsJSON = string(data)
			}
			toolCalls = append(toolCalls, openai.OpenAIToolCall{
				ID:   block.ID,
				Type: "function",
				Function: openai.OpenAIToolFunction{
					Name:      block.Name,
					Arguments: argsJSON,
				},
			})
		}
	}

	finishReason := mapAnthropicStopReason(anthropicResp.StopReason)
	if finishReason == "tool_calls" && len(toolCalls) == 0 {
		// A canonical Anthropic response never reaches here (stop_reason "tool_use"
		// implies at least one complete tool_use block), but a proxy/aggregator
		// credential (CometAPI, ProMan, a non-standard Bedrock front) can send
		// stop_reason "tool_use" while every tool_use block it forwarded was
		// truncated (input nil) and got dropped above. Don't tell the client to
		// expect tool calls that aren't there -- an agent loop keyed on
		// finish_reason == "tool_calls" would spin or crash on a nil/empty list.
		finishReason = "length"
	}

	// join multiple text blocks with double newline separator
	textContent := ""
	if len(textParts) > 0 {
		textContent = strings.Join(textParts, "\n\n")
	}

	message := openai.OpenAIResponseMessage{
		Role:    "assistant",
		Content: textContent,
		Refusal: RefusalMessage(anthropicResp.StopReason, anthropicResp.StopDetails),
	}
	if reasoningContent != "" {
		message.ReasoningContent = reasoningContent
	}
	if len(thinkingBlocks) > 0 {
		message.ThinkingBlocks = thinkingBlocks
	}
	if len(toolCalls) > 0 {
		message.ToolCalls = toolCalls
	}

	choice := openai.OpenAIChoice{
		Index:        0,
		Message:      message,
		FinishReason: finishReason,
	}
	openAIResp.Choices = append(openAIResp.Choices, choice)

	// Usage
	openAIResp.Usage = convertAnthropicUsageToOpenAI(anthropicResp.Usage)
	applyWebSearchFallback(openAIResp.Usage, webSearchRequests)

	return json.Marshal(openAIResp)
}

// isWebSearchToolName reports whether a server_tool_use block is a web search call.
func isWebSearchToolName(name string) bool {
	return strings.EqualFold(strings.TrimSpace(name), "web_search")
}

// applyWebSearchFallback fills the web-search counter from server_tool_use blocks observed
// in the response when the provider does not report one in usage. A counter the provider
// did report always wins: it is authoritative, and may count calls that never produced a
// content block.
func applyWebSearchFallback(usage *openai.OpenAIUsage, observed int) {
	if usage == nil || observed <= 0 {
		return
	}
	if usage.ServerToolUse == nil {
		usage.ServerToolUse = &openai.ServerToolUseDetails{}
	}
	if usage.ServerToolUse.WebSearchRequests == 0 {
		usage.ServerToolUse.WebSearchRequests = observed
	}
}

// openAIChatCompletionID exposes an OpenAI-compatible response ID while keeping
// the upstream Anthropic message ID in the value for request correlation.
func openAIChatCompletionID(providerID string) string {
	if providerID == "" {
		return converterutil.GenerateID()
	}
	if strings.HasPrefix(providerID, "chatcmpl-") {
		return providerID
	}
	return "chatcmpl-" + providerID
}

// mapAnthropicStopReason maps an Anthropic stop_reason value to the OpenAI finish_reason.
func mapAnthropicStopReason(reason string) string {
	return stopinfo.FinishReasonForAnthropic(reason)
}

// observeAnthropicStop records the provider's stop reason and the public
// refusal category, when the sink is set.
func observeAnthropicStop(stops *stopinfo.Sink, reason string, details *StopDetails) {
	if stops == nil || reason == "" {
		return
	}
	category := ""
	if details != nil {
		category = details.Category
	}
	stops.Observe(stopinfo.FinishReasonForAnthropic(reason), reason, category)
}

// convertAnthropicUsageToOpenAI converts Anthropic usage to the OpenAI usage struct.
//
// Anthropic's input_tokens is exclusive of cache tokens:
//
//	total_input = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
func convertAnthropicUsageToOpenAI(usage *AnthropicUsage) *openai.OpenAIUsage {
	if usage == nil {
		return nil
	}
	cacheCreationTokens, cacheCreation5mTokens, cacheCreation1hTokens := NormalizeCacheCreationUsage(
		usage.CacheCreationInputTokens, usage.CacheCreation,
	)
	totalInputTokens := usage.InputTokens + cacheCreationTokens + usage.CacheReadInputTokens
	result := &openai.OpenAIUsage{
		PromptTokens:     totalInputTokens,
		CompletionTokens: usage.OutputTokens,
		TotalTokens:      totalInputTokens + usage.OutputTokens,
	}
	// map cache_read + cache_creation tokens to prompt_tokens_details
	if usage.CacheReadInputTokens > 0 || cacheCreationTokens > 0 {
		result.PromptTokensDetails = &openai.TokenDetails{
			CachedTokens:        usage.CacheReadInputTokens,
			CacheCreationTokens: cacheCreationTokens,
		}
		// The same cache write, also under the name the downstream usage
		// metering reads first: it takes cache_write_tokens in preference to
		// cache_creation_tokens (cost_calculator.py), and excludes the latter
		// from the sum when the former is present, so reporting both is not a
		// double count. An Anthropic-compatible provider that reports only
		// cache_creation_input_tokens otherwise lands in the fallback name
		// and, for a customer whose own accounting reads cache_write_tokens,
		// the write is not visible at all. Gated behind the same
		// mirror-cache-write-tokens flag as the Requesty equivalent
		// (modelutils.NormalizeCacheCreationUsage) so one config setting
		// controls both.
		if converterutil.MirrorCacheWriteTokensEnabled() {
			result.PromptTokensDetails.CacheWriteTokens = cacheCreationTokens
		}
		if cacheCreation5mTokens > 0 || cacheCreation1hTokens > 0 {
			result.PromptTokensDetails.CacheCreationTokenDetails = &openai.CacheCreationTokenDetails{
				Ephemeral5mInputTokens: cacheCreation5mTokens,
				Ephemeral1hInputTokens: cacheCreation1hTokens,
			}
			// Same TTL split again, under Alibaba/Qwen's unsuffixed spelling
			// (cache_creation.ephemeral_5m_input_tokens, no _token_details) —
			// a third name some clients' accounting may read instead of
			// cache_creation_token_details. Same flag, same non-double-count
			// reasoning: TokenDetails.CacheWrite() already prefers
			// CacheCreationTokenDetails over AlibabaCacheCreation, so this
			// never gets summed twice internally.
			if converterutil.MirrorCacheWriteTokensEnabled() {
				result.PromptTokensDetails.AlibabaCacheCreation = &openai.CacheCreationTokenDetails{
					Ephemeral5mInputTokens: cacheCreation5mTokens,
					Ephemeral1hInputTokens: cacheCreation1hTokens,
				}
			}
		}
	}
	if usage.ServerToolUse != nil && usage.ServerToolUse.WebSearchRequests > 0 {
		result.ServerToolUse = &openai.ServerToolUseDetails{
			WebSearchRequests: usage.ServerToolUse.WebSearchRequests,
		}
	}
	// Thinking tokens are part of output_tokens, as reasoning_tokens are part of
	// completion_tokens: a breakdown, not an addition.
	if reasoningTokens := usage.ReasoningTokens(); reasoningTokens > 0 {
		result.CompletionTokensDetails = &openai.CompletionTokenDetails{ReasoningTokens: reasoningTokens}
	}
	return result
}
