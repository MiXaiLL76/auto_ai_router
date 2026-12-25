package responses

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/deepseeknative"
)

// chatToResponseConfig holds optional parameters for ChatToResponse.
type chatToResponseConfig struct {
	extraOutputItems              []OutputItem
	audioInputIncludesCachedAudio bool
}

// ChatToResponseOption is a functional option for ChatToResponse.
type ChatToResponseOption func(*chatToResponseConfig)

// WithExtraOutputItems injects additional OutputItems into the converted response.
// Used by provider-specific post-processing (e.g. Vertex web search grounding → web_search_call).
func WithExtraOutputItems(items []OutputItem) ChatToResponseOption {
	return func(c *chatToResponseConfig) {
		c.extraOutputItems = append(c.extraOutputItems, items...)
	}
}

// WithAudioInputIncludesCachedAudio defines the semantics of audio_tokens in
// the source Chat Completions usage. Raw OpenAI-compatible responses include
// cached audio; normalized router responses expose non-cached audio only.
func WithAudioInputIncludesCachedAudio(includes bool) ChatToResponseOption {
	return func(c *chatToResponseConfig) {
		c.audioInputIncludesCachedAudio = includes
	}
}

// ChatToResponse converts a Chat Completions response body to Responses API format.
func ChatToResponse(body []byte, opts ...ChatToResponseOption) ([]byte, error) {
	cfg := &chatToResponseConfig{audioInputIncludesCachedAudio: true}
	for _, o := range opts {
		o(cfg)
	}
	var ccResp struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		Model   string `json:"model"`
		Choices []struct {
			Index   int `json:"index"`
			Message struct {
				Role             string      `json:"role"`
				Content          interface{} `json:"content"`
				Refusal          string      `json:"refusal,omitempty"`
				ReasoningContent interface{} `json:"reasoning_content,omitempty"`
				Reasoning        interface{} `json:"reasoning,omitempty"`
				Images           []struct {
					B64JSON  string `json:"b64_json,omitempty"`
					ImageURL *struct {
						URL string `json:"url"`
					} `json:"image_url,omitempty"`
				} `json:"images,omitempty"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls,omitempty"`
				ServerToolCalls json.RawMessage `json:"server_tool_calls,omitempty"`
				Annotations     []struct {
					Type        string `json:"type"`
					URLCitation *struct {
						URL        string `json:"url"`
						Title      string `json:"title"`
						StartIndex int    `json:"start_index"`
						EndIndex   int    `json:"end_index"`
					} `json:"url_citation"`
					URL        string `json:"url"`
					Title      string `json:"title"`
					StartIndex int    `json:"start_index"`
					EndIndex   int    `json:"end_index"`
				} `json:"annotations,omitempty"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage *struct {
			PromptTokens        int `json:"prompt_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			TotalTokens         int `json:"total_tokens"`
			PromptTokensDetails *struct {
				CachedTokens              int `json:"cached_tokens,omitempty"`
				CachedAudioTokens         int `json:"cached_audio_tokens,omitempty"`
				CacheCreationTokens       int `json:"cache_creation_tokens,omitempty"`
				CacheWriteTokens          int `json:"cache_write_tokens,omitempty"`
				CacheCreationTokenDetails *struct {
					Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
					Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
				} `json:"cache_creation_token_details,omitempty"`
				// Alibaba returns the explicit cache creation TTL detail under
				// cache_creation.ephemeral_5m_input_tokens (no _token_details suffix).
				CacheCreation *struct {
					Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
					Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
				} `json:"cache_creation,omitempty"`
				AudioTokens int    `json:"audio_tokens,omitempty"`
				CacheType   string `json:"cache_type,omitempty"`
			} `json:"prompt_tokens_details,omitempty"`
			CompletionTokensDetails *struct {
				ReasoningTokens int `json:"reasoning_tokens,omitempty"`
				AudioTokens     int `json:"audio_tokens,omitempty"`
				ImageTokens     int `json:"image_tokens,omitempty"`
			} `json:"completion_tokens_details,omitempty"`
			ServerToolUse *struct {
				WebSearchRequests int `json:"web_search_requests,omitempty"`
				ToolSearch        int `json:"tool_search,omitempty"`
				ToolFetch         int `json:"tool_fetch,omitempty"`
				ToolImageSearch   int `json:"tool_image_search,omitempty"`
			} `json:"server_tool_use,omitempty"`
		} `json:"usage,omitempty"`
	}

	if err := json.Unmarshal(body, &ccResp); err != nil {
		return nil, fmt.Errorf("failed to parse chat completions response: %w", err)
	}

	// Build output items
	var output []OutputItem
	status := "completed"
	var incompleteDetails *IncompleteDetails

	if len(ccResp.Choices) > 0 {
		for _, choice := range ccResp.Choices {
			// Map finish_reason to status (use the first non-completed as overall status)
			switch choice.FinishReason {
			case "length":
				status = "incomplete"
				incompleteDetails = &IncompleteDetails{Reason: "max_output_tokens"}
			case "content_filter":
				status = "incomplete"
				incompleteDetails = &IncompleteDetails{Reason: "content_filter"}
			}

			// Add reasoning output item if the provider returned reasoning. Emitted
			// before the message item, matching the Anthropic/Vertex converters.
			if reasoning := converterutil.ReasoningText(choice.Message.ReasoningContent, choice.Message.Reasoning); reasoning != "" {
				output = append(output, OutputItem{
					Type:   "reasoning",
					ID:     GenerateItemID("rs_"),
					Status: "completed",
					Summary: []OutputContent{
						{Type: "summary_text", Text: reasoning},
					},
				})
			}

			// DeepSeek native server tool steps: each call becomes a
			// web_search_call item before the message (the provider's own
			// order: calls, then the answer).
			for _, step := range deepseeknative.ParseChatServerToolCalls(choice.Message.ServerToolCalls) {
				for _, call := range step.Calls {
					output = append(output, chatCallToOutputItem(call))
				}
			}

			// Add message output item if there's content or refusal
			msgContent := convertChatMessageContent(choice.Message.Content)
			if annotations := chatAnnotationsToResponses(choice.Message.Annotations); len(annotations) > 0 {
				msgContent = attachChatAnnotations(msgContent, annotations)
			}
			if choice.Message.Refusal != "" {
				msgContent = append(msgContent, OutputContent{
					Type:    "refusal",
					Refusal: choice.Message.Refusal,
				})
			}
			if len(msgContent) > 0 {
				msgItem := OutputItem{
					Type:    "message",
					ID:      GenerateItemID("msg_"),
					Status:  "completed",
					Role:    "assistant",
					Content: msgContent,
				}
				output = append(output, msgItem)
			}

			for _, image := range choice.Message.Images {
				result, outputFormat := responseImageResult(image.B64JSON, image.ImageURL)
				if result == "" {
					continue
				}
				output = append(output, OutputItem{
					Type:         "image_generation_call",
					ID:           GenerateItemID("ig_"),
					Status:       "completed",
					Result:       result,
					OutputFormat: outputFormat,
				})
			}

			// Add function_call output items for each tool call
			for _, tc := range choice.Message.ToolCalls {
				fcItem := OutputItem{
					Type:      "function_call",
					ID:        GenerateItemID("fc_"),
					Status:    "completed",
					CallID:    tc.ID,
					Name:      tc.Function.Name,
					Arguments: tc.Function.Arguments,
				}
				output = append(output, fcItem)
			}
		}
	}

	// If no output items were created, add an empty message
	if len(output) == 0 {
		output = []OutputItem{
			{
				Type:   "message",
				ID:     GenerateItemID("msg_"),
				Status: "completed",
				Role:   "assistant",
				Content: []OutputContent{
					{
						Type:        "output_text",
						Text:        "",
						Annotations: []Annotation{},
					},
				},
			},
		}
	}

	// Build usage
	var usage *Usage
	if ccResp.Usage != nil {
		usage = &Usage{
			InputTokens:         ccResp.Usage.PromptTokens,
			OutputTokens:        ccResp.Usage.CompletionTokens,
			TotalTokens:         ccResp.Usage.TotalTokens,
			InputTokensDetails:  InputDetails{},
			OutputTokensDetails: OutputDetails{},
		}
		if ccResp.Usage.PromptTokensDetails != nil {
			cachedTokens, cachedAudioTokens := converterutil.NormalizeCachedAudioBreakdown(
				ccResp.Usage.PromptTokensDetails.CachedTokens,
				ccResp.Usage.PromptTokensDetails.CachedAudioTokens,
			)
			usage.InputTokensDetails.CachedTokens = cachedTokens
			usage.InputTokensDetails.CachedAudioTokens = cachedAudioTokens
			usage.InputTokensDetails.CacheType = ccResp.Usage.PromptTokensDetails.CacheType
			usage.InputTokensDetails.AudioTokens = normalizedAudioTokens(
				ccResp.Usage.PromptTokensDetails.AudioTokens,
				cachedTokens,
				cachedAudioTokens,
				cfg.audioInputIncludesCachedAudio,
			)
			usage.InputTokensDetails.CacheCreationTokens = ccResp.Usage.PromptTokensDetails.CacheCreationTokens
			if usage.InputTokensDetails.CacheCreationTokens == 0 {
				usage.InputTokensDetails.CacheCreationTokens = ccResp.Usage.PromptTokensDetails.CacheWriteTokens
			}
			details := ccResp.Usage.PromptTokensDetails.CacheCreationTokenDetails
			if details == nil {
				// Alibaba spells the TTL detail cache_creation.ephemeral_5m_input_tokens
				// (nested in prompt_tokens_details, no _token_details suffix).
				details = ccResp.Usage.PromptTokensDetails.CacheCreation
			}
			if details != nil {
				usage.InputTokensDetails.CacheCreationTokenDetails = &CacheCreationTokenDetails{
					Ephemeral5mInputTokens: details.Ephemeral5mInputTokens,
					Ephemeral1hInputTokens: details.Ephemeral1hInputTokens,
				}
				if usage.InputTokensDetails.CacheCreationTokens == 0 {
					usage.InputTokensDetails.CacheCreationTokens = details.Ephemeral5mInputTokens + details.Ephemeral1hInputTokens
				}
			}
		}
		if ccResp.Usage.CompletionTokensDetails != nil {
			usage.OutputTokensDetails.ReasoningTokens = ccResp.Usage.CompletionTokensDetails.ReasoningTokens
			usage.OutputTokensDetails.AudioTokens = ccResp.Usage.CompletionTokensDetails.AudioTokens
			usage.OutputTokensDetails.ImageTokens = ccResp.Usage.CompletionTokensDetails.ImageTokens
		}
		if ccResp.Usage.ServerToolUse != nil &&
			(ccResp.Usage.ServerToolUse.WebSearchRequests > 0 || ccResp.Usage.ServerToolUse.ToolSearch > 0 ||
				ccResp.Usage.ServerToolUse.ToolFetch > 0 || ccResp.Usage.ServerToolUse.ToolImageSearch > 0) {
			usage.ServerToolUse = &ServerToolUseDetails{
				WebSearchRequests: ccResp.Usage.ServerToolUse.WebSearchRequests,
				ToolSearch:        ccResp.Usage.ServerToolUse.ToolSearch,
				ToolFetch:         ccResp.Usage.ServerToolUse.ToolFetch,
				ToolImageSearch:   ccResp.Usage.ServerToolUse.ToolImageSearch,
			}
		}
	}

	output = append(output, cfg.extraOutputItems...)

	resp := NewResponse(ResponseParams{
		ID:                GenerateResponseID(),
		Model:             ccResp.Model,
		CreatedAt:         ccResp.Created,
		Status:            status,
		IncompleteDetails: incompleteDetails,
		Output:            output,
		Usage:             usage,
		ToolChoice:        "auto",
		Store:             false,
	})

	result, err := json.Marshal(resp)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal responses API response: %w", err)
	}
	return result, nil
}

// chatCallToOutputItem converts a DeepSeek Chat server_tool_call into a
// Responses web_search_call item (see deepseeknative.ChatCallToResponseItem).
func chatCallToOutputItem(call deepseeknative.ChatServerToolCall) OutputItem {
	item := deepseeknative.ChatCallToResponseItem(call)
	encoded, err := json.Marshal(item)
	if err != nil {
		return OutputItem{Type: "web_search_call", Status: "completed"}
	}
	var out OutputItem
	if json.Unmarshal(encoded, &out) != nil {
		return OutputItem{Type: "web_search_call", Status: "completed"}
	}
	return out
}

// chatAnnotationsToResponses converts Chat message.url_citation annotations
// (nested under url_citation) to Responses flat url_citation annotations.
func chatAnnotationsToResponses(annotations []struct {
	Type        string `json:"type"`
	URLCitation *struct {
		URL        string `json:"url"`
		Title      string `json:"title"`
		StartIndex int    `json:"start_index"`
		EndIndex   int    `json:"end_index"`
	} `json:"url_citation"`
	URL        string `json:"url"`
	Title      string `json:"title"`
	StartIndex int    `json:"start_index"`
	EndIndex   int    `json:"end_index"`
}) []Annotation {
	var out []Annotation
	for _, a := range annotations {
		if a.Type != "url_citation" {
			continue
		}
		url := a.URL
		title := a.Title
		start, end := a.StartIndex, a.EndIndex
		if a.URLCitation != nil {
			url = a.URLCitation.URL
			title = a.URLCitation.Title
			start, end = a.URLCitation.StartIndex, a.URLCitation.EndIndex
		}
		if url == "" {
			continue
		}
		out = append(out, Annotation{Type: "url_citation", URL: url, Title: title, StartIndex: start, EndIndex: end})
	}
	return out
}

func responseImageResult(b64JSON string, imageURL *struct {
	URL string `json:"url"`
}) (result, outputFormat string) {
	if b64JSON != "" {
		return b64JSON, ""
	}
	if imageURL == nil {
		return "", ""
	}
	url := imageURL.URL
	comma := strings.IndexByte(url, ',')
	if comma < 0 || !strings.HasPrefix(strings.ToLower(url), "data:image/") {
		return "", ""
	}
	header := url[:comma]
	if !strings.Contains(strings.ToLower(header), ";base64") {
		return "", ""
	}
	mimeType := strings.TrimPrefix(strings.SplitN(header, ";", 2)[0], "data:")
	format := strings.TrimPrefix(strings.ToLower(mimeType), "image/")
	if format == "jpg" {
		format = "jpeg"
	}
	return url[comma+1:], format
}

// attachChatAnnotations maps message-level url_citation annotations onto the
// output_text content parts they cite. Chat annotation offsets count Unicode
// code points over the message content as a whole; each part is a slice of it,
// so an annotation that starts in a later part is pinned to that part with
// offsets relative to the part. A response with citations and no output_text
// part still gets one empty part so the citations are not lost.
func attachChatAnnotations(parts []OutputContent, annotations []Annotation) []OutputContent {
	type textPart struct {
		idx, start, length int
	}
	var textParts []textPart
	total := 0
	for i := range parts {
		if parts[i].Type != "output_text" {
			continue
		}
		length := utf8.RuneCountInString(parts[i].Text)
		textParts = append(textParts, textPart{idx: i, start: total, length: length})
		total += length
	}
	if len(textParts) == 0 {
		return append(parts, OutputContent{Type: "output_text", Text: "", Annotations: annotations})
	}
	for _, ann := range annotations {
		startOffset := clampInt(ann.StartIndex, 0, total)
		endOffset := clampInt(ann.EndIndex, startOffset, total)
		// The part whose text contains the annotation's start; at a boundary
		// the following part wins (the offset points at its first character).
		owner := textParts[0]
		for _, part := range textParts {
			if part.start > startOffset {
				break
			}
			owner = part
		}
		local := ann
		local.StartIndex = clampInt(startOffset-owner.start, 0, owner.length)
		local.EndIndex = clampInt(endOffset-owner.start, local.StartIndex, owner.length)
		parts[owner.idx].Annotations = append(parts[owner.idx].Annotations, local)
	}
	return parts
}

func clampInt(value, low, high int) int {
	if value < low {
		return low
	}
	if value > high {
		return high
	}
	return value
}

func convertChatMessageContent(content interface{}) []OutputContent {
	switch c := content.(type) {
	case string:
		if c == "" {
			return nil
		}
		return []OutputContent{
			{
				Type:        "output_text",
				Text:        c,
				Annotations: []Annotation{},
			},
		}
	case []interface{}:
		var out []OutputContent
		for _, part := range c {
			partMap, ok := part.(map[string]interface{})
			if !ok {
				continue
			}
			partType, _ := partMap["type"].(string)
			if partType == "text" {
				text, _ := partMap["text"].(string)
				out = append(out, OutputContent{
					Type:        "output_text",
					Text:        text,
					Annotations: []Annotation{},
				})
			}
		}
		return out
	default:
		return nil
	}
}

func normalizedAudioTokens(audioTokens, cachedTokens, cachedAudioTokens int, includesCachedAudio bool) int {
	return converterutil.NormalizeAudioInputTokens(audioTokens, cachedTokens, cachedAudioTokens, includesCachedAudio)
}
