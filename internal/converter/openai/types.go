package openai

import (
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// Request types

// OpenAIRequest represents the OpenAI API request format
type OpenAIRequest struct {
	Model                string                 `json:"model"`
	Messages             []OpenAIMessage        `json:"messages"`
	Temperature          *float64               `json:"temperature,omitempty"`
	MaxTokens            *int                   `json:"max_tokens,omitempty"`
	MaxCompletionTokens  *int                   `json:"max_completion_tokens,omitempty"`
	Stream               bool                   `json:"stream,omitempty"`
	TopP                 *float64               `json:"top_p,omitempty"`
	Stop                 interface{}            `json:"stop,omitempty"`
	N                    *int                   `json:"n,omitempty"`
	FrequencyPenalty     *float64               `json:"frequency_penalty,omitempty"`
	PresencePenalty      *float64               `json:"presence_penalty,omitempty"`
	LogitBias            map[string]int         `json:"logit_bias,omitempty"`
	Logprobs             *bool                  `json:"logprobs,omitempty"`
	TopLogprobs          *int                   `json:"top_logprobs,omitempty"`
	Seed                 *int64                 `json:"seed,omitempty"`
	User                 string                 `json:"user,omitempty"`
	ResponseFormat       interface{}            `json:"response_format,omitempty"`
	Tools                []interface{}          `json:"tools,omitempty"`
	ToolChoice           interface{}            `json:"tool_choice,omitempty"`
	Store                *bool                  `json:"store,omitempty"`
	ParallelToolCalls    *bool                  `json:"parallel_tool_calls,omitempty"`
	PromptCacheKey       string                 `json:"prompt_cache_key,omitempty"`
	SafetyIdentifier     string                 `json:"safety_identifier,omitempty"`
	Metadata             map[string]string      `json:"metadata,omitempty"`
	Modalities           []string               `json:"modalities,omitempty"`
	PromptCacheRetention string                 `json:"prompt_cache_retention,omitempty"`
	ReasoningEffort      string                 `json:"reasoning_effort,omitempty"`
	Reasoning            interface{}            `json:"reasoning,omitempty"` // {"effort":"high","generate_summary":"auto"}
	Thinking             interface{}            `json:"thinking,omitempty"`  // Anthropic-style thinking param: {"type":"enabled","budget_tokens":N}
	StreamOptions        interface{}            `json:"stream_options,omitempty"`
	Verbosity            string                 `json:"verbosity,omitempty"`
	Prediction           interface{}            `json:"prediction,omitempty"`
	WebSearchOptions     interface{}            `json:"web_search_options,omitempty"`
	ImageConfig          map[string]interface{} `json:"imageConfig,omitempty"`
	ImageConfigSnake     map[string]interface{} `json:"image_config,omitempty"`
	AspectRatio          string                 `json:"aspectRatio,omitempty"`
	AspectRatioSnake     string                 `json:"aspect_ratio,omitempty"`
	ImageSize            string                 `json:"imageSize,omitempty"`
	ImageSizeSnake       string                 `json:"image_size,omitempty"`
	// Background, OutputFormat, OutputCompression and Task are Nano Banana 3's
	// new image generation knobs, top-level like OpenAIImageRequest's own
	// Background/OutputFormat/OutputCompression (gpt-image-1); Background and
	// Task also work nested in ImageConfig/ImageConfigSnake, like AspectRatio
	// and ImageSize. Only the Gemini route reads them.
	Background        string `json:"background,omitempty"`
	OutputFormat      string `json:"output_format,omitempty"`
	OutputCompression *int   `json:"output_compression,omitempty"`
	Task              string `json:"task,omitempty"`
	// MediaResolution sets the whole request's generationConfig.mediaResolution
	// (low/medium/high); image_url.media_resolution (see ImageURL) sets one
	// input image's instead (also ultra_high). OpenAI's own "detail" is
	// deliberately not read for either: a client that sets detail: low out of
	// habit would otherwise get worse edits by surprise.
	MediaResolution string                 `json:"media_resolution,omitempty"`
	ExtraBody       map[string]interface{} `json:"extra_body,omitempty"`
	GeminiThinkingOptions
}

type OpenAIMessage struct {
	Role             string                `json:"role"`
	Content          interface{}           `json:"content"`
	Name             string                `json:"name,omitempty"`
	ToolCallID       string                `json:"tool_call_id,omitempty"`
	ToolCalls        []interface{}         `json:"tool_calls,omitempty"`
	ThinkingBlocks   []OpenAIThinkingBlock `json:"thinking_blocks,omitempty"`
	Refusal          string                `json:"refusal,omitempty"`
	ReasoningContent string                `json:"reasoning_content,omitempty"`
	CacheControl     interface{}           `json:"cache_control,omitempty"` // Anthropic cache marker on a tool result.

	ProviderSpecificFields *MessageProviderFields `json:"provider_specific_fields,omitempty"`
}

// MessageProviderFields carries the signed text parts of a Gemini answer for replay.
// Offsets are UTF-8 byte indexes in the complete assistant content, including in SSE deltas.
type MessageProviderFields struct {
	ThoughtSignatures []TextSignature `json:"thought_signatures,omitempty"`
}

type TextSignature struct {
	Start     int    `json:"start"`
	End       int    `json:"end"`
	Signature string `json:"signature"`
}

type OpenAIThinkingBlock struct {
	Type         string      `json:"type"`
	Thinking     string      `json:"thinking,omitempty"`
	Signature    string      `json:"signature,omitempty"`
	Data         string      `json:"data,omitempty"`
	CacheControl interface{} `json:"cache_control,omitempty"`
}

type ContentBlock struct {
	Type       string     `json:"type"`
	Text       string     `json:"text,omitempty"`
	ImageURL   *ImageURL  `json:"image_url,omitempty"`
	InputAudio *AudioData `json:"input_audio,omitempty"`
	VideoURL   *VideoURL  `json:"video_url,omitempty"`
}

type ImageURL struct {
	URL string `json:"url"`
	// ReferenceType is a Gemini-only marker ("BASE_IMAGE", "MASK") this
	// router's own image-edit conversion adds for a model that supports it
	// (Nano Banana 3); never set by a real client. See
	// vertex.applyImageReferenceType.
	ReferenceType string `json:"reference_type,omitempty"`
	// MediaResolution sets this one input image's tokenization quality
	// (low/medium/high/ultra_high) — part.mediaResolution.level. May be set by
	// a real client, unlike ReferenceType.
	MediaResolution string `json:"media_resolution,omitempty"`
}

type AudioData struct {
	Data   string `json:"data"`             // base64-encoded audio data
	Format string `json:"format,omitempty"` // e.g., "wav", "mp3", "ogg"
}

type VideoURL struct {
	URL string `json:"url"`
}

// Response types

// OpenAIResponse represents OpenAI response format
type OpenAIResponse struct {
	ID                string         `json:"id"`
	Object            string         `json:"object"`
	Created           int64          `json:"created"`
	Model             string         `json:"model"`
	SystemFingerprint string         `json:"system_fingerprint,omitempty"`
	ServiceTier       string         `json:"service_tier,omitempty"`
	Choices           []OpenAIChoice `json:"choices"`
	Usage             *OpenAIUsage   `json:"usage,omitempty"`
}

type OpenAIChoice struct {
	Index        int                   `json:"index"`
	Message      OpenAIResponseMessage `json:"message"`
	FinishReason string                `json:"finish_reason"`
}

type OpenAIResponseMessage struct {
	Role             string           `json:"role"`
	Content          string           `json:"content"`
	ToolCalls        []OpenAIToolCall `json:"tool_calls,omitempty"`
	Refusal          string           `json:"refusal,omitempty"`
	ReasoningContent string           `json:"reasoning_content,omitempty"`
	Images           []ImageData      `json:"images,omitempty"` // custom extension for Gemini image responses
	// ThinkingBlocks carries Anthropic thinking/redacted_thinking blocks with their
	// signature/data and list index, for the client to echo back as
	// OpenAIMessage.ThinkingBlocks.
	ThinkingBlocks interface{} `json:"thinking_blocks,omitempty"`

	ProviderSpecificFields *MessageProviderFields `json:"provider_specific_fields,omitempty"`
}

type OpenAIToolCall struct {
	ID                     string                 `json:"id"`
	Type                   string                 `json:"type"`
	Function               OpenAIToolFunction     `json:"function"`
	ProviderSpecificFields map[string]interface{} `json:"provider_specific_fields,omitempty"`
}

type OpenAIToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ImageData struct {
	Type     string    `json:"type,omitempty"`
	Index    *int      `json:"index,omitempty"`
	B64JSON  string    `json:"b64_json,omitempty"`
	ImageURL *ImageURL `json:"image_url,omitempty"`
}

type TokenDetails struct {
	CachedTokens              int                        `json:"cached_tokens,omitempty"`
	CachedAudioTokens         int                        `json:"cached_audio_tokens,omitempty"`
	CacheCreationTokens       int                        `json:"cache_creation_tokens,omitempty"`
	CacheCreationTokenDetails *CacheCreationTokenDetails `json:"cache_creation_token_details,omitempty"`
	CacheWriteTokens          int                        `json:"cache_write_tokens,omitempty"`
	// CacheWriteTokensDetails is OpenAI's cache-write TTL breakdown under
	// prompt_cache_retention:"12h" (a 30-minute default and the 12-hour
	// retention). Distinct from CacheCreationTokenDetails (Anthropic's 5m/1h):
	// the TTL names are not interchangeable, and one request may carry both a
	// 30m and a 12h write at once, each priced at its own rate.
	CacheWriteTokensDetails *CacheWriteTokensDetails `json:"cache_write_tokens_details,omitempty"`
	// AlibabaCacheCreation carries Alibaba/Qwen's cache-creation TTL detail,
	// spelled cache_creation.ephemeral_5m_input_tokens (no _token_details
	// suffix) — distinct from CacheCreationTokenDetails above.
	AlibabaCacheCreation *CacheCreationTokenDetails `json:"cache_creation,omitempty"`
	AudioTokens          int                        `json:"audio_tokens,omitempty"`
	ImageTokens          int                        `json:"image_tokens,omitempty"`
	VideoTokens          int                        `json:"video_tokens,omitempty"`
	// CacheType is Alibaba/Qwen's explicit cache mode marker
	// (converter.CacheTypeExplicit, i.e. "ephemeral") from
	// prompt_tokens_details.cache_type.
	CacheType string `json:"cache_type,omitempty"`
	converterutil.CachingTokensExtension
	// InitialPromptTokens is the context the client sent when a generation ran
	// over several upstream requests; see converter.TokenUsage.InitialPromptTokens.
	InitialPromptTokens int `json:"initial_prompt_tokens,omitempty"`
}

// CacheWrite returns the cache-write total and its 5m / 1h split under any
// naming: cache_creation_tokens, cache_write_tokens, Alibaba's unsuffixed
// cache_creation, then Requesty's caching_tokens.
func (d *TokenDetails) CacheWrite() (total, fiveMinutes, oneHour int) {
	if d == nil {
		return 0, 0, 0
	}
	total = d.CacheCreationTokens
	if total == 0 {
		total = d.CacheWriteTokens
	}
	if d.CacheCreationTokenDetails != nil {
		fiveMinutes = d.CacheCreationTokenDetails.Ephemeral5mInputTokens
		oneHour = d.CacheCreationTokenDetails.Ephemeral1hInputTokens
	}
	if fiveMinutes == 0 && oneHour == 0 && d.AlibabaCacheCreation != nil {
		fiveMinutes = d.AlibabaCacheCreation.Ephemeral5mInputTokens
		oneHour = d.AlibabaCacheCreation.Ephemeral1hInputTokens
	}
	if total == 0 && fiveMinutes == 0 && oneHour == 0 {
		return d.CachingWrite()
	}
	if total == 0 {
		total = fiveMinutes + oneHour
	}
	return total, fiveMinutes, oneHour
}

// CacheCreationTokenDetails preserves Anthropic's cache-write TTL breakdown.
// The enclosing CacheCreationTokens remains the aggregate for compatibility.
type CacheCreationTokenDetails struct {
	Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
	Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
}

// CacheWriteTokensDetails is OpenAI's cache-write TTL breakdown for the
// 30-minute and 12-hour retentions (usage.prompt_tokens_details.
// cache_write_tokens_details). The 12h tier is priced above the 30m one, so
// the two are billed at their own rates rather than one rate by top TTL.
type CacheWriteTokensDetails struct {
	TTL30mTokens int `json:"ttl_30m_tokens,omitempty"`
	TTL12hTokens int `json:"ttl_12h_tokens,omitempty"`
}

type CompletionTokenDetails struct {
	AcceptedPredictionTokens int `json:"accepted_prediction_tokens,omitempty"`
	RejectedPredictionTokens int `json:"rejected_prediction_tokens,omitempty"`
	AudioTokens              int `json:"audio_tokens,omitempty"`
	ReasoningTokens          int `json:"reasoning_tokens,omitempty"`
	ImageTokens              int `json:"image_tokens,omitempty"`
}

type OpenAIUsage struct {
	PromptTokens            int                     `json:"prompt_tokens"`
	CompletionTokens        int                     `json:"completion_tokens"`
	TotalTokens             int                     `json:"total_tokens"`
	PromptTokensDetails     *TokenDetails           `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *CompletionTokenDetails `json:"completion_tokens_details,omitempty"`
	ServerToolUse           *ServerToolUseDetails   `json:"server_tool_use,omitempty"`
}

type ServerToolUseDetails struct {
	WebSearchRequests int `json:"web_search_requests,omitempty"`
}

// Streaming types

// OpenAIStreamingChunk represents OpenAI streaming response format
type OpenAIStreamingChunk struct {
	ID                string                  `json:"id"`
	Object            string                  `json:"object"`
	Created           int64                   `json:"created"`
	Model             string                  `json:"model"`
	SystemFingerprint string                  `json:"system_fingerprint,omitempty"`
	ServiceTier       string                  `json:"service_tier,omitempty"`
	Choices           []OpenAIStreamingChoice `json:"choices"`
	Usage             *OpenAIUsage            `json:"usage,omitempty"`
}

type OpenAIStreamingChoice struct {
	Index        int                      `json:"index"`
	Delta        OpenAIStreamingDelta     `json:"delta"`
	FinishReason *string                  `json:"finish_reason"`
	Logprobs     *OpenAIStreamingLogprobs `json:"logprobs,omitempty"`
	// Message carries choices[].message.annotations: some aggregators (e.g.
	// Requesty) inject url_citation annotations into an SSE chunk under
	// "message" instead of "delta".
	Message *OpenAIStreamingMessageAnnotations `json:"message,omitempty"`
}

// OpenAIStreamingMessageAnnotations is the non-standard choices[].message
// carrier described on OpenAIStreamingChoice.Message above.
type OpenAIStreamingMessageAnnotations struct {
	Annotations []json.RawMessage `json:"annotations,omitempty"`
}

// OpenAIStreamingLogprobs carries the per-chunk logprobs of one streaming
// choice: an OpenAI-compatible upstream with logprobs=true sends one content
// entry per token, in the same shape the non-stream response uses
// (bytes/logprob/token/top_logprobs). Kept as raw JSON so no provider field is
// dropped when the stream is reassembled into a single non-stream body.
type OpenAIStreamingLogprobs struct {
	Content []json.RawMessage `json:"content,omitempty"`
	Refusal json.RawMessage   `json:"refusal,omitempty"`
}

type OpenAIStreamingDelta struct {
	Role             string                    `json:"role,omitempty"`
	Content          string                    `json:"content,omitempty"`
	ToolCalls        []OpenAIStreamingToolCall `json:"tool_calls,omitempty"`
	Refusal          string                    `json:"refusal,omitempty"`
	ReasoningContent string                    `json:"reasoning_content,omitempty"`
	Images           []ImageData               `json:"images,omitempty"`
	ThinkingBlocks   interface{}               `json:"thinking_blocks,omitempty"` // see OpenAIResponseMessage.ThinkingBlocks
	// Annotations carries url_citation (and similar) entries an
	// OpenAI-compatible upstream streams on the delta, one or more per chunk,
	// in the same shape the non-stream message.annotations uses.
	Annotations []json.RawMessage `json:"annotations,omitempty"`

	ProviderSpecificFields *MessageProviderFields `json:"provider_specific_fields,omitempty"`
}

type OpenAIStreamingToolCall struct {
	Index                  int                          `json:"index"`
	ID                     string                       `json:"id,omitempty"`
	Type                   string                       `json:"type,omitempty"`
	Function               *OpenAIStreamingToolFunction `json:"function,omitempty"`
	ProviderSpecificFields map[string]interface{}       `json:"provider_specific_fields,omitempty"`
}

type OpenAIStreamingToolFunction struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

// Image generation types

// OpenAIImageRequest represents OpenAI image generation request
type OpenAIImageRequest struct {
	Model             string   `json:"model"`
	Prompt            string   `json:"prompt"`
	N                 *int     `json:"n,omitempty"`
	Temperature       *float64 `json:"temperature,omitempty"`
	TopP              *float64 `json:"top_p,omitempty"`
	Seed              *int64   `json:"seed,omitempty"`
	Size              string   `json:"size,omitempty"`
	Quality           string   `json:"quality,omitempty"`
	ResponseFormat    string   `json:"response_format,omitempty"`
	Style             string   `json:"style,omitempty"`
	User              string   `json:"user,omitempty"`
	Background        string   `json:"background,omitempty"`         // gpt-image-1
	Moderation        string   `json:"moderation,omitempty"`         // gpt-image-1
	OutputCompression int      `json:"output_compression,omitempty"` // gpt-image-1
	OutputFormat      string   `json:"output_format,omitempty"`      // gpt-image-1
}

type OpenAIImageData struct {
	B64JSON       string `json:"b64_json,omitempty"`
	URL           string `json:"url,omitempty"`
	RevisedPrompt string `json:"revised_prompt,omitempty"`
	// MediaType is this image's actual format (image/png, image/jpeg,
	// image/svg+xml): without it a client cannot tell PNG from JPEG, or the
	// SVG_LAYERING task's SVG from its PNG preview. Gemini-only; set to "" (so
	// omitted) for every other provider's response, unchanged from before.
	MediaType string `json:"media_type,omitempty"`
}

// OpenAIImageInputTokenDetails breaks down input token counts for image API responses.
type OpenAIImageInputTokenDetails struct {
	TextTokens  int `json:"text_tokens"`
	ImageTokens int `json:"image_tokens"`
}

type OpenAIImageOutputTokenDetails struct {
	ImageTokens int `json:"image_tokens"`
	// ReasoningTokens are thinking tokens, included in output_tokens.
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

// OpenAIImageUsage is the usage format for the images API (gpt-image-1 style),
// distinct from the chat-completions OpenAIUsage.
type OpenAIImageUsage struct {
	InputTokens         int                            `json:"input_tokens"`
	InputTokensDetails  OpenAIImageInputTokenDetails   `json:"input_tokens_details"`
	OutputTokens        int                            `json:"output_tokens"`
	OutputTokensDetails *OpenAIImageOutputTokenDetails `json:"output_tokens_details,omitempty"`
	TotalTokens         int                            `json:"total_tokens"`
}

// OpenAIImageResponse represents OpenAI image response
type OpenAIImageResponse struct {
	Created int64             `json:"created"`
	Data    []OpenAIImageData `json:"data"`
	Model   string            `json:"model,omitempty"`
	Usage   *OpenAIImageUsage `json:"usage,omitempty"`
	// OutputFormat mirrors gpt-image-1's response field: the format of every
	// image in Data, when they all share one (Gemini-only; empty for every
	// other provider, same as before).
	OutputFormat string `json:"output_format,omitempty"`
}

// Embedding types

// OpenAIEmbeddingRequest represents OpenAI embeddings request
type OpenAIEmbeddingRequest struct {
	Input          interface{} `json:"input"` // string | []string | []int | [][]int
	Model          string      `json:"model"`
	EncodingFormat string      `json:"encoding_format,omitempty"` // "float" | "base64"
	Dimensions     *int        `json:"dimensions,omitempty"`
	User           string      `json:"user,omitempty"`
}

// OpenAIEmbeddingResponse represents OpenAI embeddings response
type OpenAIEmbeddingResponse struct {
	Object string                `json:"object"` // "list"
	Data   []OpenAIEmbeddingData `json:"data"`
	Model  string                `json:"model"`
	Usage  OpenAIEmbeddingUsage  `json:"usage"`
}

type OpenAIEmbeddingData struct {
	Object    string    `json:"object"` // "embedding"
	Index     int       `json:"index"`
	Embedding []float64 `json:"embedding"`
}

type OpenAIEmbeddingUsage struct {
	PromptTokens        int                           `json:"prompt_tokens"`
	TotalTokens         int                           `json:"total_tokens"`
	PromptTokensDetails *OpenAIEmbeddingPromptDetails `json:"prompt_tokens_details,omitempty"`
}

// OpenAIEmbeddingPromptDetails breaks the embedding prompt down by modality
// (an extension to the OpenAI shape, mirroring chat prompt_tokens_details).
// Image, audio and video tokens are part of PromptTokens, so billing prices
// them at their own rates and only the remainder at the text rate.
type OpenAIEmbeddingPromptDetails struct {
	TextTokens  int `json:"text_tokens,omitempty"`
	ImageTokens int `json:"image_tokens,omitempty"`
	AudioTokens int `json:"audio_tokens,omitempty"`
	VideoTokens int `json:"video_tokens,omitempty"`
}

// GeminiThinkingOptions are the native Gemini controls accepted through the OpenAI SDKs.
type GeminiThinkingOptions struct {
	ThinkingBudget      interface{}            `json:"thinking_budget,omitempty"` // Gemini-style thinking budget: int (tokens) or -1 (dynamic)
	ThinkingLevel       string                 `json:"thinking_level,omitempty"`  // Gemini-style thinking level: "low"/"medium"/"high"
	ThinkingLevelCamel  string                 `json:"thinkingLevel,omitempty"`   // Gemini's camelCase spelling of thinking_level
	ThinkingConfig      map[string]interface{} `json:"thinking_config,omitempty"` // Gemini-native thinking config
	ThinkingConfigCamel map[string]interface{} `json:"thinkingConfig,omitempty"`  // Gemini's camelCase spelling of thinking_config
	ThinkingBudgetCamel interface{}            `json:"thinkingBudget,omitempty"`
}
