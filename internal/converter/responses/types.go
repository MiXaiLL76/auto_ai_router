package responses

import (
	"encoding/json"
	"reflect"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// ===== Request Types =====

// Request represents an OpenAI Responses API request.
type Request struct {
	Model        string      `json:"model"`
	Input        interface{} `json:"input"`                  // string | []InputItem
	Instructions interface{} `json:"instructions,omitempty"` // string | nil
	// MediaResolution is the Gemini request-level media resolution override
	// (low/medium/high): generationConfig.mediaResolution, the same field Chat
	// and Images accept. Only models whose profile supports it act on it.
	MediaResolution      string            `json:"media_resolution,omitempty"`
	MaxOutputTokens      *int              `json:"max_output_tokens,omitempty"`
	MaxToolCalls         *int              `json:"max_tool_calls,omitempty"`
	Temperature          *float64          `json:"temperature,omitempty"`
	TopP                 *float64          `json:"top_p,omitempty"`
	PresencePenalty      *float64          `json:"presence_penalty,omitempty"`
	FrequencyPenalty     *float64          `json:"frequency_penalty,omitempty"`
	TopLogprobs          *int              `json:"top_logprobs,omitempty"`
	Stop                 interface{}       `json:"stop,omitempty"` // string | []string
	Stream               bool              `json:"stream,omitempty"`
	StreamOptions        interface{}       `json:"stream_options,omitempty"`
	Background           bool              `json:"background,omitempty"`
	Tools                []Tool            `json:"tools,omitempty"`
	ToolChoice           interface{}       `json:"tool_choice,omitempty"`
	Reasoning            *Reasoning        `json:"reasoning,omitempty"`
	Text                 *TextConfig       `json:"text,omitempty"`
	Metadata             map[string]string `json:"metadata,omitempty"`
	Conversation         interface{}       `json:"conversation,omitempty"`
	Include              []string          `json:"include,omitempty"`
	Truncation           string            `json:"truncation,omitempty"`
	SafetyIdentifier     string            `json:"safety_identifier,omitempty"`
	Store                *bool             `json:"store,omitempty"`
	PreviousResponseID   string            `json:"previous_response_id,omitempty"`
	ParallelToolCalls    *bool             `json:"parallel_tool_calls,omitempty"`
	User                 string            `json:"user,omitempty"`
	PromptCacheKey       string            `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention string            `json:"prompt_cache_retention,omitempty"`
}

// InputMessage represents a message input item.
type InputMessage struct {
	Type    string      `json:"type,omitempty"` // "message" (may be omitted for EasyInputMessage)
	Role    string      `json:"role"`
	Content interface{} `json:"content"` // string | []ContentPart
}

// InputFunctionCall represents a function_call input item.
type InputFunctionCall struct {
	Type      string `json:"type"` // "function_call"
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// InputFunctionCallOutput represents a function_call_output input item.
type InputFunctionCallOutput struct {
	Type   string `json:"type"` // "function_call_output"
	CallID string `json:"call_id"`
	Output string `json:"output"`
}

// ===== Content Part Types =====

// ContentPart represents a content item within an input message.
// Type determines which fields are populated.
type ContentPart struct {
	Type string `json:"type"` // "input_text", "input_image", "input_audio", "input_file"

	// input_text
	Text string `json:"text,omitempty"`

	// input_image
	ImageURL interface{} `json:"image_url,omitempty"` // string or {url, detail}
	FileID   string      `json:"file_id,omitempty"`
	Detail   string      `json:"detail,omitempty"`

	// input_audio
	Data   string `json:"data,omitempty"`   // base64 audio
	Format string `json:"format,omitempty"` // audio format

	// input_file
	Filename string `json:"filename,omitempty"`
	FileURL  string `json:"file_url,omitempty"`
}

// OutputContent represents a content item within an output message item.
// Type determines which fields are populated.
type OutputContent struct {
	ThoughtSignature string `json:"thought_signature,omitempty"`
	Type             string `json:"type"` // "output_text", "output_refusal", "refusal", "reasoning_text", "summary_text", "text"

	// output_text, reasoning_text, summary_text, text
	Text string `json:"text,omitempty"`

	// output_refusal / refusal
	Refusal string `json:"refusal,omitempty"`

	// output_text: annotation citations (present but may be empty)
	Annotations []Annotation `json:"annotations,omitempty"`

	// output_text: per-token log probabilities (optional, included when top_logprobs requested)
	Logprobs interface{} `json:"logprobs,omitempty"`
}

// MarshalJSON keeps output_text.annotations present even when the list is empty.
// The Responses API returns an empty array for output_text annotations rather than
// omitting the field, so preserve that on round-trip.
func (o OutputContent) MarshalJSON() ([]byte, error) {
	raw := map[string]interface{}{
		"type": o.Type,
	}
	if o.Type == "output_text" {
		// Always include "text" for output_text — omitting it causes Python SDK to
		// parse the attribute as None instead of "", triggering TypeError in .join().
		raw["text"] = o.Text
		if o.ThoughtSignature != "" {
			raw["thought_signature"] = o.ThoughtSignature
		}
		if o.Annotations == nil {
			raw["annotations"] = []Annotation{}
		} else {
			raw["annotations"] = o.Annotations
		}
	} else {
		if o.Text != "" {
			raw["text"] = o.Text
		}
		if len(o.Annotations) > 0 {
			raw["annotations"] = o.Annotations
		}
	}
	if o.Refusal != "" {
		raw["refusal"] = o.Refusal
	}
	if o.Logprobs != nil {
		raw["logprobs"] = o.Logprobs
	}
	return json.Marshal(raw)
}

// ===== Annotation Types =====

// Annotation is a union of annotation types attached to output text spans.
// Type is one of "file_citation", "url_citation", "container_file_citation".
type Annotation struct {
	Type string `json:"type"`

	// file_citation, container_file_citation
	FileID   string `json:"file_id,omitempty"`
	Filename string `json:"filename,omitempty"`

	// file_citation
	Index int `json:"index,omitempty"`

	// url_citation
	URL   string `json:"url,omitempty"`
	Title string `json:"title,omitempty"`

	// url_citation, container_file_citation
	StartIndex int `json:"start_index,omitempty"`
	EndIndex   int `json:"end_index,omitempty"`

	// container_file_citation
	ContainerID string `json:"container_id,omitempty"`
}

// ===== Tool Types =====

// Tool represents a tool available to the model (flat Responses API format).
// Type determines which additional fields are populated.
type Tool struct {
	Type string `json:"type"` // "function", "web_search_preview", "web_search_preview_2025_03_11",
	// "file_search", "computer_use_preview", "code_interpreter",
	// "image_generation", "mcp", "local_shell", "bash", "custom"

	// function
	Name        string      `json:"name,omitempty"`
	Description string      `json:"description,omitempty"`
	Parameters  interface{} `json:"parameters,omitempty"`
	Strict      *bool       `json:"strict,omitempty"`

	// web_search_preview
	UserLocation      interface{} `json:"user_location,omitempty"`
	SearchContextSize string      `json:"search_context_size,omitempty"`
	// Gemini-only search types (see vertex.GoogleSearchTypes).
	SearchTypes interface{} `json:"search_types,omitempty"`

	// Anthropic-specific web_search restriction fields, carried through as-is
	// for a Responses-shaped request that targets an Anthropic backend (see
	// anthropicresponses.responsesToolsToAnthropic). No equivalent in OpenAI's
	// own Responses API web_search_preview schema.
	MaxUses        *int        `json:"max_uses,omitempty"`
	AllowedDomains interface{} `json:"allowed_domains,omitempty"`
	BlockedDomains interface{} `json:"blocked_domains,omitempty"`
	CacheControl   interface{} `json:"cache_control,omitempty"`

	// file_search
	VectorStoreIDs []string    `json:"vector_store_ids,omitempty"`
	MaxNumResults  *int        `json:"max_num_results,omitempty"`
	RankingOptions interface{} `json:"ranking_options,omitempty"`
	Filters        interface{} `json:"filters,omitempty"`

	// computer_use_preview
	Environment   string `json:"environment,omitempty"`
	DisplayWidth  *int   `json:"display_width,omitempty"`
	DisplayHeight *int   `json:"display_height,omitempty"`

	// code_interpreter
	Container interface{} `json:"container,omitempty"`

	// image_generation: the image model. OpenAI names the one it used here in
	// its answer. Untyped for the same reason as Size.
	Model interface{} `json:"model,omitempty"`

	// image_generation: "1024x1536", "auto", ... Untyped, so that a value of another
	// type fails no request; only the Gemini route reads it (a string).
	Size interface{} `json:"size,omitempty"`
	// image_generation, Nano Banana 3 only: background (auto/opaque/transparent),
	// output_format (png/jpeg), output_compression (0-100, JPEG on Vertex only)
	// and task (upscale/svg_layering, Gemini-only, no OpenAI equivalent). Untyped
	// for the same reason as Size; only the Gemini route reads them.
	Background        interface{} `json:"background,omitempty"`
	OutputFormat      interface{} `json:"output_format,omitempty"`
	OutputCompression interface{} `json:"output_compression,omitempty"`
	Task              interface{} `json:"task,omitempty"`

	// mcp
	ServerLabel     string      `json:"server_label,omitempty"`
	ServerURL       string      `json:"server_url,omitempty"`
	Headers         interface{} `json:"headers,omitempty"`
	AllowedTools    interface{} `json:"allowed_tools,omitempty"`
	RequireApproval interface{} `json:"require_approval,omitempty"`
}

// ===== Reasoning =====

// Reasoning represents reasoning configuration.
type Reasoning struct {
	Effort          string `json:"effort,omitempty"` // "low","medium","high","none"
	Summary         string `json:"summary,omitempty"`
	GenerateSummary string `json:"generate_summary,omitempty"` // deprecated alias for Summary
}

// ===== Text Config =====

// TextConfig represents text output configuration in a request.
type TextConfig struct {
	Format    interface{} `json:"format,omitempty"` // {type:"text"} | {type:"json_schema",...} | {type:"json_object"}
	Verbosity string      `json:"verbosity,omitempty"`
}

// ===== Usage Types =====

// Usage represents token usage in a Responses API response.
type Usage struct {
	InputTokens         int                   `json:"input_tokens"`
	OutputTokens        int                   `json:"output_tokens"`
	TotalTokens         int                   `json:"total_tokens"`
	InputTokensDetails  InputDetails          `json:"input_tokens_details"`
	OutputTokensDetails OutputDetails         `json:"output_tokens_details"`
	ServerToolUse       *ServerToolUseDetails `json:"server_tool_use,omitempty"`
	// Provider usage extensions are kept verbatim so re-encoding a passthrough
	// response does not drop the built-in tool counters a downstream hop bills.
	converterutil.ToolUsageExtensions
}

type ServerToolUseDetails struct {
	WebSearchRequests int `json:"web_search_requests,omitempty"`
	// DeepSeek native server tool counters (free: tokens only).
	ToolSearch      int `json:"tool_search,omitempty"`
	ToolFetch       int `json:"tool_fetch,omitempty"`
	ToolImageSearch int `json:"tool_image_search,omitempty"`
}

// InputDetails represents a breakdown of input token usage.
type InputDetails struct {
	CachedTokens              int                        `json:"cached_tokens"`
	CachedAudioTokens         int                        `json:"cached_audio_tokens,omitempty"`
	CacheCreationTokens       int                        `json:"cache_creation_tokens,omitempty"` // extension: prompt cache writes
	CacheWriteTokens          int                        `json:"cache_write_tokens,omitempty"`    // extension: OpenAI/Azure name for the same counter
	CacheWriteTokensDetails   *CacheWriteTokensDetails   `json:"cache_write_tokens_details,omitempty"`
	CacheCreationTokenDetails *CacheCreationTokenDetails `json:"cache_creation_token_details,omitempty"`
	AudioTokens               int                        `json:"audio_tokens,omitempty"` // extension: audio input tokens
	// CacheType is Alibaba's explicit cache mode marker ("ephemeral") from
	// prompt_tokens_details.cache_type; see converter.TokenUsage.CacheType.
	CacheType string `json:"cache_type,omitempty"`
	// InitialPromptTokens is the context the client sent when a generation ran
	// over several upstream requests; see converter.TokenUsage.InitialPromptTokens.
	InitialPromptTokens int `json:"initial_prompt_tokens,omitempty"`
}

// CacheCreationTokenDetails preserves Anthropic's cache-write TTL breakdown.
type CacheCreationTokenDetails struct {
	Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
	Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
}

// CacheWriteTokensDetails is OpenAI's cache-write TTL breakdown for the
// 30-minute and 12-hour retentions (cache_write_tokens_details), the latter
// priced above the former.
//
// Alibaba's Qwen4 models report their explicit cache's split in the same
// object, under the two TTLs its own cache has: ttl_5m_tokens (the default
// five-minute write) and ttl_1h_tokens (the one-hour write, priced above the
// former). They are the tiers Anthropic calls 5m and 1h.
type CacheWriteTokensDetails struct {
	TTL30mTokens int `json:"ttl_30m_tokens,omitempty"`
	TTL12hTokens int `json:"ttl_12h_tokens,omitempty"`
	TTL5mTokens  int `json:"ttl_5m_tokens,omitempty"`
	TTL1hTokens  int `json:"ttl_1h_tokens,omitempty"`
}

// OutputDetails represents a breakdown of output token usage.
type OutputDetails struct {
	ReasoningTokens int `json:"reasoning_tokens"`
	AudioTokens     int `json:"audio_tokens,omitempty"` // extension: audio output tokens
	ImageTokens     int `json:"image_tokens,omitempty"` // extension: generated image/video tokens
}

// ===== Incomplete Details =====

// IncompleteDetails holds the reason a response was not fully completed.
type IncompleteDetails struct {
	Reason string `json:"reason"`
}

// ===== Output Item Types =====

// OutputItem represents any item in the output (or echoed input) array.
// The Type field acts as a discriminator; only fields relevant to that type are populated.
//
// Supported types:
//
//	message, function_call, function_call_output,
//	web_search_call, file_search_call, image_generation_call,
//	code_interpreter_call, computer_call, computer_call_output,
//	reasoning, compaction,
//	local_shell_call, local_shell_call_output,
//	function_shell_call, function_shell_call_output,
//	apply_patch_tool_call, apply_patch_tool_call_output,
//	mcp_list_tools, mcp_approval_request, mcp_approval_response, mcp_tool_call,
//	custom_tool_call, custom_tool_call_output
type OutputItem struct {
	Type   string `json:"type"`
	ID     string `json:"id,omitempty"`
	Status string `json:"status,omitempty"`

	// message: role, content, phase
	Role    string          `json:"role,omitempty"`
	Content []OutputContent `json:"content,omitempty"`
	Phase   string          `json:"phase,omitempty"` // "commentary" | "final_answer"

	// reasoning: content (reasoning text) + summary + encrypted_content
	Summary          []OutputContent `json:"summary,omitempty"`
	EncryptedContent string          `json:"encrypted_content,omitempty"`

	// function_call, computer_call, custom_tool_call: call_id + name + arguments
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`

	// actor that created the item (function_call, web_search_call, image_generation_call, etc.)
	CreatedBy string `json:"created_by,omitempty"`

	// function_call_output, custom_tool_call_output, local_shell_call_output
	Output interface{} `json:"output,omitempty"`

	// web_search_call, computer_call, local_shell_call, function_shell_call: action (discriminated)
	Action interface{} `json:"action,omitempty"`
	// DeepSeek's web_search_call extensions: kind (search, deep_search, read_link,
	// image_search, deep_image_search), page {url, title, published_at} and the
	// encrypted page signature a multi-turn reply passes back.
	Kind      string      `json:"kind,omitempty"`
	Page      interface{} `json:"page,omitempty"`
	Signature string      `json:"signature,omitempty"`

	// code_interpreter_call
	ContainerID string      `json:"container_id,omitempty"`
	Code        interface{} `json:"code,omitempty"`    // string | null
	Outputs     interface{} `json:"outputs,omitempty"` // []CodeInterpreterOutput | null

	// file_search_call
	Queries []string    `json:"queries,omitempty"`
	Results interface{} `json:"results,omitempty"` // []FileSearchResult | null

	// image_generation_call
	Result          string `json:"result,omitempty"` // base64-encoded image
	RevisedPrompt   string `json:"revised_prompt,omitempty"`
	ImageSize       string `json:"size,omitempty"`
	ImageQuality    string `json:"quality,omitempty"`
	ImageBackground string `json:"background,omitempty"`
	OutputFormat    string `json:"output_format,omitempty"`

	// computer_call: pending safety checks before execution
	PendingSafetyChecks []interface{} `json:"pending_safety_checks,omitempty"`

	// computer_call_output: screenshot URL after action
	CurrentURL string `json:"current_url,omitempty"`

	// mcp_tool_call
	ServerLabel string      `json:"server_label,omitempty"`
	Error       interface{} `json:"error,omitempty"` // MCPError | null

	// mcp_approval_request / mcp_approval_response
	ApprovalRequestID string `json:"approval_request_id,omitempty"`

	// apply_patch_tool_call: patch operation (discriminated: create/delete/update file)
	Operation interface{} `json:"operation,omitempty"`

	// custom_tool_call: JSON input to the custom tool
	Input interface{} `json:"input,omitempty"`

	// Extra holds fields this struct does not model, keyed by JSON name --
	// e.g. the video history items video_metadata_call / video_read_call and
	// their *_output forms (execution, video_id/file_id, start_seconds,
	// end_seconds, frames, modalities, compression, ...). They are decoded
	// verbatim and re-emitted on encode, so a stored response replayed as
	// history reaches the next turn unchanged.
	Extra map[string]json.RawMessage `json:"-"`

	// decoded is the JSON the item was decoded from, kept only for the item
	// types outputToInputItems replays verbatim (rawItem) -- video_* calls and
	// other unmodelled items. Modeled items are rebuilt from their fields, so
	// their raw bytes are not kept twice.
	decoded json.RawMessage
}

// outputItemModeledTypes are the item types outputToInputItems knows how to
// rebuild from OutputItem's fields. Anything else is replayed from its
// decoded JSON (rawItem).
var outputItemModeledTypes = map[string]struct{}{
	"message":               {},
	"function_call":         {},
	"reasoning":             {},
	"computer_call":         {},
	"computer_call_output":  {},
	"web_search_call":       {},
	"code_interpreter_call": {},
	"file_search_call":      {},
	"image_generation_call": {},
	"mcp_tool_call":         {},
	"local_shell_call":      {},
	"compaction":            {},
}

// outputItemKnownKeys is the set of JSON keys OutputItem's own fields decode.
var outputItemKnownKeys = func() map[string]struct{} {
	keys := make(map[string]struct{})
	t := reflect.TypeOf(OutputItem{})
	for i := 0; i < t.NumField(); i++ {
		name, _, _ := strings.Cut(t.Field(i).Tag.Get("json"), ",")
		if name == "" || name == "-" {
			continue
		}
		keys[name] = struct{}{}
	}
	return keys
}()

// UnmarshalJSON decodes the modelled fields and keeps every other key in Extra,
// so unknown item types (video_metadata_call, video_read_call, ...) survive a
// decode/encode round trip.
func (o *OutputItem) UnmarshalJSON(data []byte) error {
	type plain OutputItem
	var decoded plain
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	*o = OutputItem(decoded)
	if _, modeled := outputItemModeledTypes[o.Type]; !modeled {
		o.decoded = append(json.RawMessage(nil), data...)
	}

	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	for key, value := range fields {
		if _, known := outputItemKnownKeys[key]; known {
			continue
		}
		if o.Extra == nil {
			o.Extra = make(map[string]json.RawMessage)
		}
		o.Extra[key] = append(json.RawMessage(nil), value...)
	}
	return nil
}

// MarshalJSON keeps "summary":[] on a reasoning item with no summary (one carrying
// only encrypted_content): the schema requires the list, and strict clients such as
// Codex drop a reasoning item without it. Fields kept in Extra are merged back in.
func (o OutputItem) MarshalJSON() ([]byte, error) {
	type plain OutputItem
	if len(o.Extra) == 0 {
		if o.Type != "reasoning" || len(o.Summary) > 0 {
			return json.Marshal(plain(o))
		}
		return json.Marshal(struct {
			plain
			Summary []OutputContent `json:"summary"`
		}{plain(o), []OutputContent{}})
	}
	base, err := json.Marshal(plain(o))
	if err != nil {
		return nil, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(base, &fields); err != nil {
		return nil, err
	}
	if o.Type == "reasoning" && len(o.Summary) == 0 {
		fields["summary"] = json.RawMessage("[]")
	}
	for key, value := range o.Extra {
		if _, exists := fields[key]; !exists {
			fields[key] = value
		}
	}
	return json.Marshal(fields)
}

// rawItem returns the item for replay in a history input array: the original
// JSON when the item was decoded, else the item encoded from its fields.
// ok is false for an empty item with nothing to replay.
func (o OutputItem) rawItem() (interface{}, bool) {
	if len(o.decoded) > 0 {
		return o.decoded, true
	}
	if o.Type == "" && len(o.Extra) == 0 {
		return nil, false
	}
	encoded, err := o.MarshalJSON()
	if err != nil {
		return nil, false
	}
	return json.RawMessage(encoded), true
}

// ===== Response Types =====

// Response represents an OpenAI Responses API response object.
type Response struct {
	// Always-present identifier fields
	ID        string `json:"id"`
	Object    string `json:"object"` // "response"
	CreatedAt int64  `json:"created_at"`
	Model     string `json:"model"`
	Status    string `json:"status"` // "completed","failed","incomplete","in_progress","cancelled","queued"

	// StreamCut is set on the Response a provider stream converter hands to
	// its onComplete callback when the provider's stream ended (cleanly, no
	// read error) before its terminal event: the Response holds only what
	// arrived, whatever Status says. A caller that owes its client the whole
	// answer (force_stream_for_ttft) must fail the attempt. Never serialized.
	StreamCut bool `json:"-"`

	// Nullable required fields
	CompletedAt        *int64             `json:"completed_at"`
	IncompleteDetails  *IncompleteDetails `json:"incomplete_details"`
	PreviousResponseID interface{}        `json:"previous_response_id"` // null | string
	Instructions       interface{}        `json:"instructions"`         // null | string
	Error              interface{}        `json:"error"`                // null | error object
	Usage              *Usage             `json:"usage"`
	MaxOutputTokens    *int               `json:"max_output_tokens"`
	Reasoning          interface{}        `json:"reasoning"` // null | {effort, summary}
	User               interface{}        `json:"user,omitempty"`
	SafetyIdentifier   interface{}        `json:"safety_identifier"`
	PromptCacheKey     interface{}        `json:"prompt_cache_key"`

	// Required array / object fields (never null, may be empty)
	Output   []OutputItem      `json:"output"`
	Tools    []Tool            `json:"tools"`
	Metadata map[string]string `json:"metadata"`

	// Required boolean fields
	ParallelToolCalls bool `json:"parallel_tool_calls"`
	Store             bool `json:"store"`
	Background        bool `json:"background"`

	// Required numeric fields (schema requires them even when zero)
	PresencePenalty  float64 `json:"presence_penalty"`
	FrequencyPenalty float64 `json:"frequency_penalty"`
	TopLogprobs      int     `json:"top_logprobs"`

	// Required nullable numeric fields
	Temperature *float64 `json:"temperature"`
	TopP        *float64 `json:"top_p"`

	// Required string fields (schema requires presence)
	Truncation  string `json:"truncation,omitempty"`
	ServiceTier string `json:"service_tier,omitempty"`

	// Tool choice (always present in real responses)
	ToolChoice interface{} `json:"tool_choice,omitempty"`

	// Text config echoed from request
	Text interface{} `json:"text,omitempty"` // {format: {type: "text"|"json_schema"|"json_object"}}

	// Required-nullable fields (must be present in JSON even when null)
	MaxToolCalls *int `json:"max_tool_calls"`

	// Input items echo (populated when include=["input_items"] is requested)
	Input []OutputItem `json:"input,omitempty"`

	// Follow-up response IDs (populated when include=["next_response_ids"] is requested)
	NextResponseIDs []string `json:"next_response_ids,omitempty"`

	// Billing / cache / conversation metadata
	CostToken            string      `json:"cost_token,omitempty"`
	Conversation         interface{} `json:"conversation,omitempty"`
	ContextEdits         interface{} `json:"context_edits,omitempty"`
	PromptCacheRetention interface{} `json:"prompt_cache_retention,omitempty"`
	Billing              interface{} `json:"billing,omitempty"`
	// ToolUsage is OpenAI's meter for hosted tools (image_gen tokens, web_search
	// requests), outside usage. Kept as sent: a re-encode keeps it, and its
	// counts reach the billing hop without a round trip through float64.
	ToolUsage json.RawMessage `json:"tool_usage,omitempty"`
}

// CompactResource represents the response from POST /v1/responses/compact.
type CompactResource struct {
	ID        string       `json:"id"`
	Object    string       `json:"object"` // "response.compaction"
	Output    []OutputItem `json:"output"`
	CreatedAt int64        `json:"created_at"`
	Usage     *Usage       `json:"usage"`
}
