package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	promanutils "github.com/mixaill76/auto_ai_router/internal/converter/proman/utils"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/loopgate"
	"github.com/mixaill76/auto_ai_router/internal/proxy/modelutils"
	"github.com/mixaill76/auto_ai_router/internal/sse"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

// streamChunkWriteTimeout is the per-chunk write deadline for streaming responses.
// If no data flows for this duration, the connection is terminated.
const streamChunkWriteTimeout = 60 * time.Second

// StreamDrainTimeout caps how long we wait for the upstream to finish after a
// client disconnects. The provider charges for the full generation regardless,
// so we keep reading to capture the real usage chunk. Exported because the
// server's shutdown grace for cancelled requests has to outlast it.
const StreamDrainTimeout = 60 * time.Second

// streamTTFTDetectionLimit caps how many bytes streamToClient accumulates while
// looking for the first real content delta (for CompletionStartTime/ttft_ms).
// Streams that never produce a detectable content delta within this many bytes
// (error-only or keep-alive-only streams) stop being scanned; CompletionStartTime
// stays zero, matching existing "never reached" semantics.
const streamTTFTDetectionLimit = 64 * 1024

// streamInitialCommitBufferLimit bounds how much of a successful upstream SSE
// response we hold before committing downstream headers. This small preflight
// window lets an immediate terminal SSE error (for example response.failed with
// rate_limit_exceeded) become a real HTTP error status instead of an HTTP 200
// stream whose first body event is failure.
const streamInitialCommitBufferLimit = 64 * 1024

// streamFirstTokenBufferLimit bounds how much of a successful upstream SSE
// response the first-token peek holds before committing and handing the stream
// downstream. It is deliberately larger than streamInitialCommitBufferLimit:
// the commit gate only has to hold one opening frame, while a legitimate
// Responses/Messages preamble (lifecycle events, echoed config, tool schemas)
// can exceed 64 KiB before the first generated token. Hitting this cap
// abandons the rest of the first-token budget -- a bounded-memory trade-off
// the caller logs, so it is never silent.
const streamFirstTokenBufferLimit = 256 * 1024

// ttftScanState incrementally scans SSE lines for the first detectable content
// delta, byte-for-byte equivalent to calling extractCompletionDeltaText on the
// whole buffer accumulated so far after every Read — but each byte is scanned
// exactly once (as part of the line it completes) instead of once per Read,
// which made the old approach O(n²) in the bytes accumulated before a match.
// A line can only ever contain a complete JSON payload once its trailing
// newline has arrived, so deferring extraction until then loses no matches
// extractCompletionDeltaText could have found on a still-partial line — for
// real SSE framing (every current caller feeds streamToClient real "data:
// ...\n\n" events). This is NOT a universal guarantee: a hypothetical stream
// whose final content line never terminates with '\n' would leave that line
// stuck in s.pending forever, and TTFT would never be stamped for it. Narrow
// in practice (only the CompletionStartTime metric is affected — no
// correctness/billing impact — and no current caller produces such a
// stream), but worth knowing before reusing this pattern somewhere newline
// termination isn't guaranteed.
type ttftScanState struct {
	pending []byte
	total   int
}

// observe feeds a newly read chunk into the scan and reports whether a
// detectable content delta was found. total tracks cumulative bytes observed
// (not just the still-unprocessed tail in pending) so streamTTFTDetectionLimit
// keeps its original "give up after this many bytes with no match" meaning.
func (s *ttftScanState) observe(chunk []byte) bool {
	s.total += len(chunk)
	s.pending = append(s.pending, chunk...)
	for {
		idx := bytes.IndexByte(s.pending, '\n')
		if idx < 0 {
			break
		}
		line := s.pending[:idx]
		s.pending = s.pending[idx+1:]
		if extractCompletionDeltaText(line) != "" {
			return true
		}
	}
	return false
}

// streamFlushCoalesceWindow throttles how often streamToClient calls Flush().
// Profiled under concurrent streaming load: a Flush() (and the write syscall
// behind it) on every single upstream Read is a dominant CPU cost at high
// concurrency. 10ms is well under human-perceptible inter-token latency, so
// coalescing flushes within that window costs nothing on the "feels live"
// front while cutting syscall volume whenever reads arrive in a burst (e.g.
// providers/mocks that batch several SSE frames per write). The very first
// flush always fires immediately (TTFT accuracy), and every write is
// guaranteed to be flushed by the time streamToClient returns (see
// flushPending in that function — no buffered bytes are ever left behind at
// stream end). That guarantee does NOT extend to a live mid-stream pause: a
// chunk written just before the reader blocks on the next upstream Read can
// still sit unflushed for the whole pause, since nothing outside the read
// loop can force a flush — see TestStreamToClient_FlushesTailOnMidStreamPause.
const streamFlushCoalesceWindow = 10 * time.Millisecond

var streamBufPool = sync.Pool{
	New: func() any {
		buf := make([]byte, 8192)
		return &buf
	},
}

// StreamUsageInfo holds extracted usage information from streaming responses.
// It provides a unified structure for token counts across all providers.
// Not all fields will be populated; some providers don't report certain metrics.
type StreamUsageInfo struct {
	PromptTokens int // May be 0 if not provided in streaming response
	// PromptTokensPresent and CompletionTokensPresent tell "the provider reported
	// this field as zero" apart from "the provider did not report it at all". The
	// value alone cannot: finalizeStreamingLog has to choose between trusting a
	// genuine zero (an empty answer) and falling back to a local estimate (usage
	// that never arrived), and those two cases both read as 0.
	PromptTokensPresent      bool
	CompletionTokens         int
	CompletionTokensPresent  bool
	CachedTokens             int // Tokens from cached prompt content (prompt_caching feature)
	CachedAudioTokens        int // Cached prompt tokens whose modality is audio
	AudioInputTokens         int // Audio tokens in the request
	AudioOutputTokens        int // Audio tokens in the response
	ImageTokens              int // Input image tokens (if reported)
	VideoInputTokens         int // Input video tokens (if reported)
	OutputImageTokens        int // Output image/video tokens (if reported)
	ReasoningTokens          int // Reasoning/thoughts tokens (output)
	AcceptedPredictionTokens int
	RejectedPredictionTokens int
	CachedOutputTokens       int
	CacheCreationTokens      int // Tokens created for cache (billed at different rate)
	CacheCreation5mTokens    int
	CacheCreation1hTokens    int
	CacheCreation12hTokens   int // OpenAI 12h cache-retention writes (own rate)
	// CacheType mirrors TokenUsage.CacheType: Alibaba's explicit cache mode
	// marker ("ephemeral").
	CacheType         string
	CacheReadTokens   int // Tokens read from cache (billed at cheaper rate)
	WebSearchRequests int // Confirmed built-in web search executions
	// DeepSeek native server tool counters (free: tokens only).
	DeepSeekSearchCalls       int
	DeepSeekFetchCalls        int
	DeepSeekImageSearchCalls  int
	DeepSeekToolUsageReported bool
}

// StreamUsageExtractor provides a provider-agnostic interface for extracting
// usage information from streaming response chunks.
// Each provider may use different JSON structures and field names,
// so implementations handle provider-specific parsing.
type StreamUsageExtractor interface {
	// ExtractUsage attempts to extract usage information from the given chunk.
	// Returns nil if the chunk doesn't contain usage information.
	// Errors are logged internally; the function never returns error.
	ExtractUsage(chunk []byte) *StreamUsageInfo
}

// openAIStreamUsageExtractor implements StreamUsageExtractor for OpenAI format
type openAIStreamUsageExtractor struct {
	audioInputAlreadyExcludesCachedAudio bool
	// trustDeepSeekNativeUsage gates deepSeekStreamNative's effect: without
	// it, a usage object merely shaped like DeepSeek's native tool counters
	// (tool_search/tool_fetch/tool_image_search > 0) is never enough on its
	// own to zero out a paid WebSearchRequests count. A Qodo-flagged Confirmed
	// finding on #544: that shape check ran unconditionally, so any upstream
	// whose response JSON happened to carry same-named fields (a different
	// provider, a proxy relaying one) could silently zero a real, paid search
	// counter. Set only when the request's own credential and resolved model
	// are DeepSeek-native-capable (deepSeekNativeCapableFor) - the same gate
	// deepseek_tools already applies to the request-side tool injection, now
	// applied to trusting the response-side counters too.
	trustDeepSeekNativeUsage bool
}

func (o *openAIStreamUsageExtractor) ExtractUsage(chunk []byte) *StreamUsageInfo {
	// Supports two OpenAI streaming formats:
	//
	// 1. Chat Completions API:
	//    {"choices":[...],"usage":{"prompt_tokens":100,"completion_tokens":50,...}}
	//
	// 2. Responses API (GPT-5, /v1/responses):
	//    {"type":"response.completed","response":{"usage":{"input_tokens":100,"output_tokens":50,...}}}
	//    Usage fields use input_tokens/output_tokens and output_tokens_details instead of
	//    prompt_tokens/completion_tokens and completion_tokens_details.

	payloads := splitSSEPayloads(chunk, nil)
	for i := len(payloads) - 1; i >= 0; i-- {
		if info := o.extractChatCompletionUsage(payloads[i]); info != nil {
			return info
		}
		if info := o.extractResponsesAPIUsage(payloads[i]); info != nil {
			return info
		}
	}

	return nil
}

// chatCompletionStreamUsage is the usage object of the Chat Completions
// streaming format.
type chatCompletionStreamUsage struct {
	PromptTokens        *int `json:"prompt_tokens"`
	CompletionTokens    *int `json:"completion_tokens"`
	PromptTokensDetails struct {
		CachedTokens        int `json:"cached_tokens,omitempty"`
		CachedAudioTokens   int `json:"cached_audio_tokens,omitempty"`
		CacheCreationTokens int `json:"cache_creation_tokens,omitempty"`
		CacheWriteTokens    int `json:"cache_write_tokens,omitempty"`
		// Qlan (web-llm) reports the Anthropic cache-write TTL split as flat
		// counters beside cache_write_tokens — see
		// converter.tokenUsageShapeUsage.PromptTokensDetails.
		CacheWrite5mTokens int `json:"cache_write_5m_tokens,omitempty"`
		CacheWrite1hTokens int `json:"cache_write_1h_tokens,omitempty"`
		// CachedCreationTokens is Qlan's spelling of the write aggregate.
		CachedCreationTokens int `json:"cached_creation_tokens,omitempty"`

		CacheWriteTokensDetails struct {
			TTL30mTokens int `json:"ttl_30m_tokens,omitempty"`
			TTL12hTokens int `json:"ttl_12h_tokens,omitempty"`
		} `json:"cache_write_tokens_details,omitempty"`
		CacheCreationTokenDetails struct {
			Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
			Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
		} `json:"cache_creation_token_details,omitempty"`
		// Alibaba returns the explicit cache creation TTL detail under
		// cache_creation.ephemeral_5m_input_tokens (no _token_details).
		CacheCreation struct {
			Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
			Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
		} `json:"cache_creation,omitempty"`
		AudioTokens int    `json:"audio_tokens,omitempty"`
		ImageTokens int    `json:"image_tokens,omitempty"`
		VideoTokens int    `json:"video_tokens,omitempty"`
		CacheType   string `json:"cache_type,omitempty"`
		converterutil.CachingTokensExtension
	} `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails struct {
		AcceptedPredictionTokens int `json:"accepted_prediction_tokens,omitempty"`
		AudioTokens              int `json:"audio_tokens,omitempty"`
		CachedTokens             int `json:"cached_tokens,omitempty"`
		ImageTokens              int `json:"image_tokens,omitempty"`
		ReasoningTokens          int `json:"reasoning_tokens,omitempty"`
		RejectedPredictionTokens int `json:"rejected_prediction_tokens,omitempty"`
	} `json:"completion_tokens_details,omitempty"`
	ServerToolUse struct {
		WebSearchRequests int `json:"web_search_requests,omitempty"`
		ToolSearch        int `json:"tool_search,omitempty"`
		ToolFetch         int `json:"tool_fetch,omitempty"`
		ToolImageSearch   int `json:"tool_image_search,omitempty"`
	} `json:"server_tool_use,omitempty"`
	WebSearchRequests int `json:"web_search_requests,omitempty"`
	converterutil.ToolUsageExtensions
}

// extractChatCompletionUsage parses usage from Chat Completions streaming format.
// Format: {"usage":{"prompt_tokens":N,"completion_tokens":N,...}}
func (o *openAIStreamUsageExtractor) extractChatCompletionUsage(payload []byte) *StreamUsageInfo {
	var data struct {
		Usage *chatCompletionStreamUsage `json:"usage"`
	}

	if err := json.Unmarshal(payload, &data); err != nil {
		return nil
	}
	return o.chatCompletionUsageInfo(data.Usage)
}

// chatCompletionUsageInfo is extractChatCompletionUsage for an already decoded
// usage object.
func (o *openAIStreamUsageExtractor) chatCompletionUsageInfo(usage *chatCompletionStreamUsage) *StreamUsageInfo {
	if usage == nil || (usage.PromptTokens == nil && usage.CompletionTokens == nil) {
		return nil
	}

	cacheCreationTokens := usage.PromptTokensDetails.CacheCreationTokens
	if cacheCreationTokens == 0 {
		cacheCreationTokens = usage.PromptTokensDetails.CacheWriteTokens
	}
	cacheCreation5mTokens := usage.PromptTokensDetails.CacheCreationTokenDetails.Ephemeral5mInputTokens
	cacheCreation1hTokens := usage.PromptTokensDetails.CacheCreationTokenDetails.Ephemeral1hInputTokens
	// OpenAI's 12h cache-retention writes are a separate TTL tier under
	// cache_write_tokens_details; a request may also carry a 30m tier beside it.
	cacheCreation12hTokens := usage.PromptTokensDetails.CacheWriteTokensDetails.TTL12hTokens
	if cacheCreation5mTokens == 0 && cacheCreation1hTokens == 0 {
		cacheCreation5mTokens = usage.PromptTokensDetails.CacheWriteTokensDetails.TTL30mTokens
	}
	if cacheCreation5mTokens == 0 && cacheCreation1hTokens == 0 {
		cacheCreation5mTokens = usage.PromptTokensDetails.CacheCreation.Ephemeral5mInputTokens
		cacheCreation1hTokens = usage.PromptTokensDetails.CacheCreation.Ephemeral1hInputTokens
	}
	// Qlan (web-llm) reports the same split as flat counters beside
	// cache_write_tokens; see converter.extractUsageCache.
	if cacheCreation5mTokens == 0 && cacheCreation1hTokens == 0 {
		cacheCreation5mTokens = usage.PromptTokensDetails.CacheWrite5mTokens
		cacheCreation1hTokens = usage.PromptTokensDetails.CacheWrite1hTokens
	}
	if cacheCreationTokens == 0 {
		cacheCreationTokens = usage.PromptTokensDetails.CachedCreationTokens
	}
	if cacheCreationTokens == 0 {
		cacheCreationTokens = cacheCreation5mTokens + cacheCreation1hTokens + cacheCreation12hTokens
	}
	if cacheCreationTokens == 0 {
		cacheCreationTokens, cacheCreation5mTokens, cacheCreation1hTokens = usage.PromptTokensDetails.CachingWrite()
	}
	cachedTokens, cachedAudioTokens := converterutil.NormalizeCachedAudioBreakdown(
		usage.PromptTokensDetails.CachedTokens,
		usage.PromptTokensDetails.CachedAudioTokens,
	)
	toolUsage, _ := usage.ServerSideToolUsage()

	return &StreamUsageInfo{
		PromptTokens:            intValue(usage.PromptTokens),
		PromptTokensPresent:     usage.PromptTokens != nil,
		CompletionTokens:        intValue(usage.CompletionTokens),
		CompletionTokensPresent: usage.CompletionTokens != nil,
		CachedTokens:            cachedTokens,
		CachedAudioTokens:       cachedAudioTokens,
		CacheCreationTokens:     cacheCreationTokens,
		CacheCreation5mTokens:   cacheCreation5mTokens,
		CacheCreation1hTokens:   cacheCreation1hTokens,
		CacheCreation12hTokens:  cacheCreation12hTokens,
		CacheType:               usage.PromptTokensDetails.CacheType,
		AudioInputTokens: normalizeStreamAudioInput(
			usage.PromptTokensDetails.AudioTokens,
			cachedTokens,
			cachedAudioTokens,
			o.audioInputAlreadyExcludesCachedAudio,
		),
		AudioOutputTokens:        usage.CompletionTokensDetails.AudioTokens,
		ImageTokens:              usage.PromptTokensDetails.ImageTokens,
		VideoInputTokens:         usage.PromptTokensDetails.VideoTokens,
		OutputImageTokens:        usage.CompletionTokensDetails.ImageTokens,
		ReasoningTokens:          usage.CompletionTokensDetails.ReasoningTokens,
		AcceptedPredictionTokens: usage.CompletionTokensDetails.AcceptedPredictionTokens,
		RejectedPredictionTokens: usage.CompletionTokensDetails.RejectedPredictionTokens,
		CachedOutputTokens:       usage.CompletionTokensDetails.CachedTokens,
		WebSearchRequests: deepSeekWebSearchRequests(usage.ServerToolUse.WebSearchRequests, usage.WebSearchRequests, usage.ToolUsageExtensions.WebSearchRequests(), toolUsage.WebSearchCalls,
			o.trustDeepSeekNativeUsage && deepSeekStreamNative(usage.ServerToolUse.ToolSearch, usage.ServerToolUse.ToolFetch, usage.ServerToolUse.ToolImageSearch)),
		// A Qodo-flagged High finding: these raw counters must not pass
		// through untrusted - finalizeStreamingLogParsed zeroes the paid
		// WebSearchRequests whenever any of them is positive, regardless of
		// DeepSeekToolUsageReported, so an untrusted route's raw counters
		// leaking through would reopen exactly the gap trustDeepSeekNativeUsage
		// exists to close.
		DeepSeekSearchCalls:       o.deepSeekRawToolCallsIfTrusted(usage.ServerToolUse.ToolSearch),
		DeepSeekFetchCalls:        o.deepSeekRawToolCallsIfTrusted(usage.ServerToolUse.ToolFetch),
		DeepSeekImageSearchCalls:  o.deepSeekRawToolCallsIfTrusted(usage.ServerToolUse.ToolImageSearch),
		DeepSeekToolUsageReported: o.trustDeepSeekNativeUsage && deepSeekStreamNative(usage.ServerToolUse.ToolSearch, usage.ServerToolUse.ToolFetch, usage.ServerToolUse.ToolImageSearch),
	}
}

// deepSeekRawToolCallsIfTrusted returns a DeepSeek native-tool call counter
// only on a route confirmed DeepSeek-native-capable; it is 0 otherwise so
// that an untrusted route's raw counter can never trip finalizeStreamingLogParsed's
// "any raw counter positive" fallback into treating a paid search as free.
func (o *openAIStreamUsageExtractor) deepSeekRawToolCallsIfTrusted(calls int) int {
	if !o.trustDeepSeekNativeUsage {
		return 0
	}
	return calls
}

// deepSeekStreamNative reports whether a usage object carries DeepSeek's native
// server tool counters (tool_search, tool_fetch, tool_image_search). Those
// tools are free; the provider's own web_search_requests/citations must not
// become a paid search.
func deepSeekStreamNative(toolSearch, toolFetch, toolImageSearch int) bool {
	return toolSearch > 0 || toolFetch > 0 || toolImageSearch > 0
}

// deepSeekWebSearchRequests picks the paid web search count of a usage: zero
// when the DeepSeek native tools produced the answer, the provider's counters
// otherwise.
func deepSeekWebSearchRequests(serverToolUseWebSearch, webSearch int, ext int, xaiCalls int, deepSeekNative bool) int {
	if deepSeekNative {
		return 0
	}
	return webSearchRequestsFromUsage(serverToolUseWebSearch, webSearch, ext, xaiCalls)
}

// extractResponsesAPIUsage parses usage from Responses API streaming format.
// The usage can appear at two levels:
//   - Top-level: {"usage":{"input_tokens":N,"output_tokens":N,...}}
//   - Nested in response.completed: {"type":"response.completed","response":{"usage":{...}}}
func (o *openAIStreamUsageExtractor) extractResponsesAPIUsage(payload []byte) *StreamUsageInfo {
	var data struct {
		// Top-level usage (some Responses API events)
		Usage  *responsesAPIUsage        `json:"usage,omitempty"`
		Output []streamingResponseOutput `json:"output,omitempty"`
		// Nested usage in response.completed event
		Response struct {
			Usage  *responsesAPIUsage        `json:"usage,omitempty"`
			Output []streamingResponseOutput `json:"output,omitempty"`
		} `json:"response,omitempty"`
	}

	if err := json.Unmarshal(payload, &data); err != nil {
		return nil
	}
	return o.responsesAPIUsageInfo(data.Usage, data.Output, data.Response.Usage, data.Response.Output)
}

// responsesAPIUsageInfo is extractResponsesAPIUsage for an already decoded
// event: its top-level usage and output, and those of its nested response.
func (o *openAIStreamUsageExtractor) responsesAPIUsageInfo(
	topUsage *responsesAPIUsage,
	topOutput []streamingResponseOutput,
	nestedUsage *responsesAPIUsage,
	nestedOutput []streamingResponseOutput,
) *StreamUsageInfo {
	// Prefer nested response.usage (response.completed event), fall back to top-level
	usage := nestedUsage
	if usage == nil {
		usage = topUsage
	}
	if usage == nil || (usage.InputTokens == nil && usage.OutputTokens == nil) {
		return nil
	}

	cacheCreationTokens := usage.InputTokensDetails.CacheCreationTokens
	if cacheCreationTokens == 0 {
		cacheCreationTokens = usage.InputTokensDetails.CacheWriteTokens
	}
	cacheType := usage.InputTokensDetails.CacheType
	if cacheType == "" {
		cacheType = usage.XDetailsCacheType()
	}
	cacheCreation12hTokens := usage.InputTokensDetails.CacheWriteTokensDetails.TTL12hTokens
	cacheCreation5mTokens := usage.InputTokensDetails.CacheCreationTokenDetails.Ephemeral5mInputTokens
	cacheCreation1hTokens := usage.InputTokensDetails.CacheCreationTokenDetails.Ephemeral1hInputTokens
	if cacheCreation5mTokens == 0 && cacheCreation1hTokens == 0 {
		cacheCreation5mTokens = usage.InputTokensDetails.CacheWriteTokensDetails.TTL30mTokens
	}
	// Alibaba's Qwen4 splits its explicit cache write in the Responses API's
	// cache_write_tokens_details as ttl_5m_tokens and ttl_1h_tokens: the two
	// tiers Anthropic calls 5m and 1h, each billed at its own rate.
	if cacheCreation5mTokens == 0 && cacheCreation1hTokens == 0 {
		cacheCreation5mTokens = usage.InputTokensDetails.CacheWriteTokensDetails.TTL5mTokens
		cacheCreation1hTokens = usage.InputTokensDetails.CacheWriteTokensDetails.TTL1hTokens
	}
	if cacheCreationTokens == 0 {
		cacheCreationTokens = cacheCreation5mTokens + cacheCreation1hTokens + cacheCreation12hTokens
	}
	cachedTokens, cachedAudioTokens := converterutil.NormalizeCachedAudioBreakdown(
		usage.InputTokensDetails.CachedTokens,
		usage.InputTokensDetails.CachedAudioTokens,
	)
	toolUsage, _ := usage.ServerSideToolUsage()
	webSearchRequests := webSearchRequestsFromUsage(
		usage.ServerToolUse.WebSearchRequests,
		usage.WebSearchRequests,
		usage.ToolUsageExtensions.WebSearchRequests(),
		toolUsage.WebSearchCalls,
	)
	// A server-side tool usage object reporting zero web searches is
	// authoritative (xAI bills successful executions only): output items of
	// failed attempts must not replace it. Only an object without the
	// web_search_calls counter leaves the items to count.
	deepSeekNativeUsage := o.trustDeepSeekNativeUsage && deepSeekStreamNative(usage.ServerToolUse.ToolSearch, usage.ServerToolUse.ToolFetch, usage.ServerToolUse.ToolImageSearch)
	if deepSeekNativeUsage {
		webSearchRequests = 0
	}
	if webSearchRequests == 0 && !toolUsage.WebSearchCallsReported && !deepSeekNativeUsage {
		webSearchRequests = countCompletedStreamingWebSearchItems(nestedOutput)
		if webSearchRequests == 0 {
			webSearchRequests = countCompletedStreamingWebSearchItems(topOutput)
		}
	}

	return &StreamUsageInfo{
		PromptTokens:            intValue(usage.InputTokens),
		PromptTokensPresent:     usage.InputTokens != nil,
		CompletionTokens:        intValue(usage.OutputTokens),
		CompletionTokensPresent: usage.OutputTokens != nil,
		CachedTokens:            cachedTokens,
		CachedAudioTokens:       cachedAudioTokens,
		CacheCreationTokens:     cacheCreationTokens,
		CacheCreation5mTokens:   cacheCreation5mTokens,
		CacheCreation1hTokens:   cacheCreation1hTokens,
		CacheCreation12hTokens:  cacheCreation12hTokens,
		CacheType:               cacheType,
		AudioInputTokens: normalizeStreamAudioInput(
			usage.InputTokensDetails.AudioTokens,
			cachedTokens,
			cachedAudioTokens,
			o.audioInputAlreadyExcludesCachedAudio,
		),
		AudioOutputTokens:        usage.OutputTokensDetails.AudioTokens,
		ImageTokens:              usage.InputTokensDetails.ImageTokens,
		VideoInputTokens:         usage.InputTokensDetails.VideoTokens,
		OutputImageTokens:        usage.OutputTokensDetails.ImageTokens,
		ReasoningTokens:          usage.OutputTokensDetails.ReasoningTokens,
		AcceptedPredictionTokens: usage.OutputTokensDetails.AcceptedPredictionTokens,
		RejectedPredictionTokens: usage.OutputTokensDetails.RejectedPredictionTokens,
		CachedOutputTokens:       usage.OutputTokensDetails.CachedTokens,
		WebSearchRequests:        webSearchRequests,
		// See chatCompletionUsageInfo's identical gating and its doc comment
		// on why these raw counters must not pass through untrusted.
		DeepSeekSearchCalls:       o.deepSeekRawToolCallsIfTrusted(usage.ServerToolUse.ToolSearch),
		DeepSeekFetchCalls:        o.deepSeekRawToolCallsIfTrusted(usage.ServerToolUse.ToolFetch),
		DeepSeekImageSearchCalls:  o.deepSeekRawToolCallsIfTrusted(usage.ServerToolUse.ToolImageSearch),
		DeepSeekToolUsageReported: o.trustDeepSeekNativeUsage && deepSeekStreamNative(usage.ServerToolUse.ToolSearch, usage.ServerToolUse.ToolFetch, usage.ServerToolUse.ToolImageSearch),
	}
}

type streamingResponseOutput struct {
	Type   string `json:"type"`
	Status string `json:"status,omitempty"`
}

func countCompletedStreamingWebSearchItems(output []streamingResponseOutput) int {
	count := 0
	for _, item := range output {
		if item.Type == "web_search_call" && (item.Status == "" || item.Status == "completed") {
			count++
		}
	}
	return count
}

// responsesAPIUsage represents the usage object in OpenAI Responses API format.
type responsesAPIUsage struct {
	InputTokens        *int `json:"input_tokens"`
	OutputTokens       *int `json:"output_tokens"`
	InputTokensDetails struct {
		CachedTokens            int `json:"cached_tokens,omitempty"`
		CachedAudioTokens       int `json:"cached_audio_tokens,omitempty"`
		CacheCreationTokens     int `json:"cache_creation_tokens,omitempty"`
		CacheWriteTokens        int `json:"cache_write_tokens,omitempty"`
		CacheWriteTokensDetails struct {
			TTL30mTokens int `json:"ttl_30m_tokens,omitempty"`
			TTL12hTokens int `json:"ttl_12h_tokens,omitempty"`
			// Alibaba's Qwen4 explicit cache: the split of the write into a
			// five-minute and a one-hour part.
			TTL5mTokens int `json:"ttl_5m_tokens,omitempty"`
			TTL1hTokens int `json:"ttl_1h_tokens,omitempty"`
		} `json:"cache_write_tokens_details,omitempty"`
		CacheCreationTokenDetails struct {
			Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
			Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
		} `json:"cache_creation_token_details,omitempty"`
		AudioTokens int    `json:"audio_tokens,omitempty"`
		ImageTokens int    `json:"image_tokens,omitempty"`
		VideoTokens int    `json:"video_tokens,omitempty"`
		CacheType   string `json:"cache_type,omitempty"`
	} `json:"input_tokens_details,omitempty"`
	OutputTokensDetails struct {
		AcceptedPredictionTokens int `json:"accepted_prediction_tokens,omitempty"`
		AudioTokens              int `json:"audio_tokens,omitempty"`
		CachedTokens             int `json:"cached_tokens,omitempty"`
		ImageTokens              int `json:"image_tokens,omitempty"`
		ReasoningTokens          int `json:"reasoning_tokens,omitempty"`
		RejectedPredictionTokens int `json:"rejected_prediction_tokens,omitempty"`
	} `json:"output_tokens_details,omitempty"`
	ServerToolUse struct {
		WebSearchRequests int `json:"web_search_requests,omitempty"`
		ToolSearch        int `json:"tool_search,omitempty"`
		ToolFetch         int `json:"tool_fetch,omitempty"`
		ToolImageSearch   int `json:"tool_image_search,omitempty"`
	} `json:"server_tool_use,omitempty"`
	WebSearchRequests int `json:"web_search_requests,omitempty"`
	converterutil.ToolUsageExtensions
}

// anthropicStreamUsageExtractor implements StreamUsageExtractor for Anthropic format
type anthropicStreamUsageExtractor struct{}

func (a *anthropicStreamUsageExtractor) ExtractUsage(chunk []byte) *StreamUsageInfo {
	// Anthropic streaming format (message_delta event):
	// {"type":"message_delta","delta":{...},"usage":{"input_tokens":100,"output_tokens":50}}
	// Usage appears in the message_delta event at the end of streaming

	var data struct {
		Usage *struct {
			InputTokens              *int `json:"input_tokens"`
			OutputTokens             *int `json:"output_tokens"`
			CacheCreationInputTokens int  `json:"cache_creation_input_tokens,omitempty"`
			CacheReadInputTokens     int  `json:"cache_read_input_tokens,omitempty"`
			CacheCreation            struct {
				Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
				Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
			} `json:"cache_creation,omitempty"`
			ServerToolUse struct {
				WebSearchRequests int `json:"web_search_requests,omitempty"`
			} `json:"server_tool_use,omitempty"`
		} `json:"usage"`
	}

	payloads := splitSSEPayloads(chunk, nil)
	for i := len(payloads) - 1; i >= 0; i-- {
		if err := json.Unmarshal(payloads[i], &data); err != nil {
			continue
		}

		if data.Usage == nil || (data.Usage.InputTokens == nil && data.Usage.OutputTokens == nil) {
			continue
		}

		cacheCreationTokens := data.Usage.CacheCreationInputTokens
		if cacheCreationTokens == 0 {
			cacheCreationTokens = data.Usage.CacheCreation.Ephemeral5mInputTokens + data.Usage.CacheCreation.Ephemeral1hInputTokens
		}
		return &StreamUsageInfo{
			PromptTokens:            intValue(data.Usage.InputTokens),
			PromptTokensPresent:     data.Usage.InputTokens != nil,
			CompletionTokens:        intValue(data.Usage.OutputTokens),
			CompletionTokensPresent: data.Usage.OutputTokens != nil,
			CacheCreationTokens:     cacheCreationTokens,
			CacheCreation5mTokens:   data.Usage.CacheCreation.Ephemeral5mInputTokens,
			CacheCreation1hTokens:   data.Usage.CacheCreation.Ephemeral1hInputTokens,
			CacheReadTokens:         data.Usage.CacheReadInputTokens,
			WebSearchRequests:       data.Usage.ServerToolUse.WebSearchRequests,
			// Anthropic separates cache_creation (cached prompt tokens)
			// For logging purposes, we combine under CachedTokens
			CachedTokens: data.Usage.CacheReadInputTokens,
		}
	}

	return nil
}

func intValue(value *int) int {
	if value == nil {
		return 0
	}
	return *value
}

func webSearchRequestsFromUsage(values ...int) int {
	for _, value := range values {
		if value > 0 {
			return value
		}
	}
	return 0
}

// sseDataPrefix and sseDoneSentinel are shared byte-literal needles for
// splitSSEPayloads — declared once to avoid re-allocating a []byte from a
// string literal on every call.
var (
	sseDataPrefix   = []byte("data:")
	sseDoneSentinel = []byte("[DONE]")
	// sseUsageNeedle is the usual wire spelling of the usage key.
	sseUsageNeedle = []byte(`"usage"`)
	// sseTypeNeedle prefilters Responses / Messages events, which all carry a
	// "type".
	sseTypeNeedle = []byte(`"type"`)
	// sseWebSearchCallNeedle and sseAnnotationsNeedle catch the two other
	// shapes converter.ExtractTokenUsageWithOptions can derive a non-nil,
	// billable TokenUsage from *without* any "usage" key present at all:
	// a completed output[]/response.output[] item of type "web_search_call",
	// or a choices[].message.annotations[] entry with type "url_citation".
	// Found by review: a chunk carrying only one of these (e.g. a
	// Chat-Completions-shaped full "message" frame relayed by an upstream
	// AIR/proxy-type credential, separate from the frame that carries usage)
	// was being silently skipped by the "usage"-only prefilter below,
	// dropping billed WebSearchRequests. Checking chunk-wide (not per-payload)
	// keeps this a single cheap scan like the usage check.
	sseWebSearchCallNeedle = []byte(`"web_search_call"`)
	sseAnnotationsNeedle   = []byte(`"annotations"`)
	// sseWebSearchResultsNeedle catches the top-level "web_search" results
	// array a Z.AI chat stream sends in one chunk, apart from its usage.
	sseWebSearchResultsNeedle = []byte(`"web_search"`)
	// sseToolUsageNeedle catches a hosted tool usage report (tool_usage, e.g.
	// image_gen tokens) a chunk can carry without a usage object.
	sseToolUsageNeedle = []byte(`"tool_usage"`)
	// sseErrorNeedle and sseResponseFailedNeedle prefilter
	// extractStreamErrorEvent's json.Unmarshal (called from
	// proxyStreamErrorCapture.Observe/Finalize on every assembled SSE frame):
	// it only ever matches a frame containing an "error" field key, or an
	// eventType of "error"/"response.error" (all covered by the unquoted
	// substring "error"), or "response.failed" (which doesn't contain
	// "error", hence the second needle). Checked against the
	// fully-assembled frame (post nextSSEFrameEnd), not a possibly-split raw
	// read, so there's no risk of a false negative from a match straddling
	// two reads.
	sseErrorNeedle          = []byte("error")
	sseResponseFailedNeedle = []byte("response.failed")
)

// frameMayCarryStreamError reports whether frame could possibly make
// extractStreamErrorEvent return non-empty. See sseErrorNeedle/
// sseResponseFailedNeedle above.
func frameMayCarryStreamError(frame []byte) bool {
	return bytes.Contains(frame, sseErrorNeedle) || bytes.Contains(frame, sseResponseFailedNeedle)
}

// mayCarryUsageObject recognizes candidates for a plain or escaped usage key.
// Usage observation and cost rewriting share it so an event is observed
// before the router prices its usage.
func mayCarryUsageObject(data []byte) bool {
	return bytes.Contains(data, sseUsageNeedle) || jsonscan.HasEscapedASCII(data)
}

// chunkMayCarryTokenUsage also accepts web search signals that carry billable
// usage without a usage object.
func chunkMayCarryTokenUsage(chunk []byte) bool {
	return mayCarryUsageObject(chunk) ||
		bytes.Contains(chunk, sseWebSearchCallNeedle) ||
		bytes.Contains(chunk, sseAnnotationsNeedle) ||
		bytes.Contains(chunk, sseWebSearchResultsNeedle) ||
		bytes.Contains(chunk, sseToolUsageNeedle)
}

// splitSSEPayloads splits an SSE-formatted chunk into its "data:" JSON payload
// sub-slices using a single bytes.IndexByte('\n') scan — no strings.Split, no
// per-payload []byte(...) copy. If the chunk contains no "data:" marker at
// all, the whole (trimmed) chunk is treated as one plain-JSON payload (fast
// path for non-SSE callers, e.g. a bare response.completed JSON event).
//
// dst is reused via the dst[:0] pattern: pass the same backing slice back in
// on the next call (typically a field alongside a stream's other per-request
// state, e.g. completionTokenAccumulator.payloadBuf or a local var captured
// by an onChunk closure) to avoid allocating a new [][]byte per chunk. Pass
// nil for one-off, non-hot-path calls.
//
// ⚠️ Every returned payload is a sub-slice of chunk itself — zero copies.
// The result is only valid until chunk's backing array is next overwritten
// (e.g. the next Read() into a buffer pulled from streamBufPool). Every
// current caller is synchronous within the Write/onChunk call that produced
// chunk and finishes before returning, so this is safe today — but don't
// stash a returned payload past that call. rememberLastStreamDataChunk is the
// one exception that must survive past the current chunk's lifetime, and it
// copies explicitly (see its own doc comment).
func splitSSEPayloads(chunk []byte, dst [][]byte) [][]byte {
	return sse.SplitPayloads(chunk, dst)
}

// getStreamUsageExtractor returns the appropriate usage extractor for a provider.
// This factory method ensures all providers use the correct parsing logic.
// If the provider is unknown, defaults to OpenAI extractor (most compatible fallback).
func getStreamUsageExtractor(providerName string, trustDeepSeekNativeUsage bool) StreamUsageExtractor {
	switch strings.ToLower(strings.TrimSpace(providerName)) {
	case "openai":
		return &openAIStreamUsageExtractor{trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}
	case "anthropic":
		// Anthropic streaming goes through handleTransformedStreaming which converts
		// chunks to OpenAI format, so we use OpenAI extractor for the transformed response
		return &openAIStreamUsageExtractor{audioInputAlreadyExcludesCachedAudio: true, trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}
	case "vertex ai":
		// Vertex AI transforms to OpenAI format during streaming,
		// so we use OpenAI extractor for the transformed response
		return &openAIStreamUsageExtractor{audioInputAlreadyExcludesCachedAudio: true, trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}
	case "bedrock":
		// Bedrock transforms to OpenAI format during streaming (via Anthropic converter),
		// so we use OpenAI extractor for the transformed response
		return &openAIStreamUsageExtractor{audioInputAlreadyExcludesCachedAudio: true, trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}
	case "native_responses":
		// Native Responses converters emit billing-normalized usage.
		return &openAIStreamUsageExtractor{audioInputAlreadyExcludesCachedAudio: true, trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}
	default:
		// Fallback: try OpenAI format first (most common)
		return &openAIStreamUsageExtractor{trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}
	}
}

// streamUsageExtractorFor returns the provider-aware usage extractor for a
// stream, honouring the audio-usage contract: when the provider's audio input
// already excludes cached audio, the OpenAI extractor must not subtract it
// again. Shared so the finalizer and the proxy-like writer cannot disagree.
// trustDeepSeekNativeUsage narrows deepSeekStreamNative's effect to the one
// credential/model combination it can actually be true for - see
// deepSeekNativeCapableFor and the extractor field's own doc comment.
func streamUsageExtractorFor(providerName string, audioInputAlreadyExcludesCachedAudio, trustDeepSeekNativeUsage bool) StreamUsageExtractor {
	extractor := getStreamUsageExtractor(providerName, trustDeepSeekNativeUsage)
	if audioInputAlreadyExcludesCachedAudio {
		return &openAIStreamUsageExtractor{audioInputAlreadyExcludesCachedAudio: true, trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}
	}
	return extractor
}

// streamUsageFrameInfo returns the usage frame's field presence for a chunk
// whose usage the caller is merging, or nil when the chunk carries no usage
// object.
//
// The extractor is the only decoder that knows which fields the provider sent,
// but it re-parses the JSON the converter already decoded for the same bytes.
// When the chunk is a single payload and the converter read a positive prompt
// and completion count, both fields are present by definition and the
// extractor's result would only repeat those values, so it is synthesized from
// the converter's result and the second decode is skipped. Every other shape — a
// zero or missing field, or several payloads whose values the merge combines —
// still goes through the extractor: only it can say whether a zero was reported,
// and which payload's frame is the provider's last word.
func streamUsageFrameInfo(extractor StreamUsageExtractor, usage *converter.TokenUsage, singlePayload bool, chunk []byte) *StreamUsageInfo {
	if usage != nil && singlePayload && usage.PromptTokens > 0 && usage.CompletionTokens > 0 {
		return &StreamUsageInfo{
			PromptTokens:            usage.PromptTokens,
			PromptTokensPresent:     true,
			CompletionTokens:        usage.CompletionTokens,
			CompletionTokensPresent: true,
		}
	}
	return extractor.ExtractUsage(chunk)
}

func normalizeStreamAudioInput(audioTokens, cachedTokens, cachedAudioTokens int, alreadyExcludesCachedAudio bool) int {
	return converterutil.NormalizeAudioInputTokens(audioTokens, cachedTokens, cachedAudioTokens, !alreadyExcludesCachedAudio)
}

func IsStreamingResponse(resp *http.Response) bool {
	contentType := resp.Header.Get("Content-Type")
	return strings.Contains(contentType, "text/event-stream") ||
		strings.Contains(contentType, "application/stream+json") ||
		strings.Contains(contentType, "application/vnd.amazon.eventstream")
}

type streamTransformer func(io.Reader, string, io.Writer) error

func (p *Proxy) handleProviderStreaming(
	w http.ResponseWriter,
	resp *http.Response,
	cred *config.CredentialConfig,
	realModelID, displayModelID string,
	logCtx *RequestLogContext,
) error {
	publicModel := clientVisibleResponseModel(logCtx, displayModelID)
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		return p.handleVertexStreaming(w, resp, cred.Name, realModelID, publicModel, logCtx)
	case config.ProviderTypeAnthropic:
		return p.handleAnthropicCompatibleStreaming(w, resp, cred, realModelID, publicModel, cred.Type, "Anthropic", logCtx)
	case config.ProviderTypeCometAPI:
		return p.handleAnthropicCompatibleStreaming(w, resp, cred, realModelID, publicModel, cred.Type, "Comet API", logCtx)
	case config.ProviderTypeProMan:
		return p.handleAnthropicCompatibleStreaming(w, resp, cred, realModelID, publicModel, cred.Type, "ProMan", logCtx)
	case config.ProviderTypeBedrock:
		return p.handleBedrockStreaming(w, resp, cred.Name, realModelID, publicModel, logCtx)
	default:
		if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
			resp.Body, _ = modelutils.NewUsageNormalizingReadCloser(resp.Body, publicModel)
		}
		return p.handleStreamingWithTokens(w, resp, cred.Name, displayModelID, logCtx, deepSeekNativeCapableFor(displayModelID, realModelID, cred))
	}
}

func (p *Proxy) handleVertexStreaming(w http.ResponseWriter, resp *http.Response, credName, modelID, displayModelID string, logCtx *RequestLogContext) error {
	conv := converter.New(config.ProviderTypeVertexAI, converter.RequestMode{ModelID: modelID, DisplayModelID: displayModelID, IsStreaming: true, Stops: logCtx.stops()})
	transformer := func(r io.Reader, _ string, w io.Writer) error {
		return conv.StreamTo(r, w)
	}
	return p.handleTransformedStreaming(w, resp, credName, modelID, "Vertex AI", transformer, logCtx, false, false)
}

func (p *Proxy) handleAnthropicCompatibleStreaming(w http.ResponseWriter, resp *http.Response, cred *config.CredentialConfig, modelID, displayModelID string, providerType config.ProviderType, providerLabel string, logCtx *RequestLogContext) error {
	conv := converter.New(providerType, converter.RequestMode{ModelID: modelID, DisplayModelID: displayModelID, IsStreaming: true, Stops: logCtx.stops()})
	transformer := func(r io.Reader, _ string, w io.Writer) error {
		// Sanitize unconditionally, matching handleTransformedStreaming's output-side pass:
		// the converter can fold a raw upstream error event's message into a plain
		// delta.content string (see anthropic.TransformAnthropicStreamToOpenAI's "error"
		// case), which the output-side sanitizer never inspects since it only masks
		// structural error.message keys. Sanitizing here, before conversion, is the only
		// place that still sees the message under its original "error.message" key.
		r = promanutils.NewSanitizingSSEReader(r, displayModelID)
		return conv.StreamTo(r, w)
	}
	return p.handleTransformedStreaming(w, resp, cred.Name, modelID, providerLabel, transformer, logCtx, false, false)
}

func (p *Proxy) handleBedrockStreaming(w http.ResponseWriter, resp *http.Response, credName, modelID, displayModelID string, logCtx *RequestLogContext) error {
	conv := converter.New(config.ProviderTypeBedrock, converter.RequestMode{ModelID: modelID, DisplayModelID: displayModelID, IsStreaming: true, Stops: logCtx.stops()})
	transformer := func(r io.Reader, _ string, w io.Writer) error {
		return conv.StreamTo(r, w)
	}
	return p.handleTransformedStreaming(w, resp, credName, modelID, "Bedrock", transformer, logCtx, false, false)
}

type tokenCapturingWriter struct {
	writer     io.Writer
	tokens     *int
	completion *completionTokenAccumulator
	logger     *slog.Logger
	// payloadBuf is reused across Write calls (dst[:0] pattern) — one split
	// per chunk, shared between the token count below, the completion
	// accumulator, and onChunk, instead of each doing its own copy+split.
	// Safe because a tokenCapturingWriter is created fresh per stream, never
	// shared across concurrent streams.
	payloadBuf [][]byte
	// onChunk is invoked for each chunk with the payloads already split out
	// of it (see splitSSEPayloads — valid only for the duration of this call)
	// and whether the chunk contains the literal `"usage"` substring, so
	// callers can skip their own usage-unmarshal attempt without re-scanning
	// the chunk. Optional; used to capture the last chunk for usage
	// extraction.
	onChunk func(chunk []byte, payloads [][]byte, hasUsage bool)
	// cost, when set, puts the client's usage.cost into each written event
	// carrying usage (see client_cost.go); nil when the client gets none.
	cost *sseCostRewriter
}

func (tcw *tokenCapturingWriter) Write(p []byte) (n int, err error) {
	// inputLen is what callers must see as "fully written" on success,
	// regardless of the cost rewrite below possibly substituting a
	// differently-sized buffer for the actual write — satisfies the
	// io.Writer contract from the caller's point of view (it handed us
	// inputLen bytes of p, not whatever the rewrite rebuilt).
	inputLen := len(p)

	if tcw.cost == nil {
		tcw.observe(p)
	} else if p = tcw.cost.rewrite(p, false); len(p) == 0 {
		return inputLen, nil
	}

	if _, writeErr := tcw.writer.Write(p); writeErr != nil {
		return 0, writeErr
	}
	return inputLen, nil
}

func (tcw *tokenCapturingWriter) observe(p []byte) {
	// One parse per chunk: split once, reuse the sub-slices for the token
	// count below, the completion accumulator, and onChunk.
	tcw.payloadBuf = splitSSEPayloads(p, tcw.payloadBuf)

	// Share the prefilter with the upstream stream observer, including web
	// search signals used by the callback below.
	hasUsage := chunkMayCarryTokenUsage(p)
	if hasUsage {
		// Extract tokens from the data being written.
		// Use assignment (not +=) because Vertex/Gemini include cumulative total_tokens in every
		// streaming chunk. Accumulating across chunks would multiply the real count by the number
		// of chunks (e.g. 50 chunks × 1000 tokens = 50 000 instead of 1 000).
		// OpenAI only emits total_tokens in the final usage chunk, so assignment is equivalent there.
		if tokens := extractTokensFromPayloads(tcw.payloadBuf); tokens > 0 {
			*tcw.tokens = tokens
		}
	}

	if tcw.completion != nil {
		tcw.completion.AddPayloads(tcw.payloadBuf)
	}

	// Invoke callback if provided (used to capture last chunk for usage
	// extraction). This runs before the cost rewrite below so the usage it
	// accumulates already reflects this chunk, read from the bytes before
	// the rewrite.
	if tcw.onChunk != nil {
		tcw.onChunk(p, tcw.payloadBuf, hasUsage)
	}
}

// rememberLastStreamDataChunk stores each chunk, keeping only the last one
// that contains actual data and isn't [DONE]. *dst's backing array is reused
// across calls (append((*dst)[:0], ...)) instead of allocating fresh on every
// chunk — this is the one place that must copy rather than sub-slice chunk,
// since it's the only state here that survives past the current chunk's
// lifetime (see splitSSEPayloads' doc comment on that sharp edge).
func rememberLastStreamDataChunk(dst *[]byte, chunk []byte) {
	trimmed := bytes.TrimSpace(chunk)
	if len(trimmed) == 0 || bytes.Equal(trimmed, sseDoneSentinel) || bytes.Equal(trimmed, []byte("data: [DONE]")) {
		return
	}
	*dst = append((*dst)[:0], chunk...)
}

func (p *Proxy) handleTransformedStreaming(
	w http.ResponseWriter,
	resp *http.Response,
	credName string,
	modelID string,
	providerName string,
	transformFunc streamTransformer,
	logCtx *RequestLogContext,
	watchStops bool,
	trustDeepSeekNativeUsage bool,
) error {
	p.logger.DebugContext(respCtx(resp), "Starting streaming response", "provider", providerName, "credential", credName)

	pr, pw := io.Pipe()
	defer func() {
		_ = pr.Close()
	}()
	var totalTokens int
	completion := p.newCompletionTokenAccumulator(modelID, logCtx)
	// Field presence is read from the usage frame itself: the merged TokenUsage
	// holds values only, and the converter turns an all-zero usage into no
	// TokenUsage at all, so neither can say "the provider reported zero".
	// trustDeepSeekNativeUsage narrows deepSeekStreamNative's effect to the
	// one credential/model combination it can actually be true for - see
	// deepSeekNativeCapableFor and the extractor field's own doc comment.
	usageExtractor := getStreamUsageExtractor(providerName, trustDeepSeekNativeUsage)

	// This billing extraction re-parses the already-converted (provider →
	// Responses/Messages/Chat SSE) output bytes, which for Kimi/Moonshot never
	// carry a 5m/1h split of their own — the split only ever arrives on the
	// upstream response headers, read once here before any chunk is processed.
	cacheWrite5m, cacheWrite1h := kimiCacheWriteTTLFromHeaders(resp.Header)
	billingTokenUsageOpts := converter.TokenUsageExtractionOptions{
		CacheWriteTTLHeader5mTokens: cacheWrite5m,
		CacheWriteTTLHeader1hTokens: cacheWrite1h,
		TrustDeepSeekNativeUsage:    trustDeepSeekNativeUsage,
	}

	// Capture last chunk for usage extraction (Solution 3: Hybrid approach)
	var lastChunk []byte
	detectProviderStreamError := resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices
	rawProviderStreamError := &proxyStreamErrorCapture{}
	outputStreamError := &proxyStreamErrorCapture{}
	providerReader := io.Reader(resp.Body)
	// Loop gate on the upstream stream, before conversion: a chat completion
	// converted to Responses / Messages events, or a Messages stream relayed as
	// is. The closing events it adds go through the same conversion. Its
	// reads run in the transform goroutine, which ends before this returns.
	// A converter drops SSE comments, so keepalives during a restart go
	// straight to the client stream: the converter is blocked in its read
	// between two events, nothing else writes to pw meanwhile.
	if loopGate := p.newLoopGateObserver(logCtx.Context(), logCtx, modelID, resp.StatusCode, loopGateFormatOf(logCtx)); loopGate != nil {
		defer loopGate.finish()
		loopGate.keepalive = pw
		providerReader = loopGate.wrap(resp.Body)
	}
	if watchStops {
		// The provider's own stream, for what ended the answer, on the routes
		// whose converter does not report a stop reason itself (a Messages
		// passthrough, a Responses conversion, a relayed stream). The tee sits
		// AFTER the loop gate's wrap: the gate replaces the reader, and a
		// refusal read through the gate (or a restarted attempt it serves)
		// would otherwise bypass the observer. A chunk without a non-null
		// terminal marker costs one substring scan and no JSON decode.
		providerReader = stopinfo.NewObserver(logCtx.stops()).Tee(providerReader)
	}
	if detectProviderStreamError {
		// Some converters normalize a provider error event into an apparently
		// successful output chunk. Observe both sides so the original terminal
		// event still controls accounting and session semantics.
		providerReader = io.TeeReader(providerReader, proxyStreamErrorObserver{capture: rawProviderStreamError})
	}

	// WaitGroup ensures the transform goroutine completes before we read
	// lastChunk and totalTokens, preventing a data race.
	var wg sync.WaitGroup
	cost := p.newSSECostRewriter(logCtx, w.Header(), func([]byte) *converter.TokenUsage { return logCtx.streamUsageSoFar() }, nil)
	if cost != nil {
		cost.upstreamError = rawProviderStreamError
	}
	clientReader := normalizeSuccessfulResponseModelStream(
		promanutils.NewSanitizingSSEReader(pr, clientVisibleResponseModel(logCtx, modelID)),
		resp.StatusCode,
		logCtx,
		modelID,
	)
	wg.Add(1)
	chunkCount := 0
	go func() {
		defer wg.Done()
		capture := &tokenCapturingWriter{
			writer:     pw,
			tokens:     &totalTokens,
			completion: completion,
			logger:     p.logger,
			cost:       cost,
			onChunk: func(chunk []byte, payloads [][]byte, hasUsage bool) {
				chunkCount++

				if detectProviderStreamError {
					outputStreamError.Observe(chunk)
				}
				if logCtx != nil && hasUsage {
					if logCtx.IsImageGeneration {
						logCtx.observeImageStreamPayloads(payloads)
					}
					usage := extractTokenUsageFromPayloads(payloads, billingTokenUsageOpts)
					if usage != nil {
						if logCtx.TokenUsage == nil {
							logCtx.TokenUsage = &converter.TokenUsage{}
						}
						// Merge rather than replace — see MergeNonZero's doc
						// comment: a web-search-only chunk's WebSearchRequests
						// must not be clobbered back to zero by a later
						// chunk's usage read that doesn't carry it.
						logCtx.TokenUsage.MergeNonZero(usage)
					}
					if info := streamUsageFrameInfo(usageExtractor, usage, len(payloads) == 1, chunk); info != nil {
						logCtx.rememberLastUsageFrame(info, completion.AnswerProgress())
					}
				}

				// Store each chunk, keeping only the last one that contains actual data and isn't [DONE]
				rememberLastStreamDataChunk(&lastChunk, chunk)
			},
		}
		if cost != nil {
			cost.observe = capture.observe
		}
		err := transformFunc(providerReader, modelID, capture)
		if tail := cost.rewrite(nil, true); len(tail) > 0 {
			_, _ = pw.Write(tail)
		}
		if err != nil {
			p.logger.ErrorContext(respCtx(resp), "Transform goroutine error",
				"provider", providerName, "error", err, "chunks_written", chunkCount)
			_ = pw.CloseWithError(fmt.Errorf("%s transform: %w", providerName, err))
		} else {
			p.logger.DebugContext(respCtx(resp), "Transform goroutine completed OK",
				"provider", providerName, "chunks_written", chunkCount, "total_tokens", totalTokens)
			_ = pw.Close()
		}
	}()

	if err := p.streamToClient(respCtx(resp), w, clientReader, credName, metricModelID(modelID, logCtx), endpointFromLogContext(logCtx), resp.StatusCode, nil, func() { _ = pr.Close() }, nil, logCtx, rawProviderStreamError); err != nil {
		p.logStreamHandlerError(respCtx(resp), "streamToClient error in handleTransformedStreaming", err,
			"credential", credName, "provider", providerName, "model", modelID)
		wg.Wait()
		// Stream aborted before the final usage chunk — log with whatever tokens we have.
		// totalTokens is the rate limiter's request-shaped figure (prompt + completion +
		// cache), so it cannot stand in for a missing completion count; the local text
		// estimate can.
		if detectProviderStreamError {
			err = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, err, rawProviderStreamError, outputStreamError)
		}
		markStreamFailure(logCtx, err)
		p.finalizeStreamingLog(logCtx, completion.TokenCount(), lastChunk, providerName, resp.StatusCode, true, trustDeepSeekNativeUsage)
		return err
	}
	wg.Wait()

	var streamErr error
	if detectProviderStreamError {
		streamErr = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, nil, rawProviderStreamError, outputStreamError)
		if streamErr != nil {
			markStreamFailure(logCtx, streamErr)
		}
	}

	p.logger.DebugContext(respCtx(resp), "handleTransformedStreaming completed",
		"provider", providerName, "total_tokens", totalTokens,
		"chunks_written", chunkCount, "last_chunk_len", len(lastChunk))

	// When no usage chunk arrived (provider disconnected without sending one),
	// fall back to local token counting from accumulated delta text.
	logTokens := totalTokens
	if logTokens == 0 {
		logTokens = completion.TokenCount()
		p.logger.Debug("No usage chunk received; counted completion tokens from delta text",
			"tokens", logTokens, "provider", providerName, "model", modelID)
	}

	if logTokens > 0 {
		p.rateLimiter.ConsumeTokens(credName, logTokens)
		if modelID != "" {
			p.rateLimiter.ConsumeModelTokens(credName, modelID, logTokens)
		}
		p.logger.DebugContext(respCtx(resp), "Streaming token usage recorded", "credential", credName, "model", modelID, "tokens", totalTokens)
	}

	p.finalizeStreamingLog(logCtx, completion.TokenCount(), lastChunk, providerName, resp.StatusCode, true, trustDeepSeekNativeUsage)

	if streamErr == nil {
		p.logger.DebugContext(respCtx(resp), "Streaming response completed", "provider", providerName, "credential", credName)
	}
	return streamErr
}

func (p *Proxy) handleStreamingWithTokens(w http.ResponseWriter, resp *http.Response, credName, modelID string, logCtx *RequestLogContext, trustDeepSeekNativeUsage bool) error {
	p.logger.DebugContext(respCtx(resp), "Starting streaming response with token tracking (passthrough)",
		"credential", credName, "model", modelID,
		"content_type", resp.Header.Get("Content-Type"))

	var totalTokens int
	completion := p.newCompletionTokenAccumulator(modelID, logCtx)
	chunkCount := 0
	// Raw OpenAI-compatible passthrough: the stream is the provider's own Chat
	// Completions SSE, so the OpenAI extractor reads its usage frames.
	// trustDeepSeekNativeUsage narrows deepSeekStreamNative's effect to the
	// one credential/model combination it can actually be true for - see the
	// extractor field's own doc comment.
	usageExtractor := &openAIStreamUsageExtractor{trustDeepSeekNativeUsage: trustDeepSeekNativeUsage}

	// Kimi/Moonshot never puts its cache-write TTL split in the SSE body
	// (cache_creation_token_details stays null) — it arrives once, on the
	// initial response headers, before any chunk is read.
	cacheWrite5m, cacheWrite1h := kimiCacheWriteTTLFromHeaders(resp.Header)
	tokenUsageOpts := converter.TokenUsageExtractionOptions{
		AudioInputIncludesCachedAudio: true,
		CacheWriteTTLHeader5mTokens:   cacheWrite5m,
		CacheWriteTTLHeader1hTokens:   cacheWrite1h,
		TrustDeepSeekNativeUsage:      trustDeepSeekNativeUsage,
	}

	// Capture last chunk for usage extraction (Solution 3: Hybrid approach)
	var lastChunk []byte
	detectProviderStreamError := resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices
	providerStreamError := &proxyStreamErrorCapture{}
	providerReader := io.Reader(resp.Body)
	// Loop gate: watches the generated text for a model stuck repeating itself
	// and, in enforce mode, ends the stream there. It reads the raw upstream
	// body, so the closing chunk it adds goes through the same sanitizing and
	// usage accounting as the upstream chunks. Reports when the handler returns.
	loopGate := p.newLoopGateObserver(logCtx.Context(), logCtx, modelID, resp.StatusCode, loopgate.FormatChat)
	if loopGate != nil {
		defer loopGate.finish()
		loopGate.normalizeUsage = true // handleProviderStreaming wrapped resp.Body
		providerReader = loopGate.wrap(resp.Body)
	}
	if detectProviderStreamError {
		providerReader = io.TeeReader(providerReader, proxyStreamErrorObserver{capture: providerStreamError})
	}

	// The provider's own stream lines, for what ended the answer: this path
	// forwards an OpenAI-wire stream without a converter, so nothing else reads
	// its finish_reason (and Azure's content_filter_results) for the log.
	stops := stopinfo.NewObserver(logCtx.stops())
	var payloadBuf [][]byte
	onLine := func(chunk []byte) {
		if stops != nil {
			_, _ = stops.Write(chunk)
		}
		// Parse complete SSE lines, not individual HTTP reads: a large image
		// event may carry its usage after several stream buffer boundaries.
		payloadBuf = splitSSEPayloads(chunk, payloadBuf)
		// Counted before the usage block below so a usage object that rides the
		// same line as the answer counts that answer as already streamed — the
		// zero it reports is final only then (see rememberLastUsageFrame).
		completion.AddPayloads(payloadBuf)
		if hasUsage := chunkMayCarryTokenUsage(chunk); hasUsage {
			if logCtx != nil {
				// The image usage event isn't necessarily the stream's last data
				// frame, so it is recorded as it passes rather than from lastChunk.
				if logCtx.IsImageGeneration {
					logCtx.observeImageStreamPayloads(payloadBuf)
				}
				usage := extractTokenUsageFromPayloads(payloadBuf, tokenUsageOpts)
				if usage != nil {
					if logCtx.TokenUsage == nil {
						logCtx.TokenUsage = &converter.TokenUsage{}
					}
					// Merge rather than replace — see MergeNonZero's doc
					// comment: a web-search-only chunk's WebSearchRequests
					// must not be clobbered back to zero by a later chunk's
					// usage read that doesn't carry it.
					logCtx.TokenUsage.MergeNonZero(usage)
				}
				if info := streamUsageFrameInfo(usageExtractor, usage, len(payloadBuf) == 1, chunk); info != nil {
					logCtx.rememberLastUsageFrame(info, completion.AnswerProgress())
				}
			}

			if tokens := extractTokensFromPayloads(payloadBuf); tokens > 0 {
				totalTokens += tokens
			}
		}

		// Don't let a bare [DONE] sentinel or empty chunks overwrite a lastChunk that carries usage data.
		rememberLastStreamDataChunk(&lastChunk, chunk)
	}
	var usageLines streamUsageLines
	onChunk := func(chunk []byte) {
		chunkCount++
		usageLines.Observe(chunk, onLine)
	}

	if logCtx != nil && logCtx.HideWebSearchResults {
		providerReader = newWebSearchResultsStripReader(providerReader, func(payload []byte) {
			usage := converter.ExtractTokenUsageWithOptions(payload, tokenUsageOpts)
			if usage != nil {
				if logCtx.TokenUsage == nil {
					logCtx.TokenUsage = &converter.TokenUsage{}
				}
				logCtx.TokenUsage.MergeNonZero(usage)
			}
			if info := streamUsageFrameInfo(usageExtractor, usage, true, payload); info != nil {
				// This reader is upstream of the accumulator, so the payload's own
				// text (if any) is not in the count yet; that only makes a frame
				// look earlier than it is, i.e. falls back to the estimate instead
				// of billing nothing.
				logCtx.rememberLastUsageFrame(info, completion.AnswerProgress())
			}
		})
	}

	clientReader := normalizeSuccessfulResponseModelStream(
		promanutils.NewSanitizingSSEReader(providerReader, clientVisibleResponseModel(logCtx, modelID)),
		resp.StatusCode,
		logCtx,
		modelID,
	)
	cost := p.newSSECostRewriter(logCtx, w.Header(), func([]byte) *converter.TokenUsage { return logCtx.streamUsageSoFar() }, func() { usageLines.Finalize(onLine) })
	if err := p.streamToClient(respCtx(resp), w, clientReader, credName, metricModelID(modelID, logCtx), endpointFromLogContext(logCtx), resp.StatusCode, onChunk, nil, cost, logCtx, providerStreamError); err != nil {
		p.logStreamHandlerError(respCtx(resp), "streamToClient error in handleStreamingWithTokens", err,
			"credential", credName, "model", modelID, "chunks_received", chunkCount)
		if p.effectiveDrainUpstreamOnAbort(logCtx.Credential, modelID) {
			// Keep reading upstream to capture the real usage chunk.
			// The provider charges for the full generation regardless of client disconnect.
			drainCtx, cancel := context.WithTimeout(context.Background(), p.effectiveDrainTimeout(logCtx.Credential, modelID))
			defer cancel()
			p.drainUpstream(drainCtx, clientReader, onChunk, credName)
		}
		usageLines.Finalize(onLine)
		if detectProviderStreamError {
			err = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, err, providerStreamError)
		}
		markStreamFailure(logCtx, err)
		p.finalizeStreamingLog(logCtx, completion.TokenCount(), lastChunk, "openai", resp.StatusCode, false, trustDeepSeekNativeUsage)
		return err
	}

	usageLines.Finalize(onLine)
	var streamErr error
	if detectProviderStreamError {
		streamErr = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, nil, providerStreamError)
		if streamErr != nil {
			markStreamFailure(logCtx, streamErr)
		}
	}

	p.logger.DebugContext(respCtx(resp), "handleStreamingWithTokens completed",
		"credential", credName, "model", modelID,
		"chunks_received", chunkCount, "total_tokens", totalTokens,
		"last_chunk_len", len(lastChunk))

	// When no usage chunk arrived (provider disconnected without sending one),
	// fall back to local token counting from accumulated delta text.
	logTokens := totalTokens
	if logTokens == 0 {
		logTokens = completion.TokenCount()
		p.logger.Debug("No usage chunk received; counted completion tokens from delta text",
			"tokens", logTokens, "credential", credName, "model", modelID)
	}

	if logTokens > 0 {
		p.rateLimiter.ConsumeTokens(credName, logTokens)
		if modelID != "" {
			p.rateLimiter.ConsumeModelTokens(credName, modelID, logTokens)
		}
		p.logger.DebugContext(respCtx(resp), "Streaming token usage recorded", "credential", credName, "model", modelID, "tokens", totalTokens)
	}

	p.finalizeStreamingLog(logCtx, completion.TokenCount(), lastChunk, "openai", resp.StatusCode, false, trustDeepSeekNativeUsage)

	if streamErr == nil {
		p.logger.DebugContext(respCtx(resp), "Streaming response completed", "credential", credName)
	}
	return streamErr
}

// rememberLastUsageFrame saves the answer position with the completion count
// so the resolver can detect a running count followed by more output.
func (logCtx *RequestLogContext) rememberLastUsageFrame(info *StreamUsageInfo, answerProgress int) {
	if logCtx == nil || !shouldTrackStreamUsage(logCtx.lastUsageInfo, info) {
		return
	}
	logCtx.lastUsageInfo = info
	logCtx.lastUsageAnswerProgress = answerProgress
}

// finalizeStreamingLog extracts usage info from the last streaming chunk and logs spend to LiteLLM DB.
// fallbackCompletion is the local estimate of generated tokens.
func (p *Proxy) finalizeStreamingLog(logCtx *RequestLogContext, fallbackCompletion int, lastChunk []byte, providerName string, statusCode int, audioInputAlreadyExcludesCachedAudio bool, trustDeepSeekNativeUsage bool) {
	p.finalizeStreamingLogParsed(logCtx, fallbackCompletion, lastChunk, nil, providerName, statusCode, audioInputAlreadyExcludesCachedAudio, trustDeepSeekNativeUsage)
}

// finalChunkParse is what finalizeStreamingLog reads from its last chunk,
// given by a stream handler that has already decoded that chunk so it is not
// decoded again.
type finalChunkParse struct {
	usage      *StreamUsageInfo // the stream usage extractor's result
	errorEvent string           // extractStreamErrorEvent's result
}

// finalizeStreamingLogParsed is finalizeStreamingLog with lastChunk already
// parsed when parsed is not nil; lastChunk then only serves the error message
// of a failed (HTTP >= 400) stream.
func (p *Proxy) finalizeStreamingLogParsed(logCtx *RequestLogContext, fallbackCompletion int, lastChunk []byte, parsed *finalChunkParse, providerName string, statusCode int, audioInputAlreadyExcludesCachedAudio bool, trustDeepSeekNativeUsage bool) {
	if logCtx == nil || logCtx.Logged {
		return
	}
	if logCtx.StreamOutcome == "" {
		logCtx.StreamOutcome = "completed"
	}

	if logCtx.TokenUsage == nil {
		logCtx.TokenUsage = &converter.TokenUsage{}
	}

	// Usage merged into logCtx.TokenUsage while the stream passed is the provider's own
	// report, not an estimate: every streaming path records a usage object there as it
	// goes (tokenCapturingWriter's onChunk, handleStreamingWithTokens' onLine). It has to
	// be consulted here because a Messages stream ends with message_stop, which carries no
	// usage — so the lastChunk extractor below never sees one, and providerUsage used to
	// be false for every Messages stream, normal or empty. The per-field rules live in
	// resolveStreamUsage, shared with the proxy-like writer.
	extractor := streamUsageExtractorFor(providerName, audioInputAlreadyExcludesCachedAudio, trustDeepSeekNativeUsage)

	// presenceInfo is the provider's LAST usage frame, read for field presence only.
	// That frame is not necessarily the stream's last data chunk (Anthropic closes
	// with a usage-less message_stop), so the merging paths save its parsed form. Its
	// values are deliberately not applied here: extractors encode the same count
	// differently (Anthropic's input_tokens excludes cache, the merge path adds it),
	// so reading them second-hand would lose counts the merge already kept.
	var presenceInfo *StreamUsageInfo
	if parsed != nil {
		presenceInfo = parsed.usage
	} else {
		presenceInfo = logCtx.lastUsageInfo
	}

	// usageInfo supplies values from the stream's final data chunk, as before.
	var usageInfo *StreamUsageInfo
	if parsed != nil {
		usageInfo = parsed.usage
	} else if len(lastChunk) > 0 {
		usageInfo = extractor.ExtractUsage(lastChunk)
	}
	if usageInfo != nil {
		if usageInfo.CachedTokens > 0 {
			logCtx.TokenUsage.CachedInputTokens = usageInfo.CachedTokens
		}
		if usageInfo.CacheType != "" {
			logCtx.TokenUsage.CacheType = usageInfo.CacheType
		}
		if usageInfo.CachedAudioTokens > 0 {
			logCtx.TokenUsage.CachedAudioInputTokens = usageInfo.CachedAudioTokens
		}
		if usageInfo.AudioInputTokens > 0 {
			logCtx.TokenUsage.AudioInputTokens = usageInfo.AudioInputTokens
		}
		if usageInfo.AudioOutputTokens > 0 {
			logCtx.TokenUsage.AudioOutputTokens = usageInfo.AudioOutputTokens
		}
		if usageInfo.ImageTokens > 0 {
			logCtx.TokenUsage.ImageTokens = usageInfo.ImageTokens
		}
		if usageInfo.VideoInputTokens > 0 {
			logCtx.TokenUsage.VideoInputTokens = usageInfo.VideoInputTokens
		}
		if usageInfo.OutputImageTokens > 0 {
			logCtx.TokenUsage.OutputImageTokens = usageInfo.OutputImageTokens
		}
		if usageInfo.ReasoningTokens > 0 {
			logCtx.TokenUsage.ReasoningTokens = usageInfo.ReasoningTokens
		}
		if usageInfo.AcceptedPredictionTokens > 0 {
			logCtx.TokenUsage.AcceptedPredictionTokens = usageInfo.AcceptedPredictionTokens
		}
		if usageInfo.RejectedPredictionTokens > 0 {
			logCtx.TokenUsage.RejectedPredictionTokens = usageInfo.RejectedPredictionTokens
		}
		if usageInfo.CachedOutputTokens > 0 {
			logCtx.TokenUsage.CachedOutputTokens = usageInfo.CachedOutputTokens
		}

		if usageInfo.CacheCreationTokens > 0 {
			logCtx.TokenUsage.CacheCreationTokens = usageInfo.CacheCreationTokens
		}
		if usageInfo.CacheCreation5mTokens > 0 {
			logCtx.TokenUsage.CacheCreation5mTokens = usageInfo.CacheCreation5mTokens
		}
		if usageInfo.CacheCreation1hTokens > 0 {
			logCtx.TokenUsage.CacheCreation1hTokens = usageInfo.CacheCreation1hTokens
		}
		if usageInfo.CacheCreation12hTokens > 0 {
			logCtx.TokenUsage.CacheCreation12hTokens = usageInfo.CacheCreation12hTokens
		}
		if trustDeepSeekNativeUsage && (usageInfo.DeepSeekToolUsageReported || usageInfo.DeepSeekSearchCalls > 0 || usageInfo.DeepSeekFetchCalls > 0 || usageInfo.DeepSeekImageSearchCalls > 0) {
			logCtx.TokenUsage.DeepSeekSearchCalls = usageInfo.DeepSeekSearchCalls
			logCtx.TokenUsage.DeepSeekFetchCalls = usageInfo.DeepSeekFetchCalls
			logCtx.TokenUsage.DeepSeekImageSearchCalls = usageInfo.DeepSeekImageSearchCalls
			logCtx.TokenUsage.DeepSeekToolUsageReported = true
			// Native tools are free: a provider-reported web_search_requests
			// beside them is not a paid search.
			logCtx.TokenUsage.WebSearchRequests = 0
			logCtx.TokenUsage.WebSearchRequestsReported = true
		}
		if usageInfo.WebSearchRequests > 0 && !logCtx.TokenUsage.WebSearchRequestsReported {
			logCtx.TokenUsage.WebSearchRequests = usageInfo.WebSearchRequests
		}

		p.logger.DebugContext(logCtx.Context(), "Extracted usage from streaming response",
			"provider", providerName,
			"prompt_tokens", usageInfo.PromptTokens,
			"completion_tokens", usageInfo.CompletionTokens,
			"cached_tokens", usageInfo.CachedTokens,
			"audio_input_tokens", usageInfo.AudioInputTokens,
			"audio_output_tokens", usageInfo.AudioOutputTokens,
			"image_tokens", usageInfo.ImageTokens,
			"video_input_tokens", usageInfo.VideoInputTokens,
			"output_image_tokens", usageInfo.OutputImageTokens,
			"reasoning_tokens", usageInfo.ReasoningTokens,
			"web_search_requests", usageInfo.WebSearchRequests,
		)
	}

	_, outcome := resolveStreamUsage(streamUsageResolution{
		usage:           logCtx.TokenUsage,
		tracked:         presenceInfo,
		trackedProgress: logCtx.lastUsageAnswerProgress,
		trackedIsFinal:  parsed != nil,
		finalInfo:       usageInfo,
		answerProgress:  logCtx.answerProgress,
		answerTokens:    fallbackCompletion,
		promptEstimate:  logCtx.promptTokensEstimate,
	})
	providerUsage := outcome.providerUsage
	logCtx.TokenUsage.Normalize()
	// The router-run search/fetch loop's own usage wins over the figures read
	// from the last chunk: the loop made several upstream requests, and the
	// chunk carries only the last step's. Applied here, before the spend row
	// is written from this usage.
	if logCtx.DeepSeekToolUsage != nil {
		applyDeepSeekToolUsageTo(logCtx.TokenUsage, logCtx.DeepSeekToolUsage)
	}
	if providerUsage {
		logCtx.UsageSource = "provider"
	} else if logCtx.UsageSource == "" {
		logCtx.UsageSource = "estimated"
	}

	if logCtx.StreamOutcome != "stream_error" || logCtx.HTTPStatus < http.StatusBadRequest {
		logCtx.HTTPStatus = statusCode
	}
	if logCtx.StreamOutcome == "client_aborted" || logCtx.StreamOutcome == "stream_error" {
		logCtx.Status = "failure"
		if logCtx.StreamOutcome == "client_aborted" {
			logCtx.HTTPStatus = 499
		}
		if logCtx.ErrorMsg == "" {
			logCtx.ErrorMsg = logCtx.StreamOutcome
		}
	} else if statusCode >= 400 {
		logCtx.Status = "failure"
		if logCtx.ErrorMsg == "" {
			logCtx.ErrorMsg = extractErrorMessage(lastChunk)
		}
		logCtx.noteErrorCode(statusCode, lastChunk)
		if logCtx.ErrorBodyRaw == "" {
			// lastChunk was already streamed to the client live as it arrived
			// -- nothing to mask in hindsight, the client saw exactly this.
			logCtx.ErrorBodyRaw = extractErrorBodyRaw(lastChunk)
			logCtx.ClientResponseBody = logCtx.ErrorBodyRaw
		}
	} else if streamErr := finalStreamErrorEvent(parsed, lastChunk); streamErr != "" {
		// Provider returned HTTP 2xx but sent an error event inside the stream
		// (e.g. `data: {"error":...}`, `event: error`, response.failed). Without
		// this check such requests are logged as success and never hit ERROR.
		// Same as above: already relayed live, nothing left to mask.
		logCtx.Status = "failure"
		logCtx.ErrorMsg = streamErr
		logCtx.ErrorBodyRaw = extractErrorBodyRaw([]byte(streamErr))
		logCtx.noteErrorCode(statusCode, []byte(streamErr))
		logCtx.StreamErrorPayload = streamErr
		logCtx.ClientResponseBody = logCtx.ErrorBodyRaw
		p.logUpstreamError(logCtx.Context(), "Provider sent error event in stream", statusCode,
			logCtx.Credential, logCtx.ModelID, []byte(streamErr),
			"request_id", logCtx.RequestID)
	} else {
		logCtx.Status = "success"
		if logCtx.Credential != nil {
			p.metrics.RecordTokenUsage(logCtx.Credential.Name, logCtx.ModelID,
				logCtx.TokenUsage.PromptTokens, logCtx.TokenUsage.CompletionTokens,
				logCtx.TokenUsage.ReasoningTokens, logCtx.TokenUsage.CachedInputTokens)
		}
	}
	// TTFT: only meaningful if a real content delta actually arrived (streamToClient
	// stamps CompletionStartTime the moment it does) — a stream that errored before
	// any content, or wasn't streaming at all, has nothing to report here.
	if logCtx.Credential != nil && !logCtx.CompletionStartTime.IsZero() {
		p.metrics.RecordTTFT(logCtx.Credential.Name, logCtx.ModelID, endpointFromLogContext(logCtx),
			logCtx.CompletionStartTime.Sub(logCtx.StartTime))
	}
	if err := p.logSpendToLiteLLMDB(logCtx); err != nil {
		p.logger.WarnContext(logCtx.Context(), "Failed to queue streaming spend log",
			"error", err,
			"request_id", logCtx.RequestID,
		)
	}
	logCtx.Logged = true
}

func markStreamFailure(logCtx *RequestLogContext, err error) {
	if logCtx == nil || err == nil {
		return
	}
	logCtx.Status = "failure"
	if isClientDisconnectError(err) {
		logCtx.StreamOutcome = "client_aborted"
		logCtx.HTTPStatus = 499
		if logCtx.ErrorMsg == "" {
			logCtx.ErrorMsg = logCtx.StreamOutcome
		}
		return
	}
	logCtx.StreamOutcome = "stream_error"
	if logCtx.ErrorMsg == "" {
		logCtx.ErrorMsg = logCtx.StreamOutcome
	}
}

// extractStreamErrorEvent scans an SSE chunk (or plain JSON payload) for an
// error event sent by the provider inside an HTTP 2xx stream. It returns the
// error payload as a string, or "" when the chunk carries no error.
// Recognized shapes:
//   - data: {"error": {...}}              (OpenAI-style mid-stream error)
//   - data: {"type":"error", ...}         (Anthropic `event: error`)
//   - data: {"type":"response.failed"...} (Responses API failed event)
//   - bare JSON object with the same shapes (non-SSE final chunk)
func extractStreamErrorEvent(chunk []byte) string {
	if len(chunk) == 0 {
		return ""
	}

	checkPayload := func(payload string) string {
		var evt struct {
			Type  string          `json:"type"`
			Error json.RawMessage `json:"error"`
		}
		if err := json.Unmarshal([]byte(payload), &evt); err != nil {
			return ""
		}
		hasError := len(evt.Error) > 0 && string(evt.Error) != "null"
		if isStreamErrorEvent(evt.Type, hasError) {
			return payload
		}
		return ""
	}

	found := ""
	sawDataLine := false
	for _, line := range strings.Split(string(chunk), "\n") {
		line = strings.TrimRight(line, "\r")
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		sawDataLine = true
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" || payload == "[DONE]" {
			continue
		}
		if errPayload := checkPayload(payload); errPayload != "" {
			found = errPayload
		}
	}
	if found != "" {
		return found
	}

	// Non-SSE chunk: try the whole payload as a single JSON object.
	if !sawDataLine {
		return checkPayload(strings.TrimSpace(string(chunk)))
	}
	return ""
}

// finalStreamErrorEvent is extractStreamErrorEvent(lastChunk), taken from
// parsed when the stream handler has already decoded lastChunk.
func finalStreamErrorEvent(parsed *finalChunkParse, lastChunk []byte) string {
	if parsed != nil {
		return parsed.errorEvent
	}
	return extractStreamErrorEvent(lastChunk)
}

func isStreamErrorEvent(eventType string, hasError bool) bool {
	return hasError || eventType == "error" || eventType == "response.error" || eventType == "response.failed"
}

// drainUpstream reads from body until EOF, ctx expiry, or an error, calling
// onChunk for every read. Invoked after a client disconnects so that the usage
// chunk emitted by the provider at the end of the stream is captured for
// accurate spend logging — the provider charges for the full generation
// regardless of whether the client waited for it.
// Must be called from the same goroutine that already owns body (no concurrent reads).
func (p *Proxy) drainUpstream(ctx context.Context, body io.Reader, onChunk func([]byte), credName string) {
	buf := make([]byte, 4096)
	drained := 0
	for {
		select {
		case <-ctx.Done():
			p.logger.Debug("Upstream drain timeout", "credential", credName, "bytes_drained", drained)
			return
		default:
		}
		n, err := body.Read(buf)
		if n > 0 {
			drained += n
			if onChunk != nil {
				onChunk(buf[:n])
			}
		}
		if err != nil {
			p.logger.Debug("Upstream drain complete", "credential", credName, "bytes_drained", drained)
			return
		}
	}
}

type streamInitialCommitGate struct {
	pending []byte
	capture proxyStreamErrorCapture
}

func (g *streamInitialCommitGate) Observe(chunk []byte) (payload string, ready bool) {
	if len(chunk) == 0 {
		return "", false
	}
	g.pending = append(g.pending, chunk...)
	if payload := g.capture.Observe(chunk); payload != "" {
		return payload, false
	}
	if len(g.pending) > streamInitialCommitBufferLimit {
		return "", true
	}

	trimmed := bytes.TrimSpace(g.pending)
	if len(trimmed) == 0 {
		return "", false
	}
	if looksLikeEventStream(trimmed) {
		return "", nextSSEFrameEnd(g.pending) >= 0
	}
	// A read may stop in the first SSE field name. Committing on "da" or
	// "eve" would lose the chance to classify the first error before masking.
	for _, field := range [...]string{"data:", "event:", "id:", "retry:"} {
		if len(trimmed) < len(field) && bytes.HasPrefix([]byte(field), trimmed) {
			return "", false
		}
	}
	if frameMayCarryStreamError(trimmed) {
		if payload := extractStreamErrorEvent(trimmed); payload != "" {
			return payload, false
		}
	}
	return "", true
}

func (g *streamInitialCommitGate) FinalizeTerminalError() string {
	if payload := g.capture.Finalize(); payload != "" {
		return payload
	}
	trimmed := bytes.TrimSpace(g.pending)
	if frameMayCarryStreamError(trimmed) {
		return extractStreamErrorEvent(trimmed)
	}
	return ""
}

func (g *streamInitialCommitGate) Release() []byte {
	pending := g.pending
	g.pending = nil
	return pending
}

// replayReadCloser serves bytes already read from a stream before handing reads
// back to it, then surfaces the read error that ended the peek (if any) once
// the prefix is drained. Close always closes the underlying body.
type replayReadCloser struct {
	prefix []byte
	err    error
	rest   io.ReadCloser
}

func (r *replayReadCloser) Read(p []byte) (int, error) {
	if len(r.prefix) > 0 {
		n := copy(p, r.prefix)
		r.prefix = r.prefix[n:]
		return n, nil
	}
	if r.err != nil {
		return 0, r.err
	}
	return r.rest.Read(p)
}

func (r *replayReadCloser) Close() error {
	return r.rest.Close()
}

// peekStreamStartError reads a successful (2xx) streaming response up to its
// first complete frame -- the same point streamToClient's initial commit gate
// waits for before writing anything downstream, so nothing reaches the client
// later than before. If that frame is a terminal error event, its payload is
// returned so the caller can treat the attempt like an HTTP error response and
// retry it on another credential. Either way resp.Body is replaced with a reader
// that replays the peeked bytes, so a caller that decides not to retry still
// forwards the stream exactly as received.
func peekStreamStartError(resp *http.Response) string {
	var gate streamInitialCommitGate
	buf := make([]byte, 4096)
	var readErr error
	payload := ""
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			var ready bool
			payload, ready = gate.Observe(buf[:n])
			if payload != "" || ready {
				break
			}
		}
		if err != nil {
			payload = gate.FinalizeTerminalError()
			readErr = err
			break
		}
	}
	resp.Body = &replayReadCloser{prefix: gate.Release(), err: readErr, rest: resp.Body}
	return payload
}

// peekStreamFirstToken extends peekStreamStartError with a first-token budget.
// It reads a successful (2xx) streaming response until the first generated
// token (time-to-first-token) or until budget expires, whichever comes first.
// The stream-start terminal-error check is kept: a stream whose first event is
// a retryable error still returns its payload.
//
// When budget <= 0 this is exactly peekStreamStartError: it stops at the first
// complete SSE frame and never waits for content. When budget > 0 it keeps
// reading past that frame until ttftScanState sees a detectable generated
// token (content, reasoning, tool call or refusal). On a budget miss it
// returns timedOut=true with the body already closed through closeBody, and
// the caller must treat the attempt as failed and retry elsewhere -- no bytes
// have been forwarded downstream, so a transparent retry is still possible.
//
// closeBody is the caller's once-guarded closer, not resp.Body itself: the
// timer has to close the body to unblock a stalled Read, and passing the same
// closer the caller uses elsewhere is what keeps a timeout from closing it
// twice.
//
// capHit reports that the peek committed because the buffer cap was reached
// before a token; the caller logs it, since the remaining budget is then
// abandoned by design (bounded memory).
//
// On any other outcome resp.Body is replaced with a replayReadCloser holding
// every byte read here, so the normal streaming path forwards the response
// exactly as received.
func peekStreamFirstToken(resp *http.Response, budget time.Duration, closeBody func()) (payload string, timedOut bool, capHit bool) {
	if budget <= 0 {
		return peekStreamStartError(resp), false, false
	}
	var gate streamInitialCommitGate
	var scan ttftScanState
	buf := make([]byte, 4096)
	var readErr error
	isSSE := false
	committed := false
	shapeDecided := false
	contentSeen := false

	deadline := startStreamReadDeadline(closerFunc(closeBody), budget)
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			// Feed every read to the scanner, including bytes that arrive
			// before isSSE latches. A TCP boundary can split the "data: "
			// prefix of the first frame across two Reads; scanning only the
			// post-latch bytes would hand the scanner an unparseable fragment
			// and hide real content. ttftScanState accumulates raw bytes and
			// only extracts complete lines, so non-SSE traffic is harmless.
			if scan.observe(chunk) {
				contentSeen = true
			}
			var ready bool
			payload, ready = gate.Observe(chunk)
			if payload != "" {
				break
			}
			if !isSSE && !committed {
				isSSE = looksLikeEventStream(bytes.TrimSpace(gate.pending))
			}
			if ready {
				committed = true
			}
			if isSSE {
				if committed && !shapeDecided && sseFrameHasData(gate.pending) {
					shapeDecided = true
					if !streamTTFTDetectable(gate.pending) {
						// The stream shape is not one the TTFT scanner
						// understands (e.g. Gemini's raw candidates[] SSE).
						// Waiting for a token it can never see would turn every
						// healthy response into a timeout, so commit as before.
						break
					}
				}
				if contentSeen {
					break
				}
				// Never hold an unbounded amount of keep-alive-only traffic.
				// The cap is larger than the commit gate's because a real
				// preamble can be verbose; hitting it commits (bounded
				// memory) and reports capHit so the caller can log it.
				if len(gate.pending) > streamFirstTokenBufferLimit {
					capHit = true
					break
				}
			} else if committed {
				// Not an SSE stream (or not parseable as one): there is no
				// first-token marker to wait for, so commit as before.
				break
			}
		}
		if err != nil {
			payload = gate.FinalizeTerminalError()
			readErr = err
			break
		}
	}
	deadline.disarm()
	// A deadline that fired is the budget miss. A read error that is itself a
	// timeout (a transport-level timeout, not our timer) is treated the same
	// way: before any content, it means the attempt cannot be served, and
	// forwarding the broken stream would be worse than retrying another
	// credential. deadline.fired stays the primary signal because the timer
	// closes the body, which some readers report as a plain "closed" error.
	if !contentSeen && payload == "" && (deadline.fired.Load() || isTimeoutError(readErr)) {
		return "", true, capHit
	}
	resp.Body = &replayReadCloser{prefix: gate.Release(), err: readErr, rest: resp.Body}
	return payload, false, capHit
}

// sseFrameHasData reports whether the accumulated SSE bytes contain a "data:"
// line -- a real event rather than a comment/keep-alive frame (": ping",
// "event: ping", "id: ...", "retry: ..."). The first-token shape is decided
// only once such a frame arrives, so a leading keep-alive cannot latch the
// stream as unrecognizable and disable the budget for the whole attempt.
func sseFrameHasData(b []byte) bool {
	for _, line := range bytes.Split(b, []byte("\n")) {
		if bytes.HasPrefix(bytes.TrimSpace(line), []byte("data:")) {
			return true
		}
	}
	return false
}

// streamTTFTDetectable reports whether the bytes read so far are in one of the
// stream shapes ttftScanState can find a first generated token in: OpenAI chat
// completions ("choices"), Anthropic Messages ("content_block_delta" or the
// event "type"), and the Responses API (also "type"). A provider whose raw SSE
// uses another shape -- Gemini/Vertex's candidates[] is the one in this router
// today -- would never match, so a first-token budget must not be applied to
// it: every healthy response would look like a timeout.
func streamTTFTDetectable(b []byte) bool {
	return bytes.Contains(b, []byte(`"choices"`)) ||
		bytes.Contains(b, []byte(`"content_block_delta"`)) ||
		bytes.Contains(b, []byte(`"type"`))
}

func (p *Proxy) streamToClient(
	ctx context.Context,
	w http.ResponseWriter,
	reader io.Reader,
	credName string,
	modelID string,
	endpoint string,
	statusCode int,
	onChunk func([]byte),
	onWriteErr func(),
	cost *sseCostRewriter,
	logCtx *RequestLogContext,
	providerErrors ...*proxyStreamErrorCapture,
) error {
	_, ok := w.(http.Flusher)
	if !ok {
		p.logger.ErrorContext(ctx, "Streaming not supported", "credential", credName)
		WriteErrorInternal(w, "Streaming Not Supported")
		return fmt.Errorf("streaming not supported")
	}
	controller := http.NewResponseController(w)

	buf := streamBufPool.Get().(*[]byte)
	defer streamBufPool.Put(buf)

	// TTFT detection and onChunk observe the stream before client filtering. A real
	// content/tool/reasoning delta can straddle multiple Read calls, or be
	// preceded by content-free SSE events (ping, role-only delta) that arrive in
	// their own Read — so lines accumulate across reads via ttftScan until a
	// complete line yields actual content, rather than stamping
	// CompletionStartTime on the first non-empty Read regardless of content.
	var ttftScan ttftScanState
	ttftPending := logCtx != nil && logCtx.CompletionStartTime.IsZero()
	var lastFlush time.Time
	// flushPending tracks whether the most recent write was buffered rather
	// than flushed (coalescing skip below). It is guaranteed to be flushed
	// before this function returns — see the unconditional check on every
	// loop-exit path — fixing the bug where a terminal Read() returning (0,
	// io.EOF) never reached the "if n > 0" block at all, leaving any
	// buffered tail stuck for the rest of the connection's lifetime.
	// KNOWN LIMITATION (not fixed by this flag): a chunk written just before
	// a live upstream pause can still sit unflushed for the pause's whole
	// duration, since this loop is blocked synchronously in reader.Read()
	// and nothing forces a flush until the next Read() returns. Closing that
	// gap needs a timer-driven background flush with its own
	// synchronization against concurrent Write() — deliberately out of scope
	// here; see TestStreamToClient_FlushesTailOnMidStreamPause.
	flushPending := false
	var responseIDScanner clientResponseIDScanner
	if statusCode == 0 {
		statusCode = http.StatusOK
	}
	finishFilter := p.newChatPostFinishFilter(ctx, w.Header(), endpoint, statusCode, modelID, logCtx)
	echoFilter := responsesStreamEchoFilter{echo: responsesStreamEchoFor(w.Header(), endpoint, statusCode, logCtx)}
	preflightEnabled := statusCode >= http.StatusOK && statusCode < http.StatusMultipleChoices
	committed := !preflightEnabled
	if !preflightEnabled {
		w.WriteHeader(statusCode)
	}
	var initialCommit streamInitialCommitGate
	if cost != nil {
		cost.observe = onChunk
		defer func() {
			// On a write error the caller can drain the rest of the upstream.
			// Give its usage observer the bytes already read before it does.
			if onChunk != nil && len(cost.events.pending) > 0 {
				onChunk(cost.events.pending)
			}
		}()
	}

	writeStreamChunk := func(chunk []byte) error {
		if len(chunk) == 0 {
			return nil
		}
		// Set write deadline before each write — keeps active streams alive,
		// terminates if client stops reading for streamChunkWriteTimeout.
		_ = controller.SetWriteDeadline(time.Now().Add(streamChunkWriteTimeout))
		if _, writeErr := w.Write(chunk); writeErr != nil {
			if isClientDisconnectError(writeErr) {
				p.logger.DebugContext(ctx, "Client disconnected during streaming", "error", writeErr, "credential", credName)
				p.recordAbortedRequest(credName, endpoint, modelID)
			} else {
				p.logger.ErrorContext(ctx, "Failed to write streaming chunk", "error", writeErr, "credential", credName)
			}
			if onWriteErr != nil {
				onWriteErr()
			}
			return writeErr
		}
		// Coalesce flushes within streamFlushCoalesceWindow: always flush the
		// first chunk (TTFT); in between, skip a flush if the previous one was
		// very recent — bursty reads (e.g. an upstream that batches several SSE
		// frames per write) then cost one syscall, not N. Whatever gets skipped
		// here is guaranteed to be flushed before this function returns (see
		// the unconditional flushPending check below) — do NOT rely on "err !=
		// nil" to force a flush from inside this block: a terminal Read()
		// commonly returns (0, io.EOF), which never enters "if n > 0" at all.
		now := time.Now()
		if lastFlush.IsZero() || now.Sub(lastFlush) >= streamFlushCoalesceWindow {
			if flushErr := p.flushStreaming(ctx, controller, credName); flushErr != nil {
				if isClientDisconnectError(flushErr) {
					p.logger.DebugContext(ctx, "Client disconnected during streaming flush", "error", flushErr, "credential", credName)
					p.recordAbortedRequest(credName, endpoint, modelID)
				}
				if onWriteErr != nil {
					onWriteErr()
				}
				return flushErr
			}
			lastFlush = now
			flushPending = false
		} else {
			flushPending = true
		}
		return nil
	}

	writeEarlyStreamError := func(payload string) error {
		if cost != nil && onChunk != nil {
			onChunk(initialCommit.Release())
		}
		// The sanitizer has already replaced the provider's text with "Request
		// failed". A refusal named only in that text would become a 502, so
		// classify the provider's own event.
		for _, capture := range providerErrors {
			if raw := capture.Finalize(); upstreamerror.IsContentPolicyRefusal([]byte(raw)) {
				payload = raw
				break
			}
		}
		statusCode := statusCodeFromProviderStreamError(payload)
		clientBody := maskedUpstreamErrorBody(statusCode, logContextRequestID(logCtx), []byte(payload))
		markProxyProviderStreamError(logCtx, statusCode, payload, string(clientBody))
		if logCtx != nil {
			logCtx.StreamOutcome = "stream_error"
		}
		p.rememberImagePolicyRefusal(logCtx, statusCode, []byte(payload))
		writeProviderStreamErrorBeforeCommit(w, statusCode, clientBody)
		if onWriteErr != nil {
			onWriteErr()
		}
		return proxyProviderStreamError{payload: payload, statusCode: statusCode, beforeCommit: true}
	}

	for {
		n, err := reader.Read(*buf)
		if n > 0 {
			chunk := (*buf)[:n]
			responseIDScanner.observe(logCtx, chunk)
			if ttftPending {
				if ttftScan.observe(chunk) {
					logCtx.markFirstToken()
					ttftPending = false
				} else if ttftScan.total > streamTTFTDetectionLimit {
					ttftPending = false
				}
				if !ttftPending {
					ttftScan = ttftScanState{}
				}
			}
			if onChunk != nil && cost == nil {
				onChunk(chunk)
			}

			if !committed {
				payload, ready := initialCommit.Observe(chunk)
				if payload != "" {
					return writeEarlyStreamError(payload)
				}
				if ready {
					chunk = initialCommit.Release()
					w.WriteHeader(statusCode)
					committed = true
				}
			}
			if committed {
				out := finishFilter.filter(cost.rewrite(chunk, false), false)
				if writeErr := writeStreamChunk(echoFilter.filter(out, false)); writeErr != nil {
					return writeErr
				}
			}
		}
		if err != nil {
			var tail []byte
			if !committed {
				if payload := initialCommit.FinalizeTerminalError(); payload != "" {
					return writeEarlyStreamError(payload)
				}
				w.WriteHeader(statusCode)
				tail = initialCommit.Release()
			}
			out := finishFilter.filter(cost.rewrite(tail, true), true)
			if writeErr := writeStreamChunk(echoFilter.filter(out, true)); writeErr != nil {
				return writeErr
			}
			if flushPending {
				// No need to clear flushPending here — every path below
				// returns immediately, so nothing would ever read it again.
				if flushErr := p.flushStreaming(ctx, controller, credName); flushErr != nil {
					if isClientDisconnectError(flushErr) {
						p.logger.DebugContext(ctx, "Client disconnected during streaming flush", "error", flushErr, "credential", credName)
						p.recordAbortedRequest(credName, endpoint, modelID)
					}
					if onWriteErr != nil {
						onWriteErr()
					}
					return flushErr
				}
			}
			if err != io.EOF {
				if sink, ok := w.(responseStreamErrorSink); ok {
					sink.setStreamError(err)
				}
				p.logStreamHandlerError(ctx, "Streaming read error", err, "credential", credName)
				return err
			}
			return nil
		}
	}
}

func (p *Proxy) flushStreaming(ctx context.Context, controller *http.ResponseController, credName string) (retErr error) {
	defer func() {
		if r := recover(); r != nil {
			p.logger.ErrorContext(ctx, "Flusher panic", "panic", r, "credential", credName)
			retErr = fmt.Errorf("flusher panic: %v", r)
		}
	}()
	if err := controller.Flush(); err != nil {
		switch {
		case isClientDisconnectError(err):
			// Disconnects are logged once by the caller; don't double-log here.
		case errors.Is(err, http.ErrNotSupported):
			p.logger.ErrorContext(ctx, "Streaming not supported", "credential", credName)
		default:
			p.logger.ErrorContext(ctx, "Flusher error", "error", err, "credential", credName)
		}
		return err
	}
	return nil
}

// handleResponsesAPIStreaming handles streaming for Responses API requests.
// It first converts the provider stream to OpenAI Chat Completions SSE format,
// then converts that to Responses API SSE format.
// The optional onComplete callback is invoked with the fully-built Response
// once the stream finishes (used for store persistence).
// meta (may be nil) is used to echo store/previous_response_id/metadata fields
// back in every emitted SSE response object.
func (p *Proxy) handleResponsesAPIStreaming(
	w http.ResponseWriter,
	resp *http.Response,
	cred *config.CredentialConfig,
	modelID string,
	logCtx *RequestLogContext,
	onComplete func(*responses.Response),
	meta ...*responses.ResponsesMetadata,
) error {
	p.logger.DebugContext(respCtx(resp), "Starting Responses API streaming", "credential", cred.Name, "provider", cred.Type)
	publicModel := clientVisibleResponseModel(logCtx, modelID)

	// For providers that need transformation (Vertex, Anthropic, Bedrock),
	// first transform to OpenAI Chat Completions SSE, then to Responses API SSE.
	// For OpenAI (passthrough), the stream is already in Chat Completions SSE format.

	// Use realModelID for provider dispatch (e.g. isAnthropicBedrockModel check),
	// keep modelID (alias) as DisplayModelID so response chunks show the alias.
	converterModelID := modelID
	if logCtx != nil && logCtx.RealModelID != "" {
		converterModelID = logCtx.RealModelID
	}
	conv := converter.New(cred.EffectiveProviderType(), converter.RequestMode{
		ModelID:        converterModelID,
		DisplayModelID: publicModel,
		IsStreaming:    true,
		Stops:          logCtx.stops(),
	})

	// Extract optional metadata for field echoing (nil is fine — echoing is skipped)
	var reqMeta *responses.ResponsesMetadata
	if len(meta) > 0 {
		reqMeta = meta[0]
	}

	// Create a wrapper transformer that chains:
	// Provider SSE -> Chat Completions SSE -> Responses API SSE
	transformer := func(r io.Reader, _ string, w io.Writer) error {
		if conv.IsPassthrough() {
			p.logger.DebugContext(respCtx(resp), "Responses API streaming: passthrough mode (Chat Completions SSE → Responses SSE)",
				"model", modelID, "provider", cred.Type)
			usageOptions := tokenUsageExtractionOptionsForResponse(modelID, converterModelID, cred, resp.Header)
			return responses.TransformChatStreamToResponsesWithMetaAndUsage(
				r, w, publicModel, reqMeta, usageOptions.AudioInputIncludesCachedAudio,
				usageOptions.CacheWriteTTLHeader5mTokens, usageOptions.CacheWriteTTLHeader1hTokens, onComplete,
			)
		}

		p.logger.DebugContext(respCtx(resp), "Responses API streaming: converted mode (Provider SSE → Chat Completions SSE → Responses SSE)",
			"model", modelID, "provider", cred.Type)

		// Non-passthrough providers: first convert to Chat Completions SSE via pipe
		pr, pw := io.Pipe()
		var transformErr error
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			transformErr = conv.StreamTo(r, pw)
			if transformErr != nil {
				p.logger.ErrorContext(respCtx(resp), "Responses API streaming: provider→ChatCompletions transform failed",
					"error", transformErr, "provider", cred.Type)
				_ = pw.CloseWithError(transformErr)
			} else {
				p.logger.DebugContext(respCtx(resp), "Responses API streaming: provider→ChatCompletions transform completed OK",
					"provider", cred.Type)
				_ = pw.Close()
			}
		}()

		// Then convert Chat Completions SSE to Responses API SSE. Not Kimi here —
		// this branch is for providers needing native-format conversion (Vertex,
		// Anthropic, Bedrock), none of which need the header-sourced TTL fallback.
		err := responses.TransformChatStreamToResponsesWithMetaAndUsage(
			pr, w, publicModel, reqMeta, false, 0, 0, onComplete,
		)
		_ = pr.Close()
		wg.Wait() // ensure goroutine completes before reading transformErr
		if err != nil {
			p.logger.ErrorContext(respCtx(resp), "Responses API streaming: ChatCompletions→Responses transform failed",
				"error", err, "provider", cred.Type)
			return err
		}
		if transformErr != nil {
			p.logger.ErrorContext(respCtx(resp), "Responses API streaming: provider transform error after Responses transform",
				"error", transformErr, "provider", cred.Type)
		}
		return transformErr
	}

	return p.handleTransformedStreaming(w, resp, cred.Name, modelID, string(cred.Type), transformer, logCtx, conv.IsPassthrough(), deepSeekNativeCapableFor(modelID, converterModelID, cred))
}

func (p *Proxy) handleMessagesAPIStreaming(
	w http.ResponseWriter,
	resp *http.Response,
	cred *config.CredentialConfig,
	modelID string,
	logCtx *RequestLogContext,
	metadata anthropicconv.MessagesAdapterMetadata,
	passthrough bool,
) error {
	publicModel := clientVisibleResponseModel(logCtx, modelID)
	converterModelID := modelID
	if logCtx != nil && logCtx.RealModelID != "" {
		converterModelID = logCtx.RealModelID
	}
	if passthrough {
		// Already a Messages API stream: relay it rather than round-trip it through
		// Chat Completions, which loses thinking signatures and other blocks.
		transformer := func(reader io.Reader, _ string, writer io.Writer) error {
			return anthropicconv.PassthroughMessagesStream(reader, writer, publicModel)
		}
		return p.handleTransformedStreaming(w, resp, cred.Name, modelID, "messages", transformer, logCtx, true, deepSeekNativeCapableFor(modelID, converterModelID, cred))
	}
	conv := converter.New(cred.EffectiveProviderType(), converter.RequestMode{
		ModelID:        converterModelID,
		DisplayModelID: publicModel,
		IsStreaming:    true,
		Stops:          logCtx.stops(),
	})
	cacheWrite5m, cacheWrite1h := kimiCacheWriteTTLFromHeaders(resp.Header)
	transformer := func(reader io.Reader, _ string, writer io.Writer) error {
		if conv.IsPassthrough() {
			return anthropicconv.TransformChatStreamToMessages(reader, writer, publicModel, metadata, cacheWrite5m, cacheWrite1h)
		}
		chatReader, chatWriter := io.Pipe()
		var providerErr error
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			providerErr = conv.StreamTo(reader, chatWriter)
			if providerErr != nil {
				_ = chatWriter.CloseWithError(providerErr)
				return
			}
			_ = chatWriter.Close()
		}()
		// Not Kimi here — this branch is for providers needing native-format
		// conversion (Vertex, Anthropic, Bedrock), none of which need the
		// header-sourced TTL fallback.
		err := anthropicconv.TransformChatStreamToMessages(chatReader, writer, publicModel, metadata, 0, 0)
		_ = chatReader.Close()
		wg.Wait()
		if err != nil {
			return err
		}
		return providerErr
	}
	return p.handleTransformedStreaming(w, resp, cred.Name, modelID, "messages", transformer, logCtx, conv.IsPassthrough(), deepSeekNativeCapableFor(modelID, converterModelID, cred))
}

// handleChatFromResponsesStreaming handles a responses_only model's streaming
// response (see config.ModelRPMConfig.ResponsesOnly / orchestrator.go's
// ChatRequestToResponses branch): AIR called the provider's native
// /v1/responses on the client's behalf, so the raw upstream SSE is already
// Responses-API-shaped -- no provider-specific pre-conversion is needed
// (unlike handleMessagesAPIStreaming's Bedrock/Anthropic case), since a
// responses_only credential speaks OpenAI's own Responses API wire format
// directly. Convert it to Chat Completions SSE for the client, which called
// /v1/chat/completions.
func (p *Proxy) handleChatFromResponsesStreaming(
	w http.ResponseWriter,
	resp *http.Response,
	cred *config.CredentialConfig,
	modelID string,
	logCtx *RequestLogContext,
) error {
	publicModel := clientVisibleResponseModel(logCtx, modelID)
	realModelID := modelID
	if logCtx != nil && logCtx.RealModelID != "" {
		realModelID = logCtx.RealModelID
	}
	transformer := func(reader io.Reader, _ string, writer io.Writer) error {
		return responses.TransformResponsesStreamToChat(reader, publicModel, writer)
	}
	return p.handleTransformedStreaming(w, resp, cred.Name, modelID, "chat_from_responses", transformer, logCtx, true, deepSeekNativeCapableFor(modelID, realModelID, cred))
}

// handleNativeResponsesStreaming handles Responses API streaming via the Phase 4
// ProviderResponses converter (Vertex AI, Anthropic). The provider SSE is converted
// directly to Responses API SSE format by the provider-specific StreamTo implementation.
func (p *Proxy) handleNativeResponsesStreaming(
	w http.ResponseWriter,
	resp *http.Response,
	provResponses responses.ProviderResponses,
	modelID string,
	logCtx *RequestLogContext,
	onComplete func(*responses.Response),
	meta *responses.ResponsesMetadata,
) error {
	credName := ""
	var cred *config.CredentialConfig
	if logCtx.Credential != nil {
		cred = logCtx.Credential
		credName = cred.Name
	}
	realModelID := modelID
	if logCtx.RealModelID != "" {
		realModelID = logCtx.RealModelID
	}
	transformer := func(r io.Reader, _ string, ww io.Writer) error {
		return provResponses.StreamTo(r, ww, clientVisibleResponseModel(logCtx, modelID), meta, onComplete)
	}
	return p.handleTransformedStreaming(w, resp, credName, modelID, "native_responses", transformer, logCtx, true, deepSeekNativeCapableFor(modelID, realModelID, cred))
}

// handlePassthroughResponsesStreaming handles Responses API streaming for codex models
// that natively support the /v1/responses endpoint. The provider SSE stream is forwarded
// to the client as-is.
//
// Token counts and the optional save callback are driven by the response.completed SSE
// event. Because the event payload can be very large (full response JSON with reasoning),
// it often spans multiple 8 KB buffer reads. This function reassembles lines
// (newResponsesStreamLines) so that a data: line that arrives in pieces is complete
// before JSON parsing, avoiding the silent json.Unmarshal failures that would otherwise
// leave totalTokens = 0 and the store callback never invoked.
func (p *Proxy) handlePassthroughResponsesStreaming(
	w http.ResponseWriter,
	resp *http.Response,
	credName, modelID string,
	logCtx *RequestLogContext,
	onComplete func(*responses.Response),
	usageOptions ...converter.TokenUsageExtractionOptions,
) error {
	p.logger.DebugContext(respCtx(resp), "Starting passthrough Responses API streaming",
		"credential", credName, "model", modelID)

	// A non-2xx response is not a stream to relay -- it's an upstream error
	// the Codex passthrough path, by design, otherwise forwards byte-for-byte
	// to the client ("the provider SSE stream is forwarded to the client
	// as-is", see the doc comment above). That design is correct for a 2xx
	// stream -- Codex-native SSE is not worth reparsing -- but silently
	// extended to error bodies too: a production incident showed a
	// passthrough-responses credential's raw 400 body (its own
	// "permission_error" type and provider-specific code, e.g.
	// "session_blocked_by_cyber_policy") reaching the client verbatim, with
	// no masking at all, because nothing upstream of streamToClient ever
	// special-cased the status here. Read and classify it instead, the same
	// way the non-streaming and native-streaming paths already do.
	if resp.StatusCode >= http.StatusBadRequest {
		body, readErr := p.readLimitedResponseBody(resp.Body)
		if readErr != nil {
			body = nil
		}
		// A content-policy refusal is the request's fault, so the client is
		// answered 400 whatever status the provider used -- the same mapping
		// the non-streaming and native-streaming paths apply.
		statusCode := resp.StatusCode
		if readErr == nil {
			if mapped, ok := statusCodeFromProviderBodyError(statusCode, body); ok {
				statusCode = mapped
			}
		}
		masked := maskedUpstreamErrorBody(statusCode, logContextRequestID(logCtx), body)
		p.logger.WarnContext(respCtx(resp), "Passthrough Responses API request completed with error status",
			"credential", credName, "model", modelID, "status_code", statusCode)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Content-Length", fmt.Sprintf("%d", len(masked)))
		dropRepresentationIntegrityHeaders(w.Header())
		p.rememberImagePolicyRefusal(logCtx, statusCode, body)
		w.WriteHeader(statusCode)
		_, writeErr := w.Write(masked)
		if logCtx != nil {
			logCtx.Status = "failure"
			logCtx.HTTPStatus = statusCode
			logCtx.ErrorMsg = classifiedErrorMessage(statusCode, body)
			logCtx.ErrorBodyRaw = extractErrorBodyRaw(body)
			logCtx.ClientResponseBody = extractErrorBodyRaw(masked)
		}
		return writeErr
	}

	tokenUsageOptions := converter.TokenUsageExtractionOptions{AudioInputIncludesCachedAudio: true}
	if len(usageOptions) > 0 {
		tokenUsageOptions = usageOptions[0]
	}
	audioInputAlreadyExcludesCachedAudio := !tokenUsageOptions.AudioInputIncludesCachedAudio

	var (
		totalTokens           int
		chunkCount            int
		lastRawChunk          []byte           // last raw buffer for fallback in finalizeStreamingLog
		completedEventPayload []byte           // JSON payload of response.completed (used instead of lastRawChunk)
		completedEventParse   *finalChunkParse // what finalizeStreamingLog reads from completedEventPayload
		lines                 = newResponsesStreamLines()
		completion            = p.newCompletionTokenAccumulator(modelID, logCtx)
		detectStreamError     = resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices
		providerStreamError   = &proxyStreamErrorCapture{}
	)
	providerReader := io.Reader(resp.Body)
	if loopGate := p.newLoopGateObserver(logCtx.Context(), logCtx, modelID, resp.StatusCode, loopgate.FormatResponses); loopGate != nil {
		defer loopGate.finish()
		providerReader = loopGate.wrap(resp.Body)
	}
	if detectStreamError {
		providerReader = io.TeeReader(providerReader, proxyStreamErrorObserver{capture: providerStreamError})
	}

	onChunk := func(chunk []byte) {
		chunkCount++
		completion.AddChunk(chunk)
		// Same [DONE]-skip as handleStreamingWithTokens: don't overwrite a useful
		// lastRawChunk with the bare sentinel — keeps the usage event accessible.
		rememberLastStreamDataChunk(&lastRawChunk, chunk)

		// SSE data: lines can be arbitrarily long (e.g. response.completed with reasoning)
		// and will be split across multiple 8 KB buffer reads.
		lines.Observe(chunk, func(line []byte) {
			// Some Responses-compatible upstreams emit "data:{...}" without the space.
			jsonData := responsesStreamDataPayload(line)
			if jsonData == nil {
				return
			}
			// The stream is relayed as it is (Codex passthrough): its status and
			// incomplete_details.reason are what ended the answer.
			logCtx.stops().ObservePayload(jsonData)

			// The terminal event is decoded once: its typed usage, the usage
			// finalizeStreamingLog would otherwise extract from it again, and
			// the whole response only when it is stored.
			event, ok := parseResponsesTerminalEvent(jsonData)
			if !ok {
				// A failed turn is billed for what it consumed: its usage is
				// read from the last chunk, the images it drew here.
				if logCtx != nil && bytes.Contains(jsonData, sseResponseFailedNeedle) {
					logCtx.observeImageToolTokens(jsonData)
				}
				return
			}
			payload := bytes.Clone(jsonData) // line is only valid during this call
			if usage := event.typedUsage(); usage != nil {
				totalTokens = usage.TotalTokens
				if logCtx != nil {
					if logCtx.TokenUsage == nil {
						logCtx.TokenUsage = &converter.TokenUsage{}
					}
					cachedTokens, cachedAudioTokens := converterutil.NormalizeCachedAudioBreakdown(
						usage.InputTokensDetails.CachedTokens,
						usage.InputTokensDetails.CachedAudioTokens,
					)
					logCtx.TokenUsage.PromptTokens = usage.InputTokens
					logCtx.TokenUsage.CompletionTokens = usage.OutputTokens
					logCtx.TokenUsage.CachedInputTokens = cachedTokens
					logCtx.TokenUsage.CachedAudioInputTokens = cachedAudioTokens
					logCtx.TokenUsage.CacheCreationTokens = usage.InputTokensDetails.CacheCreationTokens
					if logCtx.TokenUsage.CacheCreationTokens == 0 {
						logCtx.TokenUsage.CacheCreationTokens = usage.InputTokensDetails.CacheWriteTokens
					}
					if details := usage.InputTokensDetails.CacheCreationTokenDetails; details != nil {
						logCtx.TokenUsage.CacheCreation5mTokens = details.Ephemeral5mInputTokens
						logCtx.TokenUsage.CacheCreation1hTokens = details.Ephemeral1hInputTokens
					}
					if details := usage.InputTokensDetails.CacheWriteTokensDetails; details != nil {
						logCtx.TokenUsage.CacheCreation12hTokens = details.TTL12hTokens
						if logCtx.TokenUsage.CacheCreation5mTokens == 0 && logCtx.TokenUsage.CacheCreation1hTokens == 0 {
							logCtx.TokenUsage.CacheCreation5mTokens = details.TTL30mTokens
						}
						// Alibaba's Qwen4 splits its explicit cache write into a
						// five-minute and a one-hour part; the one-hour write is
						// billed at the price above the five-minute one.
						if logCtx.TokenUsage.CacheCreation5mTokens == 0 && logCtx.TokenUsage.CacheCreation1hTokens == 0 {
							logCtx.TokenUsage.CacheCreation5mTokens = details.TTL5mTokens
							logCtx.TokenUsage.CacheCreation1hTokens = details.TTL1hTokens
						}
					}
					logCtx.TokenUsage.AudioInputTokens = normalizeStreamAudioInput(
						usage.InputTokensDetails.AudioTokens,
						cachedTokens,
						cachedAudioTokens,
						audioInputAlreadyExcludesCachedAudio,
					)
					logCtx.TokenUsage.AudioOutputTokens = usage.OutputTokensDetails.AudioTokens
					logCtx.TokenUsage.ReasoningTokens = usage.OutputTokensDetails.ReasoningTokens
					if usage.ServerToolUse != nil {
						logCtx.TokenUsage.WebSearchRequests = usage.ServerToolUse.WebSearchRequests
					}
					// The typed usage above has no room for provider extensions:
					// xAI's server-side tool counters, images of a built-in
					// image_generation tool in response.output, Alibaba's cache
					// mode in x_details, the reasoning accounting (total_tokens)
					// and the provider's own cost.
					logCtx.TokenUsage.MergeUsageExtensions(
						converter.ExtractTokenUsageWithOptions(payload, tokenUsageOptions))
				}
			} else if logCtx != nil {
				// No usage object, but the tool's own token report stands alone.
				logCtx.observeImageToolTokens(payload)
			}
			completedEventPayload = payload
			completedEventParse = event.finalChunkParse(payload, audioInputAlreadyExcludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
			if onComplete != nil {
				if response, ok := decodeTerminalResponse(payload); ok {
					onComplete(response)
				}
			}
		})
	}

	clientReader := normalizeSuccessfulResponseModelStream(
		promanutils.NewSanitizingSSEReader(providerReader, clientVisibleResponseModel(logCtx, modelID)),
		resp.StatusCode,
		logCtx,
		modelID,
	)
	cost := p.newSSECostRewriter(logCtx, w.Header(), func([]byte) *converter.TokenUsage { return logCtx.streamUsageSoFar() }, nil)
	if err := p.streamToClient(respCtx(resp), w, clientReader, credName, metricModelID(modelID, logCtx), endpointFromLogContext(logCtx), resp.StatusCode, onChunk, nil, cost, logCtx, providerStreamError); err != nil {
		p.logStreamHandlerError(respCtx(resp), "streamToClient error in handlePassthroughResponsesStreaming", err,
			"credential", credName, "model", modelID, "chunks_received", chunkCount)
		if p.effectiveDrainUpstreamOnAbort(logCtx.Credential, modelID) {
			drainCtx, cancel := context.WithTimeout(context.Background(), p.effectiveDrainTimeout(logCtx.Credential, modelID))
			defer cancel()
			p.drainUpstream(drainCtx, clientReader, onChunk, credName)
		}
		finalChunk, finalParse := lastRawChunk, (*finalChunkParse)(nil)
		if len(completedEventPayload) > 0 {
			finalChunk, finalParse = completedEventPayload, completedEventParse
		}
		if detectStreamError {
			err = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, err, providerStreamError)
		}
		markStreamFailure(logCtx, err)
		p.finalizeStreamingLogParsed(logCtx, completion.TokenCount(), finalChunk, finalParse, "openai", resp.StatusCode, audioInputAlreadyExcludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
		return err
	}

	var streamErr error
	if detectStreamError {
		streamErr = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, nil, providerStreamError)
		if streamErr != nil {
			markStreamFailure(logCtx, streamErr)
		}
	}

	p.logger.DebugContext(respCtx(resp), "handlePassthroughResponsesStreaming completed",
		"credential", credName, "model", modelID,
		"chunks_received", chunkCount, "total_tokens", totalTokens)

	logTokens := totalTokens
	if logTokens == 0 {
		logTokens = completion.TokenCount()
	}

	if logTokens > 0 {
		p.rateLimiter.ConsumeTokens(credName, logTokens)
		if modelID != "" {
			p.rateLimiter.ConsumeModelTokens(credName, modelID, logTokens)
		}
		p.logger.DebugContext(respCtx(resp), "Streaming token usage recorded",
			"credential", credName, "model", modelID, "tokens", totalTokens)
	}

	// Prefer the parsed response.completed payload for detailed token extraction.
	// The raw lastRawChunk may contain only `data: [DONE]` with no usage info.
	// completedEventParse already holds what finalizeStreamingLog reads from the
	// payload, so the payload is not decoded again.
	finalChunk, finalParse := lastRawChunk, (*finalChunkParse)(nil)
	if len(completedEventPayload) > 0 {
		finalChunk, finalParse = completedEventPayload, completedEventParse
	}

	p.finalizeStreamingLogParsed(logCtx, completion.TokenCount(), finalChunk, finalParse, "openai", resp.StatusCode, audioInputAlreadyExcludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
	return streamErr
}
