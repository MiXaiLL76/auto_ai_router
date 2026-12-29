package converter

import (
	"math"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// CacheTypeExplicit is the TokenUsage.CacheType value Alibaba/Qwen sets
// (usage.prompt_tokens_details.cache_type) when a request used an explicit
// cache marker (cache_control:{"type":"ephemeral"}), as opposed to implicit
// (automatic) caching, which reports no cache_type at all.
const CacheTypeExplicit = "ephemeral"

// TokenUsage.ReasoningAccounting values: how the provider counted reasoning
// tokens relative to completion_tokens in one response.
const (
	// ReasoningAccountingIncluded: completion_tokens already contains the
	// reasoning tokens (OpenAI semantics, total = prompt + completion).
	ReasoningAccountingIncluded = "included"
	// ReasoningAccountingAdditive: reasoning tokens come on top of
	// completion_tokens (xAI, total = prompt + completion + reasoning).
	ReasoningAccountingAdditive = "additive"
)

// TokenUsage is a universal format for token usage across all providers.
// Used by converters to return usage data without circular dependencies.
type TokenUsage struct {
	PromptTokens           int
	CompletionTokens       int
	AudioInputTokens       int
	AudioOutputTokens      int
	CachedInputTokens      int
	CachedAudioInputTokens int
	CacheCreationTokens    int
	CacheCreation5mTokens  int
	CacheCreation1hTokens  int
	// CacheCreation12hTokens is the 12-hour cache-write tier (OpenAI's
	// prompt_cache_retention:"12h", reported in
	// usage.prompt_tokens_details.cache_write_tokens_details.ttl_12h_tokens).
	// It is a separate tier from the 30-minute/5m and 1h writes because it is
	// priced apart, and a single request may carry both at once — so each tier
	// is billed at its own rate rather than one rate chosen by the top TTL.
	CacheCreation12hTokens int
	// CacheType is the explicit-cache mode marker from
	// usage.prompt_tokens_details.cache_type, or in the Responses API from
	// usage.x_details[].prompt_tokens_details.cache_type (Alibaba/Qwen returns
	// CacheTypeExplicit when the request ran with an explicit cache marker).
	// Empty means the request did not use explicit cache — any cached_tokens
	// then come from implicit (automatic) caching. Explicit and implicit
	// cache are mutually exclusive per request/model; CacheType decides which
	// tariff cached read tokens are billed at (see models.CalculateTokenCosts).
	CacheType                string
	CachedOutputTokens       int
	OutputTextTokens         int
	ReasoningTokens          int
	AcceptedPredictionTokens int
	RejectedPredictionTokens int
	ImageCount               int // Number of images to generate (1-10)
	ImageTokens              int // Input image tokens (PDF pages included)
	VideoInputTokens         int // Input video tokens, priced apart from images
	OutputImageTokens        int // Generated image/video tokens
	WebSearchRequests        int // Built-in web search tool calls/requests
	WebSearchContextSize     string
	// WebFetchRequests counts the billable built-in web fetches: a fetch the
	// router executed that returned page content. A failed or empty fetch is
	// not billable and is not counted here.
	WebFetchRequests int
	// MoonshotSearchRequests counts the router's own successful, non-empty
	// Moonshot Basic searches. It is separate from WebSearchRequests because
	// the two are priced apart (Moonshot's own tariff, not the model's
	// built-in search tariff) and because the operation's type must be known
	// from the call the router actually made.
	MoonshotSearchRequests int
	// MoonshotSearchProRequests counts the router's own successful,
	// non-empty Moonshot Pro searches.
	MoonshotSearchProRequests int
	// MoonshotFetchRequests counts the router's own successful Moonshot
	// fetches -- the ones that returned page content.
	MoonshotFetchRequests int
	// DeepSeekSearchCalls, DeepSeekFetchCalls and DeepSeekImageSearchCalls
	// count the native DeepSeek server tools (deepseek_web_search,
	// deepseek_read_url) the provider executed inside the request
	// (usage.server_tool_use.tool_search/tool_fetch/tool_image_search).
	// These calls are free at DeepSeek -- only the tokens they add to the
	// context are billed -- and are logged apart from WebSearchRequests,
	// which counts the paid searchers (the router's own adapter and other
	// providers' built-in web search).
	DeepSeekSearchCalls      int
	DeepSeekFetchCalls       int
	DeepSeekImageSearchCalls int
	// DeepSeekToolUsageReported is true when the provider sent the
	// server_tool_use object with the DeepSeek counters: their zero is then
	// authoritative, and a response's citations must not turn into a paid
	// web_search_requests count.
	DeepSeekToolUsageReported bool
	// ImageBilling carries per-image pricing inputs for image generation/edit
	// requests (nil otherwise). A pointer keeps TokenUsage comparable.
	ImageBilling *ImageBillingDetails

	// ServerToolUsageReported is true when the provider reported a
	// server-side tool usage object (xAI usage.server_side_tool_usage_details).
	// The counters it carries, zeros included, are then authoritative: a zero
	// there means no billable executions rather than missing data, so neither
	// output items nor citations may stand in for it. Only when the object
	// lacks web_search_calls or image_generation_calls do WebSearchRequests
	// and the image tool counts fall back to those, as without the object.
	ServerToolUsageReported bool
	XSearchCalls            int // X Search calls (logged; X Search bills per fetched item)
	XSearchPosts            int // X posts fetched across all X Search calls, not de-duplicated
	XSearchProfiles         int // X user profiles fetched across all X Search calls
	CodeExecutionCalls      int // code_execution (alias code_interpreter)
	AttachmentSearchCalls   int // attachment_search over files attached to the request
	CollectionsSearchCalls  int // collections_search (alias file_search)
	MCPCalls                int // remote MCP calls (only their tokens are billed)
	// WebSearchRequestsReported marks a search-only counter (Responses tool_usage).
	// Its zero is authoritative without resetting counters for other tools.
	WebSearchRequestsReported bool
	// ImageToolGenerations and ImageToolEdits count the images a built-in
	// image_generation tool produced inside a chat/Responses request, priced
	// at the image model's own tariff (ModelPrice.ImageGenerationToolModel).
	ImageToolGenerations int
	ImageToolEdits       int
	// ImageToolTokens is the provider's own token meter for that tool when it
	// reports one (OpenAI Responses tool_usage.image_gen); it is billed at the
	// image model's token rates instead of per image.
	ImageToolTokens ImageToolTokens
	// ReasoningAccounting is how this response counted reasoning tokens
	// (ReasoningAccountingIncluded/Additive), detected from its total_tokens;
	// empty when the response does not tell. Prices opt into using it with
	// reasoning_tokens_accounting: "auto".
	ReasoningAccounting string
	// ProviderCostUSD is the provider's own figure for what the request cost
	// us (xAI usage.cost_in_usd_ticks, aggregators' usage.cost). It is kept
	// for reconciliation only and never added to the billed price.
	ProviderCostUSD float64
	// InitialPromptTokens is the prompt of the first upstream request when a
	// generation was continued over several (Gemini long decode): PromptTokens
	// then sums every request's prompt, which re-reads the output so far, while
	// this stays the size of the context the client sent. Logged, never billed.
	InitialPromptTokens int
}

// ImageToolTokens is a built-in image_generation tool's token usage, which
// the provider reports outside the main model's usage.
type ImageToolTokens struct {
	InputText   int
	InputImage  int
	OutputImage int
	OutputText  int
	// Model is the image model the answer names, empty when it names none or
	// the report counts nothing.
	Model string
	// Reported marks a report seen; its zeros are authoritative.
	Reported bool
}

// IsZero reports whether the report counts no tokens at all.
func (t ImageToolTokens) IsZero() bool {
	return t.InputText == 0 && t.InputImage == 0 && t.OutputImage == 0 && t.OutputText == 0
}

// UsedImageTool reports whether a built-in image_generation tool produced
// anything to bill: the token report decides when there is one, zeros
// included, and the image count otherwise.
func (tu *TokenUsage) UsedImageTool() bool {
	if tu.ImageToolTokens.Reported {
		return !tu.ImageToolTokens.IsZero()
	}
	return tu.ImageToolGenerations > 0 || tu.ImageToolEdits > 0
}

// HasServerToolUsage reports whether the per-tool counters are worth logging:
// the provider reported a server-side tool usage object (even one counting
// web searches only, or nothing at all), or a built-in tool other than web
// search, which has fields of its own, was used.
func (tu *TokenUsage) HasServerToolUsage() bool {
	if tu == nil {
		return false
	}
	if tu.ServerToolUsageReported {
		return true
	}
	for _, counter := range tu.serverToolCounters() {
		if *counter > 0 {
			return true
		}
	}
	return tu.DeepSeekToolUsageReported || tu.DeepSeekSearchCalls > 0 || tu.DeepSeekFetchCalls > 0 || tu.DeepSeekImageSearchCalls > 0
}

// serverToolCounters lists the built-in tool counters other than
// WebSearchRequests, for the code that treats them all alike.
func (tu *TokenUsage) serverToolCounters() [9]*int {
	return [...]*int{
		&tu.XSearchCalls, &tu.XSearchPosts, &tu.XSearchProfiles,
		&tu.CodeExecutionCalls, &tu.AttachmentSearchCalls, &tu.CollectionsSearchCalls,
		&tu.MCPCalls, &tu.ImageToolGenerations, &tu.ImageToolEdits,
	}
}

// Image request operations used by per-image price tiers.
const (
	ImageOperationGeneration = "generation"
	ImageOperationEdit       = "edit"
)

// ImageBillingDetails holds the request and response facts that per-image
// price tiers depend on, beyond the plain ImageCount.
type ImageBillingDetails struct {
	// Operation is ImageOperationGeneration or ImageOperationEdit.
	Operation string
	// RequestParams are the request's short scalar parameters (e.g.
	// "resolution", "quality", "layer_decomposition"), keys and values lower-cased.
	RequestParams map[string]string
	// OutputPixels lists width×height of each delivered image in response
	// order; 0 means that image's size is unknown.
	OutputPixels []int64
	// InputImages is the number of source images the request carried.
	InputImages int
}

func (tu *TokenUsage) Normalize() *TokenUsage {
	if tu == nil {
		return nil
	}
	tu.PromptTokens = converterutil.NonNegativeTokenCount(tu.PromptTokens)
	tu.CompletionTokens = converterutil.NonNegativeTokenCount(tu.CompletionTokens)
	tu.AudioInputTokens = converterutil.NonNegativeTokenCount(tu.AudioInputTokens)
	tu.AudioOutputTokens = converterutil.NonNegativeTokenCount(tu.AudioOutputTokens)
	tu.CachedInputTokens, tu.CachedAudioInputTokens = converterutil.NormalizeCachedAudioBreakdown(
		tu.CachedInputTokens,
		tu.CachedAudioInputTokens,
	)
	tu.CacheCreationTokens = converterutil.NonNegativeTokenCount(tu.CacheCreationTokens)
	tu.CacheCreation5mTokens = converterutil.NonNegativeTokenCount(tu.CacheCreation5mTokens)
	tu.CacheCreation1hTokens = converterutil.NonNegativeTokenCount(tu.CacheCreation1hTokens)
	tu.CacheCreation12hTokens = converterutil.NonNegativeTokenCount(tu.CacheCreation12hTokens)
	if tu.CacheCreationTokens == 0 {
		tu.CacheCreationTokens = tu.CacheCreation5mTokens + tu.CacheCreation1hTokens + tu.CacheCreation12hTokens
	}
	// Each TTL tier is capped so the three can never together bill more than the
	// aggregate: 5m first, then 1h, then 12h takes whatever remains.
	if tu.CacheCreation5mTokens > tu.CacheCreationTokens {
		tu.CacheCreation5mTokens = tu.CacheCreationTokens
	}
	if tu.CacheCreation1hTokens > tu.CacheCreationTokens-tu.CacheCreation5mTokens {
		tu.CacheCreation1hTokens = tu.CacheCreationTokens - tu.CacheCreation5mTokens
	}
	if tu.CacheCreation12hTokens > tu.CacheCreationTokens-tu.CacheCreation5mTokens-tu.CacheCreation1hTokens {
		tu.CacheCreation12hTokens = tu.CacheCreationTokens - tu.CacheCreation5mTokens - tu.CacheCreation1hTokens
	}
	tu.CachedOutputTokens = converterutil.NonNegativeTokenCount(tu.CachedOutputTokens)
	tu.OutputTextTokens = converterutil.NonNegativeTokenCount(tu.OutputTextTokens)
	tu.ReasoningTokens = converterutil.NonNegativeTokenCount(tu.ReasoningTokens)
	tu.AcceptedPredictionTokens = converterutil.NonNegativeTokenCount(tu.AcceptedPredictionTokens)
	tu.RejectedPredictionTokens = converterutil.NonNegativeTokenCount(tu.RejectedPredictionTokens)
	tu.ImageCount = converterutil.NonNegativeTokenCount(tu.ImageCount)
	tu.ImageTokens = converterutil.NonNegativeTokenCount(tu.ImageTokens)
	tu.VideoInputTokens = converterutil.NonNegativeTokenCount(tu.VideoInputTokens)
	tu.OutputImageTokens = converterutil.NonNegativeTokenCount(tu.OutputImageTokens)
	tu.WebSearchRequests = converterutil.NonNegativeTokenCount(tu.WebSearchRequests)
	tu.WebFetchRequests = converterutil.NonNegativeTokenCount(tu.WebFetchRequests)
	tu.MoonshotSearchRequests = converterutil.NonNegativeTokenCount(tu.MoonshotSearchRequests)
	tu.MoonshotSearchProRequests = converterutil.NonNegativeTokenCount(tu.MoonshotSearchProRequests)
	tu.MoonshotFetchRequests = converterutil.NonNegativeTokenCount(tu.MoonshotFetchRequests)
	tu.DeepSeekSearchCalls = converterutil.NonNegativeTokenCount(tu.DeepSeekSearchCalls)
	tu.DeepSeekFetchCalls = converterutil.NonNegativeTokenCount(tu.DeepSeekFetchCalls)
	tu.DeepSeekImageSearchCalls = converterutil.NonNegativeTokenCount(tu.DeepSeekImageSearchCalls)
	if tu.WebSearchRequests > 0 || tu.WebSearchContextSize != "" {
		tu.WebSearchContextSize = NormalizeWebSearchContextSize(tu.WebSearchContextSize)
	}
	for _, counter := range tu.serverToolCounters() {
		*counter = converterutil.NonNegativeTokenCount(*counter)
	}
	if tu.ReasoningAccounting != ReasoningAccountingIncluded && tu.ReasoningAccounting != ReasoningAccountingAdditive {
		tu.ReasoningAccounting = ""
	}
	if !(tu.ProviderCostUSD > 0) || math.IsInf(tu.ProviderCostUSD, 0) {
		tu.ProviderCostUSD = 0
	}
	return tu
}

// Total returns the sum of prompt and completion tokens.
func (tu *TokenUsage) Total() int {
	if tu == nil {
		return 0
	}
	return tu.PromptTokens + tu.CompletionTokens
}

// IsZero reports whether every billable field is at its zero value, i.e. no
// provider was ever actually contacted for this request (or its response
// carried no usage at all). Used to distinguish "nothing to bill" from
// "something was consumed but we can't price it" — only the latter should
// fail closed when no price is available.
func (tu *TokenUsage) IsZero() bool {
	if tu == nil {
		return true
	}
	// Neither a reported tool usage object whose counters are all zero nor
	// the reasoning accounting verdict is consumption.
	usage := *tu
	usage.ServerToolUsageReported = false
	usage.WebSearchRequestsReported = false
	usage.ImageToolTokens.Reported = false
	usage.ReasoningAccounting = ""
	return usage == TokenUsage{}
}

// MergeNonZero copies every non-zero/non-empty field from src into tu,
// leaving tu's existing value in place wherever src's is zero/empty.
//
// This matters for streaming: a provider (or an upstream AIR/proxy-type
// credential relaying frames) can split usage-relevant fields across
// multiple SSE chunks — e.g. a WebSearchRequests-bearing chunk arriving
// separately from the chunk carrying prompt/completion tokens. A plain
// "*dst = *src" per-chunk overwrite silently loses whatever the earlier
// chunk had set (since a later chunk's zero value for that field replaces
// it) — this method fixes that by only ever raising a field, never
// resetting one to zero because a later read didn't happen to touch it.
func (tu *TokenUsage) MergeNonZero(src *TokenUsage) {
	if tu == nil || src == nil {
		return
	}
	if src.PromptTokens != 0 {
		tu.PromptTokens = src.PromptTokens
	}
	if src.CompletionTokens != 0 {
		tu.CompletionTokens = src.CompletionTokens
	}
	if src.AudioInputTokens != 0 {
		tu.AudioInputTokens = src.AudioInputTokens
	}
	if src.AudioOutputTokens != 0 {
		tu.AudioOutputTokens = src.AudioOutputTokens
	}
	if src.CachedInputTokens != 0 {
		tu.CachedInputTokens = src.CachedInputTokens
	}
	if src.CachedAudioInputTokens != 0 {
		tu.CachedAudioInputTokens = src.CachedAudioInputTokens
	}
	if src.CacheCreationTokens != 0 {
		tu.CacheCreationTokens = src.CacheCreationTokens
	}
	if src.CacheCreation5mTokens != 0 {
		tu.CacheCreation5mTokens = src.CacheCreation5mTokens
	}
	if src.CacheCreation1hTokens != 0 {
		tu.CacheCreation1hTokens = src.CacheCreation1hTokens
	}
	if src.CacheCreation12hTokens != 0 {
		tu.CacheCreation12hTokens = src.CacheCreation12hTokens
	}
	if src.CachedOutputTokens != 0 {
		tu.CachedOutputTokens = src.CachedOutputTokens
	}
	if src.OutputTextTokens != 0 {
		tu.OutputTextTokens = src.OutputTextTokens
	}
	if src.ReasoningTokens != 0 {
		tu.ReasoningTokens = src.ReasoningTokens
	}
	if src.AcceptedPredictionTokens != 0 {
		tu.AcceptedPredictionTokens = src.AcceptedPredictionTokens
	}
	if src.RejectedPredictionTokens != 0 {
		tu.RejectedPredictionTokens = src.RejectedPredictionTokens
	}
	if src.ImageCount != 0 {
		tu.ImageCount = src.ImageCount
	}
	if src.ImageTokens != 0 {
		tu.ImageTokens = src.ImageTokens
	}
	if src.VideoInputTokens != 0 {
		tu.VideoInputTokens = src.VideoInputTokens
	}
	if src.OutputImageTokens != 0 {
		tu.OutputImageTokens = src.OutputImageTokens
	}
	if src.WebSearchContextSize != "" {
		tu.WebSearchContextSize = src.WebSearchContextSize
	}
	if src.ImageBilling != nil {
		tu.ImageBilling = src.ImageBilling
	}
	if src.InitialPromptTokens != 0 {
		tu.InitialPromptTokens = src.InitialPromptTokens
	}
	tu.MergeUsageExtensions(src)
}

// MergeUsageExtensions merges from src only what the generic usage
// extraction derives beyond token counts: the built-in tool counters (with
// the same cumulative semantics as MergeNonZero), the cache mode, the
// reasoning accounting and the provider's own cost. MergeNonZero ends with
// it; stream handlers that read token counts from a typed usage object call
// it directly so they do not drop these.
func (tu *TokenUsage) MergeUsageExtensions(src *TokenUsage) {
	if tu == nil || src == nil {
		return
	}
	tu.mergeToolUsage(src)
	if src.CacheType != "" {
		tu.CacheType = src.CacheType
	}
	// The verdict travels with the reasoning tokens it was read from: the
	// chunk that last reported them decides it, and one that does not settle
	// it (e.g. no total_tokens) clears an earlier verdict rather than leaving
	// it to describe figures it was not read from; the price row's fixed
	// setting then applies.
	if src.ReasoningTokens != 0 || src.ReasoningAccounting != "" {
		tu.ReasoningAccounting = src.ReasoningAccounting
	}
	if src.ProviderCostUSD != 0 {
		tu.ProviderCostUSD = src.ProviderCostUSD
	}
}

// mergeToolUsage merges the built-in tool counters. A provider-reported tool
// usage object is cumulative for the whole request (xAI repeats it on every
// usage-bearing stream chunk, and the terminal event carries the total), so
// the latest reported object replaces the counters outright, zeros included:
// summing them would bill repeated stream events twice, and keeping an
// earlier non-zero value would override the provider's authoritative zero.
// Once such an object was seen, counts derived from output items or
// citations of later chunks no longer apply. Without one, a non-zero count
// replaces the earlier one, as in MergeNonZero. The image_generation tool's
// token report is cumulative the same way and replaces the earlier one.
func (tu *TokenUsage) mergeToolUsage(src *TokenUsage) {
	if src.ImageToolTokens.Reported {
		tu.ImageToolTokens = src.ImageToolTokens
	}
	replaceSearch := src.WebSearchRequestsReported || src.ServerToolUsageReported
	if replaceSearch || !tu.WebSearchRequestsReported && !tu.ServerToolUsageReported {
		mergeToolCounter(&tu.WebSearchRequests, src.WebSearchRequests, replaceSearch)
	}
	tu.WebSearchRequestsReported = tu.WebSearchRequestsReported || src.WebSearchRequestsReported
	replace := src.ServerToolUsageReported
	if !replace && tu.ServerToolUsageReported {
		return // Keep the authoritative counters.
	}
	tu.ServerToolUsageReported = replace
	// WebFetchRequests is the router's own count of the fetches it executed,
	// never a provider-reported counter, so it is added rather than replaced:
	// a provider's zero must not erase the fetches the router already billed
	// for, and two sources of the same figure must not add up to twice it.
	tu.WebFetchRequests += converterutil.NonNegativeTokenCount(src.WebFetchRequests)
	// The Moonshot counters are the router's own counts of the calls it
	// executed, never provider-reported ones, so they are added rather than
	// replaced: a provider's zero must not erase the calls the router
	// already billed.
	tu.MoonshotSearchRequests += converterutil.NonNegativeTokenCount(src.MoonshotSearchRequests)
	tu.MoonshotSearchProRequests += converterutil.NonNegativeTokenCount(src.MoonshotSearchProRequests)
	tu.MoonshotFetchRequests += converterutil.NonNegativeTokenCount(src.MoonshotFetchRequests)
	// The DeepSeek native counters are provider-reported and cumulative for
	// the whole request (the last usage frame carries the totals), so the
	// latest report replaces them, zeros included; without a report a
	// non-zero count replaces the earlier one.
	replaceDeepSeek := src.DeepSeekToolUsageReported
	mergeToolCounter(&tu.DeepSeekSearchCalls, src.DeepSeekSearchCalls, replaceDeepSeek)
	mergeToolCounter(&tu.DeepSeekFetchCalls, src.DeepSeekFetchCalls, replaceDeepSeek)
	mergeToolCounter(&tu.DeepSeekImageSearchCalls, src.DeepSeekImageSearchCalls, replaceDeepSeek)
	tu.DeepSeekToolUsageReported = tu.DeepSeekToolUsageReported || src.DeepSeekToolUsageReported
	srcCounters := src.serverToolCounters()
	for i, counter := range tu.serverToolCounters() {
		mergeToolCounter(counter, *srcCounters[i], replace)
	}
}

func mergeToolCounter(dst *int, src int, replace bool) {
	if replace || src != 0 {
		*dst = src
	}
}

// TokenCosts contains cost breakdown by token type
type TokenCosts struct {
	InputCost       float64
	OutputCost      float64
	AudioInputCost  float64
	AudioOutputCost float64
	ReasoningCost   float64
	CachedInputCost float64
	// ExplicitCachedInputCost is the cost of cached prompt tokens read in
	// explicit cache mode (Alibaba/Qwen CacheType == CacheTypeExplicit),
	// billed at the model's explicit_cache_read_input_token_cost tariff. When
	// the model has no explicit tariff configured (or it's free via
	// CacheReadInputTokensFree), this instead holds the cost computed at the
	// implicit cache-read rate — i.e. the same amount CachedInputCost would
	// have held without this feature. It is kept separate from CachedInputCost
	// (which stays zero whenever CacheType == CacheTypeExplicit) so spend logs
	// can attribute the two cache tariffs independently; both are added into
	// TotalCost.
	ExplicitCachedInputCost float64
	CacheCreationCost       float64
	CachedOutputCost        float64
	PredictionCost          float64
	ImageCost               float64
	VideoInputCost          float64
	WebSearchCost           float64
	// WebFetchCost is the built-in web fetch charge: billed per successful
	// call (a fetch that returned page content), never by tokens, and part of
	// TotalCost exactly once.
	WebFetchCost float64
	// MoonshotSearchCost is the charge for the router's own Moonshot Basic
	// searches, at the tool price table's search_cost_per_call.
	MoonshotSearchCost float64
	// MoonshotSearchProCost is the charge for the router's own Moonshot Pro
	// searches, at the tool price table's search_pro_cost_per_call.
	MoonshotSearchProCost float64
	// MoonshotFetchCost is the charge for the router's own Moonshot fetches,
	// at the tool price table's fetch_cost_per_call.
	MoonshotFetchCost float64
	// Built-in server-side tool charges other than web search. Each is billed
	// per unit (call, fetched X post/profile, generated image), never by
	// tokens, and is part of TotalCost exactly once.
	XSearchCost             float64
	CodeExecutionCost       float64
	AttachmentSearchCost    float64
	CollectionsSearchCost   float64
	ImageGenerationToolCost float64
	// ToolUsageCost is the sum of every built-in tool charge above, web search
	// included. It is a breakdown figure already contained in TotalCost.
	ToolUsageCost     float64
	TotalCost         float64
	MarginPercent     float64
	MarginFixedAmount float64
	MarginTotalAmount float64
}

func NormalizeWebSearchContextSize(size string) string {
	switch size {
	case "low", "medium", "high":
		return size
	default:
		return "medium"
	}
}
