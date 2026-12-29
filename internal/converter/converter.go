// Package converter defines the shared request and response conversion contracts between provider dialects.
package converter

import (
	"bytes"
	"cmp"
	"io"
	"math"
	"math/big"
	"strings"

	// goccy/go-json instead of encoding/json: the only json.* use in this file
	// is ExtractTokenUsageWithOptions/ExtractTotalTokensAndUsageWithOptions's
	// Unmarshal below, called on every non-streaming response purely to pull
	// a small "usage" object (and a couple of adjacent fields) out of a body
	// that may carry a large unrelated payload. Benchmarked ~6.5x faster than
	// encoding/json on that shape (skip-large-unwanted-array cost dominates,
	// not reflection). Both entry points share one Unmarshal call per
	// response (plan item G) rather than each running their own.
	json "github.com/goccy/go-json"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	openaiconv "github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/converter/vertex"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// RequestMode holds context parameters for a conversion session.
type RequestMode struct {
	IsImageGeneration bool // true for /images/generations requests
	IsImageEdit       bool // true for /images/edits requests
	IsEmbeddings      bool // true for /embeddings requests
	IsStreaming       bool // true for streaming (stream: true) requests
	IsResponsesAPI    bool // true when the outbound request uses /v1/responses
	// IsSystemOne is true for /v1/systemone requests (the native System One
	// API). The body goes upstream as is (the orchestrator has already put the
	// provider's model id in it) and the reply comes back unconverted: no
	// chat/messages/responses conversion and no chat-only field cleanup.
	IsSystemOne bool
	// AllowDeepSeekNative is true when the request goes to a credential that can
	// run DeepSeek's own server tools (deepseek_tools + a DeepSeek model): their
	// native tool names are passed through instead of dropped.
	AllowDeepSeekNative bool
	// MessagesPassthrough marks a native Messages request. Bedrock still needs
	// its InvokeModel envelope and binary stream decoding.
	MessagesPassthrough bool
	ModelID             string // real provider model name (URL construction, format detection)
	DisplayModelID      string // alias to echo in responses; falls back to ModelID when empty
	ContentType         string // original request content type (needed for multipart endpoints)
	// BaseURL is the credential's configured base_url. Only used to
	// recognize genuine OpenAI, OpenRouter, Mistral and Z.AI among the
	// servers that speak OpenAI's wire protocol (see
	// openaiconv.RejectsContextManagement, openaiconv.IsOpenRouterHost,
	// openaiconv.IsMistralOpenAIEndpoint, openaiconv.IsZAIOpenAIEndpoint) --
	// provider Type alone can't tell them apart, since all are configured as
	// type: "openai".
	BaseURL string
	// ImageBudget bounds the image downloads performed while converting this
	// request. A request may carry several image_url parts, and each one is
	// fetched separately; without a shared budget the added latency is the
	// sum of the per-fetch timeouts. A nil budget means every download runs
	// with its own timeout only.
	ImageBudget *converterutil.ImageFetchBudget
	// IsVLLM is true when the credential's *original* configured type is
	// config.ProviderTypeVLLM. Needed separately from providerType (the
	// constructor argument to New) because CredentialConfig.EffectiveProviderType
	// deliberately normalizes vLLM to config.ProviderTypeOpenAI before it ever
	// reaches the converter -- vLLM speaks the OpenAI wire protocol, so it must
	// be routed through the same "default" switch case, not a dedicated one.
	// That normalization means providerType alone can never distinguish a real
	// vLLM deployment from any other OpenAI-compatible destination once inside
	// RequestFrom; the vLLM-only exceptions below need this instead.
	IsVLLM bool
	// Stops, when set, receives what the provider said ended the answer: the
	// finish_reason the client gets, the provider's own stop reason, the
	// provider-specific refusal category and, on Bedrock, the guardrail
	// action. The converters write it as they parse the response's terminal
	// event, so nothing has to be buffered or re-read for the log. Nil when
	// the caller has no log context to fill (tests, internal conversions).
	Stops *stopinfo.Sink
}

// responseModel returns the model name to embed in response/streaming output.
// Uses DisplayModelID (alias) when set, so the client sees the name it requested.
func (m RequestMode) responseModel() string {
	if m.DisplayModelID != "" {
		return m.DisplayModelID
	}
	return m.ModelID
}

// responseModelAliasWriter rewrites complete SSE lines before forwarding them.
// It buffers incomplete lines so model replacement still works when the JSON payload
// is split across multiple upstream writes.
type responseModelAliasWriter struct {
	w        io.Writer
	oldModel string
	newModel string
	pending  []byte
}

func (w *responseModelAliasWriter) Write(p []byte) (int, error) {
	w.pending = append(w.pending, p...)
	for {
		lineEnd := bytes.IndexByte(w.pending, '\n')
		if lineEnd < 0 {
			break
		}
		line := w.pending[:lineEnd+1]
		if _, err := w.w.Write(openaiconv.ReplaceModelInBody(line, w.oldModel, w.newModel)); err != nil {
			return 0, err
		}
		w.pending = w.pending[lineEnd+1:]
	}
	return len(p), nil
}

func (w *responseModelAliasWriter) Flush() error {
	if len(w.pending) == 0 {
		return nil
	}
	_, err := w.w.Write(openaiconv.ReplaceModelInBody(w.pending, w.oldModel, w.newModel))
	w.pending = nil
	return err
}

// ProviderConverter performs request/response conversion for a specific provider.
// Initialize with New() and use RequestFrom/ResponseTo/StreamTo methods.
type ProviderConverter struct {
	providerType config.ProviderType
	mode         RequestMode
	// inputTexts caches the original embedding request texts so that
	// GeminiEmbeddingToOpenAI can estimate prompt_tokens when the upstream
	// API (Gemini batchEmbedContents) does not return token statistics.
	// Only legacy text-only models use it; embedContent-family models
	// (vertex.IsEmbedContentModel) are billed from usageMetadata.
	inputTexts []string
	// embedContentRequest is the OpenAI body of an embedContent-family
	// embeddings request, kept so ResponseTo can estimate usage from its text
	// parts when a reply carries no usageMetadata (see EmbeddingUsageEstimated).
	embedContentRequest []byte
	// embeddingUsageEstimated is set by ResponseTo when that estimate was used.
	embeddingUsageEstimated bool
	// embedContentInputs is the number of vectors an embedContent-family
	// embeddings request asks for; it picks the Gemini API method in BuildURL.
	embedContentInputs int
	// embedContentFanOut holds one Vertex AI embedContent body per input when
	// such a request asks for more than one vector: Vertex AI embeds a single
	// content per call, so the proxy sends these separately and merges the
	// replies (see EmbeddingFanOutBodies).
	embedContentFanOut [][]byte
	// rewrittenContentType is set by RequestFrom when a multipart body is rewritten
	// (e.g. for image edits).  Empty string means the original Content-Type is still valid.
	rewrittenContentType string
}

// IsAnthropicBedrockModel returns true for Anthropic Claude models accessed via Bedrock
// (model IDs starting with "anthropic."). Other Bedrock-hosted models (GLM, Llama, etc.)
// use OpenAI-compatible format and must not be wrapped in Anthropic's API envelope.
func IsAnthropicBedrockModel(modelID string) bool {
	return strings.HasPrefix(modelID, "anthropic.") || strings.Contains(modelID, ".anthropic.")
}

// New creates a ProviderConverter for the given provider and request mode.
func New(providerType config.ProviderType, mode RequestMode) *ProviderConverter {
	return &ProviderConverter{
		providerType: providerType,
		mode:         mode,
	}
}

// shouldStripCacheSalt reports whether cache_salt must be removed from the
// request body before forwarding. cache_salt is a LiteLLM/router-level
// convention for partitioning prompt caching; genuine api.openai.com rejects
// it outright with a 400 ("Unknown parameter: 'cache_salt'.") just like every
// other OpenAI-wire-protocol server that doesn't recognize it -- confirmed
// directly against api.openai.com, so there is no "real OpenAI" exception
// here (unlike, say, an actual OpenAI-only parameter would need). The one
// exception is self-hosted vLLM (see RequestMode.IsVLLM), which is confirmed
// to support the parameter for its own prefix-cache partitioning -- stripping
// it there would silently disable that partitioning instead of avoiding an
// error.
func (c *ProviderConverter) shouldStripCacheSalt() bool {
	return !c.mode.IsVLLM
}

// shouldStripStreamOptionsExtras reports whether a streaming request's
// stream_options object must be rebuilt down to just {"include_usage": true}
// before forwarding, discarding provider-specific extension keys (e.g.
// vLLM's continuous_usage_stats) the ingress sanitizer otherwise preserves.
// Same shape as shouldStripCacheSalt: only self-hosted vLLM (see
// RequestMode.IsVLLM) is confirmed to understand these extension keys, so
// strip for everyone else, real api.openai.com included.
func (c *ProviderConverter) shouldStripStreamOptionsExtras() bool {
	return !c.mode.IsVLLM
}

// shouldStripVLLMOnlySamplingParams reports whether chat_template_kwargs,
// repetition_penalty, and length_penalty must be removed from the request
// body before forwarding. All three are vLLM/HF-generate-style sampling
// extensions -- not part of OpenAI's own Chat Completions API -- that AIR
// itself supports configuring as per-model defaults for vLLM deployments
// (see litellmdb ChatTemplateKwargs/RepetitionPenalty). Confirmed directly
// against api.openai.com that all three get the same "Unknown parameter"
// 400 cache_salt/stream_options/plugins do.
//
// Narrower than shouldStripCacheSalt/shouldStripStreamOptionsExtras: this
// only strips for providerType == ProviderTypeOpenAI, not every destination
// sharing the same RequestFrom branches. ProviderTypeProxy and
// ProviderTypeAIR (see ProviderType.IsProxyLike) forward to another AIR
// instance or a dynamically-discovered backend AIR itself doesn't control --
// that far end could be fronting vLLM, so stripping here would risk
// discarding a param the actual destination understands, on our own
// speculation about what's downstream. Only a credential explicitly
// configured as type: "openai" (confirmed, not merely assumed, OpenAI wire
// protocol with no further chaining) is safe to strip for unconditionally.
// Bedrock and Anthropic/CometAPI/ProMan already fall outside this by virtue
// of providerType never being ProviderTypeOpenAI there.
func (c *ProviderConverter) shouldStripVLLMOnlySamplingParams() bool {
	return !c.mode.IsVLLM && c.providerType == config.ProviderTypeOpenAI
}

// shouldStripOpenRouterOnlyFields reports whether `plugins` and `provider`
// must be removed from the request body before forwarding. Both are genuine
// OpenRouter features -- `plugins` enables its paid web-search plugin,
// `provider` picks/orders which upstream vendor OpenRouter routes to -- and
// OpenRouter itself is the only destination confirmed to understand either
// one. Every other OpenAI-wire-protocol server (aggregators, strict
// OpenAI-shaped deployments, genuine api.openai.com, self-hosted vLLM) either
// rejects them outright with a 400 on an unrecognized field, or silently
// ignores them -- worse, since a client asking for OpenRouter's paid web
// search would get billed for a feature that silently never ran. Strip for
// everyone except genuine OpenRouter (see openaiconv.IsOpenRouterHost).
func (c *ProviderConverter) shouldStripOpenRouterOnlyFields() bool {
	return !openaiconv.IsOpenRouterHost(c.mode.BaseURL)
}

// shouldStripContextManagement reports whether context_management must be
// removed from a Chat Completions body before forwarding: only for an endpoint
// known to reject it (see openaiconv.RejectsContextManagement). A native
// Responses or Messages request keeps it, the field is part of both APIs.
func (c *ProviderConverter) shouldStripContextManagement() bool {
	return c.providerType == config.ProviderTypeOpenAI && !c.mode.IsResponsesAPI && !c.mode.MessagesPassthrough &&
		openaiconv.RejectsContextManagement(c.mode.BaseURL)
}

// MovesReasoningToReasoningContent reports whether a Chat Completions request
// to an OpenAI-wire credential of providerType at baseURL gets the history's
// assistant reasoning moved into reasoning_content: Mistral's
// OpenAI-compatible endpoint rejects thinking_blocks on a message, and Z.AI
// ignores them and reads the reasoning from reasoning_content. providerType is
// the credential's effective type
// (config.CredentialConfig.EffectiveProviderType); the prompt estimates use the
// same check.
func MovesReasoningToReasoningContent(providerType config.ProviderType, baseURL string) bool {
	return providerType == config.ProviderTypeOpenAI &&
		(openaiconv.IsMistralOpenAIEndpoint(baseURL) || openaiconv.IsZAIOpenAIEndpoint(baseURL))
}

// DropsReasoningBlocks reports whether the destination rejects thinking_blocks
// and reasoning on an assistant message (Mistral). A destination that only
// needs reasoning_content (Z.AI) keeps them.
func DropsReasoningBlocks(providerType config.ProviderType, baseURL string) bool {
	return providerType == config.ProviderTypeOpenAI && openaiconv.IsMistralOpenAIEndpoint(baseURL)
}

// ReasoningToReasoningContentForDestination applies the move the destination
// needs: drop the blocks where it rejects them, keep them where they are only
// overlooked. A destination that gets no move at all leaves the body untouched,
// so a caller need not check MovesReasoningToReasoningContent itself.
func ReasoningToReasoningContentForDestination(providerType config.ProviderType, baseURL string, body []byte) []byte {
	if !MovesReasoningToReasoningContent(providerType, baseURL) {
		return body
	}
	if DropsReasoningBlocks(providerType, baseURL) {
		return openaiconv.ReasoningToReasoningContent(body)
	}
	return openaiconv.ReasoningToReasoningContentKeepBlocks(body)
}

// RequestFrom converts an OpenAI-format request body to the provider-specific format.
// Returns the original body unchanged for OpenAI-compatible providers (passthrough).
func (c *ProviderConverter) RequestFrom(body []byte) ([]byte, error) {
	if c.mode.IsSystemOne {
		// Only OpenAI-wire destinations take the request path as is; every other
		// provider type builds its own URL and expects a chat-shaped body.
		if c.providerType != config.ProviderTypeOpenAI && !c.providerType.IsProxyLike() {
			return nil, converterutil.NewRequestValidationError("model", "model does not support the System One API")
		}
		return body, nil
	}
	// Handle embeddings requests
	if c.mode.IsEmbeddings {
		switch c.providerType {
		case config.ProviderTypeVertexAI:
			if vertex.IsEmbedContentModel(c.mode.ModelID) {
				bodies, err := vertex.OpenAIEmbeddingToVertexEmbedContent(body)
				if err != nil {
					return nil, err
				}
				c.embedContentRequest = body
				c.embedContentInputs = len(bodies)
				if len(bodies) == 1 {
					return bodies[0], nil
				}
				c.embedContentFanOut = bodies
				return vertex.EmbedContentFanOutEnvelope(bodies), nil
			}
			return vertex.OpenAIEmbeddingToVertex(body)
		case config.ProviderTypeGemini:
			if vertex.IsEmbedContentModel(c.mode.ModelID) {
				converted, inputs, err := vertex.OpenAIEmbeddingToGeminiEmbedContent(body, c.mode.ModelID)
				if err != nil {
					return nil, err
				}
				c.embedContentRequest = body
				c.embedContentInputs = inputs
				return converted, nil
			}
			// Cache input texts for token estimation in ResponseTo.
			if texts, err := vertex.ExtractEmbeddingTexts(body); err == nil {
				c.inputTexts = texts
			}
			return vertex.OpenAIEmbeddingToGemini(body, c.mode.ModelID)
		case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
			// The client picked a model that can't do what it asked for -- its mistake,
			// not ours; answer 4xx, not the generic 500 a plain error falls through to.
			// Message stays provider-agnostic: this project's convention is never to leak
			// the internal backend name to the client (see e.g.
			// anthropic/messages_test.go's assert.NotContains(..., "Anthropic")) --
			// c.providerType is still visible server-side via the call site's own
			// "provider" log field.
			return nil, converterutil.NewRequestValidationError("model", "model does not support embeddings")
		case config.ProviderTypeBedrock:
			return nil, converterutil.NewRequestValidationError("model", "model does not support embeddings")
		default:
			return openaiconv.RequestRules{
				StripCacheSalt:              c.shouldStripCacheSalt(),
				StripOpenRouterOnlyFields:   c.shouldStripOpenRouterOnlyFields(),
				StripVLLMOnlySamplingParams: c.shouldStripVLLMOnlySamplingParams(),
			}.Apply(body), nil
		}
	}

	switch c.providerType {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		return vertex.OpenAIToVertexForCredential(body, c.mode.IsImageGeneration, c.mode.IsImageEdit, c.mode.ModelID, c.mode.ContentType,
			c.providerType == config.ProviderTypeVertexAI)
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		// Anthropic-compatible providers do not support image generation. The client
		// picked a model that can't do what it asked for -- its mistake, not ours;
		// answer 4xx, not the generic 500 a plain error falls through to. Message stays
		// provider-agnostic -- see the embeddings case above for why.
		if c.mode.IsImageGeneration {
			return nil, converterutil.NewRequestValidationError("model", "model does not support image generation")
		}
		if c.mode.MessagesPassthrough {
			// body is already native Anthropic Messages JSON (model field already
			// resolved to c.mode.ModelID upstream) — forward as-is, minus any
			// stray OpenAI-only fields a client sent anyway (see shouldStripCacheSalt),
			// and minus stream_options: unlike the OpenAI wire protocol bucket, native
			// Anthropic has no stream_options concept at all (rejects the whole
			// field, not just unrecognized keys inside it) -- a client can still
			// send it directly on a /v1/messages request since the ingress
			// sanitizer already skips stream_options injection for isMessagesAPI.
			//
			// No shouldStripVLLMOnlySamplingParams rule here: providerType is
			// always Anthropic/CometAPI/ProMan in this branch, never
			// ProviderTypeOpenAI, so it would always be a no-op (see that
			// method's doc comment).
			return openaiconv.RequestRules{
				StripCacheSalt:            c.shouldStripCacheSalt(),
				StripOpenRouterOnlyFields: c.shouldStripOpenRouterOnlyFields(),
				StripStreamOptions:        true,
			}.Apply(body), nil
		}
		return anthropic.OpenAIToAnthropic(body, c.mode.ModelID, c.providerType == config.ProviderTypeAnthropic, c.mode.ImageBudget)
	case config.ProviderTypeBedrock:
		if c.mode.IsImageGeneration {
			return nil, converterutil.NewRequestValidationError("model", "model does not support image generation")
		}
		if IsAnthropicBedrockModel(c.mode.ModelID) {
			if c.mode.MessagesPassthrough {
				body = openaiconv.RequestRules{
					StripCacheSalt:            c.shouldStripCacheSalt(),
					StripOpenRouterOnlyFields: c.shouldStripOpenRouterOnlyFields(),
				}.Apply(body)
				return anthropic.MessagesToBedrock(body)
			}
			return anthropic.OpenAIToBedrock(body, c.mode.ModelID, c.mode.ImageBudget)
		}
		// No shouldStripVLLMOnlySamplingParams rule here: providerType is
		// always ProviderTypeBedrock in this branch, never ProviderTypeOpenAI,
		// so it would always be a no-op (see that method's doc comment).
		body = openaiconv.RequestRules{
			StripCacheSalt:                c.shouldStripCacheSalt(),
			StreamOptionsIncludeUsageOnly: c.mode.IsStreaming && c.shouldStripStreamOptionsExtras(),
			StripOpenRouterOnlyFields:     c.shouldStripOpenRouterOnlyFields(),
		}.Apply(body)
		return openaiconv.ConvertDocumentParts(body)
	default:
		// ProviderTypeOpenAI, ProviderTypeProxy, ProviderTypeAIR, and others:
		// Chat Completions and Responses have different built-in tool contracts.
		// Native Responses requests must pass through unchanged, while Chat
		// Completions requests need their tool list normalized.
		//
		// The six rules below are applied as one run (openaiconv.RequestRules):
		// the body is read once for all of them instead of once per rule. They
		// take effect in the order listed.
		body = openaiconv.RequestRules{
			// ConvertWebSearchTools, then ForceWebSearchResults.
			ChatTools:           !c.mode.IsResponsesAPI,
			AllowDeepSeekNative: c.mode.AllowDeepSeekNative,

			// See shouldStripCacheSalt: strip for everyone in this default bucket
			// (aggregators, strict OpenAI-shaped deployments, genuine
			// api.openai.com, ...) except self-hosted vLLM.
			StripCacheSalt: c.shouldStripCacheSalt(),

			// See shouldStripStreamOptionsExtras: the ingress sanitizer preserves
			// whatever stream_options object the client sent (plus a guaranteed
			// include_usage=true); strip it down to just include_usage here for
			// every destination except vLLM, which understands the extra keys.
			StreamOptionsIncludeUsageOnly: c.mode.IsStreaming && c.shouldStripStreamOptionsExtras(),

			// See shouldStripOpenRouterOnlyFields: plugins/provider are genuine
			// OpenRouter features that every other destination in this bucket
			// either rejects outright or silently ignores -- strip for everyone
			// except genuine OpenRouter.
			StripOpenRouterOnlyFields: c.shouldStripOpenRouterOnlyFields(),

			// See shouldStripVLLMOnlySamplingParams: chat_template_kwargs/
			// repetition_penalty/length_penalty are vLLM sampling extensions --
			// strip only when this bucket's provider is confirmed genuine OpenAI,
			// never for ProviderTypeProxy/ProviderTypeAIR (IsProxyLike), which
			// forward to a router this one doesn't control and could itself be
			// fronting vLLM.
			StripVLLMOnlySamplingParams: c.shouldStripVLLMOnlySamplingParams(),

			// See shouldStripContextManagement: OpenAI, Azure OpenAI and Mistral
			// reject it, a gateway in front of Claude may act on it.
			StripContextManagement: c.shouldStripContextManagement(),
		}.Apply(body)

		// AIR and proxy peers convert document parts for their own providers.
		if !c.mode.IsResponsesAPI && !c.providerType.IsProxyLike() {
			var err error
			body, err = openaiconv.ConvertDocumentParts(body)
			if err != nil {
				return nil, err
			}
		}

		if !c.mode.IsResponsesAPI {
			// The helper is a no-op for a destination that gets no move.
			body = ReasoningToReasoningContentForDestination(c.providerType, c.mode.BaseURL, body)
			// Other destinations ignore cache_control or, as Qwen does, cache by it.
			if c.providerType == config.ProviderTypeOpenAI && openaiconv.IsMistralOpenAIEndpoint(c.mode.BaseURL) {
				body = openaiconv.StripCacheControl(body)
			}
		}
		// A provider that speaks the OpenAI wire protocol but fronts a
		// Claude model does not read "reasoning_effort": "none" as "no
		// reasoning" -- measured against Requesty with
		// anthropic/claude-haiku-5-5, a model that thinks by default, the
		// reasoning RAN. Anthropic's own words are needed, and the effort
		// that contradicted them has to go with it.
		//
		// Only for the models that think by default (Claude 5.x): for a
		// model that reasons only when asked, "none" already means off and
		// there is nothing to fix.
		if anthropic.ThinksByDefault(c.mode.ModelID) {
			body = openaiconv.SetThinkingDisabled(body)
		}

		if c.mode.IsImageGeneration || c.mode.IsImageEdit {
			body = openaiconv.RewriteImageMiniJSON(body, c.mode.ModelID, c.mode.IsImageEdit)
		}

		// Some image families watermark their output unless told otherwise;
		// images served through the router are always requested without one.
		// JSON bodies are handled here, multipart edits by RewriteImageEditMultipart.
		if (c.mode.IsImageGeneration || c.mode.IsImageEdit) && openaiconv.AddsImageWatermark(c.mode.ModelID) {
			body = openaiconv.DisableImageWatermark(body)
		}

		// gpt-image-1 family does not support the response_format parameter in
		// /v1/images/generations — strip it before forwarding to avoid a 400.
		if c.mode.IsImageGeneration && openaiconv.IsGptImage1Model(c.mode.ModelID) {
			body = openaiconv.StripResponseFormat(body)
		}

		// /v1/images/edits uses multipart/form-data.  Rewrite the multipart to:
		//   1. Replace model aliases with the provider-facing model name.
		//   2. Fix image parts sent as application/octet-stream (detect real MIME from magic bytes).
		//   3. Strip the response_format field for gpt-image-1 (JSON stripping won't work on multipart).
		//   4. Force watermark=false for watermarking families, as for JSON above.
		if c.mode.IsImageEdit && strings.Contains(strings.ToLower(c.mode.ContentType), "multipart/form-data") {
			stripRF := openaiconv.IsGptImage1Model(c.mode.ModelID)
			newBody, newCT := openaiconv.RewriteImageEditMultipart(body, c.mode.ContentType, c.mode.ModelID, stripRF)
			// Only replace when something actually changed (boundary or content differs).
			if newCT != c.mode.ContentType {
				c.rewrittenContentType = newCT
			}
			body = newBody
		}

		return body, nil
	}
}

// ResponseTo converts a provider-specific response body to OpenAI format.
// Returns the original body unchanged for OpenAI-compatible providers (passthrough).
func (c *ProviderConverter) ResponseTo(body []byte) ([]byte, error) {
	if c.mode.IsSystemOne {
		return body, nil
	}
	// Handle embeddings responses
	if c.mode.IsEmbeddings {
		switch c.providerType {
		case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
			if vertex.IsEmbedContentModel(c.mode.ModelID) {
				converted, estimated, err := vertex.EmbedContentToOpenAI(body, c.mode.ModelID, c.embedContentRequest)
				c.embeddingUsageEstimated = estimated
				return converted, err
			}
			if c.providerType == config.ProviderTypeVertexAI {
				return vertex.VertexEmbeddingToOpenAI(body, c.mode.ModelID)
			}
			return vertex.GeminiEmbeddingToOpenAI(body, c.mode.ModelID, c.inputTexts)
		default:
			return body, nil
		}
	}

	switch c.providerType {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		if c.mode.IsImageGeneration {
			if strings.Contains(strings.ToLower(c.mode.ModelID), "gemini") {
				// Gemini image generation goes through chat API
				return vertex.VertexChatResponseToOpenAIImageWithModel(body, c.mode.responseModel())
			}
			// Imagen: native image generation endpoint
			return vertex.VertexImageToOpenAI(body)
		}
		return vertex.VertexToOpenAIStops(c.mode.Stops, body, c.mode.responseModel())
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		return anthropic.AnthropicToOpenAIStops(c.mode.Stops, body, c.mode.responseModel())
	case config.ProviderTypeBedrock:
		if IsAnthropicBedrockModel(c.mode.ModelID) {
			if c.mode.Stops != nil {
				c.mode.Stops.ObserveBody(body)
			}
			return anthropic.AnthropicToOpenAIStops(c.mode.Stops, body, c.mode.responseModel())
		}
		// OpenAI-compatible passthrough; fix provider's real model ID to the client alias.
		if c.mode.DisplayModelID != "" && c.mode.DisplayModelID != c.mode.ModelID {
			return openaiconv.ReplaceModelInBody(body, c.mode.ModelID, c.mode.DisplayModelID), nil
		}
		return body, nil
	default:
		return body, nil
	}
}

// StreamTo transforms a provider SSE stream into OpenAI-compatible SSE format,
// writing the result to writer. For passthrough providers, bytes are copied directly.
func (c *ProviderConverter) StreamTo(reader io.Reader, writer io.Writer) error {
	switch c.providerType {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		return vertex.TransformVertexStreamToOpenAIStops(c.mode.Stops, reader, c.mode.responseModel(), writer)
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		return anthropic.TransformAnthropicStreamToOpenAIStops(c.mode.Stops, reader, c.mode.responseModel(), writer)
	case config.ProviderTypeBedrock:
		// Bedrock uses AWS Event Stream binary framing instead of SSE.
		// Decode to SSE first, then route by model family.
		pr, pw := io.Pipe()
		go func() {
			pw.CloseWithError(DecodeEventStreamToSSE(reader, pw))
		}()
		// The observer sits on the DECODED SSE stream, not on the raw response:
		// Bedrock's wire is AWS EventStream binary framing, which the observer
		// cannot read. The decoded stream is where amazon-bedrock-guardrailAction
		// (the only trace of a streamed guardrail block) becomes visible.
		var decoded io.Reader = pr
		if c.mode.Stops != nil {
			decoded = stopinfo.NewObserver(c.mode.Stops).Tee(decoded)
		}
		if IsAnthropicBedrockModel(c.mode.ModelID) {
			return anthropic.TransformAnthropicStreamToOpenAIStops(c.mode.Stops, decoded, c.mode.responseModel(), writer)
		}
		// Non-Anthropic models on Bedrock (GLM, Llama, etc.) return OpenAI-compatible
		// SSE chunks after event stream decoding. Replace provider's real model ID with alias.
		if c.mode.DisplayModelID != "" && c.mode.DisplayModelID != c.mode.ModelID {
			aliasWriter := &responseModelAliasWriter{
				w:        writer,
				oldModel: c.mode.ModelID,
				newModel: c.mode.DisplayModelID,
			}
			if _, err := io.Copy(aliasWriter, decoded); err != nil {
				return err
			}
			return aliasWriter.Flush()
		}
		_, err := io.Copy(writer, decoded)
		return err
	default:
		_, err := io.Copy(writer, reader)
		return err
	}
}

// BuildURL constructs the upstream target URL for this provider and credential.
// Returns empty string for providers where URL construction is handled externally.
func (c *ProviderConverter) BuildURL(cred *config.CredentialConfig) string {
	// Handle embeddings URLs
	if c.mode.IsEmbeddings {
		switch c.providerType {
		case config.ProviderTypeVertexAI:
			if vertex.IsEmbedContentModel(c.mode.ModelID) {
				return vertex.BuildVertexEmbedContentURL(cred, c.mode.ModelID)
			}
			return vertex.BuildVertexEmbeddingURL(cred, c.mode.ModelID)
		case config.ProviderTypeGemini:
			if vertex.IsEmbedContentModel(c.mode.ModelID) {
				return vertex.BuildGeminiEmbedContentURL(cred, c.mode.ModelID, c.embedContentInputs)
			}
			return vertex.BuildGeminiEmbeddingURL(cred, c.mode.ModelID)
		default:
			return ""
		}
	}

	switch c.providerType {
	case config.ProviderTypeVertexAI:
		if c.mode.IsImageGeneration && !strings.Contains(strings.ToLower(c.mode.ModelID), "gemini") {
			return vertex.BuildVertexImageURL(cred, c.mode.ModelID)
		}
		return vertex.BuildVertexURL(cred, c.mode.ModelID, c.mode.IsStreaming)
	case config.ProviderTypeGemini:
		if c.mode.IsImageGeneration && !strings.Contains(strings.ToLower(c.mode.ModelID), "gemini") {
			return vertex.BuildGeminiImageURL(cred, c.mode.ModelID)
		}
		return vertex.BuildGeminiURL(cred, c.mode.ModelID, c.mode.IsStreaming)
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		return converterutil.BuildVersionedURL(cred.BaseURL, "/v1/messages")
	case config.ProviderTypeBedrock:
		baseURL := strings.TrimSuffix(cred.BaseURL, "/")
		if c.mode.IsStreaming {
			return baseURL + "/model/" + c.mode.ModelID + "/invoke-with-response-stream"
		}
		return baseURL + "/model/" + c.mode.ModelID + "/invoke"
	default:
		// OpenAI and Proxy: URL constructed by proxy based on cred.BaseURL + path
		return ""
	}
}

// EmbeddingFanOutBodies returns the per-input upstream bodies of a Vertex AI
// embedContent request that asks for more than one vector, in input order, or
// nil when the body from RequestFrom goes upstream as a single call. The
// caller sends each to BuildURL's target and joins the replies with
// vertex.MergeEmbedContentResponses before ResponseTo.
func (c *ProviderConverter) EmbeddingFanOutBodies() [][]byte {
	return c.embedContentFanOut
}

// EmbeddingUsageEstimated reports whether the last ResponseTo had to estimate
// the usage of an embedContent-family embeddings reply from the request text,
// because the provider returned no usageMetadata for some or all inputs. Media
// parts are not in that estimate, so the caller should log it.
func (c *ProviderConverter) EmbeddingUsageEstimated() bool {
	return c.embeddingUsageEstimated
}

// RewrittenContentType returns the new Content-Type header value when RequestFrom rewrote
// a multipart body (e.g. for image edits with fixed MIME types or stripped fields).
// Returns an empty string when the original Content-Type is still valid.
func (c *ProviderConverter) RewrittenContentType() string {
	return c.rewrittenContentType
}

// IsPassthrough returns true if this provider requires no request/response transformation.
// Passthrough providers use the OpenAI wire format natively.
func (c *ProviderConverter) IsPassthrough() bool {
	switch c.providerType {
	case config.ProviderTypeOpenAI, config.ProviderTypeProxy, config.ProviderTypeAIR:
		return true
	default:
		return false
	}
}

// UsageFromResponse extracts token usage from an OpenAI-format response body.
// Should be called after ResponseTo() so the body is always in OpenAI format.
//
// Unused in production as of this writing (tests only) - always extracts
// with TrustDeepSeekNativeUsage false. A future production caller feeding it
// a DeepSeek-native-capable credential's response would need
// ExtractTokenUsageWithOptions directly, with that trust decision threaded
// in (see deepSeekNativeCapableFor), not this method as it stands.
func (c *ProviderConverter) UsageFromResponse(body []byte) *TokenUsage {
	if c.IsPassthrough() {
		return ExtractTokenUsage(body)
	}
	return ExtractTokenUsageWithOptions(body, TokenUsageExtractionOptions{})
}

type TokenUsageExtractionOptions struct {
	AudioInputIncludesCachedAudio bool
	// CacheWriteTTLHeader5mTokens / CacheWriteTTLHeader1hTokens carry the
	// cache-write TTL breakdown read from upstream response headers (used by
	// Kimi/Moonshot, whose body never reports a 5m/1h split —
	// cache_creation_token_details stays null; the split is only available
	// via the Msh-Usage-Cache-Write-Tokens-5m/-1h response headers). Callers
	// with access to the raw HTTP response headers fill these in;
	// tokenUsageFromShape falls back to them only when the body itself
	// didn't already supply a 5m/1h split.
	CacheWriteTTLHeader5mTokens int
	CacheWriteTTLHeader1hTokens int
	// TrustDeepSeekNativeUsage gates whether a response shaped like DeepSeek's
	// native server-tool usage (deepseek_web_search / deepseek_read_url) is
	// trusted to zero out the paid web_search_requests fallback. Callers set
	// this only for a credential confirmed DeepSeek-native-capable
	// (deepSeekNativeCapableFor) - otherwise any upstream/proxy response that
	// merely has the same shape could free-ride on a route that never ran
	// DeepSeek's native tools, zeroing out real paid searches.
	TrustDeepSeekNativeUsage bool
}

// ExtractTokenUsage parses token usage from an OpenAI-format JSON response body.
// Handles both chat completion format (prompt_tokens/completion_tokens)
// and image generation format (input_tokens/output_tokens).
// Returns nil if body cannot be parsed or contains no usage data.
func ExtractTokenUsage(body []byte) *TokenUsage {
	return ExtractTokenUsageWithOptions(body, TokenUsageExtractionOptions{AudioInputIncludesCachedAudio: true})
}

// responsesUsageDetails covers the Responses API / image-generation usage
// shape (input_tokens/output_tokens), nested both directly under "usage" and
// under "response.usage" for the streaming response.completed event.
// TotalTokens is only read by ExtractTotalTokensAndUsageWithOptions (the provider's own
// literal "total_tokens", distinct from PromptTokens+CompletionTokens — see
// that function's doc comment) — folded in here so it comes along for free
// during the same decode instead of a second, separate Unmarshal.
type responsesUsageDetails struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	TotalTokens              int `json:"total_tokens,omitempty"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens,omitempty"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens,omitempty"`
	CacheCreation            struct {
		Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
		Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
	} `json:"cache_creation,omitempty"`
	// CacheType is our own extension to Anthropic's native usage schema (see
	// anthropic.AnthropicUsage.CacheType) carrying the explicit-cache marker
	// through the Chat Completions -> Messages API conversion, flat alongside
	// CacheReadInputTokens rather than nested like the Responses API shape
	// below.
	CacheType          string `json:"cache_type,omitempty"`
	InputTokensDetails struct {
		CachedTokens              int `json:"cached_tokens,omitempty"`
		CachedAudioTokens         int `json:"cached_audio_tokens,omitempty"`
		CacheCreationTokens       int `json:"cache_creation_tokens,omitempty"`
		CacheWriteTokens          int `json:"cache_write_tokens,omitempty"`
		CacheCreationTokenDetails struct {
			Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
			Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
		} `json:"cache_creation_token_details,omitempty"`
		CacheWriteTokensDetails struct {
			TTL30mTokens int `json:"ttl_30m_tokens,omitempty"`
			TTL12hTokens int `json:"ttl_12h_tokens,omitempty"`
			// Alibaba's Qwen4 explicit cache: the split of the write into a
			// five-minute and a one-hour part, in the same object OpenAI
			// reports its own 30-minute and 12-hour writes in.
			TTL5mTokens int `json:"ttl_5m_tokens,omitempty"`
			TTL1hTokens int `json:"ttl_1h_tokens,omitempty"`
		} `json:"cache_write_tokens_details,omitempty"`
		ImageTokens         int    `json:"image_tokens,omitempty"`
		VideoTokens         int    `json:"video_tokens,omitempty"`
		TextTokens          int    `json:"text_tokens,omitempty"`
		AudioTokens         int    `json:"audio_tokens,omitempty"`
		CacheType           string `json:"cache_type,omitempty"`
		InitialPromptTokens int    `json:"initial_prompt_tokens,omitempty"`
		// WebFetchRequests is the router's own count of the billable web
		// fetches it executed (the field the router writes into the body it
		// returns), so the billing path sees it like any other counter.
		WebFetchRequests int `json:"web_fetch_requests,omitempty"`
		// WebSearchRequests is the count of the billable searches, in the same
		// place the router writes it.
		WebSearchRequests int `json:"web_search_requests,omitempty"`
	} `json:"input_tokens_details,omitempty"`
	OutputTokensDetails struct {
		AudioTokens     int `json:"audio_tokens,omitempty"`
		CachedTokens    int `json:"cached_tokens,omitempty"`
		ImageTokens     int `json:"image_tokens,omitempty"`
		ReasoningTokens int `json:"reasoning_tokens,omitempty"`
		// ThinkingTokens is the same count in a Messages API usage object, as some
		// Anthropic-compatible providers report it (included in output_tokens).
		ThinkingTokens int `json:"thinking_tokens,omitempty"`
		TextTokens     int `json:"text_tokens,omitempty"`
	} `json:"output_tokens_details,omitempty"`
	ServerToolUse struct {
		WebSearchRequests int `json:"web_search_requests,omitempty"`
		// DeepSeek native tool counters: tool_search (searches, no image
		// searches), tool_fetch (page reads) and tool_image_search. The
		// object is omitted when all three are 0.
		ToolSearch      int `json:"tool_search,omitempty"`
		ToolFetch       int `json:"tool_fetch,omitempty"`
		ToolImageSearch int `json:"tool_image_search,omitempty"`
	} `json:"server_tool_use,omitempty"`
	WebSearchRequests int `json:"web_search_requests,omitempty"`
	// WebFetchRequests is the router's own count of the billable web fetches
	// it executed.
	WebFetchRequests int `json:"web_fetch_requests,omitempty"`
	converterutil.ToolUsageExtensions
	// Provider-side cost of the request, read for reconciliation only (see
	// TokenUsage.ProviderCostUSD). Raw so an unexpected shape cannot fail the
	// decode of the token counters next to it.
	CostInUSDTicks json.RawMessage `json:"cost_in_usd_ticks,omitempty"` // xAI, 1e-10 USD
	CostInNanoUSD  json.RawMessage `json:"cost_in_nano_usd,omitempty"`  // xAI Responses, 1e-9 USD
	Cost           json.RawMessage `json:"cost,omitempty"`              // aggregators (Requesty, OpenRouter), USD
}

// webSearchRequests returns the provider-reported web search count: the
// standard counters first, then the provider usage extensions, toolUsage
// being this usage object's decoded server-side tool usage. The count is
// reported when it is the provider's own figure: an xAI web_search_calls
// counter is reported even when it is zero, and that zero is authoritative,
// so output items and citations must not replace it.
func (u *responsesUsageDetails) webSearchRequests(toolUsage converterutil.ServerSideToolUsage) reportedCount {
	if requests := webSearchRequestsFromUsage(u.ServerToolUse.WebSearchRequests, u.WebSearchRequests); requests > 0 {
		return reportedCount{requests, true}
	}
	if toolUsage.WebSearchCallsReported {
		return reportedCount{toolUsage.WebSearchCalls, true}
	}
	if requests := u.ToolUsageExtensions.WebSearchRequests(); requests > 0 {
		return reportedCount{requests, true}
	}
	return reportedCount{}
}

// deepSeekNativeToolUsage returns the DeepSeek native tool counters from
// usage.server_tool_use, and whether the object carried them. DeepSeek omits
// server_tool_use when all three are 0, so a present object with matching
// keys reports even zeros.
func (u *responsesUsageDetails) deepSeekNativeToolUsage() (search, fetch, imageSearch int, reported bool) {
	if u.ServerToolUse.ToolSearch == 0 && u.ServerToolUse.ToolFetch == 0 && u.ServerToolUse.ToolImageSearch == 0 {
		return 0, 0, 0, false
	}
	return u.ServerToolUse.ToolSearch, u.ServerToolUse.ToolFetch, u.ServerToolUse.ToolImageSearch, true
}

// providerCostUSD returns the provider's own cost figure in USD, or 0.
func (u *responsesUsageDetails) providerCostUSD() float64 {
	if ticks := rawPositiveNumber(u.CostInUSDTicks); ticks > 0 {
		return ticks / 1e10
	}
	if nano := rawPositiveNumber(u.CostInNanoUSD); nano > 0 {
		return nano / 1e9
	}
	return rawPositiveNumber(u.Cost)
}

// rawPositiveNumber decodes a raw JSON number, returning 0 for anything that
// is not a finite positive number (absent, null, string, object, ...).
func rawPositiveNumber(raw json.RawMessage) float64 {
	if len(raw) == 0 {
		return 0
	}
	var value float64
	if json.Unmarshal(raw, &value) != nil || math.IsNaN(value) || math.IsInf(value, 0) || value <= 0 {
		return 0
	}
	return value
}

// tokenUsageShapeUsage is the "usage" object shape read by
// ExtractTokenUsageWithOptions/ExtractTotalTokensAndUsageWithOptions — Chat
// Completions fields plus the embedded Responses API / image fields.
type tokenUsageShapeUsage struct {
	// Chat Completions format
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	// TotalTokens is the provider's own literal "total_tokens" — see
	// ExtractTotalTokensAndUsageWithOptions's doc comment for why this is kept separate
	// from PromptTokens+CompletionTokens rather than derived from them.
	TotalTokens         int `json:"total_tokens,omitempty"`
	PromptTokensDetails struct {
		CachedTokens        int `json:"cached_tokens,omitempty"`
		CachedAudioTokens   int `json:"cached_audio_tokens,omitempty"`
		CacheCreationTokens int `json:"cache_creation_tokens,omitempty"`
		CacheWriteTokens    int `json:"cache_write_tokens,omitempty"`
		// Aggregators such as Qlan (api.web-llm.qlan.ai — an Anthropic relay
		// served over the OpenAI protocol) report the Anthropic cache-write
		// TTL split as FLAT counters beside cache_write_tokens, not nested
		// under cache_creation_token_details / cache_creation. Without them
		// the aggregate is read but the 1h part is billed at the 5m rate.
		CacheWrite5mTokens int `json:"cache_write_5m_tokens,omitempty"`
		CacheWrite1hTokens int `json:"cache_write_1h_tokens,omitempty"`
		// CachedCreationTokens is Qlan's spelling of the cache-write
		// aggregate; read only when every other spelling is absent.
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
		// cache_creation.ephemeral_5m_input_tokens (no _token_details suffix).
		CacheCreation struct {
			Ephemeral5mInputTokens int `json:"ephemeral_5m_input_tokens,omitempty"`
			Ephemeral1hInputTokens int `json:"ephemeral_1h_input_tokens,omitempty"`
		} `json:"cache_creation,omitempty"`
		AudioTokens int `json:"audio_tokens,omitempty"`
		TextTokens  int `json:"text_tokens,omitempty"`
		ImageTokens int `json:"image_tokens,omitempty"`
		VideoTokens int `json:"video_tokens,omitempty"`
		// WebFetchRequests is the router's own count of the billable web
		// fetches it executed.
		WebFetchRequests int `json:"web_fetch_requests,omitempty"`
		// WebSearchRequests is the router's own count of the billable
		// searches it executed.
		WebSearchRequests int `json:"web_search_requests,omitempty"`
		// CacheType is Alibaba's explicit cache mode marker:
		// "ephemeral" when the request used an explicit cache marker, absent
		// otherwise (implicit cache). Explicit and implicit cache are mutually
		// exclusive — see TokenUsage.CacheType.
		CacheType string `json:"cache_type,omitempty"`
		converterutil.CachingTokensExtension
		InitialPromptTokens int `json:"initial_prompt_tokens,omitempty"`
	} `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails struct {
		AcceptedPredictionTokens int `json:"accepted_prediction_tokens,omitempty"`
		RejectedPredictionTokens int `json:"rejected_prediction_tokens,omitempty"`
		AudioTokens              int `json:"audio_tokens,omitempty"`
		CachedTokens             int `json:"cached_tokens,omitempty"`
		ImageTokens              int `json:"image_tokens,omitempty"`
		ReasoningTokens          int `json:"reasoning_tokens,omitempty"`
		TextTokens               int `json:"text_tokens,omitempty"`
	} `json:"completion_tokens_details,omitempty"`
	// Responses API / Image generation format (input_tokens/output_tokens)
	responsesUsageDetails
}

// tokenUsageResponseShape is the full top-level shape read by both
// ExtractTokenUsageWithOptions and ExtractTotalTokensAndUsageWithOptions.
// Named (rather than a function-local anonymous struct) so both entry points
// can share it and so tokenUsageFromShape can take it as a parameter.
type tokenUsageResponseShape struct {
	ToolUsage json.RawMessage                  `json:"tool_usage,omitempty"`
	Tools     json.RawMessage                  `json:"tools,omitempty"`
	Usage     tokenUsageShapeUsage             `json:"usage"`
	Choices   []extractedChoiceWithAnnotations `json:"choices,omitempty"`
	Output    []extractedOutputItem            `json:"output,omitempty"`
	// Responses API streaming event format: {"type":"response.completed","response":{"usage":{...}}}
	Response struct {
		ToolUsage json.RawMessage        `json:"tool_usage,omitempty"`
		Tools     json.RawMessage        `json:"tools,omitempty"`
		Usage     *responsesUsageDetails `json:"usage,omitempty"`
		Output    []extractedOutputItem  `json:"output,omitempty"`
	} `json:"response,omitempty"`
	WebSearch json.RawMessage `json:"web_search,omitempty"`
}

// ExtractTokenUsageWithOptions is like ExtractTokenUsage, but lets callers
// preserve provider-converted usage that already reports non-cached audio input.
func ExtractTokenUsageWithOptions(body []byte, opts TokenUsageExtractionOptions) *TokenUsage {
	if len(body) == 0 {
		return nil
	}

	var resp tokenUsageResponseShape
	if err := json.Unmarshal(body, &resp); err != nil {
		return nil
	}
	return tokenUsageFromShape(&resp, opts)
}

// ExtractTotalTokensAndUsageWithOptions decodes a non-streaming OpenAI-shaped
// response body exactly once and returns both numbers two independent
// call sites used to compute from two independent full-body decodes (plan
// item G — proxy.go's proxy-credential and direct-provider branches,
// retry.go's fallback branch):
//
//   - totalTokens: the provider's reported total_tokens for rate limiting.
//   - usage: the derived *TokenUsage (PromptTokens/CompletionTokens/detail
//     breakdowns) used for spend logging and metrics.
//
// These are NOT guaranteed to be the same number — total_tokens is whatever
// the upstream provider chose to report, while usage.Total() is our own
// PromptTokens+CompletionTokens sum; a provider could in principle report a
// total_tokens that folds in something not separately broken out into either
// of those two fields. That's why TotalTokens was folded as an extra field
// into tokenUsageShapeUsage/responsesUsageDetails instead of being derived
// from the *TokenUsage this function also returns: only the decode is
// shared, never the computation.
func ExtractTotalTokensAndUsageWithOptions(body []byte, opts TokenUsageExtractionOptions) (int, *TokenUsage) {
	if len(body) == 0 {
		return 0, nil
	}
	var resp tokenUsageResponseShape
	if err := json.Unmarshal(body, &resp); err != nil {
		return 0, nil
	}

	return resp.reportedTotalTokens(), tokenUsageFromShape(&resp, opts)
}

func (resp *tokenUsageResponseShape) reportedTotalTokens() int {
	if resp.Usage.TotalTokens <= 0 && resp.Response.Usage != nil {
		return resp.Response.Usage.TotalTokens
	}
	return max(resp.Usage.TotalTokens, 0)
}

func (resp *tokenUsageResponseShape) tokenCounts() (prompt, completion int) {
	prompt = cmp.Or(resp.Usage.PromptTokens, resp.Usage.InputTokens)
	completion = cmp.Or(resp.Usage.CompletionTokens, resp.Usage.OutputTokens)
	if nested := resp.Response.Usage; prompt == 0 && completion == 0 && nested != nil {
		return nested.InputTokens, nested.OutputTokens
	}
	return prompt, completion
}

// tokenUsageFromShape computes usage from an already-decoded response.
func tokenUsageFromShape(resp *tokenUsageResponseShape, opts TokenUsageExtractionOptions) *TokenUsage {
	nested := resp.Response.Usage
	promptTokens, completionTokens := resp.tokenCounts()

	// Each level's server-side tool usage object is decoded once; the
	// top-level one wins for the per-tool counters, like the other fields.
	toolUsage, toolUsageReported := resp.Usage.ServerSideToolUsage()
	// num_requests reports actual calls; legacy count fields can report only
	// search intent, so they must not override it (including an explicit zero).
	searchUsage := webSearchRequestsFromToolUsage(resp.ToolUsage)
	usageRequests := searchUsage
	if !usageRequests.reported {
		usageRequests = resp.Usage.webSearchRequests(toolUsage)
	}
	nestedSearchUsage := webSearchRequestsFromToolUsage(resp.Response.ToolUsage)
	nestedUsageRequests := nestedSearchUsage
	if nested != nil {
		nestedToolUsage, nestedToolUsageReported := nested.ServerSideToolUsage()
		if !nestedUsageRequests.reported {
			nestedUsageRequests = nested.webSearchRequests(nestedToolUsage)
		}
		if !toolUsageReported {
			toolUsage, toolUsageReported = nestedToolUsage, nestedToolUsageReported
		}
	}
	// DeepSeek native server tools (deepseek_web_search / deepseek_read_url):
	// read their counters and mark the usage as DeepSeek-tool reported. When
	// those tools ran, the provider's citations (url_citation) must not be
	// counted as a paid web_search_requests by the fallback: they are the
	// native tools' citations, free. Trusted only for a credential confirmed
	// DeepSeek-native-capable (opts.TrustDeepSeekNativeUsage) - otherwise a
	// response merely shaped like DeepSeek's native-tool usage would zero out
	// real paid web_search_requests on a route that never ran those tools.
	var deepSeekSearch, deepSeekFetch, deepSeekImageSearch int
	var deepSeekReported, deepSeekNativePresent bool
	if opts.TrustDeepSeekNativeUsage {
		deepSeekSearch, deepSeekFetch, deepSeekImageSearch, deepSeekReported = resp.Usage.deepSeekNativeToolUsage()
		if !deepSeekReported && nested != nil {
			deepSeekSearch, deepSeekFetch, deepSeekImageSearch, deepSeekReported = nested.deepSeekNativeToolUsage()
		}
		deepSeekNativePresent = deepSeekReported ||
			hasDeepSeekServerToolCalls(resp.Choices, resp.Output, resp.Response.Output)
	}
	webSearchRequests := webSearchRequestsFromExtractedResponseWithNative(
		usageRequests, nestedUsageRequests,
		resp.Choices, resp.Output, resp.Response.Output, resp.WebSearch,
		deepSeekNativePresent,
	)
	imageToolGenerations, imageToolEdits := imageGenerationToolImages(resp.Output, resp.Response.Output, toolUsage)
	imageToolTokens := imageToolTokensFromToolUsage(resp.ToolUsage, resp.Tools)
	if !imageToolTokens.Reported {
		imageToolTokens = imageToolTokensFromToolUsage(resp.Response.ToolUsage, resp.Response.Tools)
	}

	// The searches the router itself executed: it wrote the count into the
	// body it returns, so the billing path reads it back like any other
	// counter. It is added to the provider-reported count rather than
	// replacing it: the two are different things (the provider's own
	// server-side search, and the search the router ran for the model).
	routerWebSearchRequests := cmp.Or(resp.Usage.PromptTokensDetails.WebSearchRequests, resp.Usage.InputTokensDetails.WebSearchRequests)
	if routerWebSearchRequests == 0 && nested != nil {
		routerWebSearchRequests = nested.InputTokensDetails.WebSearchRequests
	}

	// The web fetches the router itself executed: it wrote the count into the
	// body it returns, so the billing path reads it back like any other
	// counter. Only a positive count counts -- a fetch that failed or returned
	// nothing was never billed.
	webFetchRequests := cmp.Or(resp.Usage.WebFetchRequests, resp.Usage.PromptTokensDetails.WebFetchRequests,
		resp.Usage.InputTokensDetails.WebFetchRequests)
	if webFetchRequests == 0 && nested != nil {
		webFetchRequests = cmp.Or(nested.WebFetchRequests, nested.InputTokensDetails.WebFetchRequests)
	}

	// Nested details can fill gaps when the top level has no input count.
	var nestedDetails *responsesUsageDetails
	if resp.Usage.PromptTokens == 0 && resp.Usage.InputTokens == 0 {
		nestedDetails = nested
	}
	if promptTokens == 0 && completionTokens == 0 && webSearchRequests == 0 &&
		!toolUsageReported && !searchUsage.reported && !nestedSearchUsage.reported && imageToolGenerations == 0 && imageToolEdits == 0 &&
		!imageToolTokens.Reported {
		return nil
	}

	cache := extractUsageCache(resp, nestedDetails)
	// Some providers report the short TTL split only in response headers.
	if !cache.hasShortTTL() {
		cache.write5m = opts.CacheWriteTTLHeader5mTokens
		cache.write1h = opts.CacheWriteTTLHeader1hTokens
	}
	if cache.write == 0 {
		cache.write = cache.write5m + cache.write1h + cache.write12h
	}

	usage := extractUsageTokenDetails(resp, nestedDetails)
	// Decided on the provider's own figures, before the Anthropic flat-cache
	// correction below rewrites promptTokens (Anthropic sends no total_tokens).
	var reasoningAccounting string
	if !cache.flatRead && !cache.flatWrite {
		totalTokens := resp.Usage.TotalTokens
		if nestedDetails != nil {
			totalTokens = nestedDetails.TotalTokens
		}
		reasoningAccounting = detectReasoningAccounting(promptTokens, completionTokens, usage.ReasoningTokens, totalTokens)
	}
	providerCost := resp.Usage.providerCostUSD()
	if providerCost == 0 && nested != nil {
		providerCost = nested.providerCostUSD()
	}
	// Anthropic's input_tokens excludes cache tokens; add them back so promptTokens
	// matches the inclusive-total semantics CalculateTokenCosts subtracts cache from.
	if resp.Usage.PromptTokens == 0 && cache.flatRead {
		promptTokens += cache.read
	}
	if resp.Usage.PromptTokens == 0 && cache.flatWrite {
		promptTokens += cache.write
	}
	cache.read, usage.CachedAudioInputTokens = converterutil.NormalizeCachedAudioBreakdown(cache.read, usage.CachedAudioInputTokens)
	usage.AudioInputTokens = converterutil.NormalizeAudioInputTokens(
		usage.AudioInputTokens,
		cache.read,
		usage.CachedAudioInputTokens,
		opts.AudioInputIncludesCachedAudio,
	)

	usage.PromptTokens = promptTokens
	usage.CompletionTokens = completionTokens
	usage.CachedInputTokens = cache.read
	usage.CacheType = cache.kind
	usage.CacheCreationTokens = cache.write
	usage.CacheCreation5mTokens = cache.write5m
	usage.CacheCreation1hTokens = cache.write1h
	usage.CacheCreation12hTokens = cache.write12h
	usage.WebFetchRequests = webFetchRequests
	usage.AcceptedPredictionTokens = resp.Usage.CompletionTokensDetails.AcceptedPredictionTokens
	usage.RejectedPredictionTokens = resp.Usage.CompletionTokensDetails.RejectedPredictionTokens
	usage.WebSearchRequests = webSearchRequests + routerWebSearchRequests
	usage.WebSearchRequestsReported = searchUsage.reported || nestedSearchUsage.reported || deepSeekNativePresent
	usage.ServerToolUsageReported = toolUsageReported
	usage.DeepSeekSearchCalls = deepSeekSearch
	usage.DeepSeekFetchCalls = deepSeekFetch
	usage.DeepSeekImageSearchCalls = deepSeekImageSearch
	usage.DeepSeekToolUsageReported = deepSeekReported
	usage.XSearchCalls = toolUsage.XSearchCalls
	usage.XSearchPosts = toolUsage.XPostsFetched
	usage.XSearchProfiles = toolUsage.XUsersFetched
	usage.CodeExecutionCalls = toolUsage.CodeExecutionCalls
	usage.AttachmentSearchCalls = toolUsage.AttachmentSearchCalls
	usage.CollectionsSearchCalls = toolUsage.CollectionsSearchCalls
	usage.MCPCalls = toolUsage.MCPCalls
	usage.ImageToolGenerations = imageToolGenerations
	usage.ImageToolEdits = imageToolEdits
	usage.ImageToolTokens = imageToolTokens
	usage.ReasoningAccounting = reasoningAccounting
	usage.ProviderCostUSD = providerCost
	return usage.Normalize()
}

type usageCacheBreakdown struct {
	read, write, write5m, write1h, write12h int
	kind                                    string
	flatRead, flatWrite                     bool
}

func (c usageCacheBreakdown) hasShortTTL() bool {
	return c.write5m != 0 || c.write1h != 0
}

func (c usageCacheBreakdown) hasWrite() bool {
	return c.write != 0 || c.write12h != 0 || c.hasShortTTL()
}

func extractUsageCache(resp *tokenUsageResponseShape, nested *responsesUsageDetails) usageCacheBreakdown {
	usage := &resp.Usage
	// Anthropic's usage object reports cache tokens as flat fields (cache_read_input_tokens,
	// cache_creation_input_tokens) and its input_tokens is EXCLUSIVE of them, unlike the
	// nested OpenAI/Responses API detail fields where prompt_tokens/input_tokens is INCLUSIVE.
	// Track whether the flat Anthropic fields supplied the cache figures so promptTokens can
	// be corrected back to the inclusive total CalculateTokenCosts expects.
	prompt := &usage.PromptTokensDetails
	input := &usage.InputTokensDetails
	cache := usageCacheBreakdown{
		read: cmp.Or(prompt.CachedTokens, input.CachedTokens),
		kind: cmp.Or(prompt.CacheType, input.CacheType, usage.CacheType),
	}
	if cache.kind == "" {
		cache.kind = usage.XDetailsCacheType()
	}
	if cache.read == 0 && usage.CacheReadInputTokens > 0 {
		cache.read = usage.CacheReadInputTokens
		cache.flatRead = true
	}
	cache.write = prompt.CacheCreationTokens
	cache.write5m = prompt.CacheCreationTokenDetails.Ephemeral5mInputTokens
	cache.write1h = prompt.CacheCreationTokenDetails.Ephemeral1hInputTokens
	// OpenAI's 12h cache-retention write (prompt_cache_retention:"12h") is a
	// separate TTL tier reported under cache_write_tokens_details, and a single
	// request may also carry a 30m tier alongside it; both are billed, each at
	// its own rate. The 30m tier is not Anthropic's 5m one, so it fills the 5m
	// slot only when no 5m/1h split was given.
	cache.write12h = prompt.CacheWriteTokensDetails.TTL12hTokens
	if !cache.hasShortTTL() {
		cache.write5m = prompt.CacheWriteTokensDetails.TTL30mTokens
	}
	// Alibaba spells the TTL detail cache_creation.ephemeral_5m_input_tokens
	// (nested in prompt_tokens_details, no _token_details suffix).
	if !cache.hasShortTTL() {
		cache.write5m = prompt.CacheCreation.Ephemeral5mInputTokens
		cache.write1h = prompt.CacheCreation.Ephemeral1hInputTokens
	}
	if cache.write == 0 {
		cache.write = prompt.CacheWriteTokens
	}
	// Qlan (web-llm) spells the same 5m/1h split as flat counters beside
	// cache_write_tokens instead of nesting it under
	// cache_write_tokens_details, so it is read after the nested spellings
	// and only while no split is known yet — a provider that reports both
	// keeps the standard one.
	if !cache.hasShortTTL() {
		cache.write5m = prompt.CacheWrite5mTokens
		cache.write1h = prompt.CacheWrite1hTokens
	}
	if cache.write == 0 {
		cache.write = prompt.CachedCreationTokens
	}
	if !cache.hasWrite() {
		cache.write, cache.write5m, cache.write1h = prompt.CachingWrite()
	}
	if !cache.hasWrite() {
		cache.write = input.CacheCreationTokens
		cache.write5m = input.CacheCreationTokenDetails.Ephemeral5mInputTokens
		cache.write1h = input.CacheCreationTokenDetails.Ephemeral1hInputTokens
		cache.write12h = input.CacheWriteTokensDetails.TTL12hTokens
		if !cache.hasShortTTL() {
			cache.write5m = input.CacheWriteTokensDetails.TTL30mTokens
		}
	}
	// Alibaba's Qwen4 splits its explicit cache write in the Responses API's
	// cache_write_tokens_details as ttl_5m_tokens and ttl_1h_tokens: the two
	// tiers Anthropic calls 5m and 1h, each billed at its own rate.
	if !cache.hasShortTTL() {
		cache.write5m = input.CacheWriteTokensDetails.TTL5mTokens
		cache.write1h = input.CacheWriteTokensDetails.TTL1hTokens
	}
	if cache.write == 0 {
		cache.write = input.CacheWriteTokens
	}
	if cache.write == 0 {
		cache.write = usage.CacheCreationInputTokens
		cache.flatWrite = cache.write > 0
	}
	if !cache.hasShortTTL() {
		cache.write5m = usage.CacheCreation.Ephemeral5mInputTokens
		cache.write1h = usage.CacheCreation.Ephemeral1hInputTokens
		cache.flatWrite = cache.flatWrite || cache.write5m > 0 || cache.write1h > 0
	}
	if nested != nil {
		cache.read = cmp.Or(cache.read, nested.InputTokensDetails.CachedTokens)
		cache.kind = cmp.Or(cache.kind, nested.InputTokensDetails.CacheType, nested.CacheType)
		if cache.kind == "" {
			cache.kind = nested.XDetailsCacheType()
		}
		details := &nested.InputTokensDetails
		cache.write = cmp.Or(cache.write, details.CacheCreationTokens, details.CacheWriteTokens)
		cache.write12h = cmp.Or(cache.write12h, details.CacheWriteTokensDetails.TTL12hTokens)
		if !cache.hasShortTTL() {
			cache.write5m = details.CacheCreationTokenDetails.Ephemeral5mInputTokens
			cache.write1h = details.CacheCreationTokenDetails.Ephemeral1hInputTokens
		}
		if !cache.hasShortTTL() {
			cache.write5m = details.CacheWriteTokensDetails.TTL30mTokens
		}
		if !cache.hasShortTTL() {
			cache.write5m = details.CacheWriteTokensDetails.TTL5mTokens
			cache.write1h = details.CacheWriteTokensDetails.TTL1hTokens
		}
	}
	return cache
}

func extractUsageTokenDetails(resp *tokenUsageResponseShape, nested *responsesUsageDetails) TokenUsage {
	prompt, input := &resp.Usage.PromptTokensDetails, &resp.Usage.InputTokensDetails
	completion, output := &resp.Usage.CompletionTokensDetails, &resp.Usage.OutputTokensDetails
	usage := TokenUsage{
		CachedAudioInputTokens: cmp.Or(prompt.CachedAudioTokens, input.CachedAudioTokens),
		AudioInputTokens:       cmp.Or(prompt.AudioTokens, input.AudioTokens),
		ImageTokens:            cmp.Or(prompt.ImageTokens, input.ImageTokens),
		VideoInputTokens:       cmp.Or(prompt.VideoTokens, input.VideoTokens),
		AudioOutputTokens:      cmp.Or(completion.AudioTokens, output.AudioTokens),
		ReasoningTokens:        cmp.Or(completion.ReasoningTokens, output.ReasoningTokens, output.ThinkingTokens),
		OutputImageTokens:      cmp.Or(completion.ImageTokens, output.ImageTokens),
		CachedOutputTokens:     cmp.Or(completion.CachedTokens, output.CachedTokens),
		OutputTextTokens:       cmp.Or(completion.TextTokens, output.TextTokens),
		InitialPromptTokens:    cmp.Or(prompt.InitialPromptTokens, input.InitialPromptTokens),
	}
	if nested == nil {
		return usage
	}
	nestedInput, nestedOutput := &nested.InputTokensDetails, &nested.OutputTokensDetails
	usage.CachedAudioInputTokens = cmp.Or(usage.CachedAudioInputTokens, nestedInput.CachedAudioTokens)
	usage.AudioInputTokens = cmp.Or(usage.AudioInputTokens, nestedInput.AudioTokens)
	usage.ImageTokens = cmp.Or(usage.ImageTokens, nestedInput.ImageTokens)
	usage.VideoInputTokens = cmp.Or(usage.VideoInputTokens, nestedInput.VideoTokens)
	usage.InitialPromptTokens = cmp.Or(usage.InitialPromptTokens, nestedInput.InitialPromptTokens)
	usage.AudioOutputTokens = cmp.Or(usage.AudioOutputTokens, nestedOutput.AudioTokens)
	usage.ReasoningTokens = cmp.Or(usage.ReasoningTokens, nestedOutput.ReasoningTokens)
	usage.OutputImageTokens = cmp.Or(usage.OutputImageTokens, nestedOutput.ImageTokens)
	usage.CachedOutputTokens = cmp.Or(usage.CachedOutputTokens, nestedOutput.CachedTokens)
	usage.OutputTextTokens = cmp.Or(usage.OutputTextTokens, nestedOutput.TextTokens)
	return usage
}

// detectReasoningAccounting tells from the provider's own total_tokens
// whether completionTokens already contains the reasoning tokens. xAI reports
// reasoning on top of completion_tokens (total = prompt + completion +
// reasoning) while OpenAI-compatible aggregators fold it in (total = prompt +
// completion), and the same model can be served through both. Empty when the
// response does not settle it: no reasoning, no total, or a total matching
// neither sum.
func detectReasoningAccounting(promptTokens, completionTokens, reasoningTokens, totalTokens int) string {
	if reasoningTokens <= 0 || totalTokens <= 0 || promptTokens < 0 || completionTokens < 0 {
		return ""
	}
	switch totalTokens {
	case promptTokens + completionTokens + reasoningTokens:
		return ReasoningAccountingAdditive
	case promptTokens + completionTokens:
		if completionTokens >= reasoningTokens {
			return ReasoningAccountingIncluded
		}
	}
	return ""
}

// imageGenerationToolImages counts the images a built-in image_generation
// tool returned inside a chat/Responses response, split into generations and
// edits by the item ID prefix (xAI: "ig_" generation, "ie_" edit). When the
// provider's server-side tool usage object carries image_generation_calls,
// that is the authoritative total and the items only tell how many of those
// were edits; without the counter (no object, or an object without that
// key), the completed items are counted.
func imageGenerationToolImages(
	output, nestedOutput []extractedOutputItem,
	toolUsage converterutil.ServerSideToolUsage,
) (generations, edits int) {
	for _, items := range [][]extractedOutputItem{output, nestedOutput} {
		itemGenerations, itemEdits := 0, 0
		for _, item := range items {
			if item.Type != "image_generation_call" || (item.Status != "" && item.Status != "completed") {
				continue
			}
			if strings.HasPrefix(item.ID, "ie_") {
				itemEdits++
			} else {
				itemGenerations++
			}
		}
		if itemGenerations+itemEdits > 0 {
			generations, edits = itemGenerations, itemEdits
			break
		}
	}
	if !toolUsage.ImageGenerationCallsReported {
		return generations, edits
	}
	total := toolUsage.ImageGenerationCalls
	edits = min(edits, total)
	return total - edits, edits
}

type extractedChoiceWithAnnotations struct {
	Message struct {
		Annotations     []extractedAnnotation `json:"annotations,omitempty"`
		ServerToolCalls json.RawMessage       `json:"server_tool_calls,omitempty"`
	} `json:"message"`
	// Streaming chunks carry annotations and the final server_tool_calls in delta.
	Delta struct {
		Annotations     []extractedAnnotation `json:"annotations,omitempty"`
		ServerToolCalls json.RawMessage       `json:"server_tool_calls,omitempty"`
	} `json:"delta"`
}

type extractedAnnotation struct {
	Type string `json:"type,omitempty"`
}

type extractedOutputItem struct {
	Type   string `json:"type"`
	ID     string `json:"id,omitempty"`
	Status string `json:"status,omitempty"`
	Kind   string `json:"kind,omitempty"`
}

// hasDeepSeekServerToolCalls reports whether the response carries the
// native DeepSeek tool calls (Chat message.server_tool_calls, or Responses
// web_search_call items with a DeepSeek kind such as search/read_link).
func hasDeepSeekServerToolCalls(choices []extractedChoiceWithAnnotations, output, nestedOutput []extractedOutputItem) bool {
	for _, choice := range choices {
		if isJSONFieldPresent(choice.Message.ServerToolCalls) || isJSONFieldPresent(choice.Delta.ServerToolCalls) {
			return true
		}
	}
	for _, items := range [][]extractedOutputItem{output, nestedOutput} {
		for _, item := range items {
			if item.Type == "web_search_call" && item.Kind != "" {
				return true
			}
		}
	}
	return false
}

// reportedCount is a provider usage counter together with whether the
// provider reported it at all (a reported zero is authoritative).
type reportedCount struct {
	count    int
	reported bool
}

// Alibaba Responses reports search executions outside usage. Keep malformed
// extensions from discarding token usage; a valid zero overrides output items.
func webSearchRequestsFromToolUsage(raw json.RawMessage) reportedCount {
	var usage struct {
		WebSearch struct {
			NumRequests json.RawMessage `json:"num_requests"`
		} `json:"web_search"`
	}
	if json.Unmarshal(raw, &usage) != nil {
		return reportedCount{}
	}
	return reportedCountFromNumber(usage.WebSearch.NumRequests)
}

// reportedCountFromNumber reads a provider-reported count from its raw JSON
// number. Anything but a non-negative integer (fractions, underflow, values
// outside int) is not a count.
func reportedCountFromNumber(raw json.RawMessage) reportedCount {
	number := bytes.TrimSpace(raw)
	if len(number) == 0 {
		return reportedCount{}
	}
	// Retain every decimal digit and the full int64 range; rounding toward zero
	// prevents a fractional count from rounding up to an integer.
	value, _, err := big.ParseFloat(string(number), 10, max(64, uint(len(number))*4), big.ToZero)
	if err != nil {
		return reportedCount{}
	}
	count, accuracy := value.Int64()
	if accuracy != big.Exact || count < 0 || count > math.MaxInt {
		return reportedCount{}
	}
	if count == 0 {
		mantissa, _, _ := strings.Cut(strings.ToLower(string(number)), "e")
		if strings.ContainsAny(mantissa, "123456789") {
			return reportedCount{} // Underflow is not an authoritative zero.
		}
	}
	return reportedCount{int(count), true}
}

// imageToolTokensFromToolUsage reads the built-in image_generation tool's
// token report (OpenAI Responses tool_usage.image_gen). Without a breakdown
// that adds up to the total, input counts as text and output as image. A
// report whose totals are not counts is ignored. The model that drew the
// images is the one the report names (a Chat answer converted from a Responses
// one, see converterutil.WithImageToolModel), or the answer's tools.
func imageToolTokensFromToolUsage(raw, tools json.RawMessage) ImageToolTokens {
	var usage struct {
		ImageGen *struct {
			Model               any             `json:"model"`
			InputTokens         json.RawMessage `json:"input_tokens"`
			OutputTokens        json.RawMessage `json:"output_tokens"`
			InputTokensDetails  json.RawMessage `json:"input_tokens_details"`
			OutputTokensDetails json.RawMessage `json:"output_tokens_details"`
		} `json:"image_gen"`
	}
	if len(raw) == 0 || json.Unmarshal(raw, &usage) != nil || usage.ImageGen == nil {
		return ImageToolTokens{}
	}
	report := usage.ImageGen
	input, output := reportedCountFromNumber(report.InputTokens), reportedCountFromNumber(report.OutputTokens)
	if !input.reported || !output.reported {
		return ImageToolTokens{}
	}
	inputText, inputImage := splitImageToolTokens(report.InputTokensDetails, input.count, input.count, 0)
	outputText, outputImage := splitImageToolTokens(report.OutputTokensDetails, output.count, 0, output.count)
	tokens := ImageToolTokens{
		InputText: inputText, InputImage: inputImage,
		OutputImage: outputImage, OutputText: outputText,
		Reported: true,
	}
	if tokens.IsZero() {
		return tokens // OpenAI names the model even when nothing was drawn.
	}
	model, _ := report.Model.(string)
	tokens.Model = strings.TrimSpace(model)
	var hosted []converterutil.HostedTool
	if tokens.Model == "" && len(tools) > 0 && json.Unmarshal(tools, &hosted) == nil {
		tokens.Model = converterutil.ImageToolModel(hosted)
	}
	return tokens
}

// splitImageToolTokens returns the text and image parts of total by its
// breakdown, a part left out being zero, or the given default when there is no
// breakdown that adds up to total.
func splitImageToolTokens(details json.RawMessage, total, defaultText, defaultImage int) (text, image int) {
	var parts struct {
		TextTokens  json.RawMessage `json:"text_tokens"`
		ImageTokens json.RawMessage `json:"image_tokens"`
	}
	if len(details) == 0 || json.Unmarshal(details, &parts) != nil {
		return defaultText, defaultImage
	}
	textCount, imageCount := reportedCountFromNumber(parts.TextTokens), reportedCountFromNumber(parts.ImageTokens)
	invalid := isJSONFieldPresent(parts.TextTokens) && !textCount.reported ||
		isJSONFieldPresent(parts.ImageTokens) && !imageCount.reported
	if invalid || textCount.count+imageCount.count != total {
		return defaultText, defaultImage
	}
	return textCount.count, imageCount.count
}

func webSearchRequestsFromUsage(values ...int) int {
	for _, value := range values {
		if value > 0 {
			return value
		}
	}
	return 0
}

// webSearchRequestsFromExtractedResponse picks one web search count for the
// response, never adding different representations of the same executions
// together: a usage counter reported by the provider (top-level usage, then
// the response.completed event's usage) wins over counting web_search_call
// output items, which in turn wins over url_citation annotations. A counter
// the provider reported as zero (xAI's server-side tool usage object) ends
// the search too: xAI bills only successful executions, so items of failed
// attempts or citations must not turn that zero into a charge.
// isJSONFieldPresent reports whether a raw JSON field is set to a non-null value.
func isJSONFieldPresent(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null"))
}

// webSearchRequestsFromExtractedResponseWithNative is the same with a flag
// that says DeepSeek's native tools produced the citations: then url_citation
// annotations are not counted as a paid web search (the native search is free
// and logged in DeepSeekSearchCalls).
func webSearchRequestsFromExtractedResponseWithNative(
	usageRequests reportedCount,
	nestedUsageRequests reportedCount,
	choices []extractedChoiceWithAnnotations,
	output []extractedOutputItem,
	nestedOutput []extractedOutputItem,
	searchResults json.RawMessage,
	deepSeekNative bool,
) int {
	if deepSeekNative {
		// DeepSeek's native server tools are free: only the tokens the
		// results add to the context are billed. Neither the provider's
		// own web_search_requests count nor citations become a paid search.
		return 0
	}
	if requests := webSearchRequestsFromUsage(usageRequests.count, nestedUsageRequests.count); requests > 0 {
		return requests
	}
	if usageRequests.reported || nestedUsageRequests.reported {
		return 0
	}
	if requests := countCompletedWebSearchOutputItems(output); requests > 0 {
		return requests
	}
	if requests := countCompletedWebSearchOutputItems(nestedOutput); requests > 0 {
		return requests
	}
	if hasWebSearchResults(searchResults) {
		return 1
	}
	// A citation proves a search but not how many: one per response.
	for _, choice := range choices {
		for _, annotation := range choice.Message.Annotations {
			if annotation.Type == "url_citation" {
				return 1
			}
		}
		for _, annotation := range choice.Delta.Annotations {
			if annotation.Type == "url_citation" {
				return 1
			}
		}
	}
	return 0
}

func hasWebSearchResults(raw json.RawMessage) bool {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '[' {
		return false
	}
	var results []json.RawMessage
	return json.Unmarshal(raw, &results) == nil && len(results) > 0
}

func countCompletedWebSearchOutputItems(output []extractedOutputItem) int {
	count := 0
	for _, item := range output {
		if item.Type != "web_search_call" {
			continue
		}
		if item.Status == "" || item.Status == "completed" {
			count++
		}
	}
	return count
}
