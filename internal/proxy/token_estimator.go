package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"maps"
	"math"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	// goccyjson is used only for appendChatCompletionDeltaText/appendResponsesDeltaText
	// (small, per-SSE-chunk typed unmarshals in the streaming hot path) — benchmarked
	// separately from this file's other encoding/json uses, which stay on stdlib.
	goccyjson "github.com/goccy/go-json"
	"github.com/tiktoken-go/tokenizer"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
)

// Fixed OpenAI Chat Completions framing tokens around messages and the assistant reply.
const (
	openAIChatTokensPerMessage = 3
	openAIChatTokensPerName    = 1
	openAIChatReplyPrimer      = 3
)

// Tokens a cross-encoder puts around each query-document pair: <s> query
// </s></s> document </s> for XLM-RoBERTa models such as bge-reranker-v2-m3.
// BERT models use one fewer.
const rerankTokensPerPair = 4

const (
	promptSampleWindows     = 32
	promptSampleWindowBytes = 512
)

const (
	tokenizerMaxExactWordBytes     = 4096
	tokenizerLongWordSampleBytes   = 256
	tokenizerLongWordFallbackRatio = 4
)

var openAIInjectedPromptFields = []string{"tools", "functions", "response_format"}

// estimatePromptTokens estimates the number of prompt tokens from the request body.
func estimatePromptTokens(body []byte) int {
	return estimatePromptTokensForModel(body, "")
}

func estimatePromptTokensForModel(body []byte, model string) int {
	if len(body) == 0 {
		return 0
	}

	raw, ok := decodeRequestBody(body)
	if !ok {
		return 0
	}
	return estimatePromptTokensFromRaw(raw, model)
}

// estimatePromptTokensFromRaw is estimatePromptTokensForModel for an already decoded body.
func estimatePromptTokensFromRaw(raw map[string]interface{}, model string) int {
	if model == "" {
		model, _ = raw["model"].(string)
	}

	return estimatePromptTokensWithCodec(raw, tokenizerForModel(model))
}

// estimatePromptTokensBySample is the prompt-token estimate that tokenizes the prompt
// text in full only when it is short; otherwise it tokenizes evenly spaced windows of it
// and scales their tokens per byte to the whole text.
func estimatePromptTokensBySample(raw map[string]interface{}, model string) int {
	if model == "" {
		model, _ = raw["model"].(string)
	}
	sample := &promptSampleCodec{}
	total := estimatePromptTokensWithCodec(raw, sample)
	if sample.bytes == 0 {
		return total
	}
	return total - sample.sizeTokens + sample.tokens(tokenizerForModel(model))
}

func estimatePromptTokensWithCodec(raw map[string]interface{}, enc tokenizer.Codec) int {
	if tokens := countOpenAIChatPromptTokensFromRaw(enc, raw); tokens > 0 {
		return tokens
	}
	if tokens := countSystemOnePromptTokens(enc, raw); tokens > 0 {
		return tokens
	}
	if tokens := countRerankPromptTokens(enc, raw); tokens > 0 {
		return tokens
	}
	if tokens := countPromptTextTokens(enc, raw); tokens > 0 {
		return tokens
	}
	return 1
}

func decodeRequestBody(body []byte) (map[string]interface{}, bool) {
	var raw map[string]interface{}
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, false
	}
	return raw, true
}

func countOpenAIChatPromptTokensFromRaw(enc tokenizer.Codec, raw map[string]interface{}) int {
	messages, ok := raw["messages"].([]interface{})
	if !ok {
		return 0
	}

	total := openAIChatReplyPrimer
	for _, item := range messages {
		msg, ok := item.(map[string]interface{})
		if !ok {
			continue
		}
		total += countOpenAIMessageTokens(enc, msg)
	}

	for _, key := range openAIInjectedPromptFields {
		if value, exists := raw[key]; exists {
			total += countCompactJSONTokens(enc, value)
		}
	}

	return total
}

// countSystemOnePromptTokens estimates a native System One body (POST
// /v1/systemone): the state (text as is, an object or array as compact JSON)
// plus every question with its nested instructions and criteria, as compact
// JSON, so the estimate grows with both the input and the number of questions.
// 0 for a body with neither field, i.e. another API's.
func countSystemOnePromptTokens(enc tokenizer.Codec, raw map[string]interface{}) int {
	state, hasState := raw["state"]
	questions, hasQuestions := raw["questions"]
	if !hasState && !hasQuestions {
		return 0
	}
	total := 0
	switch v := state.(type) {
	case nil:
	case string:
		total += countTextTokens(enc, v)
	default:
		total += countCompactJSONTokens(enc, v)
	}
	if questions != nil {
		total += countCompactJSONTokens(enc, questions)
	}
	return total
}

// countRerankPromptTokens estimates a rerank body (POST /v1/rerank). The model
// scores the query against every document as a separate pair, and the upstream
// counts each pair's tokens, so the query and the pair framing are counted once
// per document. A document is a string or an object with text or content parts;
// a lone document may come without the list around it. 0 for a body without
// documents, i.e. another API's.
func countRerankPromptTokens(enc tokenizer.Codec, raw map[string]interface{}) int {
	var documents []interface{}
	switch v := raw["documents"].(type) {
	case []interface{}:
		documents = v
	case string, map[string]interface{}:
		documents = []interface{}{v}
	}
	if len(documents) == 0 {
		return 0
	}
	total := len(documents) * (countPromptValueTokens(enc, raw["query"]) + rerankTokensPerPair)
	for _, document := range documents {
		total += countPromptValueTokens(enc, document)
	}
	return total
}

func countPromptTextTokens(enc tokenizer.Codec, raw map[string]interface{}) int {
	total := 0
	for _, key := range []string{"input", "instructions", "prompt", "system"} {
		if value, exists := raw[key]; exists {
			total += countPromptValueTokens(enc, value)
		}
	}
	for _, key := range openAIInjectedPromptFields {
		if value, exists := raw[key]; exists {
			total += countCompactJSONTokens(enc, value)
		}
	}
	return total
}

func countPromptValueTokens(enc tokenizer.Codec, value interface{}) int {
	switch v := value.(type) {
	case string:
		return countTextTokens(enc, v)
	case []interface{}:
		total := 0
		for _, item := range v {
			total += countPromptValueTokens(enc, item)
		}
		return total
	case map[string]interface{}:
		total := 0
		if content, exists := v["content"]; exists {
			total += countPromptValueTokens(enc, content)
		}
		if input, exists := v["input"]; exists {
			total += countPromptValueTokens(enc, input)
		}
		if text, ok := v["text"].(string); ok {
			total += countTextTokens(enc, text)
		}
		return total
	default:
		return 0
	}
}

func countOpenAIMessageTokens(enc tokenizer.Codec, msg map[string]interface{}) int {
	total := openAIChatTokensPerMessage
	for key, value := range msg {
		switch key {
		case "name":
			if text, ok := value.(string); ok {
				total += countTextTokens(enc, text) + openAIChatTokensPerName
			}
		case "role":
			if text, ok := value.(string); ok {
				total += countTextTokens(enc, text)
			}
		case "content":
			total += countMessageContentTokens(enc, value)
		case "tool_calls", "function_call":
			total += countCompactJSONTokens(enc, unsignedToolCalls(value))
		case "tool_call_id":
			if id, ok := value.(string); ok {
				id, _ = converterutil.SplitToolCallIDSignature(id)
				total += countTextTokens(enc, id)
			}
		case "refusal", "reasoning_content":
			if text, ok := value.(string); ok {
				total += countTextTokens(enc, text)
			}
		}
	}
	return total
}

// unsignedToolCalls returns a message's tool calls without the Gemini thought
// signatures their IDs carry: a signature is not prompt text. The signed calls are
// copied, not changed.
func unsignedToolCalls(value interface{}) interface{} {
	calls, ok := value.([]interface{})
	if !ok {
		return value
	}
	unsigned := slices.Clone(calls)
	for i, item := range calls {
		call, _ := item.(map[string]interface{})
		id, _ := call["id"].(string)
		if baseID, signature := converterutil.SplitToolCallIDSignature(id); signature != nil {
			call = maps.Clone(call)
			call["id"] = baseID
			unsigned[i] = call
		}
	}
	return unsigned
}

func countMessageContentTokens(enc tokenizer.Codec, content interface{}) int {
	switch v := content.(type) {
	case string:
		return countTextTokens(enc, v)
	case []interface{}:
		total := 0
		for _, part := range v {
			block, ok := part.(map[string]interface{})
			if !ok {
				continue
			}
			switch block["type"] {
			case "text", "input_text", "output_text":
				if text, ok := block["text"].(string); ok {
					total += countTextTokens(enc, text)
				}
			case "tool_result":
				total += countMessageContentTokens(enc, block["content"])
			default:
				if text, ok := block["text"].(string); ok {
					total += countTextTokens(enc, text)
				}
			}
		}
		return total
	default:
		return 0
	}
}

func countCompactJSONTokens(enc tokenizer.Codec, value interface{}) int {
	data, err := json.Marshal(value)
	if err != nil {
		return 0
	}
	return countTextTokens(enc, string(data))
}

func countTextTokensForModel(model, text string) int {
	return countTextTokens(tokenizerForModel(model), text)
}

func countTextTokens(enc tokenizer.Codec, text string) int {
	if enc == nil || text == "" {
		return 0
	}
	if sample, ok := enc.(*promptSampleCodec); ok {
		count, _ := sample.Count(text)
		return count
	}
	if hasLongWord(text) {
		return countTextTokensWithEstimatedLongWords(enc, text)
	}
	return countTextTokensDirect(enc, text)
}

func countTextTokensDirect(enc tokenizer.Codec, text string) int {
	count, err := enc.Count(text)
	if err != nil {
		return 0
	}
	return count
}

func countTextTokensWithEstimatedLongWords(enc tokenizer.Codec, text string) int {
	total := 0
	segmentStart := 0
	wordStart := -1

	for offset, r := range text {
		if unicode.IsSpace(r) {
			if isLongWord(text, wordStart, offset) {
				total += countTextTokensDirect(enc, text[segmentStart:wordStart])
				total += estimateLongWordTokens(enc, text[wordStart:offset])
				segmentStart = offset
			}
			wordStart = -1
			continue
		}
		if wordStart < 0 {
			wordStart = offset
		}
	}

	if isLongWord(text, wordStart, len(text)) {
		total += countTextTokensDirect(enc, text[segmentStart:wordStart])
		total += estimateLongWordTokens(enc, text[wordStart:])
		return total
	}

	return total + countTextTokensDirect(enc, text[segmentStart:])
}

func estimateLongWordTokens(enc tokenizer.Codec, text string) int {
	samples := longWordSamples(text)
	sampleBytes := 0
	sampleTokens := 0
	for _, sample := range samples {
		sampleBytes += len(sample)
		sampleTokens += countTextTokensDirect(enc, sample)
	}
	if sampleBytes == 0 || sampleTokens == 0 {
		return estimateLongWordTokensByBytes(len(text))
	}
	return max(1, (len(text)*sampleTokens+sampleBytes-1)/sampleBytes)
}

func longWordSamples(text string) []string {
	if len(text) <= tokenizerLongWordSampleBytes {
		return []string{text}
	}

	return []string{
		textSample(text, 0),
		textSample(text, len(text)/2-tokenizerLongWordSampleBytes/2),
		textSample(text, len(text)-tokenizerLongWordSampleBytes),
	}
}

func textSample(text string, start int) string {
	if start < 0 {
		start = 0
	}
	if maxStart := len(text) - tokenizerLongWordSampleBytes; start > maxStart {
		start = maxStart
	}

	start = previousRuneBoundary(text, start)
	end := nextRuneBoundary(text, start+tokenizerLongWordSampleBytes)
	return text[start:end]
}

// promptSampleCodec collects the prompt texts instead of tokenizing them; Count returns
// a size estimate so the prompt walkers see the same non-zero counts as with a tokenizer.
type promptSampleCodec struct {
	texts      []string
	bytes      int
	sizeTokens int
}

func (c *promptSampleCodec) GetName() string { return "prompt-sample" }

func (c *promptSampleCodec) Count(text string) (int, error) {
	count := estimateLongWordTokensByBytes(len(text))
	c.texts = append(c.texts, text)
	c.bytes += len(text)
	c.sizeTokens += count
	return count, nil
}

func (c *promptSampleCodec) Encode(string) ([]uint, []string, error) {
	return nil, nil, errors.New("prompt sample does not encode")
}

func (c *promptSampleCodec) Decode([]uint) (string, error) {
	return "", errors.New("prompt sample does not decode")
}

// ErrorMode and SetErrorMode satisfy tokenizer.Codec. The sample codec only
// collects raw text for later tokenization, so UTF-8 error handling does not
// apply to it.
func (c *promptSampleCodec) ErrorMode() tokenizer.ErrorMode { return tokenizer.ErrorModeNone }

func (c *promptSampleCodec) SetErrorMode(tokenizer.ErrorMode) {}

func (c *promptSampleCodec) tokens(enc tokenizer.Codec) int {
	if c.bytes <= promptSampleWindows*promptSampleWindowBytes {
		total := 0
		for _, text := range c.texts {
			total += countTextTokens(enc, text)
		}
		return total
	}
	// A window may span several texts; each is tokenized on its own, and a text no
	// longer than a window is taken whole to keep its token boundaries.
	stride := c.bytes / promptSampleWindows
	sampleBytes, sampleTokens := 0, 0
	index, start := 0, 0
	for window := range promptSampleWindows {
		offset := window*stride + stride/2
		end := min(offset+promptSampleWindowBytes, c.bytes)
		for offset >= start+len(c.texts[index]) {
			start += len(c.texts[index])
			index++
		}
		for i, textStart := index, start; i < len(c.texts) && textStart < end; i++ {
			text := c.texts[i]
			from, to := 0, len(text)
			if len(text) > promptSampleWindowBytes {
				from = previousRuneBoundary(text, max(offset-textStart, 0))
				to = nextRuneBoundary(text, min(end-textStart, len(text)))
			}
			if to > from {
				sampleBytes += to - from
				sampleTokens += countTextTokensDirect(enc, text[from:to])
			}
			textStart += len(text)
		}
	}
	if sampleBytes == 0 || sampleTokens == 0 {
		return c.sizeTokens
	}
	return max(1, int(math.Ceil(float64(c.bytes)*float64(sampleTokens)/float64(sampleBytes))))
}

func estimateLongWordTokensByBytes(bytes int) int {
	return max(1, (bytes+tokenizerLongWordFallbackRatio-1)/tokenizerLongWordFallbackRatio)
}

func hasLongWord(text string) bool {
	wordStart := -1
	for offset, r := range text {
		if unicode.IsSpace(r) {
			wordStart = -1
			continue
		}
		if wordStart < 0 {
			wordStart = offset
		}
		if isLongWord(text, wordStart, offset) {
			return true
		}
	}
	return isLongWord(text, wordStart, len(text))
}

func isLongWord(_ string, start, end int) bool {
	return start >= 0 && end-start > tokenizerMaxExactWordBytes
}

func previousRuneBoundary(text string, offset int) int {
	for offset > 0 && !utf8.RuneStart(text[offset]) {
		offset--
	}
	return offset
}

func nextRuneBoundary(text string, offset int) int {
	if offset >= len(text) {
		return len(text)
	}
	for offset < len(text) && !utf8.RuneStart(text[offset]) {
		offset++
	}
	return offset
}

func tokenizerForModel(model string) tokenizer.Codec {
	normalized := normalizeOpenAIModelName(model)
	if normalized != "" {
		if enc, err := tokenizer.ForModel(tokenizer.Model(normalized)); err == nil {
			return enc
		}
	}

	switch {
	case strings.HasPrefix(normalized, "gpt-6"),
		strings.HasPrefix(normalized, "gpt-5"),
		strings.HasPrefix(normalized, "gpt-4.1"),
		strings.HasPrefix(normalized, "gpt-4.5"),
		strings.HasPrefix(normalized, "gpt-4o"),
		strings.HasPrefix(normalized, "chatgpt-4o"),
		strings.HasPrefix(normalized, "o1"),
		strings.HasPrefix(normalized, "o3"),
		strings.HasPrefix(normalized, "o4"):
		return tokenizerForEncoding(tokenizer.O200kBase)
	case strings.HasPrefix(normalized, "gpt-4"),
		strings.HasPrefix(normalized, "gpt-3.5"),
		strings.HasPrefix(normalized, "gpt-35"),
		strings.HasPrefix(normalized, "ft:gpt-4"),
		strings.HasPrefix(normalized, "ft:gpt-3.5"):
		return tokenizerForEncoding(tokenizer.Cl100kBase)
	default:
		return tokenizerForEncoding(tokenizer.O200kBase)
	}
}

func tokenizerForEncoding(encoding tokenizer.Encoding) tokenizer.Codec {
	enc, err := tokenizer.Get(encoding)
	if err != nil {
		return nil
	}
	return enc
}

func normalizeOpenAIModelName(model string) string {
	return openai.NormalizeModelName(model)
}

type completionTokenAccumulator struct {
	model string
	text  strings.Builder
	// payloadBuf is reused across AddChunk calls (dst[:0] pattern) so a
	// stream's per-chunk delta-text extraction doesn't allocate a fresh
	// [][]byte on every chunk. Safe because each accumulator is created fresh
	// per stream (see newCompletionTokenAccumulator) — never shared across
	// concurrent streams.
	payloadBuf [][]byte
	// skipVisionMarkers drops the image descriptions the vision fallback prepended
	// to this stream: they were not generated by the model.
	skipVisionMarkers bool
	// progress, when set, receives AnswerProgress after every append, so the
	// finalizer can compare it with the progress a usage frame was seen at
	// without re-tokenizing the whole text (see AnswerProgress).
	progress *int
	// countTokens gates the tokenizer: with tiktoken_enabled=false the text is
	// still accumulated (the spend log's output_chars reads it), but TokenCount
	// stays 0 rather than paying for a tokenizer the deployment turned off.
	countTokens bool
}

func newCompletionTokenAccumulator(model string) *completionTokenAccumulator {
	return &completionTokenAccumulator{model: model, countTokens: true}
}

// newCompletionTokenAccumulator returns an accumulator for every stream, even
// when tiktoken_enabled=false: the spend log's output_chars is the length of the
// answer text, and it has to be reported for a deployment that turned token
// counting off. Only the tokenizer call is gated (see countTokens), so what a
// tiktoken-off deployment pays for is the per-chunk delta-text parse it used to
// skip -- the same parse the token count itself is read from.
func (p *Proxy) newCompletionTokenAccumulator(model string, logCtx *RequestLogContext) *completionTokenAccumulator {
	a := newCompletionTokenAccumulator(model)
	a.countTokens = p.tiktokenEnabled
	a.skipVisionMarkers = logCtx != nil && logCtx.visionInject != nil
	if logCtx != nil {
		a.progress = &logCtx.answerProgress
		// The spend event reads the answer's length in characters from here:
		// the accumulator is the only place that holds the answer text, and the
		// finalizer has already joined the goroutines that write it.
		logCtx.outputCharsFn = a.OutputChars
	}
	return a
}

// setPromptTokensEstimate arms logCtx's lazy local-tokenizer fallback estimate for the
// given request body/model. The estimator itself (full body JSON decode + tiktoken BPE)
// only runs if a consumer later calls logCtx.promptTokensEstimate() — i.e. only when the
// provider genuinely didn't report usage. body must not be mutated by the caller after
// this point (verified true at every current call site: the retry loops that could
// reassign body/proxyBody have already broken out by the time streaming starts).
// No-op (leaves the estimator unarmed, so promptTokensEstimate() returns 0) when
// tiktoken_enabled=false.
func (p *Proxy) setPromptTokensEstimate(logCtx *RequestLogContext, body []byte, model string) {
	if logCtx == nil || !p.tiktokenEnabled {
		return
	}
	// Re-armed for another attempt's body: the memoized value is stale.
	logCtx.promptTokensEstimateReady = false
	logCtx.promptTokensEstimateVal = 0
	cred := logCtx.Credential
	logCtx.promptTokensEstimateFn = func() int {
		tokens := estimatePromptTokensForModel(promptBodyForEstimate(cred, model, body), model)
		tokens = addNativeWSHistoryTokens(logCtx.Context(), tokens)
		return tokens
	}
}

// promptBodyForEstimate returns body as the request to cred is counted: the
// assistant reasoning moved into reasoning_content where the destination gets
// that move (converter.ReasoningToReasoningContentForDestination), because the
// count reads reasoning_content, not thinking_blocks. A Z.AI request that does
// not preserve the history's reasoning drops that text, so it is not counted
// either (openai.ZAIPreservesHistoryReasoning). Every other body is counted as
// is.
func promptBodyForEstimate(cred *config.CredentialConfig, model string, body []byte) []byte {
	if cred == nil {
		return body
	}
	providerType := cred.EffectiveProviderType()
	counted := converter.ReasoningToReasoningContentForDestination(providerType, cred.BaseURL, body)
	if openai.IsZAIOpenAIEndpoint(cred.BaseURL) && !openai.ZAIPreservesHistoryReasoning(cred.BaseURL, model, body) {
		return openai.DropReasoningContent(counted)
	}
	return counted
}

func (a *completionTokenAccumulator) AddChunk(chunk []byte) {
	if a == nil {
		return
	}
	a.payloadBuf = splitSSEPayloads(chunk, a.payloadBuf)
	a.appendPayloadsText(a.payloadBuf)
}

// AddPayloads adds delta text from payloads a caller already split out of the
// current chunk (e.g. tokenCapturingWriter.Write or an onChunk closure that
// splits once and shares the sub-slices with every consumer) — avoids a
// second, redundant split of the same chunk that AddChunk would otherwise do.
func (a *completionTokenAccumulator) AddPayloads(payloads [][]byte) {
	if a == nil {
		return
	}
	a.appendPayloadsText(payloads)
}

func (a *completionTokenAccumulator) appendPayloadsText(payloads [][]byte) {
	for _, payload := range payloads {
		appendDeltaTextForPayload(&a.text, payload)
	}
	if a.progress != nil {
		*a.progress = a.text.Len()
	}
}

// AnswerProgress is a monotonic, O(1) measure of how much answer text has been
// accumulated so far. It is deliberately in bytes, not tokens: callers only use
// it to tell whether any answer text arrived after a usage frame (see
// lastUsageAnswerProgress), and TokenCount re-tokenizes the whole text on every
// call — calling it on every usage-bearing chunk made a provider that reports
// usage incrementally pay quadratic tokenizer cost.
func (a *completionTokenAccumulator) AnswerProgress() int {
	if a == nil {
		return 0
	}
	return a.text.Len()
}

// OutputChars is the length of the answer text in characters, with the vision
// fallback's injected markers excluded (they were not the model's answer). It
// is what the spend log records as output_chars, so an answer a provider billed
// as zero output tokens is told apart from a request that produced nothing.
func (a *completionTokenAccumulator) OutputChars() int {
	if a == nil || a.text.Len() == 0 {
		return 0
	}
	text := a.text.String()
	if a.skipVisionMarkers {
		text, _ = stripVisionMarkerText(text)
	}
	return utf8.RuneCountInString(text)
}

func (a *completionTokenAccumulator) TokenCount() int {
	if a == nil || !a.countTokens || a.text.Len() == 0 {
		return 0
	}
	text := a.text.String()
	if a.skipVisionMarkers {
		text, _ = stripVisionMarkerText(text)
	}
	return countTextTokensForModel(a.model, text)
}

// countStreamedTextTokens counts the tokens of the answer text a buffered
// stream carried, without a live accumulator to fill.
//
// It is for the paths that read a provider's stream whole instead of chunk
// by chunk: the router-run tool loop's own read. There the fallback for a
// missing completion count has to be the answer's own size -- the request's
// total is prompt-shaped (prompt + completion + cache), and using it would
// bill an answer as output for the whole prompt.
//
// Zero when tiktoken is off: the count is an estimate, and a wrong one is
// worse than none.
func (p *Proxy) countStreamedTextTokens(model string, raw []byte) int {
	if !p.tiktokenEnabled || len(raw) == 0 {
		return 0
	}
	acc := p.newCompletionTokenAccumulator(model, nil)
	if acc == nil {
		return 0
	}
	acc.AddChunk(raw)
	return acc.TokenCount()
}

func extractCompletionDeltaText(chunk []byte) string {
	payloads := splitSSEPayloads(chunk, nil)
	if len(payloads) == 0 {
		return ""
	}

	var b strings.Builder
	for _, payload := range payloads {
		appendDeltaTextForPayload(&b, payload)
	}
	return b.String()
}

// appendDeltaTextForPayload picks which shape-specific decoder(s) to run for a
// single SSE payload. A stream is always either Chat-Completions-shaped or
// Responses-shaped, never both, so unconditionally running both
// appendChatCompletionDeltaText and appendResponsesDeltaText — as this used
// to do — means one of the two always does a full, wasted json.Unmarshal of
// the same bytes. A raw substring check is a cheap, allocation-free way to
// rule out the shape that can't match before paying for its unmarshal; a
// false positive (the substring appearing inside delta text itself, e.g. a
// model streaming a code sample containing `"type"`) only costs one harmless
// extra unmarshal that finds no matching top-level field, same as today —
// never a wrong result. (A map[string]json.RawMessage pre-decode was tried
// first and measured slower here: the extra map/RawMessage allocations
// outweigh the unmarshal it saves at this payload size.)
func appendDeltaTextForPayload(b *strings.Builder, payload []byte) {
	if bytes.Contains(payload, []byte(`"choices"`)) {
		appendChatCompletionDeltaText(b, payload)
	}
	if bytes.Contains(payload, []byte(`"content_block_delta"`)) || bytes.Contains(payload, []byte(`"content_block_start"`)) {
		appendMessagesDeltaText(b, payload)
	}
	if bytes.Contains(payload, sseTypeNeedle) {
		appendResponsesDeltaText(b, payload)
	}
}

func appendChatCompletionDeltaText(b *strings.Builder, payload []byte) {
	var data struct {
		Choices []struct {
			// Legacy /v1/completions streams choices[].text instead of
			// choices[].delta.content; read both shapes here so the TTFT scan
			// and the completion-token estimate work for either endpoint.
			Text  string `json:"text"`
			Delta struct {
				Content interface{} `json:"content"`
				// Reasoning text is billed as completion tokens, so an aborted stream has
				// to account for it the same way the Responses shape already counts
				// "response.reasoning_text.delta" and the Messages shape counts
				// "thinking_delta". Without it a reasoning model that streamed nothing but
				// reasoning before the abort is billed for no completion at all.
				//
				// Counting it also aligns the TTFT scan (ttftScanState.observe in stream.go
				// shares this decoder): a reasoning model now stamps CompletionStartTime at
				// its first reasoning delta, which is when the client really starts
				// receiving tokens, and which is already how the other two shapes behave.
				//
				// OpenAI-compatible providers spell the field either way, so both are read
				// here: the raw upstream payload reaches this decoder before
				// internal/responsecompat folds "reasoning" into "reasoning_content".
				// They are decoded as interface{} rather than string for the same reason
				// Content is: a provider sending a non-string here would otherwise fail the
				// whole unmarshal and silently drop the content text along with it.
				ReasoningContent interface{} `json:"reasoning_content"`
				Reasoning        interface{} `json:"reasoning"`
				Refusal          string      `json:"refusal"`
				FunctionCall     *struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function_call,omitempty"`
				ToolCalls []struct {
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls,omitempty"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if err := goccyjson.Unmarshal(payload, &data); err != nil {
		return
	}
	for _, choice := range data.Choices {
		if choice.Text != "" {
			b.WriteString(choice.Text)
		}
		appendDeltaValueText(b, choice.Delta.Content)
		appendDeltaValueText(b, converterutil.PickReasoningField(choice.Delta.ReasoningContent, choice.Delta.Reasoning))
		b.WriteString(choice.Delta.Refusal)
		if choice.Delta.FunctionCall != nil {
			b.WriteString(choice.Delta.FunctionCall.Name)
			b.WriteString(choice.Delta.FunctionCall.Arguments)
		}
		for _, call := range choice.Delta.ToolCalls {
			b.WriteString(call.Function.Name)
			b.WriteString(call.Function.Arguments)
		}
	}
}

func appendResponsesDeltaText(b *strings.Builder, payload []byte) {
	var event struct {
		Type  string      `json:"type"`
		Delta interface{} `json:"delta"`
		Item  struct {
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"item"`
	}
	if err := goccyjson.Unmarshal(payload, &event); err != nil || event.Type == "" {
		return
	}

	switch event.Type {
	case "response.output_text.delta",
		"response.refusal.delta",
		"response.reasoning_text.delta",
		"response.reasoning_summary_text.delta",
		"response.function_call_arguments.delta",
		"response.mcp_call_arguments.delta",
		"response.custom_tool_call_input.delta",
		"response.code_interpreter_call_code.delta":
		appendDeltaValueText(b, event.Delta)
	case "response.output_item.added":
		// The item start announces a tool's name before any argument delta
		// arrives. The client already has a tool call at that point, so this
		// is a first token for the TTFT scan -- the same way the
		// Chat-Completions decoder counts a name-only tool_calls chunk. A
		// message item has no name and writes nothing.
		switch event.Item.Type {
		case "function_call", "custom_tool_call", "mcp_call", "code_interpreter_call":
			b.WriteString(event.Item.Name)
		}
	}
}

func appendMessagesDeltaText(b *strings.Builder, payload []byte) {
	var event struct {
		Type  string `json:"type"`
		Delta struct {
			Type        string `json:"type"`
			Text        string `json:"text"`
			Thinking    string `json:"thinking"`
			PartialJSON string `json:"partial_json"`
		} `json:"delta"`
		ContentBlock struct {
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"content_block"`
	}
	if err := goccyjson.Unmarshal(payload, &event); err != nil {
		return
	}
	switch event.Type {
	case "content_block_delta":
		switch event.Delta.Type {
		case "text_delta":
			b.WriteString(event.Delta.Text)
		case "thinking_delta":
			b.WriteString(event.Delta.Thinking)
		case "input_json_delta":
			b.WriteString(event.Delta.PartialJSON)
		}
	case "content_block_start":
		// A tool_use block's start carries the tool name before any argument
		// delta. The model has committed to the call and the client sees it,
		// so it is a first token for the TTFT scan, matching the
		// Chat-Completions decoder's treatment of a name-only tool_calls
		// chunk. Text and thinking blocks start with no content and write
		// nothing.
		switch event.ContentBlock.Type {
		case "tool_use", "server_tool_use":
			b.WriteString(event.ContentBlock.Name)
		}
	}
}

func appendDeltaValueText(b *strings.Builder, value interface{}) {
	switch v := value.(type) {
	case string:
		b.WriteString(v)
	case []interface{}:
		for _, item := range v {
			block, ok := item.(map[string]interface{})
			if !ok {
				continue
			}
			if text, ok := block["text"].(string); ok {
				b.WriteString(text)
			}
		}
	}
}
