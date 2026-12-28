package proxy

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tiktoken-go/tokenizer"
)

func TestEstimatePromptTokensForModel_OpenAIChatUsesTokenizer(t *testing.T) {
	body := []byte(`{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello"}]}`)

	got := estimatePromptTokensForModel(body, "gpt-4o-mini")

	assert.Equal(t, 8, got)
}

func TestEstimatePromptTokensForModel_GPTReasoningFamiliesUseTokenizer(t *testing.T) {
	body := []byte(`{"messages":[{"role":"user","content":"hello"}]}`)

	for _, model := range []string{"gpt-5", "gpt-5-mini", "gpt-5.5", "gpt-6-astra", "openai/gpt-6-astra"} {
		t.Run(model, func(t *testing.T) {
			got := estimatePromptTokensForModel(body, model)

			assert.Equal(t, 8, got)
		})
	}
}

func TestEstimatePromptTokensForModel_UnknownModelUsesDefaultTokenizer(t *testing.T) {
	body := []byte(`{"messages":[{"role":"user","content":"hello"}]}`)

	got := estimatePromptTokensForModel(body, "claude-sonnet-4")

	assert.Equal(t, 8, got)
}

func TestEstimatePromptTokensForModel_ResponsesAPIUsesTokenizer(t *testing.T) {
	body := []byte(`{"model":"claude-sonnet-4","input":"hello world","instructions":"be brief"}`)

	got := estimatePromptTokensForModel(body, "")

	expected := countTextTokensForModel("claude-sonnet-4", "hello world") +
		countTextTokensForModel("claude-sonnet-4", "be brief")
	assert.Equal(t, expected, got)
}

func TestEstimatePromptTokens_RerankCountsQueryPerDocument(t *testing.T) {
	const (
		model  = "bge-reranker-v2-m3"
		query  = "What is the capital of France?"
		brazil = "The capital of Brazil is Brasilia."
		france = "The capital of France is Paris."
	)
	tokens := func(text string) int { return countTextTokensForModel(model, text) }
	pair := func(queryText, document string) int {
		return tokens(queryText) + tokens(document) + rerankTokensPerPair
	}
	estimate := func(queryAndDocuments string) int {
		return estimatePromptTokens([]byte(`{"model":"` + model + `",` + queryAndDocuments + `,"top_n":1}`))
	}
	queryField := `"query":"` + query + `"`

	two := estimate(queryField + `,"documents":["` + brazil + `","` + france + `"]`)
	assert.Equal(t, pair(query, brazil)+pair(query, france), two)

	t.Run("grows with the documents and with the query", func(t *testing.T) {
		assert.Equal(t, two+pair(query, france),
			estimate(queryField+`,"documents":["`+brazil+`","`+france+`","`+france+`"]`))
		assert.Equal(t, two+2*tokens(" Answer in one word."),
			estimate(`"query":"`+query+` Answer in one word.","documents":["`+brazil+`","`+france+`"]`))
	})

	t.Run("document and query shapes", func(t *testing.T) {
		assert.Equal(t, two,
			estimate(queryField+`,"documents":[{"text":"`+brazil+`"},{"text":"`+france+`"}]`))
		assert.Equal(t, two, estimate(`"query":{"content":[{"type":"text","text":"`+query+`"}]},`+
			`"documents":[{"content":[{"type":"text","text":"`+brazil+`"}]},`+
			`{"content":[{"type":"image_url","image_url":{"url":"https://example.com/paris.png"}},{"type":"text","text":"`+france+`"}]}]`))
		assert.Equal(t, pair(query, france), estimate(queryField+`,"documents":"`+france+`"`))
		assert.Equal(t, pair(query, france), estimate(queryField+`,"documents":{"content":[{"type":"text","text":"`+france+`"}]}`))
	})

	t.Run("a body without documents is not a rerank body", func(t *testing.T) {
		assert.Equal(t, 1, estimate(queryField))
		assert.Equal(t, 1, estimate(queryField+`,"documents":[]`))
	})

	t.Run("a chat body with documents is still counted as chat", func(t *testing.T) {
		chat := `"messages":[{"role":"user","content":"` + query + `"}]`
		assert.Equal(t, estimate(chat), estimate(chat+`,"documents":["`+brazil+`","`+france+`"]`))
	})
}

// The reservation made before the request (sampled) must stay close to the
// estimate billed for a reply without usage (tokenized in full). The sample
// holds the query once, so its other copies are sized by bytes; Cyrillic text is
// where bytes drift furthest from tokens.
func TestEstimatePromptTokensBySample_RerankStaysCloseToFullCount(t *testing.T) {
	const model = "bge-reranker-v2-m3"
	texts := map[string][2]string{
		"latin": {
			"What is the capital of France?",
			strings.Repeat("Paris is the capital and largest city of France. It stands on the river Seine. ", 4),
		},
		"cyrillic": {
			"Какой город является столицей Франции?",
			strings.Repeat("Париж — столица и крупнейший город Франции. Он стоит на реке Сене. ", 4),
		},
	}
	for name, text := range texts {
		for _, documents := range []int{1, 3, 2000} {
			raw, ok := decodeRequestBody([]byte(`{"model":"` + model + `","query":"` + text[0] + `","documents":[` +
				strings.TrimSuffix(strings.Repeat(`"`+text[1]+`",`, documents), ",") + `]}`))
			require.True(t, ok)

			exact := estimatePromptTokensFromRaw(raw, model)
			sampled := estimatePromptTokensBySample(raw, model)

			assert.InEpsilon(t, exact, sampled, 0.1, "%s, %d documents: full count %d, sampled %d", name, documents, exact, sampled)
		}
	}
}

func TestNormalizeOpenAIModelName_BedrockOpenAI(t *testing.T) {
	tests := map[string]string{
		"global.openai.gpt-6-luna":       "gpt-6-luna",
		"us.openai.gpt-5.6-sol":          "gpt-5.6-sol",
		"openai.gpt-oss-120b-1:0":        "gpt-oss-120b",
		"global.openai.gpt-oss-120b-1:0": "gpt-oss-120b",
		"openai/gpt-6-luna":              "gpt-6-luna",
		"azure/gpt-5.6-luna":             "gpt-5.6-luna",
		"openai:gpt-5":                   "gpt-5",
		"ANTHROPIC/CLAUDE-OPUS":          "claude-opus",
	}
	for model, want := range tests {
		t.Run(model, func(t *testing.T) {
			assert.Equal(t, want, normalizeOpenAIModelName(model))
		})
	}
}

func TestTokenizerForModel_PreservesFineTunedID(t *testing.T) {
	assert.Equal(t, "ft:gpt-3.5-turbo-0125:org-id", normalizeOpenAIModelName("ft:gpt-3.5-turbo-0125:org-id"))
	// The fine-tuned base model keeps Cl100kBase: its count matches that encoding
	// directly (a fallback to O200kBase gives a different count for this text).
	cl100k := countTextTokens(tokenizerForEncoding(tokenizer.Cl100kBase), fineTunedSample)
	for _, model := range []string{"ft:gpt-3.5-turbo-0125:org-id", "ft:gpt-4:org-id"} {
		t.Run(model, func(t *testing.T) {
			assert.Equal(t, cl100k, countTextTokensForModel(model, fineTunedSample))
		})
	}
}

const fineTunedSample = "hello world, this is a sample text for tokenizer selection"

func TestEstimatePromptTokensForModel_BedrockOpenAIFamiliesUseTokenizer(t *testing.T) {
	body := []byte(`{"messages":[{"role":"user","content":"hello"}]}`)
	for _, model := range []string{"global.openai.gpt-6-luna", "us.openai.gpt-5.6-sol"} {
		t.Run(model, func(t *testing.T) {
			assert.Equal(t, 8, estimatePromptTokensForModel(body, model))
		})
	}
}

func TestCountTextTokens_LongUnbrokenText(t *testing.T) {
	text := strings.Repeat("a", 280000)

	got := countTextTokensForModel("gpt-4o", text)

	assert.Greater(t, got, 0)
}

func TestCountTextTokens_LongBase64LikeText(t *testing.T) {
	text := strings.Repeat("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo", 8192)

	got := countTextTokensForModel("gpt-4o", text)

	assert.Greater(t, got, 0)
}

func TestCountTextTokens_OrdinaryLongTextMatchesDirectTokenizer(t *testing.T) {
	enc := tokenizerForModel("gpt-4o")
	text := strings.Repeat("ordinary text with spaces ", 4096)

	got := countTextTokens(enc, text)

	assert.Equal(t, countTextTokensDirect(enc, text), got)
}

func TestCountTextTokens_OnlyLongWordsUseEstimate(t *testing.T) {
	enc := tokenizerForModel("gpt-4o")
	prefix := "ordinary text before "
	longWord := strings.Repeat("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo", 256)
	suffix := " ordinary text after"

	got := countTextTokens(enc, prefix+longWord+suffix)

	expected := countTextTokensDirect(enc, prefix) +
		estimateLongWordTokens(enc, longWord) +
		countTextTokensDirect(enc, suffix)
	assert.Equal(t, expected, got)
}

func TestCountTextTokens_IsNotAdditiveAcrossSubstrings(t *testing.T) {
	model := "gpt-4o"

	full := countTextTokensForModel(model, "hello")
	parts := countTextTokensForModel(model, "he") + countTextTokensForModel(model, "llo")

	assert.NotEqual(t, full, parts)
}

func TestCompletionTokenAccumulator_GPTReasoningFamiliesUseTokenizer(t *testing.T) {
	for _, model := range []string{"gpt-5", "gpt-5-mini", "gpt-5.5", "gpt-6-astra", "openai/gpt-6-astra"} {
		t.Run(model, func(t *testing.T) {
			acc := newCompletionTokenAccumulator(model)
			acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n"))
			acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":" world"}}]}` + "\n\n"))

			assert.Equal(t, 2, acc.TokenCount())
		})
	}
}

func TestCompletionTokenAccumulator_CountsJoinedOpenAIText(t *testing.T) {
	acc := newCompletionTokenAccumulator("gpt-4")
	acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n"))
	acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":" world"}}]}` + "\n\n"))

	assert.Equal(t, 2, acc.TokenCount())
}

// Image descriptions injected by the vision fallback are not model output; text of
// a request without an injection is counted as is.
func TestCompletionTokenAccumulator_SkipsVisionMarkers(t *testing.T) {
	marker, err := json.Marshal(visionTestMarker)
	require.NoError(t, err)
	count := func(logCtx *RequestLogContext) int {
		acc := (&Proxy{tiktokenEnabled: true}).newCompletionTokenAccumulator("gpt-4", logCtx)
		acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":` + string(marker) + `}}]}` + "\n\n"))
		acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n"))
		acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":" world"}}]}` + "\n\n"))
		return acc.TokenCount()
	}

	assert.Equal(t, 2, count(&RequestLogContext{visionInject: &visionResponseInjection{}}))
	assert.Greater(t, count(&RequestLogContext{}), 2, "without an injection the text is model output")
	assert.Greater(t, count(nil), 2)
}

func TestCompletionTokenAccumulator_UnknownModelUsesDefaultTokenizer(t *testing.T) {
	acc := newCompletionTokenAccumulator("claude-sonnet-4")
	acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n"))
	acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":" world"}}]}` + "\n\n"))

	assert.Equal(t, 2, acc.TokenCount())
}

func TestExtractCompletionDeltaText_ResponsesAPI(t *testing.T) {
	chunk := []byte(`data: {"type":"response.output_text.delta","delta":"hello"}` + "\n\n" +
		`data: {"type":"response.output_text.delta","delta":" world"}` + "\n\n")

	assert.Equal(t, "hello world", extractCompletionDeltaText(chunk))
}

func TestExtractCompletionDeltaText_ResponsesReasoningAndTools(t *testing.T) {
	chunk := []byte(
		`data: {"type":"response.reasoning_text.delta","delta":"think"}` + "\n\n" +
			`data: {"type":"response.reasoning_summary_text.delta","delta":"sum"}` + "\n\n" +
			`data: {"type":"response.function_call_arguments.delta","delta":"fn"}` + "\n\n" +
			`data: {"type":"response.mcp_call_arguments.delta","delta":"mcp"}` + "\n\n" +
			`data: {"type":"response.custom_tool_call_input.delta","delta":"custom"}` + "\n\n" +
			`data: {"type":"response.code_interpreter_call_code.delta","delta":"code"}` + "\n\n")

	assert.Equal(t, "thinksumfnmcpcustomcode", extractCompletionDeltaText(chunk))
}

func TestExtractCompletionDeltaText_MessagesAPI(t *testing.T) {
	chunk := []byte(
		`event: content_block_delta` + "\n" +
			`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hello"}}` + "\n\n" +
			`event: content_block_delta` + "\n" +
			`data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"think"}}` + "\n\n" +
			`event: content_block_delta` + "\n" +
			`data: {"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\"city\":\"Moscow\"}"}}` + "\n\n")

	assert.Equal(t, `hellothink{"city":"Moscow"}`, extractCompletionDeltaText(chunk))
}

func TestExtractCompletionDeltaText_ChatCompletionsReasoning(t *testing.T) {
	chunk := []byte(
		`data: {"choices":[{"delta":{"reasoning_content":"think"}}]}` + "\n\n" +
			`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n")

	assert.Equal(t, "thinkhello", extractCompletionDeltaText(chunk))
}

// Some OpenAI-compatible providers stream reasoning under "reasoning" instead of
// "reasoning_content"; the raw payload reaches the estimator before responsecompat
// folds the two together, so both spellings have to count.
func TestExtractCompletionDeltaText_ChatCompletionsReasoningAlias(t *testing.T) {
	chunk := []byte(`data: {"choices":[{"delta":{"reasoning":"think"}}]}` + "\n\n")

	assert.Equal(t, "think", extractCompletionDeltaText(chunk))
}

// A provider that sends both spellings must not have the same text billed twice.
func TestExtractCompletionDeltaText_ChatCompletionsReasoningNotDoubleCounted(t *testing.T) {
	chunk := []byte(`data: {"choices":[{"delta":{"reasoning_content":"think","reasoning":"think"}}]}` + "\n\n")

	assert.Equal(t, "think", extractCompletionDeltaText(chunk))
}

// Reasoning must not cost the content text: decoded as a string, a non-string
// reasoning field would fail the whole unmarshal and drop the content with it.
func TestExtractCompletionDeltaText_ChatCompletionsReasoningNonString(t *testing.T) {
	chunk := []byte(`data: {"choices":[{"delta":{"content":"hello","reasoning_content":[{"text":"think"}]}}]}` + "\n\n")

	assert.Equal(t, "hellothink", extractCompletionDeltaText(chunk))
}

// An empty reasoning_content must not hide a populated reasoning field — the
// same rule the converters and responsecompat apply (converterutil.PickReasoningField).
func TestExtractCompletionDeltaText_ChatCompletionsEmptyReasoningContentFallsBack(t *testing.T) {
	chunk := []byte(`data: {"choices":[{"delta":{"reasoning_content":"","reasoning":"think"}}]}` + "\n\n")

	assert.Equal(t, "think", extractCompletionDeltaText(chunk))
}

func TestExtractCompletionDeltaText_IgnoresAudioBytes(t *testing.T) {
	chunk := []byte(`data: {"type":"response.output_audio.delta","delta":"QUJDREVGRw=="}` + "\n\n" +
		`data: {"type":"response.audio.delta","delta":"QUJDREVGRw=="}` + "\n\n")

	assert.Equal(t, "", extractCompletionDeltaText(chunk))
}

// --- Fix A: lazy prompt-token estimate + tiktoken_enabled toggle ---

func TestRequestLogContext_PromptTokensEstimate_MemoizedAfterFirstCall(t *testing.T) {
	calls := 0
	logCtx := &RequestLogContext{
		promptTokensEstimateFn: func() int {
			calls++
			return 42
		},
	}

	assert.Equal(t, 42, logCtx.promptTokensEstimate())
	assert.Equal(t, 42, logCtx.promptTokensEstimate())
	assert.Equal(t, 42, logCtx.promptTokensEstimate())
	assert.Equal(t, 1, calls, "estimator closure must run at most once, memoized afterward")
	assert.Nil(t, logCtx.promptTokensEstimateFn)
}

func TestRequestLogContext_PromptTokensEstimate_ZeroWhenUnarmed(t *testing.T) {
	logCtx := &RequestLogContext{}
	assert.Equal(t, 0, logCtx.promptTokensEstimate())

	var nilLogCtx *RequestLogContext
	assert.Equal(t, 0, nilLogCtx.promptTokensEstimate())
}

func TestProxy_SetPromptTokensEstimate_ComputesWhenTiktokenEnabled(t *testing.T) {
	body := []byte(`{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello world"}]}`)
	prx := NewTestProxyBuilder().Build() // tiktoken_enabled defaults to true

	logCtx := &RequestLogContext{}
	prx.setPromptTokensEstimate(logCtx, body, "gpt-4o-mini")

	assert.NotNil(t, logCtx.promptTokensEstimateFn)
	assert.Equal(t, estimatePromptTokensForModel(body, "gpt-4o-mini"), logCtx.promptTokensEstimate())
}

// On Mistral's OpenAI-compatible endpoint the history's thinking_blocks are
// sent as reasoning_content, which the count reads, so the estimate includes
// them there and only there: a /v1/messages turn and the same turn on
// /v1/chat/completions reserve alike.
func TestProxy_SetPromptTokensEstimate_CountsReasoningMistralIsSent(t *testing.T) {
	reasoning := strings.Repeat("seventeen times twenty three ", 20)
	withBlocks := []byte(`{"model":"mistral-large-4-0","messages":[{"role":"assistant","content":"391",` +
		`"thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]}]}`)
	asChat := []byte(`{"model":"mistral-large-4-0","messages":[{"role":"assistant","content":"391","reasoning_content":"` + reasoning + `"}]}`)
	prx := NewTestProxyBuilder().Build()

	for _, tc := range []struct {
		cred config.CredentialConfig
		want []byte
	}{
		{config.CredentialConfig{Type: config.ProviderTypeOpenAI, BaseURL: "https://api.mistral.ai/openai"}, asChat},
		{config.CredentialConfig{Type: config.ProviderTypeVLLM, BaseURL: "https://api.mistral.ai/openai"}, asChat},
		{config.CredentialConfig{Type: config.ProviderTypeOpenAI, BaseURL: "https://api.cometapi.com/v1"}, withBlocks},
		// A proxy credential forwards the body unconverted.
		{config.CredentialConfig{Type: config.ProviderTypeProxy, BaseURL: "https://api.mistral.ai/openai"}, withBlocks},
	} {
		logCtx := &RequestLogContext{Credential: &tc.cred}
		prx.setPromptTokensEstimate(logCtx, withBlocks, "mistral-large-4-0")
		assert.Equal(t, estimatePromptTokensForModel(tc.want, "mistral-large-4-0"), logCtx.promptTokensEstimate(), tc.cred)
	}
	assert.Greater(t, estimatePromptTokensForModel(asChat, "mistral-large-4-0"), estimatePromptTokensForModel(withBlocks, "mistral-large-4-0"))
}

func TestProxy_SetPromptTokensEstimate_NoOpWhenTiktokenDisabled(t *testing.T) {
	body := []byte(`{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hello world"}]}`)
	prx := NewTestProxyBuilder().WithTiktokenEnabled(false).Build()

	logCtx := &RequestLogContext{}
	prx.setPromptTokensEstimate(logCtx, body, "gpt-4o-mini")

	assert.Nil(t, logCtx.promptTokensEstimateFn, "no estimator should be armed when tiktoken_enabled=false")
	assert.Equal(t, 0, logCtx.promptTokensEstimate())
}

// With tiktoken_enabled=false the accumulator still collects the answer text --
// the spend log's output_chars is its length, and that is reported whatever the
// tokenizer setting -- but TokenCount stays 0: an estimate the deployment
// turned off must not be billed.
func TestProxy_NewCompletionTokenAccumulator_NoTokenCountWhenTiktokenDisabled(t *testing.T) {
	prx := NewTestProxyBuilder().WithTiktokenEnabled(false).Build()

	acc := prx.newCompletionTokenAccumulator("gpt-4o-mini", nil)
	require.NotNil(t, acc)

	acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n"))
	assert.Equal(t, 0, acc.TokenCount(), "no tokenizer when tiktoken is off")
	assert.Equal(t, 5, acc.OutputChars(), "the answer's length is still counted")
}

func TestProxy_NewCompletionTokenAccumulator_ActiveWhenTiktokenEnabled(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	acc := prx.newCompletionTokenAccumulator("gpt-4o-mini", nil)
	require.NotNil(t, acc)
	acc.AddChunk([]byte(`data: {"choices":[{"delta":{"content":"hello"}}]}` + "\n\n"))
	assert.Greater(t, acc.TokenCount(), 0)
}

// TestFinalizeStreamingLog_EstimatorNeverInvokedWhenProviderSendsUsage confirms the
// call-count claim behind fix A: once a provider genuinely reports usage
// (providerUsage=true), the armed local-tokenizer fallback closure must never run at
// all, not merely have its result discarded.
func TestFinalizeStreamingLog_EstimatorNeverInvokedWhenProviderSendsUsage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	calls := 0
	logCtx := &RequestLogContext{
		Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil),
		promptTokensEstimateFn: func() int {
			calls++
			return 999
		},
		TokenUsage: &converter.TokenUsage{},
	}
	lastChunk := []byte(`data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":10,"total_tokens":60}}`)

	prx.finalizeStreamingLog(logCtx, 0, lastChunk, "openai", http.StatusOK, false, false)

	assert.Equal(t, 0, calls, "estimator closure must never be invoked when the provider sent real usage")
	assert.Equal(t, 50, logCtx.TokenUsage.PromptTokens)
	assert.Equal(t, "provider", logCtx.UsageSource)
}

// TestFinalizeStreamingLog_EstimatorInvokedOnceWhenProviderOmitsUsage is the
// complementary case: the estimator must still run exactly once — not zero times,
// not on every access — when the provider never sends usage.
func TestFinalizeStreamingLog_EstimatorInvokedOnceWhenProviderOmitsUsage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	calls := 0
	logCtx := &RequestLogContext{
		Request: httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil),
		promptTokensEstimateFn: func() int {
			calls++
			return 77
		},
		TokenUsage: &converter.TokenUsage{},
	}

	prx.finalizeStreamingLog(logCtx, 5, nil, "openai", http.StatusOK, false, false)

	assert.Equal(t, 1, calls)
	assert.Equal(t, 77, logCtx.TokenUsage.PromptTokens)
	assert.Equal(t, "estimated", logCtx.UsageSource)
}
