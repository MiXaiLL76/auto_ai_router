package converter

import (
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestExtractTokenUsage_DeepSeekNativeTools(t *testing.T) {
	body, err := os.ReadFile("../proxy/testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)
	usage := ExtractTokenUsageWithOptions(body, TokenUsageExtractionOptions{TrustDeepSeekNativeUsage: true})
	require.NotNil(t, usage)
	assert.Equal(t, 1905, usage.PromptTokens)
	assert.Equal(t, 72, usage.CompletionTokens)
	assert.Equal(t, 2, usage.DeepSeekSearchCalls)
	assert.Equal(t, 0, usage.DeepSeekFetchCalls)
	assert.Equal(t, 0, usage.DeepSeekImageSearchCalls)
	assert.True(t, usage.DeepSeekToolUsageReported)
	assert.Zero(t, usage.WebSearchRequests, "native tools are free: url_citation must not count as a paid web search")
}

func TestExtractTokenUsage_DeepSeekNativeTools_UntrustedRouteStillChargesCitation(t *testing.T) {
	// The same DeepSeek-native-shaped response, but without a credential
	// confirmed DeepSeek-native-capable (TrustDeepSeekNativeUsage unset): a
	// Qodo-flagged Confirmed finding was that any upstream/proxy response
	// merely shaped like DeepSeek's native tool usage could free-ride on a
	// route that never ran those tools, zeroing out a real paid search.
	// Untrusted, the citation must fall back to the ordinary paid count.
	body, err := os.ReadFile("../proxy/testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)
	usage := ExtractTokenUsage(body)
	require.NotNil(t, usage)
	assert.Zero(t, usage.DeepSeekSearchCalls, "untrusted: native tool counters must not be reported either")
	assert.False(t, usage.DeepSeekToolUsageReported)
	assert.NotZero(t, usage.WebSearchRequests, "untrusted: citation must count as an ordinary paid web search")
}

func TestExtractTokenUsage_DeepSeekReadURL(t *testing.T) {
	body, err := os.ReadFile("../proxy/testdata/deepseek_native/chat_read_url.json")
	require.NoError(t, err)
	usage := ExtractTokenUsageWithOptions(body, TokenUsageExtractionOptions{TrustDeepSeekNativeUsage: true})
	require.NotNil(t, usage)
	assert.Equal(t, 1, usage.DeepSeekFetchCalls)
	assert.Equal(t, 0, usage.DeepSeekSearchCalls)
	assert.Zero(t, usage.WebSearchRequests)
}

func TestExtractTokenUsage_DeepSeekResponsesNative(t *testing.T) {
	body, err := os.ReadFile("../proxy/testdata/deepseek_native/responses_search_completed.json")
	require.NoError(t, err)
	usage := ExtractTokenUsageWithOptions(body, TokenUsageExtractionOptions{TrustDeepSeekNativeUsage: true})
	require.NotNil(t, usage)
	assert.Equal(t, 1905, usage.PromptTokens)
	assert.Equal(t, 2, usage.DeepSeekSearchCalls)
	assert.True(t, usage.DeepSeekToolUsageReported)
	assert.Zero(t, usage.WebSearchRequests)
}

func TestExtractTokenUsage_NativeToolsWithoutCountersNoCitationCharge(t *testing.T) {
	// A response with server_tool_calls but no server_tool_use counters
	// still must not turn its citations into a paid search, on a route
	// confirmed DeepSeek-native-capable.
	body := []byte(`{"id":"x","object":"chat.completion","model":"deepseek-flash","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"answer","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com"}}],"server_tool_calls":[{"index":0,"calls":[{"index":0,"id":"s1","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["q"]}}]}]}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	usage := ExtractTokenUsageWithOptions(body, TokenUsageExtractionOptions{TrustDeepSeekNativeUsage: true})
	require.NotNil(t, usage)
	assert.Zero(t, usage.WebSearchRequests)
}

func TestExtractTokenUsage_NativeToolsWithoutCountersUntrustedStillCharges(t *testing.T) {
	// Same shape as above, but untrusted (no confirmed DeepSeek-native-capable
	// credential): the citation must count as an ordinary paid search rather
	// than free-riding on the native-tool shape alone.
	body := []byte(`{"id":"x","object":"chat.completion","model":"deepseek-flash","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"answer","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com"}}],"server_tool_calls":[{"index":0,"calls":[{"index":0,"id":"s1","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["q"]}}]}]}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	usage := ExtractTokenUsage(body)
	require.NotNil(t, usage)
	assert.NotZero(t, usage.WebSearchRequests)
}

func TestExtractTokenUsage_OtherProviderCitationStillCounts(t *testing.T) {
	body := []byte(`{"id":"x","object":"chat.completion","model":"gpt-5.2","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"answer","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com"}}]}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`)
	usage := ExtractTokenUsage(body)
	require.NotNil(t, usage)
	assert.Equal(t, 1, usage.WebSearchRequests, "url_citation of a non-DeepSeek response keeps the previous fallback")
}

func TestSupportsReasoningEffortNone_DeepSeek(t *testing.T) {
	assert.True(t, supportsDeepSeekPath())
}
