package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A Qodo-flagged Confirmed finding (#544): the generic usage extractor
// recognized DeepSeek's native server-tool counters (server_tool_use.
// tool_search/tool_fetch/tool_image_search) by shape alone, with no check
// that the response actually came from a DeepSeek-native-capable credential
// and model. Any other provider's response carrying similarly-named fields
// could have a real, paid web_search_requests count silently zeroed to 0.
//
// This feeds the identical DeepSeek-shaped chunk - a real web_search_requests
// count alongside the native tool_search counter - through two extractors
// that differ only in trustDeepSeekNativeUsage (set via deepSeekNativeCapableFor
// at the one real call site, internal/proxy/stream.go's handleStreamingWithTokens):
// the untrusted one must bill the real count, the trusted one may zero it.
func TestOpenAIStreamUsageExtractor_DeepSeekNativeUsageRequiresTrustedRoute(t *testing.T) {
	chunk := []byte("data: " + `{"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"web_search_requests":3,"server_tool_use":{"tool_search":2}}}` + "\n\n")

	t.Run("untrusted route: the real paid count is billed, not zeroed", func(t *testing.T) {
		extractor := &openAIStreamUsageExtractor{}
		info := extractor.ExtractUsage(chunk)
		require.NotNil(t, info)
		assert.Equal(t, 3, info.WebSearchRequests, "a different provider's response must never have its real search count zeroed")
		assert.False(t, info.DeepSeekToolUsageReported)
		// A Qodo-flagged High finding on PR #553: the raw DeepSeek-shaped
		// counters used to pass through even on an untrusted route, and
		// finalizeStreamingLogParsed zeroed WebSearchRequests whenever ANY of
		// them was positive - regardless of DeepSeekToolUsageReported. A raw
		// counter reaching 0 here is what closes that gap: it must not be
		// relied on to "look native" for finalization or spend metadata.
		assert.Zero(t, info.DeepSeekSearchCalls, "untrusted: the raw native-tool counter must not pass through either")
	})

	t.Run("trusted DeepSeek-native route: the free native tool absorbs the search, billed count is zero", func(t *testing.T) {
		extractor := &openAIStreamUsageExtractor{trustDeepSeekNativeUsage: true}
		info := extractor.ExtractUsage(chunk)
		require.NotNil(t, info)
		assert.Equal(t, 0, info.WebSearchRequests)
		assert.True(t, info.DeepSeekToolUsageReported)
		assert.Equal(t, 2, info.DeepSeekSearchCalls)
	})
}

// A Qodo-flagged High finding on PR #553's own fix: the trustDeepSeekNativeUsage
// gate only changed the stream extractor's own ExtractUsage result - the
// billing path merged a SEPARATE converter-level decode of the same chunk
// (converter.ExtractTokenUsageWithOptions, via extractTokenUsageFromPayloads)
// that independently recognized the DeepSeek-native shape and zeroed
// WebSearchRequests, bypassing the gate entirely. This is the end-to-end
// regression test Qodo's own recommended fix asked for: a complete stream
// from a credential that is not DeepSeek-native-capable at all (no
// deepseek_tools, not a DeepSeek flash model), whose response nonetheless
// carries a DeepSeek-native-shaped usage object (server_tool_use.tool_search)
// alongside a real, paid web_search_requests count - the kind of payload a
// misbehaving or merely similarly-shaped upstream could send. The final
// logged TokenUsage.WebSearchRequests must be the real paid count, never
// zeroed by the native-tool shape alone.
func TestDeepSeekShapedUsageOnNonDeepSeekCredentialBillsSearchAsPaid(t *testing.T) {
	streamBody := "data: " + `{"id":"chatcmpl-x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"answer"}}]}` + "\n\n" +
		"data: " + `{"id":"chatcmpl-x","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"web_search_requests":3,"server_tool_use":{"tool_search":2}}}` + "\n\n" +
		"data: [DONE]\n\n"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(streamBody))
	}))
	defer server.Close()

	// Deliberately NOT DeepSeek-native-capable: no deepseek_tools opt-in, and
	// not a DeepSeek flash model - deepSeekNativeCapableFor must be false.
	cred := config.CredentialConfig{
		Name: "other-provider", Type: config.ProviderTypeOpenAI, BaseURL: server.URL,
		APIKey: "k", RPM: 100, TPM: 100000,
	}
	prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
		Name: "gpt-5.2", Model: "gpt-5.2", Credential: cred.Name,
	}})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})
	prx.priceRegistry = models.NewModelPriceRegistry()
	prx.priceRegistry.Update(map[string]*models.ModelPrice{"gpt-5.2": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6}})

	body := `{"model":"gpt-5.2","messages":[{"role":"user","content":"hi"}],"stream":true}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	require.Len(t, dbStub.loggedEntries, 1)
	searchCalls, webSearches := deepSeekNativeCountsFromMetadata(t, dbStub.loggedEntries[0].Metadata)
	assert.Equal(t, 3, webSearches, "an untrusted route's real paid search count must reach the spend log, not be zeroed by the native-tool shape")
	assert.Zero(t, searchCalls, "an untrusted route must not report the raw native-tool counter either")
}

// deepSeekNativeFake is a fake DeepSeek that answers a request declaring its
// native server tools with a real-shaped Chat response carrying
// server_tool_calls, annotations and usage.server_tool_use.
type deepSeekNativeFake struct {
	mu           sync.Mutex
	requests     []map[string]any
	baseURL      string
	stream       bool
	responseBody []byte
	streamBody   string
}

func (f *deepSeekNativeFake) handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(body, &parsed)
		f.mu.Lock()
		f.requests = append(f.requests, parsed)
		streaming := f.stream
		respBody := f.responseBody
		streamBody := f.streamBody
		f.mu.Unlock()
		if streaming {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte(streamBody))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(respBody)
	})
}

func (f *deepSeekNativeFake) lastRequest() map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.requests) == 0 {
		return nil
	}
	return f.requests[len(f.requests)-1]
}

func deepSeekNativeTestProxy(t *testing.T, fake *deepSeekNativeFake, cred config.CredentialConfig) (*Proxy, *stubLiteLLMManager) {
	t.Helper()
	if cred.Name == "" {
		cred.Name = "deepseek"
	}
	if cred.Type == "" {
		cred.Type = config.ProviderTypeOpenAI
	}
	cred.BaseURL = fake.baseURL
	cred.APIKey = "ds-key"
	cred.RPM = 100
	cred.TPM = 100000
	prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	noPassthrough := false
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
		Name:                 "deepseek-flash-1214",
		Model:                "deepseek-flash",
		Credential:           cred.Name,
		PassthroughResponses: &noPassthrough,
	}})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{{
		Name: cred.Name, Type: cred.Type, APIKey: "ds-key",
	}})
	prx.priceRegistry = models.NewModelPriceRegistry()
	prx.priceRegistry.Update(map[string]*models.ModelPrice{"deepseek-flash": {
		InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6,
		SearchContextCostPerQuery: map[string]float64{"search_context_size_high": 0.000975},
		WebSearchBillingUnit:      "per_query",
	}})
	return prx, dbStub
}

func TestDeepSeekNativeChatRequestReachesProviderAndBillsTokensOnly(t *testing.T) {
	responseBody, err := os.ReadFile("testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)
	fake := &deepSeekNativeFake{responseBody: responseBody}
	server := httptest.NewServer(fake.handler())
	defer server.Close()
	fake.baseURL = server.URL

	prx, dbStub := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{DeepSeekTools: true})
	body := `{
		"model":"deepseek-flash-1214",
		"messages":[{"role":"user","content":"What is the population of Iceland?"}],
		"tools":[{"type":"deepseek_web_search"},{"type":"deepseek_read_url"}],
		"reasoning_effort":"none"
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	sent := fake.lastRequest()
	require.NotNil(t, sent)
	tools, _ := sent["tools"].([]any)
	require.Len(t, tools, 2)
	assert.Equal(t, "deepseek_web_search", tools[0].(map[string]any)["type"])
	assert.Equal(t, "deepseek_read_url", tools[1].(map[string]any)["type"])

	var response struct {
		Choices []struct {
			Message struct {
				Content         string           `json:"content"`
				ServerToolCalls []map[string]any `json:"server_tool_calls"`
				Annotations     []map[string]any `json:"annotations"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &response))
	require.Len(t, response.Choices, 1)
	assert.NotEmpty(t, response.Choices[0].Message.ServerToolCalls)
	assert.NotEmpty(t, response.Choices[0].Message.Annotations)

	require.Len(t, dbStub.loggedEntries, 1)
	entry := dbStub.loggedEntries[0]
	searchCalls, webSearches := deepSeekNativeCountsFromMetadata(t, entry.Metadata)
	assert.Equal(t, 2, searchCalls)
	assert.Zero(t, webSearches, "native tool calls are free, url_citation must not bill a paid web search")
}

func deepSeekNativeCountsFromMetadata(t *testing.T, metadata string) (searchCalls, webSearches int) {
	t.Helper()
	var envelope struct {
		UsageObject struct {
			ServerToolUse struct {
				WebSearchRequests int             `json:"web_search_requests"`
				DeepSeekSearch    json.RawMessage `json:"deepseek_search_calls"`
			} `json:"server_tool_use"`
		} `json:"usage_object"`
	}
	if err := json.Unmarshal([]byte(metadata), &envelope); err != nil {
		t.Fatalf("decoding spend metadata: %v", err)
	}
	webSearches = envelope.UsageObject.ServerToolUse.WebSearchRequests
	if len(envelope.UsageObject.ServerToolUse.DeepSeekSearch) > 0 {
		_ = json.Unmarshal(envelope.UsageObject.ServerToolUse.DeepSeekSearch, &searchCalls)
	}
	return searchCalls, webSearches
}

func TestDeepSeekNativeToolsDroppedOnNonDeepSeekCredential(t *testing.T) {
	responseBody, err := os.ReadFile("testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)
	fake := &deepSeekNativeFake{responseBody: responseBody}
	server := httptest.NewServer(fake.handler())
	defer server.Close()
	fake.baseURL = server.URL

	// A DeepSeek model served by another provider without deepseek_tools:
	// the native tools are not available there and must stay dropped.
	prx, _ := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{Name: "alibaba", DeepSeekTools: false})
	body := `{
		"model":"deepseek-flash-1214",
		"messages":[{"role":"user","content":"hi"}],
		"tools":[{"type":"deepseek_web_search"},{"type":"function","function":{"name":"f"}}],
		"tool_choice":{"type":"deepseek_web_search"}
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	sent := fake.lastRequest()
	tools, _ := sent["tools"].([]any)
	require.Len(t, tools, 1)
	assert.Equal(t, "function", tools[0].(map[string]any)["type"])
	_, hasChoice := sent["tool_choice"]
	assert.False(t, hasChoice)
}

func TestDeepSeekNativeResponsesRequestConvertsToChatWithNativeTools(t *testing.T) {
	responseBody, err := os.ReadFile("testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)
	fake := &deepSeekNativeFake{responseBody: responseBody}
	server := httptest.NewServer(fake.handler())
	defer server.Close()
	fake.baseURL = server.URL

	prx, dbStub := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{DeepSeekTools: true})
	body := `{
		"model":"deepseek-flash-1214",
		"input":"What is the population of Iceland?",
		"tools":[{"type":"deepseek_web_search"},{"type":"deepseek_read_url"},{"type":"web_search"}],
		"reasoning":{"effort":"none"}
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	sent := fake.lastRequest()
	require.NotNil(t, sent)
	tools, _ := sent["tools"].([]any)
	require.Len(t, tools, 2)
	assert.Equal(t, "deepseek_web_search", tools[0].(map[string]any)["type"])
	assert.Equal(t, "deepseek_read_url", tools[1].(map[string]any)["type"])
	assert.Equal(t, "none", sent["reasoning_effort"], "reasoning effort none must reach DeepSeek")

	var response struct {
		Output []struct {
			Type    string `json:"type"`
			Kind    string `json:"kind"`
			Content []struct {
				Annotations []struct {
					URL string `json:"url"`
				} `json:"annotations"`
			} `json:"content"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &response))
	require.Len(t, response.Output, 2)
	assert.Equal(t, "web_search_call", response.Output[0].Type)
	assert.Equal(t, "search", response.Output[0].Kind)
	assert.Equal(t, "message", response.Output[1].Type)
	require.Len(t, response.Output[1].Content, 1)
	require.Len(t, response.Output[1].Content[0].Annotations, 1)
	assert.Equal(t, "https://example.com/iceland", response.Output[1].Content[0].Annotations[0].URL)

	require.Len(t, dbStub.loggedEntries, 1)
	searchCalls, webSearches := deepSeekNativeCountsFromMetadata(t, dbStub.loggedEntries[0].Metadata)
	assert.Equal(t, 2, searchCalls)
	assert.Zero(t, webSearches)
}

func TestDeepSeekNativeStreamChatPassesToolEventsThrough(t *testing.T) {
	responseBody, err := os.ReadFile("testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)
	fake := &deepSeekNativeFake{responseBody: responseBody}
	server := httptest.NewServer(fake.handler())
	defer server.Close()
	fake.baseURL = server.URL

	prx, _ := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{DeepSeekTools: true})
	body := `{"model":"deepseek-flash-1214","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"deepseek_web_search"}],"stream":true}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	assert.Contains(t, rec.Body.String(), "srvtoolu_s_00_test")
	assert.Contains(t, rec.Body.String(), "url_citation")
}

func TestDeepSeekNativeForcedStreamKeepsServerToolCalls(t *testing.T) {
	streamBody := "data: " + `{"id":"chatcmpl-ds-1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"role":"assistant","content":"Iceland has about 394,000 people."}}]}` + "\n\n" +
		"data: " + `{"id":"chatcmpl-ds-1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"server_tool_calls":[{"index":0,"reasoning_content":"","calls":[{"index":0,"id":"srvtoolu_s_00_test","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["Iceland population"]},"status":"completed","sources":[{"type":"url","url":"https://example.com/iceland","title":"Iceland"}]}]}],"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/iceland","title":"Iceland","start_index":0,"end_index":10}}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":1905,"completion_tokens":72,"total_tokens":1977,"server_tool_use":{"tool_search":2}}}` + "\n\n" +
		"data: [DONE]\n\n"
	fake := &deepSeekNativeFake{stream: true, streamBody: streamBody}
	server := httptest.NewServer(fake.handler())
	defer server.Close()
	fake.baseURL = server.URL

	creds := config.CredentialConfig{Name: "deepseek", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "ds-key", RPM: 100, TPM: 100000, DeepSeekTools: true}
	prx := NewTestProxyBuilder().WithCredentials(creds).WithMasterKey("master-key").WithForceStreamForTTFT(true).Build()
	dbStub := &stubLiteLLMManager{}
	prx.LiteLLMDB = dbStub
	noPassthrough := false
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
		Name: "deepseek-flash-1214", Model: "deepseek-flash", Credential: "deepseek", PassthroughResponses: &noPassthrough,
	}})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{{Name: "deepseek", Type: config.ProviderTypeOpenAI, APIKey: "ds-key"}})
	prx.priceRegistry = models.NewModelPriceRegistry()
	prx.priceRegistry.Update(map[string]*models.ModelPrice{"deepseek-flash": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6}})

	body := `{"model":"deepseek-flash-1214","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"deepseek_web_search"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Contains(t, rec.Body.String(), "server_tool_calls")
	assert.Contains(t, rec.Body.String(), "srvtoolu_s_00_test")
	assert.Contains(t, rec.Body.String(), "url_citation")
	require.Len(t, dbStub.loggedEntries, 1)
	searchCalls, webSearches := deepSeekNativeCountsFromMetadata(t, dbStub.loggedEntries[0].Metadata)
	assert.Equal(t, 2, searchCalls)
	assert.Zero(t, webSearches)
}

func TestDeepSeekNativeResponsesStreamingEmitsItemsAndAnnotations(t *testing.T) {
	streamBody := "data: " + `{"id":"chatcmpl-ds-1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"role":"assistant","content":"Iceland has about 394,000 people."}}]}` + "\n\n" +
		"data: " + `{"id":"chatcmpl-ds-1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"server_tool_calls":[{"index":0,"reasoning_content":"","calls":[{"index":0,"id":"srvtoolu_s_00_test","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["Iceland population"]},"status":"completed","sources":[{"type":"url","url":"https://example.com/iceland","title":"Iceland"}]}]}],"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/iceland","title":"Iceland","start_index":0,"end_index":10}}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":1905,"completion_tokens":72,"total_tokens":1977,"server_tool_use":{"tool_search":2}}}` + "\n\n" +
		"data: [DONE]\n\n"
	fake := &deepSeekNativeFake{stream: true, streamBody: streamBody}
	server := httptest.NewServer(fake.handler())
	defer server.Close()
	fake.baseURL = server.URL

	prx, dbStub := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{DeepSeekTools: true})
	body := `{"model":"deepseek-flash-1214","input":"hi","tools":[{"type":"deepseek_web_search"}],"stream":true}`
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	out := rec.Body.String()
	assert.Contains(t, out, "response.web_search_call.completed")
	assert.Contains(t, out, "response.output_text.annotation.added")
	assert.Contains(t, out, `"type":"web_search_call"`)
	assert.Contains(t, out, `"url":"https://example.com/iceland"`)
	assert.Contains(t, out, `"tool_search":2`)
	require.Len(t, dbStub.loggedEntries, 1)
	searchCalls, webSearches := deepSeekNativeCountsFromMetadata(t, dbStub.loggedEntries[0].Metadata)
	assert.Equal(t, 2, searchCalls)
	assert.Zero(t, webSearches)
}

func TestDeepSeekNativeToolsDroppedOnNonFlashDeepSeekModel(t *testing.T) {
	responseBody, err := os.ReadFile("testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)
	fake := &deepSeekNativeFake{responseBody: responseBody}
	server := httptest.NewServer(fake.handler())
	defer server.Close()
	fake.baseURL = server.URL

	prx, _ := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{DeepSeekTools: true})
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
		Name: "deepseek-chat", Model: "deepseek-chat", Credential: "deepseek",
	}})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{{Name: "deepseek", Type: config.ProviderTypeOpenAI, APIKey: "ds-key"}})
	prx.priceRegistry.Update(map[string]*models.ModelPrice{"deepseek-chat": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6}})
	body := `{
		"model":"deepseek-chat",
		"messages":[{"role":"user","content":"hi"}],
		"tools":[{"type":"deepseek_web_search"},{"type":"function","function":{"name":"f"}}],
		"tool_choice":{"type":"deepseek_web_search"}
	}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	prx.ProxyRequest(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	sent := fake.lastRequest()
	require.NotNil(t, sent)
	tools, _ := sent["tools"].([]any)
	require.Len(t, tools, 1)
	assert.Equal(t, "function", tools[0].(map[string]any)["type"])
	_, hasChoice := sent["tool_choice"]
	assert.False(t, hasChoice)
}

func TestDeepSeekNativeGateUsesResolvedModelNotPublicAlias(t *testing.T) {
	responseBody, err := os.ReadFile("testdata/deepseek_native/chat_search.json")
	require.NoError(t, err)

	t.Run("non-flash alias mapped to flash keeps native tools", func(t *testing.T) {
		fake := &deepSeekNativeFake{responseBody: responseBody}
		server := httptest.NewServer(fake.handler())
		defer server.Close()
		fake.baseURL = server.URL
		prx, _ := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{DeepSeekTools: true})
		prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
			Name: "vendor-deepseek", Model: "deepseek-flash", Credential: "deepseek",
		}})
		prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{{Name: "deepseek", Type: config.ProviderTypeOpenAI, APIKey: "ds-key"}})
		prx.priceRegistry.Update(map[string]*models.ModelPrice{"deepseek-flash": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6}})
		body := `{"model":"vendor-deepseek","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"deepseek_web_search"},{"type":"function","function":{"name":"f"}}]}`
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer master-key")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		prx.ProxyRequest(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		sent := fake.lastRequest()
		require.NotNil(t, sent)
		tools, _ := sent["tools"].([]any)
		require.Len(t, tools, 2)
		assert.Equal(t, "deepseek_web_search", tools[0].(map[string]any)["type"])
		assert.Equal(t, "deepseek-flash", sent["model"])
	})

	t.Run("flash alias mapped to chat drops native tools", func(t *testing.T) {
		fake := &deepSeekNativeFake{responseBody: responseBody}
		server := httptest.NewServer(fake.handler())
		defer server.Close()
		fake.baseURL = server.URL
		prx, _ := deepSeekNativeTestProxy(t, fake, config.CredentialConfig{DeepSeekTools: true})
		prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{{
			Name: "deepseek-flash", Model: "deepseek-chat", Credential: "deepseek",
		}})
		prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{{Name: "deepseek", Type: config.ProviderTypeOpenAI, APIKey: "ds-key"}})
		prx.priceRegistry.Update(map[string]*models.ModelPrice{"deepseek-chat": {InputCostPerToken: 1e-6, OutputCostPerToken: 2e-6}})
		body := `{"model":"deepseek-flash","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"deepseek_web_search"},{"type":"function","function":{"name":"f"}}]}`
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer master-key")
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		prx.ProxyRequest(rec, req)
		require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
		sent := fake.lastRequest()
		require.NotNil(t, sent)
		tools, _ := sent["tools"].([]any)
		require.Len(t, tools, 1)
		assert.Equal(t, "function", tools[0].(map[string]any)["type"])
	})
}
