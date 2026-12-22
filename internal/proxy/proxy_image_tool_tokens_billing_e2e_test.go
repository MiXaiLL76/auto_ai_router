package proxy

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	pricing "github.com/mixaill76/auto_ai_router/internal/models"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// OpenAI's Responses API reports what its built-in image_generation tool
// consumed outside usage, in tool_usage.image_gen. Every transport that brings
// such a response to the client must bill it once, at the image row's token
// rates, next to the main model's own usage.
func TestProxyRequest_ImageGenerationToolTokensBilling(t *testing.T) {
	const (
		imageGen  = `"image_gen":{"input_tokens":33,"input_tokens_details":{"image_tokens":0,"text_tokens":33},"output_tokens":824,"output_tokens_details":{"image_tokens":824,"text_tokens":0}}`
		webSearch = `"web_search":{"num_requests":2}`
		modelCost = 10*1 + 4*2
		toolCost  = 33*5 + 824*30 // image-model token rates
		searchFee = 7
	)
	responseObject := func(usage, toolUsage string) string {
		return `{"id":"resp_1","object":"response","created_at":1700000000,"model":"gpt-5","status":"completed",` +
			`"output":[{"type":"image_generation_call","id":"ig_1","status":"completed","result":"aGk="},` +
			`{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"done","annotations":[]}]}],` +
			`"usage":` + usage + `,"tool_usage":{` + toolUsage + `}}`
	}
	const mainUsage = `{"input_tokens":10,"output_tokens":4,"total_tokens":14}`

	type testCase struct {
		name          string
		path          string
		request       string
		responsesOnly bool
		forceStream   bool
		toolModelRef  string // the main row's image_generation_tool_model
		usage         string
		toolUsage     string
		repeatEvent   bool // the terminal event is sent again, reporting zero tokens
		splitEvent    bool // the terminal event is larger than a read and split across writes
		wantPrompt    int
		wantToolCost  float64
		wantSearch    int
	}
	nativeTools := `"tools":[{"type":"image_generation"}]`
	tests := []testCase{
		{name: "native json", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw",` + nativeTools + `}`},
		{name: "native stream, repeated terminal event", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw","stream":true,` + nativeTools + `}`, repeatEvent: true, wantToolCost: -1},
		{name: "native stream without usage", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw","stream":true,` + nativeTools + `}`, usage: "null", wantPrompt: -1},
		{name: "native forced stream, split terminal event", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw",` + nativeTools + `}`, forceStream: true, splitEvent: true},
		// A reference priced only per image bills the image on the paths that
		// read only the tool's report too.
		{name: "native forced stream, split event, per-image row", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw",` + nativeTools + `}`, forceStream: true, splitEvent: true, toolModelRef: "image-per-image", wantToolCost: 1000},
		{name: "native stream without usage, per-image row", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw","stream":true,` + nativeTools + `}`, usage: "null", toolModelRef: "image-per-image", wantPrompt: -1, wantToolCost: 1000},
		{name: "responses_only json", path: "/v1/chat/completions", request: `{"model":"gpt-5","messages":[{"role":"user","content":"draw"}],` + nativeTools + `}`, responsesOnly: true},
		{name: "responses_only stream", path: "/v1/chat/completions", request: `{"model":"gpt-5","stream":true,"messages":[{"role":"user","content":"draw"}],` + nativeTools + `}`, responsesOnly: true},
		{name: "responses_only forced stream", path: "/v1/chat/completions", request: `{"model":"gpt-5","messages":[{"role":"user","content":"draw"}],` + nativeTools + `}`, responsesOnly: true, forceStream: true},
		{name: "responses_only web search and image", path: "/v1/chat/completions", request: `{"model":"gpt-5","messages":[{"role":"user","content":"draw"}],"tools":[{"type":"image_generation"},{"type":"web_search"}]}`, responsesOnly: true, toolUsage: imageGen + "," + webSearch, wantSearch: 2},
		{name: "responses_only web search only", path: "/v1/chat/completions", request: `{"model":"gpt-5","messages":[{"role":"user","content":"find"}],"tools":[{"type":"web_search"}]}`, responsesOnly: true, toolUsage: webSearch, wantSearch: 2, wantToolCost: -1},
		// The tariff is the configured reference, not the client's choice.
		{name: "requested tool model", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw","tools":[{"type":"image_generation","model":"image-mini"}]}`},
		{name: "no tool reference", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw",` + nativeTools + `}`, toolModelRef: "-", wantToolCost: -1},
		// Without image_gen, the paths that now read only that report bill a
		// completed image_generation_call no differently than before.
		{name: "native stream without usage or report", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw","stream":true,` + nativeTools + `}`, usage: "null", toolUsage: "-", wantPrompt: -1, wantToolCost: -1},
		{name: "native forced stream, split event without report", path: "/v1/responses", request: `{"model":"gpt-5","input":"draw",` + nativeTools + `}`, forceStream: true, splitEvent: true, toolUsage: "-", wantToolCost: -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			usage := tt.usage
			if usage == "" {
				usage = mainUsage
			}
			toolUsage := tt.toolUsage
			switch toolUsage {
			case "":
				toolUsage = imageGen
			case "-":
				toolUsage = ""
			}
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				require.Equal(t, "/v1/responses", r.URL.Path)
				var req struct {
					Stream bool `json:"stream"`
				}
				require.NoError(t, json.NewDecoder(r.Body).Decode(&req))
				object := responseObject(usage, toolUsage)
				if tt.splitEvent {
					// Larger than the forced stream's 32 KB read, so no read holds it whole.
					object = strings.Replace(object, `"result":"aGk="`, `"result":"`+strings.Repeat("aGk=", 20000)+`"`, 1)
				}
				if !req.Stream {
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(object))
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				flusher := w.(http.Flusher)
				write := func(s string) {
					_, _ = w.Write([]byte(s))
					flusher.Flush()
				}
				write("data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"in_progress\"}}\n\n")
				terminal := "data: {\"type\":\"response.completed\",\"response\":" + object + "}\n\n"
				if tt.splitEvent {
					half := len(terminal) / 2
					write(terminal[:half])
					time.Sleep(20 * time.Millisecond)
					write(terminal[half:])
				} else {
					write(terminal)
				}
				if tt.repeatEvent {
					zero := `"image_gen":{"input_tokens":0,"output_tokens":0}`
					write("data: {\"type\":\"response.completed\",\"response\":" + responseObject(usage, zero) + "}\n\n")
				}
				write("data: [DONE]\n\n")
			}))
			defer upstream.Close()

			credential := config.CredentialConfig{Name: "openai_main", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "upstream-key", RPM: -1, TPM: -1}
			dbStub := &stubLiteLLMManager{}
			prx := NewTestProxyBuilder().WithCredentials(credential).WithMasterKey("master-key").WithForceStreamForTTFT(tt.forceStream).WithResponseCostInBody(true).Build()
			prx.LiteLLMDB = dbStub
			if tt.responsesOnly {
				prx.modelManager = pricing.New(prx.logger, 50, []config.ModelRPMConfig{
					{Name: "gpt-5", ResponsesOnly: true, Credential: "openai_main", RPM: -1, TPM: -1},
				})
				prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{credential})
			}
			toolModelRef := "image-model"
			switch tt.toolModelRef {
			case "-":
				toolModelRef = ""
			case "":
			default:
				toolModelRef = tt.toolModelRef
			}
			registry := pricing.NewModelPriceRegistry()
			registry.Update(map[string]*pricing.ModelPrice{
				"gpt-5": {
					InputCostPerToken:         1,
					OutputCostPerToken:        2,
					ImageGenerationToolModel:  toolModelRef,
					WebSearchBillingUnit:      "per_query",
					SearchContextCostPerQuery: map[string]float64{"search_context_size_medium": searchFee},
				},
				"image-model":     {InputCostPerToken: 5, OutputCostPerImageToken: 30, OutputCostPerImage: 1000},
				"image-mini":      {InputCostPerToken: 1, OutputCostPerImageToken: 10},
				"image-per-image": {OutputCostPerImage: 1000},
			})
			prx.priceRegistry = registry

			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.request))
			req.Header.Set("Authorization", "Bearer master-key")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			prx.ProxyRequest(w, req)

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			if tt.responsesOnly {
				assert.Contains(t, compactJSONFragments(t, w.Body.String()), `"tool_usage":{`+toolUsage+`}`,
					"the Chat answer passes the provider's tool usage on")
			}

			require.Len(t, dbStub.loggedEntries, 1)
			entry := dbStub.loggedEntries[0]
			wantModel := float64(modelCost)
			if tt.wantPrompt >= 0 {
				assert.Equal(t, 10, entry.PromptTokens)
				assert.Equal(t, 4, entry.CompletionTokens)
			}
			wantTool := tt.wantToolCost
			switch {
			case wantTool == 0:
				wantTool = toolCost
			case wantTool < 0:
				wantTool = 0
			}
			metadata := decodeMetadata(t, entry.Metadata)
			costBreakdown := metadata["cost_breakdown"].(map[string]any)
			assert.Equal(t, wantTool, costBreakdown["image_generation_tool_cost"])
			if tt.wantPrompt < 0 {
				wantModel = float64(entry.PromptTokens) + float64(entry.CompletionTokens)*2
			}
			wantSearch := float64(tt.wantSearch * searchFee)
			assert.Equal(t, wantSearch, costBreakdown["web_search_cost"])
			assert.Equal(t, wantModel+wantSearch+wantTool, entry.Spend)
			if tt.wantPrompt >= 0 {
				payloads := [][]byte{w.Body.Bytes()}
				if strings.Contains(w.Header().Get("Content-Type"), "text/event-stream") {
					payloads = splitSSEPayloads(w.Body.Bytes(), nil)
				}
				var clientCost *float64
				for _, payload := range payloads {
					type usage struct {
						Cost *float64 `json:"cost"`
					}
					var event struct {
						Usage    usage `json:"usage"`
						Response struct {
							Usage usage `json:"usage"`
						} `json:"response"`
					}
					require.NoError(t, json.Unmarshal(payload, &event))
					for _, cost := range []*float64{event.Usage.Cost, event.Response.Usage.Cost} {
						if cost != nil {
							clientCost = cost
						}
					}
				}
				require.NotNil(t, clientCost, w.Body.String())
				assert.Equal(t, entry.Spend, *clientCost, "the last usage.cost in the response is the spend")
			}

			if strings.Contains(toolUsage, "image_gen") {
				serverToolUse := metadata["usage_object"].(map[string]any)["server_tool_use"].(map[string]any)
				inputText, outputImage := float64(33), float64(824)
				if tt.repeatEvent {
					inputText, outputImage = 0, 0 // the last report replaces the first
				}
				assert.Equal(t, map[string]any{
					"input_text_tokens": inputText, "input_image_tokens": float64(0),
					"output_image_tokens": outputImage, "output_text_tokens": float64(0),
				}, serverToolUse["image_generation_tool_tokens"])
			}
		})
	}
}

// In a router chain the hop that calls OpenAI converts a responses_only answer
// to Chat and does not bill it; the outer hop reads the tool's report from the
// tool_usage the Chat answer carries, as JSON or in the last stream chunk,
// whatever the inner hop's own response shaping.
func TestProxyRequest_ImageGenerationToolTokensBilledByChainHop(t *testing.T) {
	tests := []struct {
		name        string
		stream      bool
		litellm     bool // the inner hop shapes responses like LiteLLM
		forceStream bool // the inner hop streams from OpenAI for a buffered request
		noUsage     bool // OpenAI reports the tool without the response usage
	}{
		{name: "json"},
		{name: "stream", stream: true},
		{name: "litellm json", litellm: true},
		{name: "litellm stream", stream: true, litellm: true},
		{name: "litellm stream without usage", stream: true, litellm: true, noUsage: true},
		{name: "inner forced stream", forceStream: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			usage := `"usage":{"input_tokens":10,"output_tokens":4,"total_tokens":14},`
			if tt.noUsage {
				usage = `"usage":null,`
			}
			object := `{"id":"resp_1","object":"response","created_at":1700000000,"model":"gpt-5","status":"completed",` +
				`"output":[{"type":"image_generation_call","id":"ig_1","status":"completed","result":"aGk="},` +
				`{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"done","annotations":[]}]}],` +
				usage +
				`"tool_usage":{"image_gen":{"input_tokens":33,"input_tokens_details":{"image_tokens":0,"text_tokens":33},"output_tokens":824,"output_tokens_details":{"image_tokens":824,"text_tokens":0}}}}`
			openAI := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				require.Equal(t, "/v1/responses", r.URL.Path)
				var request map[string]any
				require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
				if request["stream"] != true {
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(object))
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte("data: {\"type\":\"response.completed\",\"response\":" + object + "}\n\n" + "data: [DONE]\n\n"))
			}))
			defer openAI.Close()

			prices := func() *pricing.ModelPriceRegistry {
				registry := pricing.NewModelPriceRegistry()
				registry.Update(map[string]*pricing.ModelPrice{
					"gpt-5":       {InputCostPerToken: 1, OutputCostPerToken: 2, ImageGenerationToolModel: "image-model"},
					"image-model": {InputCostPerToken: 5, OutputCostPerImageToken: 30},
				})
				return registry
			}
			credential := config.CredentialConfig{Name: "openai_main", Type: config.ProviderTypeOpenAI, BaseURL: openAI.URL, APIKey: "upstream-key", RPM: -1, TPM: -1}
			innerLog := &stubLiteLLMManager{}
			inner := NewTestProxyBuilder().WithCredentials(credential).WithMasterKey("master-key").WithForceStreamForTTFT(tt.forceStream).Build()
			inner.LiteLLMDB = innerLog
			inner.priceRegistry = prices()
			inner.modelManager = pricing.New(inner.logger, 50, []config.ModelRPMConfig{
				{Name: "gpt-5", ResponsesOnly: true, Credential: "openai_main", RPM: -1, TPM: -1},
			})
			inner.modelManager.LoadModelsFromConfig([]config.CredentialConfig{credential})
			if tt.litellm {
				inner.responseCompat = compatlitellm.New()
			}
			innerServer := newIPv4Server(t, http.HandlerFunc(inner.ProxyRequest))
			defer innerServer.Close()

			outerLog := &stubLiteLLMManager{}
			outer := NewTestProxyBuilder().
				WithCredentials(config.CredentialConfig{Name: "inner", Type: config.ProviderTypeProxy, BaseURL: innerServer.URL, APIKey: "master-key", RPM: -1, TPM: -1}).
				WithMasterKey("outer-key").
				Build()
			outer.LiteLLMDB = outerLog
			outer.priceRegistry = prices()

			request := `{"model":"gpt-5","messages":[{"role":"user","content":"draw"}],"tools":[{"type":"image_generation"}]` +
				map[bool]string{false: `}`, true: `,"stream":true}`}[tt.stream]
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(request))
			req.Header.Set("Authorization", "Bearer outer-key")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			outer.ProxyRequest(w, req)

			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			assert.Contains(t, w.Body.String(), `"image_gen"`, "the outer hop relays the report to its client")
			require.Len(t, outerLog.loggedEntries, 1)
			assert.False(t, outerLog.loggedEntries[0].SkipAccounting)
			costBreakdown := decodeMetadata(t, outerLog.loggedEntries[0].Metadata)["cost_breakdown"].(map[string]any)
			assert.Equal(t, float64(33*5+824*30), costBreakdown["image_generation_tool_cost"])
			if !tt.noUsage {
				assert.Equal(t, float64(10*1+4*2+33*5+824*30), outerLog.loggedEntries[0].Spend)
			}
			require.Len(t, innerLog.loggedEntries, 1)
			assert.True(t, innerLog.loggedEntries[0].SkipAccounting, "the inner hop does not bill the request again")
		})
	}
}
