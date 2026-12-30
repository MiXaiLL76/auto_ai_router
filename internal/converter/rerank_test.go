package converter

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// rerankRequestBody carries fields the chat path would drop for a non-vLLM
// OpenAI-compatible destination (cache_salt) next to rerank's own.
const rerankRequestBody = `{"model":"bge-reranker-v2-m3","query":"What is the capital of France?",` +
	`"documents":["The capital of Brazil is Brasilia.","The capital of France is Paris."],` +
	`"top_n":1,"return_documents":false,"truncate_prompt_tokens":128,"cache_salt":"tenant-a"}`

// rerankReplyBody is a vLLM 0.36.0 reply to POST /v1/rerank.
const rerankReplyBody = `{"id":"score-b48e5cf1daf02ca9","model":"bge-reranker-v2-m3",` +
	`"usage":{"prompt_tokens":57,"total_tokens":57},` +
	`"results":[{"index":1,"document":{"text":"The capital of France is Paris.","multi_modal":null},"relevance_score":0.9999659061431885}]}`

func TestProviderConverter_Rerank_PassesBodyAndReplyThroughOnOpenAIWire(t *testing.T) {
	// A vLLM credential reaches the converter as ProviderTypeOpenAI
	// (CredentialConfig.EffectiveProviderType), with or without IsVLLM set.
	cases := map[string]struct {
		provider config.ProviderType
		isVLLM   bool
	}{
		"openai": {provider: config.ProviderTypeOpenAI},
		"vllm":   {provider: config.ProviderTypeOpenAI, isVLLM: true},
		"proxy":  {provider: config.ProviderTypeProxy},
		"air":    {provider: config.ProviderTypeAIR},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			c := New(tc.provider, RequestMode{IsRerank: true, IsVLLM: tc.isVLLM, ModelID: "bge-reranker-v2-m3"})

			request, err := c.RequestFrom([]byte(rerankRequestBody))
			require.NoError(t, err)
			assert.Equal(t, rerankRequestBody, string(request))

			reply, err := c.ResponseTo([]byte(rerankReplyBody))
			require.NoError(t, err)
			assert.Equal(t, rerankReplyBody, string(reply))
		})
	}
}

func TestProviderConverter_Rerank_RejectsProvidersWithoutRerank(t *testing.T) {
	for _, provider := range []config.ProviderType{
		config.ProviderTypeVertexAI,
		config.ProviderTypeGemini,
		config.ProviderTypeAnthropic,
		config.ProviderTypeCometAPI,
		config.ProviderTypeProMan,
		config.ProviderTypeBedrock,
	} {
		t.Run(string(provider), func(t *testing.T) {
			c := New(provider, RequestMode{IsRerank: true, ModelID: "bge-reranker-v2-m3"})

			request, err := c.RequestFrom([]byte(rerankRequestBody))

			var validation *converterutil.RequestValidationError
			require.ErrorAs(t, err, &validation)
			assert.Nil(t, request)
			assert.Equal(t, "model", validation.Param)
			assert.Equal(t, "model does not support the rerank API", validation.Message)
		})
	}
}

func TestRequestMode_NativeAPI(t *testing.T) {
	assert.Empty(t, RequestMode{}.nativeAPI())
	assert.Empty(t, RequestMode{IsEmbeddings: true}.nativeAPI())
	assert.Equal(t, "System One", RequestMode{IsSystemOne: true}.nativeAPI())
	assert.Equal(t, "rerank", RequestMode{IsRerank: true}.nativeAPI())
}
