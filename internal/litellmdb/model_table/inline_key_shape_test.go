package modeltable

import (
	"encoding/json"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// litellm_params.api_key is a string in LiteLLM's own table and an object in a catalog projection. A custom
// UnmarshalJSON shadows the field, and encoding/json drops a deeper field of the same name entirely - so a string
// used to arrive as nil, the deployment lost its credential, and a working route silently disappeared. These are the
// cases the field can arrive in.

func decodeParams(t *testing.T, raw string) queries.GenericLiteLLMParams {
	t.Helper()
	var p queries.GenericLiteLLMParams
	require.NoError(t, json.Unmarshal([]byte(raw), &p))
	return p
}

func TestInlineKey_AStringIsTheDeploymentsKey(t *testing.T) {
	p := decodeParams(t, `{"model":"openai/gpt-4o","api_key":"sk-inline-string","api_base":"https://gateway.example/v1"}`)

	require.NotNil(t, p.APIKey, "a string api_key is LiteLLM's standard shape and must not be dropped")
	assert.Equal(t, "sk-inline-string", *p.APIKey)
	assert.Nil(t, p.InlineProvider, "a string is a key, not a provider block")
	assert.Equal(t, "openai/gpt-4o", derefStr(p.Model, ""))
}

func TestInlineKey_AnObjectIsTheProviderBlock(t *testing.T) {
	p := decodeParams(t, `{"api_key":{"api_key":"sk-nested","api_base":"https://nested.example","vertex_project":"p"}}`)

	assert.Nil(t, p.APIKey, "the object is not a key")
	assert.Equal(t, "sk-nested", p.InlineProvider["api_key"])
	assert.Equal(t, "p", p.InlineProvider["vertex_project"])
}

func TestInlineKey_AbsentAndNullAreNeither(t *testing.T) {
	for _, raw := range []string{`{"model":"m"}`, `{"model":"m","api_key":null}`} {
		p := decodeParams(t, raw)
		assert.Nil(t, p.APIKey, raw)
		assert.Nil(t, p.InlineProvider, raw)
	}
}

func TestInlineKey_AnyOtherShapeIsAnError(t *testing.T) {
	// It was a decoding error before the custom method existed; silently ignoring a number or an array would leave a
	// deployment with no key and no word about it.
	for _, raw := range []string{`{"api_key":123}`, `{"api_key":["a"]}`} {
		var p queries.GenericLiteLLMParams
		assert.Error(t, json.Unmarshal([]byte(raw), &p), raw)
	}
}

// The whole path: a row decoded from JSON, with a string key, reaches the snapshot as a served deployment.
func TestInlineKey_AStringKeyedDeploymentReachesTheSnapshot(t *testing.T) {
	raw := `{
		"model_id": "id-inline",
		"model_name": "inline-model",
		"litellm_params": {
			"model": "openai/inline-model-real",
			"custom_llm_provider": "openai",
			"api_key": "sk-inline-string",
			"api_base": "https://gateway.example/v1"
		},
		"model_info": {"mode": "chat"}
	}`
	var row queries.ModelTable
	require.NoError(t, json.Unmarshal([]byte(raw), &row))

	creds, models, _, _ := buildAIRModels(testhelpers.NewTestLogger(), nil, []queries.ModelTable{row},
		queries.RouterSettings{}, fixtureSigningKey)

	require.Len(t, creds, 1, "an inline key is a credential")
	assert.Equal(t, "sk-inline-string", creds[0].APIKey)
	assert.Equal(t, config.ProviderTypeOpenAI, creds[0].Type)
	assert.Equal(t, "https://gateway.example", creds[0].BaseURL)

	require.Len(t, models, 1)
	assert.Equal(t, creds[0].Name, models[0].Credential, "the model must be bound, not orphaned")
	// The provider is openai, so the id goes into the request body as stated - the same rule as a route from
	// config.yaml, which keeps `openai/…` on the model (`TestCatalog_ProviderPrefixKeptForWireProtocolModels`).
	assert.Equal(t, "openai/inline-model-real", models[0].Model)
}

// A plain path in the provider block is config.yaml's `credentials_file`, not inline JSON: the token manager opens a
// file and parses JSON, so a path in CredentialsJSON would fail to parse on every request.
func TestInlineKey_APlainServiceAccountPathIsAFile(t *testing.T) {
	cfg, err := convertInlineCredToConfig("v", &queries.GenericLiteLLMParams{
		CustomLLMProvider: ptr("vertex-ai"),
		InlineProvider: map[string]string{
			"vertex_project":  "p",
			"vertex_location": "global",
			"api_credentials": "/app/creds/p.json",
		},
	})
	require.NoError(t, err)
	assert.Equal(t, "/app/creds/p.json", cfg.CredentialsFile)
	assert.Empty(t, cfg.CredentialsJSON)
}

func TestInlineKey_AnInlineServiceAccountJSONIsJSON(t *testing.T) {
	const account = `{"type":"service_account","project_id":"p"}`
	cfg, err := convertInlineCredToConfig("v", &queries.GenericLiteLLMParams{
		CustomLLMProvider: ptr("vertex-ai"),
		InlineProvider: map[string]string{
			"vertex_project":  "p",
			"vertex_location": "global",
			"api_credentials": account,
		},
	})
	require.NoError(t, err)
	assert.Equal(t, account, cfg.CredentialsJSON)
	assert.Empty(t, cfg.CredentialsFile)
}
