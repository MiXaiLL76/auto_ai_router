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

// The catalog's rows carry LiteLLM's own provider types - anthropic, bedrock, vertex-ai. Each of the three must reach
// the snapshot exactly as the same route in config.yaml would: same type, same endpoint, and every deployment of it
// served. The fixture is the shape account-service writes, and the names are ones production lost.

func catalogCredential(t *testing.T, name string, values, info map[string]any) queries.CredentialTable {
	t.Helper()
	for field := range values {
		if s, ok := values[field].(string); ok && field != "vertex_project" && field != "vertex_location" &&
			field != "api_key" && field != "api_base" {
			values[field] = encrypted(t, s)
		}
	}
	raw, err := json.Marshal(map[string]any{
		"credential_id": "id-" + name, "credential_name": name, "credential_values": values, "credential_info": info,
	})
	require.NoError(t, err)
	var row queries.CredentialTable
	require.NoError(t, json.Unmarshal(raw, &row))
	return row
}

// catalogParams is a deployment bound to a named credential, as account-service writes it: the provider and the
// credential name encrypted, the model name in parameters.
func catalogParams(t *testing.T, provider, model, credential string) map[string]any {
	t.Helper()
	return map[string]any{
		"model":                   encrypted(t, model),
		"custom_llm_provider":     provider, // LiteLLM stores this one in plaintext
		"litellm_credential_name": encrypted(t, credential),
	}
}

func buildCatalog(t *testing.T, creds []queries.CredentialTable, models []queries.ModelTable) ([]config.CredentialConfig,
	[]config.ModelRPMConfig) {
	t.Helper()
	builtCreds, builtModels, _, _ := buildAIRModels(testhelpers.NewTestLogger(), creds, models, queries.RouterSettings{},
		fixtureSigningKey)
	return builtCreds, builtModels
}

func findBy(t *testing.T, creds []config.CredentialConfig, name string) config.CredentialConfig {
	t.Helper()
	for _, c := range creds {
		if c.Name == name {
			return c
		}
	}
	require.Failf(t, "credential missing", "%q", name)
	return config.CredentialConfig{}
}

func TestCatalog_AnthropicAndBedrockReachTheSnapshot(t *testing.T) {
	creds, models := buildCatalog(t,
		[]queries.CredentialTable{
			catalogCredential(t, "morerouter-anthropic",
				map[string]any{"api_key": "sk-ant-plain", "api_base": "https://llm.morerouter.com/v1"},
				map[string]any{"custom_llm_provider": "anthropic"}),
			catalogCredential(t, "gr_aws_luciano_global",
				map[string]any{"api_key": "bearer-token", "api_base": "https://bedrock-runtime.eu-west-1.amazonaws.com"},
				map[string]any{"custom_llm_provider": "bedrock"}),
		},
		[]queries.ModelTable{
			modelRow(t, "id-claude", "claude-sonnet-5", catalogParams(t, "anthropic", "claude-sonnet-5-20251201", "morerouter-anthropic"), chatInfo(), false),
			modelRow(t, "id-opus", "claude-opus-5", catalogParams(t, "bedrock", "anthropic.claude-opus-5-v1:0", "gr_aws_luciano_global"), chatInfo(), false),
		})

	anthropic := findBy(t, creds, "morerouter-anthropic")
	assert.Equal(t, config.ProviderTypeAnthropic, anthropic.Type)
	assert.Equal(t, "sk-ant-plain", anthropic.APIKey)
	// config.yaml's Normalize trims `/v1`, and the Messages converter adds it back: one base URL for both paths.
	assert.Equal(t, "https://llm.morerouter.com", anthropic.BaseURL)

	bedrock := findBy(t, creds, "gr_aws_luciano_global")
	assert.Equal(t, config.ProviderTypeBedrock, bedrock.Type)
	assert.Equal(t, "bearer-token", bedrock.APIKey)

	// Both deployments are served: the provider used to drop the credential ("unsupported provider") and, with it,
	// every model only it carried.
	require.Len(t, models, 2)
	assert.Equal(t, "claude-sonnet-5-20251201", findModel(t, models, "claude-sonnet-5").Model)
	assert.Equal(t, "anthropic.claude-opus-5-v1:0", findModel(t, models, "claude-opus-5").Model)
}

func findModel(t *testing.T, models []config.ModelRPMConfig, name string) config.ModelRPMConfig {
	t.Helper()
	for _, m := range models {
		if m.Name == name {
			return m
		}
	}
	require.Failf(t, "model missing", "%q", name)
	return config.ModelRPMConfig{}
}

func TestCatalog_NestedProviderBlockIsReadNotRefused(t *testing.T) {
	// `litellm_params.api_key` as an object is how LiteLLM nests a deployment's own provider details. Decoding it as
	// the typed string field used to fail the whole litellm_params, and the row lost its model name along with it.
	raw := []byte(`{
		"model": "openai/gpt-5-mini",
		"api_key": {"api_key": "sk-inline", "api_base": "https://gateway.example/v1", "custom_llm_provider": "openai"},
		"litellm_credential_name": "inline-cred"
	}`)
	var params queries.GenericLiteLLMParams
	require.NoError(t, json.Unmarshal(raw, &params))

	cfg, err := convertInlineCredToConfig("inline-cred", &params)
	require.NoError(t, err)
	assert.Equal(t, config.ProviderTypeOpenAI, cfg.Type)
	assert.Equal(t, "sk-inline", cfg.APIKey)
	assert.Equal(t, "https://gateway.example", cfg.BaseURL)
	assert.Equal(t, "inline-cred", params.EffectiveCredentialName())
}

// A provider prefix on the real model id is LiteLLM's spelling, and the converters build the URL from the bare id.
// The provider may be stated on the deployment or only on its credential - the prefix must go either way.
func TestCatalog_ProviderPrefixIsTrimmedFromTheModelId(t *testing.T) {
	t.Run("provider on the deployment", func(t *testing.T) {
		creds, models := buildCatalog(t,
			[]queries.CredentialTable{
				catalogCredential(t, "vertex-cred",
					map[string]any{
						"vertex_project": "p", "vertex_location": "us-central1",
						"vertex_credentials": `{"type":"service_account"}`,
					},
					map[string]any{"custom_llm_provider": "vertex-ai"}),
				catalogCredential(t, "bedrock-cred",
					map[string]any{"api_key": "token", "api_base": "https://bedrock-runtime.eu-west-1.amazonaws.com"},
					map[string]any{"custom_llm_provider": "bedrock"}),
			},
			[]queries.ModelTable{
				modelRow(t, "id-v", "gemini-3", map[string]any{
					"model":                   encrypted(t, "vertex_ai/gemini-3"),
					"custom_llm_provider":     "vertex-ai",
					"litellm_credential_name": encrypted(t, "vertex-cred"),
				}, chatInfo(), false),
				modelRow(t, "id-b", "claude-opus-5", map[string]any{
					"model":                   encrypted(t, "bedrock/anthropic.claude-opus-5-v1:0"),
					"custom_llm_provider":     "bedrock",
					"litellm_credential_name": encrypted(t, "bedrock-cred"),
				}, chatInfo(), false),
			})

		require.Len(t, creds, 2)
		assert.Equal(t, "gemini-3", findModel(t, models, "gemini-3").Model)
		assert.Equal(t, "anthropic.claude-opus-5-v1:0", findModel(t, models, "claude-opus-5").Model)
	})

	t.Run("provider only on the credential", func(t *testing.T) {
		// LiteLLM keeps custom_llm_provider on the credential too, and a catalog row may state it nowhere else.
		_, models := buildCatalog(t,
			[]queries.CredentialTable{
				catalogCredential(t, "vertex-cred",
					map[string]any{
						"vertex_project": "p", "vertex_location": "us-central1",
						"vertex_credentials": `{"type":"service_account"}`,
					},
					map[string]any{"custom_llm_provider": "vertex-ai"}),
			},
			[]queries.ModelTable{
				modelRow(t, "id-v", "gemini-3", map[string]any{
					"model":                   encrypted(t, "vertex_ai/gemini-3"),
					"litellm_credential_name": encrypted(t, "vertex-cred"),
				}, chatInfo(), false),
			})

		assert.Equal(t, "gemini-3", findModel(t, models, "gemini-3").Model,
			"the credential's own type names the prefix when the deployment states none")
	})
}

// A named Vertex credential without what a token manager needs is not a route, exactly as an inline one is not.
func TestCatalog_NamedVertexCredentialWithoutAuthIsDropped(t *testing.T) {
	for name, values := range map[string]map[string]any{
		"no project":     {"vertex_location": "us-central1"},
		"no location":    {"vertex_project": "p"},
		"nothing to use": {"vertex_project": "p", "vertex_location": "us-central1"},
	} {
		t.Run(name, func(t *testing.T) {
			creds, models := buildCatalog(t,
				[]queries.CredentialTable{
					catalogCredential(t, "v", values, map[string]any{"custom_llm_provider": "vertex-ai"}),
				},
				[]queries.ModelTable{
					modelRow(t, "id-v", "gemini-3", map[string]any{
						"model":                   encrypted(t, "gemini-3"),
						"custom_llm_provider":     "vertex-ai",
						"litellm_credential_name": encrypted(t, "v"),
					}, chatInfo(), false),
				})

			assert.Empty(t, creds, "a Vertex route with an empty bearer must not be served")
			assert.Empty(t, models)
		})
	}
}

// What the `/v1` trim buys, and what it does not: the four providers build their URL differently, and only one of
// them (Anthropic) already collapses a doubled version. The test states the actual behaviour of each, so a future
// change in a converter that makes the trim unnecessary - or harmful - is visible here.
func TestCatalog_TrailingV1InBaseURL(t *testing.T) {
	build := func(t *testing.T, provider string, values map[string]any, model string) config.CredentialConfig {
		t.Helper()
		creds, _ := buildCatalog(t,
			[]queries.CredentialTable{
				catalogCredential(t, "c", values, map[string]any{"custom_llm_provider": provider}),
			},
			[]queries.ModelTable{
				modelRow(t, "id", model, catalogParams(t, provider, model, "c"), chatInfo(), false),
			})
		require.Len(t, creds, 1, provider)
		return creds[0]
	}

	t.Run("openai loses the version the proxy would double", func(t *testing.T) {
		// BuildURL returns "" for an OpenAI credential, and the proxy concatenates the client's path - which starts
		// with /v1 itself.
		cred := build(t, "openai", map[string]any{"api_key": "k", "api_base": "https://gw.example/v1"}, "gpt-4o")
		assert.Equal(t, "https://gw.example", cred.BaseURL)
	})

	t.Run("bedrock loses it because its endpoint has no version", func(t *testing.T) {
		// The Bedrock URL is base + /model/<id>/invoke: a /v1 base would ask for /v1/model/..., which is a 404.
		cred := build(t, "bedrock", map[string]any{
			"api_key": "k", "api_base": "https://bedrock-runtime.eu-west-1.amazonaws.com/v1",
		}, "anthropic.claude-opus-5-v1:0")
		assert.Equal(t, "https://bedrock-runtime.eu-west-1.amazonaws.com", cred.BaseURL)
	})
}

// The prefix trim is for Vertex and Bedrock only. For an OpenAI-wire or Anthropic credential the model id travels in
// the request body, and infra's config.yaml puts `openai/…` and `anthropic/…` there on purpose - the same route must
// ask the upstream for the same thing whether it came from the file or the database.
func TestCatalog_ProviderPrefixKeptForWireProtocolModels(t *testing.T) {
	_, models := buildCatalog(t,
		[]queries.CredentialTable{
			catalogCredential(t, "requesty-d4y-cloud",
				map[string]any{"api_key": "k", "api_base": "https://gateway.example/v1"},
				map[string]any{"custom_llm_provider": "openai"}),
			catalogCredential(t, "qlan-claude",
				map[string]any{"api_key": "k", "api_base": "https://qlan.example/v1"},
				map[string]any{"custom_llm_provider": "openai"}),
			catalogCredential(t, "morerouter-anthropic",
				map[string]any{"api_key": "k", "api_base": "https://morerouter.example/v1"},
				map[string]any{"custom_llm_provider": "anthropic"}),
		},
		[]queries.ModelTable{
			modelRow(t, "id-codex", "cloud-ru-requesty-gpt-5.3-codex",
				catalogParams(t, "openai", "openai/gpt-5.3-codex", "requesty-d4y-cloud"), chatInfo(), false),
			modelRow(t, "id-opus", "claude-opus-5.5",
				catalogParams(t, "openai", "anthropic/claude-opus-5-5", "qlan-claude"), chatInfo(), false),
			modelRow(t, "id-sonnet", "claude-sonnet-5",
				catalogParams(t, "anthropic", "anthropic/claude-sonnet-5", "morerouter-anthropic"), chatInfo(), false),
		})

	assert.Equal(t, "openai/gpt-5.3-codex", findModel(t, models, "cloud-ru-requesty-gpt-5.3-codex").Model,
		"config.yaml sends this exact id to requesty; the database route must too")
	assert.Equal(t, "anthropic/claude-opus-5-5", findModel(t, models, "claude-opus-5.5").Model,
		"an OpenAI-wire gateway that is asked for an anthropic/ id")
	assert.Equal(t, "anthropic/claude-sonnet-5", findModel(t, models, "claude-sonnet-5").Model,
		"an Anthropic credential's model id travels in the body, prefix and all")
}

// A service_tier is an OpenAI Chat/Responses parameter, and the proxy refuses a request that carries one on any other
// route (orchestrator.go: 500 "invalid configured service_tier"). config.Validate rejects such a row at startup; the
// DB path does not run it, so production served one and every request to gr_aws_luciano_global (bedrock,
// claude-haiku-4.5) failed 500 after #481.
//
// The tier is dropped, not the model: a tier says which upstream capacity class to ask for, and a route serves
// without it - losing the route over an optional field would take a working provider out of rotation.
func TestCatalog_ServiceTierIsDroppedWhereItCannotBeSent(t *testing.T) {
	build := func(t *testing.T, provider string, values map[string]any, model string, tier string) []config.ModelRPMConfig {
		t.Helper()
		params := catalogParams(t, provider, model, "c")
		params["air_service_tier"] = tier
		_, models := buildCatalog(t,
			[]queries.CredentialTable{catalogCredential(t, "c", values, map[string]any{"custom_llm_provider": provider})},
			[]queries.ModelTable{modelRow(t, "id", model, params, chatInfo(), false)})
		return models
	}

	for name, tc := range map[string]struct {
		provider string
		values   map[string]any
		model    string
	}{
		"bedrock": {
			provider: "bedrock",
			values:   map[string]any{"api_key": "k", "api_base": "https://bedrock-runtime.eu-west-1.amazonaws.com"},
			model:    "anthropic.claude-haiku-4-5",
		},
		"anthropic": {
			provider: "anthropic",
			values:   map[string]any{"api_key": "k", "api_base": "https://llm.morerouter.com/v1"},
			model:    "claude-haiku-4-5",
		},
	} {
		t.Run(name, func(t *testing.T) {
			models := build(t, tc.provider, tc.values, tc.model, "priority")
			require.Len(t, models, 1, "the route must keep serving")
			assert.Empty(t, models[0].ServiceTier, "the tier cannot be sent there, so it is dropped")
		})
	}

	t.Run("openai keeps it", func(t *testing.T) {
		models := build(t, "openai",
			map[string]any{"api_key": "k", "api_base": "https://gw.example/v1"}, "gpt-5-mini", "priority")
		require.Len(t, models, 1)
		assert.Equal(t, "priority", models[0].ServiceTier)
	})
}
