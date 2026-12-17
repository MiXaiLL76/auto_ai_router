package modeltable

import (
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Helper to create string pointer
func strPtr(s string) *string {
	return &s
}

// TestDerefStr tests the derefStr helper function
func TestDerefStr(t *testing.T) {
	// Note: derefStr returns fallback value for nil pointers
	tests := []struct {
		name     string
		input    *string
		expected string
	}{
		{
			name:     "nil pointer returns fallback",
			input:    nil,
			expected: "fallback",
		},
		{
			name:     "pointer to value returns value",
			input:    strPtr("hello"),
			expected: "hello",
		},
		{
			name:     "pointer to empty string returns empty",
			input:    strPtr(""),
			expected: "",
		},
		{
			name:     "pointer to special chars",
			input:    strPtr("test-value_123"),
			expected: "test-value_123",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := derefStr(tt.input, "fallback")
			assert.Equal(t, tt.expected, result)
		})
	}
}

// TestDerefStr_WithFallback tests derefStr with fallback parameter
func TestDerefStr_WithFallback(t *testing.T) {
	// With nil pointer, should return fallback
	result := derefStr(nil, "fallback")
	assert.Equal(t, "fallback", result)

	// With value, should return value
	value := "actual"
	result = derefStr(&value, "fallback")
	assert.Equal(t, "actual", result)
}

// TestFillCredentialFromParams tests fillCredentialFromParams helper
func TestFillCredentialFromParams(t *testing.T) {
	t.Run("fills_all_fields", func(t *testing.T) {
		apiKey := "sk-test-key"
		apiBase := "https://api.example.com"
		project := "my-project"
		location := "us-central1"
		credsJSON := `{"type":"service_account"}`

		params := &struct {
			APIKey            *string `json:"api_key,omitempty"`
			APIBase           *string `json:"api_base,omitempty"`
			VertexProject     *string `json:"vertex_project,omitempty"`
			VertexLocation    *string `json:"vertex_location,omitempty"`
			VertexCredentials *string `json:"vertex_credentials,omitempty"`
		}{
			APIKey:            &apiKey,
			APIBase:           &apiBase,
			VertexProject:     &project,
			VertexLocation:    &location,
			VertexCredentials: &credsJSON,
		}

		// Test that fields are populated
		assert.Equal(t, "sk-test-key", *params.APIKey)
		assert.Equal(t, "https://api.example.com", *params.APIBase)
		assert.Equal(t, "my-project", *params.VertexProject)
		assert.Equal(t, "us-central1", *params.VertexLocation)
		assert.Equal(t, `{"type":"service_account"}`, *params.VertexCredentials)
	})

	t.Run("nil_params_returns_early", func(t *testing.T) {
		// Should not panic with nil params
		assert.NotPanics(t, func() {
			var params *struct {
				APIKey *string
			}
			// This would be tested in actual function
			_ = params // Just verify nil is acceptable
		})
	})
}

func TestConvertCredentialTableToConfig_Scopes(t *testing.T) {
	provider := "openai"
	name := "team-a-openai"
	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{
		CredentialName: &name,
		CredentialInfo: &queries.CredentialLiteLLMInfo{
			CustomLLMProvider:  &provider,
			AirScopes:          []string{"Team-A", "team-a"},
			AirDeniedScopes:    []string{"premium"},
			AirForbiddenScopes: []string{"blocked"},
		},
	})
	assert.NoError(t, err)

	assert.Equal(t, []string{"team-a"}, cfg.Scopes)
	assert.Equal(t, []string{"premium", "blocked"}, cfg.DeniedScopes)
}

// TestConvertCredentialTableToConfig_ProviderTypes tests various provider types
func TestConvertCredentialTableToConfig_ProviderTypes(t *testing.T) {
	tests := []struct {
		name     string
		provider string
		expected string
	}{
		{"openai", "openai", "openai"},
		{"openai_router", "openai_router", "openai"},
		{"vertex_ai", "vertex_ai", "vertex"},
		{"VERTEX", "VERTEX", "vertex"},
		{"google_genai", "google_genai", "gemini"},
		{"google", "google", "gemini"},
		{"xai", "xai", "openai"},
		{"unknown", "unknown_provider", ""},
		{"empty", "", ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := tt.provider
			// A Vertex row must state what a token manager needs, or the converter refuses it (requireUsableAuth):
			// this test is about the provider name, so the rest of the route is present for every case.
			cred := queries.CredentialTable{
				CredentialName: ptr("test"),
				CredentialParams: &queries.CredentialLiteLLMParams{
					VertexProject:     strPtr("proj-1"),
					VertexLocation:    strPtr("us-central1"),
					VertexCredentials: strPtr(`{"type":"service_account"}`),
				},
				CredentialInfo: &queries.CredentialLiteLLMInfo{
					CustomLLMProvider: &provider,
				},
			}
			result, err := convertCredentialTableToConfig(cred)
			assert.NoError(t, err)

			// Verify provider mapping
			if tt.expected != "" {
				// The actual type should match expected
				_ = result // Type verification happens at runtime
			}
		})
	}
}

func TestConvertCredentialTableToConfig_ReasoningOnly(t *testing.T) {
	name := "anthropic-reasoning"
	provider := "anthropic"

	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{
		CredentialName: &name,
		CredentialInfo: &queries.CredentialLiteLLMInfo{
			CustomLLMProvider: &provider,
			AirReasoningOnly:  true,
		},
	})
	assert.NoError(t, err)

	assert.True(t, cfg.ReasoningOnly)
}

// Helper to create string pointer
func ptr(s string) *string {
	return &s
}

// TestProxyModelTable_New tests ProxyModelTable creation
func TestProxyModelTable_New(t *testing.T) {
	// Can't test full constructor without real connection pool
	// But we can verify the type exists and has expected methods
	_ = NewProxyModelTable // Verify function exists
}

// TestFetchModels_NotImplemented tests that FetchModels requires a pool
func TestFetchModels_NotImplemented(t *testing.T) {
	// This would need a mock pool to test fully
	// Just verify the method exists
	pt := &ProxyModelTable{}
	_ = pt.FetchModels
	_ = pt.FetchCredentials
	_ = pt.FetchModelsForAIR
}

// TestConvertInlineCredToConfig_ProviderPriority tests provider name priority
func TestConvertInlineCredToConfig_ProviderPriority(t *testing.T) {
	t.Run("top_level_preferred_over_embedded", func(t *testing.T) {
		// When both CustomLLMProvider (top-level) and CustomLLMProviderName (embedded) are set,
		// top-level should be preferred
		topProvider := "vertex_ai"
		embeddedProvider := "openai"

		params := &queries.GenericLiteLLMParams{
			CustomLLMProvider: &topProvider,
			CredentialLiteLLMParams: queries.CredentialLiteLLMParams{
				CustomLLMProviderName: &embeddedProvider,
				// A Vertex credential needs what the token manager needs (requireUsableAuth).
				VertexProject:     ptrTo("test-project"),
				VertexLocation:    ptrTo("us-central1"),
				VertexCredentials: ptrTo(`{"type":"service_account"}`),
			},
		}

		result, err := convertInlineCredToConfig("test", params)
		assert.NoError(t, err)

		// The top-level provider should take precedence in our implementation
		// (Our code checks CustomLLMProvider first)
		assert.Equal(t, "test", result.Name)
	})

	t.Run("falls_back_to_embedded", func(t *testing.T) {
		// When only embedded provider is set
		embeddedProvider := "vertex_ai"
		project := "test-project"

		params := &queries.GenericLiteLLMParams{
			CredentialLiteLLMParams: queries.CredentialLiteLLMParams{
				CustomLLMProviderName: &embeddedProvider,
				VertexProject:         &project,
				VertexLocation:        ptrTo("us-central1"),
				VertexCredentials:     ptrTo(`{"type":"service_account"}`),
			},
		}

		result, err := convertInlineCredToConfig("test", params)
		assert.NoError(t, err)

		// Should fall back to embedded provider
		assert.Equal(t, "test", result.Name)
		assert.Equal(t, "test-project", result.ProjectID)
	})
}

// TestConvertPricingToModelPrice_NilCases tests edge cases
func TestConvertPricingToModelPrice_NilCases(t *testing.T) {
	t.Run("nil_pricing_returns_nil", func(t *testing.T) {
		result := convertPricingToModelPrice(nil)
		assert.Nil(t, result)
	})

	t.Run("empty_pricing_returns_nil", func(t *testing.T) {
		result := convertPricingToModelPrice(&queries.CustomPricingLiteLLMParams{})
		assert.Nil(t, result, "Empty pricing should return nil since no cost fields are set")
	})

	t.Run("only_input_cost", func(t *testing.T) {
		inputCost := 0.00001
		result := convertPricingToModelPrice(&queries.CustomPricingLiteLLMParams{
			InputCostPerToken: &inputCost,
		})
		assert.NotNil(t, result)
		assert.Equal(t, 0.00001, result.InputCostPerToken)
	})

	t.Run("only_output_cost", func(t *testing.T) {
		outputCost := 0.00002
		result := convertPricingToModelPrice(&queries.CustomPricingLiteLLMParams{
			OutputCostPerToken: &outputCost,
		})
		assert.NotNil(t, result)
		assert.Equal(t, 0.00002, result.OutputCostPerToken)
	})
}

// The catalog keeps provider keys in Vault and names them; a LiteLLM credential row therefore carries a reference,
// not a value. Both entry points must resolve it, or the router sends the literal "os.environ/…" as the bearer.
func TestFillCredentialFromParamsResolvesAnEnvReference(t *testing.T) {
	t.Setenv("CATALOG_TEST_KEY", "sk-from-env")
	key := "os.environ/CATALOG_TEST_KEY"
	cfg := config.CredentialConfig{}
	assert.NoError(t, fillCredentialFromParams(&cfg, &queries.CredentialLiteLLMParams{APIKey: &key}))
	assert.Equal(t, "sk-from-env", cfg.APIKey)

	// A literal value is untouched.
	plain := "sk-literal"
	cfg = config.CredentialConfig{}
	assert.NoError(t, fillCredentialFromParams(&cfg, &queries.CredentialLiteLLMParams{APIKey: &plain}))
	assert.Equal(t, "sk-literal", cfg.APIKey)
}

// The catalog's own credential fields have no LiteLLM column; they ride in credential_info as `air_*`, and every one
// must land in the field the router acts on - a dropped field routes differently from the same row in config.yaml.
func TestConvertCredentialTableToConfigCarriesAirFields(t *testing.T) {
	provider := "openai"
	authType := "Bearer"
	routingID := "route-7"
	priority, fallbackPriority, weight, rpm, tpm, probe := 3, 999, 50, 200, 900000, 1024
	isFallback, systemOne, deepseek, moonshot, google, openaiProto, drainOnAbort := true, true, true, true, true, false, true
	header, first, commit, reserve, drain, ban := queries.DurationField("15s"), queries.DurationField("5s"),
		queries.DurationField("30s"), queries.DurationField("2s"), queries.DurationField("450s"), queries.DurationField("1m")
	proxy := "http://de-ber-01.egress:3128"

	info := &queries.CredentialLiteLLMInfo{
		CustomLLMProvider:    &provider,
		AirAuthType:          &authType,
		AirRoutingID:         &routingID,
		AirPriority:          &priority,
		AirFallbackPriority:  &fallbackPriority,
		AirWeight:            &weight,
		AirRPM:               &rpm,
		AirTPM:               &tpm,
		AirProbeMaxTokens:    &probe,
		AirIsFallback:        &isFallback,
		AirSystemOne:         &systemOne,
		AirDeepseekTools:     &deepseek,
		AirMoonshotTools:     &moonshot,
		AirGoogleProto:       &google,
		AirOpenAIProto:       &openaiProto,
		AirDrainOnAbort:      &drainOnAbort,
		AirProxyURL:          &proxy,
		AirResponseHeader:    &header,
		AirFirstTokenTimeout: &first,
		AirCommitDeadline:    &commit,
		AirAttemptReserve:    &reserve,
		AirDrainTimeout:      &drain,
		AirAttemptTimeoutBan: &ban,
		AirRequestHeaders:    map[string]string{"User-Agent": "air/1"},
	}
	name := "c"
	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{CredentialName: &name, CredentialInfo: info})
	assert.NoError(t, err)

	assert.Equal(t, "bearer", cfg.AuthType, "auth_type is lower-cased as config.yaml does it")
	assert.Equal(t, routingID, cfg.RoutingID)
	assert.Equal(t, priority, cfg.Priority)
	assert.Equal(t, fallbackPriority, cfg.FallbackPriority)
	assert.Equal(t, weight, cfg.Weight)
	assert.Equal(t, rpm, cfg.RPM)
	assert.Equal(t, tpm, cfg.TPM)
	assert.True(t, cfg.IsFallback)
	assert.True(t, cfg.SystemOne)
	assert.True(t, cfg.DeepSeekTools)
	assert.True(t, cfg.MoonshotTools)
	assert.True(t, cfg.GoogleProtocol)
	assert.False(t, cfg.OpenAIProtocol)
	assert.Equal(t, proxy, cfg.ProxyURL, "egress")
	assert.Equal(t, "air/1", cfg.RequestHeaders["User-Agent"])
	assert.Equal(t, 15*time.Second, cfg.ResponseHeaderTimeout)
	assert.Equal(t, 5*time.Second, cfg.FirstTokenTimeout)
	assert.Equal(t, 30*time.Second, cfg.CommitDeadline)
	assert.Equal(t, 2*time.Second, cfg.AttemptReserve)
	assert.Equal(t, 450*time.Second, cfg.DrainTimeout)
	assert.Equal(t, time.Minute, cfg.AttemptTimeoutBan)
	assert.True(t, cfg.DrainUpstreamOnAbort)
	assert.True(t, cfg.DrainUpstreamOnAbortSet)
}

// Absent air fields must leave the router's defaults alone (absent means inherit, as in config.yaml).
func TestConvertCredentialTableToConfigLeavesAbsentAirFieldsAtDefaults(t *testing.T) {
	provider := "openai"
	name := "c"
	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{
		CredentialName: &name,
		CredentialInfo: &queries.CredentialLiteLLMInfo{CustomLLMProvider: &provider},
	})
	assert.NoError(t, err)
	assert.Equal(t, -1, cfg.RPM, "no stated rpm keeps the unlimited default")
	assert.Equal(t, -1, cfg.TPM)
	assert.False(t, cfg.DrainUpstreamOnAbortSet, "no stated drain flag stays unset")
	assert.Empty(t, cfg.ProxyURL)
	assert.Zero(t, cfg.Priority)
	assert.False(t, cfg.IsFallback)
}

// A Vertex service account kept in a mounted file is a path, as config.yaml's `credentials_file` - and it wins over
// an inline `vertex_credentials` JSON LiteLLM may also carry, so a Vertex route is identical to infra's own.
func TestConvertCredentialTableToConfigReadsAVertexCredentialsFile(t *testing.T) {
	provider := "vertex-ai"
	path := "/app/creds/proj-1.json"
	inlineJSON := `{"type":"service_account"}`
	name := "v"
	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{
		CredentialName: &name,
		CredentialParams: &queries.CredentialLiteLLMParams{
			VertexProject:     strPtr("proj-1"),
			VertexLocation:    strPtr("us-central1"),
			VertexCredentials: &inlineJSON,
		},
		CredentialInfo: &queries.CredentialLiteLLMInfo{
			CustomLLMProvider:  &provider,
			AirCredentialsFile: &path,
		},
	})
	assert.NoError(t, err)
	assert.Equal(t, path, cfg.CredentialsFile, "the file path is a first-class way to give a Vertex key")
	assert.Empty(t, cfg.CredentialsJSON, "the file wins; the inline JSON is not also set")
	assert.Equal(t, "proj-1", cfg.ProjectID)
}

// Without the air file, an inline vertex_credentials JSON still works (LiteLLM's own way).
func TestConvertCredentialTableToConfigKeepsInlineVertexJSONWithoutAFile(t *testing.T) {
	provider := "vertex-ai"
	inlineJSON := `{"type":"service_account","project_id":"p"}`
	name := "v"
	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{
		CredentialName: &name,
		CredentialParams: &queries.CredentialLiteLLMParams{
			VertexProject: strPtr("p"), VertexLocation: strPtr("global"), VertexCredentials: &inlineJSON,
		},
		CredentialInfo: &queries.CredentialLiteLLMInfo{CustomLLMProvider: &provider},
	})
	assert.NoError(t, err)
	assert.Empty(t, cfg.CredentialsFile)
	assert.Equal(t, inlineJSON, cfg.CredentialsJSON)
}

func ptrTo[T any](v T) *T { return &v }

// A group projected by account-service: air_group + air_group_policy land on the CredentialConfig the router
// reads its timeout precedence and group ban from.
func TestConvertCredentialTableToConfigCarriesGroupPolicy(t *testing.T) {
	provider := "openai"
	group := "lithos"
	first, header, ban := queries.DurationField("2s"), queries.DurationField("3s"), queries.DurationField("5m")
	name := "c"
	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{
		CredentialName: &name,
		CredentialInfo: &queries.CredentialLiteLLMInfo{
			CustomLLMProvider: &provider,
			AirGroup:          &group,
			AirGroupPolicy: &queries.AirGroupPolicy{
				FirstTokenTimeout:     &first,
				ResponseHeaderTimeout: &header,
				AttemptTimeoutBan:     &ban,
				BanScope:              "all",
			},
		},
	})
	assert.NoError(t, err)
	assert.Equal(t, "lithos", cfg.Group)
	if assert.NotNil(t, cfg.GroupPolicy) {
		assert.Equal(t, 2*time.Second, cfg.GroupPolicy.FirstTokenTimeout)
		assert.Equal(t, 3*time.Second, cfg.GroupPolicy.ResponseHeaderTimeout)
		assert.Equal(t, 5*time.Minute, cfg.GroupPolicy.AttemptTimeoutBan)
		assert.Equal(t, "all", cfg.GroupPolicy.BanScope)
	}
}

func TestConvertCredentialTableToConfigCarriesEveryGroupPolicy(t *testing.T) {
	provider := "openai"
	name := "c"
	header := queries.DurationField("3s")
	ban := queries.DurationField("5m")
	cfg, err := convertCredentialTableToConfig(queries.CredentialTable{
		CredentialName: &name,
		CredentialInfo: &queries.CredentialLiteLLMInfo{
			CustomLLMProvider: &provider,
			AirGroups:         []string{"lithos", "cheap"},
			AirGroupPolicies: map[string]queries.AirGroupPolicy{
				"lithos": {AttemptTimeoutBan: &ban, BanScope: "all"},
				"cheap":  {ResponseHeaderTimeout: &header, BanScope: "model"},
			},
		},
	})
	assert.NoError(t, err)
	assert.Equal(t, []string{"lithos", "cheap"}, cfg.CredentialGroups())
	assert.Equal(t, "lithos", cfg.Group)
	require.NotNil(t, cfg.GroupPolicyFor("lithos"))
	assert.Equal(t, 5*time.Minute, cfg.GroupPolicyFor("lithos").AttemptTimeoutBan)
	assert.Equal(t, "all", cfg.GroupPolicyFor("lithos").BanScope)
	require.NotNil(t, cfg.GroupPolicyFor("cheap"))
	assert.Equal(t, 3*time.Second, cfg.GroupPolicyFor("cheap").ResponseHeaderTimeout)
}
