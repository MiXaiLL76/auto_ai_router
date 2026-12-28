package vertex

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/genai"
)

func TestChatOutputSchemaSelection(t *testing.T) {
	for _, tc := range []struct {
		name   string
		schema string
		raw    bool
	}{
		{"integer", `{"type":"integer","enum":[0,2]}`, true},
		{"array", `{"type":"array","items":{"type":"number","enum":[-1.5,0.25]}}`, true},
		{"union", `{"anyOf":[{"type":"null"},{"type":"integer","enum":[1,3]}]}`, true},
		{"reference", `{"$defs":{"score":{"type":"integer","enum":[1,3]}},"type":"object","properties":{"value":{"$ref":"#/$defs/score"}}}`, true},
		{"additional properties", `{"type":"object","additionalProperties":{"type":"integer","enum":[1,2]}}`, true},
		{"strings", `{"type":"string","enum":["0","2"]}`, false},
		{"integer without enum", `{"type":"integer","minimum":1}`, false},
		{"property named enum", `{"type":"object","properties":{"enum":{"type":"number"}}}`, false},
		{"example data", `{"type":"object","example":{"enum":[0,2]}}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var format any
			require.NoError(t, json.Unmarshal([]byte(`{"type":"json_schema","json_schema":{"name":"result","schema":`+tc.schema+`}}`), &format))
			cfg := &genai.GenerationConfig{}
			require.NoError(t, applyChatResponseFormat(cfg, format))
			require.Equal(t, "application/json", cfg.ResponseMIMEType)
			if tc.raw {
				require.Nil(t, cfg.ResponseSchema)
				raw, err := json.Marshal(cfg.ResponseJsonSchema)
				require.NoError(t, err)
				require.JSONEq(t, tc.schema, string(raw))
			} else {
				require.Nil(t, cfg.ResponseJsonSchema)
				require.NotNil(t, cfg.ResponseSchema)
				require.Equal(t, "result", cfg.ResponseSchema.Title)
			}
		})
	}
}

func TestChatJSONObjectHasNoSchema(t *testing.T) {
	cfg := &genai.GenerationConfig{}
	require.NoError(t, applyChatResponseFormat(cfg, map[string]any{"type": "json_object"}))
	require.Equal(t, "application/json", cfg.ResponseMIMEType)
	require.Nil(t, cfg.ResponseJsonSchema)
	require.Nil(t, cfg.ResponseSchema)
}

func TestBuildGenerationConfig_DefaultThinkingDisable(t *testing.T) {
	t.Run("gemini25_no_params_disables_thinking", func(t *testing.T) {
		req := &openai.OpenAIRequest{Model: "gemini-2.5-flash"}
		// Need at least one param to trigger buildGenerationConfig (hasParams check)
		temp := float64(0.7)
		req.Temperature = &temp
		cfg := buildGenerationConfig(req, "gemini-2.5-flash")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ThinkingConfig)
		assert.False(t, cfg.ThinkingConfig.IncludeThoughts)
		require.NotNil(t, cfg.ThinkingConfig.ThinkingBudget)
		assert.Equal(t, int32(0), *cfg.ThinkingConfig.ThinkingBudget)
	})

	t.Run("gemini3_no_params_disables_thinking", func(t *testing.T) {
		req := &openai.OpenAIRequest{Model: "gemini-3-flash-preview"}
		temp := float64(0.7)
		req.Temperature = &temp
		cfg := buildGenerationConfig(req, "gemini-3-flash-preview")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ThinkingConfig)
		assert.False(t, cfg.ThinkingConfig.IncludeThoughts)
		assert.Equal(t, genai.ThinkingLevelMinimal, cfg.ThinkingConfig.ThinkingLevel)
	})

	t.Run("non_thinking_model_no_thinking_config", func(t *testing.T) {
		req := &openai.OpenAIRequest{Model: "gemini-2.0-flash"}
		temp := float64(0.7)
		req.Temperature = &temp
		cfg := buildGenerationConfig(req, "gemini-2.0-flash")
		require.NotNil(t, cfg)
		assert.Nil(t, cfg.ThinkingConfig)
	})

	t.Run("gemini_image_model_no_thinking_config", func(t *testing.T) {
		req := &openai.OpenAIRequest{Model: "gemini-2.5-flash-image"}
		temp := float64(0.7)
		req.Temperature = &temp
		cfg := buildGenerationConfig(req, "gemini-2.5-flash-image")
		require.NotNil(t, cfg)
		assert.Nil(t, cfg.ThinkingConfig)
	})

	t.Run("explicit_reasoning_effort_overrides_default", func(t *testing.T) {
		req := &openai.OpenAIRequest{
			Model:           "gemini-2.5-flash",
			ReasoningEffort: "high",
		}
		cfg := buildGenerationConfig(req, "gemini-2.5-flash")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ThinkingConfig)
		assert.False(t, cfg.ThinkingConfig.IncludeThoughts)
		require.NotNil(t, cfg.ThinkingConfig.ThinkingBudget)
		assert.Equal(t, int32(24576), *cfg.ThinkingConfig.ThinkingBudget)
	})

	t.Run("gemini25pro_no_params_uses_dynamic_thinking", func(t *testing.T) {
		// gemini-2.5-pro cannot have budget=0; uses dynamic (-1) as default
		req := &openai.OpenAIRequest{Model: "gemini-2.5-pro"}
		temp := float64(0.7)
		req.Temperature = &temp
		cfg := buildGenerationConfig(req, "gemini-2.5-pro")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ThinkingConfig, "gemini-2.5-pro: must set dynamic ThinkingConfig")
		require.NotNil(t, cfg.ThinkingConfig.ThinkingBudget)
		assert.Equal(t, int32(-1), *cfg.ThinkingConfig.ThinkingBudget, "must use dynamic (-1) budget")
	})

	t.Run("extra_body_thinking_config_takes_priority", func(t *testing.T) {
		// extra_body.thinking_config has highest priority over reasoning_effort
		req := &openai.OpenAIRequest{
			Model:           "gemini-2.5-flash",
			ReasoningEffort: "low",
			ExtraBody: map[string]interface{}{
				"thinking_config": map[string]interface{}{
					"thinking_budget":  float64(20000),
					"include_thoughts": true,
				},
			},
		}
		cfg := buildGenerationConfig(req, "gemini-2.5-flash")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ThinkingConfig)
		assert.True(t, cfg.ThinkingConfig.IncludeThoughts)
		require.NotNil(t, cfg.ThinkingConfig.ThinkingBudget)
		assert.Equal(t, int32(20000), *cfg.ThinkingConfig.ThinkingBudget)
	})

	t.Run("extra_body_thinking_config_gemini3_level", func(t *testing.T) {
		req := &openai.OpenAIRequest{
			Model: "gemini-3.1-pro-preview",
			ExtraBody: map[string]interface{}{
				"thinking_config": map[string]interface{}{
					"thinking_level":   "high",
					"include_thoughts": true,
				},
			},
		}
		cfg := buildGenerationConfig(req, "gemini-3.1-pro-preview")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ThinkingConfig)
		assert.True(t, cfg.ThinkingConfig.IncludeThoughts)
		assert.Equal(t, genai.ThinkingLevelHigh, cfg.ThinkingConfig.ThinkingLevel)
	})
}

// TestBuildGenerationConfig_ThinkingSourcePrecedence: a top-level field (where the
// OpenAI SDKs put extra_body keys) wins over a literal extra_body object.
func TestBuildGenerationConfig_ThinkingSourcePrecedence(t *testing.T) {
	for _, req := range []*openai.OpenAIRequest{
		{GeminiThinkingOptions: openai.GeminiThinkingOptions{ThinkingLevel: "high"}, ExtraBody: map[string]interface{}{"thinking_level": "minimal"}},
		{
			GeminiThinkingOptions: openai.GeminiThinkingOptions{ThinkingConfig: map[string]interface{}{"thinking_level": "high"}},
			ExtraBody:             map[string]interface{}{"thinking_config": map[string]interface{}{"thinking_level": "minimal"}},
		},
	} {
		cfg := buildGenerationConfig(req, "gemini-3-flash-preview")
		require.NotNil(t, cfg.ThinkingConfig)
		assert.Equal(t, genai.ThinkingLevelHigh, cfg.ThinkingConfig.ThinkingLevel)
	}
}

// TestBuildGenerationConfig_ThinkingRulesShared pins that every thinking source
// (reasoning_effort, the shorthands, a native thinking_config, top level or
// extra_body) resolves by the same rules on every non-profiled Gemini model:
// level names in any case or Gemini's enum spelling, xhigh/max as high, a budget
// on a level-based model as the level of the same depth and vice versa, and never
// a zero budget gemini-2.5-pro would reject.
func TestBuildGenerationConfig_ThinkingRulesShared(t *testing.T) {
	budget := func(v int32) *int32 { return &v }
	tests := []struct {
		name   string
		model  string
		body   string
		level  genai.ThinkingLevel
		budget *int32
	}{
		{name: "2.5-pro unknown effort is dynamic, capped", model: "gemini-2.5-pro",
			body: `{"max_tokens":1000,"extra_body":{"reasoning_effort":"auto"}}`, budget: budget(500)},
		{name: "2.5-pro xhigh is high", model: "gemini-2.5-pro",
			body: `{"extra_body":{"reasoning_effort":"xhigh"}}`, budget: budget(24576)},
		{name: "2.5-flash extra_body budget", model: "gemini-2.5-flash",
			body: `{"extra_body":{"thinking_budget":2048}}`, budget: budget(2048)},
		{name: "2.5-flash level becomes its budget", model: "gemini-2.5-flash",
			body: `{"extra_body":{"thinking_level":"medium"}}`, budget: budget(8192)},
		{name: "2.5-pro level none keeps thinking on", model: "gemini-2.5-pro",
			body: `{"thinking_level":"none"}`, budget: budget(-1)},
		{name: "2.5 image model gets no budget from a level", model: "gemini-2.5-flash-image",
			body: `{"extra_body":{"thinking_level":"high"}}`},
		{name: "3-pro upper-case level", model: "gemini-3-pro-preview",
			body: `{"thinking_level":"HIGH"}`, level: genai.ThinkingLevelHigh},
		{name: "3-pro Gemini enum spelling in thinkingConfig", model: "gemini-3-pro-preview",
			body: `{"thinkingConfig":{"thinkingLevel":"THINKING_LEVEL_HIGH"}}`, level: genai.ThinkingLevelHigh},
		{name: "3-pro xhigh effort", model: "gemini-3-pro-preview",
			body: `{"reasoning_effort":"xhigh"}`, level: genai.ThinkingLevelHigh},
		{name: "3-pro budget becomes its level", model: "gemini-3-pro-preview",
			body: `{"extra_body":{"thinking_budget":24576}}`, level: genai.ThinkingLevelHigh},
		{name: "3-flash budget becomes its level", model: "gemini-3-flash-preview",
			body: `{"thinking_config":{"thinkingBudget":6000}}`, level: genai.ThinkingLevelMedium},
		{name: "3-flash dynamic budget leaves the level to the model", model: "gemini-3-flash-preview",
			body: `{"thinking_budget":-1}`},
		{name: "3-flash level none is its floor, as reasoning_effort none", model: "gemini-3-flash-preview",
			body: `{"thinking_level":"none"}`, level: genai.ThinkingLevelMinimal},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var req openai.OpenAIRequest
			require.NoError(t, json.Unmarshal([]byte(tt.body), &req))
			cfg := buildGenerationConfig(&req, tt.model)
			require.NotNil(t, cfg)
			require.NotNil(t, cfg.ThinkingConfig)
			assert.Equal(t, tt.level, cfg.ThinkingConfig.ThinkingLevel)
			assert.Equal(t, tt.budget, cfg.ThinkingConfig.ThinkingBudget)
		})
	}
}

// TestBuildGenerationConfig_UnusableThinkingConfigKeepsDefault pins that a thinking
// source which sets nothing (an empty object, a budget that is not a number) counts
// as absent: the next source or the default decides, and a 2.5 model is not left
// thinking on its own under an empty ThinkingConfig.
func TestBuildGenerationConfig_UnusableThinkingConfigKeepsDefault(t *testing.T) {
	budget := func(v int32) *int32 { return &v }
	tests := []struct {
		name            string
		model           string
		body            string
		level           genai.ThinkingLevel
		budget          *int32
		includeThoughts bool
	}{
		{name: "string extra_body.thinking_budget", model: "gemini-2.5-flash",
			body: `{"extra_body":{"thinking_budget":"1024"}}`, budget: budget(0)},
		{name: "string top-level thinking_budget", model: "gemini-2.5-flash",
			body: `{"thinking_budget":"1024"}`, budget: budget(0)},
		{name: "empty thinking_config", model: "gemini-2.5-flash",
			body: `{"thinking_config":{}}`, budget: budget(0)},
		{name: "empty extra_body thinkingConfig", model: "gemini-2.5-flash",
			body: `{"extra_body":{"thinkingConfig":{}}}`, budget: budget(0)},
		{name: "string budget inside thinking_config", model: "gemini-3-flash-preview",
			body: `{"thinking_config":{"thinking_budget":"high"}}`, level: genai.ThinkingLevelMinimal},
		{name: "empty config falls through to reasoning_effort", model: "gemini-2.5-flash",
			body: `{"thinking_config":{},"reasoning_effort":"medium"}`, budget: budget(8192)},
		{name: "empty top-level config, usable one in extra_body", model: "gemini-2.5-flash",
			body: `{"thinking_config":{},"extra_body":{"thinking_config":{"thinking_budget":2048}}}`, budget: budget(2048)},
		// include_thoughts alone asks for thinking at the model's own depth.
		{name: "include_thoughts alone", model: "gemini-2.5-flash",
			body: `{"thinking_config":{"include_thoughts":true}}`, includeThoughts: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var req openai.OpenAIRequest
			require.NoError(t, json.Unmarshal([]byte(tt.body), &req))
			cfg := buildGenerationConfig(&req, tt.model)
			require.NotNil(t, cfg)
			require.NotNil(t, cfg.ThinkingConfig)
			assert.Equal(t, tt.level, cfg.ThinkingConfig.ThinkingLevel)
			assert.Equal(t, tt.budget, cfg.ThinkingConfig.ThinkingBudget)
			assert.Equal(t, tt.includeThoughts, cfg.ThinkingConfig.IncludeThoughts)
		})
	}
}

// A Gemini model with no known thinking settings still gets the Gemini 2.5 budgets,
// with a warning whichever parameter asked for thinking.
func TestUnknownGeminiThinkingBudgetIsLogged(t *testing.T) {
	previous := slog.Default()
	t.Cleanup(func() { slog.SetDefault(previous) })
	for _, tt := range []struct {
		model, params string
		budget        int32
		logged        bool
	}{
		{"gemini-5-unknown", `"reasoning_effort": "low"`, 1024, true},
		{"gemini-5-unknown", `"thinking": {"type": "enabled", "budget_tokens": 3000}`, 3000, true},
		{"gemini-2.5-flash", `"reasoning_effort": "low"`, 1024, false},
		{"other-model", `"reasoning_effort": "low"`, 1024, false},
	} {
		var logs bytes.Buffer
		slog.SetDefault(slog.New(slog.NewTextHandler(&logs, nil)))
		var req openai.OpenAIRequest
		require.NoError(t, json.Unmarshal([]byte("{"+tt.params+"}"), &req))
		cfg := buildGenerationConfig(&req, tt.model)
		require.NotNil(t, cfg.ThinkingConfig.ThinkingBudget)
		assert.Equal(t, tt.budget, *cfg.ThinkingConfig.ThinkingBudget)
		assert.Equal(t, tt.logged, strings.Contains(logs.String(), "model="+tt.model), "%s %s", tt.model, tt.params)
	}
}

// TestReasoningNoneOnModelWithoutThinking pins that disabling thinking on a model
// that has none (Gemini 2.0) sends no ThinkingConfig on every source, where a zero
// budget could be rejected, the same as the Responses API route.
func TestReasoningNoneOnModelWithoutThinking(t *testing.T) {
	for _, body := range []string{
		`{"reasoning_effort":"none"}`,
		`{"reasoning_effort":"disable"}`,
		`{"extra_body":{"reasoning_effort":"none"}}`,
		`{"thinking":{"type":"disabled"}}`,
		`{"max_tokens":100}`,
	} {
		t.Run(body, func(t *testing.T) {
			var req openai.OpenAIRequest
			require.NoError(t, json.Unmarshal([]byte(body), &req))
			cfg := buildGenerationConfig(&req, "gemini-2.0-flash")
			require.NotNil(t, cfg)
			assert.Nil(t, cfg.ThinkingConfig)
		})
	}
	assert.Nil(t, MapReasoningEffortToThinkingConfig("none", "gemini-2.0-flash"))
	assert.Nil(t, DefaultThinkingConfig("gemini-2.0-flash"))
}

func TestApplyExtraBodyToConfig(t *testing.T) {
	t.Run("nil extra_body does nothing", func(t *testing.T) {
		cfg := &genai.GenerationConfig{}
		applyExtraBodyToConfig(cfg, nil, "gemini-2.5-flash")
		// Config should remain empty
		assert.Empty(t, cfg.ResponseModalities)
		assert.Empty(t, cfg.ResponseMIMEType)
	})

	t.Run("with response_modalities in generation_config", func(t *testing.T) {
		cfg := &genai.GenerationConfig{}
		extraBody := map[string]interface{}{
			"generation_config": map[string]interface{}{
				"response_modalities": []interface{}{"TEXT", "IMAGE"},
			},
		}
		applyExtraBodyToConfig(cfg, extraBody, "gemini-2.5-flash")
		assert.Contains(t, cfg.ResponseModalities, genai.Modality("TEXT"))
		assert.Contains(t, cfg.ResponseModalities, genai.Modality("IMAGE"))
	})

	t.Run("with image_config in generation_config", func(t *testing.T) {
		cfg := &genai.GenerationConfig{}
		extraBody := map[string]interface{}{
			"generation_config": map[string]interface{}{
				"image_config": map[string]interface{}{
					"aspectRatio": "1:1",
					"imageSize":   "1K",
				},
			},
		}
		imageConfig := applyExtraBodyToConfig(cfg, extraBody, "gemini-3.1-flash-image-preview")
		require.NotNil(t, imageConfig)
		assert.Equal(t, "1:1", imageConfig.AspectRatio)
		assert.Equal(t, "1K", imageConfig.ImageSize)
	})

	t.Run("with top-level modalities uppercased", func(t *testing.T) {
		cfg := &genai.GenerationConfig{}
		extraBody := map[string]interface{}{
			"modalities": []interface{}{"text", "audio"},
		}
		applyExtraBodyToConfig(cfg, extraBody, "gemini-2.5-flash")
		assert.Contains(t, cfg.ResponseModalities, genai.Modality("TEXT"))
		assert.Contains(t, cfg.ResponseModalities, genai.Modality("AUDIO"))
	})

	t.Run("with generation_config fields", func(t *testing.T) {
		cfg := &genai.GenerationConfig{}
		extraBody := map[string]interface{}{
			"generation_config": map[string]interface{}{
				"top_k":              float64(40),
				"seed":               float64(42),
				"temperature":        float64(0.7),
				"response_mime_type": "application/json",
			},
		}
		applyExtraBodyToConfig(cfg, extraBody, "gemini-2.5-flash")
		require.NotNil(t, cfg.TopK)
		assert.Equal(t, float32(40), *cfg.TopK)
		require.NotNil(t, cfg.Seed)
		assert.Equal(t, int32(42), *cfg.Seed)
		require.NotNil(t, cfg.Temperature)
		assert.Equal(t, float32(0.7), *cfg.Temperature)
		assert.Equal(t, "application/json", cfg.ResponseMIMEType)
	})

	t.Run("response_mime_type skipped for image models", func(t *testing.T) {
		cfg := &genai.GenerationConfig{}
		extraBody := map[string]interface{}{
			"generation_config": map[string]interface{}{
				"response_mime_type": "application/json",
			},
		}
		applyExtraBodyToConfig(cfg, extraBody, "imagen-3.0-generate-001")
		assert.Empty(t, cfg.ResponseMIMEType)
	})
}

func TestBuildGenerationConfigTopLevelImageConfig(t *testing.T) {
	t.Run("with snake case image_config", func(t *testing.T) {
		req := &openai.OpenAIRequest{
			Model: "gemini-3.1-flash-image",
			ImageConfigSnake: map[string]interface{}{
				"aspect_ratio": "3:4",
				"image_size":   "2K",
			},
		}

		cfg := buildGenerationConfig(req, "gemini-3.1-flash-image")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ImageConfig)
		assert.Equal(t, "3:4", cfg.ImageConfig.AspectRatio)
		assert.Equal(t, "2K", cfg.ImageConfig.ImageSize)
	})

	t.Run("top-level scalar fields override image_config", func(t *testing.T) {
		req := &openai.OpenAIRequest{
			Model: "gemini-3.1-flash-image",
			ImageConfigSnake: map[string]interface{}{
				"aspect_ratio": "1:1",
				"image_size":   "1K",
			},
			AspectRatioSnake: "3:4",
			ImageSizeSnake:   "2K",
		}

		cfg := buildGenerationConfig(req, "gemini-3.1-flash-image")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ImageConfig)
		assert.Equal(t, "3:4", cfg.ImageConfig.AspectRatio)
		assert.Equal(t, "2K", cfg.ImageConfig.ImageSize)
	})

	t.Run("top-level image_config overrides extra_body image_config", func(t *testing.T) {
		req := &openai.OpenAIRequest{
			Model: "gemini-3.1-flash-image",
			ExtraBody: map[string]interface{}{
				"generation_config": map[string]interface{}{
					"image_config": map[string]interface{}{
						"aspect_ratio": "1:1",
						"image_size":   "1K",
					},
				},
			},
			ImageConfigSnake: map[string]interface{}{
				"aspect_ratio": "3:4",
				"image_size":   "2K",
			},
		}

		cfg := buildGenerationConfig(req, "gemini-3.1-flash-image")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ImageConfig)
		assert.Equal(t, "3:4", cfg.ImageConfig.AspectRatio)
		assert.Equal(t, "2K", cfg.ImageConfig.ImageSize)
	})

	t.Run("top-level scalar field merges with extra_body image_config instead of clobbering it", func(t *testing.T) {
		req := &openai.OpenAIRequest{
			Model: "gemini-3.1-flash-image",
			ExtraBody: map[string]interface{}{
				"generation_config": map[string]interface{}{
					"image_config": map[string]interface{}{
						"image_size": "2K",
					},
				},
			},
			AspectRatioSnake: "3:4",
		}

		cfg := buildGenerationConfig(req, "gemini-3.1-flash-image")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ImageConfig)
		assert.Equal(t, "3:4", cfg.ImageConfig.AspectRatio)
		assert.Equal(t, "2K", cfg.ImageConfig.ImageSize, "top-level aspect_ratio must not drop extra_body image_size")
	})

	t.Run("scalar override wins over mixed-case key already in image_config map", func(t *testing.T) {
		req := &openai.OpenAIRequest{
			Model: "gemini-3.1-flash-image",
			ImageConfigSnake: map[string]interface{}{
				"aspectRatio": "1:1",
			},
			AspectRatioSnake: "3:4",
		}

		cfg := buildGenerationConfig(req, "gemini-3.1-flash-image")
		require.NotNil(t, cfg)
		require.NotNil(t, cfg.ImageConfig)
		assert.Equal(t, "3:4", cfg.ImageConfig.AspectRatio)
	})
}

func TestMapAudioParam(t *testing.T) {
	t.Run("nil param returns nil", func(t *testing.T) {
		result := mapAudioParam(nil)
		assert.Nil(t, result)
	})

	t.Run("non-map param returns nil", func(t *testing.T) {
		result := mapAudioParam("invalid")
		assert.Nil(t, result)
	})

	t.Run("valid param with voice", func(t *testing.T) {
		param := map[string]interface{}{
			"voice":  "alloy",
			"format": "wav",
		}
		result := mapAudioParam(param)
		require.NotNil(t, result)
		require.NotNil(t, result.VoiceConfig)
		require.NotNil(t, result.VoiceConfig.PrebuiltVoiceConfig)
		assert.Equal(t, "alloy", result.VoiceConfig.PrebuiltVoiceConfig.VoiceName)
	})

	t.Run("empty voice does not set VoiceConfig", func(t *testing.T) {
		param := map[string]interface{}{
			"voice":  "",
			"format": "wav",
		}
		result := mapAudioParam(param)
		require.NotNil(t, result)
		assert.Nil(t, result.VoiceConfig)
	})

	t.Run("no voice key does not set VoiceConfig", func(t *testing.T) {
		param := map[string]interface{}{
			"format": "wav",
		}
		result := mapAudioParam(param)
		require.NotNil(t, result)
		assert.Nil(t, result.VoiceConfig)
	})
}
