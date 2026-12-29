package openai

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// helper: unmarshal body into map for assertions
func bodyToMap(t *testing.T, body []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatalf("failed to unmarshal body: %v", err)
	}
	return m
}

func makeBody(t *testing.T, fields map[string]any) []byte {
	t.Helper()
	b, err := json.Marshal(fields)
	if err != nil {
		t.Fatalf("failed to marshal body: %v", err)
	}
	return b
}

// --- matchModelFamily tests ---

func TestMatchModelFamily(t *testing.T) {
	tests := []struct {
		modelID string
		family  string
		want    bool
	}{
		// Exact match
		{"o1", "o1", true},
		{"o3", "o3", true},
		{"gpt-5", "gpt-5", true},

		// Dash-separated variants
		{"o1-mini", "o1", true},
		{"o1-preview", "o1", true},
		{"o1-preview-2024-12-17", "o1", true},
		{"o1-pro", "o1", true},
		{"o3-mini", "o3", true},
		{"o3-pro", "o3", true},
		{"gpt-5-mini", "gpt-5", true},
		{"gpt-5-nano", "gpt-5", true},

		// Dot-separated variants
		{"gpt-5.1", "gpt-5", true},
		{"gpt-5.2", "gpt-5", true},

		// Provider prefix with slash
		{"openai/gpt-5", "gpt-5", true},
		{"openai/o1-mini", "o1", true},
		{"openai/o3-pro", "o3", true},
		{"vertex/gpt-5-mini", "gpt-5", true},

		// Provider prefix with colon
		{"openai:gpt-5", "gpt-5", true},
		{"openai:o3-mini", "o3", true},

		// Suffix _chat / -chat
		{"gpt-5_chat", "gpt-5", true},
		{"gpt-5-chat", "gpt-5", true},
		{"o1_chat", "o1", true},
		{"o3-mini_chat", "o3", true},

		// Combined prefix + suffix
		{"openai/gpt-5_chat", "gpt-5", true},
		{"openai:o1-mini_chat", "o1", true},

		// Case insensitive
		{"GPT-5", "gpt-5", true},
		{"O1-Mini", "o1", true},
		{"OpenAI/GPT-5", "gpt-5", true},

		// Should NOT match
		{"o1", "o3", false},
		{"o3", "o1", false},
		{"gpt-4o", "gpt-5", false},
		{"o10-something", "o1", false},      // "o10" != "o1-..."
		{"not-o1-model", "o1", false},       // doesn't start with "o1"
		{"my-gpt-5-custom", "gpt-5", false}, // doesn't start with "gpt-5"
		{"gpt-50", "gpt-5", false},          // "gpt-50" != "gpt-5-..."
		{"openai/gpt-4o", "gpt-5", false},
	}

	for _, tt := range tests {
		t.Run(tt.modelID+"_in_"+tt.family, func(t *testing.T) {
			got := matchModelFamily(tt.modelID, tt.family)
			if got != tt.want {
				t.Errorf("matchModelFamily(%q, %q) = %v, want %v", tt.modelID, tt.family, got, tt.want)
			}
		})
	}
}

// --- UpdateJSONField tests ---

func TestUpdateJSONField_RenameKey(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":      "test",
		"max_tokens": 100,
	})

	mapping := ModelParamsMapping{
		KeysToReplace: map[string]string{"max_tokens": "max_completion_tokens"},
	}

	result := bodyToMap(t, UpdateJSONField(body, mapping))

	if _, ok := result["max_tokens"]; ok {
		t.Error("max_tokens should have been removed")
	}
	if v, ok := result["max_completion_tokens"]; !ok || v != float64(100) {
		t.Errorf("max_completion_tokens = %v, want 100", v)
	}
}

func TestUpdateJSONField_NoOverwriteExistingKey(t *testing.T) {
	// If both max_tokens and max_completion_tokens are present,
	// the explicit max_completion_tokens should be preserved.
	body := makeBody(t, map[string]any{
		"model":                 "test",
		"max_tokens":            100,
		"max_completion_tokens": 200,
	})

	mapping := ModelParamsMapping{
		KeysToReplace: map[string]string{"max_tokens": "max_completion_tokens"},
	}

	result := bodyToMap(t, UpdateJSONField(body, mapping))

	if _, ok := result["max_tokens"]; ok {
		t.Error("max_tokens should have been removed")
	}
	if v := result["max_completion_tokens"]; v != float64(200) {
		t.Errorf("max_completion_tokens = %v, want 200 (should keep explicit value)", v)
	}
}

func TestUpdateJSONField_RemoveKeys(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":       "test",
		"temperature": 0.7,
		"top_p":       0.9,
		"messages":    []any{},
	})

	mapping := ModelParamsMapping{
		KeysToRemove: []string{"temperature", "top_p"},
	}

	result := bodyToMap(t, UpdateJSONField(body, mapping))

	if _, ok := result["temperature"]; ok {
		t.Error("temperature should have been removed")
	}
	if _, ok := result["top_p"]; ok {
		t.Error("top_p should have been removed")
	}
	if _, ok := result["messages"]; !ok {
		t.Error("messages should be preserved")
	}
}

func TestUpdateJSONField_InvalidJSON(t *testing.T) {
	body := []byte(`not valid json`)
	mapping := ModelParamsMapping{
		KeysToRemove: []string{"temperature"},
	}

	result := UpdateJSONField(body, mapping)
	if string(result) != string(body) {
		t.Error("invalid JSON should return original body unchanged")
	}
}

func TestUpdateJSONField_NoMatchingKeys(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":    "test",
		"messages": []any{},
	})

	mapping := ModelParamsMapping{
		KeysToReplace: map[string]string{"max_tokens": "max_completion_tokens"},
		KeysToRemove:  []string{"temperature", "top_p"},
	}

	result := bodyToMap(t, UpdateJSONField(body, mapping))

	if result["model"] != "test" {
		t.Error("model should be unchanged")
	}
}

// --- ReplaceBodyParam integration tests ---

func TestReplaceBodyParam_O1(t *testing.T) {
	models := []string{"o1", "o1-mini", "o1-preview", "o1-preview-2024-12-17", "o1-pro"}

	for _, model := range models {
		t.Run(model, func(t *testing.T) {
			body := makeBody(t, map[string]any{
				"model":             model,
				"max_tokens":        1000,
				"temperature":       0.7,
				"top_p":             0.9,
				"frequency_penalty": 0.5,
				"presence_penalty":  0.5,
				"logprobs":          true,
				"top_logprobs":      5,
				"messages":          []any{},
			})

			result := bodyToMap(t, ReplaceBodyParam(model, body))

			// Should be renamed
			if _, ok := result["max_tokens"]; ok {
				t.Error("max_tokens should be renamed to max_completion_tokens")
			}
			if v := result["max_completion_tokens"]; v != float64(1000) {
				t.Errorf("max_completion_tokens = %v, want 1000", v)
			}

			// Should be removed
			for _, key := range []string{"temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs", "top_logprobs"} {
				if _, ok := result[key]; ok {
					t.Errorf("%s should be removed for o1 models", key)
				}
			}

			// Should be preserved
			if _, ok := result["messages"]; !ok {
				t.Error("messages should be preserved")
			}
		})
	}
}

func TestReplaceBodyParam_O3(t *testing.T) {
	models := []string{"o3", "o3-mini", "o3-pro"}

	for _, model := range models {
		t.Run(model, func(t *testing.T) {
			body := makeBody(t, map[string]any{
				"model":             model,
				"max_tokens":        1000,
				"temperature":       0.7,
				"top_p":             0.9,
				"frequency_penalty": 0.5,
				"reasoning_effort":  "high",
				"messages":          []any{},
			})

			result := bodyToMap(t, ReplaceBodyParam(model, body))

			// Should be renamed
			if _, ok := result["max_tokens"]; ok {
				t.Error("max_tokens should be renamed")
			}
			if v := result["max_completion_tokens"]; v != float64(1000) {
				t.Errorf("max_completion_tokens = %v, want 1000", v)
			}

			// Should be removed
			if _, ok := result["temperature"]; ok {
				t.Error("temperature should be removed for o3")
			}
			if _, ok := result["top_p"]; ok {
				t.Error("top_p should be removed for o3")
			}

			// o3 also rejects frequency_penalty, presence_penalty, logprobs
			for _, key := range []string{"frequency_penalty"} {
				if _, ok := result[key]; ok {
					t.Errorf("%s should be removed for o3", key)
				}
			}
			// Should be preserved
			if _, ok := result["reasoning_effort"]; !ok {
				t.Error("reasoning_effort should be preserved for o3")
			}
		})
	}
}

func TestReplaceBodyParam_O4(t *testing.T) {
	models := []string{"o4-mini", "o4"}

	for _, model := range models {
		t.Run(model, func(t *testing.T) {
			body := makeBody(t, map[string]any{
				"model":             model,
				"max_tokens":        1000,
				"temperature":       0.7,
				"top_p":             0.9,
				"frequency_penalty": 0.5,
				"presence_penalty":  0.3,
				"logprobs":          true,
				"top_logprobs":      5,
				"reasoning_effort":  "high",
				"messages":          []any{},
			})

			result := bodyToMap(t, ReplaceBodyParam(model, body))

			// Should be renamed
			if _, ok := result["max_tokens"]; ok {
				t.Error("max_tokens should be renamed")
			}
			if v := result["max_completion_tokens"]; v != float64(1000) {
				t.Errorf("max_completion_tokens = %v, want 1000", v)
			}

			// Should be removed
			for _, key := range []string{"temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs", "top_logprobs"} {
				if _, ok := result[key]; ok {
					t.Errorf("%s should be removed for o4", key)
				}
			}

			// Should be preserved
			if _, ok := result["reasoning_effort"]; !ok {
				t.Error("reasoning_effort should be preserved for o4")
			}
		})
	}
}

func TestReplaceBodyParam_GPT5(t *testing.T) {
	models := []string{"gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.1", "gpt-5.2"}

	for _, model := range models {
		t.Run(model, func(t *testing.T) {
			body := makeBody(t, map[string]any{
				"model":            model,
				"max_tokens":       500,
				"temperature":      0.5,
				"top_p":            0.8,
				"reasoning_effort": "low",
				"messages":         []any{},
			})

			result := bodyToMap(t, ReplaceBodyParam(model, body))

			if _, ok := result["max_tokens"]; ok {
				t.Error("max_tokens should be renamed")
			}
			if v := result["max_completion_tokens"]; v != float64(500) {
				t.Errorf("max_completion_tokens = %v, want 500", v)
			}
			if _, ok := result["temperature"]; ok {
				t.Error("temperature should be removed for gpt-5")
			}
			if _, ok := result["top_p"]; ok {
				t.Error("top_p should be removed for gpt-5")
			}
		})
	}
}

// TestReplaceBodyParam_SamplingWithReasoningOff pins the OpenAI contract: sampling
// params are accepted only while reasoning is off, i.e.
// reasoning_effort "none" on a model that supports it or, with no effort set, a model
// whose default is "none" (GPT-5.1 to 5.4; 5.5+ default to "medium"). With reasoning on
// they are still dropped, as OpenAI would return 400. logprobs/top_logprobs are always dropped.
func TestReplaceBodyParam_SamplingWithReasoningOff(t *testing.T) {
	sampling := []string{"temperature", "top_p", "frequency_penalty", "presence_penalty"}
	tests := []struct {
		model  string
		effort any // nil: field absent
		keep   bool
	}{
		{"gpt-5.6-luna", "none", true},
		{"gpt-5.6-terra", "none", true},
		{"openai/gpt-5.6-sol", "none", true},
		{"gpt-5.5", "none", true},
		{"gpt-5.4", "none", true},
		{"gpt-5.1", "none", true},
		{"gpt-5.6-luna", nil, false},
		{"gpt-5.5", nil, false},
		{"gpt-5.10", nil, false},
		{"gpt-5.4", nil, true},
		{"gpt-5.4-mini", nil, true},
		{"gpt-5.2", nil, true},
		{"gpt-5.1", nil, true},
		{"gpt-5.6-luna", "low", false},
		{"gpt-5.6-luna", "medium", false},
		{"gpt-5.6-luna", "high", false},
		{"gpt-5.4", "low", false},
		{"gpt-5.1", "minimal", false},
		{"gpt-5.4", "", true},
		{"gpt-5.6-luna", "", false},
		{"gpt-5.4", 0, false},
		{"gpt-5", "none", false},
		{"gpt-5-mini", nil, false},
		{"gpt-5.4-pro", "none", false},
		{"gpt-5.3-codex", "none", false},
		{"gpt-5.3-chat", "none", false},
		{"gpt-6-sol", "none", true},
		{"openai/gpt-6-luna", "none", true},
		{"gpt-6-sol", nil, false},
		{"gpt-6-luna", "high", false},
		{"gpt-6-astra", "none", false},
		{"o3", "none", false},
		{"o4-mini", nil, false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s/%v", tt.model, tt.effort), func(t *testing.T) {
			fields := map[string]any{
				"model":             tt.model,
				"max_tokens":        100,
				"temperature":       0.2,
				"top_p":             0.5,
				"frequency_penalty": 0.1,
				"presence_penalty":  0.1,
				"logprobs":          true,
				"top_logprobs":      2,
				"messages":          []any{},
			}
			if tt.effort != nil {
				fields["reasoning_effort"] = tt.effort
			}

			result := bodyToMap(t, ReplaceBodyParam(tt.model, makeBody(t, fields)))

			assert.NotContains(t, result, "max_tokens")
			assert.EqualValues(t, 100, result["max_completion_tokens"])
			assert.EqualValues(t, tt.effort, result["reasoning_effort"], "reasoning_effort must pass through as sent")
			assert.NotContains(t, result, "logprobs")
			assert.NotContains(t, result, "top_logprobs")
			for _, key := range sampling {
				if tt.keep {
					assert.EqualValues(t, fields[key], result[key], key)
				} else {
					assert.NotContains(t, result, key)
				}
			}
		})
	}
}

// TestReplaceResponsesBodyParam_SamplingWithReasoningOff pins the same contract on the
// Responses API, where the effort is reasoning.effort and logprobs are requested via include.
func TestReplaceResponsesBodyParam_SamplingWithReasoningOff(t *testing.T) {
	tests := []struct {
		model     string
		reasoning string // raw JSON for "reasoning", "" when absent
		keep      bool
	}{
		{"gpt-5.6-luna", `{"effort":"none"}`, true},
		{"gpt-5.6-terra", `{"effort":"none","summary":"auto"}`, true},
		{"gpt-5.5", `{"effort":"none"}`, true},
		{"gpt-6-sol", `{"effort":"none"}`, true},
		{"gpt-5.4", ``, true},
		{"gpt-5.1", `{}`, true},
		{"gpt-5.4", `null`, true},
		{"gpt-5.6-luna", ``, false},
		{"gpt-5.6-luna", `{"effort":"low"}`, false},
		{"gpt-5.6-luna", `{}`, false},
		{"gpt-5.4", `{"effort":"medium"}`, false},
		{"gpt-6-sol", ``, false},
		{"gpt-6-astra", `{"effort":"none"}`, false},
		{"gpt-5", `{"effort":"minimal"}`, false},
		{"gpt-5.3-codex", `{"effort":"none"}`, false},
		{"gpt-5.3-chat", ``, false},
		{"o3", ``, false},
	}
	for _, tt := range tests {
		t.Run(tt.model+"/"+tt.reasoning, func(t *testing.T) {
			body := `{"model":"` + tt.model + `","input":"hi","temperature":0.2,"top_p":0.5,"top_logprobs":2,` +
				`"include":["message.output_text.logprobs","reasoning.encrypted_content"]`
			if tt.reasoning != "" {
				body += `,"reasoning":` + tt.reasoning
			}
			body += `}`

			result := ReplaceResponsesBodyParam(tt.model, []byte(body))

			if tt.keep {
				assert.Equal(t, body, string(result))
				return
			}
			got := bodyToMap(t, result)
			for _, key := range []string{"temperature", "top_p", "top_logprobs"} {
				assert.NotContains(t, got, key)
			}
			assert.Equal(t, []any{"reasoning.encrypted_content"}, got["include"])
			assert.Equal(t, "hi", got["input"])
		})
	}
}

func TestReplaceBodyParam_UnknownModel_NoChanges(t *testing.T) {
	models := []string{"gpt-4o", "gpt-4o-mini", "claude-opus-4-1", "gemini-2.5-flash", "deepseek-v3"}

	for _, model := range models {
		t.Run(model, func(t *testing.T) {
			body := makeBody(t, map[string]any{
				"model":       model,
				"max_tokens":  1000,
				"temperature": 0.7,
				"top_p":       0.9,
				"messages":    []any{},
			})

			result := bodyToMap(t, ReplaceBodyParam(model, body))

			// Nothing should be changed
			if _, ok := result["max_tokens"]; !ok {
				t.Error("max_tokens should be preserved for regular models")
			}
			if _, ok := result["temperature"]; !ok {
				t.Error("temperature should be preserved for regular models")
			}
			if _, ok := result["top_p"]; !ok {
				t.Error("top_p should be preserved for regular models")
			}
		})
	}
}

func TestReplaceBodyParam_FalsePositives(t *testing.T) {
	// These model names should NOT match any family
	models := []string{"o10-large", "gpt-50-turbo", "not-o1-model", "my-gpt-5-custom", "o3000"}

	for _, model := range models {
		t.Run(model, func(t *testing.T) {
			body := makeBody(t, map[string]any{
				"model":       model,
				"max_tokens":  1000,
				"temperature": 0.7,
			})

			result := bodyToMap(t, ReplaceBodyParam(model, body))

			if _, ok := result["max_tokens"]; !ok {
				t.Errorf("max_tokens should be preserved for %q (should not match any family)", model)
			}
			if _, ok := result["temperature"]; !ok {
				t.Errorf("temperature should be preserved for %q", model)
			}
		})
	}
}

func TestReplaceBodyParam_MaxCompletionTokensAlreadyPresent(t *testing.T) {
	// Client explicitly sets max_completion_tokens AND max_tokens.
	// max_completion_tokens should NOT be overwritten.
	body := makeBody(t, map[string]any{
		"model":                 "o3-mini",
		"max_tokens":            100,
		"max_completion_tokens": 500,
		"messages":              []any{},
	})

	result := bodyToMap(t, ReplaceBodyParam("o3-mini", body))

	if _, ok := result["max_tokens"]; ok {
		t.Error("max_tokens should be removed")
	}
	if v := result["max_completion_tokens"]; v != float64(500) {
		t.Errorf("max_completion_tokens = %v, want 500 (explicit value preserved)", v)
	}
}

// --- extractBaseModelName tests ---

func TestExtractBaseModelName(t *testing.T) {
	tests := []struct {
		input string
		want  string
	}{
		// No transformation needed
		{"gpt-5", "gpt-5"},
		{"o1-mini", "o1-mini"},
		{"o3", "o3"},

		// Slash prefix
		{"openai/gpt-5", "gpt-5"},
		{"openai/o1-mini", "o1-mini"},
		{"vertex/o3-pro", "o3-pro"},
		{"provider/sub/gpt-5", "gpt-5"}, // nested slashes

		// Colon prefix
		{"openai:gpt-5", "gpt-5"},
		{"openai:o3-mini", "o3-mini"},

		// Suffix _chat / -chat
		{"gpt-5_chat", "gpt-5"},
		{"gpt-5-chat", "gpt-5"},
		{"o1_chat", "o1"},
		{"o3-mini_chat", "o3-mini"},

		// Combined
		{"openai/gpt-5_chat", "gpt-5"},
		{"openai:o1-mini_chat", "o1-mini"},

		// Bedrock OpenAI namespace with and without a region/profile prefix
		{"global.openai.gpt-6-luna", "gpt-6-luna"},
		{"us.openai.gpt-5.6-sol", "gpt-5.6-sol"},
		{"eu.openai.gpt-6-astra", "gpt-6-astra"},
		{"openai.gpt-6-luna", "gpt-6-luna"},
		{"openai.gpt-oss-120b-1:0", "gpt-oss-120b"},
		{"openai.gpt-oss-120b-v1:0", "gpt-oss-120b"},
		{"global.openai.gpt-oss-120b-1:0", "gpt-oss-120b"},
		{"bedrock/global.openai.gpt-6-luna", "gpt-6-luna"},

		// Fine-tuned IDs keep their colons: "ft:gpt-3.5-turbo-0125:org-id" must not
		// collapse to the org id.
		{"ft:gpt-3.5-turbo-0125:org-id", "ft:gpt-3.5-turbo-0125:org-id"},
		{"ft:gpt-4:org-id", "ft:gpt-4:org-id"},

		// Case insensitive
		{"GPT-5", "gpt-5"},
		{"O1-Mini", "o1-mini"},
		{"OpenAI/GPT-5", "gpt-5"},
		{"Global.OpenAI.GPT-6-Luna", "gpt-6-luna"},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			got := extractBaseModelName(tt.input)
			if got != tt.want {
				t.Errorf("extractBaseModelName(%q) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

// --- ReplaceBodyParam with provider prefixes ---

func TestReplaceBodyParam_WithProviderPrefixes(t *testing.T) {
	// Models with provider prefixes should still get parameter transformations
	tests := []struct {
		modelID      string
		shouldRemove []string
		shouldRename bool
	}{
		{"openai/o1-mini", []string{"temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs"}, true},
		{"openai:o3-mini", []string{"temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs"}, true},    //
		{"openai/gpt-5_chat", []string{"temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs"}, true}, //
		{"vertex/gpt-5.5", []string{"temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs"}, true},    //
		{"OpenAI/O1-Preview", []string{"temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs"}, true},
	}

	for _, tt := range tests {
		t.Run(tt.modelID, func(t *testing.T) {
			body := makeBody(t, map[string]any{
				"model":             tt.modelID,
				"max_tokens":        1000,
				"temperature":       0.7,
				"top_p":             0.9,
				"frequency_penalty": 0.5,
				"presence_penalty":  0.5,
				"logprobs":          true,
				"messages":          []any{},
			})

			result := bodyToMap(t, ReplaceBodyParam(tt.modelID, body))

			if tt.shouldRename {
				if _, ok := result["max_tokens"]; ok {
					t.Error("max_tokens should be renamed to max_completion_tokens")
				}
				if v := result["max_completion_tokens"]; v != float64(1000) {
					t.Errorf("max_completion_tokens = %v, want 1000", v)
				}
			}

			for _, key := range tt.shouldRemove {
				if _, ok := result[key]; ok {
					t.Errorf("%s should be removed for %s", key, tt.modelID)
				}
			}
		})
	}
}

// --- ReplaceModelInBody tests ---

func TestReplaceModelInBody(t *testing.T) {
	tests := []struct {
		name      string
		body      string
		oldModel  string
		newModel  string
		wantModel string
	}{
		{
			name:      "simple replacement",
			body:      `{"model":"alias","messages":[]}`,
			oldModel:  "alias",
			newModel:  "gpt-4o",
			wantModel: "gpt-4o",
		},
		{
			name:      "with space after colon",
			body:      `{"model": "alias","messages":[]}`,
			oldModel:  "alias",
			newModel:  "gpt-4o",
			wantModel: "gpt-4o",
		},
		{
			name:      "model with special chars",
			body:      `{"model":"my/custom-model:v1","messages":[]}`,
			oldModel:  "my/custom-model:v1",
			newModel:  "gpt-5",
			wantModel: "gpt-5",
		},
		{
			name:      "no match returns unchanged",
			body:      `{"model":"gpt-4o","messages":[]}`,
			oldModel:  "nonexistent",
			newModel:  "gpt-5",
			wantModel: "gpt-4o",
		},
		{
			// json.Marshal never escapes '/', so the fast byte-level path's
			// pattern is `"model":"openai/gpt-5.5"` -- this body encodes the
			// same string with an escaped slash instead (equally valid JSON,
			// e.g. how PHP's json_encode serializes by default). Regression
			// test for the bug where this silently fell through unchanged,
			// forwarding the client alias instead of the real model name and
			// getting a 400 from the upstream ("model not found").
			name:      "escaped forward slash falls back to parse",
			body:      `{"model":"openai\/gpt-5.5","messages":[]}`,
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "escaped forward slash, no match, falls back and returns unchanged",
			body:      `{"model":"openai\/gpt-5.5","messages":[]}`,
			oldModel:  "nonexistent",
			newModel:  "gpt-5.5",
			wantModel: "openai/gpt-5.5",
		},
		{
			name:      "unicode-escaped slash, lowercase hex",
			body:      "{\"model\":\"openai\\u002fgpt-5.5\",\"messages\":[]}",
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "unicode-escaped slash, uppercase hex",
			body:      "{\"model\":\"openai\\u002Fgpt-5.5\",\"messages\":[]}",
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			// g is 'g' -- an escape that has nothing to do with the slash,
			// placed elsewhere in the value, still equally valid JSON for the
			// same string.
			name:      "unrelated unicode escape inside the value",
			body:      "{\"model\":\"openai/\\u0067pt-5.5\",\"messages\":[]}",
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "space before the colon",
			body:      `{"model" :"openai/gpt-5.5","messages":[]}`,
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "space on both sides of the colon",
			body:      `{"model" : "openai/gpt-5.5","messages":[]}`,
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "two or more spaces after the colon",
			body:      `{"model":   "openai/gpt-5.5","messages":[]}`,
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "tab after the colon",
			body:      "{\"model\":\t\"openai/gpt-5.5\",\"messages\":[]}",
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "newline after the colon",
			body:      "{\"model\":\n  \"openai/gpt-5.5\",\"messages\":[]}",
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "CRLF after the colon",
			body:      "{\"model\":\r\n\"openai/gpt-5.5\",\"messages\":[]}",
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			name:      "unicode escape in the key itself",
			body:      "{\"\\u006dodel\":\"openai/gpt-5.5\",\"messages\":[]}",
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			// Duplicate top-level keys aren't valid per a strict reading of the
			// JSON spec, but every real-world parser (including encoding/json's
			// map decoding) resolves it last-value-wins -- worth pinning down
			// explicitly since the fallback's re-encode naturally collapses the
			// duplicate into a single key either way.
			name:      "duplicate model key, last copy escaped",
			body:      `{"model":"openai/gpt-5.5","messages":[],"model":"openai\/gpt-5.5"}`,
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
		{
			// Both copies byte-identical this time (no escaping difference) --
			// still must not take the fast path's count=1 bytes.Replace, which
			// would rewrite only the first copy and leave the second, stale
			// "openai/gpt-5.5" as the one that wins once anything downstream
			// parses the body (last-value-wins). Live-reproduced against
			// production: this exact body 400s "Invalid model" on the
			// currently deployed (unfixed) image.
			name:      "duplicate model key, both copies identical",
			body:      `{"model":"openai/gpt-5.5","model":"openai/gpt-5.5","messages":[]}`,
			oldModel:  "openai/gpt-5.5",
			newModel:  "gpt-5.5",
			wantModel: "gpt-5.5",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := ReplaceModelInBody([]byte(tt.body), tt.oldModel, tt.newModel)
			m := bodyToMap(t, result)
			if m["model"] != tt.wantModel {
				t.Errorf("model = %v, want %v", m["model"], tt.wantModel)
			}
		})
	}
}

// TestReplaceModelInBody_EscapedSlashPreservesOtherFields guards the fallback
// path specifically: messages/tools and any other top-level field must
// survive the shallow parse-and-reencode untouched, not just the model field.
func TestReplaceModelInBody_EscapedSlashPreservesOtherFields(t *testing.T) {
	body := []byte(`{"model":"openai\/gpt-5.5","messages":[{"role":"user","content":"hi"}],"max_tokens":5,"stream":true}`)
	result := bodyToMap(t, ReplaceModelInBody(body, "openai/gpt-5.5", "gpt-5.5"))
	assert.Equal(t, "gpt-5.5", result["model"])
	assert.EqualValues(t, 5, result["max_tokens"])
	assert.Equal(t, true, result["stream"])
	messages, ok := result["messages"].([]interface{})
	require.True(t, ok, "expected messages array to survive, got %T", result["messages"])
	require.Len(t, messages, 1)
}

// --- ConvertWebSearchTools tests ---

func TestConvertWebSearchTools_SearchPreviewConvertsToOptions(t *testing.T) {
	body := []byte(`{
		"model":"gpt-4o-search-preview",
		"tools":[{
			"type":"web_search_preview",
			"search_context_size":"high",
			"user_location":{"type":"approximate","country":"RU"}
		}],
		"tool_choice":"auto"
	}`)
	result := bodyToMap(t, ConvertWebSearchTools(body))

	assert.NotContains(t, result, "tools")
	assert.NotContains(t, result, "tool_choice")
	options := result["web_search_options"].(map[string]interface{})
	assert.Equal(t, "high", options["search_context_size"])
	assert.Equal(t, "RU", options["user_location"].(map[string]interface{})["country"])
}

// TestConvertWebSearchTools_WebSearchWithFunctions verifies that conversion
// removes the built-in tool but preserves ordinary function tools.
func TestConvertWebSearchTools_WebSearchWithFunctions(t *testing.T) {
	body := []byte(`{"model":"gpt-4o-search-preview","tools":[{"type":"web_search_preview"},{"type":"function","function":{"name":"get_weather"}}],"tool_choice":"auto"}`)
	result := bodyToMap(t, ConvertWebSearchTools(body))

	assert.Contains(t, result, "web_search_options")
	if _, ok := result["tool_choice"]; !ok {
		t.Error("tool_choice should remain")
	}
	tools, ok := result["tools"].([]interface{})
	if !ok {
		t.Fatal("tools should be an array")
	}
	if len(tools) != 1 {
		t.Errorf("expected one function tool, got %d", len(tools))
	}
	assert.Equal(t, "function", tools[0].(map[string]interface{})["type"])
}

// TestConvertWebSearchTools_NonSearchModelWithFunctions verifies that ordinary
// models keep both web-search and function tools for upstream validation.
func TestConvertWebSearchTools_NonSearchModelWithFunctions(t *testing.T) {
	body := []byte(`{"model":"gpt-4o-mini","tools":[{"type":"web_search_preview"},{"type":"function","function":{"name":"get_weather"}}],"tool_choice":"auto"}`)
	result := bodyToMap(t, ConvertWebSearchTools(body))

	if _, ok := result["web_search_options"]; ok {
		t.Error("web_search_options must NOT be added")
	}
	tools, ok := result["tools"].([]interface{})
	if !ok {
		t.Fatal("tools should remain")
	}
	if len(tools) != 2 {
		t.Errorf("expected web-search and function tools, got %d", len(tools))
	}
	assert.Equal(t, "web_search_preview", tools[0].(map[string]interface{})["type"])
	assert.Equal(t, "function", tools[1].(map[string]interface{})["type"])
	if _, ok := result["tool_choice"]; !ok {
		t.Error("tool_choice should remain")
	}
}

func TestConvertWebSearchTools_ModernOpenAIModelsPreserveWebSearch(t *testing.T) {
	for _, model := range []string{"gpt-5.5", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"} {
		t.Run(model, func(t *testing.T) {
			body := []byte(`{"model":"` + model + `","tools":[{"type":"web_search","search_context_size":"high","user_location":{"type":"approximate","country":"RU"}}],"tool_choice":{"type":"web_search"}}`)
			result := ConvertWebSearchTools(body)

			if string(result) != string(body) {
				t.Errorf("body should be unchanged, got %s", result)
			}
		})
	}
}

// TestConvertWebSearchTools_NonOpenAIModelPreservesWebSearch verifies that
// non-OpenAI models reached through the same OpenAI-compatible provider slot
// (e.g. xAI/Grok) keep the web_search tool and its tool_choice untouched,
// instead of having OpenAI's own "-search-preview" naming rule strip them.
func TestConvertWebSearchTools_NonOpenAIModelPreservesWebSearch(t *testing.T) {
	body := []byte(`{"model":"grok-4.5-latest","tools":[{"type":"web_search"}],"tool_choice":{"type":"web_search"}}`)
	result := ConvertWebSearchTools(body)

	if string(result) != string(body) {
		t.Errorf("body should be unchanged for non-OpenAI model, got %s", result)
	}
}

// TestConvertWebSearchTools_NonOpenAIModelPreservesWebSearchWithFunctions
// verifies the web_search tool survives alongside ordinary function tools
// for a non-OpenAI model, and web_search_options is never synthesized.
func TestConvertWebSearchTools_NonOpenAIModelPreservesWebSearchWithFunctions(t *testing.T) {
	body := []byte(`{"model":"grok-4.5-latest","tools":[{"type":"web_search"},{"type":"function","function":{"name":"get_weather"}}],"tool_choice":"required"}`)
	result := bodyToMap(t, ConvertWebSearchTools(body))

	assert.NotContains(t, result, "web_search_options")
	tools, ok := result["tools"].([]interface{})
	if !ok {
		t.Fatal("tools should remain")
	}
	if len(tools) != 2 {
		t.Errorf("expected both tools to survive, got %d", len(tools))
	}
	assert.Equal(t, "required", result["tool_choice"])
}

// TestConvertWebSearchTools_GoogleSearchDroppedForOpenAICompatibleUpstreams pins
// that google_search, a Gemini-only tool, never reaches an OpenAI-compatible
// upstream (a Gemini model behind a proxy-like credential is forwarded before this
// conversion runs), while search_types on a web_search tool is kept as sent.
func TestConvertWebSearchTools_GoogleSearchDroppedForOpenAICompatibleUpstreams(t *testing.T) {
	for _, model := range []string{"gpt-5.4", "deepseek-chat", "gpt-oss-120b", "Qwen/Qwen3-32B"} {
		body := `{"model":"` + model + `","tools":[{"type":"google_search"},{"type":"function","function":{"name":"f"}}]}`
		result := bodyToMap(t, ConvertWebSearchTools([]byte(body)))
		tools := result["tools"].([]any)
		require.Len(t, tools, 1, model)
		assert.Equal(t, "function", tools[0].(map[string]any)["type"], model)
	}

	body := `{"model":"gemini-nano-banana-2.1","tools":[{"type":"web_search","search_types":["image_search"]}],"tool_choice":{"type":"web_search"}}`
	assert.Equal(t, body, string(ConvertWebSearchTools([]byte(body))))
}

// TestConvertWebSearchTools_NoWebSearch verifies that bodies with only function
// tools are returned unchanged.
func TestConvertWebSearchTools_NoWebSearch(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","tools":[{"type":"function","function":{"name":"get_weather"}}]}`)
	result := ConvertWebSearchTools(body)

	if string(result) != string(body) {
		t.Error("body should be unchanged when no web_search tools")
	}
}

func TestConvertWebSearchTools_NoTools(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","messages":[]}`)
	result := ConvertWebSearchTools(body)

	if string(result) != string(body) {
		t.Error("body should be unchanged when no tools field")
	}
}

// TestConvertWebSearchTools_BothWebSearchTypes verifies that duplicate built-in
// representations collapse into one Chat Completions options object.
func TestConvertWebSearchTools_BothWebSearchTypes(t *testing.T) {
	body := []byte(`{"model":"gpt-4o-mini-search-preview","tools":[{"type":"web_search"},{"type":"web_search_preview"}]}`)
	result := bodyToMap(t, ConvertWebSearchTools(body))

	assert.Contains(t, result, "web_search_options")
	assert.NotContains(t, result, "tools")
}

func TestConvertWebSearchTools_PreservesExistingWebSearchOptions(t *testing.T) {
	body := []byte(`{"model":"gpt-4o-search-preview","tools":[{"type":"web_search_preview"}],"web_search_options":{"search_context_size":"high"}}`)
	result := bodyToMap(t, ConvertWebSearchTools(body))

	// web_search_options should be preserved if already present (not touched)
	opts, ok := result["web_search_options"].(map[string]interface{})
	if !ok {
		t.Fatal("web_search_options should be preserved if already set")
	}
	if opts["search_context_size"] != "high" {
		t.Error("existing web_search_options should be preserved")
	}
}

// TestConvertWebSearchTools_OtherNonFunctionToolsDropped verifies that removing
// unrelated built-ins does not also remove a preserved web-search tool.
func TestConvertWebSearchTools_OtherNonFunctionToolsDropped(t *testing.T) {
	body := []byte(`{"model":"gpt-5.6-sol","tools":[{"type":"web_search"},{"type":"computer_use"},{"type":"code_execution"},{"type":"function","function":{"name":"my_func"}}]}`)
	result := bodyToMap(t, ConvertWebSearchTools(body))

	tools, ok := result["tools"].([]interface{})
	if !ok {
		t.Fatal("tools should remain (function tool must be kept)")
	}
	if len(tools) != 2 {
		t.Errorf("expected web-search and function tools, got %d", len(tools))
	}
	assert.Equal(t, "web_search", tools[0].(map[string]interface{})["type"])
	assert.Equal(t, "function", tools[1].(map[string]interface{})["type"])
	if _, ok := result["web_search_options"]; ok {
		t.Error("web_search_options must NOT be added (no web_search tools)")
	}
}

// TestNormalizeDeveloperRole_DowngradesToSystem reproduces a real production
// failure: a client sends an already Chat-Completions-shaped body with a
// "developer"-role message straight to /v1/chat/completions (this path never
// goes through the Responses→Chat converter, which already handles this rename
// — see converter/responses.convertMessage). Most OpenAI-compatible backends
// reached this way (DeepSeek, etc.) reject "developer" outright.
func TestNormalizeDeveloperRole_DowngradesToSystem(t *testing.T) {
	body := []byte(`{"model":"deepseek-v4-flash-0731","messages":[{"role":"developer","content":"You are a pirate."},{"role":"user","content":"Hello"}]}`)
	result := bodyToMap(t, NormalizeDeveloperRole(reqbody.Parse(body)).Bytes())

	messages := result["messages"].([]interface{})
	require.Len(t, messages, 2)
	assert.Equal(t, "system", messages[0].(map[string]interface{})["role"])
	assert.Equal(t, "You are a pirate.", messages[0].(map[string]interface{})["content"])
	assert.Equal(t, "user", messages[1].(map[string]interface{})["role"])
}

// TestNormalizeDeveloperRole_LeavesOtherRolesUntouched verifies messages with
// roles other than "developer" (including the already-correct "system") pass
// through unchanged, and no rewrite/re-marshal happens when there's nothing
// to rename.
func TestNormalizeDeveloperRole_LeavesOtherRolesUntouched(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"},{"role":"assistant","content":"hey"}]}`)
	result := NormalizeDeveloperRole(reqbody.Parse(body)).Bytes()
	assert.JSONEq(t, string(body), string(result))
}

// TestNormalizeDeveloperRole_NoMessagesArray verifies bodies without a
// "messages" field (e.g. a malformed or non-chat request) are returned as-is
// instead of erroring or fabricating a messages array.
func TestNormalizeDeveloperRole_NoMessagesArray(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","input":"hi"}`)
	result := NormalizeDeveloperRole(reqbody.Parse(body)).Bytes()
	assert.JSONEq(t, string(body), string(result))
}

// --- StripCacheSalt tests ---

func TestStripCacheSalt_RemovesField(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":      "gpt-5-mini",
		"cache_salt": "some-partition-key",
		"messages":   []any{},
	})
	result := bodyToMap(t, StripCacheSalt(body))
	_, present := result["cache_salt"]
	assert.False(t, present, "cache_salt should have been stripped")
	assert.Equal(t, "gpt-5-mini", result["model"])
}

// TestStripCacheSalt_NoFieldPresent verifies the fast path: when cache_salt
// isn't in the body at all, the exact same byte slice is returned rather
// than round-tripped through unmarshal/marshal.
func TestStripCacheSalt_NoFieldPresent(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","messages":[]}`)
	result := StripCacheSalt(body)
	require.Equal(t, 0, bytes.Compare(body, result))
	assert.True(t, &body[0] == &result[0], "expected the exact same underlying array to be returned")
}

// TestStripCacheSalt_RemovesLiteLLMProvider verifies the router's own
// litellm_provider tag is not relayed upstream: a strict OpenAI-compatible
// deployment rejects it with "Unrecognized request argument supplied:
// litellm_provider".
func TestStripCacheSalt_RemovesLiteLLMProvider(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":            "gpt-5.4",
		"litellm_provider": "azure",
		"messages":         []any{},
	})
	result := bodyToMap(t, StripCacheSalt(body))
	_, present := result["litellm_provider"]
	assert.False(t, present, "litellm_provider should have been stripped")
	assert.Equal(t, "gpt-5.4", result["model"])
}

// TestStripCacheSalt_RemovesBoth verifies a body carrying both router-only
// fields loses both in one pass.
func TestStripCacheSalt_RemovesBoth(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":            "gpt-5.4",
		"cache_salt":       "salt",
		"litellm_provider": "azure",
		"temperature":      0.3,
	})
	result := bodyToMap(t, StripCacheSalt(body))
	_, hasSalt := result["cache_salt"]
	_, hasProvider := result["litellm_provider"]
	assert.False(t, hasSalt, "cache_salt should have been stripped")
	assert.False(t, hasProvider, "litellm_provider should have been stripped")
	assert.Equal(t, 0.3, result["temperature"], "a real parameter must survive")
}

func TestStripCacheSalt_InvalidJSON(t *testing.T) {
	body := []byte(`{"cache_salt": not valid json`)
	result := StripCacheSalt(body)
	assert.Equal(t, body, result, "invalid JSON should be returned unchanged rather than dropped")
}

// --- IsOpenRouterHost tests ---

func TestIsOpenRouterHost(t *testing.T) {
	tests := []struct {
		name    string
		baseURL string
		want    bool
	}{
		{"empty", "", false},
		{"genuine openrouter https", "https://openrouter.ai/api/v1", true},
		{"genuine openrouter no scheme", "openrouter.ai/api/v1", true},
		{"genuine openrouter bare host", "openrouter.ai", true},
		{"genuine openrouter subdomain", "https://eu.openrouter.ai/api/v1", true},
		{"real openai", "https://api.openai.com/v1", false},
		{"self-hosted vLLM", "https://llm.internal.example.com/v1", false},
		{"lookalike host is not a real subdomain", "https://openrouter.ai.evil.example.com", false},
		{"malformed URL", "https://[::1", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsOpenRouterHost(tt.baseURL))
		})
	}
}
func TestIsMistralOpenAIEndpoint(t *testing.T) {
	tests := []struct {
		name    string
		baseURL string
		want    bool
	}{
		{"OpenAI-compatible endpoint", "https://api.mistral.ai/openai", true},
		{"with version and slash", "https://api.mistral.ai/openai/v1/", true},
		{"no scheme", "api.mistral.ai/openai", true},
		{"native endpoint", "https://api.mistral.ai", false},
		{"native endpoint with version", "https://api.mistral.ai/v1", false},
		{"path merely starting with openai", "https://api.mistral.ai/openaix", false},
		{"other Mistral host", "https://codestral.mistral.ai/openai", false},
		{"other provider", "https://api.openai.com/v1", false},
		{"lookalike host is not a real subdomain", "https://api.mistral.ai.evil.example.com", false},
		{"empty", "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsMistralOpenAIEndpoint(tt.baseURL))
		})
	}
}

func TestRejectsContextManagement(t *testing.T) {
	tests := []struct {
		name    string
		baseURL string
		want    bool
	}{
		{"OpenAI", "https://api.openai.com/v1", true},
		{"OpenAI regional host", "https://eu.api.openai.com/v1", true},
		{"Azure OpenAI", "https://my-resource.openai.azure.com/openai/v1", true},
		{"Azure AI services", "https://my-resource.cognitiveservices.azure.com/openai/v1", true},
		{"Azure AI Foundry", "https://my-resource.services.ai.azure.com/openai/v1", true},
		{"Mistral", "https://api.mistral.ai/openai", true},
		{"self-hosted gateway", "http://litellm:4000/v1", false},
		{"other Azure service", "https://my-app.azurewebsites.net/v1", false},
		{"OpenRouter", "https://openrouter.ai/api/v1", false},
		{"lookalike OpenAI host", "https://api.openai.com.evil.example.com/v1", false},
		{"lookalike Azure host", "https://evilopenai.azure.com/openai/v1", false},
		{"empty", "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, RejectsContextManagement(tt.baseURL))
		})
	}
}

func TestIsZAIOpenAIEndpoint(t *testing.T) {
	tests := []struct {
		name    string
		baseURL string
		want    bool
	}{
		{"Z.AI paas endpoint", "https://api.z.ai/api/paas/v4/", true},
		{"Z.AI paas endpoint without slash", "https://api.z.ai/api/paas/v4", true},
		{"no scheme", "api.z.ai/api/paas/v4", true},
		{"other Z.AI path", "https://api.z.ai/api/coding/paas/v4", true},
		{"other provider", "https://api.openai.com/v1", false},
		{"lookalike host", "https://api.z.ai.evil.example.com/api/paas/v4", false},
		{"empty", "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, IsZAIOpenAIEndpoint(tt.baseURL))
		})
	}
}

func TestIsZAICodingEndpoint(t *testing.T) {
	for _, tt := range []struct {
		baseURL string
		want    bool
	}{
		{"https://api.z.ai/api/coding/paas/v4", true},
		{"https://api.z.ai/api/coding/paas/v4/", true},
		{"api.z.ai/api/coding/paas/v4", true},
		{"https://api.z.ai/api/paas/v4/", false},
		{"https://api.z.ai/api/anthropic", false},
		{"https://api.z.ai.evil.example.com/api/coding/paas/v4", false},
		{"https://api.openai.com/v1", false},
		{"", false},
	} {
		t.Run(tt.baseURL, func(t *testing.T) {
			assert.Equal(t, tt.want, IsZAICodingEndpoint(tt.baseURL))
		})
	}
}

// Z.AI keeps the history's reasoning on GLM-5.4 and newer everywhere, on the
// Coding Plan endpoint for older models too, and on the standard API only when
// the request asks for it with thinking.clear_thinking: false.
func TestZAIPreservesHistoryReasoning(t *testing.T) {
	const standard = "https://api.z.ai/api/paas/v4/"
	const coding = "https://api.z.ai/api/coding/paas/v4"
	keep := []byte(`{"model":"m","messages":[],"thinking":{"type":"enabled","clear_thinking":false}}`)
	clear := []byte(`{"model":"m","messages":[],"thinking":{"type":"enabled","clear_thinking":true}}`)
	for _, tt := range []struct {
		name    string
		baseURL string
		model   string
		body    []byte
		want    bool
	}{
		{"GLM-5.4 on the standard API", standard, "glm-5.4", nil, true},
		{"GLM-5.4 variant on the standard API", standard, "z-ai/glm-5.4-air", nil, true},
		{"newer than GLM-5.4 on the standard API", standard, "glm-6.1", nil, true},
		{"GLM-5.3 on the standard API", standard, "glm-5.3", nil, false},
		{"GLM-4.7 on the standard API", standard, "glm-4.7", nil, false},
		{"model without a generation on the standard API", standard, "glm-flash", nil, false},
		{"GLM-5.3 on the Coding Plan endpoint", coding, "glm-5.3", nil, true},
		{"GLM-4.7 on the Coding Plan endpoint", coding, "glm-4.7", nil, true},
		{"clear_thinking false on an older standard-API model", standard, "glm-4.7", keep, true},
		{"clear_thinking false on the Coding Plan endpoint", coding, "glm-5.4", keep, true},
		{"clear_thinking true on GLM-5.4", standard, "glm-5.4", clear, false},
		{"clear_thinking true on the Coding Plan endpoint", coding, "glm-4.7", clear, false},
		{"no thinking object on an older standard-API model", standard, "glm-5.2", []byte(`{"messages":[]}`), false},
		{"unparsed thinking object on an older standard-API model", standard, "glm-5.2", []byte(`{"thinking":"x"}`), false},
		// An escaped key is the same key: the fast path must not skip it.
		{"escaped clear_thinking false on an older standard-API model", standard, "glm-4.7",
			[]byte(`{"thinking":{"clear\u005fthinking":false}}`), true},
		{"escaped clear_thinking true on GLM-5.4", standard, "glm-5.4",
			[]byte(`{"thinking":{"clear\u005fthinking":true}}`), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, ZAIPreservesHistoryReasoning(tt.baseURL, tt.model, reqbody.Parse(tt.body)))
		})
	}
}

// DropReasoningContent takes reasoning_content off the assistant messages of
// the estimate body, and leaves every other message and field as it was.
func TestDropReasoningContent(t *testing.T) {
	body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"},` +
		`{"role":"assistant","content":"391","reasoning_content":"17*23=391","thinking_blocks":[{"type":"thinking","thinking":"17*23=391"}]}],` +
		`"max_completion_tokens":10}`)
	got := bodyToMap(t, DropReasoningContent(reqbody.Parse(body)).Bytes())
	assert.Equal(t, []any{
		map[string]any{"role": "user", "content": "hi"},
		map[string]any{"role": "assistant", "content": "391",
			"thinking_blocks": []any{map[string]any{"type": "thinking", "thinking": "17*23=391"}}},
	}, got["messages"])
	assert.Equal(t, float64(10), got["max_completion_tokens"])

	// A user message's reasoning_content is not the history's reasoning.
	userOnly := []byte(`{"messages":[{"role":"user","content":"hi","reasoning_content":"keep"}]}`)
	assert.Equal(t, string(userOnly), string(DropReasoningContent(reqbody.Parse(userOnly)).Bytes()))

	// A body without the field is returned as the same bytes.
	plain := []byte(`{"messages":[{"role":"assistant","content":"ok"}]}`)
	assert.Equal(t, string(plain), string(DropReasoningContent(reqbody.Parse(plain)).Bytes()))
}

func TestReasoningToReasoningContent(t *testing.T) {
	tests := []struct {
		name      string
		assistant string
		want      map[string]any
	}{
		{
			name:      "thinking_blocks text becomes reasoning_content",
			assistant: `{"role":"assistant","content":"391","thinking_blocks":[{"type":"thinking","thinking":"17*23","signature":""},{"type":"redacted_thinking","data":"x"},{"type":"thinking","thinking":"=391"}]}`,
			want:      map[string]any{"role": "assistant", "content": "391", "reasoning_content": "17*23\n\n=391"},
		},
		{
			name:      "reasoning becomes reasoning_content",
			assistant: `{"role":"assistant","content":"391","reasoning":"17*23=391"}`,
			want:      map[string]any{"role": "assistant", "content": "391", "reasoning_content": "17*23=391"},
		},
		{
			name:      "reasoning_content already set is kept",
			assistant: `{"role":"assistant","content":"391","reasoning_content":"own","reasoning":"other","thinking_blocks":[{"type":"thinking","thinking":"other"}]}`,
			want:      map[string]any{"role": "assistant", "content": "391", "reasoning_content": "own"},
		},
		{
			name:      "key written with a JSON escape",
			assistant: `{"role":"assistant","content":"391","\u0074hinking_blocks":[{"type":"thinking","thinking":"17*23=391"}]}`,
			want:      map[string]any{"role": "assistant", "content": "391", "reasoning_content": "17*23=391"},
		},
		{
			name:      "entry of another shape does not lose the others",
			assistant: `{"role":"assistant","content":"391","thinking_blocks":[{"type":"thinking","thinking":"17*23=391"},{"type":"other","thinking":{"x":1}}]}`,
			want:      map[string]any{"role": "assistant", "content": "391", "reasoning_content": "17*23=391"},
		},
		{
			name:      "responses_reasoning summary becomes reasoning_content",
			assistant: `{"role":"assistant","content":"391","thinking_blocks":[{"type":"responses_reasoning","id":"rs_1","encrypted_content":"opaque","summary":[{"type":"summary_text","text":"17*23"},{"type":"summary_text","text":"=391"}]}]}`,
			want:      map[string]any{"role": "assistant", "content": "391", "reasoning_content": "17*23\n\n=391"},
		},
		{
			name:      "thinking only becomes reasoning_content",
			assistant: `{"role":"assistant","content":null,"thinking_blocks":[{"type":"thinking","thinking":"17*23=391"}]}`,
			want:      map[string]any{"role": "assistant", "content": nil, "reasoning_content": "17*23=391"},
		},
		{
			name:      "refusal keeps the message",
			assistant: `{"role":"assistant","content":"","refusal":"No.","thinking_blocks":[{"type":"responses_reasoning","id":"rs_1","summary":[]}]}`,
			want:      map[string]any{"role": "assistant", "content": "", "refusal": "No."},
		},
		{
			name:      "tool calls keep the message",
			assistant: `{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}],"thinking_blocks":[{"type":"redacted_thinking","data":"x"}]}`,
			want: map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{
				"id": "c1", "type": "function", "function": map[string]any{"name": "f", "arguments": "{}"},
			}}},
		},
		{
			name:      "legacy function call keeps the message",
			assistant: `{"role":"assistant","content":null,"function_call":{"name":"f","arguments":"{}"},"thinking_blocks":[{"type":"redacted_thinking","data":"x"}]}`,
			want: map[string]any{"role": "assistant", "content": nil, "function_call": map[string]any{
				"name": "f", "arguments": "{}",
			}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(`{"model":"mistral-large-4-0","messages":[{"role":"user","content":"17*23?"},` + tt.assistant + `]}`)
			result := bodyToMap(t, ReasoningToReasoningContent(reqbody.Parse(body)).Bytes())
			messages := result["messages"].([]any)
			assert.Equal(t, map[string]any{"role": "user", "content": "17*23?"}, messages[0])
			assert.Equal(t, tt.want, messages[1])
			assert.Equal(t, "mistral-large-4-0", result["model"])
		})
	}
}

// Z.AI ignores thinking_blocks and reads the history's reasoning from
// reasoning_content only; the blocks stay for a later Claude round trip.
func TestReasoningToReasoningContentKeepBlocks(t *testing.T) {
	blocks := `[{"type":"thinking","thinking":"17*23","signature":""},{"type":"redacted_thinking","data":"x"},{"type":"thinking","thinking":"=391"}]`
	tests := []struct {
		name      string
		assistant string
		want      map[string]any
	}{
		{
			name:      "thinking_blocks stay and reasoning_content is added",
			assistant: `{"role":"assistant","content":"391","thinking_blocks":` + blocks + `}`,
			want: map[string]any{
				"role": "assistant", "content": "391", "reasoning_content": "17*23\n\n=391",
				"thinking_blocks": []any{
					map[string]any{"type": "thinking", "thinking": "17*23", "signature": ""},
					map[string]any{"type": "redacted_thinking", "data": "x"},
					map[string]any{"type": "thinking", "thinking": "=391"},
				},
			},
		},
		{
			name:      "reasoning stays and reasoning_content is added",
			assistant: `{"role":"assistant","content":"391","reasoning":"17*23=391"}`,
			want:      map[string]any{"role": "assistant", "content": "391", "reasoning": "17*23=391", "reasoning_content": "17*23=391"},
		},
		{
			name:      "reasoning_content already set is kept beside the blocks",
			assistant: `{"role":"assistant","content":"391","reasoning_content":"own","thinking_blocks":` + blocks + `}`,
			want: map[string]any{
				"role": "assistant", "content": "391", "reasoning_content": "own",
				"thinking_blocks": []any{
					map[string]any{"type": "thinking", "thinking": "17*23", "signature": ""},
					map[string]any{"type": "redacted_thinking", "data": "x"},
					map[string]any{"type": "thinking", "thinking": "=391"},
				},
			},
		},
		{
			name:      "empty redacted-only blocks add no reasoning_content",
			assistant: `{"role":"assistant","content":"391","thinking_blocks":[{"type":"redacted_thinking","data":"x"}]}`,
			want: map[string]any{
				"role": "assistant", "content": "391",
				"thinking_blocks": []any{map[string]any{"type": "redacted_thinking", "data": "x"}},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(`{"model":"glm-5.4","messages":[{"role":"user","content":"17*23?"},` + tt.assistant + `]}`)
			result := bodyToMap(t, ReasoningToReasoningContentKeepBlocks(reqbody.Parse(body)).Bytes())
			messages := result["messages"].([]any)
			assert.Equal(t, map[string]any{"role": "user", "content": "17*23?"}, messages[0])
			assert.Equal(t, tt.want, messages[1])
		})
	}
}

// Mistral rejects an assistant message with no content, tool call or
// reasoning; a turn whose thinking was redacted or empty is left out.
func TestReasoningToReasoningContent_DropsEmptiedAssistantMessage(t *testing.T) {
	for name, assistant := range map[string]string{
		"redacted thinking": `{"role":"assistant","content":null,"thinking_blocks":[{"type":"redacted_thinking","data":"x"}]}`,
		"empty thinking":    `{"role":"assistant","content":null,"thinking_blocks":[{"type":"thinking","thinking":"","signature":"s"}]}`,
		"empty tool_calls":  `{"role":"assistant","content":null,"tool_calls":[ ],"thinking_blocks":[{"type":"redacted_thinking","data":"x"}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"},` + assistant + `,{"role":"user","content":"again"}]}`)
			assert.Equal(t, []any{
				map[string]any{"role": "user", "content": "hi"},
				map[string]any{"role": "user", "content": "again"},
			}, bodyToMap(t, ReasoningToReasoningContent(reqbody.Parse(body)).Bytes())["messages"])
		})
	}
}

// Only the changed message is written again: the others keep their bytes,
// and a body that is not valid UTF-8 gets the move with its strings repaired.
func TestReasoningToReasoningContent_RewritesOnlyChangedMessages(t *testing.T) {
	user := `{ "role" : "user", "content" : "line 1\nline 2" }`
	body := []byte(`{"model":"m","messages":[` + user + `,{"role":"assistant","content":"391","reasoning":"why"}]}`)
	result := ReasoningToReasoningContent(reqbody.Parse(body)).Bytes()
	assert.Contains(t, string(result), user)
	assert.Equal(t, map[string]any{"role": "assistant", "content": "391", "reasoning_content": "why"},
		bodyToMap(t, result)["messages"].([]any)[1])

	invalid := []byte("{\"model\":\"m\",\"seed\":9007199254740993,\"messages\":[{\"role\":\"user\",\"content\":\"\xff\"},{\"role\":\"assistant\",\"content\":\"391\",\"reasoning\":\"why\"}]}")
	assert.Contains(t, string(ReasoningToReasoningContent(reqbody.Parse(invalid)).Bytes()), `"reasoning_content":"why"`)
	repaired := ReasoningToReasoningContent(reqbody.Parse(invalid)).Bytes()
	assert.True(t, utf8.Valid(repaired), "%q", repaired)
	assert.NotContains(t, string(repaired), `"reasoning":`)
	assert.Contains(t, string(repaired), `"seed":9007199254740993`)
}

func TestReasoningToReasoningContent_ReturnsOtherBodiesAsIs(t *testing.T) {
	for name, body := range map[string]string{
		"no reasoning fields":       `{"model":"m","messages":[{"role":"assistant","content":"391"}]}`,
		"escaped text, no fields":   `{"model":"m","messages":[{"role":"assistant","content":"3\n91"}]}`,
		"user message":              `{"model":"m","messages":[{"role":"user","content":"hi","reasoning":"not ours"}]}`,
		"reasoning outside history": `{"model":"m","reasoning":{"effort":"low"},"messages":[{"role":"assistant","content":"391"}]}`,
		"invalid JSON":              `{"messages":[{"role":"assistant","reasoning":`,
	} {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, []byte(body), ReasoningToReasoningContent(reqbody.Parse([]byte(body))).Bytes())
		})
	}
}

// --- StripCacheControl tests ---

func TestStripCacheControl(t *testing.T) {
	const cc = `"cache_control":{"type":"ephemeral"}`
	for name, tc := range map[string]struct{ body, want string }{
		"request":         {`{"model":"m",` + cc + `}`, `{"model":"m"}`},
		"message":         {`{"messages":[{"role":"user","content":"hi",` + cc + `}]}`, `{"messages":[{"role":"user","content":"hi"}]}`},
		"content part":    {`{"messages":[{"role":"system","content":[{"type":"text","text":"a"},{"type":"text","text":"b",` + cc + `}]}]}`, `{"messages":[{"role":"system","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}`},
		"tool call":       {`{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"},` + cc + `}]}]}`, `{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}`},
		"called function": {`{"messages":[{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}",` + cc + `}}]}]}`, `{"messages":[{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}`},
		"tool":            {`{"tools":[{"type":"function","function":{"name":"f"},` + cc + `}]}`, `{"tools":[{"type":"function","function":{"name":"f"}}]}`},
		"function":        {`{"tools":[{"type":"function","function":{"name":"f",` + cc + `}}]}`, `{"tools":[{"type":"function","function":{"name":"f"}}]}`},
		"null":            {`{"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":null}]}]}`, `{"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`},
		"escaped name":    {`{"messages":[{"role":"user","content":"hi","cache\u005fcontrol":{"type":"ephemeral"}}]}`, `{"messages":[{"role":"user","content":"hi"}]}`},
		"named twice":     {`{"messages":[{"role":"user",` + cc + `,"content":"hi",` + cc + `}]}`, `{"messages":[{"role":"user","content":"hi"}]}`},
	} {
		t.Run(name, func(t *testing.T) {
			assert.JSONEq(t, tc.want, string(StripCacheControl(reqbody.Parse([]byte(tc.body))).Bytes()))
		})
	}
}

// A marker is a member of the request's own objects. The same name in a tool's
// schema, in the model's arguments or in a text is the client's data.
func TestStripCacheControl_ReturnsOtherBodiesAsIs(t *testing.T) {
	for name, body := range map[string]string{
		"no marker":           `{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		"schema property":     `{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"cache_control":{"type":"string"}}}}}]}`,
		"tool arguments":      `{"messages":[{"role":"assistant","tool_calls":[{"id":"1","function":{"name":"f","arguments":"{\"cache_control\":\"x\"}"}}]}]}`,
		"text":                `{"messages":[{"role":"user","content":"set \"cache_control\" here"}]}`,
		"deeper in a part":    `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"u","cache_control":1}}]}]}`,
		"other member":        `{"metadata":{"cache_control":"x"},"messages":[]}`,
		"messages not a list": `{"messages":{"cache_control":1}}`,
		"invalid JSON":        `{"messages":[{"cache_control":`,
	} {
		t.Run(name, func(t *testing.T) {
			in := []byte(body)
			got := StripCacheControl(reqbody.Parse(in)).Bytes()
			require.Equal(t, body, string(got))
			assert.Same(t, &in[0], &got[0], "the body itself, not a copy")
		})
	}
}

func TestStripCacheControl_KeepsOtherBytes(t *testing.T) {
	user := `{ "role" : "user", "content" : "line 1\nline 2 \u003cb\u003e" }`
	got := string(StripCacheControl(reqbody.Parse([]byte(`{"seed":9007199254740993,"messages":[` + user +
		`,{"role":"user","content":"x","cache_control":{"type":"ephemeral"}}]}`))).Bytes())
	assert.Contains(t, got, user)
	assert.Contains(t, got, `"seed":9007199254740993`)
	assert.NotContains(t, got, "cache_control")
}

func TestStripCacheControl_RepairsInvalidUTF8(t *testing.T) {
	got := StripCacheControl(reqbody.Parse([]byte("{\"seed\":9007199254740993,\"messages\":[{\"role\":\"user\",\"content\":\"a\xff\xfeb\",\"cache_control\":null}]}"))).Bytes()
	assert.Equal(t, "{\"seed\":9007199254740993,\"messages\":[{\"role\":\"user\",\"content\":\"a\uFFFD\uFFFDb\"}]}", string(got))
}

// --- StripOpenRouterOnlyFields tests ---

func TestStripOpenRouterOnlyFields_RemovesBothFields(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":    "gpt-5-mini",
		"plugins":  []any{map[string]any{"id": "web"}},
		"provider": map[string]any{"order": []any{"openai"}},
		"messages": []any{},
	})
	result := bodyToMap(t, StripOpenRouterOnlyFields(body))
	_, hasPlugins := result["plugins"]
	_, hasProvider := result["provider"]
	assert.False(t, hasPlugins, "plugins should have been stripped")
	assert.False(t, hasProvider, "provider should have been stripped")
	assert.Equal(t, "gpt-5-mini", result["model"])
}

// TestStripOpenRouterOnlyFields_NoFieldPresent verifies the fast path: when
// neither field is in the body at all, the exact same byte slice is returned
// rather than round-tripped through unmarshal/marshal.
func TestStripOpenRouterOnlyFields_NoFieldPresent(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","messages":[]}`)
	result := StripOpenRouterOnlyFields(body)
	require.Equal(t, 0, bytes.Compare(body, result))
	assert.True(t, &body[0] == &result[0], "expected the exact same underlying array to be returned")
}

func TestStripOpenRouterOnlyFields_InvalidJSON(t *testing.T) {
	body := []byte(`{"plugins": not valid json`)
	result := StripOpenRouterOnlyFields(body)
	assert.Equal(t, body, result, "invalid JSON should be returned unchanged rather than dropped")
}

// --- StripVLLMOnlySamplingParams tests ---

func TestStripVLLMOnlySamplingParams_RemovesAllThreeFields(t *testing.T) {
	body := makeBody(t, map[string]any{
		"model":                "test",
		"chat_template_kwargs": map[string]any{"enable_thinking": true},
		"repetition_penalty":   1.1,
		"length_penalty":       1.0,
		"messages":             []any{},
	})
	result := bodyToMap(t, StripVLLMOnlySamplingParams(body))
	for _, key := range []string{"chat_template_kwargs", "repetition_penalty", "length_penalty"} {
		_, present := result[key]
		assert.False(t, present, "%s should have been stripped", key)
	}
	assert.Equal(t, "test", result["model"])
}

// TestStripVLLMOnlySamplingParams_NoFieldPresent verifies the fast path: when
// none of the three fields are in the body at all, the exact same byte slice
// is returned rather than round-tripped through unmarshal/marshal.
func TestStripVLLMOnlySamplingParams_NoFieldPresent(t *testing.T) {
	body := []byte(`{"model":"gpt-4o","messages":[]}`)
	result := StripVLLMOnlySamplingParams(body)
	require.Equal(t, 0, bytes.Compare(body, result))
	assert.True(t, &body[0] == &result[0], "expected the exact same underlying array to be returned")
}

func TestStripVLLMOnlySamplingParams_InvalidJSON(t *testing.T) {
	body := []byte(`{"repetition_penalty": not valid json`)
	result := StripVLLMOnlySamplingParams(body)
	assert.Equal(t, body, result, "invalid JSON should be returned unchanged rather than dropped")
}

func TestIsReasoningModel(t *testing.T) {
	tests := map[string]bool{
		"o1":                       true,
		"o1-pro":                   true,
		"o3-mini":                  true,
		"o3-pro":                   true,
		"o4-mini":                  true,
		"gpt-5":                    true,
		"gpt-5-pro":                true,
		"gpt-5.2-codex":            true,
		"gpt-6-sol":                true,
		"openai/gpt-6-luna":        true,
		"global.openai.gpt-6-luna": true,
		"us.openai.gpt-5.6-sol":    true,
		"openai.gpt-oss-120b-1:0":  false,
		"gpt-4o":                   false,
		"gpt-4o-mini":              false,
		"gpt-4.1":                  false,
		"gpt-4.1-mini":             false,
		"anthropic/claude-opus":    false,
		"qwen3.8-omni-flash":       false,
		"gemini-2.5-flash":         false,
	}
	for model, want := range tests {
		assert.Equal(t, want, IsReasoningModel(model), model)
	}
}

func TestSupportsReasoningEffortNone(t *testing.T) {
	tests := map[string]bool{
		"qwen4-35b-a3b":            true,
		"qwen/qwen4-35b-a3b":       true,
		"qwen4-max":                true,
		"qwen3-32b":                false,
		"gpt-6-sol":                true,
		"openai/gpt-6-luna":        true,
		"global.openai.gpt-6-luna": true,
		"us.openai.gpt-5.6-sol":    true,
		"gpt-6-astra":              false,
		"gpt-5.1":                  true,
		"gpt-5.6-terra":            true,
		"openai/gpt-5.4-mini":      true,
		"gpt-5":                    false,
		"gpt-5-mini":               false,
		"gpt-5.0":                  false,
		"gpt-5.2-codex":            false,
		"gpt-5.4-pro":              false,
		"gpt-5.1-chat-latest":      false,
		"gpt-4o-mini":              false,
		"o3":                       false,
		"qwen3.8-omni-flash":       false,
		"anthropic/claude-opus":    false,
	}
	for model, want := range tests {
		assert.Equal(t, want, SupportsReasoningEffortNone(model), model)
	}
}

func TestRejectsReasoningEffort(t *testing.T) {
	for model, want := range map[string]bool{
		"gpt-4o":                                   true,
		"gpt-4o-mini-2024-07-18":                   true,
		"openai/gpt-4.1":                           true,
		"gpt-4.1-mini":                             true,
		"gpt-4.1-no-reasoning":                     true,
		"ministral-3b-2512":                        true,
		"mistralai/Ministral-8B-2512":              true,
		"reasoning-gateway/ministral-8b-2512":      true,
		"codestral-2508":                           true,
		"voxtral-small-2507":                       true,
		"mistral-large-2512":                       true,
		"mistralai/Ministral-3-14B-Reasoning-2512": false,
		"mistral-large-4-0":                        false,
		"mistral-small-2603":                       false,
		"mistral-5-nano":                           false,
		"gpt-4":                                    false,
		"gpt-5.4-mini":                             false,
		"gpt-oss-120b":                             false,
		"o3":                                       false,
		"deepseek-v4-flash":                        false,
		"claude-haiku-4-5":                         false,
	} {
		assert.Equal(t, want, RejectsReasoningEffort(model), model)
	}
}

func TestReplaceBodyParam_NestedReasoningEffortAndBigInt(t *testing.T) {
	// nested reasoning.effort "high" keeps reasoning on, so sampling params go
	out := ReplaceBodyParam("gpt-5.1", []byte(`{"reasoning":{"effort":"high"},"temperature":0.5}`))
	if strings.Contains(string(out), "temperature") {
		t.Fatalf("temperature must be dropped with nested effort high: %s", out)
	}
	// large integers must survive untouched (no float64 round-trip)
	out = ReplaceBodyParam("gpt-5.1", []byte(`{"seed":9007199254740993,"reasoning_effort":"none","temperature":0.5}`))
	if !strings.Contains(string(out), "9007199254740993") || !strings.Contains(string(out), "temperature") {
		t.Fatalf("seed must be preserved and temperature kept: %s", out)
	}
}
