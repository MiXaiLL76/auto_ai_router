package anthropic

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenAIToAnthropic_ToolResultCacheControl(t *testing.T) {
	tests := []struct {
		name    string
		message string
		want    string
	}{
		{
			name:    "message marker",
			message: `{"role":"tool","tool_call_id":"call_1","content":"result","cache_control":{"type":"ephemeral","ttl":"1h"}}`,
			want:    `{"type":"tool_result","tool_use_id":"call_1","content":[{"type":"text","text":"result"}],"cache_control":{"type":"ephemeral","ttl":"1h"}}`,
		},
		{
			name:    "last part marker",
			message: `{"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"start"},{"type":"text","text":"end","cache_control":{"type":"ephemeral","ttl":"5m"}}],"cache_control":{}}`,
			want:    `{"type":"tool_result","tool_use_id":"call_1","content":[{"type":"text","text":"start"},{"type":"text","text":"end"}],"cache_control":{"type":"ephemeral","ttl":"5m"}}`,
		},
		{
			name:    "message marker takes precedence",
			message: `{"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"result","cache_control":{"type":"ephemeral","ttl":"1h"}}],"cache_control":{"type":"ephemeral"}}`,
			want:    `{"type":"tool_result","tool_use_id":"call_1","content":[{"type":"text","text":"result"}],"cache_control":{"type":"ephemeral"}}`,
		},
		{
			name:    "earlier marker must not cover the suffix",
			message: `{"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"cached","cache_control":{"type":"ephemeral"}},{"type":"text","text":"suffix"}]}`,
			want:    `{"type":"tool_result","tool_use_id":"call_1","content":[{"type":"text","text":"cached","cache_control":{"type":"ephemeral"}},{"type":"text","text":"suffix"}]}`,
		},
		{
			name:    "no valid marker",
			message: `{"role":"tool","tool_call_id":"call_1","content":"result","cache_control":{"type":"persistent"}}`,
			want:    `{"type":"tool_result","tool_use_id":"call_1","content":[{"type":"text","text":"result"}]}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(`{"model":"claude-opus-5-5","messages":[` + tt.message +
				`,{"role":"tool","tool_call_id":"call_2","content":"other result"}]}`)
			converted, err := OpenAIToAnthropic(body, "", true, nil)
			require.NoError(t, err)

			messages := parseBody(t, converted)["messages"].([]interface{})
			require.Len(t, messages, 1)
			results := messages[0].(map[string]interface{})["content"].([]interface{})
			require.Len(t, results, 2)
			first, err := json.Marshal(results[0])
			require.NoError(t, err)
			assert.JSONEq(t, tt.want, string(first))
			second, err := json.Marshal(results[1])
			require.NoError(t, err)
			assert.JSONEq(t, `{"type":"tool_result","tool_use_id":"call_2","content":[{"type":"text","text":"other result"}]}`, string(second))
		})
	}
}

func TestOpenAIToAnthropic_AdaptiveThinkingDisplay(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{
			name: "reasoning effort requests summary",
			body: `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"test"}],"reasoning_effort":"high"}`,
		},
		{
			name: "reasoning object requests summary",
			body: `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"test"}],"reasoning":{"effort":"high"}}`,
		},
		{
			name: "extra body reasoning requests summary",
			body: `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"test"}],"extra_body":{"reasoning":{"effort":"high"}}}`,
		},
		{
			name: "native display is preserved",
			body: `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"test"}],"thinking":{"type":"adaptive","effort":"high","display":"summarized"}}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, err := OpenAIToAnthropic([]byte(tt.body), "claude-opus-4-8", true, nil)
			require.NoError(t, err)

			var request map[string]interface{}
			require.NoError(t, json.Unmarshal(result, &request))
			thinking := request["thinking"].(map[string]interface{})
			assert.Equal(t, "adaptive", thinking["type"])
			assert.Equal(t, "summarized", thinking["display"])
			assert.Equal(t, "high", request["output_config"].(map[string]interface{})["effort"])
		})
	}
}

func TestOpenAIToAnthropic_SamplingParamsDroppedForNewModels(t *testing.T) {
	// temperature / top_p / top_k must be stripped for models that reject them
	// (Claude Opus 4.7+), so an OpenAI-style temperature=0 does not 400 on an
	// Anthropic-wire route (CometAPI / Bedrock). Older models keep them.
	body := `{"model":"M","messages":[{"role":"user","content":"hi"}],"temperature":0,"top_p":0.5,"extra_body":{"top_k":10}}`

	dropped := []string{
		"claude-opus-4-7", "claude-opus-4-8", "claude-opus-5",
		"claude-sonnet-5", "claude-fable-5", "claude-fable-5-1",
		"claude-mythos-5",
		// Future minors/families must be covered automatically by the version parser,
		// without editing the classifier (this is the whole point of not hardcoding a list).
		"claude-opus-4-9", "claude-opus-4-10", "claude-haiku-5",
	}
	for _, m := range dropped {
		t.Run("dropped/"+m, func(t *testing.T) {
			result, err := OpenAIToAnthropic([]byte(body), m, false, nil)
			require.NoError(t, err)
			var req map[string]interface{}
			require.NoError(t, json.Unmarshal(result, &req))
			_, hasTemp := req["temperature"]
			_, hasTopP := req["top_p"]
			_, hasTopK := req["top_k"]
			assert.False(t, hasTemp, "temperature must be dropped for %s", m)
			assert.False(t, hasTopP, "top_p must be dropped for %s", m)
			assert.False(t, hasTopK, "top_k must be dropped for %s", m)
		})
	}

	kept := []string{"claude-opus-4-6", "claude-sonnet-4-6", "claude-sonnet-4-5", "claude-haiku-4-5"}
	for _, m := range kept {
		t.Run("kept/"+m, func(t *testing.T) {
			result, err := OpenAIToAnthropic([]byte(body), m, false, nil)
			require.NoError(t, err)
			var req map[string]interface{}
			require.NoError(t, json.Unmarshal(result, &req))
			assert.Equal(t, float64(0), req["temperature"], "temperature must be preserved for %s", m)
			assert.Equal(t, 0.5, req["top_p"], "top_p must be preserved for %s", m)
			assert.Equal(t, float64(10), req["top_k"], "top_k (from extra_body) must be preserved for %s", m)
		})
	}
}

// TestSamplingRemoved locks the model-classification boundary directly, so the version
// parser cannot silently drift from the "Opus 4.7+" spec or from isAdaptiveThinkingModel.
func TestSamplingRemoved(t *testing.T) {
	drop := []string{
		// current shipping models
		"claude-opus-4-7", "claude-opus-4-8", "claude-opus-5",
		"claude-sonnet-5", "claude-fable-5", "claude-fable-5-1", "claude-mythos-5",
		// dotted (CometAPI) and platform/date-suffixed forms
		"claude-opus-4.7", "us.anthropic.claude-opus-4-7-20250101-v1:0",
		"global.anthropic.claude-opus-4-8",
		// future minors/families the parser must catch without a code edit
		"claude-opus-4-9", "claude-opus-4-10", "claude-haiku-5", "claude-sonnet-6",
		// bare / preview Mythos (no claude-...-5 form) — still new-gen
		"mythos-5", "mythos-5-preview", "claude-mythos-preview",
	}
	for _, m := range drop {
		assert.True(t, SamplingRemoved(m), "SamplingRemoved(%q) should be true", m)
	}

	keep := []string{
		"claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-5", "claude-sonnet-4-5",
		"claude-haiku-4-5", "claude-3-5-sonnet-20241022", "claude-3-opus-20240229",
		"claude-opus-4-20250514", // bare 4.x base with a date suffix, not a real 4.6+ minor
		"gpt-5", "deepseek-v4-flash", "",
	}
	for _, m := range keep {
		assert.False(t, SamplingRemoved(m), "SamplingRemoved(%q) should be false", m)
	}
}

func TestOpenAIToAnthropic_ResponseFormatJSONSchemaIncludesSchema(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-sonnet-4-6",
		"messages":[{"role":"user","content":"Where do you live?"}],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"location_info",
				"schema":{
					"type":"object",
					"properties":{"city":{"type":"string"}},
					"required":["city"]
				},
				"strict":true
			}
		}
	}`), "claude-sonnet-4-6", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))

	// json_schema must go through native Structured Outputs (output_config.format),
	// enforced by the API, not a system-prompt suggestion the model can ignore.
	_, hasSystem := request["system"]
	assert.False(t, hasSystem, "json_schema must not fall back to a system-prompt instruction")

	format := request["output_config"].(map[string]interface{})["format"].(map[string]interface{})
	assert.Equal(t, "json_schema", format["type"])

	// The model must see the actual field name from the schema, not just a
	// generic "respond with JSON" instruction - otherwise it invents its own
	// field names (observed: "location" instead of the schema's "city").
	schema := format["schema"].(map[string]interface{})
	assert.Equal(t, []interface{}{"city"}, schema["required"])
	assert.Contains(t, schema["properties"], "city")
}

// TestOpenAIToAnthropic_ResponseFormatJSONSchemaAddsMissingAdditionalProperties
// covers the live-reproduced bug: Anthropic's native Structured Outputs
// requires "additionalProperties": false on every object node explicitly --
// unlike OpenAI, which only requires it under strict:true. A client's
// non-strict schema (or any schema that simply omits the key, object or
// nested) 400s outright there without this normalization:
// "output_config.format.schema: For 'object' type, 'additionalProperties'
// must be explicitly set to false".
func TestOpenAIToAnthropic_ResponseFormatJSONSchemaAddsMissingAdditionalProperties(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-haiku-4-5",
		"messages":[{"role":"user","content":"classify this"}],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"result",
				"schema":{
					"type":"object",
					"properties":{
						"title_ru":{"type":"string","maxLength":400},
						"blocks":{"type":"array","items":{"type":"string","enum":["I","II"]}}
					},
					"required":["title_ru"]
				},
				"strict":false
			}
		}
	}`), "claude-haiku-4-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	schema := request["output_config"].(map[string]interface{})["format"].(map[string]interface{})["schema"].(map[string]interface{})

	assert.Equal(t, false, schema["additionalProperties"], "top-level object node must get additionalProperties:false")
	// The client's actual constraints (enum, maxLength, required) must survive
	// the normalization untouched -- this isn't a fallback to a generic
	// "respond with JSON" instruction, the schema is still enforced.
	assert.Equal(t, []interface{}{"title_ru"}, schema["required"])
	properties := schema["properties"].(map[string]interface{})
	assert.EqualValues(t, 400, properties["title_ru"].(map[string]interface{})["maxLength"])
}

// TestOpenAIToAnthropic_ResponseFormatJSONSchemaNormalizesNestedObjectWithoutExplicitType
// covers a nested object schema that has no explicit "type": "object" at
// all -- a "properties" key alone is a near-universal real-world signal of
// an object node, so it must be normalized too, not just the schema root.
func TestOpenAIToAnthropic_ResponseFormatJSONSchemaNormalizesNestedObjectWithoutExplicitType(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-haiku-4-5",
		"messages":[{"role":"user","content":"test"}],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"result",
				"schema":{
					"type":"object",
					"properties":{
						"address":{
							"properties":{"city":{"type":"string"}}
						}
					}
				}
			}
		}
	}`), "claude-haiku-4-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	schema := request["output_config"].(map[string]interface{})["format"].(map[string]interface{})["schema"].(map[string]interface{})
	address := schema["properties"].(map[string]interface{})["address"].(map[string]interface{})

	assert.Equal(t, false, schema["additionalProperties"])
	assert.Equal(t, false, address["additionalProperties"], "nested object with only 'properties' (no explicit type) must be normalized too")
}

// TestOpenAIToAnthropic_ResponseFormatJSONSchemaPreservesExplicitAdditionalProperties
// covers the case where the client already set additionalProperties
// themselves (true, or a nested schema) -- the normalizer must never
// override an explicit choice, only fill in an absent one.
func TestOpenAIToAnthropic_ResponseFormatJSONSchemaPreservesExplicitAdditionalProperties(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-haiku-4-5",
		"messages":[{"role":"user","content":"test"}],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"result",
				"schema":{
					"type":"object",
					"properties":{"city":{"type":"string"}},
					"additionalProperties":true
				}
			}
		}
	}`), "claude-haiku-4-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	schema := request["output_config"].(map[string]interface{})["format"].(map[string]interface{})["schema"].(map[string]interface{})
	assert.Equal(t, true, schema["additionalProperties"], "explicit client choice must not be overridden")
}

// TestOpenAIToAnthropic_ResponseFormatJSONSchemaDropsTypeUnionAlongsideEnum
// covers a live-reproduced Anthropic validator quirk: a nullable enum field
// shaped as OpenAI's own convention (type: ["string","null"], enum includes
// null as a member) makes Anthropic reject every enum value against the
// union as a whole -- "Invalid schema: Enum value 'derailment' does not
// match declared type '['string', 'null']'" -- even though "derailment"
// plainly satisfies the "string" half. "enum" is already fully
// self-describing (null is one of its own members here), so the redundant
// "type" array is dropped; a single-string "type" alongside "enum" is left
// alone since that combination works fine.
func TestOpenAIToAnthropic_ResponseFormatJSONSchemaDropsTypeUnionAlongsideEnum(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-haiku-4-5",
		"messages":[{"role":"user","content":"test"}],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"result",
				"schema":{
					"type":"object",
					"properties":{
						"incident_type":{
							"enum":["derailment","collision",null],
							"type":["string","null"]
						},
						"title":{"enum":["a","b"],"type":"string"}
					}
				}
			}
		}
	}`), "claude-haiku-4-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	schema := request["output_config"].(map[string]interface{})["format"].(map[string]interface{})["schema"].(map[string]interface{})
	properties := schema["properties"].(map[string]interface{})

	incidentType := properties["incident_type"].(map[string]interface{})
	_, hasType := incidentType["type"]
	assert.False(t, hasType, "the union-typed \"type\" array must be dropped when \"enum\" is present")
	assert.Equal(t, []interface{}{"derailment", "collision", nil}, incidentType["enum"], "enum itself, including its null member, must survive untouched")

	// A single-string "type" alongside "enum" is a different, working
	// combination -- must not be touched by this fixup.
	title := properties["title"].(map[string]interface{})
	assert.Equal(t, "string", title["type"])
}

// TestApplyJSONResponseFormat_NonstandardKeywords covers a live-reproduced 400 of
// Claude 5.6: "property 'nullable' ... is not supported, because it is not a JSON
// Schema keyword". Claude 5.5 and older take the same schema.
func TestApplyJSONResponseFormat_NonstandardKeywords(t *testing.T) {
	const schema = `{
		"type":"object","nullable":false,"x-order":1,
		"properties":{
			"color":{"type":"string","enum":["red","blue"],"nullable":true},
			"owner":{"$ref":"#/$defs/Owner","nullable":true},
			"tags":{"type":"array","items":{"type":"string","nullable":true,"example":"x"}},
			"nullable":{"type":"boolean","nullable":false},
			"x-order":{"type":"string"}
		},
		"$defs":{"Owner":{"type":"object","properties":{"name":{"type":"string","x-order":1}}}}
	}`
	const converted = `{
		"type":"object","additionalProperties":false,
		"properties":{
			"color":{"anyOf":[{"type":"string","enum":["red","blue"]},{"type":"null"}]},
			"owner":{"anyOf":[{"$ref":"#/$defs/Owner"},{"type":"null"}]},
			"tags":{"type":"array","items":{"anyOf":[{"type":"string"},{"type":"null"}]}},
			"nullable":{"type":"boolean"},
			"x-order":{"type":"string"}
		},
		"$defs":{"Owner":{
			"type":"object","additionalProperties":false,
			"properties":{"name":{"type":"string"}}
		}}
	}`
	for _, tc := range []struct {
		model string
		drops bool
	}{
		{"claude-opus-5-6", true},
		{"policy/claude-sonnet-5.6", true},
		{"claude-opus-5-5", false},
		{"claude-haiku-4-5", false},
	} {
		t.Run(tc.model, func(t *testing.T) {
			var in interface{}
			require.NoError(t, json.Unmarshal([]byte(schema), &in))
			req := &AnthropicRequest{Model: tc.model}
			ApplyJSONResponseFormat(req, "json_schema", in)
			got, err := json.Marshal(req.OutputConfig.Format.Schema)
			require.NoError(t, err)
			if tc.drops {
				assert.JSONEq(t, converted, string(got))
			} else {
				assert.Contains(t, string(got), `"nullable":true`)
				assert.Contains(t, string(got), `"x-order":1`)
			}
			after, err := json.Marshal(in)
			require.NoError(t, err)
			assert.JSONEq(t, schema, string(after), "the client's schema must not be changed in place")
		})
	}
}

// TestApplyJSONResponseFormat_NonstandardKeywordsNestedContainers covers a
// PR-Agent finding on #578: nonstandard keywords must also be removed from
// every container that holds sub-schemas (oneOf, tuple items, conditional and
// assertion keywords, schema maps), or Claude 5.6 rejects the schema with a 400
// for a keyword nested in one of them.
func TestApplyJSONResponseFormat_NonstandardKeywordsNestedContainers(t *testing.T) {
	for _, tc := range []struct {
		name    string
		schema  string
		dropsTo string
	}{
		{
			name:    "oneOf",
			schema:  `{"type":"object","properties":{"a":{"oneOf":[{"type":"string","nullable":true},{"type":"number"}]}}}`,
			dropsTo: `{"type":"object","additionalProperties":false,"properties":{"a":{"oneOf":[{"anyOf":[{"type":"string"},{"type":"null"}]},{"type":"number"}]}}}`,
		},
		{
			name:    "tuple items and prefixItems",
			schema:  `{"type":"array","items":[{"type":"string","nullable":true,"x-a":1},{"type":"number"}],"additionalItems":{"type":"boolean","nullable":true},"prefixItems":[{"type":"string","nullable":true,"example":"x"}]}`,
			dropsTo: `{"type":"array","items":[{"anyOf":[{"type":"string"},{"type":"null"}]},{"type":"number"}],"additionalItems":{"anyOf":[{"type":"boolean"},{"type":"null"}]},"prefixItems":[{"anyOf":[{"type":"string"},{"type":"null"}]}]}`,
		},
		{
			name:    "not if then else contains propertyNames",
			schema:  `{"not":{"type":"string","nullable":true,"x-n":1},"if":{"type":"string","nullable":true},"then":{"type":"string","nullable":true},"else":{"type":"string","nullable":true},"contains":{"type":"string","nullable":true},"propertyNames":{"type":"string","nullable":true,"example":"p"}}`,
			dropsTo: `{"not":{"anyOf":[{"type":"string"},{"type":"null"}]},"if":{"anyOf":[{"type":"string"},{"type":"null"}]},"then":{"anyOf":[{"type":"string"},{"type":"null"}]},"else":{"anyOf":[{"type":"string"},{"type":"null"}]},"contains":{"anyOf":[{"type":"string"},{"type":"null"}]},"propertyNames":{"anyOf":[{"type":"string"},{"type":"null"}]}}`,
		},
		{
			name:    "patternProperties dependentSchemas dependencies",
			schema:  `{"type":"object","patternProperties":{"^s_":{"type":"string","nullable":true,"x-order":1}},"dependentSchemas":{"a":{"type":"string","nullable":true}},"dependencies":{"b":{"type":"string","nullable":true},"c":["d"]}}`,
			dropsTo: `{"type":"object","additionalProperties":false,"patternProperties":{"^s_":{"anyOf":[{"type":"string"},{"type":"null"}]}},"dependentSchemas":{"a":{"anyOf":[{"type":"string"},{"type":"null"}]}},"dependencies":{"b":{"anyOf":[{"type":"string"},{"type":"null"}]},"c":["d"]}}`,
		},
		{
			name:    "additionalProperties and unevaluatedProperties",
			schema:  `{"type":"object","additionalProperties":{"type":"string","nullable":true,"example":"e"},"unevaluatedProperties":{"type":"string","nullable":true}}`,
			dropsTo: `{"type":"object","additionalProperties":{"anyOf":[{"type":"string"},{"type":"null"}]},"unevaluatedProperties":{"anyOf":[{"type":"string"},{"type":"null"}]}}`,
		},
		{
			name:    "literal data is not a schema",
			schema:  `{"type":"object","properties":{"cfg":{"type":"object","default":{"nullable":true,"x-note":"keep"}}}}`,
			dropsTo: `{"type":"object","additionalProperties":false,"properties":{"cfg":{"type":"object","additionalProperties":false,"default":{"nullable":true,"x-note":"keep"}}}}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var in interface{}
			require.NoError(t, json.Unmarshal([]byte(tc.schema), &in))
			req := &AnthropicRequest{Model: "claude-opus-5-6"}
			ApplyJSONResponseFormat(req, "json_schema", in)
			got, err := json.Marshal(req.OutputConfig.Format.Schema)
			require.NoError(t, err)
			assert.JSONEq(t, tc.dropsTo, string(got))
			after, err := json.Marshal(in)
			require.NoError(t, err)
			assert.JSONEq(t, tc.schema, string(after), "the client's schema must not be changed in place")

			var older interface{}
			require.NoError(t, json.Unmarshal([]byte(tc.schema), &older))
			oldReq := &AnthropicRequest{Model: "claude-opus-5-5"}
			ApplyJSONResponseFormat(oldReq, "json_schema", older)
			oldOut, err := json.Marshal(oldReq.OutputConfig.Format.Schema)
			require.NoError(t, err)
			assert.Contains(t, string(oldOut), `"nullable":true`, "older models keep the schema")
		})
	}
}

// TestOpenAIToAnthropic_ResponseFormatJSONSchemaDropsNumberMinMax covers the
// third layer of the same live-reproduced incident: Anthropic's Structured
// Outputs schema support doesn't include "minimum"/"maximum" on numeric
// nodes at all -- "output_config.format.schema: For 'number' type,
// properties maximum, minimum are not supported" -- so they're dropped
// rather than sent through to 400. Applied to both "number" and "integer".
func TestOpenAIToAnthropic_ResponseFormatJSONSchemaDropsNumberMinMax(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-haiku-4-5",
		"messages":[{"role":"user","content":"test"}],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"result",
				"schema":{
					"type":"object",
					"properties":{
						"relevance":{"type":"number","minimum":0,"maximum":1},
						"count":{"type":"integer","minimum":0,"maximum":100},
						"title":{"type":"string","maxLength":400}
					}
				}
			}
		}
	}`), "claude-haiku-4-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	schema := request["output_config"].(map[string]interface{})["format"].(map[string]interface{})["schema"].(map[string]interface{})
	properties := schema["properties"].(map[string]interface{})

	relevance := properties["relevance"].(map[string]interface{})
	_, hasMin := relevance["minimum"]
	_, hasMax := relevance["maximum"]
	assert.False(t, hasMin, "minimum must be dropped from a number node")
	assert.False(t, hasMax, "maximum must be dropped from a number node")
	assert.Equal(t, "number", relevance["type"], "the type itself must survive")

	count := properties["count"].(map[string]interface{})
	_, hasMin = count["minimum"]
	_, hasMax = count["maximum"]
	assert.False(t, hasMin, "minimum must be dropped from an integer node too")
	assert.False(t, hasMax, "maximum must be dropped from an integer node too")

	// Constraints on unrelated types must not be touched by this fixup.
	title := properties["title"].(map[string]interface{})
	assert.EqualValues(t, 400, title["maxLength"])
}

func TestOpenAIToAnthropic_ResponseFormatJSONObjectForbidsMarkdownFences(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-sonnet-4-6",
		"messages":[{"role":"user","content":"test"}],
		"response_format":{"type":"json_object"}
	}`), "claude-sonnet-4-6", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	system, ok := request["system"].(string)
	require.True(t, ok)
	assert.Contains(t, system, "no markdown code fences")
}

func TestOpenAIToAnthropic_ResponseFormatJSONObjectAppendsToExistingSystem(t *testing.T) {
	// Regression test: the JSON instruction used to be injected before the real
	// system message was assigned, so the unconditional `anthropicReq.System =
	// systemContent` a few lines later silently discarded it whenever the
	// request carried its own system message.
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-sonnet-4-6",
		"messages":[
			{"role":"system","content":"You are a helpful assistant."},
			{"role":"user","content":"test"}
		],
		"response_format":{"type":"json_object"}
	}`), "claude-sonnet-4-6", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	system, ok := request["system"].(string)
	require.True(t, ok)
	assert.Contains(t, system, "You are a helpful assistant.")
	assert.Contains(t, system, "no markdown code fences")
}

func TestOpenAIToAnthropic_ResponseFormatJSONSchemaPreservesExistingSystem(t *testing.T) {
	// json_schema now goes through output_config.format, not the system prompt,
	// so an existing system message must survive untouched.
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-sonnet-4-6",
		"messages":[
			{"role":"system","content":"You are a helpful assistant."},
			{"role":"user","content":"Where do you live?"}
		],
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"location_info",
				"schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},
				"strict":true
			}
		}
	}`), "claude-sonnet-4-6", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	system, ok := request["system"].(string)
	require.True(t, ok)
	assert.Equal(t, "You are a helpful assistant.", system)
	assert.Equal(t, "json_schema", request["output_config"].(map[string]interface{})["format"].(map[string]interface{})["type"])
}

func TestOpenAIToAnthropic_ResponseFormatJSONSchemaMergesWithThinkingEffort(t *testing.T) {
	// Both live under output_config, so setting the schema format must not
	// clobber an effort value already set by adaptive thinking, or vice versa.
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-opus-5",
		"messages":[{"role":"user","content":"test"}],
		"reasoning_effort":"high",
		"response_format":{
			"type":"json_schema",
			"json_schema":{
				"name":"location_info",
				"schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},
				"strict":true
			}
		}
	}`), "claude-opus-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	outputConfig := request["output_config"].(map[string]interface{})
	assert.Equal(t, "high", outputConfig["effort"])
	assert.Equal(t, "json_schema", outputConfig["format"].(map[string]interface{})["type"])
}

func TestOpenAIToAnthropic_ReasoningEffortPrecedence(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-opus-5",
		"messages":[{"role":"user","content":"test"}],
		"reasoning_effort":"low",
		"extra_body":{"reasoning":{"effort":"medium"}},
		"reasoning":{"effort":"high"}
	}`), "claude-opus-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	assert.Equal(t, "high", request["output_config"].(map[string]interface{})["effort"])
}

// TestOpenAIToAnthropic_ReasoningObjectCanDisableTopLevelEffort checks that
// a nested reasoning.effort of "none" wins over a top-level reasoning_effort
// and turns thinking off.
//
// Opus 5 thinks by default and takes an explicit "disabled" to say otherwise,
// so the request must carry that field: without it the model reasons anyway
// and the client gets exactly the behaviour it asked to avoid.
func TestOpenAIToAnthropic_ReasoningObjectCanDisableTopLevelEffort(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-opus-5",
		"messages":[{"role":"user","content":"test"}],
		"reasoning_effort":"high",
		"reasoning":{"effort":"none"}
	}`), "claude-opus-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	require.Contains(t, request, "thinking")
	assert.Equal(t, "disabled", request["thinking"].(map[string]interface{})["type"])
	assert.NotContains(t, request, "output_config")
}

func TestOpenAIToAnthropic_ChatFileFileData(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"messages":[{
			"role":"user",
			"content":[{"type":"file","file":{"filename":"test.pdf","file_data":"data:application/pdf;base64,JVBERi0="}}]
		}]
	}`)

	result, err := OpenAIToAnthropic(body, "claude-sonnet-4-5", true, nil)
	require.NoError(t, err)

	block := firstAnthropicUserBlock(t, result)
	assert.Equal(t, "document", block["type"])
	source := block["source"].(map[string]interface{})
	assert.Equal(t, "base64", source["type"])
	assert.Equal(t, "application/pdf", source["media_type"])
	assert.Equal(t, "JVBERi0=", source["data"])
}

func TestOpenAIToAnthropic_ChatFileFileIDUnsupported(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"messages":[{
			"role":"user",
			"content":[{"type":"file","file":{"file_id":"file-abc"}}]
		}]
	}`)

	_, err := OpenAIToAnthropic(body, "claude-sonnet-4-5", true, nil)
	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.True(t, errors.As(err, &validationErr))
	assert.Equal(t, "messages.content.file.file_id", validationErr.Param)
	assert.Equal(t, "file_id is not supported for this route", validationErr.Message)
	assert.NotContains(t, err.Error(), "Anthropic")
}

// TestOpenAIToAnthropic_MaxTokensWrongTypeReportsParam covers a client that sends
// max_tokens as a string ("five") instead of a number, which must classify as a
// validation error naming the offending param instead of falling through to a
// generic 500.
func TestOpenAIToAnthropic_MaxTokensWrongTypeReportsParam(t *testing.T) {
	body := []byte(`{"model":"claude-haiku-4-5","messages":[{"role":"user","content":"Say OK."}],"max_tokens":"five"}`)

	_, err := OpenAIToAnthropic(body, "claude-haiku-4-5", true, nil)
	testhelpers.RequireValidationError(t, err, "max_tokens", "invalid_type")
}

// TestOpenAIToBedrock_MaxTokensWrongTypeReportsParam covers the Bedrock request path,
// which builds on top of OpenAIToAnthropic (converter.go gates Bedrock+Anthropic models
// through OpenAIToBedrock, which calls OpenAIToAnthropic first). Confirms the
// classification fix above propagates through unchanged rather than needing its own fix.
func TestOpenAIToBedrock_MaxTokensWrongTypeReportsParam(t *testing.T) {
	body := []byte(`{"model":"claude-haiku-4-5","messages":[{"role":"user","content":"Say OK."}],"max_tokens":"five"}`)

	_, err := OpenAIToBedrock(body, "claude-haiku-4-5", nil)
	testhelpers.RequireValidationError(t, err, "max_tokens", "invalid_type")
}

func TestOpenAIToAnthropic_ChatPDFAsImageURLRejected(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"messages":[{
			"role":"user",
			"content":[{"type":"image_url","image_url":{"url":"data:application/pdf;base64,JVBERi0="}}]
		}]
	}`)

	_, err := OpenAIToAnthropic(body, "claude-sonnet-4-5", true, nil)
	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.True(t, errors.As(err, &validationErr))
	assert.Equal(t, "messages.content.image_url.url", validationErr.Param)
}

func TestOpenAIToAnthropic_ChatImageURLJPEGStillWorks(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"messages":[{
			"role":"user",
			"content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,/9j/4AAQ"}}]
		}]
	}`)

	result, err := OpenAIToAnthropic(body, "claude-sonnet-4-5", true, nil)
	require.NoError(t, err)

	block := firstAnthropicUserBlock(t, result)
	assert.Equal(t, "image", block["type"])
	source := block["source"].(map[string]interface{})
	assert.Equal(t, "base64", source["type"])
	assert.Equal(t, "image/jpeg", source["media_type"])
	assert.Equal(t, "/9j/4AAQ", source["data"])
}

func TestOpenAIToAnthropic_ChatImageURLPNGStillWorks(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"messages":[{
			"role":"user",
			"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]
		}]
	}`)

	result, err := OpenAIToAnthropic(body, "claude-sonnet-4-5", true, nil)
	require.NoError(t, err)

	block := firstAnthropicUserBlock(t, result)
	assert.Equal(t, "image", block["type"])
	source := block["source"].(map[string]interface{})
	assert.Equal(t, "base64", source["type"])
	assert.Equal(t, "image/png", source["media_type"])
	assert.Equal(t, "iVBORw0KGgo=", source["data"])
}

func TestOpenAIToAnthropic_ChatNativeDocument(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"messages":[{
			"role":"user",
			"content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]
		}]
	}`)

	result, err := OpenAIToAnthropic(body, "claude-sonnet-4-5", true, nil)
	require.NoError(t, err)

	block := firstAnthropicUserBlock(t, result)
	assert.Equal(t, "document", block["type"])
	source := block["source"].(map[string]interface{})
	assert.Equal(t, "base64", source["type"])
	assert.Equal(t, "application/pdf", source["media_type"])
	assert.Equal(t, "JVBERi0=", source["data"])
}

// TestOpenAIToAnthropic_NonClaudeModelDefaultsThinkingDisabled verifies that
// requests for a non-Claude model (reached through this same Anthropic-shaped
// conversion path via a multi-vendor gateway like CometAPI/ProMan) get an
// explicit "thinking":{"type":"disabled"} when the caller didn't ask for
// reasoning. Unlike Claude, some backends (e.g. Gemini) default to
// autonomous thinking when the field is simply absent, which silently burns
// the max_tokens budget on invisible reasoning and truncates the visible
// answer.
func TestOpenAIToAnthropic_NonClaudeModelDefaultsThinkingDisabled(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"gemini-3.5-flash",
		"messages":[{"role":"user","content":"test"}],
		"max_tokens":100
	}`), "gemini-3.5-flash", false, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	thinking, ok := request["thinking"].(map[string]interface{})
	require.True(t, ok, "expected an explicit thinking config, got %v", request["thinking"])
	assert.Equal(t, "disabled", thinking["type"])
}

// TestOpenAIToAnthropic_ClaudeModelOmitsThinkingByDefault verifies the
// default-disable safeguard is scoped to non-Claude models only: real Claude
// requests keep omitting "thinking" entirely when not requested, matching
// existing Anthropic API behavior (see also
// TestOpenAIToAnthropic_ReasoningObjectCanDisableTopLevelEffort).
func TestOpenAIToAnthropic_ClaudeModelOmitsThinkingByDefault(t *testing.T) {
	result, err := OpenAIToAnthropic([]byte(`{
		"model":"claude-opus-5",
		"messages":[{"role":"user","content":"test"}]
	}`), "claude-opus-5", true, nil)
	require.NoError(t, err)

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(result, &request))
	assert.NotContains(t, request, "thinking")
}

// Thinking off on Claude 5 models, which think when "thinking" is omitted: Sonnet 5.5
// takes between_tools ("disabled" is a 400 there), and the gateway default-off sends
// nothing to a model that can't turn thinking off.
func TestOpenAIToAnthropic_ThinkingOffOnClaude5(t *testing.T) {
	convert := func(t *testing.T, body, model string, realBackend bool) map[string]interface{} {
		t.Helper()
		out, err := OpenAIToAnthropic([]byte(body), model, realBackend, nil)
		require.NoError(t, err)
		var request map[string]interface{}
		require.NoError(t, json.Unmarshal(out, &request))
		return request
	}
	const plain = `{"model":"m","messages":[{"role":"user","content":"hi"}]}`
	const none = `{"model":"m","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]}`
	betweenTools := map[string]interface{}{"type": "between_tools"}

	for _, realBackend := range []bool{true, false} {
		got := convert(t, none, "claude-sonnet-5-5", realBackend)
		assert.Equal(t, betweenTools, got["thinking"])
		assert.NotContains(t, got, "temperature")
	}
	assert.Equal(t, betweenTools, convert(t, plain, "claude-sonnet-5-5", false)["thinking"], "gateway default-off")
	for _, model := range []string{"claude-opus-5-5", "claude-opus-5-6", "claude-sonnet-5-6", "claude-fable-5-1", "claude-mythos-5-1"} {
		assert.NotContains(t, convert(t, plain, model, false), "thinking", "%s can't turn thinking off", model)
	}
}

func TestExtractSystemBlocks(t *testing.T) {
	ephemeral := map[string]interface{}{"type": "ephemeral"}

	tests := []struct {
		name    string
		content interface{}
		want    []ContentBlock
	}{
		{
			name:    "string system prompt",
			content: "You are a helpful assistant.",
			want:    []ContentBlock{{Type: "text", Text: "You are a helpful assistant."}},
		},
		{
			name: "array with text blocks",
			content: []interface{}{
				map[string]interface{}{"type": "text", "text": "First instruction."},
				map[string]interface{}{"type": "text", "text": "Second instruction."},
			},
			want: []ContentBlock{
				{Type: "text", Text: "First instruction."},
				{Type: "text", Text: "Second instruction."},
			},
		},
		{
			name: "cache_control preserved",
			content: []interface{}{
				map[string]interface{}{
					"type":          "text",
					"text":          "Cached instruction.",
					"cache_control": ephemeral,
				},
			},
			want: []ContentBlock{
				{Type: "text", Text: "Cached instruction.", CacheControl: ephemeral},
			},
		},
		{
			name: "mixed: one cached one plain",
			content: []interface{}{
				map[string]interface{}{"type": "text", "text": "Plain."},
				map[string]interface{}{"type": "text", "text": "Cached.", "cache_control": ephemeral},
			},
			want: []ContentBlock{
				{Type: "text", Text: "Plain."},
				{Type: "text", Text: "Cached.", CacheControl: ephemeral},
			},
		},
		{
			name: "array with non-text blocks ignored",
			content: []interface{}{
				map[string]interface{}{"type": "text", "text": "Keep this."},
				map[string]interface{}{"type": "image_url", "url": "https://example.com/img.png"},
			},
			want: []ContentBlock{{Type: "text", Text: "Keep this."}},
		},
		{
			name: "array with empty text included as empty block",
			content: []interface{}{
				map[string]interface{}{"type": "text", "text": ""},
			},
			want: []ContentBlock{{Type: "text", Text: ""}},
		},
		{
			name:    "nil returns nil",
			content: nil,
			want:    nil,
		},
		{
			name:    "empty string returns nil",
			content: "",
			want:    nil,
		},
		{
			name:    "non-string non-slice returns nil",
			content: 12345,
			want:    nil,
		},
		{
			name: "array with non-map elements ignored",
			content: []interface{}{
				"not a map",
				map[string]interface{}{"type": "text", "text": "Valid block."},
			},
			want: []ContentBlock{{Type: "text", Text: "Valid block."}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := extractSystemBlocks(tt.content)
			assert.Equal(t, tt.want, got)
		})
	}
}

func firstAnthropicUserBlock(t *testing.T, body []byte) map[string]interface{} {
	t.Helper()

	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(body, &request))
	messages := request["messages"].([]interface{})
	require.NotEmpty(t, messages)
	content := messages[0].(map[string]interface{})["content"].([]interface{})
	require.NotEmpty(t, content)
	return content[0].(map[string]interface{})
}
