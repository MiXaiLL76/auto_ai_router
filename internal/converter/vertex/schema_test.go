package vertex

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConvertMapToGenaiSchema(t *testing.T) {
	t.Run("nil map returns nil", func(t *testing.T) {
		result, err := convertMapToGenaiSchema(nil)
		require.NoError(t, err)
		assert.Nil(t, result)
	})

	t.Run("simple object with string and int properties", func(t *testing.T) {
		data := map[string]interface{}{
			"type": "object",
			"properties": map[string]interface{}{
				"name": map[string]interface{}{
					"type":        "string",
					"description": "The name",
				},
				"age": map[string]interface{}{
					"type": "integer",
				},
			},
			"required": []interface{}{"name"},
		}

		result, err := convertMapToGenaiSchema(data)
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "OBJECT", string(result.Type))
		assert.Contains(t, result.Properties, "name")
		assert.Contains(t, result.Properties, "age")
		assert.Equal(t, "STRING", string(result.Properties["name"].Type))
		assert.Equal(t, "The name", result.Properties["name"].Description)
		assert.Equal(t, "INTEGER", string(result.Properties["age"].Type))
		assert.Equal(t, []string{"name"}, result.Required)
	})

	t.Run("array type with items", func(t *testing.T) {
		data := map[string]interface{}{
			"type": "array",
			"items": map[string]interface{}{
				"type": "string",
			},
		}

		result, err := convertMapToGenaiSchema(data)
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "ARRAY", string(result.Type))
		require.NotNil(t, result.Items)
		assert.Equal(t, "STRING", string(result.Items.Type))
	})

	t.Run("nested objects", func(t *testing.T) {
		data := map[string]interface{}{
			"type": "object",
			"properties": map[string]interface{}{
				"address": map[string]interface{}{
					"type": "object",
					"properties": map[string]interface{}{
						"city": map[string]interface{}{
							"type": "string",
						},
					},
				},
			},
		}

		result, err := convertMapToGenaiSchema(data)
		require.NoError(t, err)
		require.NotNil(t, result)
		require.Contains(t, result.Properties, "address")
		addressSchema := result.Properties["address"]
		assert.Equal(t, "OBJECT", string(addressSchema.Type))
		require.Contains(t, addressSchema.Properties, "city")
		assert.Equal(t, "STRING", string(addressSchema.Properties["city"].Type))
	})

	t.Run("enum values", func(t *testing.T) {
		data := map[string]interface{}{
			"type": "string",
			"enum": []interface{}{"red", "green", "blue"},
		}

		result, err := convertMapToGenaiSchema(data)
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, []string{"red", "green", "blue"}, result.Enum)
	})

	t.Run("numeric constraints", func(t *testing.T) {
		data := map[string]interface{}{
			"type":    "number",
			"minimum": float64(0),
			"maximum": float64(100),
		}

		result, err := convertMapToGenaiSchema(data)
		require.NoError(t, err)
		require.NotNil(t, result)
		require.NotNil(t, result.Minimum)
		assert.Equal(t, float64(0), *result.Minimum)
		require.NotNil(t, result.Maximum)
		assert.Equal(t, float64(100), *result.Maximum)
	})

	t.Run("title and format", func(t *testing.T) {
		data := map[string]interface{}{
			"type":   "string",
			"title":  "Email Address",
			"format": "email",
		}

		result, err := convertMapToGenaiSchema(data)
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "Email Address", result.Title)
		assert.Equal(t, "email", result.Format)
	})

	t.Run("anyOf schemas", func(t *testing.T) {
		data := map[string]interface{}{
			"anyOf": []interface{}{
				map[string]interface{}{"type": "string"},
				map[string]interface{}{"type": "integer"},
			},
		}

		result, err := convertMapToGenaiSchema(data)
		require.NoError(t, err)
		require.NotNil(t, result)
		require.Len(t, result.AnyOf, 2)
		assert.Equal(t, "STRING", string(result.AnyOf[0].Type))
		assert.Equal(t, "INTEGER", string(result.AnyOf[1].Type))
	})
}

func TestConvertOpenAIResponseFormatToGenaiSchema(t *testing.T) {
	t.Run("nil returns nil", func(t *testing.T) {
		result, err := convertOpenAIResponseFormatToGenaiSchema(nil)
		require.NoError(t, err)
		assert.Nil(t, result)
	})

	t.Run("json_object type returns nil", func(t *testing.T) {
		rf := map[string]interface{}{
			"type": "json_object",
		}
		result, err := convertOpenAIResponseFormatToGenaiSchema(rf)
		require.NoError(t, err)
		assert.Nil(t, result)
	})

	t.Run("text type returns nil", func(t *testing.T) {
		rf := map[string]interface{}{
			"type": "text",
		}
		result, err := convertOpenAIResponseFormatToGenaiSchema(rf)
		require.NoError(t, err)
		assert.Nil(t, result)
	})

	t.Run("json_schema with schema", func(t *testing.T) {
		rf := map[string]interface{}{
			"type": "json_schema",
			"json_schema": map[string]interface{}{
				"name": "MyResponse",
				"schema": map[string]interface{}{
					"type": "object",
					"properties": map[string]interface{}{
						"result": map[string]interface{}{
							"type": "string",
						},
					},
				},
			},
		}

		result, err := convertOpenAIResponseFormatToGenaiSchema(rf)
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "MyResponse", result.Title)
		assert.Equal(t, "OBJECT", string(result.Type))
		assert.Contains(t, result.Properties, "result")
	})

	t.Run("json_schema without nested schema falls back to json_schema map", func(t *testing.T) {
		rf := map[string]interface{}{
			"type": "json_schema",
			"json_schema": map[string]interface{}{
				"type": "object",
			},
		}

		result, err := convertOpenAIResponseFormatToGenaiSchema(rf)
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "OBJECT", string(result.Type))
	})

	t.Run("non-map type returns nil", func(t *testing.T) {
		result, err := convertOpenAIResponseFormatToGenaiSchema("invalid")
		require.NoError(t, err)
		assert.Nil(t, result)
	})
}

func TestSchemaReferencePaths(t *testing.T) {
	ref := map[string]any{"$ref": "#/definitions/A"}
	for name, def := range map[string]any{
		"self":           ref,
		"mutual":         map[string]any{"$ref": "#/definitions/B"},
		"anyOf":          map[string]any{"anyOf": []any{ref}},
		"oneOf":          map[string]any{"oneOf": []any{ref}},
		"allOf":          map[string]any{"allOf": []any{ref}},
		"allOf property": map[string]any{"allOf": []any{map[string]any{"$ref": "#/definitions/Base"}}},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := convertMapToGenaiSchema(map[string]any{
				"$ref":        "#/definitions/A",
				"definitions": map[string]any{"A": def, "B": ref, "Base": map[string]any{"properties": map[string]any{"next": ref}}},
			})
			require.ErrorIs(t, err, errRecursiveSchema)
		})
	}
	schema, err := convertMapToGenaiSchema(map[string]any{
		"definitions": map[string]any{"A": map[string]any{"type": "string", "description": "shared"}},
		"properties":  map[string]any{"left": ref, "right": ref},
	})
	require.NoError(t, err)
	for _, key := range []string{"left", "right"} {
		require.Equal(t, "shared", schema.Properties[key].Description)
	}
}

func TestSchemaExpansionLimits(t *testing.T) {
	data := map[string]any{"type": "string"}
	for i := 1; i < maxSchemaDepth; i++ {
		data = map[string]any{"items": data}
	}
	_, err := convertMapToGenaiSchema(data)
	require.NoError(t, err)
	_, err = convertMapToGenaiSchema(map[string]any{"items": data})
	require.ErrorContains(t, err, "depth")

	choices := make([]any, maxSchemaNodes)
	for i := range choices {
		choices[i] = map[string]any{"$ref": "#/$defs/value"}
	}
	_, err = convertMapToGenaiSchema(map[string]any{
		"$defs": map[string]any{"value": map[string]any{"type": "string"}},
		"anyOf": choices,
	})
	require.ErrorContains(t, err, "size")
}

// TestMergeAllOfResolvesRefChain: an allOf member that is itself a $ref to a
// definition which is another $ref must be resolved to the end of the chain,
// not to the first hop -- the old single-hop merge silently dropped the real
// schema and forwarded an empty one.
func TestMergeAllOfResolvesRefChain(t *testing.T) {
	schema, err := convertMapToGenaiSchema(map[string]any{
		"$defs": map[string]any{
			"Base":  map[string]any{"type": "object", "properties": map[string]any{"leaf": map[string]any{"type": "string", "description": "kept"}}},
			"Alias": map[string]any{"$ref": "#/$defs/Base"},
		},
		"allOf": []any{map[string]any{"$ref": "#/$defs/Alias"}},
	})
	require.NoError(t, err)
	require.NotNil(t, schema)
	require.Contains(t, schema.Properties, "leaf", "the whole reference chain must be resolved, not just its first hop")
	assert.Equal(t, "kept", schema.Properties["leaf"].Description)
}

// TestMergeAllOfRejectsCycleThroughAllOf: a schema that is self-referential
// purely through allOf (no top-level $ref) must be rejected as recursive, not
// silently converted into an empty schema.
func TestMergeAllOfRejectsCycleThroughAllOf(t *testing.T) {
	_, err := convertMapToGenaiSchema(map[string]any{
		"$defs": map[string]any{
			"Node": map[string]any{"allOf": []any{map[string]any{"$ref": "#/$defs/Node"}}},
		},
		"allOf": []any{map[string]any{"$ref": "#/$defs/Node"}},
	})
	require.ErrorIs(t, err, errRecursiveSchema)
}

// TestHasNumericEnumIsBounded: HasNumericEnum runs before the bounded
// converter on the same input, so it must not recurse without a limit: a
// literal schema nested thousands of levels deep would overflow the stack
// exactly like the case #561 fixed. The walk is iterative and stops at the
// node budget.
func TestHasNumericEnumIsBounded(t *testing.T) {
	deep := map[string]any{"type": "integer", "enum": []any{float64(1)}}
	for i := 0; i < 50000; i++ {
		deep = map[string]any{"properties": map[string]any{"a": deep}}
	}
	assert.NotPanics(t, func() {
		HasNumericEnum(deep)
	})
}

// TestHasNumericEnumStopsAtNodeBudget: the walk is bounded by the node
// budget, so a schema larger than the budget is not fully inspected -- the
// numeric enum at its bottom is not reported. An unbounded walk would either
// find it (proving it inspected everything) or overflow the stack.
func TestHasNumericEnumStopsAtNodeBudget(t *testing.T) {
	deep := map[string]any{"type": "integer", "enum": []any{float64(1)}}
	for i := 0; i < maxSchemaNodes+10; i++ {
		deep = map[string]any{"properties": map[string]any{"a": deep}}
	}
	assert.False(t, HasNumericEnum(deep),
		"the walk must stop at the node budget instead of inspecting the whole tree")
}

// TestMergeAllOfKeepsMemberKeys: merging an allOf member must not drop the
// keys it carried beyond properties/required/type -- the client asked for
// that schema, and the merged result silently changed it.
func TestMergeAllOfKeepsMemberKeys(t *testing.T) {
	schema, err := convertMapToGenaiSchema(map[string]any{
		"allOf": []any{map[string]any{
			"type":        "object",
			"description": "from the member",
			"properties":  map[string]any{"a": map[string]any{"type": "string"}},
		}},
	})
	require.NoError(t, err)
	require.NotNil(t, schema)
	assert.Equal(t, "from the member", schema.Description,
		"a member's own keywords must survive the merge")
	assert.Contains(t, schema.Properties, "a")
}

// TestAllOfKeepsOwnProperties: a node that carries both an allOf and its own
// properties must end up with both -- the node's properties used to be
// dropped whenever the allOf members carried any.
func TestAllOfKeepsOwnProperties(t *testing.T) {
	schema, err := convertMapToGenaiSchema(map[string]any{
		"allOf": []any{map[string]any{
			"type":       "object",
			"properties": map[string]any{"fromMember": map[string]any{"type": "string"}},
		}},
		"properties": map[string]any{"fromNode": map[string]any{"type": "integer"}},
		"required":   []any{"fromNode"},
	})
	require.NoError(t, err)
	require.NotNil(t, schema)
	assert.Contains(t, schema.Properties, "fromMember")
	assert.Contains(t, schema.Properties, "fromNode",
		"the node's own properties must survive alongside the allOf members'")
	assert.Contains(t, schema.Required, "fromNode")
}

// TestNestedAllOfKeepsMemberProperties: a member that has both its own
// properties and a nested allOf must keep both -- the "extend a base plus
// add fields" idiom. The member's own properties used to be skipped
// whenever the nested allOf produced any, so the extra fields vanished
// from the schema (and a required entry could name a property that was
// no longer declared).
func TestNestedAllOfKeepsMemberProperties(t *testing.T) {
	schema, err := convertMapToGenaiSchema(map[string]any{
		"$defs": map[string]any{
			"Base": map[string]any{"type": "object", "properties": map[string]any{"base": map[string]any{"type": "string"}}},
		},
		"allOf": []any{map[string]any{
			"allOf":      []any{map[string]any{"$ref": "#/$defs/Base"}},
			"properties": map[string]any{"extra": map[string]any{"type": "integer"}},
			"required":   []any{"extra"},
		}},
	})
	require.NoError(t, err)
	require.NotNil(t, schema)
	assert.Contains(t, schema.Properties, "base", "the nested allOf's properties must survive")
	assert.Contains(t, schema.Properties, "extra", "the member's own properties must survive alongside them")
	assert.Contains(t, schema.Required, "extra")
}
