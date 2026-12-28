package vertex

import (
	"errors"
	"fmt"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"google.golang.org/genai"
)

// resolveRef resolves a $ref pointer within a root schema's $defs or definitions.
func resolveRef(ref string, rootSchema map[string]interface{}) map[string]interface{} {
	// Handle "#/$defs/Name" or "#/definitions/Name"
	parts := strings.Split(ref, "/")
	if len(parts) != 3 || parts[0] != "#" {
		return nil
	}
	section := parts[1] // "$defs" or "definitions"
	name := parts[2]

	if defs, ok := rootSchema[section].(map[string]interface{}); ok {
		if def, ok := defs[name].(map[string]interface{}); ok {
			return def
		}
	}
	return nil
}

// mergeAllOf merges multiple schemas from allOf into one combined schema.
func (c *schemaConverter) mergeAllOf(schemas []any, depth int) (map[string]any, error) {
	merged := make(map[string]interface{})
	mergedProps := make(map[string]interface{})
	var mergedRequired []interface{}

	for _, item := range schemas {
		if err := c.visit(depth); err != nil {
			return nil, err
		}
		itemMap, ok := item.(map[string]interface{})
		if !ok {
			continue
		}
		// Resolve $ref if present
		if ref, ok := itemMap["$ref"].(string); ok {
			if resolved := resolveRef(ref, c.root); resolved != nil {
				if c.active[ref] {
					return nil, errRecursiveSchema
				}
				itemMap = resolved
			}
		}
		// Merge properties
		if props, ok := itemMap["properties"].(map[string]interface{}); ok {
			for k, v := range props {
				mergedProps[k] = v
			}
		}
		// Merge required
		if req, ok := itemMap["required"].([]interface{}); ok {
			mergedRequired = append(mergedRequired, req...)
		}
		// Copy type if present
		if t, ok := itemMap["type"]; ok {
			merged["type"] = t
		}
	}

	if len(mergedProps) > 0 {
		merged["properties"] = mergedProps
	}
	if len(mergedRequired) > 0 {
		merged["required"] = mergedRequired
	}
	return merged, nil
}

// Bound both stack depth and total work: even acyclic references can
// expand into an exponentially larger tree when shared by sibling fields.
const (
	maxSchemaDepth = 64
	maxSchemaNodes = 10000
)

var errRecursiveSchema = errors.New("recursive JSON schema references are not supported")

type schemaConverter struct {
	root   map[string]any
	active map[string]bool
	nodes  int
}

func schemaValidationError(param string, err error) error {
	return &converterutil.RequestValidationError{Param: param, Code: "invalid_value", Message: err.Error()}
}

func convertMapToGenaiSchema(data map[string]any) (*genai.Schema, error) {
	if data == nil {
		return nil, nil
	}
	c := schemaConverter{root: data, active: make(map[string]bool)}
	return c.convert(data, 1)
}

func (c *schemaConverter) visit(depth int) error {
	if depth > maxSchemaDepth {
		return fmt.Errorf("JSON schema exceeds maximum expansion depth of %d", maxSchemaDepth)
	}
	c.nodes++
	if c.nodes > maxSchemaNodes {
		return fmt.Errorf("JSON schema exceeds maximum expansion size of %d nodes", maxSchemaNodes)
	}

	return nil
}

func (c *schemaConverter) convert(data map[string]any, depth int) (*genai.Schema, error) {
	if err := c.visit(depth); err != nil {
		return nil, err
	}
	// resolve $ref before processing
	if ref, ok := data["$ref"].(string); ok {
		if resolved := resolveRef(ref, c.root); resolved != nil {
			if c.active[ref] {
				return nil, errRecursiveSchema
			}
			// Only ancestors count: sibling properties may reuse the same definition.
			c.active[ref] = true
			defer delete(c.active, ref)
			return c.convert(resolved, depth+1)
		}
	}

	//  handle allOf by merging sub-schemas
	if allOf, ok := data["allOf"].([]interface{}); ok {
		merged, err := c.mergeAllOf(allOf, depth+1)
		if err != nil {
			return nil, err
		}
		// Copy other fields from data that aren't allOf
		for k, v := range data {
			if k != "allOf" {
				if _, exists := merged[k]; !exists {
					merged[k] = v
				}
			}
		}
		return c.convert(merged, depth+1)
	}

	schema := &genai.Schema{}

	// Convert type field
	if typeVal, ok := data["type"].(string); ok {
		schema.Type = genai.Type(strings.ToUpper(typeVal))
	}

	// Convert title
	if title, ok := data["title"].(string); ok {
		schema.Title = title
	}

	// Convert description
	if desc, ok := data["description"].(string); ok {
		schema.Description = desc
	}

	// Convert enum
	if enumVals, ok := data["enum"].([]interface{}); ok {
		enumStrs := make([]string, 0, len(enumVals))
		for _, e := range enumVals {
			if str, ok := e.(string); ok {
				enumStrs = append(enumStrs, str)
			} else {
				enumStrs = append(enumStrs, fmt.Sprintf("%v", e))
			}
		}
		if len(enumStrs) > 0 {
			schema.Enum = enumStrs
		}
	}

	// Convert required array
	if required, ok := data["required"].([]interface{}); ok {
		requiredFields := make([]string, 0, len(required))
		for _, req := range required {
			if field, ok := req.(string); ok {
				requiredFields = append(requiredFields, field)
			}
		}
		if len(requiredFields) > 0 {
			schema.Required = requiredFields
		}
	}

	// Convert properties (recursive)
	if properties, ok := data["properties"].(map[string]interface{}); ok {
		schema.Properties = make(map[string]*genai.Schema)
		for propName, propVal := range properties {
			if propMap, ok := propVal.(map[string]interface{}); ok {
				child, err := c.convert(propMap, depth+1)
				if err != nil {
					return nil, err
				}
				schema.Properties[propName] = child
			}
		}
	}

	// Convert items for array types
	if items, ok := data["items"].(map[string]interface{}); ok {
		child, err := c.convert(items, depth+1)
		if err != nil {
			return nil, err
		}
		schema.Items = child
	}

	// Vertex represents both anyOf and oneOf as AnyOf.
	for _, key := range []string{"anyOf", "oneOf"} {
		choices, _ := data[key].([]any)
		for _, item := range choices {
			if itemMap, ok := item.(map[string]any); ok {
				child, err := c.convert(itemMap, depth+1)
				if err != nil {
					return nil, err
				}
				schema.AnyOf = append(schema.AnyOf, child)
			}
		}
	}

	// Convert format
	if format, ok := data["format"].(string); ok {
		schema.Format = format
	}

	// Convert pattern
	if pattern, ok := data["pattern"].(string); ok {
		schema.Pattern = pattern
	}

	// Convert numeric constraints
	if minimum, ok := data["minimum"].(float64); ok {
		schema.Minimum = &minimum
	}
	if maximum, ok := data["maximum"].(float64); ok {
		schema.Maximum = &maximum
	}
	if minLength, ok := data["minLength"].(float64); ok {
		minLengthInt := int64(minLength)
		schema.MinLength = &minLengthInt
	}
	if maxLength, ok := data["maxLength"].(float64); ok {
		maxLengthInt := int64(maxLength)
		schema.MaxLength = &maxLengthInt
	}

	// Convert array constraints
	if minItems, ok := data["minItems"].(float64); ok {
		minItemsInt := int64(minItems)
		schema.MinItems = &minItemsInt
	}
	if maxItems, ok := data["maxItems"].(float64); ok {
		maxItemsInt := int64(maxItems)
		schema.MaxItems = &maxItemsInt
	}

	// Convert property ordering
	if propOrdering, ok := data["propertyOrdering"].([]interface{}); ok {
		propOrderingStrs := make([]string, 0, len(propOrdering))
		for _, prop := range propOrdering {
			if str, ok := prop.(string); ok {
				propOrderingStrs = append(propOrderingStrs, str)
			}
		}
		if len(propOrderingStrs) > 0 {
			schema.PropertyOrdering = propOrderingStrs
		}
	}

	// Convert default value
	if def, ok := data["default"]; ok {
		schema.Default = def
	}

	// Convert example
	if example, ok := data["example"]; ok {
		schema.Example = example
	}

	return schema, nil
}

// HasNumericEnum reports whether a response schema needs responseJsonSchema.
// The typed responseSchema only supports string enums. Walk schema positions
// only, so arbitrary data in examples and defaults cannot switch formats.
func HasNumericEnum(schema any) bool {
	obj, ok := schema.(map[string]any)
	if !ok {
		return false
	}
	values, _ := obj["enum"].([]any)
	for _, v := range values {
		if _, numeric := v.(float64); numeric {
			return true
		}
	}
	for key, value := range obj {
		switch key {
		case "properties", "$defs":
			fields, _ := value.(map[string]any)
			for _, field := range fields {
				if HasNumericEnum(field) {
					return true
				}
			}
		case "items", "additionalProperties":
			if HasNumericEnum(value) {
				return true
			}
		case "anyOf", "oneOf", "prefixItems":
			choices, _ := value.([]any)
			for _, choice := range choices {
				if HasNumericEnum(choice) {
					return true
				}
			}
		}
	}
	return false
}

// convertOpenAIResponseFormatToGenaiSchema converts OpenAI response_format to Vertex AI structured schema.
// Using ResponseSchema (structured) instead of ResponseJsonSchema (raw JSON) may produce
// different output formatting (compact vs pretty-printed JSON).
func convertOpenAIResponseFormatToGenaiSchema(responseFormat interface{}) (*genai.Schema, error) {
	// response_format can be:
	// 1. {"type": "json_object"} or {"type": "json_schema", "json_schema": {...}}
	// 2. {"type": "text"}
	// 3. nil

	if responseFormat == nil {
		return nil, nil
	}

	if rf, ok := responseFormat.(map[string]interface{}); ok {
		// Check if it's json_schema type
		if rfType, ok := rf["type"].(string); ok {
			switch rfType {
			case "json_schema":
				// Extract the json_schema field
				if jsonSchema, ok := rf["json_schema"].(map[string]interface{}); ok {
					if schema, ok := jsonSchema["schema"].(map[string]interface{}); ok {
						// Include schema name from OpenAI format if present
						if schemaName, ok := jsonSchema["name"].(string); ok && schemaName != "" {
							// Add title field to preserve the schema name for Vertex
							schema["title"] = schemaName
						}
						// Convert map to structured *genai.Schema
						return convertMapToGenaiSchema(schema)
					}
					// If no nested schema, convert the whole json_schema object
					return convertMapToGenaiSchema(jsonSchema)
				}
			case "json_object":
				// For simple json_object type, Vertex doesn't need additional schema
				return nil, nil
			}
		}
	}

	return nil, nil
}
