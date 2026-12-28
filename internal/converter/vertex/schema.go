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
// Each member is resolved through its own $ref chain and any nested allOf
// before its fields are merged, so a chain of references or a cycle that
// passes only through allOf is still seen by the same cycle guard and depth
// budget convert applies.
func (c *schemaConverter) mergeAllOf(schemas []any, depth int) (map[string]any, error) {
	merged := make(map[string]any)
	mergedProps := make(map[string]any)
	var mergedRequired []any

	for _, item := range schemas {
		itemMap, ok := item.(map[string]any)
		if !ok {
			continue
		}
		resolved, err := c.resolveAllOfMember(itemMap, depth)
		if err != nil {
			return nil, err
		}
		// Every key of the member is kept, not just properties/required/type:
		// dropping the rest silently changed the schema the client asked for
		// (an "extra" keyword, or anything else the member carried).
		for k, v := range resolved {
			switch k {
			case "allOf", "$ref", "properties", "required":
				// Merged below / already resolved.
			default:
				merged[k] = v
			}
		}
		// Merge properties
		if props, ok := resolved["properties"].(map[string]any); ok {
			for k, v := range props {
				mergedProps[k] = v
			}
		}
		// Merge required
		if req, ok := resolved["required"].([]any); ok {
			mergedRequired = append(mergedRequired, req...)
		}
		// Copy type if present
		if t, ok := resolved["type"]; ok {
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

// resolveAllOfMember resolves one allOf member to the schema map its fields
// should be merged from: a $ref chain is followed to its target (guarded by
// c.active exactly like convert's own $ref branch), and a member that is
// itself an allOf is merged first. Without this, a reference chain lost
// everything past its first hop, and a cycle that never went through a
// top-level $ref was silently absorbed into an empty schema instead of
// being rejected.
func (c *schemaConverter) resolveAllOfMember(data map[string]any, depth int) (map[string]any, error) {
	if err := c.visit(depth); err != nil {
		return nil, err
	}
	if ref, ok := data["$ref"].(string); ok {
		if resolved := resolveRef(ref, c.root); resolved != nil {
			if c.active[ref] {
				return nil, errRecursiveSchema
			}
			c.active[ref] = true
			defer delete(c.active, ref)
			return c.resolveAllOfMember(resolved, depth+1)
		}
	}
	if allOf, ok := data["allOf"].([]any); ok {
		merged, err := c.mergeAllOf(allOf, depth+1)
		if err != nil {
			return nil, err
		}
		// The member's own fields join the nested allOf's result. Its own
		// properties/required are merged with the nested ones, not dropped:
		// the member's own properties used to be skipped whenever the nested
		// allOf produced any, so a member shaped like
		// {"allOf":[...],"properties":{"extra":{...}}} lost "extra".
		for k, v := range data {
			if k == "allOf" {
				continue
			}
			switch k {
			case "properties":
				own, _ := v.(map[string]any)
				nested, _ := merged["properties"].(map[string]any)
				combined := make(map[string]any, len(own)+len(nested))
				for name, prop := range own {
					combined[name] = prop
				}
				for name, prop := range nested {
					combined[name] = prop
				}
				if len(combined) > 0 {
					merged["properties"] = combined
				}
			case "required":
				own, _ := v.([]any)
				nested, _ := merged["required"].([]any)
				combined := make([]any, 0, len(own)+len(nested))
				combined = append(combined, own...)
				combined = append(combined, nested...)
				if len(combined) > 0 {
					merged["required"] = combined
				}
			default:
				if _, exists := merged[k]; !exists {
					merged[k] = v
				}
			}
		}
		return merged, nil
	}
	return data, nil
}

// Bound both stack depth and total work: even acyclic references can
// expand into an exponentially larger tree when shared by sibling fields.
// Exported so the responses-side schema builder enforces the same budgets.
const (
	MaxSchemaDepth = 64
	MaxSchemaNodes = 10000
)

// maxSchemaDepth / maxSchemaNodes are the package-internal aliases used below.
const (
	maxSchemaDepth = MaxSchemaDepth
	maxSchemaNodes = MaxSchemaNodes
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
		// The node's own fields join the merged ones. properties/required are
		// merged rather than overwritten: the node's own properties used to be
		// dropped whenever the allOf members carried any, so the client got a
		// schema missing the fields it had declared next to the allOf.
		for k, v := range data {
			if k == "allOf" {
				continue
			}
			switch k {
			case "properties":
				own, _ := v.(map[string]any)
				members, _ := merged["properties"].(map[string]any)
				combined := make(map[string]any, len(own)+len(members))
				for name, prop := range own {
					combined[name] = prop
				}
				for name, prop := range members {
					combined[name] = prop
				}
				if len(combined) > 0 {
					merged["properties"] = combined
				}
			case "required":
				own, _ := v.([]any)
				members, _ := merged["required"].([]any)
				combined := make([]any, 0, len(own)+len(members))
				combined = append(combined, own...)
				combined = append(combined, members...)
				if len(combined) > 0 {
					merged["required"] = combined
				}
			default:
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
//
// The walk is iterative and bounded by maxSchemaNodes: a literal (non-$ref)
// schema nested tens of thousands of levels deep must not overflow the
// goroutine stack, the same failure class convert() now bounds. It is called
// before convert() on the same input, so leaving it recursive would have kept
// the stack overflow reachable through this function. Past the node budget
// this reports false; the typed conversion that follows then rejects the
// schema for exceeding its own depth/size limit.
func HasNumericEnum(schema any) bool {
	stack := []any{schema}
	visited := 0
	for len(stack) > 0 {
		visited++
		if visited > maxSchemaNodes {
			return false
		}
		cur := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		obj, ok := cur.(map[string]any)
		if !ok {
			continue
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
					stack = append(stack, field)
				}
			case "items", "additionalProperties":
				stack = append(stack, value)
			case "anyOf", "oneOf", "prefixItems":
				choices, _ := value.([]any)
				stack = append(stack, choices...)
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
