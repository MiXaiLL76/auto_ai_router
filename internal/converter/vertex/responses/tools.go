package vertexresponses

import (
	"fmt"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/converter/vertex"
	"google.golang.org/genai"
)

// responsesToolsToVertex converts Responses API tools to Vertex AI genai.Tool slice.
// Function tools are grouped into one Tool with FunctionDeclarations.
// Built-in tools (web_search, code_interpreter, url_context) become separate Tool
// entries; search tools merge into one GoogleSearch tool.
func responsesToolsToVertex(tools []responses.Tool) ([]*genai.Tool, error) {
	if len(tools) == 0 {
		return nil, nil
	}

	var funcDecls []*genai.FunctionDeclaration
	var builtinTools []*genai.Tool
	var search vertex.GoogleSearchTypes

	for i, t := range tools {
		switch t.Type {
		case "function":
			decl := &genai.FunctionDeclaration{
				Name:        t.Name,
				Description: t.Description,
			}
			if t.Parameters != nil {
				schema, err := interfaceToSchemaChecked(t.Parameters)
				if err != nil {
					return nil, converterutil.NewRequestValidationError(
						fmt.Sprintf("tools[%d].function.parameters", i), err.Error())
				}
				if schema != nil {
					decl.Parameters = schema
				}
			}
			funcDecls = append(funcDecls, decl)

		case "web_search_preview", "web_search_preview_2025_03_11", "web_search", "google_search":
			tool, err := search.Add(t.SearchTypes, fmt.Sprintf("tools[%d].search_types", i))
			if err != nil {
				return nil, err
			}
			if tool != nil {
				builtinTools = append(builtinTools, tool)
			}

		case "video_read":
			return nil, errVideoNotSupportedOnVertex("tools[].video_read")

		case "code_interpreter":
			builtinTools = append(builtinTools, &genai.Tool{
				CodeExecution: &genai.ToolCodeExecution{},
			})

		case "url_context":
			// Gemini-native built-in with no OpenAI counterpart: the model fetches
			// the URLs mentioned in the prompt itself.
			builtinTools = append(builtinTools, &genai.Tool{
				URLContext: &genai.URLContext{},
			})

			// Other tool types (file_search, computer_use, mcp) are not supported by
			// Vertex and are silently skipped. image_generation is intentionally not
			// emitted as a tool either: buildGenConfig translates it to the IMAGE
			// response modality.
		}
	}

	// Gemini API does NOT allow combining built-in tools with function declarations.
	// When both are present, prefer built-in tools and silently drop functions.
	if len(builtinTools) > 0 {
		return builtinTools, nil
	}
	if len(funcDecls) > 0 {
		return []*genai.Tool{{FunctionDeclarations: funcDecls}}, nil
	}
	return nil, nil
}

// hasFunctionDeclarations reports whether the converted Vertex tools still carry
// function declarations, i.e. whether a FunctionCallingConfig is applicable.
func hasFunctionDeclarations(tools []*genai.Tool) bool {
	for _, t := range tools {
		if t != nil && len(t.FunctionDeclarations) > 0 {
			return true
		}
	}
	return false
}

// responsesToolChoiceToVertex maps Responses API tool_choice to Vertex ToolConfig.
func responsesToolChoiceToVertex(toolChoice interface{}) *genai.ToolConfig {
	if toolChoice == nil {
		return nil
	}
	fcc := &genai.FunctionCallingConfig{}
	switch tc := toolChoice.(type) {
	case string:
		switch tc {
		case "none":
			fcc.Mode = genai.FunctionCallingConfigModeNone
		case "required":
			fcc.Mode = genai.FunctionCallingConfigModeAny
		case "auto":
			fcc.Mode = genai.FunctionCallingConfigModeAuto
		default:
			return nil
		}
	case map[string]interface{}:
		tcType, _ := tc["type"].(string)
		if tcType == "function" {
			name, _ := tc["name"].(string)
			if name != "" {
				fcc.Mode = genai.FunctionCallingConfigModeAny
				fcc.AllowedFunctionNames = []string{name}
			}
		}
		if fcc.Mode == "" {
			return nil
		}
	default:
		return nil
	}
	return &genai.ToolConfig{FunctionCallingConfig: fcc}
}

// interfaceToSchemaChecked converts an interface{} (JSON-compatible) to
// *genai.Schema.
//
// The walk is bounded by the vertex converter's depth and node budgets: a
// literal schema nested tens of thousands of levels deep must not overflow the
// goroutine stack (the failure class the vertex converter bounds), and this
// path runs before any vertex-side check on the same input. An over-budget
// schema is reported as an error, so the caller can reject the request
// instead of forwarding a partially converted schema.
func interfaceToSchemaChecked(params interface{}) (*genai.Schema, error) {
	s := schemaNodeBuilder{}
	schema, err := s.build(params, 1)
	if err != nil {
		return nil, err
	}
	return schema, nil
}

// schemaNodeBuilder converts one schema tree while enforcing vertex's depth
// and node budgets, so the recursion is capped at vertex.MaxSchemaDepth.
type schemaNodeBuilder struct {
	nodes int
}

func (s *schemaNodeBuilder) build(params interface{}, depth int) (*genai.Schema, error) {
	if depth > vertex.MaxSchemaDepth {
		return nil, fmt.Errorf("JSON schema exceeds maximum expansion depth of %d", vertex.MaxSchemaDepth)
	}
	s.nodes++
	if s.nodes > vertex.MaxSchemaNodes {
		return nil, fmt.Errorf("JSON schema exceeds maximum expansion size of %d nodes", vertex.MaxSchemaNodes)
	}
	paramsMap, ok := params.(map[string]interface{})
	if !ok {
		return nil, nil
	}

	schema := &genai.Schema{}
	if typeName, ok := paramsMap["type"].(string); ok {
		schema.Type = schemaTypeFromString(typeName)
	}
	if description, ok := paramsMap["description"].(string); ok {
		schema.Description = description
	}
	if format, ok := paramsMap["format"].(string); ok {
		schema.Format = format
	}
	if title, ok := paramsMap["title"].(string); ok {
		schema.Title = title
	}
	if enumValues, ok := paramsMap["enum"].([]interface{}); ok {
		schema.Enum = make([]string, 0, len(enumValues))
		for _, value := range enumValues {
			if str, ok := value.(string); ok {
				schema.Enum = append(schema.Enum, str)
			}
		}
	}
	if requiredValues, ok := paramsMap["required"].([]interface{}); ok {
		schema.Required = make([]string, 0, len(requiredValues))
		for _, value := range requiredValues {
			if str, ok := value.(string); ok {
				schema.Required = append(schema.Required, str)
			}
		}
	}
	if items, ok := paramsMap["items"]; ok {
		child, err := s.build(items, depth+1)
		if err != nil {
			return nil, err
		}
		schema.Items = child
	}
	if properties, ok := paramsMap["properties"].(map[string]interface{}); ok {
		schema.Properties = make(map[string]*genai.Schema, len(properties))
		for name, value := range properties {
			child, err := s.build(value, depth+1)
			if err != nil {
				return nil, err
			}
			if child != nil {
				schema.Properties[name] = child
			}
		}
	}
	if anyOf, ok := paramsMap["anyOf"].([]interface{}); ok {
		schema.AnyOf = make([]*genai.Schema, 0, len(anyOf))
		for _, value := range anyOf {
			child, err := s.build(value, depth+1)
			if err != nil {
				return nil, err
			}
			if child != nil {
				schema.AnyOf = append(schema.AnyOf, child)
			}
		}
	}

	return schema, nil
}

func schemaTypeFromString(typeName string) genai.Type {
	switch strings.ToUpper(typeName) {
	case "ARRAY":
		return genai.TypeArray
	case "BOOLEAN":
		return genai.TypeBoolean
	case "INTEGER":
		return genai.TypeInteger
	case "NUMBER":
		return genai.TypeNumber
	case "OBJECT":
		return genai.TypeObject
	case "STRING":
		return genai.TypeString
	default:
		return genai.Type("")
	}
}
