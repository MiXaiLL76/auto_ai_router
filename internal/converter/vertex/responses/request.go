package vertexresponses

import (
	"encoding/json"
	"fmt"

	converterutil "github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/converter/vertex"
	"google.golang.org/genai"
)

// ResponsesRequestToVertex defaults to the Gemini API feature set.
func ResponsesRequestToVertex(body []byte, model string) ([]byte, error) {
	return ResponsesRequestToVertexForCredential(body, model, false)
}

// ResponsesRequestToVertexForCredential enables Vertex-only image options.
func ResponsesRequestToVertexForCredential(body []byte, model string, isVertex bool) ([]byte, error) {
	var req struct {
		responses.Request
		*openai.GeminiThinkingOptions
		ExtraBody map[string]interface{} `json:"extra_body"`
		N         *int                   `json:"n"`
	}
	nativeOptions := vertex.UsesPrefixBoundSignatures(model)
	var target any = &req.Request
	if nativeOptions {
		target = &req
	}
	if err := json.Unmarshal(body, target); err != nil {
		return nil, converterutil.RequestJSONValidationError(err)
	}

	vertexReq, err := buildVertexRequest(&req.Request, model, isVertex)
	if err != nil {
		return nil, fmt.Errorf("ResponsesRequestToVertex: build request: %w", err)
	}

	if req.GeminiThinkingOptions != nil || req.ExtraBody != nil || req.N != nil {
		opts := openai.OpenAIRequest{ExtraBody: req.ExtraBody, N: req.N}
		if req.GeminiThinkingOptions != nil {
			opts.GeminiThinkingOptions = *req.GeminiThinkingOptions
		}
		if req.Reasoning != nil {
			opts.ReasoningEffort = req.Reasoning.Effort
		}
		vertexReq.GenerationConfig.ThinkingConfig, err = vertex.ResponsesThinkingConfig(&opts, model)
		if err != nil {
			return nil, err
		}
	}
	result, err := vertexReq.MarshalForModel(model)
	if err != nil {
		return nil, fmt.Errorf("ResponsesRequestToVertex: marshal: %w", err)
	}
	return result, nil
}

func buildVertexRequest(req *responses.Request, model string, isVertex bool) (*vertex.VertexRequest, error) {
	vr := &vertex.VertexRequest{
		Contents: make([]*genai.Content, 0),
	}

	// System instruction from instructions field.
	if inst := responses.ExtractInstructionsText(req.Instructions); inst != "" {
		vr.SystemInstruction = &genai.Content{
			Role:  "user",
			Parts: []*genai.Part{{Text: inst}},
		}
	}

	// Convert input items to contents.
	contents, err := inputToContents(req.Input, model)
	if err != nil {
		return nil, err
	}
	vr.Contents = contents
	if err := vertex.ValidateInputImages(model, vr.Contents); err != nil {
		return nil, err
	}
	if err := vertex.ValidateLastTurn(model, vr.Contents, "input"); err != nil {
		return nil, err
	}
	if err := vertex.ValidateMaxOutputTokens(model, "max_output_tokens", req.MaxOutputTokens); err != nil {
		return nil, err
	}

	// Tools.
	if len(req.Tools) > 0 {
		vr.Tools, err = responsesToolsToVertex(req.Tools)
		if err != nil {
			return nil, err
		}
	}

	// Tool choice — only set FunctionCallingConfig when function declarations survived
	// the conversion (built-ins take priority and function decls are silently dropped).
	// Vertex rejects a FunctionCallingConfig without FunctionDeclarations, so this is
	// decided on the converted tools rather than on a second list of built-in types.
	if req.ToolChoice != nil && hasFunctionDeclarations(vr.Tools) {
		vr.ToolConfig = responsesToolChoiceToVertex(req.ToolChoice)
	}

	// Generation config.
	vr.GenerationConfig, err = buildGenConfig(req, model, isVertex)
	if err != nil {
		return nil, err
	}

	return vr, nil
}

// inputToContents converts the Responses API input (string | []InputItem) to genai.Content slice.
// model decides whether the thought signature in a call_id is sent (see encodeCallID).
func inputToContents(input interface{}, model string) ([]*genai.Content, error) {
	if input == nil {
		return nil, nil
	}

	// Plain string input → single user content.
	if s, ok := input.(string); ok {
		return []*genai.Content{{
			Role:  "user",
			Parts: []*genai.Part{{Text: s}},
		}}, nil
	}

	// Unmarshal through JSON to get []interface{} reliably.
	raw, err := json.Marshal(input)
	if err != nil {
		return nil, fmt.Errorf("inputToContents: marshal input: %w", err)
	}
	var items []interface{}
	if err := json.Unmarshal(raw, &items); err != nil {
		// Single object — wrap in array.
		var single interface{}
		if err2 := json.Unmarshal(raw, &single); err2 != nil {
			return nil, fmt.Errorf("inputToContents: parse input: %w", err)
		}
		items = []interface{}{single}
	}

	var contents []*genai.Content
	var pendingToolParts []*genai.Part // function responses waiting to be flushed as a user content

	flushToolParts := func() {
		if len(pendingToolParts) == 0 {
			return
		}
		var calls *genai.Content
		if n := len(contents); n > 0 {
			calls = contents[n-1]
		}
		contents = append(contents, &genai.Content{
			Role:  "user",
			Parts: vertex.OrderFunctionResponses(pendingToolParts, calls),
		})
		pendingToolParts = nil
	}

	// A function_call_output names no function, and Gemini wants the name of the
	// call it answers: look it up by call ID among the calls of the input.
	functionNames := make(map[string]string)
	for _, item := range items {
		if itemMap, ok := item.(map[string]interface{}); ok && itemMap["type"] == "function_call" {
			callID, _ := itemMap["call_id"].(string)
			name, _ := itemMap["name"].(string)
			if id, _ := decodeCallID(callID); id != "" && name != "" {
				functionNames[id] = name
			}
		}
	}

	for _, item := range items {
		itemMap, ok := item.(map[string]interface{})
		if !ok {
			continue
		}

		itemType, _ := itemMap["type"].(string)
		role, _ := itemMap["role"].(string)

		// Normalize: items without explicit type but with a role are messages.
		if itemType == "" && role != "" {
			itemType = "message"
		}

		switch itemType {
		case "message", "":
			flushToolParts()
			content, err := messageItemToContent(itemMap, role, model)
			if err != nil {
				return nil, err
			}
			if content != nil {
				contents = append(contents, content)
			}

		case "function_call":
			// Model-generated function call → FunctionCall part of a model content.
			// The calls of one model turn arrive as separate items but are one turn
			// to Gemini, answered by one turn of responses in their order: a call
			// joins the model content before it.
			flushToolParts()
			callID, _ := itemMap["call_id"].(string)
			id, signature := decodeCallID(callID)
			if signature == nil || !vertex.UsesThoughtSignatures(model) {
				signature = skipThoughtSignature
			}
			name, _ := itemMap["name"].(string)
			arguments, _ := itemMap["arguments"].(string)
			var argsMap map[string]interface{}
			_ = json.Unmarshal([]byte(arguments), &argsMap)
			part := &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   id,
					Name: name,
					Args: argsMap,
				},
				ThoughtSignature: signature,
			}
			if n := len(contents); n > 0 && contents[n-1].Role == "model" {
				contents[n-1].Parts = append(contents[n-1].Parts, part)
			} else {
				contents = append(contents, &genai.Content{Role: "model", Parts: []*genai.Part{part}})
			}

		case "function_call_output":
			if err := converterutil.ValidateTextToolResult(itemMap["output"], "function_call_output.output"); err != nil {
				return nil, err
			}
			// Tool result → accumulate as FunctionResponse parts (flushed as user content).
			callID, _ := itemMap["call_id"].(string)
			callID, _ = decodeCallID(callID)
			name, _ := itemMap["name"].(string)
			if name == "" {
				name = functionNames[callID]
			}
			if name == "" {
				// The call is not in the input; as on the chat route.
				name = "tool_result"
			}
			var responseData map[string]interface{}
			switch o := itemMap["output"].(type) {
			case string:
				responseData = map[string]interface{}{"output": o}
			case map[string]interface{}:
				responseData = o
			default:
				responseData = map[string]interface{}{"output": fmt.Sprintf("%v", itemMap["output"])}
			}
			pendingToolParts = append(pendingToolParts, &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       callID,
					Name:     name,
					Response: responseData,
				},
			})

		case "input_audio":
			flushToolParts()
			parts, err := convertInputAudioPart(itemMap)
			if err != nil {
				return nil, err
			}
			contents = append(contents, &genai.Content{Role: "user", Parts: parts})

		case "input_video_reference", "video_url", "input_video",
			"video_metadata_call", "video_metadata_call_output",
			"video_read_call", "video_read_call_output":
			return nil, errVideoNotSupportedOnVertex(itemType)

		case "reasoning":
			// Dropped. Gemini keeps reasoning continuity through thoughtSignature
			// (carried on function calls), not through past thought text, and
			// sending the text back as a visible model part would make the model
			// read its own reasoning as an answer it already gave. The same item
			// goes back as reasoning_content to Chat providers (responses
			// package) and as a signed thinking block to Anthropic.
			continue

		default:
			// Unknown item types are skipped to avoid corrupting the conversation.
			flushToolParts()
		}
	}

	flushToolParts()
	return contents, nil
}

// messageItemToContent converts an input message item to a genai.Content.
func messageItemToContent(itemMap map[string]interface{}, role, model string) (*genai.Content, error) {
	vertexRole := "user"
	switch role {
	case "assistant", "model":
		vertexRole = "model"
	}

	rawContent := itemMap["content"]

	var parts []*genai.Part
	switch c := rawContent.(type) {
	case string:
		parts = []*genai.Part{{Text: c}}

	case []interface{}:
		for _, part := range c {
			pm, ok := part.(map[string]interface{})
			if !ok {
				continue
			}
			converted, err := contentPartToVertexPartsForModel(pm, model)
			if err != nil {
				return nil, err
			}
			if vertexRole == "model" && vertex.UsesPrefixBoundSignatures(model) && pm["type"] == "output_text" && len(converted) == 1 {
				if signature, ok := pm["thought_signature"].(string); ok {
					converted[0].ThoughtSignature = converterutil.DecodeBase64(signature)
				}
			}
			parts = append(parts, converted...)
		}

	default:
		parts = []*genai.Part{{Text: ""}}
	}

	if len(parts) == 0 {
		return nil, nil
	}

	return &genai.Content{Role: vertexRole, Parts: parts}, nil
}

// buildGenConfig constructs Vertex GenerationConfig from a Responses API request.
func buildGenConfig(req *responses.Request, model string, isVertex bool) (*vertex.VertexGenerationConfig, error) {
	cfg := &genai.GenerationConfig{}
	var imageConfig *genai.ImageConfig
	var outputFormat, outputCompression any
	hasParams := false

	// OpenAI exposes image generation as a built-in Responses tool. Vertex does
	// not have an equivalent tool object; Gemini image models select generated
	// image output through generationConfig.responseModalities instead, and the
	// tool's size/background/task/output_format/output_compression become the
	// imageConfig and responseFormat the chat/images routes build the same way.
	for _, tool := range req.Tools {
		if tool.Type == "image_generation" {
			cfg.ResponseModalities = []genai.Modality{genai.Modality("IMAGE")}
			if size, ok := tool.Size.(string); ok {
				var err error
				if imageConfig, err = vertex.ImageConfigForSize(model, size); err != nil {
					return nil, err
				}
			}
			background, _ := tool.Background.(string)
			task, _ := tool.Task.(string)
			var err error
			if imageConfig, err = vertex.ApplyImageConfigExtras(imageConfig, model, background, task); err != nil {
				return nil, err
			}
			outputFormat, outputCompression = tool.OutputFormat, tool.OutputCompression
			hasParams = true
			break
		}
	}

	if req.MaxOutputTokens != nil {
		cfg.MaxOutputTokens = vertex.ClampInt32(*req.MaxOutputTokens)
		hasParams = true
	}
	if req.Temperature != nil {
		t := float32(*req.Temperature)
		cfg.Temperature = &t
		hasParams = true
	}
	if req.TopP != nil {
		v := float32(*req.TopP)
		cfg.TopP = &v
		hasParams = true
	}

	// Stop sequences.
	if req.Stop != nil {
		switch s := req.Stop.(type) {
		case string:
			cfg.StopSequences = []string{s}
			hasParams = true
		case []interface{}:
			for _, sv := range s {
				if str, ok := sv.(string); ok {
					cfg.StopSequences = append(cfg.StopSequences, str)
				}
			}
			if len(cfg.StopSequences) > 0 {
				hasParams = true
			}
		}
	}

	// Text format → response MIME type and schema.
	if req.Text != nil {
		if formatMap, ok := req.Text.Format.(map[string]interface{}); ok {
			fmtType, _ := formatMap["type"].(string)
			switch fmtType {
			case "json_object":
				cfg.ResponseMIMEType = "application/json"
				hasParams = true
			case "json_schema":
				cfg.ResponseMIMEType = "application/json"
				schemaSource := formatMap["schema"]
				if schemaSource == nil {
					schemaSource = formatMap
				}
				if vertex.HasNumericEnum(formatMap["schema"]) {
					cfg.ResponseJsonSchema = formatMap["schema"]
				} else {
					schema, err := interfaceToSchemaChecked(schemaSource)
					if err != nil {
						return nil, converterutil.NewRequestValidationError("text.format.schema", err.Error())
					}
					if schema != nil {
						cfg.ResponseSchema = schema
					}
				}
				hasParams = true
			}
		}
	}

	// Reasoning → ThinkingConfig, falling back to the model default.
	if req.Reasoning != nil && req.Reasoning.Effort != "" {
		cfg.ThinkingConfig = vertex.MapReasoningEffortToThinkingConfig(req.Reasoning.Effort, model)
	}
	if cfg.ThinkingConfig == nil {
		cfg.ThinkingConfig = vertex.DefaultThinkingConfig(model)
	}
	if cfg.ThinkingConfig != nil {
		hasParams = true
	}

	vertex.ApplyGenerationConstraints(cfg, model)
	if err := vertex.SetRequestMediaResolution(cfg, model, req.MediaResolution); err != nil {
		return nil, err
	}
	if req.MediaResolution != "" {
		hasParams = true
	}

	if !hasParams {
		return nil, nil
	}
	vertexCfg := &vertex.VertexGenerationConfig{GenerationConfig: cfg, ImageConfig: imageConfig}
	if err := vertex.ResolveImageOutputFormat(vertexCfg, model, outputFormat, outputCompression, isVertex); err != nil {
		return nil, err
	}
	return vertexCfg, nil
}
