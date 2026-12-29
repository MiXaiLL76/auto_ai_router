package vertex

import (
	"encoding/json"
	"fmt"
	"strings"

	converterutil "github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"google.golang.org/genai"
)

// OpenAIToVertex defaults to the Gemini API feature set.
func OpenAIToVertex(body []byte, generate, edit bool, model, contentType string) ([]byte, error) {
	return OpenAIToVertexForCredential(body, generate, edit, model, contentType, false)
}

// OpenAIToVertexForCredential enables Vertex-only options such as JPEG quality.
func OpenAIToVertexForCredential(openAIBody []byte, isImageGeneration, isImageEdit bool, model, contentType string, isVertex bool) ([]byte, error) {
	var req openai.OpenAIRequest

	if isImageGeneration || isImageEdit {
		if strings.Contains(model, "gemini") {
			var (
				chatBody []byte
				err      error
			)
			if isImageEdit {
				chatBody, err = imageEditRequestToOpenAIChatRequest(openAIBody, contentType, model)
			} else {
				chatBody, err = imageRequestToOpenAIChatRequest(openAIBody, model)
			}
			if err != nil {
				return nil, err
			}
			openAIBody = chatBody
		} else {
			if isImageEdit {
				return nil, fmt.Errorf("image edits are not supported for model %s", model)
			}
			return OpenAIImageToVertex(openAIBody)
		}
	}

	var options imageOptions
	var target any = &req
	if lookupGeminiModelProfile(model).hasImageOptions() {
		target = &struct {
			*openai.OpenAIRequest
			*imageOptions
		}{&req, &options}
	}
	if err := json.Unmarshal(openAIBody, target); err != nil {
		return nil, converterutil.RequestJSONValidationError(err)
	}
	options.applyTo(&req)
	if err := validateChatRequest(&req, model); err != nil {
		return nil, err
	}

	vertexReq := VertexRequest{
		Contents: make([]*genai.Content, 0),
	}
	var pendingToolParts []*genai.Part
	callIDs := UsesFunctionCallIDs(model)

	flushPendingToolParts := func() {
		if len(pendingToolParts) == 0 {
			return
		}
		var calls *genai.Content
		if n := len(vertexReq.Contents); n > 0 {
			calls = vertexReq.Contents[n-1]
		}
		if !callIDs && !pairByCallID(pendingToolParts, calls) {
			// Some call or result has no pair: match them by function name
			dropCallIDs(pendingToolParts)
		}
		vertexReq.Contents = append(vertexReq.Contents, &genai.Content{
			Role:  "user",
			Parts: OrderFunctionResponses(pendingToolParts, calls),
		})
		pendingToolParts = nil
	}

	// Generation config
	var err error
	vertexReq.GenerationConfig, err = buildGenerationConfigForCredential(&req, model, isVertex)
	if err != nil {
		return nil, err
	}
	if vertexReq.GenerationConfig != nil {
		if err := applyChatResponseFormat(vertexReq.GenerationConfig.GenerationConfig, req.ResponseFormat); err != nil {
			return nil, err
		}
		if err := validateGeminiImageConfig(model, vertexReq.GenerationConfig.ImageConfig); err != nil {
			return nil, err
		}
	}

	// toolCallNames resolves a tool result to the function it answers; built
	// on first use (see indexToolCallNames).
	var toolCallNames map[string]string

	// Messages → Contents + SystemInstruction
	for _, msg := range req.Messages {
		if msg.Role != "tool" && msg.Role != "function" {
			flushPendingToolParts()
		}
		switch msg.Role {
		case "system", "developer":
			// concatenate multiple system messages instead of overwriting
			content := extractTextContent(msg.Content)
			if content == "" {
				// Empty system/developer content would produce a Part{} with no
				// union field set, which Vertex/Gemini rejects with 400.
				continue
			}
			if vertexReq.SystemInstruction != nil && len(vertexReq.SystemInstruction.Parts) > 0 {
				vertexReq.SystemInstruction.Parts[0].Text += "\n" + content
			} else {
				vertexReq.SystemInstruction = &genai.Content{
					Role:  "user",
					Parts: []*genai.Part{{Text: content}},
				}
			}
		case "tool", "function":
			// OpenAI tool result: {role: "tool", tool_call_id: "call_xyz", name: "func_name", content: "..."}
			// role: "function" is the deprecated OpenAI function-calling API; treat the same way.
			// Vertex expects all responses for a single model tool-call turn to be grouped
			// in one user content with multiple functionResponse parts.
			funcName := msg.Name
			// The call's own ID: it orders the results, and Gemini 4 matches a response
			// to its call by ID and name, see convertToolCallsToGenaiParts.
			responseID, _ := converterutil.SplitToolCallIDSignature(msg.ToolCallID)
			if funcName == "" && msg.ToolCallID != "" {
				// Look up function name from preceding assistant message's tool_calls
				if toolCallNames == nil {
					toolCallNames = indexToolCallNames(req.Messages)
				}
				funcName = toolCallNames[responseID]
			}
			if funcName == "" {
				funcName = "tool_result" // last resort default if Name not set
			}
			content := extractTextContent(msg.Content)
			// Build response map: try to parse JSON first, fallback to string
			var responseData map[string]interface{}
			if content != "" {
				// Try to unmarshal as JSON object
				if err := json.Unmarshal([]byte(content), &responseData); err != nil {
					// Not JSON or not object - wrap as string output
					responseData = map[string]interface{}{"output": content}
				}
			} else {
				responseData = map[string]interface{}{"output": ""}
			}
			pendingToolParts = append(pendingToolParts, &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:       responseID,
					Name:     funcName,
					Response: responseData,
				},
			})
		default:
			role := msg.Role
			if role == "assistant" {
				role = "model"
			}
			var parts []*genai.Part
			// For assistant/model turns: prepend reasoning_content as a Thought=true Part.
			// Gemini 2.5/3 multi-turn conversations return reasoning_content in assistant
			// messages; sending it back as Thought=true preserves the reasoning context.
			// (Matches LiteLLM: assistant_msg.get("reasoning_content") → PartType(thought=True, text=...))
			if role == "model" && msg.ReasoningContent != "" {
				parts = append(parts, &genai.Part{
					Thought: true,
					Text:    msg.ReasoningContent,
				})
			}
			// Only add text parts if content is non-nil and non-empty.
			// Assistant messages with tool_calls often have content: null or content: ""
			// which would produce a "<nil>" text part via fmt.Sprintf.
			if text, ok := msg.Content.(string); ok && role == "model" && UsesPrefixBoundSignatures(model) && msg.ProviderSpecificFields != nil && len(msg.ProviderSpecificFields.ThoughtSignatures) > 0 {
				parts = append(parts, signedChatParts(text, msg.ProviderSpecificFields.ThoughtSignatures)...)
			} else if msg.Content != nil {
				if s, ok := msg.Content.(string); !ok || s != "" {
					contentParts, err := convertContentParts(msg.Content, model, isImageEdit)
					if err != nil {
						return nil, err
					}
					parts = append(parts, contentParts...)
				}
			}
			if len(msg.ToolCalls) > 0 && role == "model" {
				parts = append(parts, convertToolCallsToGenaiParts(msg.ToolCalls)...)
			}
			// Gemini requires at least one text Part in user-role content.
			// Multimodal messages with only images/audio/files will fail with
			// "Unable to submit request because it must have a text parameter".
			// Add a blank space Part as fallback (matches LiteLLM _check_text_in_content).
			// Note: check even when parts is empty — a media-only block that failed to
			// parse still needs a text anchor so the resulting content is not rejected.
			if role == "user" && !partsHaveText(parts) {
				parts = append(parts, &genai.Part{Text: " "})
			}
			if parts == nil {
				parts = []*genai.Part{} // avoid nil parts
			}
			vertexReq.Contents = append(vertexReq.Contents, &genai.Content{
				Role:  role,
				Parts: parts,
			})
		}
	}
	flushPendingToolParts()
	if !callIDs {
		// The IDs only ordered the tool results; the model is not sent any
		for _, content := range vertexReq.Contents {
			dropCallIDs(content.Parts)
		}
	}

	// If all messages were system instructions and no user/assistant messages remain,
	// Vertex API will reject an empty Contents array. Add a minimal user turn as fallback.
	// (Matches LiteLLM _default_user_message_when_system_message_passed logic.)
	if len(vertexReq.Contents) == 0 && vertexReq.SystemInstruction != nil {
		vertexReq.Contents = append(vertexReq.Contents, &genai.Content{
			Role:  "user",
			Parts: []*genai.Part{{Text: "."}},
		})
	}
	if err := ValidateInputImages(model, vertexReq.Contents); err != nil {
		return nil, err
	}
	if err := ValidateLastTurn(model, vertexReq.Contents, "messages"); err != nil {
		return nil, err
	}

	// Tools
	var hasUserFunctions bool
	if len(req.Tools) > 0 {
		toolsResult, err := convertOpenAIToolsToVertex(req.Tools)
		if err != nil {
			return nil, err
		}
		if len(toolsResult.Tools) > 0 {
			vertexReq.Tools = toolsResult.Tools
		}
		hasUserFunctions = toolsResult.HasFunctionDecls && !toolsResult.HasBuiltinTools
	}

	// Tool choice — only set FunctionCallingConfig when function declarations are present.
	// Gemini rejects FunctionCallingConfig without function_declarations.
	if req.ToolChoice != nil && hasUserFunctions {
		vertexReq.ToolConfig = mapToolChoice(req.ToolChoice)
	}

	return vertexReq.MarshalForModel(model)
}

// partsHaveText reports whether any Part in the slice contains a non-empty Text field.
// Used to detect user messages that consist only of media (images, audio, files) with no
// accompanying text — Gemini rejects such messages unless a text Part is present.
func partsHaveText(parts []*genai.Part) bool {
	for _, p := range parts {
		if p != nil && p.Text != "" {
			return true
		}
	}
	return false
}

// ValidateInputImages rejects a request with more images than the model accepts,
// counting every image part of every turn: the upstream limit is per request.
func ValidateInputImages(model string, contents []*genai.Content) error {
	profile := lookupGeminiModelProfile(model)
	if profile == nil || profile.maxInputImages <= 0 {
		return nil
	}
	images := 0
	for _, content := range contents {
		if content == nil {
			continue
		}
		for _, part := range content.Parts {
			if isImagePart(part) {
				images++
			}
		}
	}
	if images <= profile.maxInputImages {
		return nil
	}
	return &converterutil.RequestValidationError{
		Param: "image",
		Code:  "too_many_images",
		Message: fmt.Sprintf("Too many input images: %d were sent, this model accepts at most %d per request",
			images, profile.maxInputImages),
	}
}

func isImagePart(part *genai.Part) bool {
	switch {
	case part == nil:
		return false
	case part.InlineData != nil:
		return IsImageMIME(part.InlineData.MIMEType)
	case part.FileData != nil:
		return IsImageMIME(part.FileData.MIMEType)
	}
	return false
}

// findFunctionNameByToolCallID searches assistant messages' tool_calls for a matching
// tool_call_id and returns the function name. This is needed because many OpenAI clients
// (including Google's own OpenAI-compatible endpoint) don't include the "name" field
// in tool result messages. Without the correct name, Vertex API receives "tool_result"
// as FunctionResponse.Name which doesn't match any FunctionDeclaration, causing the model
// to waste reasoning tokens trying to figure out the context.
//
// It walks every assistant tool call for each lookup; a conversion that
// resolves many tool results uses indexToolCallNames instead, which gives the
// same answers from one walk.
func findFunctionNameByToolCallID(messages []openai.OpenAIMessage, toolCallID string) string {
	for _, msg := range messages {
		if msg.Role != "assistant" || len(msg.ToolCalls) == 0 {
			continue
		}
		for _, tc := range msg.ToolCalls {
			tcMap, ok := tc.(map[string]interface{})
			if !ok {
				continue
			}
			id, _ := tcMap["id"].(string)
			id, _ = converterutil.SplitToolCallIDSignature(id)
			baseToolCallID, _ := converterutil.SplitToolCallIDSignature(toolCallID)
			if id != baseToolCallID {
				continue
			}
			// Extract function name from nested or flat structure
			if funcObj, ok := tcMap["function"].(map[string]interface{}); ok {
				if name, ok := funcObj["name"].(string); ok && name != "" {
					return name
				}
			}
			if name, ok := tcMap["name"].(string); ok && name != "" {
				return name
			}
		}
	}
	return ""
}

// indexToolCallNames maps every assistant tool-call ID (without its thought
// signature suffix) to the function name findFunctionNameByToolCallID returns
// for it: the name of the first tool call with that ID that has one. A
// conversation of N tool calls is walked once instead of once per tool
// result.
func indexToolCallNames(messages []openai.OpenAIMessage) map[string]string {
	names := make(map[string]string)
	for _, msg := range messages {
		if msg.Role != "assistant" || len(msg.ToolCalls) == 0 {
			continue
		}
		for _, tc := range msg.ToolCalls {
			tcMap, ok := tc.(map[string]interface{})
			if !ok {
				continue
			}
			id, _ := tcMap["id"].(string)
			id, _ = converterutil.SplitToolCallIDSignature(id)
			if _, known := names[id]; known {
				continue
			}
			if funcObj, ok := tcMap["function"].(map[string]interface{}); ok {
				if name, ok := funcObj["name"].(string); ok && name != "" {
					names[id] = name
					continue
				}
			}
			if name, ok := tcMap["name"].(string); ok && name != "" {
				names[id] = name
			}
		}
	}
	return names
}
