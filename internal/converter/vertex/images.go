package vertex

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"mime"
	"mime/multipart"
	"net/http"
	"strconv"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/config"
	converterutil "github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"

	"google.golang.org/genai"
)

// VertexImageRequest represents Vertex AI Imagen request
type VertexImageRequest struct {
	Instances  []VertexImageInstance `json:"instances"`
	Parameters VertexImageParameters `json:"parameters"`
}

type VertexImageInstance struct {
	Prompt string `json:"prompt"`
}

type VertexImageParameters struct {
	SampleCount       int    `json:"sampleCount,omitempty"`
	AspectRatio       string `json:"aspectRatio,omitempty"`
	SafetyFilterLevel string `json:"safetyFilterLevel,omitempty"`
	PersonGeneration  string `json:"personGeneration,omitempty"`
}

// VertexImageResponse represents Vertex AI Imagen response
type VertexImageResponse struct {
	Predictions []VertexImagePrediction `json:"predictions"`
}

type VertexImagePrediction struct {
	BytesBase64Encoded string `json:"bytesBase64Encoded"`
	MimeType           string `json:"mimeType"`
}

// BuildVertexImageURL constructs the Vertex AI URL for image generation
// Format: https://{location}-aiplatform.googleapis.com/v1beta1/projects/{project}/locations/{location}/publishers/google/models/{model}:predict
func BuildVertexImageURL(cred *config.CredentialConfig, modelID string) string {
	// For global location (no regional prefix)
	if cred.Location == "global" {
		return fmt.Sprintf(
			"https://aiplatform.googleapis.com/v1beta1/projects/%s/locations/global/publishers/google/models/%s:predict",
			cred.ProjectID, modelID,
		)
	}

	// For regional locations
	return fmt.Sprintf(
		"https://%s-aiplatform.googleapis.com/v1beta1/projects/%s/locations/%s/publishers/google/models/%s:predict",
		cred.Location, cred.ProjectID, cred.Location, modelID,
	)
}

// OpenAIImageToVertex converts OpenAI image request to Vertex AI Imagen format
func OpenAIImageToVertex(openAIBody []byte) ([]byte, error) {
	var openAIReq openai.OpenAIImageRequest
	if err := json.Unmarshal(openAIBody, &openAIReq); err != nil {
		return nil, converterutil.RequestJSONValidationError(err)
	}

	// Convert size to aspect ratio
	aspectRatio := "1:1" // default
	switch openAIReq.Size {
	case "1024x1024", "512x512", "256x256":
		aspectRatio = "1:1"
	case "1792x1024":
		aspectRatio = "16:9"
	case "1024x1792":
		aspectRatio = "9:16"
	}

	// Set sample count (max 10 for image generation)
	sampleCount := 1
	if openAIReq.N != nil && *openAIReq.N > 0 {
		sampleCount = *openAIReq.N
		if sampleCount > 10 {
			sampleCount = 10
		}
	}

	// Handle quality and style (basic mapping)
	safetyLevel := "block_some"
	if openAIReq.Quality == "hd" {
		// For HD quality, we might want stricter safety
		safetyLevel = "block_few"
	}

	vertexReq := VertexImageRequest{
		Instances: []VertexImageInstance{
			{Prompt: openAIReq.Prompt},
		},
		Parameters: VertexImageParameters{
			SampleCount:       sampleCount,
			AspectRatio:       aspectRatio,
			SafetyFilterLevel: safetyLevel,
			PersonGeneration:  "allow_adult",
		},
	}

	return json.Marshal(vertexReq)
}

// VertexImageToOpenAI converts Vertex AI Imagen response to OpenAI format
func VertexImageToOpenAI(vertexBody []byte) ([]byte, error) {
	var vertexResp VertexImageResponse
	if err := json.Unmarshal(vertexBody, &vertexResp); err != nil {
		return nil, fmt.Errorf("failed to parse Vertex image response: %w", err)
	}

	openAIResp := openai.OpenAIImageResponse{
		Created: converterutil.GetCurrentTimestamp(),
		Data:    make([]openai.OpenAIImageData, 0),
	}

	// Convert predictions to OpenAI format
	for _, prediction := range vertexResp.Predictions {
		data := openai.OpenAIImageData{
			B64JSON: prediction.BytesBase64Encoded,
		}
		openAIResp.Data = append(openAIResp.Data, data)
	}

	return json.Marshal(openAIResp)
}

// ImageRequestToOpenAIChatRequest converts OpenAI image generation request to OpenAI chat request format
// This allows Gemini models to generate images through chat API with response_modalities: ["IMAGE"]
func ImageRequestToOpenAIChatRequest(openAIBody []byte) ([]byte, error) {
	return imageRequestToOpenAIChatRequest(openAIBody, "")
}

func imageRequestToOpenAIChatRequest(openAIBody []byte, providerModel string) ([]byte, error) {
	var body imageRequest
	if err := json.Unmarshal(openAIBody, &body); err != nil {
		return nil, converterutil.RequestJSONValidationError(err)
	}
	if strings.TrimSpace(body.Prompt) == "" {
		return nil, imageValidationError("prompt", "Missing required parameter", "missing_required_parameter")
	}
	chat, err := body.chatRequest(providerModel)
	if err != nil {
		return nil, err
	}
	chat.Messages = []openai.OpenAIMessage{{Role: "user", Content: body.Prompt}}
	return json.Marshal(chat)
}

type imageRequest struct {
	openai.OpenAIImageRequest
	geminiImageExtras
}

func (body *imageRequest) chatRequest(providerModel string) (*openai.OpenAIRequest, error) {
	imageReq := &body.OpenAIImageRequest
	if imageReq.N != nil && *imageReq.N <= 0 {
		return nil, converterutil.NewInvalidValueError("n")
	}

	genConfig := map[string]interface{}{
		"response_modalities": []string{"IMAGE"},
	}
	if providerModel == "" {
		providerModel = imageReq.Model
	}
	if err := applyGeminiImageSize(genConfig, providerModel, imageReq.Size); err != nil {
		return nil, err
	}

	// Convert to OpenAI chat request format
	chatReq := openai.OpenAIRequest{
		Model:       imageReq.Model,
		Temperature: imageReq.Temperature,
		TopP:        imageReq.TopP,
		ExtraBody: map[string]interface{}{
			"generation_config": genConfig,
		},
	}
	if imageReq.Seed != nil {
		if *imageReq.Seed < math.MinInt32 || *imageReq.Seed > math.MaxInt32 {
			return nil, converterutil.NewInvalidValueError("seed")
		}
		chatReq.Seed = imageReq.Seed
	}
	if imageReq.N != nil && *imageReq.N > 0 {
		n := clampImageCount(*imageReq.N)
		chatReq.N = &n
	}
	if err := body.applyTo(&chatReq, providerModel); err != nil {
		return nil, err
	}
	if lookupGeminiModelProfile(providerModel).hasImageOptions() {
		if explicit := parseTopLevelImageConfig(&chatReq, providerModel); explicit != nil {
			if _, _, exact := parseExactGeminiImageSize(explicit.ImageSize); exact {
				// Explicit dimensions replace both the ratio and the tier inferred from size.
				delete(genConfig, "image_config")
			}
		}
		imageOptions{
			Background:        imageReq.Background,
			OutputFormat:      imageReq.OutputFormat,
			OutputCompression: imageReq.OutputCompression,
		}.applyTo(&chatReq)
	}
	return &chatReq, nil
}

// geminiImageExtras are the Gemini parameters every images endpoint accepts and hands
// to the chat request's fields of the same names. image_config is an object or that
// object as a JSON string (the multipart form); the others are strings.
//
// A JSON body used to pass them unread, whatever their type. So they are decoded raw
// and checked in applyTo: there a value of the wrong type is a 400 only for a
// profiled model (whose parameters are documented) and is ignored for any other. The
// multipart form has always rejected a malformed image_config, for every model.
type geminiImageExtras struct {
	ImageConfig        json.RawMessage `json:"image_config"`
	ImageConfigCamel   json.RawMessage `json:"imageConfig"`
	AspectRatio        json.RawMessage `json:"aspect_ratio"`
	AspectRatioCamel   json.RawMessage `json:"aspectRatio"`
	ImageSize          json.RawMessage `json:"image_size"`
	ImageSizeCamel     json.RawMessage `json:"imageSize"`
	ThinkingLevel      json.RawMessage `json:"thinking_level"`
	ThinkingLevelCamel json.RawMessage `json:"thinkingLevel"`
	ReasoningEffort    json.RawMessage `json:"reasoning_effort"`
	Task               json.RawMessage `json:"task"`
	MediaResolution    json.RawMessage `json:"media_resolution"`

	fromForm bool // read from multipart form fields
}

// geminiImageExtrasFromFields reads the extras from multipart form fields.
func geminiImageExtrasFromFields(fields map[string]string) geminiImageExtras {
	rawJSON := func(name string) json.RawMessage {
		if fields[name] == "" {
			return nil
		}
		return json.RawMessage(strconv.Quote(fields[name]))
	}
	return geminiImageExtras{
		fromForm:           true,
		ImageConfig:        rawJSON("image_config"),
		ImageConfigCamel:   rawJSON("imageConfig"),
		AspectRatio:        rawJSON("aspect_ratio"),
		AspectRatioCamel:   rawJSON("aspectRatio"),
		ImageSize:          rawJSON("image_size"),
		ImageSizeCamel:     rawJSON("imageSize"),
		ThinkingLevel:      rawJSON("thinking_level"),
		ThinkingLevelCamel: rawJSON("thinkingLevel"),
		ReasoningEffort:    rawJSON("reasoning_effort"),
		Task:               rawJSON("task"),
		MediaResolution:    rawJSON("media_resolution"),
	}
}

// applyTo sets the extras on the chat request, where they override what size mapped
// to. Thinking fields pass only to a model with profiled thinking levels.
func (e geminiImageExtras) applyTo(chatReq *openai.OpenAIRequest, model string) error {
	profile := lookupGeminiModelProfile(model)
	p := imageExtraParser{strict: e.fromForm || profile != nil}
	chatReq.ImageConfigSnake = p.objectField("image_config", e.ImageConfig)
	chatReq.ImageConfig = p.objectField("imageConfig", e.ImageConfigCamel)
	chatReq.AspectRatioSnake = p.stringField("aspect_ratio", e.AspectRatio)
	chatReq.AspectRatio = p.stringField("aspectRatio", e.AspectRatioCamel)
	chatReq.ImageSizeSnake = p.stringField("image_size", e.ImageSize)
	chatReq.ImageSize = p.stringField("imageSize", e.ImageSizeCamel)
	if profile.hasImageOptions() {
		imageOptions{Task: p.stringField("task", e.Task)}.applyTo(chatReq)
		chatReq.MediaResolution = p.stringField("media_resolution", e.MediaResolution)
	}
	if profile.hasThinkingLevels() {
		chatReq.ThinkingLevel = p.stringField("thinking_level", e.ThinkingLevel)
		chatReq.ThinkingLevelCamel = p.stringField("thinkingLevel", e.ThinkingLevelCamel)
		chatReq.ReasoningEffort = p.stringField("reasoning_effort", e.ReasoningEffort)
	}
	return p.err
}

// imageExtraParser decodes geminiImageExtras values. A value it cannot use is
// dropped; when strict, the first such value is also kept as err.
type imageExtraParser struct {
	strict bool
	err    error
}

func (p *imageExtraParser) fail(err error) {
	if p.strict && p.err == nil {
		p.err = err
	}
}

// stringField reads a JSON string; absent and null are "".
func (p *imageExtraParser) stringField(name string, raw json.RawMessage) string {
	if isAbsentJSON(raw) {
		return ""
	}
	var value string
	if json.Unmarshal(raw, &value) != nil {
		p.fail(converterutil.NewInvalidTypeError(name))
		return ""
	}
	return value
}

// objectField reads an object or a JSON string of one; absent, null and "" are nil.
func (p *imageExtraParser) objectField(name string, raw json.RawMessage) map[string]interface{} {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		raw = json.RawMessage(text)
	}
	if isAbsentJSON(raw) {
		return nil
	}
	var parsed map[string]interface{}
	if json.Unmarshal(raw, &parsed) != nil {
		p.fail(imageValidationError(name, "Invalid JSON", "invalid_json"))
		return nil
	}
	return parsed
}

func isAbsentJSON(raw json.RawMessage) bool {
	raw = bytes.TrimSpace(raw)
	return len(raw) == 0 || string(raw) == "null"
}

// ImageEditRequestToOpenAIChatRequest converts JSON or multipart image edit requests
// to an OpenAI chat request for Gemini image-capable models.
func ImageEditRequestToOpenAIChatRequest(openAIBody []byte, contentType string) ([]byte, error) {
	return imageEditRequestToOpenAIChatRequest(openAIBody, contentType, "")
}

func imageEditRequestToOpenAIChatRequest(openAIBody []byte, contentType, providerModel string) ([]byte, error) {
	mediaType, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		return nil, converterutil.NewInvalidValueError("content_type")
	}
	if mediaType == "application/json" {
		return imageEditJSONToOpenAIChatRequest(openAIBody, providerModel)
	}
	if mediaType != "multipart/form-data" {
		return nil, &converterutil.RequestValidationError{Param: "content_type", Message: "Image edits require JSON or multipart form data", StatusCode: http.StatusUnsupportedMediaType}
	}

	boundary := params["boundary"]
	if boundary == "" {
		return nil, converterutil.NewInvalidValueError("content_type")
	}

	reader := multipart.NewReader(bytes.NewReader(openAIBody), boundary)
	fields := make(map[string]string)
	var images, masks []*openai.ImageURL

	for {
		part, err := reader.NextPart()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, imageValidationError("image", "Invalid multipart form data", "invalid_multipart")
		}

		formName := part.FormName()
		if formName == "" {
			continue
		}

		data, readErr := readMultipartPartLimit(part, 20*1024*1024)
		if readErr != nil {
			return nil, readErr
		}

		if part.FileName() == "" {
			fields[formName] = strings.TrimSpace(string(data))
			continue
		}

		mimeType, mimeErr := detectImageMIMEType(part.Header.Get("Content-Type"), data)
		if mimeErr != nil {
			return nil, imageValidationError(formName, "Invalid image data", "invalid_image")
		}

		image := &openai.ImageURL{URL: "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(data)}
		switch formName {
		case "image", "images", "image[]":
			images = append(images, image)
		case "mask":
			masks = append(masks, image)
		}
	}

	model := strings.TrimSpace(fields["model"])
	if model == "" {
		return nil, imageValidationError("model", "Missing required parameter", "missing_required_parameter")
	}
	if providerModel == "" {
		providerModel = model
	}
	body := imageRequest{
		OpenAIImageRequest: openai.OpenAIImageRequest{
			Model: model, Prompt: fields["prompt"], Size: fields["size"],
			Background: fields["background"], OutputFormat: fields["output_format"],
		},
		geminiImageExtras: geminiImageExtrasFromFields(fields),
	}
	if raw := fields["output_compression"]; raw != "" && lookupGeminiModelProfile(providerModel).hasImageOptions() {
		compression, err := strconv.Atoi(raw)
		if err != nil {
			return nil, converterutil.NewInvalidTypeError("output_compression")
		}
		body.OutputCompression = &compression
	}
	if rawSeed := strings.TrimSpace(fields["seed"]); rawSeed != "" {
		seed, err := strconv.ParseInt(rawSeed, 10, 32)
		if err != nil {
			return nil, converterutil.NewInvalidValueError("seed")
		}
		body.Seed = &seed
	}
	if rawTemperature := strings.TrimSpace(fields["temperature"]); rawTemperature != "" {
		temperature, err := parseImageEditFloat(rawTemperature, "temperature")
		if err != nil {
			return nil, err
		}
		body.Temperature = &temperature
	}
	if rawTopP := strings.TrimSpace(fields["top_p"]); rawTopP != "" {
		topP, err := parseImageEditFloat(rawTopP, "top_p")
		if err != nil {
			return nil, err
		}
		body.TopP = &topP
	}
	if rawN := strings.TrimSpace(fields["n"]); rawN != "" {
		n, err := strconv.Atoi(rawN)
		if err != nil {
			return nil, converterutil.NewInvalidTypeError("n")
		}
		if n <= 0 {
			return nil, converterutil.NewInvalidValueError("n")
		}
		body.N = &n
	}
	return body.editRequest(providerModel, images, masks)
}

// JSON and multipart edits must generate the same image roles and prompt.
func (body *imageRequest) editRequest(model string, images, masks []*openai.ImageURL) ([]byte, error) {
	if model == "" {
		model = body.Model
	}
	chat, err := body.chatRequest(model)
	if err != nil {
		return nil, err
	}
	if len(images) == 0 {
		return nil, imageValidationError("image", "Missing required parameter", "missing_required_parameter")
	}
	cfg := resolveChatImageConfig(&genai.GenerationConfig{}, chat, model)
	upscale := cfg != nil && strings.EqualFold(string(cfg.Task), string(genai.ImageTaskUpscale))
	blocks := make([]openai.ContentBlock, 0, len(images)+len(masks)+2)
	if !upscale {
		if strings.TrimSpace(body.Prompt) == "" {
			return nil, imageValidationError("prompt", "Missing required parameter", "missing_required_parameter")
		}
		blocks = append(blocks, openai.ContentBlock{Type: "text", Text: body.Prompt})
	}
	tagged := len(masks) > 0 && lookupGeminiModelProfile(model).hasImageOptions()
	if tagged {
		if len(masks) != 1 {
			return nil, imageValidationError("mask", "Only one mask is supported", "invalid_mask")
		}
		if cfg != nil && (cfg.Task != "" || strings.EqualFold(strings.TrimSpace(cfg.ImageSize), "4K") || strings.EqualFold(strings.TrimSpace(cfg.ImageSize), "8K")) {
			return nil, imageValidationError("mask", "A mask cannot be combined with task, 4K or 8K", "invalid_mask")
		}
		images[0].ReferenceType = string(genai.ImageReferenceTypeBaseImage)
		masks[0].ReferenceType = string(genai.ImageReferenceTypeMask)
	}
	for _, img := range images {
		blocks = append(blocks, openai.ContentBlock{Type: "image_url", ImageURL: img})
	}
	if len(masks) > 0 && !tagged {
		blocks = append(blocks, openai.ContentBlock{Type: "text", Text: "Use the provided mask image to constrain the edit."})
	}
	for _, mask := range masks {
		blocks = append(blocks, openai.ContentBlock{Type: "image_url", ImageURL: mask})
	}
	chat.Messages = []openai.OpenAIMessage{{Role: "user", Content: blocks}}
	return json.Marshal(chat)
}

// VertexChatResponseToOpenAIImage converts Vertex AI chat response with image to OpenAI image format
// Extracts inline image data from chat response and returns it in OpenAI image generation format
func VertexChatResponseToOpenAIImage(vertexBody []byte) ([]byte, error) {
	return VertexChatResponseToOpenAIImageWithModel(vertexBody, "")
}

// VertexChatResponseToOpenAIImageWithModel preserves the client-visible model
// on transformed Gemini Images responses.
func VertexChatResponseToOpenAIImageWithModel(vertexBody []byte, model string) ([]byte, error) {
	var vertexResp genai.GenerateContentResponse
	if err := json.Unmarshal(vertexBody, &vertexResp); err != nil {
		return nil, fmt.Errorf("failed to parse Vertex chat response: %w", err)
	}

	openAIResp := openai.OpenAIImageResponse{
		Created: converterutil.GetCurrentTimestamp(),
		Data:    make([]openai.OpenAIImageData, 0),
		Model:   model,
	}

	// Extract images from candidates. A part that is neither a thought image
	// nor inline image data — toolCall, toolResponse (MEDIA_PROCESSING), text —
	// is silently skipped: this loop only ever acts on InlineData.
	for _, candidate := range vertexResp.Candidates {
		if candidate.Content != nil && candidate.Content.Parts != nil {
			for _, part := range candidate.Content.Parts {
				// A thought image is an interim draft, not a result.
				if part.Thought {
					continue
				}
				// Extract inline data (image) from part
				if part.InlineData != nil {
					// Encode binary image data to base64
					b64Data := base64.StdEncoding.EncodeToString(part.InlineData.Data)
					imageData := openai.OpenAIImageData{
						B64JSON:   b64Data,
						MediaType: part.InlineData.MIMEType,
					}
					openAIResp.Data = append(openAIResp.Data, imageData)
				}
			}
		}
	}
	openAIResp.OutputFormat = ImageOutputFormat(commonImageMediaType(openAIResp.Data))

	if vertexResp.UsageMetadata != nil {
		openAIResp.Usage = convertVertexUsageToImageUsage(vertexResp.UsageMetadata, len(openAIResp.Data))
	}

	return json.Marshal(openAIResp)
}

// ImageOutputFormat converts the per-image MIME type to the OpenAI output_format enum.
func ImageOutputFormat(mimeType string) string {
	format := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(mimeType)), "image/")
	switch format {
	case "jpg":
		return "jpeg"
	case "svg+xml":
		return "svg"
	default:
		return format
	}
}

// Mixed outputs (such as an SVG and a PNG preview) have no shared format.
func commonImageMediaType(data []openai.OpenAIImageData) string {
	if len(data) == 0 || data[0].MediaType == "" {
		return ""
	}
	mediaType := data[0].MediaType
	for _, image := range data[1:] {
		if image.MediaType != mediaType {
			return ""
		}
	}
	return mediaType
}

// convertVertexUsageToImageUsage maps Vertex UsageMetadata to the OpenAI images API usage format.
// The images API uses input_tokens/output_tokens rather than the chat prompt_tokens/completion_tokens.
// Thinking tokens (outside candidatesTokenCount) count as output and are broken out
// as reasoning_tokens, billed at the text rate as on the chat route.
func convertVertexUsageToImageUsage(meta *genai.GenerateContentResponseUsageMetadata, imageCount int) *openai.OpenAIImageUsage {
	inputTokens := int(meta.PromptTokenCount)

	var textTokens, imageTokens int
	for _, detail := range meta.PromptTokensDetails {
		if detail == nil {
			continue
		}
		switch genai.MediaModality(detail.Modality) {
		case genai.MediaModalityImage, genai.MediaModalityVideo:
			imageTokens += int(detail.TokenCount)
		default:
			textTokens += int(detail.TokenCount)
		}
	}
	if textTokens == 0 && imageTokens == 0 {
		textTokens = inputTokens
	}

	outputTokens := int(meta.CandidatesTokenCount)
	outputImageTokens := 0
	for _, detail := range meta.CandidatesTokensDetails {
		if detail == nil {
			continue
		}
		switch genai.MediaModality(detail.Modality) {
		case genai.MediaModalityImage, genai.MediaModalityVideo:
			outputImageTokens += int(detail.TokenCount)
		}
	}
	if outputImageTokens == 0 && imageCount > 0 {
		outputImageTokens = outputTokens
	}
	if outputImageTokens > outputTokens {
		outputImageTokens = outputTokens
	}

	reasoningTokens := max(int(meta.ThoughtsTokenCount), 0)
	outputTokens += reasoningTokens

	var outputTokensDetails *openai.OpenAIImageOutputTokenDetails
	if outputImageTokens > 0 || reasoningTokens > 0 {
		outputTokensDetails = &openai.OpenAIImageOutputTokenDetails{
			ImageTokens:     outputImageTokens,
			ReasoningTokens: reasoningTokens,
		}
	}

	return &openai.OpenAIImageUsage{
		InputTokens: inputTokens,
		InputTokensDetails: openai.OpenAIImageInputTokenDetails{
			TextTokens:  textTokens,
			ImageTokens: imageTokens,
		},
		OutputTokens:        outputTokens,
		OutputTokensDetails: outputTokensDetails,
		TotalTokens:         inputTokens + outputTokens,
	}
}

func parseImageEditFloat(raw, name string) (float64, error) {
	value, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
		return 0, converterutil.NewInvalidValueError(name)
	}
	return value, nil
}

func readMultipartPartLimit(part *multipart.Part, maxBytes int64) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(part, maxBytes+1))
	if err != nil {
		return nil, imageValidationError(part.FormName(), "Invalid multipart form data", "invalid_multipart")
	}
	if int64(len(data)) > maxBytes {
		return nil, converterutil.NewRequestEntityTooLargeError(part.FormName(), "Image exceeds the multipart size limit")
	}
	return data, nil
}

func detectImageMIMEType(headerValue string, data []byte) (string, error) {
	mimeType := strings.TrimSpace(headerValue)
	if mimeType == "" || mimeType == "application/octet-stream" {
		mimeType = http.DetectContentType(data)
	}
	if !IsImageMIME(mimeType) {
		return "", fmt.Errorf("unsupported MIME type %q", mimeType)
	}
	return mimeType, nil
}

func clampImageCount(n int) int {
	if n < 1 {
		return 1
	}
	if n > 10 {
		return 10
	}
	return n
}

func imageValidationError(param, message, code string) error {
	return &converterutil.RequestValidationError{Param: param, Message: message, Code: code}
}
