package vertex

import (
	"encoding/json"
	"math"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"google.golang.org/genai"
)

// Only decode these top-level Chat fields for models that use them. Other
// clients can send e.g. a boolean background, unrelated to image backgrounds.
type imageOptions struct {
	Background        string `json:"background"`
	Task              string `json:"task"`
	OutputFormat      string `json:"output_format"`
	OutputCompression *int   `json:"output_compression"`
}

func (opts imageOptions) applyTo(req *openai.OpenAIRequest) {
	if opts == (imageOptions{}) {
		return
	}
	if req.ImageConfigSnake == nil {
		req.ImageConfigSnake = make(map[string]any)
	}
	params := req.ImageConfigSnake
	if opts.Background != "" {
		params["background"] = opts.Background
	}
	if opts.Task != "" {
		params["task"] = opts.Task
	}
	if opts.OutputFormat != "" {
		params["output_format"] = opts.OutputFormat
	}
	if opts.OutputCompression != nil {
		params["output_compression"] = float64(*opts.OutputCompression)
	}
}

// Read each option independently: an override of the format need not override the quality.
func imageOption(req *openai.OpenAIRequest, name, alias string) any {
	gc, _ := req.ExtraBody["generation_config"].(map[string]any)
	snake, _ := gc["image_config"].(map[string]any)
	camel, _ := gc["imageConfig"].(map[string]any)
	for _, params := range []map[string]any{req.ImageConfigSnake, req.ImageConfig, snake, camel} {
		if v := params[name]; v != nil {
			return v
		}
		if v := params[alias]; v != nil {
			return v
		}
	}
	return nil
}

// ResolveImageOutputFormat applies the same validation to Chat, Images and Responses.
func ResolveImageOutputFormat(cfg *VertexGenerationConfig, model string, format, compression any, isVertex bool) error {
	profile := lookupGeminiModelProfile(model)
	if !profile.hasImageOptions() {
		return nil
	}
	rawOutputFormat, ok := format.(string)
	if format != nil && !ok {
		return converterutil.NewInvalidTypeError("output_format")
	}
	outputFormat := strings.ToLower(strings.TrimSpace(rawOutputFormat))

	var mimeType string
	switch outputFormat {
	case "":
		// No format requested.
	case "png":
		mimeType = "IMAGE_PNG"
	case "jpeg", "jpg":
		mimeType = "IMAGE_JPEG"
	default:
		return unsupportedImageConfigError("output_format", rawOutputFormat, []string{"png", "jpeg"})
	}
	// Case-insensitive: this runs inside buildGenerationConfigForCredential,
	// before validateGeminiImageConfig normalizes Background to upper case.
	transparent := cfg.ImageConfig != nil && strings.EqualFold(string(cfg.ImageConfig.Background), string(genai.BackgroundTransparent))
	if transparent && (outputFormat == "jpeg" || outputFormat == "jpg") {
		return &converterutil.RequestValidationError{
			Param:   "output_format",
			Code:    "unsupported_value",
			Message: "A transparent background requires output_format png (or no output_format): jpeg cannot carry transparency",
		}
	}

	if compression != nil {
		quality, ok := compression.(float64)
		if !ok || quality != math.Trunc(quality) {
			return converterutil.NewInvalidTypeError("output_compression")
		}
		if outputFormat != "jpeg" && outputFormat != "jpg" {
			return &converterutil.RequestValidationError{
				Param:   "output_compression",
				Code:    "unsupported_value",
				Message: "output_compression only applies to output_format jpeg",
			}
		}
		if quality < 0 || quality > 100 {
			return converterutil.NewInvalidValueError("output_compression")
		}
		if isVertex {
			compressionQuality := int32(quality)
			if cfg.ImageConfig == nil {
				cfg.ImageConfig = &genai.ImageConfig{}
			}
			cfg.ImageConfig.ImageOutputOptions = &genai.ImageConfigImageOutputOptions{
				MIMEType:           "image/jpeg",
				CompressionQuality: &compressionQuality,
			}
			return nil
		}
		// Gemini API accepts responseFormat but rejects imageOutputOptions.
	}

	if mimeType != "" {
		format := &VertexResponseFormat{Image: &VertexImageResponseFormat{MimeType: mimeType}}
		var payload any = format
		if isVertex {
			// Vertex AI expects a list of response format entries.
			payload = []*VertexResponseFormat{format}
		}
		raw, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		cfg.ResponseFormat = raw
	}
	return nil
}

// ApplyImageConfigExtras handles background and task on the Responses image_generation tool.
func ApplyImageConfigExtras(imageConfig *genai.ImageConfig, model, background, task string) (*genai.ImageConfig, error) {
	profile := lookupGeminiModelProfile(model)
	if !profile.hasImageOptions() || (background == "" && task == "") {
		return imageConfig, nil
	}
	if imageConfig == nil {
		imageConfig = &genai.ImageConfig{}
	}
	imageConfig.Background = genai.Background(background)
	imageConfig.Task = genai.ImageTask(task)
	if err := validateImageOutputOptions(profile, imageConfig); err != nil {
		return nil, err
	}
	return imageConfig, nil
}

func buildGenerationConfigForCredential(req *openai.OpenAIRequest, model string, isVertex bool) (*VertexGenerationConfig, error) {
	cfg := buildGenerationConfig(req, model)
	profile := lookupGeminiModelProfile(model)
	if profile != nil && profile.rejectsTextOnlyResponse && cfg != nil && len(cfg.ResponseModalities) == 1 && cfg.ResponseModalities[0] == "TEXT" {
		return nil, textOnlyResponseError()
	}
	if !profile.hasImageOptions() {
		return cfg, nil
	}
	if cfg == nil {
		cfg = &VertexGenerationConfig{GenerationConfig: &genai.GenerationConfig{}}
	}
	format := imageOption(req, "output_format", "outputFormat")
	compression := imageOption(req, "output_compression", "outputCompression")
	if err := ResolveImageOutputFormat(cfg, model, format, compression, isVertex); err != nil {
		return nil, err
	}
	return cfg, nil
}

// UPSCALE uses the source images' geometry and generates its own prompt.
// In particular, omit the blank text part normally added to image-only turns.
func (r *VertexRequest) prepareUpscale(cfg *genai.ImageConfig) error {
	// Google rejects systemInstruction and search tools for direct upsampling:
	// upscaling is not a prompt-driven generation turn.
	if r.SystemInstruction != nil && len(r.SystemInstruction.Parts) > 0 {
		return &converterutil.RequestValidationError{
			Param:   "system_instruction",
			Code:    "unsupported_value",
			Message: "Upscaling does not accept system instructions",
		}
	}
	for _, tool := range r.Tools {
		if tool != nil && (tool.GoogleSearch != nil || tool.GoogleSearchRetrieval != nil) {
			return &converterutil.RequestValidationError{
				Param:   "tools",
				Code:    "unsupported_value",
				Message: "Upscaling does not accept Google Search tools",
			}
		}
	}
	cfg.ImageSize = strings.ToUpper(strings.TrimSpace(cfg.ImageSize))
	switch cfg.ImageSize {
	case "", "2K", "4K", "8K":
	default:
		return unsupportedImageConfigError("image_size", cfg.ImageSize, []string{"2K", "4K", "8K"})
	}
	cfg.AspectRatio = ""
	var parts []*genai.Part
	if len(r.Contents) > 0 {
		for _, part := range r.Contents[len(r.Contents)-1].Parts {
			if isImagePart(part) {
				parts = append(parts, part)
			}
		}
	}
	if len(parts) == 0 {
		return converterutil.NewRequestValidationError("image", "Upscaling requires at least one source image")
	}
	r.Contents[len(r.Contents)-1].Parts = parts
	return nil
}
