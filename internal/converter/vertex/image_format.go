package vertex

import (
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"google.golang.org/genai"
)

// This file is Nano Banana 3's output_format / output_compression: unlike
// background and task (plain genai.ImageConfig fields handled alongside
// aspectRatio/imageSize in genconfig.go and image_size.go), a plain format
// choice is a sibling of generationConfig — VertexGenerationConfig.ResponseFormat
// (see types.go) — and JPEG compression quality lives on
// imageConfig.imageOutputOptions but only on Vertex: the Gemini API answers it
// with 400, so it is routed there only when the credential is Vertex.

// resolvedOutputFormat is output_format/output_compression resolved from every
// place a client may put them: the request's top-level fields first, then the
// same image_config object aspectRatio/imageSize/background/task come from
// (top-level and extra_body.generation_config.image_config), mirroring
// resolveChatImageConfig's own precedence.
type resolvedOutputFormat struct {
	outputFormat      string
	outputCompression *int
}

func resolveOutputFormatParams(req *openai.OpenAIRequest) resolvedOutputFormat {
	result := resolvedOutputFormat{
		outputFormat:      req.OutputFormat,
		outputCompression: req.OutputCompression,
	}
	for _, params := range []map[string]interface{}{req.ImageConfig, req.ImageConfigSnake, nestedImageConfigParams(req)} {
		if params == nil {
			continue
		}
		if result.outputFormat == "" {
			if v, ok := params["output_format"].(string); ok && v != "" {
				result.outputFormat = v
			} else if v, ok := params["outputFormat"].(string); ok && v != "" {
				result.outputFormat = v
			}
		}
		if result.outputCompression == nil {
			if v, ok := params["output_compression"].(float64); ok {
				n := int(v)
				result.outputCompression = &n
			} else if v, ok := params["outputCompression"].(float64); ok {
				n := int(v)
				result.outputCompression = &n
			}
		}
	}
	return result
}

// nestedImageConfigParams returns extra_body.generation_config.image_config (or
// its camelCase form): the one source of an image_config object
// resolveChatImageConfig itself reads that is not already folded into req's own
// ImageConfig/ImageConfigSnake fields.
func nestedImageConfigParams(req *openai.OpenAIRequest) map[string]interface{} {
	gcMap, _ := req.ExtraBody["generation_config"].(map[string]interface{})
	if gcMap == nil {
		return nil
	}
	if params, ok := gcMap["image_config"].(map[string]interface{}); ok {
		return params
	}
	if params, ok := gcMap["imageConfig"].(map[string]interface{}); ok {
		return params
	}
	return nil
}

// hasOutputFormatParams reports whether req asks for output_format or
// output_compression anywhere resolveOutputFormatParams reads them.
func hasOutputFormatParams(req *openai.OpenAIRequest) bool {
	params := resolveOutputFormatParams(req)
	return params.outputFormat != "" || params.outputCompression != nil
}

// applyImageOutputFormat resolves output_format/output_compression from req
// onto cfg; see applyImageOutputFormatValues.
func applyImageOutputFormat(cfg *VertexGenerationConfig, req *openai.OpenAIRequest, isVertex bool) error {
	params := resolveOutputFormatParams(req)
	return applyImageOutputFormatValues(cfg, params.outputFormat, params.outputCompression, isVertex)
}

// applyImageOutputFormatValues resolves output_format/output_compression onto
// cfg: responseFormat.image.mimeType for a plain format choice (works on the
// Gemini API and Vertex alike), or imageConfig.imageOutputOptions for JPEG
// compression quality, which only Vertex accepts — the Gemini API answers it
// with 400, so it is never sent there; the format itself still goes through
// responseFormat in that case. cfg.ImageConfig.Background, when set, must
// already be validated and normalized (see validateGeminiImageConfig) by the
// time this runs. Exported as ResolveImageOutputFormat for vertex/responses,
// whose image_generation tool carries the same values without an
// *openai.OpenAIRequest to read them from.
func applyImageOutputFormatValues(cfg *VertexGenerationConfig, rawOutputFormat string, outputCompression *int, isVertex bool) error {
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

	if outputCompression != nil {
		if outputFormat != "jpeg" && outputFormat != "jpg" {
			return &converterutil.RequestValidationError{
				Param:   "output_compression",
				Code:    "unsupported_value",
				Message: "output_compression only applies to output_format jpeg",
			}
		}
		if *outputCompression < 0 || *outputCompression > 100 {
			return converterutil.NewInvalidValueError("output_compression")
		}
		if isVertex {
			quality := ClampInt32(*outputCompression)
			if cfg.ImageConfig == nil {
				cfg.ImageConfig = &genai.ImageConfig{}
			}
			// mimeType here is a real MIME string (imageConfig.outputMimeType's
			// own convention), not responseFormat's "IMAGE_JPEG"-style enum —
			// unconfirmed against a live request as of 2026-12-11; verify before
			// relying on it.
			cfg.ImageConfig.ImageOutputOptions = &genai.ImageConfigImageOutputOptions{
				MIMEType:           "image/jpeg",
				CompressionQuality: &quality,
			}
			return nil
		}
		// Gemini API: imageConfig.imageOutputOptions is answered with 400 there.
		// The compression knob is lost, but the format choice (jpeg) still goes
		// out through responseFormat below.
	}

	if mimeType != "" {
		cfg.ResponseFormat = &VertexResponseFormat{Image: &VertexImageResponseFormat{MimeType: mimeType}}
	}
	return nil
}

// ResolveImageOutputFormat is applyImageOutputFormatValues, gated to a model
// whose profile supports it (a no-op otherwise, same as background/task).
// Exported for vertex/responses's image_generation tool handling.
func ResolveImageOutputFormat(cfg *VertexGenerationConfig, model, outputFormat string, outputCompression *int, isVertex bool) error {
	profile := lookupGeminiModelProfile(model)
	if profile == nil || !profile.supportsImageOutputOptions || (outputFormat == "" && outputCompression == nil) {
		return nil
	}
	return applyImageOutputFormatValues(cfg, outputFormat, outputCompression, isVertex)
}

// ApplyImageConfigExtras validates and sets background/task on imageConfig
// (building one if nil and either is given), for a model whose profile
// supports them (geminiModelProfile.supportsImageOutputOptions) — a no-op
// otherwise. Exported for vertex/responses's image_generation tool handling;
// genconfig.go and image_size.go cover the same ground for the chat/images
// routes, which read background/task out of an image_config-shaped map
// instead of two separate strings.
func ApplyImageConfigExtras(imageConfig *genai.ImageConfig, model, background, task string) (*genai.ImageConfig, error) {
	profile := lookupGeminiModelProfile(model)
	if profile == nil || !profile.supportsImageOutputOptions || (background == "" && task == "") {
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

// buildGenerationConfigForCredential is buildGenerationConfig plus the one
// piece of Nano Banana 3's new image config that depends on the credential
// type: output_compression only exists on Vertex (see applyImageOutputFormat).
// Background and task do not depend on it; buildGenerationConfig already
// applies them through the normal image_config pipeline.
func buildGenerationConfigForCredential(req *openai.OpenAIRequest, model string, isVertex bool) (*VertexGenerationConfig, error) {
	cfg := buildGenerationConfig(req, model)
	profile := lookupGeminiModelProfile(model)
	if profile == nil || !profile.supportsImageOutputOptions || !hasOutputFormatParams(req) {
		return cfg, nil
	}
	if cfg == nil {
		cfg = &VertexGenerationConfig{GenerationConfig: &genai.GenerationConfig{}}
	}
	if err := applyImageOutputFormat(cfg, req, isVertex); err != nil {
		return nil, err
	}
	return cfg, nil
}
