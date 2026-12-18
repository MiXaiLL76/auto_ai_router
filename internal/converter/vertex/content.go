// Package vertex converts requests and responses between the router's internal form and Google Vertex AI.
package vertex

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	converterutil "github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"google.golang.org/genai"
)

// partMediaResolutionLevels maps image_url.media_resolution's OpenAI-style
// values to genai's per-part enum. detail is deliberately never consulted for
// this — see openai.OpenAIRequest.MediaResolution's doc comment.
var partMediaResolutionLevels = map[string]genai.PartMediaResolutionLevel{
	"low":        genai.PartMediaResolutionLevelMediaResolutionLow,
	"medium":     genai.PartMediaResolutionLevelMediaResolutionMedium,
	"high":       genai.PartMediaResolutionLevelMediaResolutionHigh,
	"ultra_high": genai.PartMediaResolutionLevelMediaResolutionUltraHigh,
}

// extractTextContent extracts the first text block from OpenAI message content
func extractTextContent(content interface{}) string {
	parts := converterutil.ExtractTextBlocks(content)
	if len(parts) == 0 {
		return ""
	}
	return parts[0]
}

// convertContentToParts converts OpenAI content format to genai.Part slice.
// A block the router cannot forward as sent (an oversized or invalid inline
// payload, a refused URL, a document without a usable source) is an error;
// other unusable or unrecognized blocks are skipped silently.
func convertContentToParts(content interface{}) ([]*genai.Part, error) {
	switch c := content.(type) {
	case string:
		return []*genai.Part{{Text: c}}, nil
	case []interface{}:
		var parts []*genai.Part
		type partHandler func(map[string]interface{}) (*genai.Part, error)

		handlers := map[string]partHandler{
			"text": func(block map[string]interface{}) (*genai.Part, error) {
				text, ok := block["text"].(string)
				if !ok {
					return nil, nil
				}
				return &genai.Part{Text: text}, nil
			},
			"image_url": func(block map[string]interface{}) (*genai.Part, error) {
				imageURL, ok := block["image_url"].(map[string]interface{})
				if !ok {
					return nil, nil
				}
				url, ok := imageURL["url"].(string)
				if !ok {
					return nil, nil
				}
				// Try to parse as data URL first, then as regular URL
				part, err := parseDataURLToPart(url)
				if err != nil {
					return nil, err
				}
				if part == nil {
					// If not a data URL, treat as regular URL (http/https)
					part, err = parseURLToPart(url, imageURL, "image_url.url")
					if err != nil {
						return nil, err
					}
				}
				if part == nil {
					return nil, nil
				}
				// reference_type is a marker this router's own image-edit
				// conversion (images.go, image_edit_json.go) adds for a model
				// whose profile supports it (Nano Banana 3); absent for every
				// other caller, so this never changes behavior elsewhere.
				if referenceType, _ := imageURL["reference_type"].(string); referenceType != "" {
					if err := applyImageReferenceType(part, referenceType); err != nil {
						return nil, err
					}
				}
				if resolution, _ := imageURL["media_resolution"].(string); resolution != "" {
					level, ok := partMediaResolutionLevels[strings.ToLower(resolution)]
					if !ok {
						return nil, converterutil.NewInvalidValueError("image_url.media_resolution")
					}
					part.MediaResolution = &genai.PartMediaResolution{Level: level}
				}
				return part, nil
			},
			"input_audio": func(block map[string]interface{}) (*genai.Part, error) {
				audioData, ok := block["input_audio"].(map[string]interface{})
				if !ok {
					return nil, nil
				}
				data, ok := audioData["data"].(string)
				if !ok {
					return nil, nil
				}

				// check base64 payload size before decoding — same limit and
				// same explicit 413 (rather than a silent drop) as images,
				// for the same reason: Vertex/Gemini's real inline-data cap
				// is a single, media-agnostic 100MB (base64-encoded).
				if len(data) > maxBase64Size {
					return nil, converterutil.NewRequestEntityTooLargeError("input_audio.data", fmt.Sprintf("inline audio payload exceeds %dMB limit", maxBase64Size/(1024*1024)))
				}

				// Decode base64 audio data
				decodedData, err := base64.StdEncoding.DecodeString(data)
				if err != nil {
					return nil, nil
				}

				// Empty audio decodes without error but produces a blob with no
				// bytes, which Gemini rejects with 400 INVALID_ARGUMENT
				// ("parts[N].data: required oneof field 'data' must have one
				// initialized field"). Skip it like undecodable data above.
				if len(decodedData) == 0 {
					return nil, nil
				}

				// Determine MIME type from format field or default to wav
				mimeType := "audio/wav"
				if format, ok := audioData["format"].(string); ok && format != "" {
					mimeType = getAudioMimeType(format)
				}

				return &genai.Part{
					InlineData: &genai.Blob{
						MIMEType: mimeType,
						Data:     decodedData,
					},
				}, nil
			},
			"video_url": videoURLPart,
			"file": func(block map[string]interface{}) (*genai.Part, error) {
				fileObj, ok := block["file"].(map[string]interface{})
				if !ok {
					return nil, nil
				}
				// A usable file_id wins over file_data.
				fileID, _ := fileObj["file_id"].(string)
				if fileID != "" {
					// Try to parse as data URL first, then as regular URL
					part, err := parseDataURLToPart(fileID)
					if err != nil {
						return nil, err
					}
					if part == nil {
						// If not a data URL, treat as regular URL (http/https)
						part, err = parseURLToPart(fileID, fileObj, "file.file_id")
						if err != nil {
							return nil, err
						}
					}
					if part != nil {
						return part, nil
					}
				}
				// OpenAI reads a file_data that is not a string, null included, as absent.
				if fileData, ok := fileObj["file_data"].(string); ok {
					return FileDataPart(fileData, "file.file_data")
				}
				// Only reject a link without a usable MIME type after trying file_data.
				if strings.HasPrefix(fileID, "https://") || strings.HasPrefix(fileID, "http://") || strings.HasPrefix(fileID, "gs://") {
					return nil, &converterutil.RequestValidationError{
						Param:   "file.file_id",
						Code:    "missing_file_mime_type",
						Message: converterutil.MissingFileMIMEMessage,
					}
				}
				if fileID != "" {
					return nil, &converterutil.RequestValidationError{
						Param:   "file.file_id",
						Code:    "invalid_file_id",
						Message: converterutil.InvalidFileIDMessage,
					}
				}
				return nil, nil
			},
			// The router's PDF part (docs/getting-started/api.md, "PDF documents").
			"document": func(block map[string]interface{}) (*genai.Part, error) {
				source, _ := block["source"].(map[string]interface{})
				switch source["type"] {
				case "base64":
					// A base64 document is a PDF, as in the Anthropic format.
					if source["media_type"] != "application/pdf" {
						return nil, converterutil.NewRequestValidationError("document.source.media_type", "document media_type must be application/pdf")
					}
					data, _ := source["data"].(string)
					return inlineBase64Part(data, "application/pdf", "document.source.data")
				case "url":
					url, _ := source["url"].(string)
					part, err := parseURLToPart(url, map[string]interface{}{"format": "application/pdf"}, "document.source.url")
					var imageErr *converterutil.ImageError
					if errors.As(err, &imageErr) && imageErr.Reason == converterutil.ImageErrorURLNotAllowed {
						return nil, converterutil.NewRequestValidationError("document.source.url", "document URL is not allowed: use a public https:// URL or a gs:// URI")
					}
					if err != nil {
						return nil, err
					}
					if part == nil {
						return nil, converterutil.NewRequestValidationError("document.source.url", "unsupported URL: use a public https:// URL or a gs:// URI")
					}
					return part, nil
				default:
					return nil, converterutil.NewRequestValidationError("document.source.type", "unsupported document source type")
				}
			},
		}

		for _, block := range c {
			blockMap, ok := block.(map[string]interface{})
			if !ok {
				continue
			}
			contentType, _ := blockMap["type"].(string)
			if handler, ok := handlers[contentType]; ok {
				part, err := handler(blockMap)
				if err != nil {
					return nil, err
				}
				if part != nil {
					parts = append(parts, part)
				}
			}
		}
		return parts, nil
	}
	// use json.Marshal instead of fmt.Sprintf for structured content
	if data, err := json.Marshal(content); err == nil {
		return []*genai.Part{{Text: string(data)}}, nil
	}
	return []*genai.Part{{Text: fmt.Sprintf("%v", content)}}, nil
}
