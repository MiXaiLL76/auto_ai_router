package openai

import (
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

func IsGptImage1MiniModel(modelID string) bool {
	return matchModelFamily(modelID, "gpt-image-1-mini")
}

func normalizeImageMiniQuality(quality string) string {
	switch quality {
	case "standard":
		return "medium"
	case "hd":
		return "high"
	default:
		return quality
	}
}

// watermarkingImageFamilies are image model families that stamp a visible
// watermark on generated images unless the request explicitly opts out.
var watermarkingImageFamilies = []string{"seedream", "dola-seedream", "seededit"}

// AddsImageWatermark reports whether modelID belongs to an image family that
// watermarks its output by default.
func AddsImageWatermark(modelID string) bool {
	for _, family := range watermarkingImageFamilies {
		if matchModelFamily(modelID, family) {
			return true
		}
	}
	return false
}

// DisableImageWatermark forces "watermark": false on a JSON image request,
// overriding any client-supplied value. Other fields are forwarded byte-for-byte;
// bodies that are not a JSON object are returned unchanged — multipart edits get
// the same opt-out from RewriteImageEditMultipart.
func DisableImageWatermark(body []byte) []byte {
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body
	}
	if current, _ := top.Raw("watermark"); string(current) == "false" {
		return body
	}
	return top.Rewrite(jsonscan.Edit{Name: "watermark", Raw: []byte("false")})
}

func RewriteImageMiniJSON(body []byte, modelID string, edit bool) []byte {
	if !IsGptImage1MiniModel(modelID) {
		return body
	}
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body
	}
	var edits []jsonscan.Edit
	raw, _ := top.Raw("quality")
	var quality string
	if json.Unmarshal(raw, &quality) == nil {
		if normalized := normalizeImageMiniQuality(quality); normalized != quality {
			value, _ := json.Marshal(normalized)
			edits = append(edits, jsonscan.Edit{Name: "quality", Raw: value})
		}
	}
	if edit && top.Has("input_fidelity") {
		edits = append(edits, jsonscan.Edit{Name: "input_fidelity"})
	}
	if len(edits) == 0 {
		return body
	}
	return top.Rewrite(edits...)
}
