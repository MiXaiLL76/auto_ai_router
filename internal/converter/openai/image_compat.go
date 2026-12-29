package openai

import (
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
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
func DisableImageWatermark(body *reqbody.Body) *reqbody.Body {
	if string(body.Raw("watermark")) == "false" {
		return body
	}
	return body.Edit(jsonscan.Edit{Name: "watermark", Raw: []byte("false")})
}

func RewriteImageMiniJSON(body *reqbody.Body, modelID string, edit bool) *reqbody.Body {
	if !IsGptImage1MiniModel(modelID) {
		return body
	}
	var edits []jsonscan.Edit
	var quality string
	if json.Unmarshal(body.Raw("quality"), &quality) == nil {
		if normalized := normalizeImageMiniQuality(quality); normalized != quality {
			value, _ := json.Marshal(normalized)
			edits = append(edits, jsonscan.Edit{Name: "quality", Raw: value})
		}
	}
	if edit && body.Has("input_fidelity") {
		edits = append(edits, jsonscan.Edit{Name: "input_fidelity"})
	}
	return body.Edit(edits...)
}
