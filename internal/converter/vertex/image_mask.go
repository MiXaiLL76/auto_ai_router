package vertex

import (
	"bytes"
	"image"
	"image/color"
	"image/png"

	"google.golang.org/genai"
)

// applyImageReferenceType sets part.ImageMetadata.ReferenceType ("BASE_IMAGE"
// or "MASK", added by images.go/image_edit_json.go for a model that supports
// it) and, for a mask, converts its alpha-based transparency to Google's
// luminance-based one (see convertOpenAIMaskToGemini). A mask must be a PNG;
// anything else is a 400, the same way an unreadable PNG is.
func applyImageReferenceType(part *genai.Part, referenceType string) error {
	part.ImageMetadata = &genai.ImageMetadata{ReferenceType: genai.ImageReferenceType(referenceType)}
	if referenceType != string(genai.ImageReferenceTypeMask) {
		return nil
	}
	if part.FileData != nil && part.FileData.MIMEType == "image/png" {
		// Remote masks must already be luminance masks. Do not fetch them here.
		return nil
	}
	if part.InlineData == nil || part.InlineData.MIMEType != "image/png" {
		return imageValidationError("mask", "Mask must be a PNG image", "invalid_mask")
	}
	converted, ok := convertOpenAIMaskToGemini(part.InlineData.Data)
	if !ok {
		return imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
	}
	part.InlineData.Data = converted
	return nil
}

// convertOpenAIMaskToGemini converts an OpenAI-style edit mask (the alpha
// channel marks where to edit: transparent pixels are edited, opaque ones are
// kept) to Google's style (luminance marks it instead: white is edited, black
// is kept) as an 8-bit grayscale PNG. Alpha at or below 50% (transparency at or
// above 50%) becomes white; above 50% opaque becomes black. A PNG with no
// transparency at all (nothing to convert) is returned unchanged — not every
// grayscale mask a client sends is alpha-based to begin with. ok is false for
// data that does not decode as PNG.
func convertOpenAIMaskToGemini(data []byte) (converted []byte, ok bool) {
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, false
	}
	bounds := img.Bounds()
	gray := image.NewGray(bounds)
	hasAlpha := false
	const halfAlpha = 1 << 15 // half of RGBA's 16-bit alpha range (0-0xFFFF)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			_, _, _, a := img.At(x, y).RGBA()
			if a != 0xffff {
				hasAlpha = true
			}
			level := uint8(0)
			if a <= halfAlpha {
				level = 255
			}
			gray.SetGray(x, y, color.Gray{Y: level})
		}
	}
	if !hasAlpha {
		return data, true
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, gray); err != nil {
		return nil, false
	}
	return buf.Bytes(), true
}
