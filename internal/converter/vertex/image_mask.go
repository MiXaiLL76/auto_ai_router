package vertex

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"

	"google.golang.org/genai"
)

// Masked edits support the 2K pixel budget, including non-square images.
const maxInlineMaskPixels = 2048 * 2048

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
	converted, err := convertOpenAIMaskToGemini(part.InlineData.Data)
	if err != nil {
		return err
	}
	part.InlineData.Data = converted
	return nil
}

// Convert transparent pixels to white (edit) and opaque pixels to black (keep).
// Fully opaque masks already use luminance and are forwarded unchanged.
func convertOpenAIMaskToGemini(data []byte) ([]byte, error) {
	// Compressed byte limits do not bound the decoded image or its grayscale copy.
	cfg, err := png.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width <= 0 || cfg.Height <= 0 {
		return nil, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
	}
	if cfg.Width > maxInlineMaskPixels/cfg.Height {
		return nil, imageValidationError("mask", fmt.Sprintf("Mask exceeds %d pixels", maxInlineMaskPixels), "invalid_mask")
	}

	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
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
		return data, nil
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, gray); err != nil {
		return nil, imageValidationError("mask", "Cannot convert PNG mask", "invalid_mask")
	}
	return buf.Bytes(), nil
}
