package vertex

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"

	"google.golang.org/genai"
)

func applyImageReferenceType(part *genai.Part, referenceType, model string) error {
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
	converted, err := convertOpenAIMaskToGemini(part.InlineData.Data, MaxMaskPixels(model))
	if err != nil {
		return err
	}
	part.InlineData.Data = converted
	return nil
}

// pngMaskHeader is what convertOpenAIMaskToGemini needs from the chunk stream
// before deciding whether the pixels need converting at all.
type pngMaskHeader struct {
	width, height int
	colorType     byte
	hasTRNS       bool
}

var pngSignature = []byte("\x89PNG\r\n\x1a\n")

// pngMaskHeaderOf walks the chunk headers (verifying each chunk's CRC) without
// decoding the image data: enough to know its size and whether it carries
// transparency at all.
func pngMaskHeaderOf(data []byte) (pngMaskHeader, error) {
	var h pngMaskHeader
	if len(data) < len(pngSignature) || !bytes.Equal(data[:len(pngSignature)], pngSignature) {
		return h, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
	}
	rest := data[len(pngSignature):]
	seenIHDR := false
	for len(rest) > 0 {
		if len(rest) < 12 {
			return h, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
		}
		length := int(binary.BigEndian.Uint32(rest[:4]))
		typ := rest[4:8]
		if length < 0 || length > 0x7fffffff || len(rest) < 12+length {
			return h, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
		}
		body := rest[8 : 8+length]
		want := binary.BigEndian.Uint32(rest[8+length : 12+length])
		if crc32.ChecksumIEEE(rest[4:8+length]) != want {
			return h, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
		}
		switch string(typ) {
		case "IHDR":
			if seenIHDR || length < 13 {
				return h, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
			}
			seenIHDR = true
			h.width = int(binary.BigEndian.Uint32(body[0:4]))
			h.height = int(binary.BigEndian.Uint32(body[4:8]))
			h.colorType = body[9]
		case "tRNS":
			h.hasTRNS = true
		}
		rest = rest[12+length:]
		if string(typ) == "IDAT" || string(typ) == "IEND" {
			break
		}
	}
	if !seenIHDR || h.width <= 0 || h.height <= 0 {
		return h, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
	}
	return h, nil
}

// Convert transparent pixels to white (edit) and opaque pixels to black (keep).
// Fully opaque masks already use luminance and are forwarded unchanged.
func convertOpenAIMaskToGemini(data []byte, maxPixels int) ([]byte, error) {
	// Compressed byte limits do not bound the decoded image, so the pixel
	// budget is enforced from the cheap header peek before the real decode
	// below ever runs.
	h, err := pngMaskHeaderOf(data)
	if err != nil {
		return nil, err
	}
	if maxPixels > 0 && h.width > maxPixels/h.height {
		return nil, imageValidationError("mask", fmt.Sprintf("Mask exceeds %d pixels", maxPixels), "invalid_mask")
	}
	// pngMaskHeaderOf only validates the chunk headers up to the first IDAT;
	// it never inflates the pixel data, so a mask with a well-formed header
	// but a truncated or corrupt image stream would otherwise pass straight
	// through on the opaque fast path below. Decode fully first so such a
	// mask is rejected as invalid_mask instead of being forwarded upstream.
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, imageValidationError("mask", "Invalid PNG mask", "invalid_mask")
	}
	// Color types 4 and 6 carry an alpha channel; 0, 2 and 3 only when a tRNS
	// chunk is present. Without transparency there is nothing to convert, so
	// skip the per-pixel grayscale copy and re-encode (the decode above still
	// validated the image).
	const ctGrayscale, ctTrueColor, ctPaletted, ctGrayscaleAlpha, ctTrueColorAlpha = 0, 2, 3, 4, 6
	opaque := (h.colorType == ctGrayscale || h.colorType == ctTrueColor || h.colorType == ctPaletted) && !h.hasTRNS
	if opaque {
		return data, nil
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
