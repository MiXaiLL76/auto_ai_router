package vertex

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"mime/multipart"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gemini-nano-banana-3 carries none of the substrings the package otherwise keys
// capabilities on: everything below comes from its geminiModelProfile (see
// model_profile.go). Kept in a file of its own so Nano Banana 2.1's tests and
// helpers (nano_banana_test.go) are untouched by this model's addition.
const nanoBanana3 = "gemini-nano-banana-3"

func TestLookupGeminiModelProfileNanoBanana3(t *testing.T) {
	for _, model := range []string{nanoBanana3, "GEMINI-NANO-BANANA-3", "publishers/google/models/gemini-nano-banana-3",
		"gemini-nano-banana-3-preview-12-2026", "gemini-nano-banana-3@001"} {
		assert.NotNil(t, lookupGeminiModelProfile(model), model)
	}
	for _, model := range []string{"", "gemini-nano-banana-3-lite", "gemini-nano-banana-30"} {
		assert.Nil(t, lookupGeminiModelProfile(model), model)
	}
	// A different model, not merely absent from the table.
	assert.NotEqual(t, nanoBanana3, lookupGeminiModelProfile(nanoBanana21).id)
	assert.True(t, isImageModel(nanoBanana3))
	assert.True(t, isThinkingCapableModel(nanoBanana3))
	assert.Equal(t, []string{"1K", "2K", "4K", "8K"}, geminiImageProfileForModel(nanoBanana3).resolutionValues())
}

// TestNanoBanana3ImageSizeGrid spot-checks the model's own grid at every tier,
// including ratios whose 2K/4K/8K are not a uniform multiple of 1K and so need
// their own override entries (see nanoBanana3ImageRatios).
func TestNanoBanana3ImageSizeGrid(t *testing.T) {
	tests := []struct {
		size, aspectRatio, imageSize string
	}{
		{"1024x1024", "1:1", "1K"},
		{"2048x2048", "1:1", "2K"},
		{"4096x4096", "1:1", "4K"},
		{"8192x8192", "1:1", "8K"},
		{"895x1120", "4:5", "1K"},
		{"1817x2272", "4:5", "2K"},
		{"3634x4544", "4:5", "4K"},
		{"7268x9088", "4:5", "8K"},
		{"1344x756", "16:9", "1K"},
		{"5440x3060", "16:9", "4K"},
		{"1493x640", "21:9", "1K"},
		{"12244x5248", "21:9", "8K"},
	}
	for _, tt := range tests {
		t.Run(tt.size, func(t *testing.T) {
			config, err := mapGeminiImageSize(nanoBanana3, tt.size)
			require.NoError(t, err)
			require.NotNil(t, config)
			assert.Equal(t, tt.aspectRatio, config.aspectRatio)
			assert.Equal(t, tt.imageSize, config.imageSize)
		})
	}
}

// TestNanoBanana3ImageSizeLegacyGrid: a size landing exactly on one of Nano
// Banana 2.1's own (ratio, resolution) pairs keeps the same price tier moving to
// Nano Banana 3, even though Nano Banana 3's own pixels for that tier differ.
func TestNanoBanana3ImageSizeLegacyGrid(t *testing.T) {
	// 2.1's 3:2 at 1K; Nano Banana 3's own 3:2 at 1K is 1248x832, not this.
	config, err := mapGeminiImageSize(nanoBanana3, "1264x848")
	require.NoError(t, err)
	require.NotNil(t, config)
	assert.Equal(t, "3:2", config.aspectRatio)
	assert.Equal(t, "1K", config.imageSize)
}

// TestNanoBanana3ImageSizeExactPassthrough covers the exact-pixel-size
// passthrough (no snapping to a grid preset) within the documented bounds.
func TestNanoBanana3ImageSizeExactPassthrough(t *testing.T) {
	tests := []string{"1536x1024", "1000x700", "3072x512", "2016x2016"}
	for _, size := range tests {
		t.Run(size, func(t *testing.T) {
			config, err := mapGeminiImageSize(nanoBanana3, size)
			require.NoError(t, err)
			require.NotNil(t, config)
			assert.Empty(t, config.aspectRatio, "no aspect ratio alongside an exact size")
			assert.Equal(t, size, config.imageSize)
		})
	}
}

// TestNanoBanana3ImageSizeCoversRequest: a size off the grid and outside the
// exact-passthrough bounds snaps to the smallest preset covering it (3%
// tolerance), clamped to 8K when nothing is big enough.
func TestNanoBanana3ImageSizeCoversRequest(t *testing.T) {
	config, err := mapGeminiImageSize(nanoBanana3, "3840x2160")
	require.NoError(t, err)
	require.NotNil(t, config)
	assert.Equal(t, "16:9", config.aspectRatio)
	assert.Equal(t, "4K", config.imageSize)

	config, err = mapGeminiImageSize(nanoBanana3, "20000x20000")
	require.NoError(t, err)
	require.NotNil(t, config)
	assert.Equal(t, "1:1", config.aspectRatio)
	assert.Equal(t, "8K", config.imageSize, "bigger than every preset clamps to the largest, not an error")
}

// TestNanoBanana3ExplicitImageSizeBounds covers the native image_config.image_size
// field given as a literal pixel size: accepted within bounds, rejected outside
// them or together with aspect_ratio — unlike the OpenAI "size" mapping, which
// falls back to the nearest preset instead of erroring.
func TestNanoBanana3ExplicitImageSizeBounds(t *testing.T) {
	for _, size := range []string{"512x512", "2048x2048", "4096x512", "512x4096"} {
		request := nano3Chat(t, fmt.Sprintf(`"image_size":%q`, size))
		assert.Equal(t, size, mapAt(t, generationConfigOf(t, request), "imageConfig")["imageSize"])
	}
	t.Run("literal size accepted", func(t *testing.T) {
		req := nano3Chat(t, `"image_config":{"image_size":"1536x1024"}`)
		imageConfig := mapAt(t, generationConfigOf(t, req), "imageConfig")
		assert.Equal(t, "1536x1024", imageConfig["imageSize"])
		assert.NotContains(t, imageConfig, "aspectRatio")
	})

	rejected := []struct {
		name   string
		params string
	}{
		{name: "too large an area", params: `"image_config":{"image_size":"2049x2048"}`},
		{name: "too small an area", params: `"image_config":{"image_size":"100x100"}`},
		{name: "too extreme a ratio", params: `"image_config":{"image_size":"4097x512"}`},
		{name: "literal size together with aspect_ratio", params: `"image_config":{"image_size":"1536x1024","aspect_ratio":"3:2"}`},
	}
	for _, tt := range rejected {
		t.Run(tt.name, func(t *testing.T) {
			body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Draw"}],"extra_body":{"generation_config":{%s}}}`,
				nanoBanana3, tt.params)
			_, err := OpenAIToVertex([]byte(body), false, false, nanoBanana3, "application/json")
			testhelpers.RequireValidationError(t, err, "image_size", "invalid_value")
		})
	}
}

// TestNanoBanana3DropsUnsupportedParams covers the parameters this model's
// profile drops silently (sampling params, max output tokens) and the one it
// refuses outright (n > 1) rather than letting Google answer with 400.
func TestNanoBanana3DropsUnsupportedParams(t *testing.T) {
	generationConfig := generationConfigOf(t, nano3Chat(t, `"temperature":0.7,"top_p":0.9,"seed":42,"max_tokens":500,`+
		`"extra_body":{"generation_config":{"top_k":40}}`))
	for _, key := range append(append([]string{}, unsupportedSamplingKeys...), "maxOutputTokens") {
		assert.NotContains(t, generationConfig, key)
	}

	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Draw"}],"n":2}`, nanoBanana3)
	_, err := OpenAIToVertex([]byte(body), false, false, nanoBanana3, "application/json")
	testhelpers.RequireValidationError(t, err, "n", "unsupported_value")
}

// TestNanoBanana3TextOnlyResponseRejected: Vertex 400s a request whose response
// modalities resolve to ["TEXT"] alone on this image-only model; the router
// refuses it before any upstream call, rather than depending on which credential
// type it lands on.
func TestNanoBanana3TextOnlyResponseRejected(t *testing.T) {
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Draw"}],"modalities":["text"]}`, nanoBanana3)
	_, err := OpenAIToVertex([]byte(body), false, false, nanoBanana3, "application/json")
	testhelpers.RequireValidationError(t, err, "modalities", "unsupported_value")

	t.Run("text and image together is fine", func(t *testing.T) {
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Draw"}],"modalities":["text","image"]}`, nanoBanana3)
		_, err := OpenAIToVertex([]byte(body), false, false, nanoBanana3, "application/json")
		require.NoError(t, err)
	})
}

// TestNanoBanana3SkipsForceStreamForTTFT confirms the model opts out of
// force_stream_for_ttft (see proxy.applyForceStream) while 2.1 and other models
// are unaffected.
func TestNanoBanana3SkipsForceStreamForTTFT(t *testing.T) {
	assert.True(t, SkipsForceStreamForTTFT(nanoBanana3))
	assert.False(t, SkipsForceStreamForTTFT(nanoBanana21))
	assert.False(t, SkipsForceStreamForTTFT("gemini-3.1-flash-image"))
}

// TestNanoBanana3LimitsConcurrentGenerations confirms only this model's
// requests count against server.max_concurrent_image_generations (see
// proxy.imageGenerationLimit); 2.1 and other image models are unaffected.
func TestNanoBanana3LimitsConcurrentGenerations(t *testing.T) {
	assert.True(t, LimitsConcurrentImageGenerations(nanoBanana3))
	assert.True(t, LimitsConcurrentImageGenerations("google/gemini-nano-banana-3"), "provider prefix stripped")
	assert.False(t, LimitsConcurrentImageGenerations(nanoBanana21))
	assert.False(t, LimitsConcurrentImageGenerations("gemini-3.1-flash-image"))
}

func nano3Chat(t *testing.T, params string) map[string]interface{} {
	t.Helper()
	return nano3ChatForCredential(t, params, false)
}

func nano3ChatForCredential(t *testing.T, params string, isVertex bool) map[string]interface{} {
	t.Helper()
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Draw a banana"}],%s}`, nanoBanana3, params)
	out, err := OpenAIToVertexForCredential([]byte(body), false, false, nanoBanana3, "application/json", isVertex)
	require.NoError(t, err)
	var req map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &req))
	return req
}

func nano3ChatErr(t *testing.T, params string, isVertex bool) error {
	t.Helper()
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Draw a banana"}],%s}`, nanoBanana3, params)
	_, err := OpenAIToVertexForCredential([]byte(body), false, false, nanoBanana3, "application/json", isVertex)
	return err
}

// --- A4: background, task, output_format, output_compression ---

func TestNanoBanana3Background(t *testing.T) {
	t.Run("nested in image_config", func(t *testing.T) {
		req := nano3Chat(t, `"image_config":{"background":"transparent"}`)
		imageConfig := mapAt(t, generationConfigOf(t, req), "imageConfig")
		assert.Equal(t, "TRANSPARENT", imageConfig["background"])
	})
	t.Run("top-level", func(t *testing.T) {
		req := nano3Chat(t, `"background":"opaque"`)
		imageConfig := mapAt(t, generationConfigOf(t, req), "imageConfig")
		assert.Equal(t, "OPAQUE", imageConfig["background"])
	})
	t.Run("unknown value is 400", func(t *testing.T) {
		err := nano3ChatErr(t, `"background":"blurred"`, false)
		testhelpers.RequireValidationError(t, err, "background", "invalid_value")
	})
	t.Run("not forwarded for a model that doesn't advertise it", func(t *testing.T) {
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"Draw"}],"background":"transparent"}`, nanoBanana21)
		out, err := OpenAIToVertex([]byte(body), false, false, nanoBanana21, "application/json")
		require.NoError(t, err)
		req := decodeVertexRequest(t, out)
		if genConfig, ok := req["generationConfig"].(map[string]interface{}); ok {
			if imageConfig, ok := genConfig["imageConfig"].(map[string]interface{}); ok {
				assert.NotContains(t, imageConfig, "background")
			}
		}
	})
}

func TestNanoBanana3Task(t *testing.T) {
	t.Run("upscale chat image", func(t *testing.T) {
		body := fmt.Sprintf(`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q}}]}],"task":"upscale","image_size":"4K"}`, testImageDataURL(0))
		out, err := OpenAIToVertex([]byte(body), false, false, nanoBanana3, "application/json")
		require.NoError(t, err)
		req := decodeVertexRequest(t, out)
		assert.Len(t, contentParts(t, req), 1)
		assert.Equal(t, "UPSCALE", mapAt(t, generationConfigOf(t, req), "imageConfig")["task"])
	})
	t.Run("upscale needs input", func(t *testing.T) {
		err := nano3ChatErr(t, `"task":"upscale"`, false)
		require.ErrorContains(t, err, "source image")
	})
	t.Run("svg_layering", func(t *testing.T) {
		req := nano3Chat(t, `"image_config":{"task":"svg_layering"}`)
		imageConfig := mapAt(t, generationConfigOf(t, req), "imageConfig")
		assert.Equal(t, "SVG_LAYERING", imageConfig["task"])
	})
	t.Run("unknown value is 400", func(t *testing.T) {
		err := nano3ChatErr(t, `"task":"enhance"`, false)
		testhelpers.RequireValidationError(t, err, "task", "invalid_value")
	})
}

func TestNanoBanana3OutputFormat(t *testing.T) {
	t.Run("png", func(t *testing.T) {
		req := nano3Chat(t, `"output_format":"png"`)
		responseFormat := mapAt(t, generationConfigOf(t, req), "responseFormat")
		image := mapAt(t, responseFormat, "image")
		assert.Equal(t, "IMAGE_PNG", image["mimeType"])
	})
	t.Run("jpeg", func(t *testing.T) {
		req := nano3Chat(t, `"output_format":"jpeg"`)
		responseFormat := mapAt(t, generationConfigOf(t, req), "responseFormat")
		image := mapAt(t, responseFormat, "image")
		assert.Equal(t, "IMAGE_JPEG", image["mimeType"])
	})
	t.Run("webp is 400", func(t *testing.T) {
		err := nano3ChatErr(t, `"output_format":"webp"`, false)
		testhelpers.RequireValidationError(t, err, "output_format", "invalid_value")
	})
	t.Run("Vertex: responseFormat is a list of entries", func(t *testing.T) {
		// Vertex AI takes generationConfig.responseFormat as an array, the
		// Gemini API as a single object.
		req := nano3ChatForCredential(t, `"output_format":"png"`, true)
		generationConfig := generationConfigOf(t, req)
		entries, ok := generationConfig["responseFormat"].([]interface{})
		require.True(t, ok, "Vertex expects a list, got %T", generationConfig["responseFormat"])
		require.Len(t, entries, 1)
		entry, ok := entries[0].(map[string]interface{})
		require.True(t, ok)
		image, ok := entry["image"].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "IMAGE_PNG", image["mimeType"])
	})
	t.Run("transparent background with jpeg is 400", func(t *testing.T) {
		err := nano3ChatErr(t, `"background":"transparent","output_format":"jpeg"`, false)
		testhelpers.RequireValidationError(t, err, "output_format", "unsupported_value")
	})
	t.Run("transparent background with png is fine", func(t *testing.T) {
		req := nano3Chat(t, `"background":"transparent","output_format":"png"`)
		responseFormat := mapAt(t, generationConfigOf(t, req), "responseFormat")
		assert.Equal(t, "IMAGE_PNG", mapAt(t, responseFormat, "image")["mimeType"])
	})
}

func TestNanoBanana3OutputCompression(t *testing.T) {
	t.Run("Vertex: imageConfig.imageOutputOptions, no responseFormat", func(t *testing.T) {
		req := nano3ChatForCredential(t, `"output_format":"jpeg","output_compression":80`, true)
		imageConfig := mapAt(t, generationConfigOf(t, req), "imageConfig")
		options := mapAt(t, imageConfig, "imageOutputOptions")
		assert.Equal(t, "image/jpeg", options["mimeType"])
		assert.Equal(t, float64(80), options["compressionQuality"])
		assert.NotContains(t, generationConfigOf(t, req), "responseFormat")
	})
	t.Run("Gemini API: no imageOutputOptions, format still goes through responseFormat", func(t *testing.T) {
		req := nano3ChatForCredential(t, `"output_format":"jpeg","output_compression":80`, false)
		generationConfig := generationConfigOf(t, req)
		if imageConfig, ok := generationConfig["imageConfig"].(map[string]interface{}); ok {
			assert.NotContains(t, imageConfig, "imageOutputOptions")
		}
		responseFormat := mapAt(t, generationConfig, "responseFormat")
		assert.Equal(t, "IMAGE_JPEG", mapAt(t, responseFormat, "image")["mimeType"])
	})
	t.Run("without jpeg is 400", func(t *testing.T) {
		err := nano3ChatErr(t, `"output_format":"png","output_compression":80`, true)
		testhelpers.RequireValidationError(t, err, "output_compression", "unsupported_value")
	})
	t.Run("out of range is 400", func(t *testing.T) {
		err := nano3ChatErr(t, `"output_format":"jpeg","output_compression":150`, true)
		testhelpers.RequireValidationError(t, err, "output_compression", "invalid_value")
	})
}

// --- A5: masks and reference images ---

func TestNanoBanana3EditReferenceImages(t *testing.T) {
	body := nano3EditBody(t, true)
	out, err := OpenAIToVertex(body, false, true, nanoBanana3, "application/json")
	require.NoError(t, err)
	req := decodeVertexRequest(t, out)
	parts := contentParts(t, req)

	var imageParts []map[string]interface{}
	for _, part := range parts {
		p := part.(map[string]interface{})
		if _, ok := p["inlineData"]; ok {
			imageParts = append(imageParts, p)
		}
	}
	require.Len(t, imageParts, 2, "one base image, one mask")
	assert.Equal(t, "BASE_IMAGE", mapAt(t, imageParts[0], "imageMetadata")["referenceType"])
	assert.Equal(t, "MASK", mapAt(t, imageParts[1], "imageMetadata")["referenceType"])

	for _, p := range parts {
		if text, ok := p.(map[string]interface{})["text"].(string); ok {
			assert.NotContains(t, text, "mask image to constrain", "no text hint once referenceType tags the mask")
		}
	}
}

func TestNanoBanana3MaskPixelLimit(t *testing.T) {
	var buf bytes.Buffer
	encode := func(width, height int) []byte {
		buf.Reset()
		require.NoError(t, png.Encode(&buf, image.NewGray(image.Rect(0, 0, width, height))))
		return buf.Bytes()
	}
	convert := func(mask []byte) error {
		_, err := OpenAIToVertex(nano3EditBodyWithMask(t, mask), false, true, nanoBanana3, "application/json")
		return err
	}
	require.NoError(t, convert(encode(2048, 2048)))
	require.NoError(t, convert(encode(2720, 1530)))

	oversize := encode(2049, 2048)
	// A header alone must trigger the same size check as a complete PNG.
	for _, mask := range [][]byte{oversize, oversize[:33]} {
		err := convert(mask)
		testhelpers.RequireValidationError(t, err, "mask", "invalid_mask")
		require.ErrorContains(t, err, "pixels")
	}
	testhelpers.RequireValidationError(t, convert([]byte("invalid PNG")), "mask", "invalid_mask")
}

// TestNanoBanana3MaskRejectsOpaqueWithCorruptImageData guards the opaque fast
// path in convertOpenAIMaskToGemini: pngMaskHeaderOf only validates chunk
// headers up to the first IDAT, so a mask whose declared size/color type look
// fine but whose image data is corrupt must still be decoded (and rejected),
// not forwarded upstream unchanged just because it classified as opaque.
func TestNanoBanana3MaskRejectsOpaqueWithCorruptImageData(t *testing.T) {
	chunk := func(typ string, body []byte) []byte {
		var buf bytes.Buffer
		length := make([]byte, 4)
		binary.BigEndian.PutUint32(length, uint32(len(body)))
		buf.Write(length)
		buf.WriteString(typ)
		buf.Write(body)
		crc := make([]byte, 4)
		binary.BigEndian.PutUint32(crc, crc32.ChecksumIEEE(append([]byte(typ), body...)))
		buf.Write(crc)
		return buf.Bytes()
	}
	ihdr := make([]byte, 13)
	binary.BigEndian.PutUint32(ihdr[0:4], 8) // width
	binary.BigEndian.PutUint32(ihdr[4:8], 8) // height
	ihdr[8] = 8                              // bit depth
	ihdr[9] = 0                              // color type 0: grayscale, no alpha -> classifies opaque
	var mask bytes.Buffer
	mask.Write(pngSignature)
	mask.Write(chunk("IHDR", ihdr))
	// Structurally a valid chunk (correct length and CRC for the bytes it
	// declares), but not an actual deflate-compressed image stream, and no
	// IEND follows: pngMaskHeaderOf accepts this (it stops at the first
	// IDAT), png.Decode must not.
	mask.Write(chunk("IDAT", []byte("not a real deflate stream")))

	_, err := OpenAIToVertex(nano3EditBodyWithMask(t, mask.Bytes()), false, true, nanoBanana3, "application/json")
	testhelpers.RequireValidationError(t, err, "mask", "invalid_mask")
}

func TestNanoBanana3MaskConversion(t *testing.T) {
	t.Run("alpha mask converted to grayscale luminance", func(t *testing.T) {
		mask := testAlphaMaskPNG(t)
		body := nano3EditBodyWithMask(t, mask)
		out, err := OpenAIToVertex(body, false, true, nanoBanana3, "application/json")
		require.NoError(t, err)
		parts := contentParts(t, decodeVertexRequest(t, out))
		maskPart := findMaskPart(t, parts)
		decoded, err := base64.StdEncoding.DecodeString(maskPart["data"].(string))
		require.NoError(t, err)
		img, err := png.Decode(bytes.NewReader(decoded))
		require.NoError(t, err)
		// Transparent pixel (0,0) -> white (edit); opaque pixel (1,0) -> black (keep).
		assert.Equal(t, color.Gray{Y: 255}, color.GrayModel.Convert(img.At(0, 0)))
		assert.Equal(t, color.Gray{Y: 0}, color.GrayModel.Convert(img.At(1, 0)))
	})

	t.Run("mask not PNG is 400", func(t *testing.T) {
		body := nano3EditBodyWithRawMask(t, "image/jpeg", []byte("not a real jpeg but has a mime type"))
		_, err := OpenAIToVertex(body, false, true, nanoBanana3, "application/json")
		testhelpers.RequireValidationError(t, err, "mask", "invalid_mask")
	})

	t.Run("2.1 still gets the text-hint, untagged mask", func(t *testing.T) {
		mask := testAlphaMaskPNG(t)
		body, err := json.Marshal(map[string]interface{}{
			"model":  nanoBanana21,
			"image":  "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("image-00")),
			"mask":   "data:image/png;base64," + base64.StdEncoding.EncodeToString(mask),
			"prompt": "Combine these",
		})
		require.NoError(t, err)
		out, err := OpenAIToVertex(body, false, true, nanoBanana21, "application/json")
		require.NoError(t, err)
		parts := contentParts(t, decodeVertexRequest(t, out))
		var sawHint bool
		for _, p := range parts {
			if text, ok := p.(map[string]interface{})["text"].(string); ok && text == "Use the provided mask image to constrain the edit." {
				sawHint = true
			}
			if _, ok := p.(map[string]interface{})["imageMetadata"]; ok {
				t.Fatal("2.1 must not get imageMetadata tags")
			}
		}
		assert.True(t, sawHint, "2.1 keeps the old text-hint behavior")
	})
}

// --- A6: media_type in the Images API response ---

func TestNanoBanana3ImageResponseMediaType(t *testing.T) {
	vertexBody := `{"candidates":[{"content":{"parts":[
		{"inlineData":{"mimeType":"image/png","data":"AAAA"}},
		{"toolCall":{"name":"x"}},
		{"toolResponse":{"name":"x"}}
	]}}]}`
	out, err := VertexChatResponseToOpenAIImage([]byte(vertexBody))
	require.NoError(t, err)
	var resp struct {
		Data []struct {
			MediaType string `json:"media_type"`
		} `json:"data"`
		OutputFormat string `json:"output_format"`
	}
	require.NoError(t, json.Unmarshal(out, &resp))
	require.Len(t, resp.Data, 1, "toolCall/toolResponse parts are skipped")
	assert.Equal(t, "image/png", resp.Data[0].MediaType)
	assert.Equal(t, "png", resp.OutputFormat)
}

func TestNanoBanana3ImageResponseMixedMediaTypeNoCommonFormat(t *testing.T) {
	vertexBody := `{"candidates":[{"content":{"parts":[
		{"inlineData":{"mimeType":"image/svg+xml","data":"AAAA"}},
		{"inlineData":{"mimeType":"image/png","data":"BBBB"}}
	]}}]}`
	out, err := VertexChatResponseToOpenAIImage([]byte(vertexBody))
	require.NoError(t, err)
	var resp struct {
		Data []struct {
			MediaType string `json:"media_type"`
		} `json:"data"`
		OutputFormat string `json:"output_format"`
	}
	require.NoError(t, json.Unmarshal(out, &resp))
	require.Len(t, resp.Data, 2)
	assert.Equal(t, "image/svg+xml", resp.Data[0].MediaType)
	assert.Equal(t, "image/png", resp.Data[1].MediaType)
	assert.Empty(t, resp.OutputFormat, "mixed formats: no single output_format")
}

// --- A7: mediaResolution ---

func TestGeminiNativeMediaResolution(t *testing.T) {
	// Only the profiled model carries the field: a model this feature was never
	// verified against must not gain a new validation rule or a new outbound
	// wire field from its name.
	for _, tc := range []struct{ model, params, want string }{
		{nanoBanana3, `"media_resolution":"MEDIA_RESOLUTION_LOW"`, "MEDIA_RESOLUTION_LOW"},
		{nanoBanana3, `"extra_body":{"generation_config":{"mediaResolution":"Media_Resolution_High"}}`, "MEDIA_RESOLUTION_HIGH"},
		{nanoBanana3, `"extra_body":{"generation_config":{"media_resolution":"media_resolution_medium"}}`, "MEDIA_RESOLUTION_MEDIUM"},
	} {
		t.Run(tc.model, func(t *testing.T) {
			body := fmt.Sprintf(`{"messages":[{"role":"user","content":"Describe"}],%s}`, tc.params)
			out, err := OpenAIToVertex([]byte(body), false, false, tc.model, "application/json")
			require.NoError(t, err)
			assert.Equal(t, tc.want, generationConfigOf(t, decodeVertexRequest(t, out))["mediaResolution"])
		})
	}
	for _, tc := range []struct{ model, params string }{
		{"gemini-2.5-flash", `"media_resolution":"low"`},
		{"gemini-3.1-pro", `"extra_body":{"generation_config":{"mediaResolution":"MEDIA_RESOLUTION_HIGH"}}`},
		{"gemini-4-argon", `"extra_body":{"generation_config":{"mediaResolution":"Media_Resolution_High"}}`},
		{"gemini-3-pro-image", `"media_resolution":"low"`},
	} {
		t.Run(tc.model+" ignores it", func(t *testing.T) {
			body := fmt.Sprintf(`{"messages":[{"role":"user","content":"Describe"}],%s}`, tc.params)
			out, err := OpenAIToVertex([]byte(body), false, false, tc.model, "application/json")
			require.NoError(t, err)
			assert.NotContains(t, generationConfigOf(t, decodeVertexRequest(t, out)), "mediaResolution")
			// An unknown value is not refused for a model the field was never documented for.
			bad := `{"messages":[{"role":"user","content":"Describe"}],"media_resolution":"bogus"}`
			_, err = OpenAIToVertex([]byte(bad), false, false, tc.model, "application/json")
			require.NoError(t, err)
		})
	}
	err := nano3ChatErr(t, `"media_resolution":"MEDIA_RESOLUTION_ULTRA_HIGH"`, false)
	testhelpers.RequireValidationError(t, err, "media_resolution", "invalid_value")
}

func TestGeminiPerImageResolutionByModel(t *testing.T) {
	for _, tc := range []struct {
		model, level string
		supported    bool
	}{
		{"google/gemini-2.5-flash", "high", false},
		{"gemini-2.0-flash", "unknown", false},
		{nanoBanana21, "high", false},
		{"google/gemini-3.1-pro-preview", "ultra_high", false},
		{"publishers/google/models/gemini-4-argon", "MEDIA_RESOLUTION_ULTRA_HIGH", false},
		{"gemini-3-pro-image", "high", false},
		{"gemini-3.1-flash-image", "high", false},
		{"gemini-3.1-flash-lite-image", "high", false},
		{nanoBanana3, "ultra_high", true},
	} {
		t.Run(tc.model, func(t *testing.T) {
			body := fmt.Sprintf(`{"media_resolution":"low","messages":[{"role":"user","content":[
				{"type":"image_url","image_url":{"url":%q,"media_resolution":%q}}]}]}`, testImageDataURL(0), tc.level)
			out, err := OpenAIToVertex([]byte(body), false, false, tc.model, "application/json")
			require.NoError(t, err)
			req := decodeVertexRequest(t, out)
			if tc.supported {
				assert.Equal(t, "MEDIA_RESOLUTION_LOW", generationConfigOf(t, req)["mediaResolution"])
			} else {
				assert.NotContains(t, generationConfigOf(t, req), "mediaResolution")
			}
			part := contentParts(t, req)[0].(map[string]any)
			require.Contains(t, part, "inlineData")
			if tc.supported {
				assert.Equal(t, "MEDIA_RESOLUTION_ULTRA_HIGH", mapAt(t, part, "mediaResolution")["level"])
			} else {
				assert.NotContains(t, part, "mediaResolution")
			}
		})
	}
}

func TestNanoBanana3MediaResolution(t *testing.T) {
	t.Run("request-level", func(t *testing.T) {
		req := nano3Chat(t, `"media_resolution":"low"`)
		assert.Equal(t, "MEDIA_RESOLUTION_LOW", generationConfigOf(t, req)["mediaResolution"])
	})
	t.Run("unknown value is 400", func(t *testing.T) {
		err := nano3ChatErr(t, `"media_resolution":"ultra"`, false)
		testhelpers.RequireValidationError(t, err, "media_resolution", "invalid_value")
	})
	t.Run("per-image, including ultra_high", func(t *testing.T) {
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":[
			{"type":"text","text":"Describe"},
			{"type":"image_url","image_url":{"url":%q,"media_resolution":"ultra_high"}}
		]}]}`, nanoBanana3, testImageDataURL(0))
		out, err := OpenAIToVertex([]byte(body), false, false, nanoBanana3, "application/json")
		require.NoError(t, err)
		parts := contentParts(t, decodeVertexRequest(t, out))
		var imagePart map[string]interface{}
		for _, p := range parts {
			if m, ok := p.(map[string]interface{}); ok {
				if _, ok := m["inlineData"]; ok {
					imagePart = m
				}
			}
		}
		require.NotNil(t, imagePart)
		assert.Equal(t, "MEDIA_RESOLUTION_ULTRA_HIGH", mapAt(t, imagePart, "mediaResolution")["level"])
	})
}

// --- A4-A7 helpers ---

func nano3EditBody(t *testing.T, withMask bool) []byte {
	t.Helper()
	if withMask {
		return nano3EditBodyWithMask(t, testAlphaMaskPNG(t))
	}
	body, err := json.Marshal(map[string]interface{}{
		"model":  nanoBanana3,
		"image":  "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("image-00")),
		"prompt": "Combine these",
	})
	require.NoError(t, err)
	return body
}

func nano3EditBodyWithMask(t *testing.T, mask []byte) []byte {
	t.Helper()
	return nano3EditBodyWithRawMask(t, "image/png", mask)
}

func nano3EditBodyWithRawMask(t *testing.T, maskMIME string, mask []byte) []byte {
	t.Helper()
	body, err := json.Marshal(map[string]interface{}{
		"model":  nanoBanana3,
		"image":  "data:image/png;base64," + base64.StdEncoding.EncodeToString([]byte("image-00")),
		"mask":   "data:" + maskMIME + ";base64," + base64.StdEncoding.EncodeToString(mask),
		"prompt": "Combine these",
	})
	require.NoError(t, err)
	return body
}

// testAlphaMaskPNG builds a 2x1 PNG: (0,0) fully transparent, (1,0) fully opaque.
func testAlphaMaskPNG(t *testing.T) []byte {
	t.Helper()
	img := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	img.Set(0, 0, color.NRGBA{R: 255, G: 255, B: 255, A: 0})
	img.Set(1, 0, color.NRGBA{R: 255, G: 255, B: 255, A: 255})
	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

func contentParts(t *testing.T, req map[string]interface{}) []interface{} {
	t.Helper()
	contents, ok := req["contents"].([]interface{})
	require.True(t, ok)
	require.NotEmpty(t, contents)
	parts, ok := contents[0].(map[string]interface{})["parts"].([]interface{})
	require.True(t, ok)
	return parts
}

func findMaskPart(t *testing.T, parts []interface{}) map[string]interface{} {
	t.Helper()
	for _, p := range parts {
		m := p.(map[string]interface{})
		if meta, ok := m["imageMetadata"].(map[string]interface{}); ok && meta["referenceType"] == "MASK" {
			return mapAt(t, m, "inlineData")
		}
	}
	t.Fatal("no mask part found")
	return nil
}

func TestNanoBanana3EditOptions(t *testing.T) {
	const imageURL = "data:image/png;base64,aW1n"
	for _, test := range []struct {
		name, body, contentType string
		upscale                 bool
	}{
		{"plain JSON", `{"image":"` + imageURL + `","prompt":"paint it","media_resolution":"high"}`, "application/json", false},
		{"upscale JSON", `{"image":"` + imageURL + `","image_config":{"task":"upscale","image_size":"4K"},"media_resolution":"high"}`, "application/json", true},
		{"plain multipart", "", "", false},
		{"upscale multipart", "", "", true},
	} {
		t.Run(test.name, func(t *testing.T) {
			body, ct := []byte(test.body), test.contentType
			if ct == "" {
				fields := map[string]string{"model": nanoBanana3, "media_resolution": "high"}
				if test.upscale {
					fields["task"] = "upscale"
					fields["size"] = "4096x4096"
					fields["prompt"] = ""
				}
				body, ct = nanoMultipartEdit(t, fields, 1, false)
			}
			out, err := OpenAIToVertex(body, false, true, nanoBanana3, ct)
			require.NoError(t, err)
			req := decodeVertexRequest(t, out)
			parts := contentParts(t, req)
			cfg := generationConfigOf(t, req)
			assert.Equal(t, "MEDIA_RESOLUTION_HIGH", cfg["mediaResolution"])
			assert.NotContains(t, string(out), "imageMetadata")
			if test.upscale {
				require.Len(t, parts, 1)
				assert.Contains(t, parts[0], "inlineData")
				assert.Equal(t, map[string]any{"task": "UPSCALE", "imageSize": "4K"}, cfg["imageConfig"])
			} else {
				require.Len(t, parts, 2)
				assert.Contains(t, parts[0], "text")
			}
		})
	}
}

func TestNanoBanana3MaskValidation(t *testing.T) {
	const edit = `{"image":"data:image/png;base64,aW1n","prompt":"edit","mask":"gs://bucket/overlay.`
	for _, tail := range []string{`jpg"}`, `png","task":"upscale"}`, `png","image_size":"8K"}`} {
		_, err := OpenAIToVertex([]byte(edit+tail), false, true, nanoBanana3, "application/json")
		testhelpers.RequireValidationError(t, err, "mask", "invalid_mask")
	}
	var buf bytes.Buffer
	form := multipart.NewWriter(&buf)
	require.NoError(t, form.WriteField("model", nanoBanana3))
	require.NoError(t, form.WriteField("prompt", "edit"))
	for _, field := range []string{"image", "mask", "mask"} {
		file, err := form.CreateFormFile(field, "test.png")
		require.NoError(t, err)
		_, err = file.Write(testAlphaMaskPNG(t))
		require.NoError(t, err)
	}
	require.NoError(t, form.Close())
	_, err := OpenAIToVertex(buf.Bytes(), false, true, nanoBanana3, form.FormDataContentType())
	testhelpers.RequireValidationError(t, err, "mask", "invalid_mask")
}

func TestNanoBanana3ImagesCompression(t *testing.T) {
	for _, edit := range []bool{false, true} {
		for _, quality := range []int{0, 80, 100} {
			body := fmt.Sprintf(`{"image":"data:image/png;base64,aW1n","prompt":"draw","output_format":"jpeg","output_compression":%d}`, quality)
			out, err := OpenAIToVertexForCredential([]byte(body), !edit, edit, nanoBanana3, "application/json", true)
			require.NoError(t, err)
			cfg := generationConfigOf(t, decodeVertexRequest(t, out))
			options := mapAt(t, mapAt(t, cfg, "imageConfig"), "imageOutputOptions")
			assert.Equal(t, float64(quality), options["compressionQuality"])
		}
	}
	err := nano3ChatErr(t, `"image_config":{"output_format":"jpeg","output_compression":-0.8}`, true)
	testhelpers.RequireValidationError(t, err, "output_compression", "invalid_type")
}

func TestNanoBanana3ImageOverrides(t *testing.T) {
	body := `{"prompt":"cat","size":"1024x1024","image_size":"1536x1024","media_resolution":"high"}`
	out, err := OpenAIToVertex([]byte(body), true, false, nanoBanana3, "application/json")
	require.NoError(t, err)
	cfg := generationConfigOf(t, decodeVertexRequest(t, out))
	assert.Equal(t, "MEDIA_RESOLUTION_HIGH", cfg["mediaResolution"])
	assert.Equal(t, map[string]any{"imageSize": "1536x1024"}, cfg["imageConfig"])

	body = `{"prompt":"edit","image":{"url":"data:image/png;base64,aW1n","media_resolution":"ultra_high"}}`
	out, err = OpenAIToVertex([]byte(body), false, true, nanoBanana3, "application/json")
	require.NoError(t, err)
	assert.Contains(t, string(out), `"level":"MEDIA_RESOLUTION_ULTRA_HIGH"`)
}

func TestNanoBanana3ChatFieldsAreModelSpecific(t *testing.T) {
	err := nano3ChatErr(t, `"extra_body":{"generation_config":{"response_modalities":["text"]}}`, false)
	testhelpers.RequireValidationError(t, err, "modalities", "unsupported_value")

	for _, model := range []string{nanoBanana21, "gemini-2.5-flash"} {
		out, err := OpenAIToVertex([]byte(`{"messages":[{"role":"user","content":"Hi"}],"background":false,"task":{"x":1},"output_compression":0.5}`), false, false, model, "application/json")
		require.NoError(t, err)
		assert.NotContains(t, string(out), "background")
		assert.NotContains(t, string(out), "imageOutputOptions")
	}
}
