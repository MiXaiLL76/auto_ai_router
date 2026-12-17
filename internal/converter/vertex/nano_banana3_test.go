package vertex

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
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
	tests := []string{"1536x1024", "1000x700"}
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
		{name: "too small an area", params: `"image_config":{"image_size":"100x100"}`},
		{name: "too extreme a ratio", params: `"image_config":{"image_size":"4096x512"}`},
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
	req := nano3Chat(t, `"task":"upscale"`)
	imageConfig := mapAt(t, generationConfigOf(t, req), "imageConfig")
	assert.Equal(t, "UPSCALE", imageConfig["task"])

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
	assert.Equal(t, "image/png", resp.OutputFormat)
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
