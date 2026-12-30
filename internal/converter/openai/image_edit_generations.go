package openai

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"strconv"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// ImageEditToGeneration rewrites an /images/edits request, multipart or JSON, as
// the JSON /images/generations request of a provider that edits the images it is
// given in the "image" field: one as a string, several as an array. Every other field
// is passed on under its own name.
func ImageEditToGeneration(body []byte, contentType, modelID string) ([]byte, error) {
	// Such an edit is routed elsewhere before a credential is picked. This covers a
	// credential whose setting changed while the request was being retried.
	if param, problem := ImageEditNeedsNativeEndpoint(body, contentType); problem != "" {
		return nil, converterutil.NewRequestValidationError(param, "model does not support an image edit with "+problem)
	}
	boundary, isMultipart := multipartBoundary(contentType)
	if !isMultipart {
		return jsonImageEditToGeneration(body, modelID)
	}

	fields := make(map[string]any)
	var images []string
	err := rangeFormParts(body, boundary, func(part *multipart.Part, data []byte) {
		name := part.FormName()
		if isImageSourceField(name) {
			images = append(images, uploadedImage(part, data))
			return
		}
		if name != "mask" { // It is empty here.
			fields[name] = formFieldValue(name, string(data))
		}
	})
	if err != nil {
		return nil, &converterutil.RequestValidationError{Param: "image", Message: "Invalid multipart form data", Code: "invalid_multipart", Cause: err}
	}
	fields["image"] = images
	if len(images) == 1 {
		fields["image"] = images[0]
	}
	if modelID != "" {
		fields["model"] = modelID
	}
	return json.Marshal(fields)
}

func jsonImageEditToGeneration(body []byte, modelID string) ([]byte, error) {
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return nil, &converterutil.RequestValidationError{Message: "Invalid JSON", Code: "invalid_json"}
	}
	images := jsonEditImages(top)
	value := make([]byte, 0, len(body))
	for _, raw := range images {
		source, _ := editImageSource(raw)
		value = append(append(value, ','), source...)
	}
	if len(images) == 1 {
		value = value[1:]
	} else {
		value[0] = '['
		value = append(value, ']')
	}
	edits := []jsonscan.Edit{{Name: "image", Raw: value}, {Name: "images"}, {Name: "mask"}}
	if modelID != "" {
		model, err := json.Marshal(modelID)
		if err != nil {
			return nil, err
		}
		edits = append(edits, jsonscan.Edit{Name: "model", Raw: model})
	}
	return top.Rewrite(edits...), nil
}

// ImageEditNeedsNativeEndpoint reports why ImageEditToGeneration cannot rewrite an
// /images/edits request: the parameter and what is wrong with it, or two empty strings.
// These are a mask, an image given by file_id, a stream, whose events differ between
// the two endpoints, a file in any other form field, a field with brackets, which JSON
// has no name for, a repeated one, which it has no place for, and a missing or empty
// source image, without which the provider would draw and charge for a new picture.
// Source images in a form must be files, as they are counted for billing only then;
// links are taken from JSON.
func ImageEditNeedsNativeEndpoint(body []byte, contentType string) (param, problem string) {
	images := 0
	if boundary, ok := multipartBoundary(contentType); ok {
		seen := make(map[string]bool)
		reader := multipart.NewReader(bytes.NewReader(body), boundary)
		for {
			part, err := reader.NextPart()
			if err != nil {
				break
			}
			name := part.FormName()
			shown := fmt.Sprintf("%.64s", name) // In the error and the log.
			if isImageSourceField(name) {
				if part.FileName() == "" {
					return "image", "an image link in a form"
				}
				if n, _ := io.CopyN(io.Discard, part, 1); n == 0 {
					return "image", "an empty image"
				}
				images++
				continue
			}
			if name == "" {
				return "", "an unnamed field"
			}
			if part.FileName() != "" || strings.Contains(name, "[") {
				return shown, shown
			}
			if seen[name] {
				return shown, "repeated " + shown
			}
			seen[name] = true
			if name != "mask" && name != "stream" {
				continue
			}
			value, _ := io.ReadAll(part)
			streaming, _ := strconv.ParseBool(strings.TrimSpace(string(value)))
			if name == "mask" && len(value) > 0 || name == "stream" && streaming {
				return shown, shown
			}
		}
	} else {
		top, ok := jsonscan.ScanTop(body)
		if !ok {
			return "", ""
		}
		if mask, ok := top.Raw("mask"); ok && string(mask) != "null" && string(mask) != `""` {
			return "mask", "mask"
		}
		if stream, ok := top.Raw("stream"); ok && string(stream) == "true" {
			return "stream", "stream"
		}
		for _, raw := range jsonEditImages(top) {
			source, fileID := editImageSource(raw)
			if fileID {
				return "image", "file_id"
			}
			if source == nil || isBlankImage(source) {
				return "image", "an empty image"
			}
			images++
		}
	}
	if images == 0 {
		return "image", "no source image"
	}
	return "", ""
}

func multipartBoundary(contentType string) (string, bool) {
	mediaType, params, err := mime.ParseMediaType(contentType)
	return params["boundary"], err == nil && mediaType == "multipart/form-data"
}

func rangeFormParts(body []byte, boundary string, fn func(part *multipart.Part, data []byte)) error {
	reader := multipart.NewReader(bytes.NewReader(body), boundary)
	for {
		part, err := reader.NextPart()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		data, err := io.ReadAll(part)
		if err != nil {
			return err
		}
		fn(part, data)
	}
}

func isImageSourceField(name string) bool {
	name = strings.TrimSuffix(name, "[]")
	return name == "image" || name == "images"
}

// uploadedImage returns an uploaded file as a data URL.
func uploadedImage(part *multipart.Part, data []byte) string {
	mediaType, known := detectImageMIME(data)
	if !known {
		mediaType = http.DetectContentType(data)
		if bytes.HasPrefix(data, []byte("II*\x00")) || bytes.HasPrefix(data, []byte("MM\x00*")) {
			mediaType = "image/tiff" // Not known to DetectContentType.
		}
		declared, _, err := mime.ParseMediaType(part.Header.Get("Content-Type"))
		if err == nil && strings.HasPrefix(declared, "image/") && !strings.HasPrefix(mediaType, "image/") {
			mediaType = declared
		}
	}
	// One allocation: the files can be tens of megabytes.
	prefix := "data:" + mediaType + ";base64,"
	var url strings.Builder
	url.Grow(len(prefix) + base64.StdEncoding.EncodedLen(len(data)))
	url.WriteString(prefix)
	encoder := base64.NewEncoder(base64.StdEncoding, &url)
	_, _ = encoder.Write(data)
	_ = encoder.Close()
	return url.String()
}

// formFieldValue restores the JSON type of a form field, which carries every value
// as text: a number, a boolean, an object or an array is passed on as such, except
// in the fields that are free text.
func formFieldValue(name, value string) any {
	switch name {
	case "prompt", "negative_prompt", "user", "safety_identifier", "size":
		return value
	}
	trimmed := strings.TrimSpace(value)
	switch strings.ToLower(trimmed) { // Python writes True; pricing reads any case.
	case "true":
		return true
	case "false":
		return false
	}
	if trimmed != "" && trimmed != "null" && trimmed[0] != '"' && json.Valid([]byte(trimmed)) {
		return json.RawMessage(trimmed)
	}
	return value
}

// jsonEditImages lists the entries of "image" and "images", each a single value or an array.
func jsonEditImages(top *jsonscan.Top) [][]byte {
	var entries [][]byte
	for _, name := range []string{"image", "images"} {
		raw, ok := top.Raw(name)
		if !ok || string(raw) == "null" {
			continue
		}
		if items, ok := jsonscan.ScanArray(raw); ok {
			entries = append(entries, items...)
			continue
		}
		entries = append(entries, raw)
	}
	return entries
}

// editImageSource returns one source image of a JSON edit as a JSON string: a link or
// data URL given as a string, as {"image_url": ...} or as {"url": ...}. The value is
// not decoded, as an inline image can be tens of megabytes.
func editImageSource(raw []byte) (source []byte, fileID bool) {
	if isJSONText(raw) {
		return raw, false
	}
	object, _ := jsonscan.ScanTop(raw)
	for _, name := range []string{"image_url", "url"} {
		if value, _ := object.Raw(name); isJSONText(value) {
			return value, false
		}
	}
	id, _ := object.Raw("file_id")
	return nil, isJSONText(id)
}

// isJSONText reports whether raw is a non-empty JSON string.
func isJSONText(raw []byte) bool {
	return len(raw) > 2 && raw[0] == '"'
}

// isBlankImage reports whether source, a JSON string, is blank or a data URL without data.
func isBlankImage(source []byte) bool {
	if len(source) > 64<<10 { // Not worth decoding: it is an image.
		return false
	}
	text, _ := jsonscan.String(source)
	text = strings.TrimSpace(text)
	return text == "" || strings.HasPrefix(text, "data:") && strings.HasSuffix(text, ",")
}
