package vertex

import (
	"encoding/base64"
	"fmt"
	"math"
	"mime"
	"net/url"
	"path"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"google.golang.org/genai"
)

// maxBase64Size caps the base64-encoded (not decoded) payload of an inline
// data: URL. Above this, the request is rejected with 413 instead of either
// silently dropping the media or (the previous behaviour) falling through to
// parseURLToPart, which would treat the same giant base64 string as if it
// were a plain http(s) URL and forward a malformed request to Vertex.
//
// A var, not a const: tests shrink it (see withMaxBase64Size in
// utils_test.go) so boundary cases don't have to allocate and base64-decode
// real ~100MB/~75MB strings just to exercise the ">" comparison.
var maxBase64Size = 100 * 1024 * 1024 // 100MB encoded

// ClampInt32 narrows a caller-supplied integer to int32, saturating instead of
// wrapping on out-of-range values. The genai SDK takes int32 for token counts,
// candidate counts and similar fields; a client sending an absurd value should
// be capped, never silently turned negative.
func ClampInt32[T int | int64](v T) int32 {
	if v > T(math.MaxInt32) {
		return math.MaxInt32
	}
	if v < T(math.MinInt32) {
		return math.MinInt32
	}
	return int32(v)
}

// parseDataURLToPart converts a data URL string to a genai.Part with inline data
// Handles formats like: data:image/jpeg;base64,/9j/4AAQ...
// Returns (nil, nil) if dataURL is not a data: URL at all — callers fall back
// to treating it as a regular URL. Returns a non-nil error only when the
// string IS a data URL but is otherwise unusable (oversized payload).
func parseDataURLToPart(dataURL string) (*genai.Part, error) {
	if !strings.HasPrefix(dataURL, "data:") {
		return nil, nil
	}

	// Split: data:image/jpeg;base64,<data>
	parts := strings.SplitN(dataURL, ",", 2) // SplitN to handle base64 with commas
	if len(parts) != 2 {
		return nil, nil
	}

	header := parts[0]  // data:image/jpeg;base64
	b64Data := parts[1] // base64 data

	// Extract mime type from header
	mimeType := extractMimeType(header)
	if mimeType == "" {
		return nil, nil
	}

	// check base64 payload size before decoding
	if len(b64Data) > maxBase64Size {
		return nil, converterutil.NewRequestEntityTooLargeError("", fmt.Sprintf("inline data URL payload exceeds %dMB limit", maxBase64Size/(1024*1024)))
	}

	// Decode base64 data to binary
	decodedData, err := base64.StdEncoding.DecodeString(b64Data)
	if err != nil {
		return nil, nil
	}

	// An empty payload decodes cleanly — base64 of "" is "" and DecodeString
	// returns (empty, nil) — but an InlineData blob carrying no bytes is rejected
	// by Gemini with 400 INVALID_ARGUMENT ("contents[N].parts[0].data: required
	// oneof field 'data' must have one initialized field"). Skip the part, the
	// same way undecodable data is skipped just above.
	if len(decodedData) == 0 {
		return nil, nil
	}

	return &genai.Part{
		InlineData: &genai.Blob{
			MIMEType: mimeType,
			Data:     decodedData,
		},
	}, nil
}

// videoURLPart handles a Chat video block before it can be counted as an image.
func videoURLPart(block map[string]interface{}) (*genai.Part, error) {
	const param = "video_url.url"
	video, _ := block["video_url"].(map[string]interface{})
	raw, _ := video["url"].(string)
	scheme, data, found := strings.Cut(raw, ":")
	if found && strings.EqualFold(scheme, "data") {
		return inlineDataURLPart(data, param, "video")
	}

	u, err := url.Parse(raw)
	if err != nil || u.Hostname() == "" || (u.Scheme != "https" && u.Scheme != "http" && u.Scheme != "gs") {
		return nil, converterutil.NewInvalidValueError(param)
	}

	// Inspect the decoded path only. Keep the original URL, including any signature.
	mimeType, err := hostedVideoMIME(u.Path, video["format"])
	if err != nil {
		return nil, err
	}
	if u.Scheme != "gs" && IsPrivateURL(raw) {
		return nil, converterutil.NewInvalidValueError(param)
	}
	return &genai.Part{FileData: &genai.FileData{MIMEType: mimeType, FileURI: raw}}, nil
}

func hostedVideoMIME(urlPath string, format any) (string, error) {
	ext := strings.ToLower(strings.TrimPrefix(path.Ext(urlPath), "."))
	inferred := mimeTypeFromName("file." + ext)
	if inferred != "" && !strings.HasPrefix(inferred, "video/") {
		return "", converterutil.NewInvalidValueError("video_url.url")
	}
	value, ok := format.(string)
	if format != nil && !ok {
		return "", converterutil.NewInvalidTypeError("video_url.format")
	}
	if value = strings.TrimSpace(value); value != "" {
		if mapped := mimeTypeMap[strings.ToLower(value)]; mapped != "" {
			value = mapped
		}
		mediaType, _, err := mime.ParseMediaType(value)
		if err != nil || !strings.HasPrefix(mediaType, "video/") || mediaType == "video/*" {
			return "", converterutil.NewInvalidValueError("video_url.format")
		}
		return mediaType, nil
	}
	if ext == "" {
		return "video/mp4", nil
	}
	if inferred == "" {
		return "", &converterutil.RequestValidationError{
			Param:   "video_url.url",
			Code:    "missing_video_mime_type",
			Message: converterutil.MissingVideoMIMEMessage,
		}
	}
	return inferred, nil
}

const invalidInlineData = "expected a base64 data URL with a MIME type"

// FileDataPart accepts any MIME type for a file_data attachment.
func FileDataPart(fileData, param string) (*genai.Part, error) {
	data, ok := strings.CutPrefix(fileData, "data:")
	if !ok {
		return nil, converterutil.NewRequestValidationError(param, invalidInlineData)
	}
	return inlineDataURLPart(data, param, "")
}

// inlineDataURLPart parses the portion after the data: scheme.
func inlineDataURLPart(data, param, requiredType string) (*genai.Part, error) {
	header, payload, found := strings.Cut(data, ",")
	if !found || !strings.HasSuffix(strings.ToLower(header), ";base64") {
		return nil, converterutil.NewRequestValidationError(param, invalidInlineData)
	}
	mimeType, _, _ := strings.Cut(header, ";")
	mediaType, _, err := mime.ParseMediaType(mimeType)
	topLevel, subtype, ok := strings.Cut(mediaType, "/")
	if err != nil || !ok {
		return nil, converterutil.NewRequestValidationError(param, invalidInlineData)
	}
	if requiredType != "" && (topLevel != requiredType || subtype == "*") {
		return nil, converterutil.NewRequestValidationError(param, "expected a "+requiredType+" MIME type")
	}
	return inlineBase64Part(payload, mimeType, param)
}

// extractMimeType extracts MIME type from data URL header
// Example: "data:image/jpeg;base64" -> "image/jpeg"
func extractMimeType(header string) string {
	// Find start of mime type (after "data:")
	start := strings.Index(header, "data:")
	if start < 0 {
		return ""
	}
	start += 5 // len("data:")

	// Find end of mime type (at ";" or end of string)
	end := strings.Index(header[start:], ";")
	if end > 0 {
		return header[start : start+end]
	}

	// No semicolon, take from start to end
	return header[start:]
}

// IsImageMIME reports whether mimeType is an image/* type, case-insensitively as
// MIME types compare ("Image/PNG" too).
func IsImageMIME(mimeType string) bool {
	const prefix = "image/"
	return len(mimeType) >= len(prefix) && strings.EqualFold(mimeType[:len(prefix)], prefix)
}

// mimeTypeMap maps file extensions to MIME types
var mimeTypeMap = map[string]string{
	"jpg":  "image/jpeg",
	"jpeg": "image/jpeg",
	"png":  "image/png",
	"gif":  "image/gif",
	"webp": "image/webp",
	"mp4":  "video/mp4",
	"mpeg": "video/mpeg",
	"mov":  "video/quicktime",
	"avi":  "video/x-msvideo",
	"mkv":  "video/x-matroska",
	"webm": "video/webm",
	"flv":  "video/x-flv",
	"pdf":  "application/pdf",
	"txt":  "text/plain",
}

// IsPrivateURL checks if a URL points to a private/internal network address.
// Exported so the Responses API converter package (vertexresponses) can apply
// the same SSRF guard to its own FileData URL fallback.
//
// The implementation lives in converterutil so that every place the router
// acts on a client-supplied URL — including the Anthropic image downloader,
// which fetches the URL itself rather than letting the provider do it —
// shares one vetted list of blocked ranges. The previous local copy checked
// only the first resolved address and omitted link-local IPv6 (fe80::/10)
// and the metadata.goog alias; the shared version checks every resolved
// address and covers those gaps.
//
// Note this check alone does not close the DNS-rebinding window (an
// attacker can answer with a public IP here and a private one at connect
// time). For URLs the router fetches itself, converterutil.GuardedDialContext
// re-checks the address at dial time; for URLs Vertex fetches server-side
// the provider's own protections apply.
func IsPrivateURL(rawURL string) bool {
	return converterutil.IsPrivateURL(rawURL)
}

// parseURLToPart converts a regular URL or file reference to a genai.Part.
// Supports https and gs:// URLs. Blocks file:// and private network URLs (SSRF protection).
//
// A URL the router refuses to forward (file://, a private or link-local
// address) is reported as an error rather than as a nil part. Dropping it
// silently meant the client got a normal 200 with the image missing and no
// hint why -- the same opaque failure the Anthropic path answers with a
// classified 4xx.
//
// A nil part with a nil error still means "nothing usable here" (an
// unsupported scheme, an unknown extension): there is no part to add, and
// the caller skips it.
func parseURLToPart(rawURL string, fileObj map[string]interface{}, param string) (*genai.Part, error) {
	if rawURL == "" {
		return nil, nil
	}

	// block file:// URLs completely (SSRF vector)
	if strings.HasPrefix(rawURL, "file://") {
		return nil, converterutil.NewImageError(converterutil.ImageErrorURLNotAllowed, param)
	}

	if !strings.HasPrefix(rawURL, "http://") && !strings.HasPrefix(rawURL, "https://") &&
		!strings.HasPrefix(rawURL, "gs://") {
		return nil, nil
	}

	//  block private/internal network URLs
	if (strings.HasPrefix(rawURL, "http://") || strings.HasPrefix(rawURL, "https://")) && IsPrivateURL(rawURL) {
		return nil, converterutil.NewImageError(converterutil.ImageErrorURLNotAllowed, param)
	}

	// Determine MIME type from explicit format field or URL extension
	mimeType := ""
	if format, ok := fileObj["format"].(string); ok && format != "" {
		mimeType = format
	} else {
		mimeType = getMimeTypeFromURL(rawURL)
	}

	// Nothing usable to declare. Unlike the multipart path (detectImageMIMEType),
	// the bytes are not in hand here — Gemini fetches the URI itself — so the type
	// cannot be sniffed. Sending "application/octet-stream" as a placeholder, as
	// this did before, is a guaranteed 400 INVALID_ARGUMENT ("Unsupported MIME
	// type: application/octet-stream"), and since 400 is retryable that one part
	// took the whole request down across every credential in the rotation. Skip it
	// instead, as with the other unusable URLs above.
	if mimeType == "" || strings.EqualFold(mimeType, "application/octet-stream") {
		return nil, nil
	}

	return &genai.Part{
		FileData: &genai.FileData{
			MIMEType: mimeType,
			FileURI:  rawURL,
		},
	}, nil
}

// getMimeTypeFromURL determines MIME type from URL extension
func getMimeTypeFromURL(url string) string {
	// Extract extension from URL (before query parameters)
	urlPath := url
	if idx := strings.Index(urlPath, "?"); idx > 0 {
		urlPath = urlPath[:idx]
	}

	// Get extension
	ext := ""
	if idx := strings.LastIndex(urlPath, "."); idx > 0 {
		ext = strings.ToLower(urlPath[idx+1:])
	}

	if mimeType, ok := mimeTypeMap[ext]; ok {
		return mimeType
	}

	return ""
}

// getAudioMimeType maps audio format to MIME type
func getAudioMimeType(format string) string {
	formatLower := strings.ToLower(format)
	mimeTypes := map[string]string{
		"wav":  "audio/wav",
		"mp3":  "audio/mpeg",
		"ogg":  "audio/ogg",
		"opus": "audio/opus",
		"aac":  "audio/aac",
		"flac": "audio/flac",
		"m4a":  "audio/mp4",
		"weba": "audio/webm",
	}

	if mimeType, ok := mimeTypes[formatLower]; ok {
		return mimeType
	}

	// Default to wav if format is not recognized
	return "audio/wav"
}
