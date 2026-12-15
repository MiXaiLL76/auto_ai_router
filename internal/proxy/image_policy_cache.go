package proxy

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"net/http"
	"strings"
	"time"

	goccyjson "github.com/goccy/go-json"
	"github.com/mixaill76/auto_ai_router/internal/imagepolicycache"
)

const imagePolicyCacheCommandTimeout = 100 * time.Millisecond

func (p *Proxy) captureImagePolicyCacheKey(r *http.Request, logCtx *RequestLogContext, modelID string, body []byte, sanitized sanitizedRequestBody) {
	if p.imagePolicyCache == nil || r.Method != http.MethodPost || logCtx.Token == "" || logCtx.IsProxyRequest || nativeWSRoutingFromContext(r.Context()) != nil {
		return
	}
	var image []byte
	if r.URL.Path == "/v1/images/edits" && sanitized.multipartImageCount > 0 {
		if sanitized.multipartImageCount == 1 {
			image = sanitized.multipartImage
		}
	} else if parts := requestImageParts(r.URL.Path, body); len(parts) == 1 {
		image = inlineImageBytes(r.URL.Path, parts[0])
	}
	if len(image) == 0 {
		return
	}
	apiKeyHash := sha256.Sum256([]byte(logCtx.Token))
	key := imagepolicycache.NewImageKey(hex.EncodeToString(apiKeyHash[:]), modelID, image)
	logCtx.imagePolicyCacheKey = &key
}

func (p *Proxy) rejectCachedImagePolicyRequest(w http.ResponseWriter, r *http.Request, logCtx *RequestLogContext, modelID string) bool {
	if logCtx.imagePolicyCacheKey == nil || !p.isConfiguredModel(modelID) {
		return false
	}
	ctx, cancel := context.WithTimeout(r.Context(), imagePolicyCacheCommandTimeout)
	defer cancel()
	found, err := p.imagePolicyCache.Contains(ctx, *logCtx.imagePolicyCacheKey)
	if err != nil {
		p.metrics.RecordImagePolicyCacheLookup("error")
		return false
	}
	if !found {
		p.metrics.RecordImagePolicyCacheLookup("miss")
		return false
	}
	p.metrics.RecordImagePolicyCacheLookup("hit")

	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusBadRequest
	logCtx.ErrorMsg = "The prompt was blocked by the provider's content policy"
	logCtx.ErrorOrigin = ErrorOriginImagePolicyCache
	p.metrics.RecordRequest("", r.URL.Path, modelID, http.StatusBadRequest, time.Since(logCtx.StartTime))
	code := "content_policy_violation"
	WriteJSONError(w, logCtx.HTTPStatus, logCtx.ErrorMsg, errorTypeForStatus(logCtx.HTTPStatus), nil, &code)
	return true
}

// rememberImagePolicyRefusal takes the classified client body before it is sent or compressed.
func (p *Proxy) rememberImagePolicyRefusal(logCtx *RequestLogContext, statusCode int, clientBody []byte) {
	if statusCode != http.StatusBadRequest || logCtx == nil || logCtx.imagePolicyCacheKey == nil {
		return
	}
	var response APIErrorResponse
	if goccyjson.Unmarshal(clientBody, &response) != nil || response.Error.Code == nil || *response.Error.Code != "content_policy_violation" {
		return
	}
	ctx, cancel := context.WithTimeout(logCtx.Context(), imagePolicyCacheCommandTimeout)
	defer cancel()
	if err := p.imagePolicyCache.Remember(ctx, *logCtx.imagePolicyCacheKey); err != nil {
		p.metrics.RecordRedisConnectionError("image_policy_cache_store")
	}
}

func requestHasImageInput(endpoint string, body []byte, multipartImage bool) bool {
	return (endpoint == "/v1/images/edits" && multipartImage) || len(requestImageParts(endpoint, body)) > 0
}

func requestImageParts(endpoint string, body []byte) []goccyjson.RawMessage {
	var inputField, imageType string
	switch endpoint {
	case "/v1/chat/completions":
		inputField, imageType = "messages", "image_url"
	case "/v1/responses":
		inputField, imageType = "input", "input_image"
	case "/v1/messages":
		inputField, imageType = "messages", "image"
	case "/v1/images/edits":
		var images struct {
			Image  goccyjson.RawMessage `json:"image"`
			Images goccyjson.RawMessage `json:"images"`
		}
		if goccyjson.Unmarshal(body, &images) != nil {
			return nil
		}
		var parts []goccyjson.RawMessage
		for _, raw := range []goccyjson.RawMessage{images.Image, images.Images} {
			raw = bytes.TrimSpace(raw)
			if len(raw) == 0 {
				continue
			}
			if raw[0] == '[' {
				var entries []goccyjson.RawMessage
				if goccyjson.Unmarshal(raw, &entries) != nil {
					return nil
				}
				parts = append(parts, entries...)
			} else if jsonImageEntryCount(raw) > 0 {
				parts = append(parts, raw)
			}
		}
		return parts
	default:
		return nil
	}
	// Avoid decoding text-only requests. Escaped JSON names still need inspection.
	if !bytes.Contains(body, []byte(`"`+imageType+`"`)) && !bytes.Contains(body, []byte(`\u`)) {
		return nil
	}
	var fields map[string]goccyjson.RawMessage
	if goccyjson.Unmarshal(body, &fields) != nil {
		return nil
	}
	// Visit items, their content, and nested tool-result content. The image data itself stays opaque.
	return collectImageContent(nil, fields[inputField], imageType, 2)
}

func collectImageContent(parts []goccyjson.RawMessage, raw goccyjson.RawMessage, imageType string, remainingDepth int) []goccyjson.RawMessage {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '[' {
		return parts
	}
	var items []goccyjson.RawMessage
	if goccyjson.Unmarshal(raw, &items) != nil {
		return parts
	}
	for _, rawItem := range items {
		var item struct {
			Type    string               `json:"type"`
			Content goccyjson.RawMessage `json:"content"`
			Output  goccyjson.RawMessage `json:"output"`
		}
		if goccyjson.Unmarshal(rawItem, &item) != nil {
			continue
		}
		if item.Type == imageType {
			parts = append(parts, rawItem)
		} else if remainingDepth > 0 {
			parts = collectImageContent(parts, item.Content, imageType, remainingDepth-1)
			parts = collectImageContent(parts, item.Output, imageType, remainingDepth-1)
		}
	}
	return parts
}

func inlineImageBytes(endpoint string, raw goccyjson.RawMessage) []byte {
	var value string
	if endpoint == "/v1/images/edits" {
		if goccyjson.Unmarshal(raw, &value) != nil {
			var source struct {
				URL      string `json:"url"`
				ImageURL string `json:"image_url"`
				FileID   string `json:"file_id"`
			}
			if goccyjson.Unmarshal(raw, &source) != nil || source.FileID != "" {
				return nil
			}
			value = source.ImageURL
			if value == "" {
				value = source.URL
			}
		}
	} else {
		var part map[string]any
		if goccyjson.Unmarshal(raw, &part) != nil {
			return nil
		}
		if fileID, _ := part["file_id"].(string); fileID != "" {
			return nil
		}
		format := visionFormatChat
		switch endpoint {
		case "/v1/messages":
			format = visionFormatMessages
		case "/v1/responses":
			format = visionFormatResponses
		}
		value, _ = visionImageURL(part, format)
	}

	metadata, encoded, ok := strings.Cut(strings.TrimSpace(value), ",")
	metadata = strings.ToLower(metadata)
	if !ok || !strings.HasPrefix(metadata, "data:image/") || !strings.HasSuffix(metadata, ";base64") {
		return nil
	}
	encoding := base64.StdEncoding
	if !strings.Contains(encoded, "=") {
		encoding = base64.RawStdEncoding
	}
	image, err := encoding.DecodeString(encoded)
	if err != nil {
		return nil
	}
	return image
}
