package proxy

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"net/http"
	"net/url"
	"strings"
	"time"

	goccyjson "github.com/goccy/go-json"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/imagepolicycache"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

const imagePolicyCacheCommandTimeout = 100 * time.Millisecond

type imagePolicyCacheStore interface {
	Contains(context.Context, imagepolicycache.RequestKey) (bool, error)
	Remember(context.Context, imagepolicycache.RequestKey) error
}

func (p *Proxy) captureImagePolicyCacheKey(r *http.Request, logCtx *RequestLogContext, modelID string, body []byte, sanitized sanitizedRequestBody) {
	if p.imagePolicyCache == nil || r.Method != http.MethodPost || logCtx.Token == "" || logCtx.IsProxyRequest || nativeWSRoutingFromContext(r.Context()) != nil {
		return
	}
	endpoint := r.URL.Path
	var imageBytes []byte
	var reference, referenceKind string
	if endpoint == "/v1/images/edits" && sanitized.multipartImageCount > 0 {
		if sanitized.multipartImageCount != 1 {
			return
		}
		imageBytes = sanitized.multipartImage
	} else if parts := requestImageParts(endpoint, body); len(parts) == 1 {
		imageURL, fileID := imagePolicySource(endpoint, parts[0])
		switch {
		case fileID != "" && imageURL == "" && strings.TrimSpace(fileID) == fileID:
			reference, referenceKind = fileID, "file-id"
		case fileID != "":
			return
		case isHTTPImageURL(imageURL):
			reference, referenceKind = imageURL, "url"
		default:
			imageBytes = inlineImageBytes(imageURL)
		}
	}
	if len(imageBytes) == 0 && reference == "" {
		return
	}
	tokenHash := sha256.Sum256([]byte(logCtx.Token))
	apiKeyHash := hex.EncodeToString(tokenHash[:])
	var key imagepolicycache.RequestKey
	if reference != "" {
		key = imagepolicycache.NewImageReferenceKey(apiKeyHash, modelID, endpoint, referenceKind, reference)
	} else {
		key = imagepolicycache.NewImageKey(apiKeyHash, modelID, imageBytes)
	}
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
	// The refusal predates credential selection; the synthetic credential lets
	// the failure audit row and scoped raw-body capture publish as usual.
	logCtx.Credential = &config.CredentialConfig{
		Name: "system",
		Type: config.ProviderTypeProxy,
	}
	if err := p.logSpendToLiteLLMDB(logCtx); err != nil {
		p.logger.WarnContext(logCtx.Context(), "Failed to queue error log for cached image policy refusal",
			"error", err,
			"request_id", logCtx.RequestID,
		)
	}
	logCtx.Logged = true
	code := "content_policy_violation"
	WriteJSONError(w, logCtx.HTTPStatus, logCtx.ErrorMsg, errorTypeForStatus(logCtx.HTTPStatus), nil, &code)
	return true
}

func (p *Proxy) rememberImagePolicyRefusal(logCtx *RequestLogContext, statusCode int, upstreamBody []byte) {
	if statusCode != http.StatusBadRequest || logCtx == nil || logCtx.imagePolicyCacheKey == nil {
		return
	}
	// Claude may have declined the text, which the cache key does not hold.
	if logCtx.refusedBeforeOutput {
		return
	}
	if !upstreamerror.IsContentPolicyBadRequest(upstreamBody) || refusesInputText(upstreamBody) {
		return
	}
	ctx, cancel := context.WithTimeout(logCtx.Context(), imagePolicyCacheCommandTimeout)
	defer cancel()
	if err := p.imagePolicyCache.Remember(ctx, *logCtx.imagePolicyCacheKey); err != nil {
		p.metrics.RecordRedisConnectionError("image_policy_cache_store")
	}
}

// refusesInputText reports whether Alibaba names the text as what it refused.
// The same image may pass with another text.
func refusesInputText(body []byte) bool {
	return bytes.Contains(body, []byte("rejected text (input)")) ||
		bytes.Contains(body, []byte("Input text data may contain inappropriate content"))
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
	// Avoid decoding text-only requests. Escaped JSON names still need
	// inspection, but a literal search for a backslash-u escape marker used
	// to stand in for that: it fires on any escaped non-ASCII text (Cyrillic,
	// CJK, emoji -- whatever a client's JSON encoder escaped, e.g. Python's
	// json.dumps with its default ensure_ascii=True), not just on an escaped
	// imageType. HasEscapedASCII only reports an escape of a printable ASCII
	// letter or digit, the only kind imageType's own name could be spelled with.
	if !bytes.Contains(body, []byte(`"`+imageType+`"`)) && !jsonscan.HasEscapedASCII(body) {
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

func imagePolicySource(endpoint string, raw goccyjson.RawMessage) (imageURL, fileID string) {
	if endpoint == "/v1/images/edits" {
		if goccyjson.Unmarshal(raw, &imageURL) == nil {
			return imageURL, ""
		}
		var source struct {
			URL      string `json:"url"`
			ImageURL string `json:"image_url"`
			FileID   string `json:"file_id"`
		}
		if goccyjson.Unmarshal(raw, &source) != nil {
			return "", ""
		}
		if source.ImageURL != "" {
			return source.ImageURL, source.FileID
		}
		return source.URL, source.FileID
	}

	var part map[string]any
	if goccyjson.Unmarshal(raw, &part) != nil {
		return "", ""
	}
	fileID, _ = part["file_id"].(string)
	format := visionFormatChat
	switch endpoint {
	case "/v1/messages":
		format = visionFormatMessages
		if source, ok := part["source"].(map[string]any); ok && source["type"] == "file" {
			if fileID == "" {
				fileID, _ = source["file_id"].(string)
			}
			imageURL, _ = source["url"].(string)
			return imageURL, fileID
		}
	case "/v1/responses":
		format = visionFormatResponses
	}
	imageURL, _ = visionImageURL(part, format)
	return imageURL, fileID
}

func isHTTPImageURL(value string) bool {
	scheme, _, _ := strings.Cut(value, ":")
	if !strings.EqualFold(scheme, "http") && !strings.EqualFold(scheme, "https") {
		return false
	}
	parsed, err := url.Parse(value)
	return err == nil && parsed.Hostname() != ""
}

func inlineImageBytes(value string) []byte {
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
