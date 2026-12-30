package proxy

import (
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
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

const imagePolicyCacheCommandTimeout = 100 * time.Millisecond

type imagePolicyCacheStore interface {
	Contains(context.Context, imagepolicycache.RequestKey) (bool, error)
	Remember(context.Context, imagepolicycache.RequestKey) error
}

func (p *Proxy) captureImagePolicyCacheKey(r *http.Request, logCtx *RequestLogContext, modelID string, sanitized sanitizedRequestBody) {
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
	} else if parts := requestImageParts(endpoint, sanitized.Body); len(parts) == 1 {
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
	if !upstreamerror.IsContentPolicyBadRequest(upstreamBody) {
		return
	}
	ctx, cancel := context.WithTimeout(logCtx.Context(), imagePolicyCacheCommandTimeout)
	defer cancel()
	if err := p.imagePolicyCache.Remember(ctx, *logCtx.imagePolicyCacheKey); err != nil {
		p.metrics.RecordRedisConnectionError("image_policy_cache_store")
	}
}

func requestImageParts(endpoint string, body *reqbody.Body) [][]byte {
	var inputField, imageType string
	switch endpoint {
	case "/v1/chat/completions":
		inputField, imageType = "messages", "image_url"
	case "/v1/responses":
		inputField, imageType = "input", "input_image"
	case "/v1/messages":
		inputField, imageType = "messages", "image"
	case "/v1/images/edits":
		var parts [][]byte
		for _, name := range []string{"image", "images"} {
			raw := body.Top().RawFold(name)
			if entries, ok := jsonscan.ScanArray(raw); ok {
				parts = append(parts, entries...)
			} else if jsonImageEntryCount(raw) > 0 {
				parts = append(parts, raw)
			}
		}
		return parts
	default:
		return nil
	}
	if !body.Contains(`"` + imageType + `"`) {
		return nil
	}
	// Visit items, their content, and nested tool-result content. The image data itself stays opaque.
	items, _ := body.Items(inputField)
	return collectImageContent(nil, items, imageType, 2)
}

func collectImageContent(parts [][]byte, items []jsonscan.Item, imageType string, remainingDepth int) [][]byte {
	for _, item := range items {
		// The converters match these names in any case, and the count of images
		// decides which refusal is remembered.
		fields, _ := jsonscan.ScanTop(item.Raw)
		if kind, _ := jsonscan.String(fields.RawFold("type")); kind == imageType {
			parts = append(parts, item.Raw)
		} else if remainingDepth > 0 {
			for _, nested := range [][]byte{fields.RawFold("content"), fields.RawFold("output")} {
				content, _ := jsonscan.ScanItems(nested)
				parts = collectImageContent(parts, content, imageType, remainingDepth-1)
			}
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
