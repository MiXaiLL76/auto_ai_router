package converterutil

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/utils"
)

// MaxSSELineBytes is the largest single SSE line a streaming reader accepts.
// One line has to hold a whole generated image: providers send it as a single
// base64 blob (inlineData / delta.images), which routinely exceeds both bufio's
// default 64 KiB and the 1 MiB each reader used to set on its own. Too low a cap
// fails the stream with "bufio.Scanner: token too long" before a single event
// reaches the client, so the readers share one value instead of drifting apart —
// that drift is what broke image output on /v1/responses while
// /v1/chat/completions kept working. 256 MiB: Nano Banana 3's 8K images measured
// up to ~185 MiB as base64 PNG, and the previous 64 MiB cap made that size fail
// every retry across the credential rotation instead of once.
const MaxSSELineBytes = 256 * 1024 * 1024

// GenerateID generates a unique chat completion ID.
// Used by multiple transformers to generate response IDs in a consistent format.
func GenerateID() string {
	bytes := make([]byte, 16)
	_, _ = rand.Read(bytes)
	return "chatcmpl-" + hex.EncodeToString(bytes)[:20]
}

// GetCurrentTimestamp returns the current Unix timestamp (UTC).
// Used by multiple transformers for response created timestamp.
func GetCurrentTimestamp() int64 {
	return utils.NowUTC().Unix()
}

// GetString safely retrieves a string value from a map.
// Returns empty string if key not found or value is not a string.
func GetString(m map[string]interface{}, key string) string {
	if val, ok := m[key].(string); ok {
		return val
	}
	return ""
}

// OmitEmptySlice returns nil when v is a zero-length slice value (as produced by
// unmarshaling a JSON "[]" into an interface{} field), so a struct field typed
// interface{} with a `json:"...,omitempty"` tag actually omits it on re-marshal —
// encoding/json's omitempty only checks IsNil() for interface-typed fields, so a
// boxed empty slice is never treated as empty on its own. Any other value
// (including nil) passes through unchanged.
func OmitEmptySlice(v interface{}) interface{} {
	if arr, ok := v.([]interface{}); ok && len(arr) == 0 {
		return nil
	}
	return v
}

// ExtractTextBlocks returns all text content blocks found in the OpenAI content payload.
// For plain string content, it returns a single-element slice with that string.
func ExtractTextBlocks(content interface{}) []string {
	switch c := content.(type) {
	case string:
		if c == "" {
			return nil
		}
		return []string{c}
	case []interface{}:
		var parts []string
		for _, block := range c {
			blockMap, ok := block.(map[string]interface{})
			if !ok {
				continue
			}
			if blockMap["type"] != "text" {
				continue
			}
			if text, ok := blockMap["text"].(string); ok && text != "" {
				parts = append(parts, text)
			}
		}
		return parts
	default:
		return nil
	}
}

// EncodeBase64 encodes a byte slice to base64 string.
// Used for preserving binary data like Gemini 3 thoughtSignature in JSON responses.
func EncodeBase64(data []byte) string {
	if len(data) == 0 {
		return ""
	}
	return base64.StdEncoding.EncodeToString(data)
}

// DecodeBase64 decodes a base64 string to byte slice.
// Used for restoring binary data like Gemini 3 thoughtSignature from JSON requests.
// Returns nil if input is empty or invalid base64.
func DecodeBase64(encoded string) []byte {
	if encoded == "" {
		return nil
	}
	decoded, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return nil
	}
	return decoded
}

func NonNegativeTokenCount(tokens int) int {
	if tokens < 0 {
		return 0
	}
	return tokens
}

func NormalizeCachedAudioBreakdown(cachedTokens, cachedAudioTokens int) (int, int) {
	cachedTokens = NonNegativeTokenCount(cachedTokens)
	cachedAudioTokens = NonNegativeTokenCount(cachedAudioTokens)
	if cachedAudioTokens > cachedTokens {
		cachedAudioTokens = cachedTokens
	}
	return cachedTokens, cachedAudioTokens
}

func NormalizeAudioInputTokens(audioTokens, cachedTokens, cachedAudioTokens int, includesCachedAudio bool) int {
	audioTokens = NonNegativeTokenCount(audioTokens)
	if !includesCachedAudio {
		return audioTokens
	}
	_, cachedAudioTokens = NormalizeCachedAudioBreakdown(cachedTokens, cachedAudioTokens)
	audioTokens -= cachedAudioTokens
	return NonNegativeTokenCount(audioTokens)
}

// BuildVersionedURL joins a provider base URL and API path without duplicating
// a leading version segment such as /v1 when the base URL already includes it.
func BuildVersionedURL(baseURL, apiPath string) string {
	baseURL = strings.TrimSuffix(baseURL, "/")
	if apiPath == "" {
		return baseURL
	}
	if apiPath[0] != '/' {
		apiPath = "/" + apiPath
	}

	if baseVersion := versionSuffix(baseURL); baseVersion != "" {
		if pathVersion := versionPrefix(apiPath); pathVersion == baseVersion {
			apiPath = strings.TrimPrefix(apiPath, pathVersion)
			if apiPath == "" {
				return baseURL
			}
		}
	}

	return baseURL + apiPath
}

func versionSuffix(baseURL string) string {
	idx := strings.LastIndex(baseURL, "/")
	if idx < 0 {
		return ""
	}
	return versionSegment(baseURL[idx:])
}

func versionPrefix(path string) string {
	if len(path) < 3 || path[0] != '/' {
		return ""
	}
	i := 2
	for i < len(path) && path[i] >= '0' && path[i] <= '9' {
		i++
	}
	if i == 2 || (i < len(path) && path[i] != '/') {
		return ""
	}
	return versionSegment(path[:i])
}

func versionSegment(segment string) string {
	if len(segment) < 3 || segment[0] != '/' || segment[1] != 'v' {
		return ""
	}
	for _, c := range segment[2:] {
		if c < '0' || c > '9' {
			return ""
		}
	}
	return segment
}
