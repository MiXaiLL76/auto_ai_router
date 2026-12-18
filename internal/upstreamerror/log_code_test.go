package upstreamerror

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestLogErrorCode_ImageConstraints pins the image-constraint codes the log
// keeps for a provider's image limits.
func TestLogErrorCode_ImageConstraints(t *testing.T) {
	for _, tc := range []struct {
		name, body, want string
	}{
		{"too many images", `{"error":{"message":"Too many images in the request"}}`, "too_many_images"},
		{"image too large", `{"error":{"message":"The image is too large; maximum allowed size is 4 MB"}}`, "image_too_large"},
		{"image format", `{"error":{"message":"Unsupported image format: only PNG and JPEG are accepted"}}`, "invalid_image_format"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, LogErrorCode(http.StatusBadRequest, []byte(tc.body)))
		})
	}
}

// TestLogErrorCode_NonImageFailuresAreNotImageConstraints pins the negative
// side: a generic 413 or 415, or a body-size error, is not an image failure
// just because it says "maximum allowed size" or "unsupported media type".
func TestLogErrorCode_NonImageFailuresAreNotImageConstraints(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{"request body too large", http.StatusRequestEntityTooLarge, `{"error":{"message":"Request exceeds maximum allowed size"}}`},
		{"unsupported JSON media type", http.StatusUnsupportedMediaType, `{"error":{"message":"Unsupported media type: application/json"}}`},
		{"request size 413", http.StatusRequestEntityTooLarge, `{"error":{"message":"Payload too large: maximum allowed size is 10 MB"}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			code := LogErrorCode(tc.status, []byte(tc.body))
			assert.NotEqual(t, "image_too_large", code)
			assert.NotEqual(t, "invalid_image_format", code)
		})
	}
}

// TestLogErrorCode_ContentPolicy pins the classifier's own code winning over
// the image reading.
func TestLogErrorCode_ContentPolicy(t *testing.T) {
	body := []byte(`{"error":{"message":"Output data may contain inappropriate content.","code":"data_inspection_failed"}}`)
	assert.Equal(t, "content_policy_violation", LogErrorCode(http.StatusBadRequest, body))
}
