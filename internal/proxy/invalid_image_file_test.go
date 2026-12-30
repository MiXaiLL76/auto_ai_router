package proxy

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestInvalidImageFileStopsCredentialCascade(t *testing.T) {
	const problem = `{"type":"invalid_request_error","code":"invalid_image_file","message":"Image rejected at https://private.invalid/image?sig=SECRET"}`
	badFile := clientErrorTransport{status: 400, body: `{"error":` + problem + `}`}
	rateLimit := clientErrorTransport{status: 429, body: `{"error":{"code":"rate_limit_exceeded","message":"Too many requests"}}`}
	failed := inMemoryUpstream{sse: forcedSSE(`{"type":"response.failed","response":{"status":"failed","error":` + problem + `}}`)}
	flat := inMemoryUpstream{sse: forcedSSE(`{"type":"error","code":"invalid_image_file","message":"Invalid image SECRET"}`)}
	for _, tc := range []struct {
		name, path string
		stream     bool
		steps      []http.RoundTripper
	}{
		{"chat", "/v1/chat/completions", false, []http.RoundTripper{badFile}},
		{"responses", "/v1/responses", false, []http.RoundTripper{badFile}},
		{"buffered", "/v1/responses", false, []http.RoundTripper{failed}},
		{"live", "/v1/responses", true, []http.RoundTripper{flat}},
		{"after rate limit", "/v1/responses", true, []http.RoundTripper{rateLimit, failed}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			creds := make([]config.CredentialConfig, 3)
			for i := range creds {
				name := fmt.Sprintf("provider-%d", i)
				creds[i] = config.CredentialConfig{Name: name, Priority: i, Type: config.ProviderTypeOpenAI, BaseURL: "https://" + name + ".invalid", APIKey: "fixture", RPM: 100, TPM: 100000}
			}
			p := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(2).WithForceStreamForTTFT(true).Build()
			seq := &imageAttemptSequence{steps: tc.steps}
			p.client.Transport = seq
			input := `"input":"hi"`
			if tc.path == "/v1/chat/completions" {
				input = `"messages":[{"role":"user","content":"hi"}]`
			}
			rec := httptest.NewRecorder()
			p.ProxyRequest(rec, forcedStreamRequest(tc.path, fmt.Sprintf(`{"model":"gpt-test","stream":%t,%s}`, tc.stream, input)))
			assert.Equal(t, len(tc.steps), seq.calls)
			require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
			var reply APIErrorResponse
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &reply))
			require.NotNil(t, reply.Error.Code)
			assert.Equal(t, "invalid_image_file", *reply.Error.Code)
			assert.NotContains(t, rec.Body.String(), "SECRET")
		})
	}
}

func TestInvalidImageFileRetryMatchesOnlyProviderCode(t *testing.T) {
	for _, body := range []string{
		`{"error":{"code":"invalid_image_url","message":"Timeout while downloading image."}}`,
		`{"error":{"code":"invalid_image_file_id","message":"Unknown file ID"}}`,
		`{"error":{"code":"other","message":"invalid_image_file","invalid_image_file":true}}`,
	} {
		retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, []byte(body))
		assert.True(t, retry, body)
	}
}
