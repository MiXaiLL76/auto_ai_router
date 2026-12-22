package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type imageAttemptSequence struct {
	steps  []http.RoundTripper
	calls  int
	prefix string
}

func (s *imageAttemptSequence) RoundTrip(r *http.Request) (*http.Response, error) {
	s.calls++
	// Repeat the last answer if the router retries a terminal refusal.
	resp, err := s.steps[min(s.calls, len(s.steps))-1].RoundTrip(r)
	if err == nil && s.prefix != "" {
		// Separate reads let the proxy commit the first event before the refusal.
		resp.Body = readerReadCloser{Reader: io.MultiReader(strings.NewReader(s.prefix), resp.Body), Closer: resp.Body}
	}
	return resp, err
}

const imageLimitProblem = `{"type":"invalid_request_error","code":"invalid_value","message":"Image patches exceed the limit of 30000. Please resize the image and try again. Private provider detail."}`
const imageLimitEvent = `{"type":"error","error":` + imageLimitProblem + `}`

func TestProxyImagePatchLimit(t *testing.T) {
	const body = `{"error":` + imageLimitProblem + `}`
	const failed = `{"type":"response.failed","response":{"status":"failed","error":` + imageLimitProblem + `}}`
	const flatFields = `"type":"error","code":"invalid_value","message":"Image patches exceed the limit of 30000. Please resize the image."`
	const flat = `{` + flatFields + `}`
	const flatNull = `{` + flatFields + `,"error":null}`
	const flatEmpty = `{` + flatFields + `,"error":{},"response":{"error":null}}`
	badInput := clientErrorTransport{status: 400, body: body}
	streamError := inMemoryUpstream{sse: forcedSSE(imageLimitEvent)}
	transient := inMemoryUpstream{sse: forcedSSE(`{"type":"error","error":{"message":"Temporary failure"}}`)}
	gateway := clientErrorTransport{status: 502, body: `{"error":{"message":"Bad gateway"}}`}

	for _, tt := range []struct {
		name      string
		stream    bool
		steps     []http.RoundTripper
		wantCalls int
	}{
		{"http_400", false, []http.RoundTripper{badInput}, 1},
		{"json_200", false, []http.RoundTripper{clientErrorTransport{status: 200, body: body}}, 1},
		{"forced_stream", false, []http.RoundTripper{streamError}, 1},
		{"response_failed", false, []http.RoundTripper{inMemoryUpstream{sse: forcedSSE(failed)}}, 1},
		{"response_failed_before_commit", true, []http.RoundTripper{inMemoryUpstream{sse: forcedSSE(failed)}}, 1},
		{"stream_before_commit", true, []http.RoundTripper{streamError}, 1},
		{"flat", false, []http.RoundTripper{inMemoryUpstream{sse: forcedSSE(flat)}}, 1},
		{"flat_before_commit", true, []http.RoundTripper{inMemoryUpstream{sse: forcedSSE(flat)}}, 1},
		{"flat_null_error", false, []http.RoundTripper{inMemoryUpstream{sse: forcedSSE(flatNull)}}, 1},
		{"flat_empty_errors_before_commit", true, []http.RoundTripper{inMemoryUpstream{sse: forcedSSE(flatEmpty)}}, 1},
		{"after_transient_errors", false, []http.RoundTripper{transient, gateway, transient, badInput, badInput, streamError}, 4},
	} {
		t.Run(tt.name, func(t *testing.T) {
			creds := make([]config.CredentialConfig, max(2, len(tt.steps)))
			for i := range creds {
				creds[i] = config.CredentialConfig{
					Name: fmt.Sprintf("fixture-%d", i), Type: config.ProviderTypeOpenAI,
					BaseURL: fmt.Sprintf("https://fixture-%d.invalid", i), APIKey: "synthetic",
					RPM: 100, TPM: 100000, Priority: i + 1,
				}
			}
			p := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(len(creds) - 1).WithForceStreamForTTFT(true).Build()
			seq := &imageAttemptSequence{steps: tt.steps}
			p.client.Transport = seq
			rec := httptest.NewRecorder()
			req := fmt.Sprintf(`{"model":"gpt-test","stream":%t,"input":[{"role":"user","content":[{"type":"input_image","image_url":"https://image.invalid/fixture.png"}]}]}`, tt.stream)
			p.ProxyRequest(rec, forcedStreamRequest("/v1/responses", req))

			assert.Equal(t, tt.wantCalls, seq.calls)
			require.Equal(t, http.StatusBadRequest, rec.Code)
			var got APIErrorResponse
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
			assert.Equal(t, "invalid_request_error", got.Error.Type)
			require.NotNil(t, got.Error.Code)
			assert.Equal(t, "invalid_request", *got.Error.Code)
			assert.Nil(t, got.Error.Param)
			assert.Equal(t, "The input image exceeds the 30,000-patch limit. Reduce its width and height and try again.", got.Error.Message)
			assert.NotContains(t, rec.Body.String(), "Private provider detail")
		})
	}
}

func TestImagePatchLimitNestedErrorTakesPrecedence(t *testing.T) {
	for _, nested := range []string{
		`"error":{"code":"rate_limit_exceeded"}`,
		`"error":null,"response":{"error":{"code":"rate_limit_exceeded"}}`,
	} {
		payload := `{"type":"error","code":"invalid_value","message":"Image patches exceed the limit of 30000. Please resize the image.",` + nested + `}`
		status := statusCodeFromProviderStreamError(payload)
		assert.Equal(t, http.StatusTooManyRequests, status)
		retry, _ := ShouldRetryWithFallback(status, []byte(payload))
		assert.True(t, retry)
		assert.NotContains(t, string(maskedUpstreamErrorBody(status, "", []byte(payload))), "30,000-patch")
	}
}

func TestImagePatchLimitConfiguredRules(t *testing.T) {
	for _, tt := range []struct {
		name, providerCode string
		override           bool
	}{
		{"different_code", "other_code", false},
		{"same_code", "INVALID_VALUE", true},
		{"any_code", "", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })
			allowRetry := true
			upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
				ProviderCode: tt.providerCode, Match: "Limit of 30000. Please resize the image.",
				Code: "invalid_request", Message: "Configured message", Status: http.StatusBadRequest,
				Retryable: &allowRetry,
			}})
			assert.Equal(t, http.StatusBadRequest, statusCodeFromProviderStreamError(imageLimitEvent))
			retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, []byte(imageLimitEvent))
			assert.Equal(t, tt.override, retry)
			if tt.providerCode == "other_code" {
				other := strings.Replace(imageLimitEvent, "invalid_value", "other_code", 1)
				assert.Contains(t, string(maskedUpstreamErrorBody(http.StatusBadRequest, "", []byte(other))), "Configured message")
			}
		})
	}
}

func TestImagePatchLimitAfterStreamStarted(t *testing.T) {
	const flat = `{"type":"error","error":null,"code":"invalid_value","message":"Image patches exceed the limit of 30000. Please resize the image. Private provider detail."}`
	for _, tt := range []struct {
		name, event string
		live        bool
	}{
		{"nested_buffered", imageLimitEvent, false},
		{"nested_live", imageLimitEvent, true},
		{"flat_buffered", flat, false},
		{"flat_live", flat, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			p := NewTestProxyBuilder().
				WithSingleCredential("fixture", config.ProviderTypeOpenAI, "https://fixture.invalid", "synthetic").
				WithForceStreamForTTFT(true).Build()
			seq := &imageAttemptSequence{
				prefix: forcedSSE(`{"type":"response.created","response":{"id":"resp_fixture","status":"in_progress"}}`),
				steps:  []http.RoundTripper{inMemoryUpstream{sse: forcedSSE(tt.event)}},
			}
			p.client.Transport = seq
			rec := httptest.NewRecorder()
			req := fmt.Sprintf(`{"model":"gpt-test","stream":%t,"input":"fixture"}`, tt.live)
			p.ProxyRequest(rec, forcedStreamRequest("/v1/responses", req))
			assert.Equal(t, 1, seq.calls)
			assert.NotContains(t, rec.Body.String(), "Private provider detail")
			if tt.live {
				assert.Equal(t, http.StatusOK, rec.Code)
				assert.Contains(t, rec.Body.String(), "response.created")
				assert.Contains(t, rec.Body.String(), `"type":"error"`)
			} else {
				assert.Equal(t, http.StatusBadRequest, rec.Code)
				assert.Contains(t, rec.Body.String(), "Reduce its width and height")
			}
		})
	}
}

func TestImagePatchLimitDoesNotSuppressOtherRetries(t *testing.T) {
	for name, event := range map[string]string{
		"other code":       strings.Replace(imageLimitEvent, "invalid_value", "another_code", 1),
		"other limit":      strings.Replace(imageLimitEvent, "30000", "1250", 1),
		"other input":      `{"error":{"code":"invalid_value","message":"Unrecognized input format."}}`,
		"download timeout": `{"error":{"code":"invalid_image_url","message":"Timeout while downloading image."}}`,
		"other object":     strings.Replace(imageLimitEvent, "resize the image", "resize the document", 1),
	} {
		t.Run(name, func(t *testing.T) {
			retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, []byte(event))
			assert.True(t, retry)
			assert.NotContains(t, string(maskedUpstreamErrorBody(http.StatusBadRequest, "", []byte(event))), "30,000-patch")
		})
	}
}
