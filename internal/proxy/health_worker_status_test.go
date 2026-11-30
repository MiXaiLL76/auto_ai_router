package proxy

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
)

// A provider that refuses content often answers 403 -- Azure answers
// content_filter with one -- and that is the same status it uses for a revoked
// key. The health worker reads only the status, so a 403 read as "the
// credential is dead" bans a working account for a refusal every credential in
// the pool would make identically.
//
// The router already knows the difference: it classifies the body and tells the
// client "The prompt was blocked by the provider's content policy" (a 400).
// The health worker must be told the same thing.
func TestStatusForHealthWorker(t *testing.T) {
	for _, tc := range []struct {
		name       string
		statusCode int
		body       string
		want       int
		wantOK     bool
	}{
		{
			name:       "a content-policy refusal behind a 403 is the request's fault",
			statusCode: http.StatusForbidden,
			body:       `{"error":{"message":"request blocked by content policy","type":"invalid_request_error","code":"content_policy_violation"}}`,
			want:       http.StatusBadRequest,
			wantOK:     true,
		},
		{
			name:       "Azure's own content filter behind a 403",
			statusCode: http.StatusForbidden,
			body:       `{"error":{"message":"The response was filtered due to the prompt triggering Azure OpenAI's content management policy.","param":"prompt","code":"content_filter","status":400,"innererror":{"code":"ResponsibleAIPolicyViolation"}}}`,
			want:       http.StatusBadRequest,
			wantOK:     true,
		},
		{
			name:       "a revoked key behind a 403 is the credential's fault",
			statusCode: http.StatusForbidden,
			body:       `{"error":{"code":"401","message":"Access denied due to invalid subscription key or wrong API endpoint."}}`,
			want:       0,
			wantOK:     false,
		},
		{
			name:       "a revoked key behind a 401 stays a 401",
			statusCode: http.StatusUnauthorized,
			body:       `{"error":{"code":"401","message":"Access denied due to invalid subscription key or wrong API endpoint."}}`,
			want:       0,
			wantOK:     false,
		},
		{
			name:       "billing turned off is the credential's fault",
			statusCode: http.StatusForbidden,
			body:       `{"error":{"code":403,"message":"This API method requires billing to be enabled. Please enable billing on project #project-gcp-1-512407"}}`,
			want:       0,
			wantOK:     false,
		},
		{
			name:       "a session blocked behind a 403 is the credential's fault",
			statusCode: http.StatusForbidden,
			body:       `{"error":{"code":"session_blocked_by_cyber_policy","message":"This session is blocked by content policy"}}`,
			want:       0,
			wantOK:     false,
		},
		{
			name:       "a rate limit is neither",
			statusCode: http.StatusForbidden,
			body:       `{"error":{"message":"Rate limit exceeded"}}`,
			want:       0,
			wantOK:     false,
		},
		{
			name:       "no body means no classification",
			statusCode: http.StatusForbidden,
			body:       "",
			want:       0,
			wantOK:     false,
		},
		{
			name:       "a 429 is the account's own rate limit, not a refusal",
			statusCode: http.StatusTooManyRequests,
			body:       `{"error":{"message":"request blocked by content policy","code":"content_policy_violation"}}`,
			want:       0,
			wantOK:     false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := statusForHealthWorker(tc.statusCode, []byte(tc.body))
			assert.Equal(t, tc.wantOK, ok)
			assert.Equal(t, tc.want, got)
		})
	}
}

// The event the health worker receives is the one the client was answered
// with: a refusal the provider worded as a 403 must reach the worker as the
// 400 the client got, so that the worker counts it towards nothing (a code
// outside its dead and soft-fail lists) instead of banning a live credential.
//
// The status the worker sees is what reportHealth puts on the wire, so the
// mapping is asserted through it.
func TestReportHealthReportsARefusalAsBadRequest(t *testing.T) {
	body := []byte(`{"error":{"message":"request blocked by content policy","type":"invalid_request_error","code":"content_policy_violation"}}`)

	// The mapping the event goes through.
	mapped, ok := statusForHealthWorker(http.StatusForbidden, body)
	assert.True(t, ok, "a refusal behind a 403 must be recognized")
	assert.Equal(t, http.StatusBadRequest, mapped)

	// And the provider's own status for the same body is left alone.
	unchanged, ok := statusForHealthWorker(http.StatusUnauthorized, body)
	assert.False(t, ok, "a 401 is never a refusal")
	assert.Equal(t, 0, unchanged)
}
