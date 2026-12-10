package proxy

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

// The claim this change rests on is that the health worker and the retry
// policy agree about what a content-policy refusal is: the retry policy
// already refuses to replay such a request across the pool, and the worker
// must not ban the credential for it.
//
// Two implementations of the same question drift apart the moment one of them
// is widened or narrowed, so the agreement is asserted here on the bodies
// that matter -- including the ones where the two used to answer differently:
// a refusal worded in a field the signal reader does not descend into, and a
// body that names a rate limit beside the refusal.
func TestContentPolicyRefusalAgreesWithTheRetryPolicy(t *testing.T) {
	rp := defaultRetryPolicy

	for _, tc := range []struct {
		name string
		body string
	}{
		{
			name: "a refusal behind a 403",
			body: `{"error":{"message":"request blocked by content policy","type":"invalid_request_error","code":"content_policy_violation"}}`,
		},
		{
			name: "Azure's own content filter",
			body: `{"error":{"message":"The response was filtered due to the prompt triggering Azure OpenAI's content management policy.","param":"prompt","code":"content_filter","status":400}}`,
		},
		{
			name: "Alibaba's own code",
			body: `{"error":{"code":"data_inspection_failed","message":"Input/Output data may contain inappropriate content."}}`,
		},
		{
			// The marker is in a field the signal reader does not read; the
			// retry policy scans the whole body and finds it.
			name: "a refusal worded in a field the reader does not read",
			body: `{"error":{"description":"blocked by content policy","status":403}}`,
		},
		{
			name: "a rate limit named beside a refusal",
			body: `{"error":{"message":"request blocked by content policy; rate limit exceeded"}}`,
		},
		{
			name: "a revoked key",
			body: `{"error":{"code":"401","message":"Access denied due to invalid subscription key or wrong API endpoint."}}`,
		},
		{
			name: "billing turned off",
			body: `{"error":{"code":403,"message":"This API method requires billing to be enabled."}}`,
		},
		{
			name: "a session blocked",
			body: `{"error":{"code":"session_blocked_by_cyber_policy","message":"This session is blocked by content policy"}}`,
		},
		{
			name: "a plain rate limit",
			body: `{"error":{"message":"Rate limit exceeded"}}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := []byte(tc.body)
			refusal := upstreamerror.IsContentPolicyRefusal(body)

			// The retry policy's own answer: a refusal is not replayed on
			// another credential, so shouldRetry is false for it.
			retry, _ := rp.shouldRetry(nil, 403, body)
			notRetried := !retry

			if refusal != notRetried {
				t.Fatalf("the two disagree: IsContentPolicyRefusal=%v, the retry policy replays the request=%v (body=%s)",
					refusal, retry, tc.body)
			}
		})
	}
}
