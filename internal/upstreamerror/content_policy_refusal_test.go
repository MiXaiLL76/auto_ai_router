package upstreamerror

import "testing"

// A provider that refuses content may answer with any status -- Azure
// answers content_filter with a 403 -- and that status is the same one it
// uses for a revoked key. The body is what tells the two apart, and a refusal
// must never be read as the credential's death.
func TestIsContentPolicyRefusal(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want bool
	}{
		{
			name: "a refusal behind a 403",
			body: `{"error":{"message":"request blocked by content policy","type":"invalid_request_error","code":"content_policy_violation"}}`,
			want: true,
		},
		{
			name: "Azure's own content filter",
			body: `{"error":{"message":"The response was filtered due to the prompt triggering Azure OpenAI's content management policy.","param":"prompt","code":"content_filter","status":400}}`,
			want: true,
		},
		{
			name: "Alibaba's own code",
			body: `{"error":{"code":"data_inspection_failed","message":"Input/Output data may contain inappropriate content."}}`,
			want: true,
		},
		{
			name: "a revoked key",
			body: `{"error":{"code":"401","message":"Access denied due to invalid subscription key or wrong API endpoint."}}`,
			want: false,
		},
		{
			name: "billing turned off",
			body: `{"error":{"code":403,"message":"This API method requires billing to be enabled."}}`,
			want: false,
		},
		{
			name: "a session blocked is the session's fault, not the content's",
			body: `{"error":{"code":"session_blocked_by_cyber_policy","message":"This session is blocked by content policy"}}`,
			want: false,
		},
		{
			// The marker sits in a field the signal reader does not descend
			// into. The retry policy scans the whole body, so a refusal worded
			// this way is a refusal to it -- and it must be one here too, or
			// the two disagree about one body.
			name: "a refusal worded in a field the reader does not read",
			body: `{"error":{"description":"blocked by content policy","status":403}}`,
			want: true,
		},
		{
			// The retry policy consults the marker list in a fixed order and
			// the content-policy marker is in it, so a body that also names
			// a rate limit is a refusal to it -- and it must be one here too,
			// or the two disagree about one body.
			name: "a rate limit named beside a refusal does not hide it",
			body: `{"error":{"message":"request blocked by content policy; rate limit exceeded"}}`,
			want: true,
		},
		{
			name: "an empty body says nothing",
			body: "",
			want: false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsContentPolicyRefusal([]byte(tc.body)); got != tc.want {
				t.Fatalf("IsContentPolicyRefusal = %v, want %v", got, tc.want)
			}
		})
	}
}

// Azure's Responses API answers a rate limit with HTTP 200 and an error event inside it, and that error object always
// carries the field `content_filters`. Read as a plain substring, "content_filter" matched the FIELD'S NAME, so a
// rate limit was taken for a content refusal: the retry cascade stopped although another credential answers it, and
// the health worker was told the credential was alive. 16 000 client errors on three models in one night.
func TestIsContentPolicyRefusalIgnoresAFieldName(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want bool
	}{
		{
			name: "a rate limit that carries the empty content_filters field",
			body: `{"error":{"message":"Rate limit reached for requests","type":"rate_limit_error","code":"rate_limit_exceeded","content_filters":null}}`,
			want: false,
		},
		{
			name: "the same field with whitespace before the colon",
			body: `{"error":{"message":"Rate limit reached","code":"rate_limit_exceeded","content_filters" : null}}`,
			want: false,
		},
		{
			name: "a field name beside an unrelated failure",
			body: `{"error":{"message":"The server is overloaded","code":"server_error"},"content_filter_results":null}`,
			want: false,
		},
		// The same words as a VALUE are still a refusal: this is what Azure's 403 says.
		{
			name: "Azure's refusal code as a value",
			body: `{"error":{"message":"The response was filtered.","code":"content_filter"}}`,
			want: true,
		},
		{
			name: "Azure's reason as a value",
			body: `{"error":{"code":"ResponsibleAIPolicyViolation","message":"The response was filtered."}}`,
			want: true,
		},
		// A body that is not JSON has no field names to mistake; a marker in it is a match.
		{
			name: "a bare provider code",
			body: `content_filter`,
			want: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsContentPolicyRefusal([]byte(tc.body)); got != tc.want {
				t.Errorf("IsContentPolicyRefusal(%s) = %v, want %v", tc.body, got, tc.want)
			}
		})
	}
}
