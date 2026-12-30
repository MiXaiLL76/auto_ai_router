package upstreamerror

import (
	"strconv"
	"strings"
	"testing"
)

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
			name: "usage policy",
			body: `{"error":{"message":"Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again with a different prompt: https://platform.openai.com/docs/guides/reasoning#advice-on-prompting","type":"invalid_request_error","param":null,"code":"invalid_prompt"}}`,
			want: true,
		},
		{
			name: "ordinary invalid prompt",
			body: `{"error":{"code":"invalid_prompt","message":"Invalid prompt."}}`,
			want: false,
		},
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
			name: "Alibaba's code from an image model",
			body: `{"error":{"message":"Green net check rejected text (input)","type":"invalid_request_error","param":null,"code":"DataInspectionFailed"}}`,
			want: true,
		},
		{
			// The inspection could not fetch the file: nothing was refused.
			name: "a download that failed during Alibaba's data inspection",
			body: `{"error":{"code":"InvalidParameter.DataInspection","message":"Unable to download the media resource during the data inspection process."}}`,
			want: false,
		},
		{
			// CometAPI answers this for some requests to Claude models.
			name: "CometAPI's Terms Of Service wording",
			body: `{"error":{"type":"403","message":"The request is prohibited due to a violation of provider Terms Of Service. ({\"previous_errors\":[],\"provider_name\":null})"},"type":"error"}`,
			want: true,
		},
		{
			// The same words without "provider" name the account, not the
			// content: a disabled account is the credential's fault and stays
			// retryable.
			name: "a disabled account named by the same words",
			body: `{"error":{"message":"This service has been disabled in this account for violation of Terms of Service"}}`,
			want: false,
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

// A marker that is part of a JSON key cut off by the end of the scanned body is still a key, not a value.
// The retry policy scans at most maxRetryBodyScan bytes; a cut through `"content_filters":null` leaves
// `"content_filter` with no closing quote, and reading it as a value restored the defect the guard exists for.
func TestIsContentPolicyRefusalTreatsATruncatedKeyAsAKey(t *testing.T) {
	// Ends right after the marker: `..."content_filter` with the rest of the key and the colon cut off.
	body := []byte(`{"pad":"aaaa","content_filter`)
	if IsContentPolicyRefusal(body) {
		t.Error("a key cut by the end of the body is not a refusal")
	}
	// Ends mid-key: `..."content_filt`
	if IsContentPolicyRefusal([]byte(`{"pad":"aaaa","content_filt`)) {
		t.Error("a key cut mid-word by the end of the body is not a refusal")
	}
	// A value cut by the end is still a value.
	if !IsContentPolicyRefusal([]byte(`{"error":{"code":"content_filter`)) {
		t.Error("a value cut by the end of the body is still a refusal")
	}
}

// A credential-scoped marker is matched by the same value guard as the retry policy, so the health worker and the
// retry policy reach one verdict on one body. Before, a credential-scoped marker that appeared as a JSON KEY was
// ignored by the retry policy and still honoured here - the two disagreed.
func TestIsContentPolicyRefusalCredentialScopedMarkerAsKey(t *testing.T) {
	body := []byte(`{"error":{"message":"This session is blocked by content policy","session_blocked_by_cyber_policy":false}}`)
	if !IsContentPolicyRefusal(body) {
		t.Error("a credential-scoped marker that is only a key must not suppress the refusal")
	}
	// The same marker as a value is still the credential's own session: not a content refusal.
	real := []byte(`{"error":{"message":"This session is blocked by content policy","code":"session_blocked_by_cyber_policy"}}`)
	if IsContentPolicyRefusal(real) {
		t.Error("a real credential-scoped block is not a content refusal")
	}
}

// JSON allows whitespace before the colon, a newline included; the key is still a key.
func TestIsContentPolicyRefusalKeyWithNewlineBeforeColon(t *testing.T) {
	body := []byte("{\"content_filters\"\n:null}")
	if IsContentPolicyRefusal(body) {
		t.Error("a key followed by a newline and a colon is still a key")
	}
}

// A JSON key whose VALUE is the refusal word is not a refusal: the value is the name of a field (`content_filter: true`
// in an error object is a provider saying a filter exists, not that it fired). The refusal is stated in the error's
// message or code; those are values and still match. This pins the chosen behaviour for the shape that has no
// occurrence in the fixtures.
func TestIsContentPolicyRefusalIgnoresAKeyWhoseValueIsABoolean(t *testing.T) {
	body := []byte(`{"error":{"code":"blocked","content_filter":true}}`)
	if IsContentPolicyRefusal(body) {
		t.Error("a key named content_filter with a boolean value is not a refusal by itself")
	}
}

// A key may hold the marker anywhere inside it, not only at the start: `provider_content_filters` and
// `azure_content_filter` are keys a provider could name, and matching them as a refusal would restore the defect on
// a differently spelled field.
func TestIsContentPolicyRefusalIgnoresAMarkerInsideALongerKey(t *testing.T) {
	for _, body := range []string{
		`{"provider_content_filters":null}`,
		`{"azure_content_filter":null}`,
		`{"content_filters":null}`,
		`{"error":{"content_filters":null}}`,
	} {
		if IsContentPolicyRefusal([]byte(body)) {
			t.Errorf("a marker inside a JSON key is not a refusal: %s", body)
		}
	}
	// The same words inside a VALUE are still a refusal.
	for _, body := range []string{
		`{"error":{"code":"content_filter"}}`,
		`{"error":{"message":"provider_content_filters"}}`,
	} {
		if !IsContentPolicyRefusal([]byte(body)) {
			t.Errorf("a marker in a value is still a refusal: %s", body)
		}
	}
}

// The guard reads punctuation, not JSON. A quoted word before a colon that is not after a comma or an opening brace
// is read as a value, so a non-JSON text carrying the marker that way is a refusal - the safer default for a stop
// rule (a refusal is not retried, which is cheap; a missed refusal is replayed across the pool).
func TestIsContentPolicyRefusalQuotedWordInNonJSONText(t *testing.T) {
	body := []byte(`warning: "content_filter": request refused`)
	if !IsContentPolicyRefusal(body) {
		t.Error("a non-JSON text whose quoted word is not an object key is read as a value")
	}
}

func TestIsContentPolicyRefusalTracksJSONContainers(t *testing.T) {
	cases := []struct {
		name string
		body string
		want bool
	}{
		{"truncated array value", `{"details":["neutral","azure_content_filter`, true},
		{"truncated nested object key", `{"details":["neutral",{"azure_content_filter`, false},
		{"object key after nested array", `{"details":[{"neutral":true}],"azure_content_filter`, false},
		{"key contains spaces and escaped quotes", `{"provider\" content_filter":null}`, false},
		{"marker in a value after a matching key", `{"content_filter":null,"details":"content_filter"}`, true},
		{"scan ends before the key colon", `{"content_filter" `, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsContentPolicyRefusal([]byte(tc.body)); got != tc.want {
				t.Errorf("IsContentPolicyRefusal(%q) = %v, want %v", tc.body, got, tc.want)
			}
		})
	}
}

func TestIsContentPolicyRefusalSSE(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want bool
	}{
		{"single event", "data: {\"content_filters\":null}\n\n", false},
		{"multiple data lines", ": heartbeat\r\nevent: error\r\ndata: {\r\ndata: \"content_filters\":null}\r\n\r\n", false},
		{"separate events", "data: {\"content_filters\":null}\n\ndata: {\"code\":\"content_filter\"}\n\n", true},
		{"plain data", "event: error\ndata: rejected by the safety system\n\n", true},
		{"truncated key", "data: {\"content_filter", false},
		{"truncated array value", "data: [\"ok\",\"content_filter", true},
		{"credential precedence across events", "data: {\"code\":\"content_filter\"}\n\ndata: session_blocked_by_cyber_policy\n\n", false},
		{"credential precedence in one value", "data: {\"message\":\"content_filter: session_blocked_by_cyber_policy\"}\n\n", false},
		{"plain text with event prefix", "event: rejected by the safety system", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsContentPolicyRefusal([]byte(tc.body)); got != tc.want {
				t.Fatalf("IsContentPolicyRefusal(%q) = %v, want %v", tc.body, got, tc.want)
			}
		})
	}
}

func BenchmarkIsContentPolicyRefusalLargeBody(b *testing.B) {
	padding := strings.Repeat("x", 4<<20)
	for _, tc := range []struct {
		name string
		body string
		want bool
	}{
		{"late_keys", `{"pad":"` + padding + `","content_filters":null,"safety_violation":null,"prompt_blocked":null,"data_inspection_failed":null}`, false},
		{"early_value", `{"error":"content_filter ` + padding + `"}`, true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			body := []byte(tc.body)
			b.SetBytes(int64(len(body)))
			b.ReportAllocs()
			for b.Loop() {
				if got := IsContentPolicyRefusal(body); got != tc.want {
					b.Fatalf("IsContentPolicyRefusal = %v, want %v", got, tc.want)
				}
			}
		})
	}
}

func BenchmarkContainsMarkerAsValueRepeatedKey(b *testing.B) {
	for _, count := range []int{64, 128, 256} {
		b.Run(strconv.Itoa(count), func(b *testing.B) {
			body := []byte(`{"` + strings.Repeat("content_filter_", count) + `":null}`)
			marker := []byte("content_filter")
			b.SetBytes(int64(len(body)))
			b.ReportAllocs()

			for b.Loop() {
				if ContainsMarkerAsValue(body, marker) {
					b.Fatal("matched a JSON key")
				}
			}
		})
	}
}
