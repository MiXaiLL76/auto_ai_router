package upstreamerror

import (
	"net/http"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestClassifyThrottle uses bodies taken from production (air.errors_with_raw,
// week of 2026-11-23..30), one per shape the router actually relays, so a rule
// that stops matching a provider's real wording fails here rather than in the
// health worker's ban durations.
func TestClassifyThrottle(t *testing.T) {
	tests := []struct {
		name string
		body string
		want ThrottleKind
	}{
		{
			// Alibaba states the code at the TOP level, beside "message", and
			// its wording never says "rate limit": only the code names a
			// burst, so this is also the case the raw-body part of the
			// haystack exists for.
			name: "alibaba burst rate, top-level code",
			body: `{"code":"Throttling.BurstRate","message":"Request rate increased too quickly. To ensure system stability, please adjust your client logic to scale requests more smoothly over time.","request_id":"24d343ee-8c32-9515-b97d-18e3f7e63d64"}`,
			want: ThrottleKindBurst,
		},
		{
			name: "alibaba requests per minute, limit_requests",
			body: `{"error":{"message":"Requests rate limit exceeded, please try again later. For details, see: https://www.alibabacloud.com/help/en/model-studio/error-code#rate-limit","id":"fc1636c8-ee3f-97c9-b019-ed6b81ffafe1","type":"limit_requests","code":"limit_requests"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// The body also carries insufficient_quota, which on its own reads
			// like an out-of-credits billing failure; the allocation wording
			// must win, or the worker bans a credential that recovers with the
			// next window.
			name: "alibaba allocated quota, insufficient_quota",
			body: `{"error":{"message":"Allocated quota exceeded, please increase your quota limit. For details, see: https://www.alibabacloud.com/help/en/model-studio/error-code#token-limit","id":"7d1f9f0a-4a1f-4c6a-8a6a-5b1e0f6f0f0f","type":"insufficient_quota","code":"insufficient_quota"}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			// "per day" here describes the plan's allowance, not the window the
			// allocation resets in. The explicit class marker ("Allocated quota
			// exceeded") must outrank the generic day phrase; the day check
			// used to run first and filed this as daily_quota.
			name: "allocated quota whose plan allowance is stated per day",
			body: `{"error":{"message":"Allocated quota exceeded: your plan allows 10000 requests per day. Please increase your quota limit.","type":"insufficient_quota","code":"insufficient_quota"}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			// An explicitly stated per-minute window still wins over the
			// allocation marker: the allocation clears in a minute here, not in
			// the worker's long-ban window.
			name: "allocated quota that states a per-minute window",
			body: `{"error":{"message":"Allocated quota exceeded per minute, please retry in 20s.","code":"insufficient_quota"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// The wording opens with the same sentence OpenAI uses for "out of
			// credits"; the per-minute quotaId and the RetryInfo beside it are
			// what make it a window, so the per-minute branch must run first.
			name: "gemini per-minute quota with retry delay",
			body: `{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details. * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_paid_tier_3_input_token_count, limit: 20000000, model: gemini-3.6-flash, description: Generate content input tokens per minute limit exceeded on Tier 3. Please retry in 36.011686672s.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateContentPaidTierInputTokensPerModelPerMinute-PaidTier3"}]},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"36s"}]}}`,
			want: ThrottleKindPerMinute,
		},
		{
			name: "gemini monthly spending cap",
			body: `{"error":{"code":429,"message":"Your billing account has exceeded its monthly spending cap. Please go to AI Studio at https://ai.studio/billing to manage your billing. Learn more at https://ai.google.dev/gemini-api/docs/billing#tier-spend-caps. ","status":"RESOURCE_EXHAUSTED"}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// No error object, no __type: the shape the Bedrock daily-quota
			// detector in the proxy drops (it requires "ThrottlingException"),
			// and the only one production actually carried in the week.
			name: "bedrock daily token quota, bare message",
			body: `{"message":"Too many tokens per day, please wait before trying again."}`,
			want: ThrottleKindDailyQuota,
		},
		{
			name: "bedrock daily token quota, throttling exception",
			body: `{"__type":"ThrottlingException","message":"Too many tokens per day"}`,
			want: ThrottleKindDailyQuota,
		},
		{
			name: "moonshot engine overloaded",
			body: `{"error":{"message":"The engine is currently overloaded, please try again later","type":"engine_overloaded_error"}}`,
			want: ThrottleKindCapacity,
		},
		{
			name: "deepinfra model busy",
			body: `{"error":{"message":"Model busy, retry later","type":"invalid_request_error","param":null,"code":"engine_overloaded"}}`,
			want: ThrottleKindCapacity,
		},
		{
			name: "baseten generic rate limit",
			body: `{"error":{"message":"Rate limit exceeded","type":"rate_limit_error","param":null,"code":"rate_limit_exceeded"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			name: "zai code 1302 rate limit reached for requests",
			body: `{"error":{"code":"1302","message":"Rate limit reached for requests"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			name: "inference.net team requests per minute",
			body: `{"error":{"message":"Rate limit exceeded: your team's limit is 250 requests per minute. Upgrade your plan at https://inference.net/dashboard/settings/","type":"rate_limit_error"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// OpenAI's insufficient_quota is out of credits, not a window: no
			// retry clears it, a human has to pay.
			name: "openai insufficient quota out of credits",
			body: `{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// A bare RESOURCE_EXHAUSTED says "quota" and nothing about the
			// window or the reset. Guessing a kind here would let the worker
			// apply a policy the provider never stated, so it stays unknown
			// and the worker's ordinary 429 policy applies.
			name: "vertex bare resource exhausted",
			body: `{"error":{"code":429,"message":"Resource has been exhausted (e.g. check quota).","status":"RESOURCE_EXHAUSTED"}}`,
			want: ThrottleKindUnknown,
		},
		{
			name: "sse terminal event",
			body: `{"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded","message":"Rate limit reached for requests"}}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// A stated window beats a word that may only live in a doc link:
			// without the precedence this body is a daily quota, and a
			// per-minute 429 gets filed under a ban that lasts a day.
			name: "per-minute window beside a daily-quota doc link",
			body: `{"error":{"message":"Rate limit exceeded per minute. See daily quota docs at https://x.example/daily-quota"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// "retry in 30 days" states the opposite of a per-minute window;
			// the old blanket "retry in " marker filed this as one.
			name: "monthly cap with a retry delay in days",
			body: `{"error":{"message":"Monthly spending cap reached. Please retry in 30 days."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// A delay of an hour or more is a reset, not a window.
			name: "daily quota with a retry delay in hours' worth of seconds",
			body: `{"error":{"message":"Daily quota exhausted. Please retry in 3600s."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			name: "generic rate limit with a retry delay in seconds",
			body: `{"error":{"message":"Rate limit exceeded. Retry in 36s."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// "burst" alone is a word a brand or a documentation URL may
			// carry; only a rate-limit wording that names burst does.
			name: "burst in a documentation URL is not a burst limiter",
			body: `{"error":{"message":"Too many requests. See https://docs.example.com/burst-limit"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// A provider does not always write the scheme. The fragment then
			// leaked into the haystack and "#token-limit" made an ordinary
			// rate limit look like a quota allocation.
			name: "schemeless documentation URL with a token-limit fragment",
			body: `{"error":{"message":"Request rate limit exceeded. See docs.alibabacloud.com/help/en/model-studio/error-code#token-limit for details"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// Providers write prose as often as they emit a code: the delay
			// is a window whether it says "36s" or "45 seconds".
			name: "per-minute window with the retry delay spelled out in seconds",
			body: `{"error":{"message":"Rate limit exceeded. Please retry in 45 seconds."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// The same delay beside an explicit daily marker is a daily
			// window, not a per-minute one: the daily check runs first.
			name: "daily quota with a retry delay spelled out in seconds",
			body: `{"error":{"message":"You have exceeded your daily quota. Please retry in 45 seconds."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// A body that states both a spending cap and a burst rate is a
			// terminal state; the burst ban would only delay the human action
			// the cap needs.
			name: "spending cap that also mentions a burst rate",
			body: `{"error":{"message":"Monthly spending cap reached and burst rate exceeded."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// A free-tier daily 429 can state a short retry delay beside a
			// PerDay quota id. The daily marker must win over the delay, or
			// the worker puts a 30-second ban on a quota that resets in a day.
			name: "gemini free-tier daily quota with a short retry delay",
			body: `{"error":{"code":429,"message":"You exceeded your current quota. Please retry in 34.5s.","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// Compact JSON has no whitespace after the URL. Stripping to the
			// next space used to eat the rest of the object, including the
			// PerDay quotaId -- the only daily marker in this body.
			name: "compact JSON: a URL must not eat the PerDay quota id",
			body: `{"error":{"message":"Quota exceeded. See https://cloud.google.com/docs/quotas","details":[{"violations":[{"quotaId":"RequestsPerDayPerProject"}]}]}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// Vertex's TPM quota names no window, and "daily" only appears in
			// the documentation link: guessing either way would hand the
			// worker a policy the provider never stated.
			name: "tpm quota exhausted with a daily word only in the link",
			body: `{"error":{"message":"TPM quota exhausted. Reduce your request rate. See https://docs.cloud.google.com/quotas/daily","status":"RESOURCE_EXHAUSTED"}}`,
			want: ThrottleKindUnknown,
		},
		{
			name: "non-json prose body",
			body: `Too many tokens per day, please wait before trying again.`,
			want: ThrottleKindDailyQuota,
		},
		{
			// A body may carry only the code and no message at all. The
			// separators are folded to spaces, so the generic "rate limit"
			// wording still matches instead of leaving the body unknown.
			name: "code only, rate_limit_exceeded without a message",
			body: `{"error":{"code":"rate_limit_exceeded"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			name: "type only, rate_limit_error without a message",
			body: `{"error":{"type":"rate_limit_error"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// A spending cap is terminal even when the body also states a
			// short retry delay: a 30-second ban would only delay the human
			// action the cap needs, so billing is checked before the delay.
			name: "monthly cap that also states a retry delay in seconds",
			body: `{"error":{"message":"Monthly spending cap reached. Please retry in 30s."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			name: "out of credits that also states a retry delay in seconds",
			body: `{"error":{"message":"You are out of credits. Retry in 30 seconds."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// IBM watsonx states the token quota as a code. It is an
			// exhausted account/project quota, not a per-minute window.
			name: "watsonx token_quota_reached, code only",
			body: `{"errors":[{"code":"token_quota_reached"}]}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			name: "watsonx token quota reached with a message",
			body: `{"error":{"code":"token_quota_reached","message":"Token quota for the account or project has been reached"}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			// Gemini's RetryInfo may state the delay in minutes. It is the
			// same window as seconds, so the matcher converts rather than
			// reading "2m" as unknown.
			name: "retry delay in minutes, RetryInfo field",
			body: `{"error":{"code":429,"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"2m"}]}}`,
			want: ThrottleKindPerMinute,
		},
		{
			name: "retry delay in minutes, spelled out",
			body: `{"error":{"message":"Rate limit exceeded. Please retry in 2 minutes."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// The ambiguous "exceeded your current quota" sentence alone is
			// not terminal when a short delay says the window clears: Gemini
			// uses the same sentence for its per-minute quota.
			name: "ambiguous quota wording with a short retry delay",
			body: `{"error":{"message":"You exceeded your current quota. Please retry in 34s."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// The same sentence with no delay and no per-minute marker is
			// OpenAI's out-of-credits body: a human has to pay.
			name: "ambiguous quota wording with no delay",
			body: `{"error":{"message":"You exceeded your current quota, please check your plan and billing details."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// "daily token quota" is a day-scoped reset even though it also
			// contains the account-quota words. The day branch must win, or
			// the worker re-probes hours before the quota resets.
			name: "daily token quota reached",
			body: `{"error":{"message":"Your daily token quota reached. Resets at midnight UTC."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// A key in an unrelated metadata object is not the cause of this
			// 429. Separators are folded only in the curated fields, so the
			// key cannot spell "credit balance" and steal the class from the
			// ordinary rate-limit message.
			name: "unrelated metadata key that would spell a billing marker",
			body: `{"error":{"message":"Too many requests, please slow down."},"metadata":{"credit_balance_warning_threshold":"80"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// "token limit" in prose is not the Alibaba allocation code. The
			// body names a 60-second wait, so it is a per-minute window, not
			// an account allocation that needs an hour-long ban.
			name: "token limit prose with a stated wait",
			body: `{"error":{"message":"Your token limit has been reached for this request burst, please wait 60 seconds and retry."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// The billing markers are terminal even beside a short delay.
			// Only "spending cap" and "out of credits" were covered before;
			// these three share the same branch and need the same guarantee.
			name: "insufficient quota with a short retry delay",
			body: `{"error":{"type":"insufficient_quota","message":"Please retry after 20 seconds."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			name: "billing hard limit with a short retry delay",
			body: `{"error":{"message":"Billing hard limit reached. Please retry in 20 seconds."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			name: "credit balance with a short retry delay",
			body: `{"error":{"message":"Your credit balance is too low. Please retry in 20 seconds."}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// Compound durations are common ("1m30s"); the parts are summed
			// rather than missed.
			name: "compound retry delay in minutes and seconds",
			body: `{"error":{"message":"Please wait, retry in 1m30s"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// A unit outside seconds/minutes is a reset, not a window, and
			// must not be read as one.
			name: "retry delay in months is not a window",
			body: `{"error":{"message":"Please retry in 1 month."}}`,
			want: ThrottleKindUnknown,
		},
		{
			// A delay in an unrelated field must not override the provider's
			// own instruction: "exampleRetryDelay" is not a retry instruction,
			// and the stated 30-day reset is not a per-minute window.
			name: "incidental retry delay in an unrelated field is ignored",
			body: `{"error":{"message":"Retry after 30 days for your plan reset."},"debug":{"exampleRetryDelay":"45s"}}`,
			want: ThrottleKindUnknown,
		},
		{
			name: "empty body",
			body: ``,
			want: ThrottleKindUnknown,
		},
		{
			name: "unrecognized body",
			body: `{"error":{"message":"upstream is having a bad day"}}`,
			want: ThrottleKindUnknown,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, ClassifyThrottle(http.StatusTooManyRequests, []byte(tc.body)))
		})
	}
}

// Only a 429 is throttling. A 200 or a 500 whose body happens to carry the
// same words must not be tagged as one: the worker would ban on a status it
// judged separately.
func TestClassifyThrottleIgnoresOtherStatuses(t *testing.T) {
	body := []byte(`{"error":{"message":"Rate limit exceeded","code":"rate_limit_exceeded"}}`)
	for _, status := range []int{http.StatusOK, http.StatusBadRequest, http.StatusInternalServerError, http.StatusServiceUnavailable} {
		assert.Equal(t, ThrottleKindUnknown, ClassifyThrottle(status, body), "status %d", status)
	}
}

// The values are the worker's vocabulary: a change here is a wire-contract
// change, so it has to be deliberate.
func TestThrottleKindValues(t *testing.T) {
	kinds := []ThrottleKind{
		ThrottleKindUnknown,
		ThrottleKindBurst,
		ThrottleKindPerMinute,
		ThrottleKindQuotaAllocation,
		ThrottleKindDailyQuota,
		ThrottleKindBillingCap,
		ThrottleKindCapacity,
	}
	seen := make(map[string]bool, len(kinds))
	for _, kind := range kinds {
		value := kind.String()
		require.NotEmpty(t, value)
		require.False(t, seen[value], "duplicate throttle kind %q", value)
		seen[value] = true
	}
	assert.Equal(t, "per_minute", ThrottleKindPerMinute.String())
	assert.Equal(t, "quota_allocation", ThrottleKindQuotaAllocation.String())
}

// The detail is what a recovered 429 leaves behind: its body is never saved,
// so the provider's own code and message have to travel with the kind.
func TestClassifyThrottleDetailKeepsTheProvidersWords(t *testing.T) {
	body := []byte(`{"error":{"code":"insufficient_quota","message":"You exceeded your current quota, please check your plan and billing details."}}`)

	detail := ClassifyThrottleDetail(http.StatusTooManyRequests, body, false)

	assert.Equal(t, ThrottleKindBillingCap, detail.Kind)
	assert.Equal(t, "insufficient_quota", detail.Code)
	assert.Equal(t, "You exceeded your current quota, please check your plan and billing details.", detail.Message)
}

// A body nobody could classify is still a 429, and its code is still evidence:
// the kind is the fail-safe, not a reason to drop what the provider said.
func TestClassifyThrottleDetailKeepsTheCodeOfAnUnknownKind(t *testing.T) {
	detail := ClassifyThrottleDetail(
		http.StatusTooManyRequests,
		[]byte(`{"error":{"code":"weird_provider_code","message":"no rule matches this"}}`),
		false,
	)

	assert.Equal(t, ThrottleKindUnknown, detail.Kind)
	assert.Equal(t, "weird_provider_code", detail.Code)
	assert.Equal(t, "no rule matches this", detail.Message)
}

// A provider whose error body may echo the caller's credential must not have
// its message returned: the detail's message is published to the spend event and
// a durable ClickHouse column. The kind and code stay -- neither is free text.
func TestClassifyThrottleDetailMasksTheMessage(t *testing.T) {
	body := []byte(`{"error":{"code":"rate_limit_exceeded","message":"Rate limit for key sk-LEAKED, retry in 30s"}}`)

	masked := ClassifyThrottleDetail(http.StatusTooManyRequests, body, true)
	assert.Equal(t, ThrottleKindPerMinute, masked.Kind)
	assert.Equal(t, "rate_limit_exceeded", masked.Code, "the code is a token, not free text")
	assert.NotContains(t, masked.Message, "sk-LEAKED")
	assert.NotEmpty(t, masked.Message)

	unmasked := ClassifyThrottleDetail(http.StatusTooManyRequests, body, false)
	assert.Contains(t, unmasked.Message, "sk-LEAKED",
		"without the mask the provider's own message is kept")
}

// Only a 429 has a throttle detail: another status must not manufacture one
// (the caller records it only for a 429, but an empty answer is the honest
// one here).
func TestClassifyThrottleDetailIsEmptyForAnotherStatus(t *testing.T) {
	detail := ClassifyThrottleDetail(
		http.StatusBadGateway,
		[]byte(`{"error":{"code":"bad_gateway","message":"upstream failed"}}`),
		false,
	)

	assert.Equal(t, ThrottleKindUnknown, detail.Kind)
	assert.Empty(t, detail.Code)
	assert.Empty(t, detail.Message)
}

// The message is bounded for the history column, and the cut must not leave
// half a UTF-8 sequence: the column is read as text.
func TestClassifyThrottleDetailBoundsTheMessage(t *testing.T) {
	long := strings.Repeat("ж", maxThrottleMessageBytes)
	body := []byte(`{"error":{"code":"rate_limit_exceeded","message":"` + long + `"}}`)

	detail := ClassifyThrottleDetail(http.StatusTooManyRequests, body, false)

	require.LessOrEqual(t, len(detail.Message), maxThrottleMessageBytes)
	assert.True(t, utf8.ValidString(detail.Message))
}

// The code is the provider's own name for the failure, not the envelope it
// wraps it in: Anthropic opens with {"type":"error"} and names the real type
// inside, so the first code-shaped value is the useless one.
func TestClassifyThrottleDetailPrefersTheSpecificCode(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{
			name: "anthropic envelope type",
			body: `{"type":"error","error":{"type":"rate_limit_error","message":"This request would exceed your organization's rate limit."}}`,
			want: "rate_limit_error",
		},
		{
			name: "a generic type beside the code that names it",
			body: `{"error":{"message":"Model busy, retry later","type":"invalid_request_error","code":"engine_overloaded"}}`,
			want: "engine_overloaded",
		},
		{
			name: "an envelope type alone names no code",
			body: `{"type":"error","error":{"message":"Rate limit exceeded"}}`,
			want: "",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			detail := ClassifyThrottleDetail(http.StatusTooManyRequests, []byte(tc.body), false)
			assert.Equal(t, tc.want, detail.Code)
		})
	}
}
