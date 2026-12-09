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
			// The sentence alone is NOT billing. Production carried a Gemini
			// credential whose ordinary rate-limit 429s said exactly this and
			// nothing else -- 11 554 in two hours, every one a retry the router
			// then served -- and the worker's billing rule is a day-long ban
			// with no probe. Without an unambiguous billing marker the honest
			// reading is "no information", so the fail-safe applies.
			name: "ambiguous quota wording with no billing evidence",
			body: `{"error":{"message":"You exceeded your current quota, please check your plan and billing details."}}`,
			want: ThrottleKindUnknown,
		},
		{
			// OpenAI's out-of-credits body carries the code that confirms it.
			name: "ambiguous quota wording with insufficient_quota",
			body: `{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","code":"insufficient_quota"}}`,
			want: ThrottleKindBillingCap,
		},
		{
			// A stated billing limit needs no confirmation: the wording itself
			// is unambiguous.
			name: "spending cap without the ambiguous sentence",
			body: `{"error":{"message":"Your billing account has exceeded its monthly spending cap."}}`,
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
		{
			// The reset is stated as a moment of the day, not with the word
			// "daily". These used to fall through to unknown, which the worker
			// treats as "no information" and bans for its ordinary 429
			// cooldown -- a 30-second loop on a quota that clears at midnight.
			name: "quota that resets at midnight",
			body: `{"error":{"message":"You have exceeded your quota. Quota resets at midnight UTC."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			name: "quota that resets at 00:00",
			body: `{"error":{"message":"Token quota exhausted. Reset at 00:00 UTC."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			name: "quota available again tomorrow",
			body: `{"error":{"message":"Your quota is exhausted. Available again tomorrow."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// A reset stated in hours: long enough to be a day, not a window.
			name: "quota that resets in six hours",
			body: `{"error":{"message":"Daily quota exhausted. Resets in 6 hours."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// The hour boundary is exclusive on the window side: 3600s is a
			// reset, not a per-minute window. It is also the short half of the
			// daily band: an hour is what the worker's quota_allocation already
			// bans for, with a probe, so the stated hour is applied as stated
			// instead of becoming a twelve-hour daily bucket.
			name: "retry delay of exactly an hour in seconds",
			body: `{"error":{"message":"Quota exceeded. Retry after 3600s."}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			// Two hours is still the short half: quota_allocation's fixed hour
			// plus its probe re-checks a quota that clears in a couple of hours,
			// where daily_quota's twelve hours without a probe would sit out a
			// reset that is much sooner.
			name: "retry delay of two hours in seconds",
			body: `{"error":{"message":"Quota exceeded. Retry after 7200s."}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			// Six hours is the split: from here the reset is daily enough that
			// the worker's daily_quota (twelve hours, no probe) is the closer
			// bucket.
			name: "retry delay of six hours in seconds",
			body: `{"error":{"message":"Quota exceeded. Retry after 21600s."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// Past two days the body names no quota this classifier can ban for;
			// guessing a duration the provider never stated is what the
			// fail-safe unknown exists for.
			name: "retry delay of a week is not a daily quota",
			body: `{"error":{"message":"Quota exceeded. Retry after 604800s."}}`,
			want: ThrottleKindUnknown,
		},
		{
			// The band's upper bound is inclusive: two days is still a daily
			// reset.
			name: "retry delay of exactly two days",
			body: `{"error":{"message":"Quota exceeded. Retry after 172800s."}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			name: "retry delay a second past two days",
			body: `{"error":{"message":"Quota exceeded. Retry after 172801s."}}`,
			want: ThrottleKindUnknown,
		},
		{
			// "per day" here describes the plan's allowance; the stated 30s
			// window is when this failure actually clears. Filing it as a daily
			// quota would ban an ordinary window for hours.
			name: "plan allowance per day with a stated seconds window",
			body: `{"error":{"message":"Rate limit exceeded: your plan allows 10000 requests per day. Please retry in 30 seconds.","code":"rate_limit_exceeded"}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// The same allowance with no narrower window stated keeps its day.
			name: "plan allowance per day without a stated window",
			body: `{"error":{"message":"Rate limit exceeded: your plan allows 10000 requests per day.","code":"rate_limit_exceeded"}}`,
			want: ThrottleKindDailyQuota,
		},
		{
			// The code names the class; the message words it as "The model is
			// busy", which does not contain the marker "model busy". Matching
			// only the prose let the generic "throttl" branch (matching the code
			// itself) file the same answer as a per-minute window.
			name: "alibaba model busy, prose with an article",
			body: `{"code":"Throttling.ModelBusy","message":"The model is busy, please try again later.","request_id":"x"}`,
			want: ThrottleKindCapacity,
		},
		{
			name: "alibaba model busy, code only",
			body: `{"code":"Throttling.ModelBusy","message":"model busy"}`,
			want: ThrottleKindCapacity,
		},
		{
			// A reset worded as a short wait is a window: the reset wording and
			// the retry wording are read by the same matcher, so "resets in 30
			// minutes" is not silently unknown while "resets in 90 minutes" is
			// a reset. Before this, the sub-hour half of the reset wording was
			// read by neither matcher.
			name: "quota that resets in thirty minutes",
			body: `{"error":{"message":"Quota resets in 30 minutes."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			name: "quota available again in 45 minutes",
			body: `{"error":{"message":"Available again in 45 minutes."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// Ninety minutes is the short half of the daily band.
			name: "quota that resets in ninety minutes",
			body: `{"error":{"message":"Quota resets in 90 minutes."}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			// The plan's "per day" allowance beside a stated reset of thirty
			// minutes: the reset is the narrower fact and must win, or the
			// allowance buys a twelve-hour ban on a half-hour window.
			name: "plan allowance per day with a stated half-hour reset",
			body: `{"error":{"message":"Your plan allows 10000 requests per day. Quota resets in 30 minutes."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// A busy model that states a long wait is capacity, not a quota:
			// the duration says how long the model is expected to stay busy,
			// not how long the account's quota takes to reset. Filing it as
			// daily_quota would ban for twelve hours with no probe, when
			// capacity's own policy is fifteen seconds and a probe.
			name: "alibaba model busy that states a two-hour wait",
			body: `{"code":"Throttling.ModelBusy","message":"The model is busy. Retry after 2 hours."}`,
			want: ThrottleKindCapacity,
		},
		{
			// The same for a burst limiter: the stated wait is how long the
			// burst is expected to last, not a quota window.
			name: "alibaba burst rate that states a two-hour wait",
			body: `{"code":"Throttling.BurstRate","message":"Request rate increased too quickly. Retry after 2 hours."}`,
			want: ThrottleKindBurst,
		},
		{
			// "per hour" is a window narrower than a day: it must not be
			// promoted to a daily quota by a header a gateway set mechanically.
			name: "rate limit per hour with a daily header",
			body: `{"error":{"message":"Rate limit exceeded per hour."}}`,
			want: ThrottleKindPerMinute,
		},
		{
			// "per day" beside a stated reset of an hour or more: the reset is
			// the narrower, more specific fact and must decide the kind. Only
			// the sub-hour reset was handled before, so 90 minutes and 2 hours
			// still became a twelve-hour daily bucket on a tariff's allowance.
			name: "plan allowance per day with a stated ninety-minute reset",
			body: `{"error":{"message":"Your plan allows 10000 requests per day. Quota resets in 90 minutes."}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			name: "plan allowance per day with a stated two-hour reset",
			body: `{"error":{"message":"Your plan allows 10000 requests per day. Quota resets in 2 hours."}}`,
			want: ThrottleKindQuotaAllocation,
		},
		{
			// A busy model's stated wait is its expected recovery, not a quota,
			// whatever its length: a thirty-second one is still capacity, and
			// the sub-hour branch before it used to file it as a window.
			name: "alibaba model busy that states a thirty-second wait",
			body: `{"code":"Throttling.ModelBusy","message":"The model is busy. Retry after 30 seconds."}`,
			want: ThrottleKindCapacity,
		},
		{
			name: "alibaba burst rate that states a thirty-second wait",
			body: `{"code":"Throttling.BurstRate","message":"Request rate increased too quickly. Retry after 30 seconds."}`,
			want: ThrottleKindBurst,
		},
		{
			name: "alibaba model busy that states a ninety-second wait",
			body: `{"code":"Throttling.ModelBusy","message":"The model is busy. Retry after 90s."}`,
			want: ThrottleKindCapacity,
		},
		{
			// The billing branch runs before the long-reset branch: a monthly cap
			// with a stated 30-day retry is terminal, not a daily quota.
			name: "monthly cap with retry delay in days stays terminal",
			body: `{"error":{"message":"Monthly spending cap reached. Please retry in 30 days."}}`,
			want: ThrottleKindBillingCap,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, ClassifyThrottle(http.StatusTooManyRequests, []byte(tc.body)))
		})
	}
}

// The production body that made this rule change: a Gemini credential's
// ordinary rate-limit 429, worded with the sentence OpenAI uses for
// out-of-credits. 11 554 of these in two hours were filed as billing_cap --
// the kind whose worker rule is a day-long ban with no probe -- while the
// router served every one of those requests on another credential. It must
// read as no information, and the Retry-After beside it must make it the
// window it is.
func TestGeminiQuotaSentenceIsNotBilling(t *testing.T) {
	body := []byte(`{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details.","status":"RESOURCE_EXHAUSTED"}}`)

	assert.Equal(t, ThrottleKindUnknown, ClassifyThrottle(http.StatusTooManyRequests, body),
		"the sentence alone must not decide billing")
	assert.Equal(t, ThrottleKindPerMinute, ClassifyThrottleWithRetryAfter(http.StatusTooManyRequests, body, 30),
		"a 30s header makes it the window it is")

	// A daily-scoped Gemini quota keeps its day: the PerDay id is a reset, not
	// a payment problem.
	daily := []byte(`{"error":{"code":429,"message":"You exceeded your current quota. Please retry in 34.5s.","status":"RESOURCE_EXHAUSTED","details":[{"violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}`)
	assert.Equal(t, ThrottleKindDailyQuota, ClassifyThrottle(http.StatusTooManyRequests, daily))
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

// ClassifyThrottleWithRetryAfter promotes a body the vocabulary does not cover
// using the provider's own Retry-After: an HTML gateway page or a
// provider-specific JSON still says when it comes back through that header, and
// without it the worker applies its ordinary 30-second policy to a 12-hour
// reset. A body that named a kind is never overridden -- its own words are
// stronger evidence than a header a gateway may set mechanically.
func TestClassifyThrottleWithRetryAfter(t *testing.T) {
	tests := []struct {
		name       string
		body       string
		retryAfter int64
		want       ThrottleKind
	}{
		{
			name:       "unreadable body with a daily reset header",
			body:       `<html><body>429 Too Many Requests</body></html>`,
			retryAfter: 12 * 3600,
			want:       ThrottleKindDailyQuota,
		},
		{
			name:       "unreadable body with a window header",
			body:       `<html><body>429 Too Many Requests</body></html>`,
			retryAfter: 30,
			want:       ThrottleKindPerMinute,
		},
		{
			name:       "empty body with a daily reset header",
			body:       ``,
			retryAfter: 86400,
			want:       ThrottleKindDailyQuota,
		},
		{
			// The header is read in the same band the body's spans are: an hour
			// is the short half of the daily band, which the worker bans for an
			// hour WITH a probe -- so a stated hour is not turned into a
			// twelve-hour daily bucket.
			name:       "the hour boundary is the short half of the band",
			body:       `{}`,
			retryAfter: 3600,
			want:       ThrottleKindQuotaAllocation,
		},
		{
			name:       "a six-hour header is the daily half",
			body:       `{}`,
			retryAfter: 6 * 3600,
			want:       ThrottleKindDailyQuota,
		},
		{
			// An hourly limit is a quota, and per_minute's 30 seconds only
			// repeats the loop once an hour: a stated one-hour header moves it
			// into the short daily bucket, where the worker bans for an hour
			// and probes.
			name:       "hourly limit with a one-hour header",
			body:       `{"error":{"message":"Rate limit exceeded per hour."}}`,
			retryAfter: 3600,
			want:       ThrottleKindQuotaAllocation,
		},
		{
			name:       "hourly limit with a two-hour header",
			body:       `{"error":{"message":"Rate limit exceeded per hour."}}`,
			retryAfter: 7200,
			want:       ThrottleKindQuotaAllocation,
		},
		{
			// A gateway that stamps a flat twelve hours on every 429 must not
			// turn an hourly limit into a daily quota: past the split the
			// header is no longer the better evidence than "per hour" itself.
			name:       "hourly limit with a daily header stays a window",
			body:       `{"error":{"message":"Rate limit exceeded per hour."}}`,
			retryAfter: 43200,
			want:       ThrottleKindPerMinute,
		},
		{
			// A per-minute window stated outright is never overridden.
			name:       "per-minute limit with a one-hour header stays a window",
			body:       `{"error":{"message":"Rate limit exceeded per minute."}}`,
			retryAfter: 3600,
			want:       ThrottleKindPerMinute,
		},
		{
			// A generic "rate limit" body refined by a one-hour header: the
			// short half, because an hour is worth re-asking.
			name:       "generic body with a one-hour header",
			body:       `{"error":{"message":"Rate limit exceeded"}}`,
			retryAfter: 3600,
			want:       ThrottleKindQuotaAllocation,
		},
		{
			name:       "beyond two days stays unknown",
			body:       `{}`,
			retryAfter: 7 * 24 * 3600,
			want:       ThrottleKindUnknown,
		},
		{
			name:       "no header keeps unknown",
			body:       `{}`,
			retryAfter: 0,
			want:       ThrottleKindUnknown,
		},
		{
			// A body that named a kind keeps it: burst is the provider's own
			// classification, and a flat header must not turn it into a window.
			name:       "a stated kind is not overridden by the header",
			body:       `{"code":"Throttling.BurstRate","message":"Request rate increased too quickly."}`,
			retryAfter: 12 * 3600,
			want:       ThrottleKindBurst,
		},
		{
			name:       "a non-429 is never promoted",
			body:       `<html></html>`,
			retryAfter: 12 * 3600,
			want:       ThrottleKindUnknown,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			status := http.StatusTooManyRequests
			if tc.name == "a non-429 is never promoted" {
				status = http.StatusOK
			}
			assert.Equal(t, tc.want, ClassifyThrottleWithRetryAfter(status, []byte(tc.body), tc.retryAfter))
		})
	}
}

// The promotion is only applied through the exported entry point, and the
// attempt's history (Attempts.Throttle) must be written from that same call --
// see the proxy-side TestReportHealthRecordsTheSameKindOnTheAttempt, which is
// the test that pins the invariant across the two records. This one pins the
// entry point's own verdict on the body it is given.
func TestClassifyThrottleWithRetryAfterPromotesUnreadableBody(t *testing.T) {
	// A gateway's HTML page matches only the generic "too many requests"
	// wording, which says nothing about the window; the header is the evidence.
	html := []byte(`<html><body>429 Too Many Requests</body></html>`)
	if got := ClassifyThrottleWithRetryAfter(http.StatusTooManyRequests, html, 12*3600); got != ThrottleKindDailyQuota {
		t.Fatalf("the event's kind must be the promoted one, got %q", got)
	}
	if got := ClassifyThrottle(http.StatusTooManyRequests, html); got != ThrottleKindPerMinute {
		t.Fatalf("the body-only verdict is the generic window, got %q", got)
	}
	// A body that names nothing at all stays unknown without the header: the
	// promotion is the caller's decision, not something the body classifier
	// guesses.
	empty := []byte(`{}`)
	if got := ClassifyThrottle(http.StatusTooManyRequests, empty); got != ThrottleKindUnknown {
		t.Fatalf("the body-only verdict must not guess, got %q", got)
	}
	if got := ClassifyThrottleWithRetryAfter(http.StatusTooManyRequests, empty, 12*3600); got != ThrottleKindDailyQuota {
		t.Fatalf("an unreadable body with a stated reset is promoted, got %q", got)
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
