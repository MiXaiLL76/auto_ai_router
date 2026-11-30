package upstreamerror

import (
	"net/http"
	"strings"
)

// ThrottleKind names the kind of failure behind a provider's 429.
//
// A 429 is one HTTP status for reasons that need opposite reactions:
//
//   - "wait 36 seconds" (a per-minute window, Gemini's RetryInfo says so
//     explicitly);
//   - "wait until tomorrow" (Bedrock's "Too many tokens per day");
//   - "pay us" (AI Studio's "monthly spending cap", OpenAI's
//     insufficient_quota out of credits);
//   - "scale your requests more smoothly" (Alibaba's Throttling.BurstRate);
//   - "the model is busy" (Moonshot's engine_overloaded_error).
//
// The router itself only relays the 429: every one of those becomes the same
// Retry-After and the same message to the client. The kind is what lets the
// health worker pick a ban (30 seconds for a window, hours for a quota)
// instead of treating a monthly cap as if it cleared in half a minute, so it
// is published beside the status in the account event (the worker's input)
// and never inferred from the status alone.
//
// The values are a fixed, lowercase vocabulary: the worker matches them as
// strings and a typo must not silently become a new, unknown class, so they
// are constants here (ThrottleKind) rather than free text.
type ThrottleKind string

const (
	// ThrottleKindUnknown: the body says nothing a rule recognizes. The
	// worker must fall back to its ordinary 429 policy -- this is the
	// fail-safe value, not an error, and an empty body (a 429 relayed
	// without one, an attempt that timed out) is always this.
	ThrottleKindUnknown ThrottleKind = "unknown"
	// ThrottleKindBurst: a very short-term burst limiter ("Request rate
	// increased too quickly", "Throttling.BurstRate", requests per second).
	ThrottleKindBurst ThrottleKind = "burst"
	// ThrottleKindPerMinute: the ordinary per-minute RPM/TPM window -- the
	// default 429, and what a generic "rate limit exceeded" means.
	ThrottleKindPerMinute ThrottleKind = "per_minute"
	// ThrottleKindQuotaAllocation: a quota allocation smaller than the
	// nominal one is exhausted (Alibaba's "Allocated quota exceeded ...
	// #token-limit", insufficient_quota). It usually clears with the window,
	// but the limit belongs to the account's configuration, not to the
	// request rate, so a bare per-minute ban can hammer it forever.
	ThrottleKindQuotaAllocation ThrottleKind = "quota_allocation"
	// ThrottleKindDailyQuota: the failure resets on a daily boundary
	// ("Too many tokens per day"). A 30-second ban does nothing for it.
	ThrottleKindDailyQuota ThrottleKind = "daily_quota"
	// ThrottleKindBillingCap: the account cannot pay for more (monthly
	// spending cap, out of credits). No retry helps; a human must act.
	ThrottleKindBillingCap ThrottleKind = "billing_cap"
	// ThrottleKindCapacity: the provider is admitting no work at all right
	// now ("engine is currently overloaded", "Model busy"). Not the
	// credential's fault and not its quota either.
	ThrottleKindCapacity ThrottleKind = "capacity"
)

// String returns the wire value.
func (k ThrottleKind) String() string { return string(k) }

// ClassifyThrottle reads a provider's 429 body and returns the kind of
// throttling it describes -- ThrottleKindUnknown for any other status, for an
// empty body, and for a body no rule recognizes.
//
// The rules are matched against the provider's own words and codes, read the
// same way every other classifier in this package reads them (see
// providerErrorInfoFromBody), plus the raw body itself: Alibaba puts its code
// at the TOP level beside "message" ({"code":"Throttling.BurstRate",...}),
// and Bedrock's daily-quota body is the bare {"message":"Too many tokens per
// day..."} with no error object and no __type at all -- a classifier that
// only looked inside "error" would miss the two shapes that dominate
// production.
//
// The order of the checks is significant and not alphabetical:
//
//  1. A daily window is the most specific reset and wins outright: a body
//     that says "per day" cannot mean "retry in 36 seconds".
//  2. A burst limiter next: Alibaba states it with a code and a message that
//     never says "rate limit" ("scale requests more smoothly"), so the
//     generic branch below would file it as a per-minute window.
//  3. A quota allocation before the generic branches: its message also says
//     "quota", which the billing branch would otherwise claim.
//  4. Explicit per-minute evidence (a stated window, a retry delay,
//     limit_requests) BEFORE billing, because Gemini's per-minute 429 opens
//     with the same "You exceeded your current quota, please check your plan
//     and billing details" sentence that OpenAI uses for "you are out of
//     credits" -- only the per-minute quotaId/RetryInfo beside it tells the
//     two apart.
//  5. Billing, then capacity, then the generic "rate limit" wording.
func ClassifyThrottle(statusCode int, body []byte) ThrottleKind {
	if statusCode != http.StatusTooManyRequests {
		return ThrottleKindUnknown
	}
	text := throttleText(body)
	if text == "" {
		return ThrottleKindUnknown
	}

	switch {
	case hasSignal(text,
		"too many tokens per day",
		"per day",
		"perday",
		"daily quota",
		"daily limit"):
		return ThrottleKindDailyQuota

	case hasSignal(text,
		"throttling.burstrate",
		"burst",
		"increased too quickly",
		"per second"):
		return ThrottleKindBurst

	case hasSignal(text,
		"allocated quota exceeded",
		"allocated quota",
		"token-limit"):
		return ThrottleKindQuotaAllocation

	case hasSignal(text,
		"limit_requests",
		"per minute",
		"perminute",
		"retrydelay",
		"retry in ",
		"try again in ",
		"requests rate limit"):
		return ThrottleKindPerMinute

	case hasSignal(text,
		"monthly spending cap",
		"spending cap",
		"billing hard limit",
		"insufficient_quota",
		"exceeded your current quota",
		"out of credits",
		"credit balance"):
		return ThrottleKindBillingCap

	case hasSignal(text,
		"overloaded",
		"model busy",
		"at capacity",
		"too many concurrent",
		"server is busy"):
		return ThrottleKindCapacity

	case hasSignal(text,
		"rate limit",
		"too many requests",
		"throttl"):
		return ThrottleKindPerMinute
	}
	return ThrottleKindUnknown
}

// throttleText is the lowercased haystack the markers above are matched
// against: the provider's structured signals and codes, plus the raw body
// (bounded the same way the body reader bounds it). The raw copy carries the
// shapes the structured reader does not descend into -- a top-level code, a
// prose or XML body -- without giving them a separate parser.
func throttleText(body []byte) string {
	info := providerErrorInfoFromBody(body)

	var b strings.Builder
	for _, signal := range info.Signals {
		b.WriteString(signal)
		b.WriteByte(' ')
	}
	for _, code := range info.Codes {
		b.WriteString(code)
		b.WriteByte(' ')
	}
	if len(body) > maxProviderErrorSignalBytes {
		body = body[:maxProviderErrorSignalBytes]
	}
	b.Write(body)
	return strings.ToLower(b.String())
}
