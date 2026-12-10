package upstreamerror

import (
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"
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
	// nominal one is exhausted (Alibaba's "Allocated quota exceeded",
	// watsonx's account/project "token_quota_reached"). It usually clears
	// with the window, but the limit belongs to the account's configuration,
	// not to the request rate, so a bare per-minute ban can hammer it forever.
	// OpenAI's insufficient_quota is NOT this: it means the account is out of
	// credits (ThrottleKindBillingCap), while Alibaba states the same code
	// beside "Allocated quota exceeded" and is caught by that message first.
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
// URLs are stripped before anything is matched. A provider's message links to
// its own quota documentation as a matter of course, and a URL path may carry
// a word that names a window (".../quotas/daily") without the failure being
// about that window at all.
//
// After the URLs are gone, the separators a code uses are collapsed to spaces
// in the curated fields (message, signals, codes): a body may carry only
// "rate_limit_exceeded" with no message at all, and the prose markers below are
// written with spaces. Doing it after the URL strip matters -- a host name is
// full of hyphens, and folding them first would break the URL matcher. The raw
// body is deliberately NOT folded: an unrelated JSON key that happens to spell
// a marker ("credit_balance_warning_threshold") is not the cause of this 429,
// and folding the whole body let such a key hijack the class.
//
// The order of the checks is significant and not alphabetical:
//
//  1. Explicit per-minute markers first: a stated window ("per minute",
//     limit_requests). A fact the provider stated beats a word that may only
//     be part of a doc link -- and it is what keeps Gemini's per-minute 429,
//     which opens with the same "You exceeded your current quota, please
//     check your plan and billing details" sentence OpenAI uses for "out of
//     credits", a window. Its quotaId carries "PerMinute", so it lands here
//     without relying on the retry delay.
//  2. A quota allocation, before the day phrases: Alibaba names the class
//     outright ("Allocated quota exceeded"), while "per day" can just as well
//     describe the plan's allowance ("your plan allows 10000 requests per
//     day") as the window the allocation resets in. The explicit class marker
//     is the stronger fact; checking the day phrase first filed such a body as
//     daily_quota, and the worker then waited for a reset the allocation does
//     not have. The Gemini PerDay body carries no allocation marker, so it
//     still lands on the daily branch below.
//  3. A daily window: "daily quota"/"daily limit"/"daily token"/"too many
//     tokens per day", a reset stated as a moment of the day or in hours/days
//     ("resets at midnight UTC", "resets in 6 hours", "available again
//     tomorrow"), or the PerDay quota id a Vertex body carries -- never the bare
//     word "daily" (a URL path such as ".../daily" is not a reset window). The
//     weaker "per day" is honored only when nothing narrower is stated.
//     This runs BEFORE the retry delay: a free-tier daily 429 can state "retry
//     in 34s" beside a PerDay quota id, and a 30-second ban on a quota that
//     resets in a day is the exact failure this classifier exists to prevent.
//  4. An account/project token quota that is not day-scoped: IBM watsonx's
//     "token_quota_reached". It runs after the day branch so a body that says
//     "daily token quota" keeps its reset window instead of taking the shorter
//     allocation ban.
//  5. Unambiguous billing, before the retry delay: "monthly spending cap ...
//     retry in 30s" is a terminal state, and a 30-second ban would only delay
//     the human action the cap needs. The ambiguous "exceeded your current
//     quota" wording is deliberately NOT here -- Gemini uses the same sentence
//     for its per-minute quota, and its RetryInfo is what makes that a window.
//  6. A retry delay stated in seconds or minutes, under an hour: a window.
//     "retry in 30 days" or "12h" states the opposite and falls through. Its
//     sibling, checked right after it, is a stated reset of an hour or more and
//     under two days ("resets in 6 hours", "available in 24h", "retry after
//     3600s"): long enough not to be a window, short enough to be a daily reset.
//     It runs after the billing branch so a terminal cap keeps its own kind, and
//     after the window above so a stated seconds window is never read as a day.
//  7. The ambiguous quota wording, after the delay, and only with a billing
//     marker beside it: OpenAI's out-of-credits body says "exceeded your
//     current quota", but so does Gemini's ordinary rate limit. The sentence
//     alone is no information -- production filed 11 554 Gemini rate-limit
//     429s as billing_cap on it -- so it decides billing only when the body
//     also carries insufficient_quota, a spending cap, out of credits or a
//     credit balance.
//  8. A burst limiter: Alibaba states it with a code and a message that never
//     says "rate limit" ("scale requests more smoothly"), so the generic
//     branch below would file it as a per-minute window.
//  9. Capacity (by code first: Throttling.ModelBusy), then the generic
//     "rate limit" wording.
//
// A body with no recognizable marker is unknown -- the fail-safe value, which
// the worker reads as "no information" and bans for its ordinary 429 cooldown.
// Callers that have the provider's Retry-After header may promote such a body
// with ClassifyThrottleWithRetryAfter rather than guess here.
func ClassifyThrottle(statusCode int, body []byte) ThrottleKind {
	if statusCode != http.StatusTooManyRequests {
		return ThrottleKindUnknown
	}
	// Parse the body once: both haystacks are views of the same reading, and
	// re-parsing it for each was measurable on the hot path.
	return classifyThrottleInfo(providerErrorInfoFromBody(body), body)
}

// ClassifyThrottleWithRetryAfter is ClassifyThrottle with the provider's
// Retry-After header as a second signal. The header is the provider stating
// when it will accept work again, and it is the one signal a 429 usually
// carries even when the body is an HTML gateway page or a JSON the vocabulary
// does not cover.
//
// The header refines two weak readings, and never a strong one:
//
//   - unknown: the body named nothing. A stated reset of an hour or more is a
//     long ban, split by length into the worker's quota_allocation (an hour,
//     with a probe) or daily_quota (twelve hours, no probe); a stated 30s
//     becomes per_minute. Past two days it stays unknown, where the worker's
//     fail-safe policy applies rather than a guessed duration.
//   - a GENERIC per_minute: the body matched only the catch-all "rate limit" /
//     "too many requests" wording (an HTML gateway page does), which says
//     nothing about the window. A stated reset of an hour or more is then the
//     better evidence and makes it a long ban -- otherwise a 12-hour reset
//     announced through the header would be banned for half a minute forever.
//
// Everything else keeps the body's own verdict: a body that names a window, a
// kind, or a terminal state is the provider's own words, and they beat a header
// it may set mechanically (a gateway answering "rate limit exceeded" with a flat
// 60s). "Per minute" and "per hour" stated outright therefore stay per_minute
// even beside a long header -- the body is more specific than the header.
func ClassifyThrottleWithRetryAfter(statusCode int, body []byte, retryAfterSeconds int64) ThrottleKind {
	if statusCode != http.StatusTooManyRequests {
		return ThrottleKindUnknown
	}
	return classifyThrottleInfoWithRetryAfter(providerErrorInfoFromBody(body), body, retryAfterSeconds)
}

// classifyThrottleInfoWithRetryAfter is the promotion proper: the body's own
// verdict, refined by the header only where the body is weak. It takes the
// already-parsed info so a caller that also wants the provider's code and
// message (the attempt's history) reuses one parse for both.
//
// A variant that returns the code and message beside the kind belongs with the
// ThrottleDetail type (the branch that adds it), and it must call THIS function
// for its kind rather than classifyThrottleInfo: the attempt's history and the
// worker's event are two records of one 429, and a promotion applied to only one
// of them leaves exactly the 429s it exists for reading "unknown" on the other
// side.
func classifyThrottleInfoWithRetryAfter(info ProviderErrorInfo, body []byte, retryAfterSeconds int64) ThrottleKind {
	kind := classifyThrottleInfo(info, body)
	switch kind {
	case ThrottleKindUnknown:
		// falls through to the promotion below
	case ThrottleKindPerMinute:
		text := throttleText(info, body)
		message := throttleMessageText(info)
		// A body that names a per-minute or per-second window keeps it: the
		// header is weaker evidence than the provider's own wording.
		if hasStatedSubHourWindow(text, message) {
			return kind
		}
		// An hourly limit is a quota, and per_minute's 30 seconds only repeats
		// the loop once an hour. The header decides which long bucket it lands
		// in -- but only up to the daily split: a gateway that stamps a flat 12h
		// on every 429 must not turn an hourly limit into a daily quota.
		if hasStatedHourlyWindow(text, message) {
			if span, ok := retryAfterSpan(retryAfterSeconds); ok && span < dailyBandSplitSeconds {
				return resetKindForSpan(span)
			}
			return kind
		}
		if span, ok := retryAfterSpan(retryAfterSeconds); ok {
			return resetKindForSpan(span)
		}
		return kind
	default:
		return kind
	}
	if span, ok := retryAfterSpan(retryAfterSeconds); ok {
		return resetKindForSpan(span)
	}
	if retryAfterSeconds > 0 && retryAfterSeconds < shortRetryDelayMaxSeconds {
		return ThrottleKindPerMinute
	}
	return kind
}

// retryAfterSpan reports the Retry-After value as a reset span, in the band the
// longer-than-a-window side covers. The header is seconds by definition (the
// HTTP-date form is normalised by httputil.RetryAfterSeconds), so this is the
// same band the body's spans are read in.
func retryAfterSpan(retryAfterSeconds int64) (float64, bool) {
	if retryAfterSeconds < shortRetryDelayMaxSeconds || retryAfterSeconds > longResetSpanMaxSeconds {
		return 0, false
	}
	return float64(retryAfterSeconds), true
}

// dailyBandSplitSeconds is where a stated reset stops being the worker's
// quota_allocation (an hour, with a probe) and becomes its daily_quota (twelve
// hours, no probe). The worker's durations are fixed per kind and it ignores
// Retry-After beside a kind's own ban_duration, so a span cannot be applied as
// stated: the honest thing is to pick the bucket whose fixed duration is
// closest and whose probe policy matches. Six hours sits between the two
// (1h and 12h) and keeps every sub-six-hour reset probed, because a quota that
// clears in a couple of hours is worth rechecking -- a daily one resets with the
// clock and does not answer a probe.
const dailyBandSplitSeconds = 6 * 3600

// resetKindForSpan maps a stated reset span onto the worker's kind vocabulary.
// A span in [1h, 6h) is quota_allocation: its rule is an hour with a probe, so
// a 2-hour reset is re-asked rather than sat out. [6h, 48h] is daily_quota: its
// rule is twelve hours and no probe, which fits a reset that only clears once a
// day better than an hour-long ban with a probe every fifteen seconds would.
//
// Both are approximations of a duration the worker cannot receive -- the
// vocabulary has no "ban for exactly the stated span" kind. The split keeps the
// error small in both directions: the worst over-ban inside a bucket is under
// the bucket's own duration, where a single 12h bucket would have multiplied a
// stated hour by twelve.
func resetKindForSpan(span float64) ThrottleKind {
	if span < dailyBandSplitSeconds {
		return ThrottleKindQuotaAllocation
	}
	return ThrottleKindDailyQuota
}

// ThrottleDetail is the router's full reading of a provider's 429: the kind
// that decides the ban, and the provider's own code and message.
//
// The kind is a fixed vocabulary the worker matches on; the code and message
// are evidence, kept as the provider wrote them. They exist because the kind
// is lossy: "per_minute" does not say whether the provider called it
// "rate_limit_exceeded" or "Throttling.BurstRate", and when a limit reaches a
// client on a request whose body was not kept, the provider's own words are
// the only way to tell what happened. The attempt's history keeps them beside
// the kind (air.attempts.throttle_code/throttle_message).
type ThrottleDetail struct {
	Kind    ThrottleKind
	Code    string
	Message string
}

// maxThrottleMessageBytes bounds the message kept on an attempt. The body may
// be a whole JSON dump; the history column is for a human reading one row, not
// a copy of raw_bodies.
const maxThrottleMessageBytes = 1024

// ClassifyThrottleDetail is ClassifyThrottle plus the provider's own code and
// message from the same parse. A non-429 has no detail: its kind is unknown
// and both strings are empty (the caller records detail only for a 429, but
// an empty answer is the only honest one here).
//
// maskMessage replaces the provider's own message with a kind-shaped stand-in.
// It exists because this message is published to the spend event and a durable
// ClickHouse column -- sinks broader than the admin page -- so a provider whose
// error body may echo the caller's own credential (CometAPI, ProMan: what
// shouldMaskUpstreamErrors exists for) must not have its text leave this
// function either. The code is kept: it is a short machine token, not free text.
// envelopeThrottleCodes are the words a provider uses to say "this is an
// error", not to name it: Anthropic's body opens with a top-level
// {"type":"error"} around the real error object. A body whose only code is
// one of them reports no code rather than a word that names nothing.
var envelopeThrottleCodes = map[string]bool{
	"error":          true,
	"error_response": true,
	"errorresponse":  true,
}

// lastThrottleCode is the provider's own code for the failure: the LAST
// code-shaped value its body carried, which is the most specific one. The
// signals reader walks the body outside in (a wrapper's "type":"error" first,
// then the error object's own "type"/"code"), so the first value is often the
// envelope and the last is the one that names the failure: Anthropic's
// ["error", "rate_limit_error"], DeepInfra's ["invalid_request_error",
// "engine_overloaded"]. A body with no code-shaped field reports nothing --
// the message still says what happened, and the kind still decides the ban.
func lastThrottleCode(codes []string) string {
	for i := len(codes) - 1; i >= 0; i-- {
		code := strings.TrimSpace(codes[i])
		if code == "" || envelopeThrottleCodes[strings.ToLower(code)] {
			continue
		}
		return code
	}
	return ""
}

// truncateThrottleMessage cuts the message to the history bound on a rune
// boundary: a byte cut could leave half a UTF-8 sequence, and the column is
// read as text.
func truncateThrottleMessage(message string) string {
	if len(message) <= maxThrottleMessageBytes {
		return message
	}
	cut := maxThrottleMessageBytes
	for cut > 0 && !utf8.RuneStart(message[cut]) {
		cut--
	}
	return message[:cut]
}

// ClassifyThrottleDetail is ClassifyThrottle plus the provider's own code and
// message from the same parse. A non-429 has no detail: its kind is unknown
// and both strings are empty (the caller records detail only for a 429, but an
// empty answer is the only honest one here).
//
// maskMessage replaces the provider's own message with a kind-shaped stand-in.
// The message is published to the spend event and a durable ClickHouse column
// -- sinks broader than the admin page -- so a provider whose error body may
// echo the caller's own credential (CometAPI, ProMan: what
// shouldMaskUpstreamErrors exists for) must not have its text leave this
// function. The code is kept: it is a short machine token, not free text.
func ClassifyThrottleDetail(statusCode int, body []byte, maskMessage bool) ThrottleDetail {
	if statusCode != http.StatusTooManyRequests {
		return ThrottleDetail{Kind: ThrottleKindUnknown}
	}
	info := providerErrorInfoFromBody(body)
	return throttleDetailFromInfo(info, maskMessage, classifyThrottleInfo(info, body))
}

// ClassifyThrottleDetailWithRetryAfter is ClassifyThrottleDetail with the
// provider's Retry-After: the kind is the promoted one, so the attempt's
// history and the worker's event agree for the 429s the promotion exists for.
// A detail path that classified the body alone would record "unknown" on the
// attempt while the event carried the promoted kind.
func ClassifyThrottleDetailWithRetryAfter(statusCode int, body []byte, retryAfterSeconds int64, maskMessage bool) ThrottleDetail {
	if statusCode != http.StatusTooManyRequests {
		return ThrottleDetail{Kind: ThrottleKindUnknown}
	}
	info := providerErrorInfoFromBody(body)
	return throttleDetailFromInfo(info, maskMessage,
		classifyThrottleInfoWithRetryAfter(info, body, retryAfterSeconds))
}

// throttleDetailFromInfo assembles one reading from an already-parsed body: the
// caller decides the kind (promoted or not) and this adds the provider's own
// code and a message that is masked when the credential's body may echo.
func throttleDetailFromInfo(info ProviderErrorInfo, maskMessage bool, kind ThrottleKind) ThrottleDetail {
	message := truncateThrottleMessage(info.ProviderMessage)
	if maskMessage {
		// The same substitution the log and the spend event already make for
		// these providers: keep what the failure was, drop the free text.
		message = "429 " + kind.String()
		if kind == ThrottleKindUnknown {
			message = ""
		}
	}
	return ThrottleDetail{
		Kind:    kind,
		Code:    lastThrottleCode(info.Codes),
		Message: message,
	}
}

// classifyThrottleInfo is the classifier proper: the exported entry points
// differ only in the promotion they add beside the kind, and both parse the
// body once and hand the result here.
func classifyThrottleInfo(info ProviderErrorInfo, body []byte) ThrottleKind {
	text := throttleText(info, body)
	if text == "" {
		return ThrottleKindUnknown
	}
	message := throttleMessageText(info)

	// 1. A stated per-minute window. The quotaId a body carries ("...PerMinute")
	// is the same fact as the wording, so it is matched here too.
	if hasSignal(text,
		"limit requests",
		"per minute",
		"perminute",
		"requests rate limit") {
		return ThrottleKindPerMinute
	}

	// 2. A quota allocation, before the day phrases: Alibaba names the class
	// outright ("Allocated quota exceeded"), while "per day" can just as well
	// describe the plan's allowance ("your plan allows 10000 requests per
	// day") as the window the allocation resets in. The explicit class marker
	// is the stronger fact; checking the day phrase first filed such a body as
	// daily_quota, and the worker then waited for a reset the allocation does
	// not have. The Gemini PerDay body carries no allocation marker, so it
	// still lands on the daily branch below.
	if hasSignal(text,
		"allocated quota exceeded",
		"allocated quota") {
		return ThrottleKindQuotaAllocation
	}

	// 3. A daily window, from the message and the codes -- the raw body is
	// included for the PerDay quota id, with its URLs already stripped. Before
	// the retry delay on purpose: see the comment above. "daily token" is here
	// so "daily token quota reached" lands on the day branch, not on the
	// account-quota branch below.
	//
	// "per day" is the weakest of these markers: "your plan allows 10000
	// requests per day. Please retry in 30 seconds" describes the tariff, not
	// the reset, and filing it as daily_quota bans an ordinary window for
	// hours. It is honored only when the body states no narrower window; the
	// explicit markers (daily quota/limit/token, "too many tokens per day") are
	// the provider naming a day outright and always win.
	if hasSignal(message, "too many tokens per day", "perday", "daily quota", "daily limit", "daily token") ||
		hasSignal(text, "perday", "too many tokens per day", "daily token") ||
		(hasSignal(message, "per day") && !hasStatedSubHourWindow(text, message) && !hasSpannedReset(text)) {
		return ThrottleKindDailyQuota
	}

	// 3a. A reset stated as a moment of the day rather than with the word
	// "daily": "Quota resets at midnight UTC", "reset at 00:00", "available
	// again tomorrow". These are the wordings a provider uses when it does not
	// call its own quota "daily"; without this they fell through to unknown,
	// which the worker treats as "no information" and bans for its ordinary 429
	// cooldown -- the exact 30-second loop step 3 exists to prevent. A stated
	// moment is unambiguous (a per-minute window is never "at midnight"), so it
	// needs no delay check beside it.
	if hasSignal(message,
		"resets at midnight",
		"reset at midnight",
		"resets at 00:00",
		"reset at 00:00",
		"resets tomorrow",
		"reset tomorrow",
		"available again tomorrow",
		"available again next day") {
		return ThrottleKindDailyQuota
	}

	// 4. An account/project token quota that is not day-scoped: IBM watsonx
	// states it as the code "token_quota_reached" (the raw body keeps the
	// spelling; the curated text folds it, so match the code form there) and
	// as "Token quota for the account or project has been reached". This runs
	// after the day branch so a daily-reset body keeps its reset window.
	if hasSignal(text, "token_quota_reached") ||
		hasSignal(message, "token quota for the account", "token quota for the project") {
		return ThrottleKindQuotaAllocation
	}

	// 5. Unambiguous billing, before the retry delay: a body that states a
	// spending cap or an empty balance is terminal even if it also says "retry
	// in 30s", and a 30-second ban would only delay the human action it needs.
	// The ambiguous "exceeded your current quota" wording is NOT here: Gemini
	// uses the same sentence for its per-minute quota, and its RetryInfo beside
	// it is what makes that a window (step 1 catches the explicit per-minute
	// markers; the delay below is the fallback for the rest).
	if hasSignal(text,
		"monthly spending cap",
		"spending cap",
		"billing hard limit",
		"insufficient quota",
		"out of credits",
		"credit balance") {
		return ThrottleKindBillingCap
	}

	// 6. A burst limiter or a busy model, BEFORE any duration: these name the
	// REASON, and the duration beside them is how long that reason is expected
	// to last, not a quota window. A busy model that says "Retry after 2 hours"
	// is capacity, not a daily quota -- filing it as one would ban the account
	// for 12h with no probe, when capacity's own policy is 15 seconds and a
	// probe -- and one that says "Retry after 30 seconds" is still capacity, not
	// a per-minute window. Alibaba states the class by code
	// (Throttling.ModelBusy, Throttling.BurstRate); its prose is unreliable
	// ("The model is busy" does not contain the marker "model busy"), which is
	// why the codes are here.
	if kind, ok := burstOrCapacity(text); ok {
		return kind
	}

	// 7. A retry delay stated in seconds or minutes and under an hour: a window.
	if hasShortRetryDelay(text) {
		return ThrottleKindPerMinute
	}

	// 6b. A stated reset of an hour or more and under two days: "resets in 6
	// hours", "available in 24h", "retry after 3600s". Long enough not to be a
	// window, short enough to be a daily reset. Runs AFTER the billing branch so
	// "Monthly spending cap ... retry in 30 days" stays terminal, after the
	// short-delay branch so a stated seconds window is never read as a day, and
	// after burst/capacity so their stated duration does not turn them into a
	// quota.
	if span, ok := spannedReset(text); ok {
		return resetKindForSpan(span)
	}

	// 7. The ambiguous quota wording, after the delay: OpenAI's out-of-credits
	// body says it, but so does Gemini's per-minute quota.
	//
	// "exceeded your current quota" alone is NOT billing: production carried a
	// Gemini credential whose ordinary rate-limit 429s said exactly this and
	// nothing else -- 11 554 of them in two hours, every one of them a retry the
	// router then served on another credential. Filing those as billing_cap is
	// the most expensive misread in the vocabulary: the worker's rule for it is
	// a day-long ban with no probe, so one false hit takes a working credential
	// out of rotation for a day.
	//
	// So the sentence decides only when the body also carries an unambiguous
	// billing marker -- OpenAI's "insufficient_quota" code, the words step 5
	// catches (a spending cap, out of credits, an empty balance), or a stated
	// billing limit. Without one it falls through to the generic rate-limit
	// branch below, which is the honest reading of a body that says "quota"
	// and nothing about paying.
	if hasSignal(text, "exceeded your current quota") && hasBillingConfirmation(text) {
		return ThrottleKindBillingCap
	}

	if hasSignal(text,
		"rate limit",
		"too many requests",
		"throttl") {
		return ThrottleKindPerMinute
	}
	return ThrottleKindUnknown
}

// shortRetryDelayRe finds a retry delay the provider stated in seconds or
// minutes, in either the wording ("retry in 36.011686672s", "retry in 45
// seconds", "retry in 2 minutes") or the Gemini RetryInfo field
// ("retryDelay":"36s", "retryDelay":"2m"). The unit is part of the match on
// purpose: "30 days" and "12h" are not per-minute windows, and treating them
// as one is how a monthly cap ended up with a 30-second ban. Spelled-out units
// count because providers write prose as often as they emit a code: "retry in
// 45 seconds" is the same window as "retry in 45s", and without it a daily word
// elsewhere in the body claimed the message.
//
// The duration is captured as a sequence of components so a compound value
// ("1m30s", "1 minute 30 seconds") is summed rather than missed. The trailing
// letter check is done in hasShortRetryDelay, not in the pattern: RE2 has no
// lookahead, and the unit in "1m30s" is followed by a digit, so a word
// boundary would miss the very shape this exists for. "wait 60 seconds" counts
// too -- a body that names the wait instead of the retry is the same window.
// The retrydelay field needs a non-letter before it so an unrelated key such as
// "exampleRetryDelay" is not read as the provider's instruction.
var statedSpanRe = regexp.MustCompile(`(?i)(?:retry in |retry after |\bwait |(?:^|[^a-z])retrydelay"?\s*:?\s*"?|resets? in |reset in |available again in |available in |comes? back in |back in )((?:\d+(?:\.\d+)?\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|s|m|h|d)\s*)+)`)

// burstOrCapacity reads the markers that name a burst limiter or a busy model.
// The provider's own code is the stronger evidence: Alibaba's
// Throttling.ModelBusy names a busy model with a dot, and its message reads
// "The model is busy" -- which does not contain the marker "model busy".
// Matching only the prose let the generic "throttl" branch (which matches the
// code itself) file the same answer as a per-minute window.
//
// "burst" alone is not a marker: it is a word a provider's brand or a
// documentation URL may carry, and the one code that names it
// (Throttling.BurstRate) is matched exactly.
func burstOrCapacity(text string) (ThrottleKind, bool) {
	if hasSignal(text,
		"throttling.burstrate",
		"burst rate",
		"burst limit",
		"increased too quickly",
		"per second") {
		return ThrottleKindBurst, true
	}
	if hasSignal(text,
		"throttling.modelbusy",
		"throttling.modelbusyexception",
		"engine_overloaded",
		"engineoverloaded",
		"overloaded",
		"model busy",
		"model is busy",
		"at capacity",
		"too many concurrent",
		"server is busy") {
		return ThrottleKindCapacity, true
	}
	return ThrottleKindUnknown, false
}

// shortRetryDelayRe is statedSpanRe restricted to the sub-hour side by its
// caller: the regex itself covers every unit, because a body that says
// "resets in 90 minutes" and one that says "resets in 30 minutes" differ only
// in the number -- the wording is identical, and two matchers for one wording
// is how "resets in 30 minutes" came to be ignored entirely (the short matcher
// knew only "retry in", the long one only "resets in", so the short half of
// the reset wording was read by neither).
var shortRetryDelayRe = statedSpanRe

// spanUnitRe splits one captured span into its parts. It covers both the short
// units and the long ones (hours, days), so every matcher shares one summer.
var spanUnitRe = regexp.MustCompile(`(?i)(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|s|m|h|d)`)

// shortRetryDelayMaxSeconds is the longest retry delay that still reads as a
// per-minute window. An hour is the ceiling: a provider that says "retry in
// 3600s" is naming a daily reset, not a window that clears while the client
// keeps retrying.
const shortRetryDelayMaxSeconds = 3600

// longResetSpanMaxSeconds is the longest stated span that still reads as a
// daily reset. Two days leaves room for a body that rounds "24 hours" up or
// counts a timezone shift; a weekly or monthly window (168h and beyond) is not
// a daily quota, and guessing one would hand the worker a duration the provider
// never stated.
const longResetSpanMaxSeconds = 48 * 3600

func hasShortRetryDelay(text string) bool {
	for _, total := range statedSpanSeconds(text, shortRetryDelayRe) {
		if total > 0 && total < shortRetryDelayMaxSeconds {
			return true
		}
	}
	return false
}

// hasBillingConfirmation reports whether the body carries evidence beyond the
// ambiguous "exceeded your current quota" sentence that the account cannot pay.
// The sentence alone is shared by OpenAI (out of credits) and Gemini (an
// ordinary per-minute quota), so it decides billing only with one of these
// markers beside it.
func hasBillingConfirmation(text string) bool {
	// "billing" is deliberately NOT a marker: it is a word the ambiguous
	// sentence itself carries ("...please check your plan and billing
	// details"), so matching it would confirm the very sentence it is meant to
	// confirm. Production had exactly that -- a Gemini credential whose
	// ordinary rate-limit 429s said only that sentence and were filed as
	// billing_cap.
	return hasSignal(text,
		"insufficient_quota", // OpenAI's code for out-of-credits
		"spending cap",       // a cap a person set, in the words step 5 takes
		"billing hard limit",
		"out of credits",
		"credit balance",
		"payment required",
	)
}

// hasStatedSubHourWindow reports whether the body states a window narrower than
// an hour: an explicit per-minute/per-second marker, or a stated span under 60
// minutes. It keeps "your plan allows N per day. Please retry in 30 seconds" a
// per-minute window -- the "per day" there describes the tariff's allowance,
// while the delay says when this failure actually clears.
//
// "per hour" is deliberately NOT here: an hourly limit is a real quota that a
// one-hour ban with a probe (quota_allocation) fits, where per_minute's 30
// seconds only repeats the loop once an hour. The caller decides that case from
// the span it has.
func hasStatedSubHourWindow(text, message string) bool {
	for _, haystack := range []string{message, text} {
		if hasSignal(haystack, "per minute", "perminute", "per second", "per-second") {
			return true
		}
	}
	// A stated span under an hour is a window whatever the wording: the same
	// matcher reads "retry in 30 seconds" and "resets in 30 minutes", so a
	// reset worded as a short wait is not mistaken for a daily one.
	return hasShortRetryDelay(text)
}

// hasStatedHourlyWindow reports whether the body names an hourly limit, which is
// a quota rather than a per-minute window: its own ban should last an hour.
func hasStatedHourlyWindow(text, message string) bool {
	for _, haystack := range []string{message, text} {
		if hasSignal(haystack, "per hour", "hourly", "per-hour") {
			return true
		}
	}
	return false
}

// hasSpannedReset reports whether the body states a reset span in the long band.
// Step 3 needs it apart from the value: a "per day" allowance beside a stated
// 90-minute reset must not decide the kind, and the span that should decide it
// is only read further down.
func hasSpannedReset(text string) bool {
	_, ok := spannedReset(text)
	return ok
}

// spannedReset returns the reset span the body states, in the band a long ban
// covers: an hour or more and under two days. Below an hour the span is a window
// (hasShortRetryDelay's job); beyond two days it is not a quota this classifier
// knows how to ban, and guessing one would hand the worker a duration the
// provider never stated.
//
// It returns the VALUE and not just a yes/no because the two halves of the band
// map to different kinds on the worker side (quota_allocation at an hour with a
// probe, daily_quota at twelve without one), and picking the wrong half is an
// over-ban by an order of magnitude.
//
// A provider that writes its reset as hours, days or "tomorrow" does not
// necessarily call its quota "daily", and those bodies used to fall through to
// unknown -- which carries the worker's ordinary 429 policy: a 30-second ban on
// a quota that only clears at midnight. The span is the provider's own statement
// of when it comes back, so it is the honest thing to read.
func spannedReset(text string) (float64, bool) {
	for _, total := range statedSpanSeconds(text, statedSpanRe) {
		if total >= shortRetryDelayMaxSeconds && total <= longResetSpanMaxSeconds {
			return total, true
		}
	}
	return 0, false
}

// statedSpanSeconds returns every span the text states after a retry/reset
// wording, in seconds. The caller passes the matcher whose wording it means to
// read (the short one for "retry in 30s", the long one for "resets in 6 hours")
// and picks the band of durations it cares about.
func statedSpanSeconds(text string, re *regexp.Regexp) []float64 {
	out := make([]float64, 0, 4)
	for _, match := range re.FindAllStringSubmatchIndex(text, 4) {
		if total, ok := sumSpanComponents(text, match[2], match[3]); ok {
			out = append(out, total)
		}
	}
	return out
}

// sumSpanComponents sums one captured duration ("1m30s", "1 hour 30 minutes",
// "6 hours") to seconds. start is the capture's offset in text, needed for the
// trailing-letter check that rejects a unit which is really the start of a
// longer word ("1month" matches "1m", but the next letter says it is not a
// minute).
func sumSpanComponents(text string, start, end int) (float64, bool) {
	duration := text[start:end]
	total := 0.0
	for _, part := range spanUnitRe.FindAllStringSubmatchIndex(duration, -1) {
		if at := start + part[1]; at < len(text) {
			if c := text[at]; c >= 'a' && c <= 'z' {
				continue
			}
		}
		value, err := strconv.ParseFloat(duration[part[2]:part[3]], 64)
		if err != nil {
			continue
		}
		switch unit := strings.ToLower(duration[part[4]:part[5]]); {
		case strings.HasPrefix(unit, "d"):
			value *= 24 * 3600
		case strings.HasPrefix(unit, "h"):
			value *= 3600
		case strings.HasPrefix(unit, "m"):
			value *= 60
		}
		total += value
	}
	return total, total > 0
}

// throttleText is the lowercased haystack the markers above are matched
// against: the provider's structured signals and codes, plus the raw body
// (bounded the same way the body reader bounds it), with URLs removed. The
// raw copy carries the shapes the structured reader does not descend into --
// a code under an envelope it does not know ("errors"), a top-level code, a
// prose or XML body -- without giving them a separate parser. info is the
// body parsed once by the caller.
//
// Only the curated part is separator-folded. The raw body is appended as-is
// (lowercased, URL-free): an unrelated JSON key such as
// "credit_balance_warning_threshold" is not the provider's cause of this 429,
// and folding the whole body let it spell a marker and hijack the class.
func throttleText(info ProviderErrorInfo, body []byte) string {
	var b strings.Builder
	for _, signal := range info.Signals {
		b.WriteString(signal)
		b.WriteByte(' ')
	}
	for _, code := range info.Codes {
		b.WriteString(code)
		b.WriteByte(' ')
	}
	b.WriteString(throttleMessageText(info))
	text := normalizeThrottleSeparators(sanitizeThrottleURLs(strings.ToLower(b.String())))
	if raw := throttleRawText(body); raw != "" {
		return text + " " + raw
	}
	return text
}

// throttleRawText is the bounded, lowercased, URL-free raw body appended to
// the curated haystack. It is deliberately NOT separator-folded: the fold
// exists to match a provider's code spelling, and applying it to arbitrary
// JSON keys would let an unrelated field spell out a marker.
func throttleRawText(body []byte) string {
	if len(body) > maxProviderErrorSignalBytes {
		body = body[:maxProviderErrorSignalBytes]
	}
	return sanitizeThrottleURLs(strings.ToLower(string(body)))
}

// throttleMessageText is the provider's own message (or, for a body that is
// not JSON, whatever text it is), lowercased and URL-free: the stricter
// haystack used for markers whose word is common in documentation links
// ("daily"). The structured signals are the fallback because a bare prose
// body has no "message" field, and dropping it would lose the one shape
// Bedrock's daily quota actually arrives in when the proxy compares it as
// text rather than JSON.
func throttleMessageText(info ProviderErrorInfo) string {
	message := info.ProviderMessage
	if message == "" {
		message = strings.Join(info.Signals, " ")
	}
	return normalizeThrottleSeparators(sanitizeThrottleURLs(strings.ToLower(message)))
}

// throttleURLRe matches a link a provider embeds in its message. Only the
// link itself is removed: the words around it are still the provider's own
// description of the failure.
//
// The second alternative is a schemeless URL ("docs.alibabacloud.com/help/...
// #token-limit"): providers do not always write the scheme, and the fragment
// then leaked into the haystack -- "#token-limit" made an ordinary rate limit
// look like a quota allocation. It requires a slash after the dotted host so
// that a dotted code (Throttling.BurstRate) is never mistaken for a URL.
//
// The character class stops at whitespace, a quote and a backslash, not at
// anything non-space: in compact JSON the URL is followed by
// `","details":[{"quotaId":"...PerDay..."}]` with no space, and a \S+ match
// ate that tail -- taking the only daily marker with it.
var throttleURLRe = regexp.MustCompile(`(?i)\b(?:https?://|www\.)[^\s"\\]+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)+/[^\s"\\]*`)

func sanitizeThrottleURLs(text string) string {
	return throttleURLRe.ReplaceAllString(text, " ")
}

// normalizeThrottleSeparators folds the separators a code uses to spaces in
// the curated fields. A body may carry only a code and no message at all
// ("rate_limit_exceeded"), and the prose markers are written with spaces, so
// without this the code-only shape falls through to unknown. It runs AFTER
// sanitizeThrottleURLs on purpose: a host name is full of hyphens, and folding
// them first would break the URL matcher.
//
// The underscore fold is normalizeKeywordSignal's, so the two signal paths
// cannot drift; this only adds the hyphen, which the throttle codes use too.
// The ContainsAny guard keeps the common body (no separators) on one pass.
func normalizeThrottleSeparators(text string) string {
	if !strings.ContainsAny(text, "_-") {
		return text
	}
	return strings.ReplaceAll(normalizeKeywordSignal(text), "-", " ")
}
