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
//  3. A daily window: the phrase "per day"/"daily quota"/"daily token" (or the
//     PerDay quota id a Vertex body carries), never the bare word "daily" -- a
//     URL path such as ".../daily" is not a reset window. This runs BEFORE the
//     retry delay: a free-tier daily 429 can state "retry in 34s" beside a
//     PerDay quota id, and a 30-second ban on a quota that resets in a day is
//     the exact failure this classifier exists to prevent.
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
//     "retry in 30 days" or "12h" states the opposite and falls through.
//  7. The ambiguous quota wording, after the delay: OpenAI's out-of-credits
//     body says "exceeded your current quota", but so does Gemini's per-minute
//     quota; checking it after the delay keeps the Gemini shape a window.
//  8. A burst limiter: Alibaba states it with a code and a message that never
//     says "rate limit" ("scale requests more smoothly"), so the generic
//     branch below would file it as a per-minute window.
//  9. Capacity, then the generic "rate limit" wording.
func ClassifyThrottle(statusCode int, body []byte) ThrottleKind {
	if statusCode != http.StatusTooManyRequests {
		return ThrottleKindUnknown
	}
	// Parse the body once: both haystacks are views of the same reading, and
	// re-parsing it for each was measurable on the hot path.
	return classifyThrottleInfo(providerErrorInfoFromBody(body), body)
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
func ClassifyThrottleDetail(statusCode int, body []byte, maskMessage bool) ThrottleDetail {
	if statusCode != http.StatusTooManyRequests {
		return ThrottleDetail{Kind: ThrottleKindUnknown}
	}
	info := providerErrorInfoFromBody(body)
	kind := classifyThrottleInfo(info, body)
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

// classifyThrottleInfo is the classifier proper: the exported entry points
// differ only in what they return beside the kind, and both parse the body
// once and hand the result here.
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
	if hasSignal(message, "too many tokens per day", "per day", "perday", "daily quota", "daily limit", "daily token") ||
		hasSignal(text, "perday", "too many tokens per day", "daily token") {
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

	// 6. A retry delay stated in seconds or minutes and under an hour: a window.
	if hasShortRetryDelay(text) {
		return ThrottleKindPerMinute
	}

	// 7. The ambiguous quota wording, after the delay: OpenAI's out-of-credits
	// body says it, but so does Gemini's per-minute quota. Checking it here
	// keeps the Gemini shape a window and still files the OpenAI body, which
	// states no delay, as terminal.
	if hasSignal(text, "exceeded your current quota") {
		return ThrottleKindBillingCap
	}

	// 8. A burst limiter. "burst" alone is not a marker: it is a word a
	// provider's brand or a documentation URL may carry, and the one code
	// that names it (Throttling.BurstRate) is matched exactly.
	if hasSignal(text,
		"throttling.burstrate",
		"burst rate",
		"burst limit",
		"increased too quickly",
		"per second") {
		return ThrottleKindBurst
	}

	if hasSignal(text,
		"overloaded",
		"model busy",
		"at capacity",
		"too many concurrent",
		"server is busy") {
		return ThrottleKindCapacity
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
var shortRetryDelayRe = regexp.MustCompile(`(?i)(?:retry in |retry after |\bwait |(?:^|[^a-z])retrydelay"?\s*:?\s*"?)((?:\d+(?:\.\d+)?\s*(?:seconds?|secs?|minutes?|mins?|s|m)\s*)+)`)

// retryDelayComponentRe splits one captured duration into its parts.
var retryDelayComponentRe = regexp.MustCompile(`(?i)(\d+(?:\.\d+)?)\s*(seconds?|secs?|minutes?|mins?|s|m)`)

// shortRetryDelayMaxSeconds is the longest retry delay that still reads as a
// per-minute window. An hour is the ceiling: a provider that says "retry in
// 3600s" is naming a daily reset, not a window that clears while the client
// keeps retrying.
const shortRetryDelayMaxSeconds = 3600

func hasShortRetryDelay(text string) bool {
	for _, match := range shortRetryDelayRe.FindAllStringSubmatchIndex(text, 4) {
		start, end := match[2], match[3]
		duration := text[start:end]
		total := 0.0
		for _, part := range retryDelayComponentRe.FindAllStringSubmatchIndex(duration, -1) {
			// Reject a unit that is really the start of a longer word
			// ("1month" matches "1m", but the next letter says it is not a
			// minute). A digit or the end of the text is a valid compound.
			if at := start + part[1]; at < len(text) {
				if c := text[at]; c >= 'a' && c <= 'z' {
					continue
				}
			}
			value, err := strconv.ParseFloat(duration[part[2]:part[3]], 64)
			if err != nil {
				continue
			}
			if strings.HasPrefix(strings.ToLower(duration[part[4]:part[5]]), "m") {
				value *= 60
			}
			total += value
		}
		if total > 0 && total < shortRetryDelayMaxSeconds {
			return true
		}
	}
	return false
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
