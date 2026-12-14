package upstreamerror

import "strings"

// ContentPolicyMarkers are the texts a provider uses when it refuses content
// on safety/policy grounds. A provider may phrase the refusal in the message
// ("Output data may contain inappropriate content."), in the error type
// ("content_filter"), in a machine-readable field ("prompt_blocked"), or in
// the prose of its own wording ("blocked by content") -- all of them mean the
// same thing.
//
// This is the single source of truth for that set. Four places need to know
// it:
//
//   - the proxy's status classification (a refusal is a 400, not a 5xx);
//   - the LiteLLM compatibility layer's own status mapping (it otherwise takes
//     the provider's numeric error code as the status verbatim);
//   - the retry policy (every credential refuses the same content, so the
//     request must not be replayed across the pool);
//   - this package's classifier (what the client is told the refusal was).
//
// They were four separate copies until the drift showed up: three of them
// gained a wording and the fourth did not, so a refusal phrased that way was
// classified as a 400 and treated as non-retryable, yet the client was told
// the generic "Invalid request" instead of the content-policy message. One
// list, imported everywhere, cannot drift.
//
// The markers are deliberately specific. A bare "safety" or "blocklist" would
// also match unrelated validation messages (a safety_identifier parameter
// error); a bare "blocked by the provider" would swallow billing/geo/IP
// blocks ("Your account has been blocked by the provider for suspected
// fraud"), replacing the real cause with a misleading content-policy message.
//
// "data_inspection_failed" is Alibaba's own code for the same refusal (it
// accompanies "Input/Output data may contain inappropriate content.", and
// occasionally arrives with a message that names no content at all -- "Provider
// returned error"). It is by far the most frequent content-refusal marker in
// production: ~164k of the refusals logged in a single month carry it, in the
// "code"/"type" field rather than the message.
var ContentPolicyMarkers = []string{
	"content policy",
	"content_policy",
	"content filter",
	"content_filter",
	"content moderation",
	"inappropriate content",
	"safety violation",
	"safety_violation",
	"prompt_blocked",
	"prompt blocked",
	"blocked by content",
	"content management policy",
	"policy violation",
	"data_inspection_failed",
	// Azure's content filter. It reports the refusal under a code of its own
	// and a message that names no content at all -- "The model was unable to
	// complete inference due to an internal error." -- so without these
	// markers the refusal was classified as a generic error, stayed retryable
	// across the whole credential pool, and reached the client as a 502.
	//
	// The wording is specific enough to stand on its own: a provider-side
	// failure says "inference generation failed", not "unable to complete
	// inference". Azure's own codes are listed too, for the shapes that
	// carry no message at all.
	//
	// "invalid_prompt" is deliberately NOT here: Azure uses it for ordinary
	// prompt problems too, so treating it as a refusal would turn every bad
	// prompt into a content-policy one.
	"unable to complete inference",
	"responsibleaipolicyviolation",
	"responsible ai policy violation",
	// OpenAI and Azure both refuse a request by naming "the safety system"
	// -- "Your request was rejected by the safety system. If you believe this
	// is an error, contact us at help.openai.com and include the request ID
	// ...". Until the provider adds a safety_violations=[...] list to that
	// message, nothing in it matched the markers above ("safety violation"
	// needs the word "violation"), so the refusal was classified as a
	// generic 400 and reported to the client as "Invalid request" -- the
	// client was told to fix a request that was actually refused on policy
	// grounds, with nothing to fix.
	//
	// Both spellings are needed, for the reason every other entry here
	// needed both: the marker is matched against a normalized signal, but
	// the retry policy (config.DefaultNonRetryableMarkers, the same slice)
	// matches the response body against it as a lowercase substring -- a
	// substring of a VALUE, not of a JSON field name. The prose form
	// ("rejected by the safety system") is what the providers actually write.
	//
	// "content safety system" is deliberately NOT here. The retry policy
	// matches these markers against the response body for ANY status, not
	// just 400s, so a generic phrase would also catch an infrastructure
	// failure that merely mentions the subsystem -- "An internal error
	// occurred while the content safety system was processing your
	// request" -- and mark a retryable 5xx non-retryable across the whole
	// credential pool. The refusal itself is named tightly enough without
	// it: in production "rejected by the safety system" covers 3,380
	// requests, and the bare subsystem name added only 46 more, nearly all
	// of them overlapping with it.
	"rejected by the safety system",
}

// IsContentPolicySignal reports whether a provider signal describes a
// content-policy refusal rather than a provider or credential failure.
//
// It matches the same markers as the classifier (plus the two the classifier
// already knew about before the list was introduced), so a refusal is
// classified as a content-policy 400 exactly when it is also reported as
// non-retryable and given the content-policy message.
//
// Both the signal and each marker are run through normalizeKeywordSignal
// (folds "_" to " ") before comparing -- the same fix applied to
// ClassifyProviderErrorSignals' rate_limit/timeout/overloaded keywords for
// the identical reason. ContentPolicyMarkers lists several markers in both
// spellings already ("content policy"/"content_policy", "safety
// violation"/"safety_violation", ...), but newer entries did not get a
// second entry for their other spelling: "data_inspection_failed" (Alibaba's
// own code, by far the most frequent marker in production) had no "data
// inspection failed" counterpart, and the hardcoded "prohibited_content"/
// "model_armor" checks below had no space-separated counterpart either --
// so a refusal phrased in prose instead of the machine-readable field lost
// to the 502 default. Folding both sides once here, instead of adding a
// second literal entry per marker, means this cannot reopen the same gap for
// a marker added later.
//
// ContentPolicyMarkers' own entries are left exactly as they are: the retry
// policy (config.DefaultNonRetryableMarkers, the same slice) matches a
// response body against them directly, as lowercase substrings with no
// folding (and skips a marker that is only a JSON field name, the same way
// this package does) -- removing an existing spelling here would silently
// stop the retry policy from recognizing it.
func IsContentPolicySignal(signal string) bool {
	normalized := normalizeKeywordSignal(signal)
	if normalized == "" {
		return false
	}
	for _, marker := range ContentPolicyMarkers {
		if strings.Contains(normalized, normalizeKeywordSignal(marker)) {
			return true
		}
	}
	// "prohibited_content" and "model_armor" are the two remaining
	// content-policy phrasings this package recognized before the list
	// existed; they stay recognized here so the status classification and
	// the client-facing message keep agreeing.
	return strings.Contains(normalized, "prohibited content") || strings.Contains(normalized, "model armor")
}

// HasContentPolicySignal reports whether any of the given provider signals
// describes a content-policy refusal.
func HasContentPolicySignal(signals []string) bool {
	for _, signal := range signals {
		if IsContentPolicySignal(signal) {
			return true
		}
	}
	return false
}

// IsContentPolicyRefusal reports whether a provider's error body describes a
// content-policy refusal -- the provider refused the CONTENT of the request,
// and every credential in the pool would refuse it identically.
//
// It is the question a ban decision needs answered, and the status alone
// cannot answer it: a provider that refuses content often answers 403 (Azure
// answers content_filter with a 403), which is the same status it uses for a
// revoked key ("Access denied due to invalid subscription key"). A 403 read
// as "the credential is dead" bans a working account and takes its other
// models out of the rotation with it.
//
// The markers are looked for over the WHOLE body, the way the retry policy
// looks for them (config.DefaultNonRetryableMarkers is the same slice, and it
// matches a body as a lowercase substring, skipping a JSON field name). A
// narrower search would let the two disagree about one body: a refusal whose
// wording sits in a field the signal reader does not descend into
// ("description") is a refusal to the retry policy and would not be one here.
//
// The order of the checks is the retry policy's, so the two reach the same
// verdict on one body:
//
//   - a credential-scoped block first (the SESSION behind this one credential
//     was blocked -- a different credential answers the same request fine, so
//     it is not a refusal and the credential may still be banned);
//   - the refusal markers second.
//
// A body that says both "content policy" and "rate limit" is a refusal here,
// as it is to the retry policy: the marker list is consulted in that order,
// and a request-side signal does not override it. (The client's own
// classification answers such a body with a 429 -- ClassifyProviderErrorInfo
// gives a request-side signal the precedence -- so the client and the retry
// policy already differ about it; this reports what the retry policy reports,
// because the retry policy's verdict is the one about the CREDENTIAL.)
func IsContentPolicyRefusal(body []byte) bool {
	if len(body) == 0 {
		return false
	}
	bodyLower := strings.ToLower(string(body))
	// The credential-scoped markers first: a provider's own code, which may
	// sit beside the refusal in a field the signal reader does not descend
	// into.
	for _, marker := range CredentialScopedMarkers {
		if containsAsValue(bodyLower, strings.ToLower(marker)) {
			return false
		}
	}
	// The refusal markers, over the whole body, for the same reason -- but a
	// marker that appears only as the NAME of a JSON field is not a refusal.
	//
	// Azure's Responses API answers a rate limit with HTTP 200 and then an
	// error event inside it, and that error object always carries the field
	// `content_filters`. Read as a plain substring, "content_filter" matched
	// that field's name and the rate limit became a content-policy refusal:
	// the retry cascade stopped (a different credential answers a rate limit
	// fine) and the health worker was told the credential was alive. 16 000
	// client errors on three models in one night, on a pool with healthy
	// fallbacks.
	//
	// The same words in a VALUE are still a refusal, which is what Azure's
	// 403 says ("content_filter" as the code, "ResponsibleAIPolicyViolation"
	// as the reason). So the search skips a match that is a key: quoted, and
	// followed by a colon.
	for _, marker := range ContentPolicyMarkers {
		if containsAsValue(bodyLower, strings.ToLower(marker)) {
			return true
		}
	}
	return false
}

// ContainsMarkerAsValue reports whether marker appears in a body somewhere other than as a JSON field name: not as
// `"marker":`. It is the retry policy's matcher (internal/proxy/retry.go), so one body reaches one verdict whether it
// is judged here or there.
//
// The body is not always JSON -- a gateway's HTML page, a bare provider code -- so a marker in a body that does not
// parse as JSON is still a match: there is no field to be a name of.
func ContainsMarkerAsValue(bodyLower, marker []byte) bool {
	return containsAsValue(string(bodyLower), string(marker))
}

// containsAsValue is ContainsMarkerAsValue over strings.
func containsAsValue(bodyLower, marker string) bool {
	for offset := 0; ; {
		index := strings.Index(bodyLower[offset:], marker)
		if index < 0 {
			return false
		}
		index += offset
		if !isJSONFieldName(bodyLower, index, len(marker)) {
			return true
		}
		offset = index + len(marker)
	}
}

// isJSONFieldName reports whether the marker at [start, start+length) is part
// of a quoted JSON key: the key may start before the marker and end after it,
// and the key's closing quote is followed by only spaces and a colon.
//
// The marker may sit anywhere inside the key: `content_filter` is a prefix of
// Azure's `content_filters`, and `azure_content_filter` or `provider_content_filters`
// are keys a provider could name. The key's opening quote is found by walking
// back over key characters, so a marker in the middle or at the end of a key
// is recognized as part of that key too.
func isJSONFieldName(body string, start, length int) bool {
	// The key's opening quote: the marker is inside a quoted string when the
	// characters before it, back to a quote, are all key runes. The quote must
	// be an opening one (a key starts there), not the closing quote of a value.
	quote := start
	for quote > 0 && isKeyRune(body[quote-1]) {
		quote--
	}
	if quote == 0 || body[quote-1] != '"' {
		return false
	}
	if quote == start && body[start-1] != '"' {
		return false
	}
	// If the scan back stopped on a quote that closes a VALUE, the marker is in
	// a value, not a key: the value's opening quote is preceded by a colon.
	// `startsAKey` checks that the quote opens a key (after a comma, an opening
	// brace, or at the start of the body).
	if !startsAKey(body, quote-1) {
		return false
	}
	after := start + length
	for after < len(body) && isKeyRune(body[after]) {
		after++
	}
	// The scanned body may END inside the key: the retry policy cuts the body at maxRetryBodyScan, and a cut
	// through `"content_filters":null` leaves `"content_filter` with no closing quote. It is a key when what
	// precedes the opening quote says so - a colon, a comma or an opening brace, the places a key starts - and not
	// when it follows the colon that introduces a value (`"code":"content_filter` cut mid-value).
	if after == len(body) {
		return true
	}
	if body[after] != '"' {
		return false
	}
	after++
	for after < len(body) && (body[after] == ' ' || body[after] == '\t' || body[after] == '\r' || body[after] == '\n') {
		after++
	}
	return after < len(body) && body[after] == ':'
}

// startsAKey reports whether the opening quote at `quote` begins an object key: the previous non-space byte is a
// comma (a following key) or an opening brace (the first key). A quote that follows a colon opens a VALUE, not a
// key.
func startsAKey(body string, quote int) bool {
	for i := quote - 1; i >= 0; i-- {
		switch body[i] {
		case ' ', '\t', '\r', '\n':
			continue
		case ',', '{':
			return true
		default:
			return false
		}
	}
	return false
}

// isKeyRune reports whether c may continue a JSON object key, so a marker that
// is a prefix of a longer key is recognized as part of that key.
func isKeyRune(c byte) bool {
	return c == '_' || c == '-' || c == '.' ||
		(c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}
