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
	// The same code from Alibaba's image models. Their message names no
	// content: "Green net check rejected text (input)".
	"datainspectionfailed",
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
	// OpenAI and Azure answer 400 invalid_prompt "your prompt was flagged as
	// potentially violating our usage policy" when they refuse the request
	// itself. Match the phrase, not the code: invalid_prompt also covers
	// ordinary prompt problems.
	"flagged as potentially violating our usage policy",
	// CometAPI answers 403 "The request is prohibited due to a violation of
	// provider Terms Of Service." Keep "provider": a bare "violation of terms
	// of service" also names a disabled account, which is the credential's
	// fault.
	"violation of provider terms of service",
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
	var refusal bool
	for payload := range providerErrorPayloads(strings.ToLower(string(body))) {
		switch matchValueMarkers(payload, ContentPolicyMarkers, CredentialScopedMarkers) {
		case credentialMarker:
			return false
		case refusalMarker:
			refusal = true
		}
	}
	return refusal
}

// ContainsMarkerAsValue reports whether marker occurs outside a JSON object key.
// It searches lowercased plain text, JSON and SSE data payloads.
func ContainsMarkerAsValue(bodyLower, marker []byte) bool {
	for payload := range providerErrorPayloads(string(bodyLower)) {
		if matchValueMarkers(payload, []string{string(marker)}, nil) != noMarker {
			return true
		}
	}
	return false
}

type markerKind uint8

const (
	noMarker markerKind = iota
	refusalMarker
	credentialMarker
)

type markerMatch struct {
	marker string
	kind   markerKind
	offset int
	ready  bool
}

// find searches possible match starts through limit. A later search resumes
// at the first start that this one did not cover.
func (m *markerMatch) find(body string, limit int) {
	if m.ready || m.offset > limit {
		return
	}
	end := min(limit+len(m.marker), len(body))
	if offset := strings.Index(body[m.offset:end], m.marker); offset >= 0 {
		m.offset += offset
		m.ready = true
	} else {
		m.offset = limit + 1
	}
}

func matchValueMarkers(body string, refusal, credential []string) markerKind {
	var initial [24]markerMatch
	matches := initial[:0]
	for _, marker := range credential {
		matches = append(matches, markerMatch{marker: strings.ToLower(marker), kind: credentialMarker})
	}
	for _, marker := range refusal {
		matches = append(matches, markerMatch{marker: strings.ToLower(marker), kind: refusalMarker})
	}

	var nesting [16]byte
	scan := jsonMarkerScanner{body: body, containers: nesting[:0], offset: len(body)}
	trimmed := strings.TrimLeft(body, " \t\r\n")
	if len(trimmed) > 0 && (trimmed[0] == '{' || trimmed[0] == '[') {
		scan.offset = len(body) - len(trimmed)
	}

	var found markerKind
	for {
		next := len(body) + 1
		for i := range matches {
			match := &matches[i]
			if match.kind > found {
				match.find(body, min(next, len(body)))
				if match.ready {
					next = min(next, match.offset)
				}
			}
		}

		if next > len(body) {
			return found
		}
		keyEnd := scan.keyEndAt(next)
		for i := range matches {
			match := &matches[i]
			if match.kind <= found || !match.ready || match.offset != next {
				continue
			}
			if keyEnd < 0 || next+len(match.marker) > keyEnd {
				found = match.kind
			}
		}
		if found == credentialMarker || (found == refusalMarker && len(credential) == 0) {
			return found
		}
		if keyEnd >= 0 {
			for i := range matches {
				match := &matches[i]
				// A marker that extends beyond the key is still visible.
				if end := keyEnd - len(match.marker) + 1; match.offset < end {
					match.offset = end
					match.ready = false
				}
			}
		}
	}
}

type jsonMarkerScanner struct {
	body       string
	offset     int
	containers []byte
	previous   byte
	inValue    bool
}

// keyEndAt advances to the next candidate. A value only needs to be scanned
// as far as that candidate. A key needs its closing quote and colon checked.
func (s *jsonMarkerScanner) keyEndAt(match int) int {
	for s.offset < match {
		if s.inValue {
			s.offset = jsonClosingQuote(s.body[:match], s.offset)
			if s.offset == match {
				return -1
			}
			s.inValue = false
			s.previous = '"'
			s.offset++
			continue
		}

		ch := s.body[s.offset]
		s.offset++
		switch ch {
		case '{', '[':
			s.containers = append(s.containers, ch)
		case '}', ']':
			if len(s.containers) == 0 {
				s.offset = len(s.body)
				return -1
			}
			s.containers = s.containers[:len(s.containers)-1]
		case '"':
			inObject := len(s.containers) > 0 && s.containers[len(s.containers)-1] == '{'
			if !inObject || (s.previous != '{' && s.previous != ',') {
				s.inValue = true
				continue
			}
			quote := jsonClosingQuote(s.body, s.offset)
			s.offset = min(quote+1, len(s.body))
			if match < quote && isJSONKeyEnd(s.body, quote) {
				s.previous = ch
				return quote
			}
		case ' ', '\t', '\r', '\n':
			continue
		}
		s.previous = ch
	}
	return -1
}

// jsonClosingQuote skips escaped quotes and returns len(body) if the scan
// ends inside the string. It can resume inside a value after a marker match.
func jsonClosingQuote(body string, start int) int {
	for {
		offset := strings.IndexByte(body[start:], '"')
		if offset < 0 {
			return len(body)
		}
		quote := start + offset
		before := quote
		for before > 0 && body[before-1] == '\\' {
			before--
		}
		if (quote-before)%2 == 0 {
			return quote
		}
		start = quote + 1
	}
}

func isJSONKeyEnd(body string, quote int) bool {
	if quote == len(body) {
		return true
	}
	rest := strings.TrimLeft(body[quote+1:], " \t\r\n")
	return len(rest) == 0 || rest[0] == ':'
}
