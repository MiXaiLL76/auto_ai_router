package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

// RetryReason describes why a request is being retried
type RetryReason string

const (
	RetryReasonRateLimit     RetryReason = "rate_limit"
	RetryReasonServerErr     RetryReason = "server_error"
	RetryReasonAuthErr       RetryReason = "auth_error"
	RetryReasonNetErr        RetryReason = "network_error"
	RetryReasonPaymentErr    RetryReason = "payment_error"
	RetryReasonEmpty         RetryReason = "empty_stream"
	RetryReasonImageDownload RetryReason = "image_download"
	// RetryReasonForeignReasoning: the account refused reasoning another
	// account encrypted; the request goes again without it.
	RetryReasonForeignReasoning RetryReason = "foreign_reasoning"
)

// TriedCredentialsKey is the context key for tracking attempted credentials
// Prevents circular retries (proxy-a -> proxy-b -> proxy-a)
// Exported for use in other proxy package functions
type TriedCredentialsKey struct{}

// AttemptCountKey is the context key for tracking the number of credential attempts
type AttemptCountKey struct{}

// defaultMaxFallbackAttempts is the fallback value used when Proxy.maxFallbackAttempts is 0.
const defaultMaxFallbackAttempts = 5

// maxRetryBodyScan bounds how much of an upstream error body the retry markers scan.
//
// A cut through a JSON key leaves the key's opening quote and the marker with no closing quote
// (`..."content_filter`); the marker guard reads that as a key rather than a value, so a long body cannot restore
// the false refusal a short one no longer produces.
const maxRetryBodyScan = 8 * 1024

const fallbackRefusalProbeTimeout = 50 * time.Millisecond

// retryPolicy is the compiled form of config.RetryConfig.
type retryPolicy struct {
	statusCodes         map[int]struct{}
	providerOverrides   map[config.ProviderType]map[int]struct{}
	credentialOverrides map[string]map[int]struct{}
	// contentPolicyMarkers are the BUILT-IN refusal texts, matched with the field-name guard: Azure's
	// `content_filters` is a field name, not a refusal (see upstreamerror.ContainsMarkerAsValue).
	contentPolicyMarkers [][]byte
	// builtinBadRequestMarkers are the BUILT-IN bad-request texts, matched with the same field-name guard.
	builtinBadRequestMarkers [][]byte
	// nonRetryableMarkers and badRequestMarkers hold what an operator configured. Those are matched as plain
	// substrings over the whole body, as docs/advanced/retry.md states: an operator who names a marker meant that
	// text, wherever it appears, and silently ignoring it because it also looks like a JSON key would leave a stop
	// rule that does nothing.
	nonRetryableMarkers [][]byte
	badRequestMarkers   [][]byte
	// credentialScopedMarkers are checked BEFORE nonRetryableMarkers: a
	// provider signal here reads as a content-policy refusal in plain
	// English (so it would otherwise match a content-policy marker) but is
	// actually about the credential/session that served the request, not
	// the request itself -- a different credential answers the same request
	// fine. Not configurable: unlike the content-policy/bad-request marker
	// lists, which an operator may reasonably want to extend, this list only
	// exists to keep a wording collision from silently flipping a
	// credential-scoped failure into a non-retryable one.
	credentialScopedMarkers [][]byte
}

// defaultRetryPolicy is the built-in policy, used when a Proxy has none configured.
var defaultRetryPolicy = newRetryPolicy(config.DefaultRetryConfig())

func newRetryPolicy(cfg config.RetryConfig) *retryPolicy {
	// Read the operator's own lists BEFORE WithDefaults merges the built-ins into them: the two are matched
	// differently (the built-ins with the JSON-field-name guard, the operator's as plain substrings), and after the
	// merge they cannot be told apart. Each marker is lowercased and trimmed here, as mergeMarkers did for every
	// marker before the split: the body is lowercased, and docs/advanced/retry.md promises a case-insensitive match.
	operatorNonRetryable := normalizeMarkers(withoutMarkers(cfg.NonRetryableMarkers, upstreamerror.ContentPolicyMarkers))
	operatorBadRequest := normalizeMarkers(withoutMarkers(cfg.BadRequestMarkers, config.DefaultBadRequestMarkers))
	cfg = cfg.WithDefaults()
	rp := &retryPolicy{
		statusCodes:              statusCodeSet(cfg.StatusCodes),
		providerOverrides:        make(map[config.ProviderType]map[int]struct{}, len(cfg.ProviderOverrides)),
		credentialOverrides:      make(map[string]map[int]struct{}, len(cfg.CredentialOverrides)),
		contentPolicyMarkers:     markerBytes(upstreamerror.ContentPolicyMarkers),
		builtinBadRequestMarkers: markerBytes(config.DefaultBadRequestMarkers),
		nonRetryableMarkers:      markerBytes(operatorNonRetryable),
		badRequestMarkers:        markerBytes(operatorBadRequest),
		credentialScopedMarkers:  markerBytes(upstreamerror.CredentialScopedMarkers),
	}
	for providerType, override := range cfg.ProviderOverrides {
		rp.providerOverrides[providerType] = statusCodeSet(override.StatusCodes)
	}
	for credName, override := range cfg.CredentialOverrides {
		rp.credentialOverrides[credName] = statusCodeSet(override.StatusCodes)
	}
	return rp
}

func statusCodeSet(codes []int) map[int]struct{} {
	set := make(map[int]struct{}, len(codes))
	for _, code := range codes {
		set[code] = struct{}{}
	}
	return set
}

func markerBytes(markers []string) [][]byte {
	out := make([][]byte, len(markers))
	for i, m := range markers {
		out[i] = []byte(m)
	}
	return out
}

// statusCodesFor returns the retryable status codes for cred: its credential
// override, else its provider type override, else the global set.
func (rp *retryPolicy) statusCodesFor(cred *config.CredentialConfig) map[int]struct{} {
	if cred != nil {
		if codes, ok := rp.credentialOverrides[cred.Name]; ok {
			return codes
		}
		if codes, ok := rp.providerOverrides[cred.Type]; ok {
			return codes
		}
	}
	return rp.statusCodes
}

// shouldRetry reports whether an upstream response from cred should be replayed on
// another credential, and why. cred may be nil (global status codes only).
func (rp *retryPolicy) shouldRetry(cred *config.CredentialConfig, statusCode int, respBody []byte) (bool, RetryReason) {
	// A provider message the router has a rule for may say whether the
	// failure may be replayed on another credential, and that answer comes
	// first.
	//
	// The rule knows what the failure IS, which the status alone does not: a
	// 400 is retryable by default -- a provider account may lack a model
	// another account serves -- but a rule about the REQUEST's own fault
	// (the model cannot do what was asked of it) is not, because every
	// credential refuses it identically and replaying it only multiplies
	// the attempts. Production measured it: 441 requests, 1 236 attempts
	// across the pool, not one attempt succeeded.
	//
	// It is checked BEFORE the markers below, because the rule is the more
	// specific of the two: an operator who wrote a rule for this failure
	// knows whether another credential answers it, and the marker lists are
	// a general guess about the wording.
	if retryable, said := providerMessageRetryable(respBody); said {
		if !retryable {
			return false, ""
		}
		return true, retryReasonForStatus(statusCode)
	}

	if _, ok := rp.statusCodesFor(cred)[statusCode]; !ok {
		return false, ""
	}

	if len(respBody) > maxRetryBodyScan {
		respBody = respBody[:maxRetryBodyScan]
	}
	bodyLower := bytes.ToLower(respBody)

	// Checked BEFORE the content-policy markers: this credential's own
	// session got blocked, not the request -- production carries e.g.
	// "This session is blocked by content policy" for exactly this signal,
	// which would otherwise match the "content policy" marker below and
	// wrongly treat a credential-scoped block (every OTHER credential still
	// answers fine) as if it were a content-scoped refusal (every credential
	// would refuse identically).
	if containsAnyMarker(bodyLower, rp.credentialScopedMarkers) {
		return true, retryReasonForStatus(statusCode)
	}
	// The provider refused the content itself; every other credential would too. The built-in texts go through the
	// field-name guard: `content_filter` is a prefix of Azure's `content_filters` field, and matching the field's
	// name turned a rate limit into a refusal.
	if containsAnyMarkerAsValue(bodyLower, rp.contentPolicyMarkers) {
		return false, ""
	}
	// What an operator configured stops the retry wherever it appears, a JSON key included (docs/advanced/retry.md).
	if containsAnyMarker(bodyLower, rp.nonRetryableMarkers) {
		return false, ""
	}
	// A 400 that describes the request rather than the credential fails identically
	// everywhere, so retrying it only multiplies the damage. The built-in texts take the field-name guard; the
	// operator's are plain substrings.
	if statusCode == http.StatusBadRequest &&
		(containsAnyMarkerAsValue(bodyLower, rp.builtinBadRequestMarkers) || containsAnyMarker(bodyLower, rp.badRequestMarkers)) {
		return false, ""
	}

	return true, retryReasonForStatus(statusCode)
}

// providerMessageRetryable asks the provider message rules whether a failure
// may be replayed on another credential, and whether a rule said at all.
//
// The body is read through the same reader every other path uses, so the
// rule is matched against the provider's own words and codes exactly as the
// status and the message were. A failure that no rule names leaves the
// decision to the router's own retry policy.
func providerMessageRetryable(respBody []byte) (retryable bool, said bool) {
	if len(respBody) == 0 {
		return false, false
	}
	if len(respBody) > maxRetryBodyScan {
		respBody = respBody[:maxRetryBodyScan]
	}
	info, ok := upstreamerror.ExtractProviderErrorInfo(respBody)
	if !ok {
		return false, false
	}
	return upstreamerror.ProviderMessageRetryable(info)
}

// terminalProviderMessage is true only for an explicit no-retry rule.
func terminalProviderMessage(body []byte) bool {
	retryable, specified := providerMessageRetryable(body)
	return specified && !retryable
}

// containsAnyMarker reports whether the body carries one of the markers as text, skipping a marker that appears only
// as the NAME of a JSON field.
//
// Azure's Responses API answers a rate limit with HTTP 200 and an error event inside it, and that error object always
// carries the field `content_filters`. Matched as a plain substring, "content_filter" hit the field's name: the rate
// limit read as a content refusal, the cascade stopped although other credentials answer it, and 16 000 client errors
// reached three models in one night. The same words as a VALUE are still a marker - Azure's 403 names
// "content_filter" as its code - so a match that is a key is skipped rather than the marker dropped.
// containsAnyMarkerAsValue is containsAnyMarker with the field-name guard: a marker that is only the name of a JSON
// field is not a match. The built-in content-policy list uses it; operator-configured markers do not.
func containsAnyMarkerAsValue(bodyLower []byte, markers [][]byte) bool {
	for _, marker := range markers {
		if upstreamerror.ContainsMarkerAsValue(bodyLower, marker) {
			return true
		}
	}
	return false
}

// withoutMarkers is `markers` less the entries also in `builtin`: the built-in texts are matched by their own list,
// with the field-name guard, so an operator's copy of one must not be matched again as a plain substring.
func withoutMarkers(markers, builtin []string) []string {
	if len(markers) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(builtin))
	for _, m := range builtin {
		seen[strings.ToLower(strings.TrimSpace(m))] = struct{}{}
	}
	out := make([]string, 0, len(markers))
	for _, m := range markers {
		if _, dup := seen[strings.ToLower(strings.TrimSpace(m))]; dup {
			continue
		}
		out = append(out, m)
	}
	return out
}

// normalizeMarkers lowercases and trims every marker, and drops the empty ones - what mergeMarkers does for the
// built-in and configured lists, so the operator's markers match the lowercased body as they always did.
func normalizeMarkers(markers []string) []string {
	out := make([]string, 0, len(markers))
	for _, m := range markers {
		m = strings.ToLower(strings.TrimSpace(m))
		if m == "" {
			continue
		}
		out = append(out, m)
	}
	return out
}

// containsAnyMarker matches a marker as a plain substring anywhere in the body. It is the operator's matcher:
// docs/advanced/retry.md promises a marker stops the retry wherever that text appears, a JSON key included.
func containsAnyMarker(bodyLower []byte, markers [][]byte) bool {
	for _, marker := range markers {
		if bytes.Contains(bodyLower, marker) {
			return true
		}
	}
	return false
}

func retryReasonForStatus(statusCode int) RetryReason {
	switch statusCode {
	case http.StatusUnauthorized, http.StatusForbidden:
		return RetryReasonAuthErr
	case http.StatusPaymentRequired:
		return RetryReasonPaymentErr
	case http.StatusTooManyRequests:
		return RetryReasonRateLimit
	default:
		return RetryReasonServerErr
	}
}

// shouldRetry applies the proxy's configured retry policy to a response from cred.
func (p *Proxy) shouldRetry(cred *config.CredentialConfig, statusCode int, respBody []byte) (bool, RetryReason) {
	rp := p.retryPolicy
	if rp == nil {
		rp = defaultRetryPolicy
	}
	return rp.shouldRetry(cred, statusCode, respBody)
}

// ShouldRetryWithFallback applies the built-in retry policy without a credential
// (global status codes only). Returns (shouldRetry, reason).
func ShouldRetryWithFallback(statusCode int, respBody []byte) (bool, RetryReason) {
	return defaultRetryPolicy.shouldRetry(nil, statusCode, respBody)
}

// setRetryAfterFromBan sets the Retry-After header for a 429 response to
// modelID's caller. It prefers the shortest remaining fail2ban ban among
// modelID's eligible credentials (a precise ETA); if none of them are
// currently banned it falls back to a configured or default duration via
// DefaultRetryAfterForModel, so a 429 reaching the client always carries a
// Retry-After header.
func (p *Proxy) setRetryAfterFromBan(w http.ResponseWriter, modelID string, exclude map[string]bool, visibility scope.Context) {
	remaining := p.balancer.DefaultRetryAfterForModel(modelID, exclude, visibility)
	seconds := int(remaining / time.Second)
	if remaining%time.Second != 0 {
		seconds++
	}
	if seconds < 1 {
		seconds = 1
	}
	w.Header().Set("Retry-After", fmt.Sprintf("%d", seconds))
}

// ensureRetryAfterOn429 sets a Retry-After header on the client response for
// a 429 that is about to be relayed WITHOUT going through writeFallbackResponse
// — specifically, when TryFallbackProxy found no fallback credential to even
// attempt (e.g. the model has none configured), so the original upstream 429
// falls straight through to the normal response-writing path instead. Same
// guarantee as writeFallbackResponse's inline check: never override a
// Retry-After the upstream already sent, and never omit one.
func (p *Proxy) ensureRetryAfterOn429(w http.ResponseWriter, statusCode int, upstreamHeaders http.Header, modelID string, visibility scope.Context) {
	if statusCode != http.StatusTooManyRequests {
		return
	}
	if upstreamHeaders != nil && upstreamHeaders.Get("Retry-After") != "" {
		return
	}
	p.setRetryAfterFromBan(w, modelID, nil, visibility)
}

// GetTried gets the set of tried credentials from context.
// Returns an empty map if not found (new request without context).
func GetTried(ctx context.Context) map[string]bool {
	if tried, ok := ctx.Value(TriedCredentialsKey{}).(map[string]bool); ok {
		return tried
	}
	return make(map[string]bool)
}

// SetTried stores the set of tried credentials in context.
func SetTried(ctx context.Context, tried map[string]bool) context.Context {
	return context.WithValue(ctx, TriedCredentialsKey{}, tried)
}

// TryFallbackProxy attempts to retry the request on fallback proxy credentials.
// Returns (success, fallbackReason) where fallbackReason explains why all fallbacks failed.
//
// Protection against infinite loops:
// - Tracks attempted credentials in request context (triedCreds)
// - Prevents circular retries (proxy-a -> proxy-b -> proxy-a)
// - Enforces MaxFallbackAttempts as an upper bound
//
// When a fallback returns a retryable error (429, 5xx), the next configured fallback
// is tried automatically, exhausting the full chain before writing the final response.
func (p *Proxy) TryFallbackProxy(
	w http.ResponseWriter,
	r *http.Request,
	modelID string,
	originalCredName string,
	commitCred *config.CredentialConfig,
	originalStatus int,
	originalReason RetryReason,
	body []byte,
	start time.Time,
	logCtx *RequestLogContext,
) (bool, string) {
	ctx := r.Context()
	triedCreds := GetTried(ctx)

	// A fallback proxy is one more upstream call with no budget cap of its own
	// (it may itself stream). If the commit_deadline has already run out,
	// starting it would only push the answer further past the deadline, so
	// decline and let the caller report the miss.
	//
	// commitCred is the credential the caller's own gate resolved the budget
	// with (the just-exhausted one), NOT nil: resolving with a nil credential
	// would ignore a credential-level commit_deadline override and disagree
	// with the main retry loop's !commitDeadlineExceeded gate, which IS computed
	// with the real credential -- one path could skip a fallback the other
	// would have run, or vice versa.
	if deadline, ok := p.commitDeadlineInstant(start, commitCred, modelID); ok && !time.Now().Before(deadline) {
		p.logger.WarnContext(r.Context(), "Commit deadline exhausted, skipping fallback proxy",
			"original_credential", originalCredName, "model", modelID,
			"commit_deadline", p.effectiveCommitDeadline(commitCred, modelID))
		// This is a commit-deadline-exhaustion site like every other one in the
		// package; record the miss here too, so a decline on this path is not
		// the one silent hole in latency_deadline_misses_total. The caller
		// reaches here only when its own gate did NOT already count the miss.
		p.metrics.RecordLatencyDeadlineMiss(originalCredName, modelID, "commit")
		return false, "commit_deadline_exhausted"
	}

	maxAttempts := p.maxFallbackAttempts
	if maxAttempts <= 0 {
		maxAttempts = defaultMaxFallbackAttempts
	}

	// System One and rerank never stream, so no streaming entry path armed the
	// prompt estimate that systemOneUsage and rerankUsage bill a reply without
	// usage on; in writeFallbackResponse they have no request body of their own.
	if logCtx != nil && (logCtx.IsSystemOne || logCtx.IsRerank) {
		p.setPromptTokensEstimate(logCtx, body, modelID)
	}

	exitReason := "no_fallback_available"
	attemptReason := originalReason
	var lastProxyResp *ProxyResponse
	var lastFallbackCred *config.CredentialConfig

	for attempt := 0; attempt < maxAttempts; attempt++ {
		visibility := scope.PublicContext()
		if logCtx != nil {
			visibility = logCtx.Scope
		}
		fallbackCred, err := p.balancer.NextFallbackProxyForModelExcludingScoped(modelID, triedCreds, visibility)
		if err != nil {
			if attempt == 0 {
				p.logger.DebugContext(r.Context(), "No fallback proxy available for retry",
					"original_credential", originalCredName,
					"model", modelID,
					"original_status", originalStatus,
					"reason", originalReason,
				)
			}
			break
		}

		if fallbackCred == nil {
			p.logger.WarnContext(r.Context(), "Balancer returned nil credential without error",
				"model", modelID,
				"original_credential", originalCredName,
			)
			break
		}

		if fallbackCred.Name == originalCredName {
			if attempt == 0 {
				p.logger.WarnContext(r.Context(), "Fallback credential is the same as original, skipping retry",
					"credential", fallbackCred.Name,
					"model", modelID,
				)
				exitReason = "fallback_is_same_credential"
			}
			break
		}

		if triedCreds[fallbackCred.Name] {
			p.logger.DebugContext(r.Context(), "All fallback proxies exhausted, stopping retry chain",
				"tried_credentials", formatTriedCreds(triedCreds),
				"model", modelID,
			)
			break
		}

		p.logger.InfoContext(r.Context(), "Retrying request on fallback proxy",
			"original_credential", originalCredName,
			"fallback_credential", fallbackCred.Name,
			"model", modelID,
			"original_status", originalStatus,
			"retry_reason", originalReason,
			"attempt_number", attempt+2,
			"max_attempts", maxAttempts+1,
		)

		triedCreds[fallbackCred.Name] = true
		ctx = SetTried(ctx, triedCreds)
		r = r.WithContext(ctx)

		// Mirrors the same-type retry loop's own convention (proxy.go): keep
		// logCtx.Credential in lockstep with the credential actually being
		// attempted, not just the one from writeFallbackResponse once a
		// response comes back. Some fallback attempts here are the very
		// first upstream send for this request at all (see
		// applyCredentialCompatibilityRouting, which skips straight to
		// TryFallbackProxy without ever calling forwardToProxy on the
		// original credential) -- forwardToProxy's stampFirstUpstreamSend
		// reads logCtx.Credential to label the
		// auto_ai_router_time_to_upstream_send_seconds metric, and it would
		// otherwise still point at the original, never-actually-sent
		// credential at that moment.
		if logCtx != nil {
			logCtx.Credential = fallbackCred
		}

		// Add jitter (0-50ms) to prevent thundering herd when multiple requests fail simultaneously
		jitter := time.Duration(rand.IntN(50)) * time.Millisecond
		time.Sleep(jitter)
		httputil.AttemptsFrom(r.Context()).Next(httputil.AttemptFallback, string(attemptReason))
		proxyResp, fwdErr := p.forwardToProxy(w, r, modelID, fallbackCred, clientBodyWithoutForeignReasoning(r.Context(), fallbackCred, body, isDeepSeekModel(modelID) || (logCtx != nil && isDeepSeekModel(logCtx.RealModelID))), start, logCtx)
		if fwdErr != nil {
			attemptReason = RetryReasonNetErr
			// Mid-chain failure — the next fallback is tried; the final outcome
			// is logged at ERROR when the response is written to the client.
			p.logger.WarnContext(r.Context(), "Fallback proxy request failed, trying next fallback",
				"fallback_credential", fallbackCred.Name,
				"model", modelID,
				"error", fwdErr,
			)
			continue
		}
		if proxyResp == nil {
			continue
		}
		lastFallbackCred = fallbackCred
		if logCtx != nil {
			// ActualCredentialName belongs to this exact response. Assigning the
			// empty value is intentional: a prior retry's nested credential must
			// not leak into a later response that did not report one.
			logCtx.ActualCredentialName = proxyResp.ActualCredentialName
		}
		lastProxyResp = proxyResp
		// Streaming responses cannot be retried — write immediately.
		if proxyResp.IsStreaming {
			return p.writeFallbackResponse(w, r, proxyResp, fallbackCred, modelID, originalCredName, logCtx, start)
		}

		shouldRetry, retryReason := p.shouldRetry(fallbackCred, proxyResp.StatusCode, proxyResp.Body)
		if !shouldRetry {
			return p.writeFallbackResponse(w, r, proxyResp, fallbackCred, modelID, originalCredName, logCtx, start)
		}
		attemptReason = retryReason

		p.logger.WarnContext(r.Context(), "Fallback credential returned retryable error, trying next fallback",
			"fallback_credential", fallbackCred.Name,
			"status", proxyResp.StatusCode,
			"model", modelID,
		)
	}

	// All fallbacks exhausted — write last response if we have one.
	if lastProxyResp != nil && lastFallbackCred != nil {
		return p.writeFallbackResponse(w, r, lastProxyResp, lastFallbackCred, modelID, originalCredName, logCtx, start)
	}

	return false, exitReason
}

// writeFallbackResponse writes the proxy response to the client, records token usage,
// and updates logCtx. Called once when a fallback succeeds or all fallbacks are exhausted.
func (p *Proxy) writeFallbackResponse(
	w http.ResponseWriter,
	r *http.Request,
	proxyResp *ProxyResponse,
	fallbackCred *config.CredentialConfig,
	modelID string,
	originalCredName string,
	logCtx *RequestLogContext,
	start time.Time,
) (bool, string) {
	p.unwrapFallbackJSONRefusal(r.Context(), proxyResp)
	logCtx.noteRelayedRefusal(fallbackCred, proxyResp)
	// Validate native Messages before final status metrics and usage accounting.
	// writeProxyResponse also guards this boundary when called directly.
	if !proxyResp.IsStreaming && r.URL.Path == "/v1/messages" {
		sanitizeProxyRefusalResponse(proxyResp, logCtx)
	}
	if logCtx != nil {
		logCtx.Credential = fallbackCred
		logCtx.TargetURL = fallbackCred.BaseURL
		logCtx.HTTPStatus = proxyResp.StatusCode
		logCtx.Status = "success"
		if proxyResp.StatusCode >= http.StatusBadRequest {
			logCtx.Status = "failure"
		}
	}

	// Client-facing outcome decided — this is the response actually written to
	// the client below, whether the fallback chain succeeded or exhausted all
	// attempts. Recorded exactly once here (not per fallback attempt) with
	// genuine end-to-end duration since the original client request arrived.
	clientStatus := proxyResp.StatusCode
	if logCtx.answerRefusalWithError(w) {
		clientStatus = http.StatusBadRequest
	}
	p.metrics.RecordRequest(fallbackCred.Name, r.URL.Path, modelID, clientStatus, time.Since(start))

	if proxyResp.StatusCode >= 400 {
		// Final error returned to the client after the fallback chain —
		// single unified ERROR record (response_body is nil for streaming).
		requestID := ""
		if logCtx != nil {
			requestID = logCtx.RequestID
		}
		p.logUpstreamErrorWithRetryAfter(r.Context(), "Fallback proxy completed with error status", proxyResp.StatusCode, fallbackCred, modelID, proxyResp.Body,
			httputil.RetryAfterSeconds(proxyResp.Headers.Get("Retry-After")),
			"url", fallbackCred.BaseURL,
			"streaming", proxyResp.IsStreaming,
			"original_credential", originalCredName,
			"request_id", requestID)
	}

	// Computed once: both branches below need the same audio-usage-contract
	// derived from the fallback upstream's response, regardless of streaming.
	fallbackRealModelID := modelID
	if logCtx != nil && logCtx.RealModelID != "" {
		fallbackRealModelID = logCtx.RealModelID
	}
	usageOptions := tokenUsageExtractionOptionsForResponse(modelID, fallbackRealModelID, fallbackCred, proxyResp.Headers)

	// The fallback chain is exhausted and this 429 is a real upstream response
	// being relayed as-is — unlike the self-generated "no credentials available"
	// 429 in selectCredentialForModel, nothing here has computed a Retry-After
	// hint yet. Add one from the shortest active ban, but only if the upstream
	// didn't already send its own (never override a provider's own guidance).
	if proxyResp.StatusCode == http.StatusTooManyRequests && proxyResp.Headers.Get("Retry-After") == "" {
		visibility := scope.PublicContext()
		if logCtx != nil {
			visibility = logCtx.Scope
		}
		p.setRetryAfterFromBan(w, modelID, nil, visibility)
	}

	var billedUsage *converter.TokenUsage
	if proxyResp.IsStreaming {
		p.setCredentialResponseHeader(w, logCtx, "")
		streamUsage, err := p.writeProxyStreamingResponseWithTokens(
			w, proxyResp, r, fallbackCred, modelID, modelID, logCtx, usageOptions,
		)
		if err != nil {
			markStreamFailure(logCtx, err)
			p.logStreamHandlerError(r.Context(), "Failed to write fallback streaming proxy response", err,
				"fallback_credential", fallbackCred.Name,
				"model", modelID,
			)
			// WriteHeader was already sent by writeProxyStreamingResponseWithTokens before
			// the stream body failed — return true so the caller does not attempt another
			// WriteHeader call (which would produce a "superfluous WriteHeader" warning and
			// corrupt the response).
			// Still propagate partial token usage so the defer-logged spend entry isn't empty.
			if streamUsage != nil && logCtx != nil {
				logCtx.TokenUsage = streamUsage
			}
			if logCtx != nil && !logCtx.Logged {
				logCtx.Logged = true
				if queueErr := p.logSpendToLiteLLMDB(logCtx); queueErr != nil {
					p.logger.WarnContext(r.Context(), "Failed to queue fallback stream failure spend log",
						"error", queueErr,
						"request_id", logCtx.RequestID,
						"fallback_credential", fallbackCred.Name,
					)
				}
			}
			return true, "fallback_stream_write_failed"
		}
		if streamUsage != nil && logCtx != nil {
			logCtx.TokenUsage = streamUsage
			if proxyResp.StatusCode < 400 {
				p.metrics.RecordTokenUsage(fallbackCred.Name, modelID,
					streamUsage.PromptTokens, streamUsage.CompletionTokens,
					streamUsage.ReasoningTokens, streamUsage.CachedInputTokens)
				totalTokens := streamUsage.Total()
				if totalTokens > 0 {
					p.rateLimiter.ConsumeTokens(fallbackCred.Name, totalTokens)
					if modelID != "" {
						p.rateLimiter.ConsumeModelTokens(fallbackCred.Name, modelID, totalTokens)
					}
				}
				p.logger.DebugContext(r.Context(), "Fallback proxy streaming token usage recorded",
					"fallback_credential", fallbackCred.Name,
					"model", modelID,
					"prompt_tokens", streamUsage.PromptTokens,
					"completion_tokens", streamUsage.CompletionTokens,
				)
			}
		}
	} else {
		p.setCredentialResponseHeader(w, logCtx, "")
		// Single shared decode for both token-accounting consumers (plan item
		// G) instead of two independent full-body Unmarshals of the same
		// bytes: the rate-limiter's total-tokens count and the spend-logging
		// TokenUsage are genuinely different numbers computed off the same
		// decode, not derived from each other — see
		// converter.ExtractTotalTokensAndUsageWithOptions's doc comment.
		tokens, usage := extractOpenAITokensAndUsage(proxyResp.Body, usageOptions)
		tokens, usage = p.systemOneUsage(r.Context(), logCtx, fallbackCred.Name, proxyResp.StatusCode, nil, modelID, tokens, usage)
		tokens, usage = p.rerankUsage(r.Context(), logCtx, fallbackCred.Name, proxyResp.StatusCode, nil, modelID, tokens, usage)
		billedUsage = usage
		if logCtx != nil {
			logCtx.TokenUsage = usage
			if logCtx.IsImageGeneration && proxyResp.StatusCode < http.StatusBadRequest {
				logCtx.observeImageResponseBody(proxyResp.Body)
			}
			// What ended the answer, which also decides whether a refusal is billed.
			if proxyResp.StatusCode >= http.StatusOK && proxyResp.StatusCode < http.StatusMultipleChoices {
				logCtx.stops().ObserveBody(proxyResp.Body)
			}
		}
		if tokens > 0 {
			p.rateLimiter.ConsumeTokens(fallbackCred.Name, tokens)
			if modelID != "" {
				p.rateLimiter.ConsumeModelTokens(fallbackCred.Name, modelID, tokens)
			}
			p.logger.DebugContext(r.Context(), "Fallback proxy token usage recorded",
				"fallback_credential", fallbackCred.Name,
				"model", modelID,
				"tokens", tokens,
			)
		}
		if logCtx.answerRefusalWithError(w) {
			proxyResp.StatusCode, proxyResp.Body = http.StatusBadRequest, []byte(refusalErrorBody)
			logCtx.Status, logCtx.HTTPStatus = "failure", http.StatusBadRequest
		}
	}

	p.logger.DebugContext(r.Context(), "Fallback proxy retry completed",
		"fallback_credential", fallbackCred.Name,
		"duration", time.Since(start),
	)

	if logCtx != nil && !logCtx.Logged {
		if logCtx.Status == "failure" && !proxyResp.IsStreaming {
			logCtx.ErrorMsg = extractErrorMessage(proxyResp.Body)
			logCtx.noteErrorCode(proxyResp.StatusCode, proxyResp.Body)
			logCtx.ErrorBodyRaw = extractErrorBodyRaw(proxyResp.Body)
		}
		if proxyResp.IsStreaming {
			logCtx.Logged = true
			if err := p.logSpendToLiteLLMDB(logCtx); err != nil {
				p.logger.WarnContext(r.Context(), "Failed to queue fallback spend log",
					"error", err,
					"request_id", logCtx.RequestID,
					"fallback_credential", fallbackCred.Name,
				)
			}
		}
	}
	if !proxyResp.IsStreaming {
		p.writeProxyResponse(w, proxyResp, r, fallbackCred, modelID, logCtx, billedUsage, usageOptions)
	}
	if logCtx != nil && logCtx.Status == "success" {
		logCtx.RequestCompleted = true
		p.bindSessionAfterSuccess(logCtx, modelID, fallbackCred.Name)
		p.logger.DebugContext(r.Context(), "Session-sticky routing: failover served the session",
			"session_id", logCtx.SessionID,
			"old_credential", originalCredName,
			"new_credential", fallbackCred.Name,
			"model", modelID,
		)
	}

	return true, ""
}

func (p *Proxy) unwrapFallbackJSONRefusal(ctx context.Context, resp *ProxyResponse) {
	if p.imagePolicyCache == nil || !resp.IsStreaming || resp.StreamBody == nil || resp.StatusCode != http.StatusBadRequest ||
		!strings.Contains(resp.Headers.Get("Content-Type"), "text/event-stream") {
		return
	}

	body, stream := probeFallbackJSONBody(ctx, resp.StreamBody, int(min(p.maxResponseBodySize, maxRetryBodyScan)))
	resp.StreamBody = stream
	if !json.Valid(body) || !upstreamerror.IsContentPolicyBadRequest(body) {
		return
	}
	if err := resp.StreamBody.Close(); err != nil {
		p.logger.WarnContext(ctx, "Failed to close fallback response body", "error", err)
	}
	resp.Body = body
	resp.StreamBody = nil
	resp.IsStreaming = false
}

type fallbackProbeRead struct {
	data []byte
	err  error
}

// fallbackProbeStream replays the prefix before joining an in-flight read.
// Only after that read completes can the stream read from the upstream again.
type fallbackProbeStream struct {
	replayReadCloser
	pending <-chan fallbackProbeRead
}

func (s *fallbackProbeStream) Read(p []byte) (int, error) {
	if len(s.prefix) == 0 && s.pending != nil {
		result := <-s.pending
		s.prefix = result.data
		s.err = result.err
		s.pending = nil
	}
	return s.replayReadCloser.Read(p)
}

func probeFallbackJSONBody(ctx context.Context, source io.ReadCloser, maxSize int) ([]byte, io.ReadCloser) {
	probeCtx, cancel := context.WithTimeout(ctx, fallbackRefusalProbeTimeout)
	defer cancel()

	buffers := make(chan []byte, 1)
	results := make(chan fallbackProbeRead, 1)
	defer close(buffers)
	go func() {
		for buffer := range buffers {
			n, err := source.Read(buffer)
			results <- fallbackProbeRead{data: buffer[:n], err: err}
		}
	}()

	// One extra byte distinguishes an oversized body from one at the limit.
	buffer := make([]byte, maxSize+1)
	stream := &fallbackProbeStream{replayReadCloser: replayReadCloser{rest: source}}
	jsonCandidate := false
	for len(stream.prefix) < len(buffer) && probeCtx.Err() == nil {
		buffers <- buffer[len(stream.prefix):]
		select {
		case <-probeCtx.Done():
			stream.pending = results
			return nil, stream
		case result := <-results:
			stream.prefix = buffer[:len(stream.prefix)+len(result.data)]
			stream.err = result.err
			if !jsonCandidate {
				first := bytes.TrimLeft(result.data, " \t\r\n")
				if len(first) > 0 {
					jsonCandidate = first[0] == '{' || first[0] == '['
					if !jsonCandidate {
						return nil, stream
					}
				}
			}
			if result.err != nil {
				// errors.Is, not ==: a body wrapped by a decompressor or another
				// reader returns an error that wraps io.EOF, and a strict compare
				// would read a complete short refusal to the end yet report it as
				// unusable, leaving it out of the cache.
				if errors.Is(result.err, io.EOF) && jsonCandidate && len(stream.prefix) <= maxSize && probeCtx.Err() == nil {
					return stream.prefix, stream
				}
				return nil, stream
			}
		}
	}
	return nil, stream
}

// formatTriedCreds converts the tried credentials map to a readable string
func formatTriedCreds(tried map[string]bool) string {
	var creds []string
	for cred := range tried {
		if tried[cred] {
			creds = append(creds, cred)
		}
	}
	if len(creds) == 0 {
		return "none"
	}
	return fmt.Sprintf("[%v]", creds)
}
