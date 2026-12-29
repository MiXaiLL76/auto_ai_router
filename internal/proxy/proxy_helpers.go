package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strings"
	"syscall"
	"unicode"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

// ErrResponseBodyTooLarge is returned when a response body exceeds the configured size limit.
var ErrResponseBodyTooLarge = errors.New("response body too large")

// http2ConnectionLostSubstring matches the error Go's HTTP/2 transport
// returns when its own idle-liveness PING goes unacked and it tears down the
// connection (closeForLostPing in net/http/internal/http2/transport.go —
// also fires http.HTTP2Config.CountError's "conn_close_lost_ping", wired in
// internal/httputil/client.go). It's a plain errors.New with no exported
// sentinel and no Timeout() method, so substring matching is the only way to
// recognize it.
//
// Before that ping check existed, the equivalent dead connection surfaced
// via ResponseHeaderTimeout instead and was classified as a timeout below;
// matching this string keeps it classified the same way, so anything keyed
// off the 408/502 split (alerts, dashboards, fail2ban) doesn't see it
// silently move to 502. This is Go's internal wording, not a stable
// contract — if a future release changes it, this stops matching and such
// requests fall through to 502. That's not a functional regression (retries
// and fallback key off there being a transport error at all, not off this
// specific classification), just a quiet drop in the 408 count, so it's
// worth re-checking this string whenever the Go toolchain version changes.
const http2ConnectionLostSubstring = "http2: client connection lost"

// isTimeoutError checks if an error is a timeout error
func isTimeoutError(err error) bool {
	if err == nil {
		return false
	}

	// Check for context deadline exceeded
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}

	// Check for net.Error timeout
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}

	if strings.Contains(err.Error(), http2ConnectionLostSubstring) {
		return true
	}

	return false
}

// responseHeaderTimeoutSubstring matches the error Go's Transport produces
// when ResponseHeaderTimeout fires: the request was written, the provider
// never answered with headers, and the transport gave up waiting for them.
// It is the ONLY timeout kind that means "this credential did not answer at
// all" -- a dial timeout, a TLS handshake timeout or the client's own
// deadline all say something else (the connection was never established, or
// the peer never even started the handshake).
const responseHeaderTimeoutSubstring = "timeout awaiting response headers"

// isAttemptTimeoutError reports whether err means this specific attempt never
// got a response within its own header deadline (ResponseHeaderTimeout) --
// narrower than isTimeoutError, which also classifies Go's HTTP/2 idle-ping
// teardown (http2ConnectionLostSubstring) as a timeout so the 408/502 split
// stays stable. That teardown means a *pooled* connection went silent and
// got pinged out -- a pool-hygiene event, not evidence this credential is
// currently unresponsive -- so it must not feed a ban keyed on "never
// responded at all".
//
// The check is deliberately narrow: only the transport's own
// ResponseHeaderTimeout error text qualifies. The other timeout kinds all
// implement net.Error with Timeout()==true too (a dial timeout reads
// "dial tcp ...: i/o timeout", the client's own deadline reads "context
// deadline exceeded"), so a net.Error-based check would ban a credential for
// failures that say nothing about its health.
func isAttemptTimeoutError(err error) bool {
	if err == nil {
		return false
	}
	// The header timeout is a transport error, not a context deadline: the
	// request's context stays live, only the transport's wait for headers
	// expired. So this is a text match, deliberately.
	return strings.Contains(err.Error(), responseHeaderTimeoutSubstring)
}

// isClientContextCanceled reports whether r's own context is already
// canceled — i.e. the client itself gave up (closed the connection, hit its
// own request timeout) before AIR finished talking to any upstream. Checked
// directly against r.Context().Err() rather than pattern-matching the
// transport error returned by p.client.Do, so it can't be confused with
// isClientDisconnectError's EPIPE/ECONNRESET cases: for an *outbound* call
// (AIR -> provider) those mean the connection to the *provider* broke, a
// genuine upstream failure, not the inbound client having left. A canceled
// r.Context() is unambiguous either way: it's used as the parent context for
// every upstream request instead of the incoming request's own connection
// (see upstreamRequestContext), so it can only become Done via the client
// disconnecting or the handler itself returning.
func isClientContextCanceled(r *http.Request) bool {
	if r == nil {
		return false
	}
	return errors.Is(r.Context().Err(), context.Canceled)
}

// isClientCanceledTransportError reports whether attemptErr -- the error a
// specific credential attempt just failed with -- was actually *caused* by
// the client disconnecting, as opposed to r's context merely being canceled
// at some point during a longer retry sequence for an unrelated reason.
//
// The two checks answer different questions and neither alone is enough:
// isClientContextCanceled(r) alone would also fire for a credential attempt
// that failed for a genuine, unrelated reason (e.g. a real ECONNREFUSED)
// simply because the client *happened* to also give up around the same
// time -- plausible whenever AIR's retry/fallback sequence takes long enough
// that the client's own (often shorter) timeout elapses before AIR finishes
// working through a real outage. Misclassifying that as client_canceled
// would hide a genuine multi-credential outage from fail2ban/ERROR-level
// alerting exactly when it matters most. Conversely, checking only
// errors.Is(attemptErr, context.Canceled) without isClientContextCanceled(r)
// would fire on a transport that returns a bare context.Canceled for
// reasons unrelated to r's own context (see the "transport error" case in
// client_error_messages_test.go, which relies on exactly this not
// happening). Requiring both pins the classification to the one case that
// actually matters: THIS attempt failed specifically because the client's
// own context is what unblocked p.client.Do.
func isClientCanceledTransportError(r *http.Request, attemptErr error) bool {
	return errors.Is(attemptErr, context.Canceled) && isClientContextCanceled(r)
}

// isClientDisconnectError checks if an error indicates the client disconnected
// (broken pipe, connection reset, context canceled). These are expected during
// normal operation and should be logged at lower severity.
func isClientDisconnectError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) {
		return true
	}
	if errors.Is(err, syscall.EPIPE) {
		return true
	}
	if errors.Is(err, syscall.ECONNRESET) {
		return true
	}
	msg := err.Error()
	return strings.Contains(msg, "write: broken pipe") ||
		strings.Contains(msg, "connection reset by peer")
}

func (p *Proxy) recordAbortedRequest(credential, endpoint, model string) {
	if p == nil || p.metrics == nil {
		return
	}
	p.metrics.RecordAbortedRequest(credential, endpoint, model)
}

func metricModelID(fallback string, logCtx *RequestLogContext) string {
	if logCtx != nil && logCtx.ModelID != "" {
		return logCtx.ModelID
	}
	return fallback
}

func endpointFromLogContext(logCtx *RequestLogContext) string {
	if logCtx == nil {
		return ""
	}
	return endpointFromRequest(logCtx.Request)
}

func endpointFromRequest(r *http.Request) string {
	if r != nil && r.URL != nil {
		return r.URL.Path
	}
	return ""
}

// extractErrorMessage returns the raw error response body as a string
// The HTTP status code is captured separately in error_code
func extractErrorMessage(body []byte) string {
	if len(body) == 0 {
		return ""
	}

	// Return raw body (truncate if too large)
	const maxLen = 512
	if len(body) > maxLen {
		return string(body[:maxLen]) + "..."
	}
	return string(body)
}

// maxErrorBodyRawBytes bounds RequestLogContext.ErrorBodyRaw so one
// pathological provider error (e.g. echoing back an oversized prompt in a
// validation message) can't inflate a single Kafka kafkalog.RawBodyEvent
// unreasonably.
// Larger than extractErrorMessage's 512-byte cap on purpose: this field
// exists specifically so operators can see a provider failure in full,
// where the short error_message got cut off.
const maxErrorBodyRawBytes = 16 * 1024

// noteErrorCode records the classifier's code for an upstream error from the
// complete body. Called wherever a provider error body is in hand before
// ErrorBodyRaw's bound cuts it: the decisive marker can sit past 16 KiB.
func (logCtx *RequestLogContext) noteErrorCode(statusCode int, body []byte) {
	if logCtx == nil || len(body) == 0 {
		return
	}
	// The generic codes say only that the classifier recognized nothing; the
	// contract is that error_code is omitted then, not filled with a placeholder.
	if code := upstreamerror.LogErrorCode(statusCode, body); code != "" && code != "invalid_request" && code != "api_error" {
		logCtx.errorCodeHint = code
	}
}

// extractErrorBodyRaw returns the raw upstream error response body,
// untruncated up to maxErrorBodyRawBytes. Only ever called from failure
// paths (see call sites) — never populated for a successful response.
func extractErrorBodyRaw(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	if len(body) > maxErrorBodyRawBytes {
		return string(body[:maxErrorBodyRawBytes]) + "..."
	}
	return string(body)
}

// ErrorOrigin names the specific code path that produced a failure outcome,
// independent of ErrorMsg's free text — a short, fixed, greppable/filterable
// tag rather than a message meant for a human to read once. It exists
// because several failure paths (most notably the ones that end in 502) have
// no upstream body to show at all (ErrorBodyRaw empty: the provider never
// responded), so RawBodyEvent.ResponseBody alone can't distinguish "every
// credential's connection attempt failed" from "the response was too big to
// read" from "a mid-stream error's text didn't match any known signal" — all
// three currently surface as an indistinguishable bare 502 unless the
// operator parses ErrorMsg's prose by hand. Set alongside ErrorMsg/HTTPStatus
// at each distinct failure call site; empty when a failure's cause is already
// self-evident from HTTPStatus/ErrorBodyRaw alone (e.g. a plain classified
// 4xx with the real provider text attached).
type ErrorOrigin string

const (
	// ErrorOriginAllAttemptsExhausted: every direct-provider credential (and
	// fallback) attempt failed at the transport level — no HTTP response was
	// ever received from anyone. See proxyRequest's "All provider attempts
	// failed" tail.
	ErrorOriginAllAttemptsExhausted ErrorOrigin = "all_attempts_exhausted"
	// ErrorOriginProxyForwardError: same as ErrorOriginAllAttemptsExhausted,
	// but for an AIR-to-AIR proxy-type credential chain (base_url pointing at
	// another AIR instance) — see proxyRequest's "Proxy forward error" tail.
	ErrorOriginProxyForwardError ErrorOrigin = "proxy_forward_error"
	// ErrorOriginResponseTooLarge: the upstream response body exceeded the
	// configured read-size limit (ErrResponseBodyTooLarge). Treated as fatal
	// — another credential's response would likely be just as large — so
	// this is a final outcome, never retried.
	ErrorOriginResponseTooLarge ErrorOrigin = "response_too_large"
	// ErrorOriginUnclassifiedStreamError: a provider streamed a terminal
	// error event whose embedded message/type/code didn't match any of
	// statusCodeFromErrorSignals' known keywords, so the status defaulted to
	// 502 as a catch-all rather than a genuine "bad gateway" diagnosis.
	ErrorOriginUnclassifiedStreamError ErrorOrigin = "unclassified_stream_error"
	// ErrorOriginWebSocketStreamError: a native Realtime WebSocket turn
	// ended with outcome "stream_error".
	ErrorOriginWebSocketStreamError ErrorOrigin = "websocket_stream_error"
	// ErrorOriginFanOutRateLimited: a fanned-out embeddings request (one
	// upstream call per input) ran out of this router's RPM/TPM headroom on
	// every credential it could use before all of its inputs were sent.
	// Answered with 429; no credential failed, so nothing reached fail2ban.
	ErrorOriginFanOutRateLimited ErrorOrigin = "fan_out_rate_limited"
	// ErrorOriginAllCredentialsRateLimited: the credential cascade ran out
	// because every candidate was over its rate limit (RPM/TPM saturated) and
	// no attempt produced a response to relay. Distinct from
	// ErrorOriginAllAttemptsExhausted: that one means the credentials failed
	// (transport errors, bans), while this one means they were all simply
	// momentarily over their limit. Carries 429 with a Retry-After, not 502 —
	// the model answers normally once the window rolls over, so reporting it
	// as an outage misstates the cause and leaves the client retrying blindly.
	ErrorOriginAllCredentialsRateLimited ErrorOrigin = "all_credentials_rate_limited"
	// ErrorOriginNoCredentialsForModel: the credential cascade found no
	// candidate at all before any attempt was made -- the model has no
	// credential visible to this caller, or every candidate is excluded,
	// banned or health-dead. Carries 429 ("No credentials available for
	// model X") or 503 ("No permitted route available" when the caller's
	// scope restricts credentials and the operator has to change the policy).
	// Distinct from ErrorOriginAllCredentialsRateLimited: there candidates
	// existed but were momentarily over their RPM/TPM. The two need
	// different alerts -- this one is a pool/configuration problem, that one
	// is momentary capacity.
	ErrorOriginNoCredentialsForModel ErrorOrigin = "no_credentials_for_model"
	// ErrorOriginProviderRateLimited: an attempt got a 429 from the provider
	// (the upstream account is over its own rate limit) and a later attempt
	// failed on the transport, so no response was left to relay. Distinct from
	// ErrorOriginAllCredentialsRateLimited, which is the router's own limiter
	// refusing the candidates: here the upstream itself reported the limit.
	// Carries 429 with a Retry-After, not 502 — the model answers normally
	// once the window rolls over, so reporting it as an outage misstates the
	// cause and leaves the client retrying blindly.
	ErrorOriginProviderRateLimited ErrorOrigin = "provider_rate_limited"
	// ErrorOriginProviderRequestRejected: an attempt got a 4xx from the
	// provider that describes the REQUEST (a bad prompt, a content-policy
	// refusal, an unknown model) and a later attempt failed on the transport,
	// so no response was left to relay. The provider's status is relayed as
	// it is, instead of a 502 that blames the provider for being broken:
	// every credential would refuse the same request the same way, so
	// telling the client to retry only sends it around the pool again.
	ErrorOriginProviderRequestRejected ErrorOrigin = "provider_request_rejected"
	// ErrorOriginImagePolicyCache identifies a cached refusal before any provider attempt.
	ErrorOriginImagePolicyCache ErrorOrigin = "image_policy_cache"
	// ErrorOriginClientCanceled: the client disconnected (closed the
	// connection, or its own request timeout fired) before any credential
	// attempt produced a response — see isClientContextCanceled. Distinct
	// from ErrorOriginAllAttemptsExhausted/ErrorOriginProxyForwardError:
	// those name a genuine upstream transport failure, while this one means
	// no upstream failure occurred at all, AIR just gave up because the
	// original caller already left. Carries StatusClientClosedRequest (499),
	// not 502, and is deliberately excluded from fail2ban/credential-error
	// accounting (see the isClientContextCanceled checks in the retry loops)
	// since it reflects the client's behavior, not the credential's.
	ErrorOriginClientCanceled ErrorOrigin = "client_canceled"
)

// StatusClientClosedRequest is the nginx-convention status (not defined by
// net/http) used to record that a request ended because the client itself
// disconnected before any response was available — as opposed to 502, which
// would claim an upstream transport failure that never actually happened.
// Never meaningfully delivered to the client (which is already gone by the
// time this is decided); it exists for accurate logging/metrics/raw-body
// classification.
const StatusClientClosedRequest = monitoring.StatusClientClosedRequest

// sensitiveRequestBodyFields are the top-level JSON keys that carry the
// client's own prompt/conversation content, across the request shapes AIR
// accepts: messages (chat completions, Anthropic native), prompt (legacy
// completions), input (Responses API, embeddings), instructions (Responses
// API system prompt), contents (Gemini/Vertex native). Every one of these
// shapes carries the field at the top level -- never nested inside e.g. a
// tool's JSON-Schema parameters -- so redactSensitiveFields matches only at
// the top level, not by name anywhere in the tree, and swaps each for a
// role/count-preserving placeholder. Everything else in the body -- model,
// tools, tool_choice, temperature, response_format, user, metadata, ... --
// goes through maskClientParams instead, which keeps the request's shape and
// parameters but masks the client-written values inside them, even if a
// tool parameter happens to share one of these names.
var sensitiveRequestBodyFields = map[string]struct{}{
	"messages":     {},
	"system":       {},
	"prompt":       {},
	"input":        {},
	"contents":     {},
	"instructions": {},
}

// redactRequestBodyForLogging returns body with sensitiveRequestBodyFields
// replaced by shape-preserving placeholders (role and count kept, actual
// text dropped) and every other client-written value masked by
// maskClientParams, for the client-request-body opt-in
// (kafka.raw_bodies.store_raw_body). Fails closed: ("", false) when body
// isn't valid JSON (multipart, binary, malformed) rather than risk shipping
// unredacted content, since the whole point of this function is the safety
// gate on that opt-in.
func redactRequestBodyForLogging(body []byte) (string, bool) {
	var parsed map[string]any
	if err := json.Unmarshal(body, &parsed); err != nil {
		return "", false
	}
	redactSensitiveFields(parsed)
	maskClientParams(parsed)
	out, err := json.Marshal(parsed)
	if err != nil {
		return "", false
	}
	return string(out), true
}

// redactSensitiveFields replaces sensitiveRequestBodyFields found at the
// top level of parsed via redactFieldValueShape, in place. Every shape AIR
// accepts (chat completions, legacy completions, Responses API, Anthropic
// native, Gemini/Vertex native) carries these as top-level request fields,
// never nested inside e.g. a tool's JSON-Schema parameters -- so unlike an
// earlier version of this function, this does NOT recurse into unrelated
// keys (tools, tool_choice, response_format, ...) looking for name
// collisions. Those are request parameters whose shape must survive for
// error analysis (maskClientParams masks only the values inside them), and
// a tool parameter happening to be named "input" or "messages" is not
// conversation content.
func redactSensitiveFields(parsed map[string]any) {
	for key, child := range parsed {
		if _, sensitive := sensitiveRequestBodyFields[key]; sensitive {
			parsed[key] = redactFieldValueShape(child)
		}
	}
}

// loggableStringFields are the only keys whose string values maskClientParams
// keeps verbatim: what was called (model, the JSON-Schema
// type/format/required/$ref that make up a tool's shape) and
// request parameters drawn from a fixed, provider-defined vocabulary
// (reasoning effort, service tier, image size, ...). None of these is text
// the client writes, and together they're what an error analysis needs --
// which model, which tool, which structured-output mode, which effort.
// Deliberately an allowlist rather than a list of known content fields: AIR
// proxies any path and any body shape, and such a list is never complete --
// the previous one leaked tool and response_format/text schema descriptions,
// user, metadata, prediction content, a web search tool's user_location and
// MCP authorization tokens. A string under any key not listed here is masked,
// so an unknown parameter costs at worst a "[REDACTED]" in a debug log.
var loggableStringFields = map[string]struct{}{
	// What was called, and the request's structural shape.
	"model":    {},
	"type":     {},
	"format":   {},
	"required": {},
	"$ref":     {},
	// Enumerated request parameters.
	"tool_choice":            {},
	"function_call":          {},
	"service_tier":           {},
	"reasoning_effort":       {},
	"effort":                 {},
	"summary":                {},
	"verbosity":              {},
	"truncation":             {},
	"include":                {},
	"modalities":             {},
	"search_context_size":    {},
	"search_types":           {},
	"prompt_cache_retention": {},
	"ttl":                    {},
	"previous_response_id":   {},
	"encoding_format":        {},
	"response_format":        {},
	"output_format":          {},
	"quality":                {},
	"size":                   {},
	"style":                  {},
	"background":             {},
	"moderation":             {},
	"input_fidelity":         {},
	"voice":                  {},
	"seconds":                {},
	"thinking_level":         {},
	"aspect_ratio":           {},
	"image_size":             {},
	// Gemini's generationConfig, its imageConfig and their top-level aliases.
	"responseMimeType":   {},
	"responseModalities": {},
	"thinkingLevel":      {},
	"mediaResolution":    {},
	"aspectRatio":        {},
	"imageSize":          {},
}

// definitionStringFields are loggable like loggableStringFields, but only in
// scopeDefinition, where they name a tool, function, schema or MCP server.
// Anywhere else "name" may as well be a person's.
var definitionStringFields = map[string]struct{}{
	"name":         {},
	"server_label": {},
}

// definitionFields are the fields whose objects define or pick tools,
// functions, MCP servers and structured-output formats (scopeDefinition).
var definitionFields = map[string]struct{}{
	"tools":              {},
	"functions":          {},
	"tool_choice":        {},
	"function_call":      {},
	"response_format":    {},
	"text":               {},
	"output_config":      {},
	"mcp_servers":        {},
	"responseSchema":     {}, // Gemini's generationConfig
	"responseJsonSchema": {},
}

// paramObjectFields are the fields whose objects hold more request
// parameters, so the allowlists apply inside them as at the top level. Any
// other object -- extra_body, a vendor extension, the client's own data --
// is scopeOpaque.
var paramObjectFields = map[string]struct{}{
	"reasoning":          {},
	"thinking":           {},
	"stream_options":     {},
	"audio":              {},
	"prediction":         {},
	"web_search_options": {},
	"cache_control":      {},
	"generationConfig":   {},
	"thinkingConfig":     {},
	"imageConfig":        {},
	"image_config":       {},
}

// loggableNumberFields are the only keys whose numbers maskClientParams
// keeps: sampling and length limits, and a tool schema's size/range
// constraints. Any other number is masked like a string -- the client picks
// a seed, a numeric user ID or a phone number just as freely.
var loggableNumberFields = map[string]struct{}{
	"temperature":           {},
	"top_p":                 {},
	"top_k":                 {},
	"presence_penalty":      {},
	"frequency_penalty":     {},
	"n":                     {},
	"max_tokens":            {},
	"max_completion_tokens": {},
	"max_output_tokens":     {},
	"budget_tokens":         {},
	"thinking_budget":       {},
	// Gemini's generationConfig.
	"topP":            {},
	"topK":            {},
	"maxOutputTokens": {},
	"thinkingBudget":  {},
	// JSON Schema.
	"minimum":    {},
	"maximum":    {},
	"minLength":  {},
	"maxLength":  {},
	"minItems":   {},
	"maxItems":   {},
	"multipleOf": {},
}

// loggableBoolFields are the only keys whose booleans maskClientParams
// keeps: request flags and a schema's additionalProperties. A boolean under
// any other key is a fact about the client's data ({"is_vip": true}).
var loggableBoolFields = map[string]struct{}{
	"stream":                    {},
	"store":                     {},
	"background":                {},
	"parallel_tool_calls":       {},
	"disable_parallel_tool_use": {},
	"logprobs":                  {},
	"echo":                      {},
	"include_usage":             {},
	"includeThoughts":           {},
	"strict":                    {},
	"additionalProperties":      {},
}

// freeFormClientFields are containers whose contents are the client's own
// data, keys chosen freely and values alike: metadata, MCP headers, a web
// search tool's user_location or Gemini's latLng, logit_bias (keyed by token
// ID) and JSON-Schema literal values (enum/const/default/examples, which may
// be whole objects). maskFreeForm keeps only their size: a key can leak as
// much as a value ({"metadata": {"ivan@acme.ru": true}}), and a location's
// coordinates are as personal as its city.
var freeFormClientFields = map[string]struct{}{
	"metadata":      {},
	"headers":       {},
	"user_location": {},
	"latLng":        {},
	"lat_lng":       {},
	"logit_bias":    {},
	"enum":          {},
	"const":         {},
	"default":       {},
	"examples":      {},
}

// jsonSchemaNameMaps are the JSON-Schema keywords whose object keys are
// property/definition names picked by the tool author, not request field
// names, so loggableStringFields/freeFormClientFields must not be looked up
// by them: a tool parameter named "metadata", "default" or "description" is
// still a schema and keeps its type/format like any other parameter. Only
// honored in scopeDefinition; elsewhere "properties" is just a key.
var jsonSchemaNameMaps = map[string]struct{}{
	"properties":        {},
	"patternProperties": {},
	"$defs":             {},
	"definitions":       {},
}

// maskScope is the kind of object a value sits in. The allowlists hold
// generic words -- name, type, summary, stream -- that mean what they
// assume only where the request API defines them, not in the client's own
// objects.
type maskScope int

const (
	// scopeParams is the top level and paramObjectFields.
	scopeParams maskScope = iota
	// scopeDefinition is everything under definitionFields.
	scopeDefinition
	// scopeOpaque is any other object and everything in it: every value is
	// masked, only keys are kept.
	scopeOpaque
)

// nestedScope returns the scope of an object found under key in scope.
func nestedScope(scope maskScope, key string) maskScope {
	if scope != scopeParams {
		return scope
	}
	if _, ok := definitionFields[key]; ok {
		return scopeDefinition
	}
	if _, ok := paramObjectFields[key]; ok {
		return scopeParams
	}
	return scopeOpaque
}

// maskClientParams masks, in place, every client-written value in parsed
// outside sensitiveRequestBodyFields (those are redactSensitiveFields's
// job): a string, number or boolean becomes "[REDACTED]" unless it's
// outside scopeOpaque and its key is in loggableStringFields (or
// definitionStringFields, in scopeDefinition), loggableNumberFields or
// loggableBoolFields respectively, and a freeFormClientFields container is
// replaced by maskFreeForm. Object keys are kept, so tools, response_format,
// text.format, web_search_options, ... stay readable in the log: which
// parameters a tool declares and of which types, but not the text
// describing them. This covers tool descriptions at any depth in every
// "tools" dialect (OpenAI tools[].function, Anthropic tools[].input_schema,
// Responses API flat tools[], Gemini function_declarations) and the legacy
// "functions" field, structured-output schemas,
// user/safety_identifier/prompt_cache_key/seed, prediction content, a FIM
// suffix, and MCP server URLs and tokens.
func maskClientParams(parsed map[string]any) {
	for key, child := range parsed {
		if _, sensitive := sensitiveRequestBodyFields[key]; sensitive {
			continue
		}
		parsed[key] = maskClientValue(key, child, scopeParams)
	}
}

// maskClientValue masks value, found under key in an object of the given
// scope, per maskClientParams's rules. Array elements inherit the array's
// key, so "required": [...] and a JSON-Schema "type": ["string", "null"]
// survive while "stop": [...] doesn't.
func maskClientValue(key string, value any, scope maskScope) any {
	if _, freeForm := freeFormClientFields[key]; freeForm {
		return maskFreeForm(value)
	}
	var loggable bool
	switch v := value.(type) {
	case string:
		_, loggable = loggableStringFields[key]
		if _, name := definitionStringFields[key]; name && scope == scopeDefinition {
			loggable = true
		}
	case float64:
		_, loggable = loggableNumberFields[key]
	case bool:
		_, loggable = loggableBoolFields[key]
	case []any:
		for i, item := range v {
			v[i] = maskClientValue(key, item, scope)
		}
		return v
	case map[string]any:
		if _, namesSchemas := jsonSchemaNameMaps[key]; namesSchemas && scope == scopeDefinition {
			for name, schema := range v {
				// name is a property name, schema its schema.
				v[name] = maskClientValue("", schema, scope)
			}
			return v
		}
		inner := nestedScope(scope, key)
		for childKey, child := range v {
			v[childKey] = maskClientValue(childKey, child, inner)
		}
		return v
	default: // null
		return value
	}
	if loggable && scope != scopeOpaque {
		return value
	}
	return "[REDACTED]"
}

// maskFreeForm replaces a freeFormClientFields value with a placeholder that
// keeps only its size: an object becomes "[REDACTED: N keys]", an array
// keeps its length with each element replaced the same way, and anything
// else becomes "[REDACTED]".
func maskFreeForm(value any) any {
	switch v := value.(type) {
	case []any:
		for i, item := range v {
			v[i] = maskFreeForm(item)
		}
		return v
	case map[string]any:
		return fmt.Sprintf("[REDACTED: %d keys]", len(v))
	default:
		return "[REDACTED]"
	}
}

// redactFieldValueShape blanks a sensitive field's actual content while
// keeping enough shape to debug with. For a messages-style array (each
// element an object with e.g. "role"/"type"), keeps those identifying keys
// per element and replaces the rest with a single "content": "[REDACTED]"
// placeholder -- preserving turn count and roles without the text. Known
// limitation: shapes that don't use "role"/"type"/"content" (e.g. Gemini's
// content.parts) aren't specially preserved and just collapse to the
// generic placeholder. Anything else (a plain string, or an array of plain
// strings as with embeddings' `input`) becomes a flat "[REDACTED]".
func redactFieldValueShape(value any) any {
	items, ok := value.([]any)
	if !ok {
		return "[REDACTED]"
	}
	result := make([]any, len(items))
	for i, item := range items {
		obj, ok := item.(map[string]any)
		if !ok {
			result[i] = "[REDACTED]"
			continue
		}
		redacted := map[string]any{"content": "[REDACTED]"}
		if role, ok := obj["role"]; ok {
			redacted["role"] = role
		}
		if typ, ok := obj["type"]; ok {
			redacted["type"] = typ
		}
		result[i] = redacted
	}
	return result
}

// mapHTTPStatusToErrorClass maps HTTP status codes to LiteLLM exception class names
// Reference: https://docs.litellm.ai/docs/exception_mapping
//
// The mapping is a pure function of the status: no body, no attempt history,
// no mutable state. That is what makes error_class idempotent -- re-deriving it
// from a stored http_status always returns the value that was stored, so a
// second pass over a spend row (analytics, a replay, a downstream router that
// re-classifies an AIR error) cannot drift. Anything that reads provider text
// belongs in ClassifyBadRequest (4xx), not here: a 5xx body is not stable
// across providers and must not change the class.
//
// The 5xx cases are spelled out rather than folded into one fallback because
// the distinction is operational: a timeout, an overloaded provider and a
// broken connection need different responses from an operator and from the
// retry policy, and collapsing them loses that. Only the genuinely
// unclassified remainder shares the APIConnectionError catch-all.
func mapHTTPStatusToErrorClass(statusCode int) string {
	switch statusCode {
	case http.StatusBadRequest:
		return "BadRequestError"
	case http.StatusUnauthorized:
		return "AuthenticationError"
	case http.StatusPaymentRequired:
		return "InsufficientQuotaError"
	case http.StatusForbidden:
		return "PermissionDeniedError"
	case http.StatusNotFound:
		return "NotFoundError"
	case http.StatusRequestTimeout:
		return "Timeout"
	case http.StatusUnprocessableEntity:
		return "UnprocessableEntityError"
	case http.StatusTooManyRequests:
		return "RateLimitError"
	case http.StatusNotImplemented:
		// The provider does not implement what the request asked for -- a
		// property of the route, not of the connection. Keeping it out of the
		// connection catch-all below is what lets an operator tell "we call an
		// endpoint this provider lacks" from "the provider is unreachable".
		return "InternalServerError"
	case http.StatusBadGateway:
		return "APIConnectionError"
	case http.StatusServiceUnavailable:
		return "ServiceUnavailableError"
	case http.StatusGatewayTimeout:
		// The provider took too long -- the same failure a 408 reports from the
		// other side, and LiteLLM's own mapping agrees (both are "Timeout").
		// This also keeps a 504 stable across an AIR-to-AIR hop: the downstream
		// router derives its class from this status, so it must not disagree
		// with the router that produced it.
		return "Timeout"
	case http.StatusHTTPVersionNotSupported:
		return "APIConnectionError"
	case http.StatusInsufficientStorage:
		return "ServiceUnavailableError"
	case http.StatusInternalServerError:
		return "InternalServerError"
	case StatusClientClosedRequest:
		// Not a real provider/LiteLLM exception class (this status never
		// reaches a client) -- distinguishes a client-side cancellation from
		// both a genuine 4xx (BadRequestError) and a genuine upstream 5xx
		// (APIConnectionError), which the >=400/>=500 default below would
		// otherwise collapse it into.
		return "ClientDisconnected"
	default:
		switch {
		case statusCode >= 400 && statusCode < 500:
			return "BadRequestError"
		case statusCode == 529:
			// Cloudflare/Anthropic "site is overloaded": an overload signal, the
			// same one 503 carries.
			return "ServiceUnavailableError"
		case statusCode >= 500 && statusCode < 600:
			// An upstream 5xx nobody modelled: still a connection-level failure,
			// which is what APIConnectionError means.
			return "APIConnectionError"
		}
		return "APIError"
	}
}

func (logCtx *RequestLogContext) applyWebSearchUsageDefaults(usage *converter.TokenUsage, status string) {
	if logCtx == nil || status != "success" {
		return
	}
	if logCtx.WebSearchContextSize != "" {
		usage.WebSearchContextSize = logCtx.WebSearchContextSize
	}
}

// applyCostMargin adds the configured markup of the key's hierarchy
// (see TokenInfo.CostMargin) for the requested model and the selected
// credential's provider on top of already calculated costs, the same way
// litellm.cost_calculator._apply_cost_margin does. The model is matched by the
// requested name, then by the models it resolves to, so a model's margin also
// applies to a request through its alias.
func (logCtx *RequestLogContext) applyCostMargin(costs *converter.TokenCosts) {
	logCtx.applyCostMarginFor(logCtx.Credential, logCtx.RealModelID, costs)
}

// applyCostMarginFor is applyCostMargin for an explicit route: the retry-time
// budget check prices a CANDIDATE that has not been installed on logCtx yet
// (its credential and real model are applied only once the candidate is
// actually used), so looking at logCtx.Credential/logCtx.RealModelID there
// would take the previous route's provider and real model for the margin.
func (logCtx *RequestLogContext) applyCostMarginFor(cred *config.CredentialConfig, realModelID string, costs *converter.TokenCosts) {
	var provider config.ProviderType
	if cred != nil {
		provider = cred.Type
	}
	canonical := logCtx.CanonicalModelID
	if logCtx.publicAliasTarget != "" {
		canonical = logCtx.publicAliasTarget
	}
	candidates := modelNameCandidates(logCtx.PublicModelID, canonical, logCtx.ModelID)
	margin, ok := logCtx.TokenInfo.CostMargin(string(provider), append(candidates, realModelID)...)
	if !ok {
		return
	}
	costs.MarginPercent = margin.Percentage
	costs.MarginFixedAmount = margin.FixedAmount
	costs.MarginTotalAmount = costs.TotalCost*margin.Percentage + margin.FixedAmount
	costs.TotalCost += costs.MarginTotalAmount
}

// costBreakdownMap is the per-component cost breakdown, shared by the spend-log
// metadata's cost_breakdown and the X-Cost-Breakdown response header so the two
// can never drift. tool_usage_cost sums every built-in tool charge below; each of
// its parts is already part of total_cost.
func costBreakdownMap(costs *converter.TokenCosts) map[string]interface{} {
	if costs == nil {
		return nil
	}
	return map[string]interface{}{
		"input_cost":                 costs.InputCost,
		"output_cost":                costs.OutputCost,
		"reasoning_cost":             costs.ReasoningCost,
		"cached_input_cost":          costs.CachedInputCost,
		"explicit_cache_read_cost":   costs.ExplicitCachedInputCost,
		"cache_creation_cost":        costs.CacheCreationCost,
		"audio_input_cost":           costs.AudioInputCost,
		"image_cost":                 costs.ImageCost,
		"video_input_cost":           costs.VideoInputCost,
		"total_cost":                 costs.TotalCost,
		"original_cost":              costs.TotalCost - costs.MarginTotalAmount,
		"margin_percent":             costs.MarginPercent,
		"discount_amount":            0.0,
		"tool_usage_cost":            costs.ToolUsageCost,
		"web_search_cost":            costs.WebSearchCost,
		"web_fetch_cost":             costs.WebFetchCost,
		"moonshot_search_cost":       costs.MoonshotSearchCost,
		"moonshot_search_pro_cost":   costs.MoonshotSearchProCost,
		"moonshot_fetch_cost":        costs.MoonshotFetchCost,
		"x_search_cost":              costs.XSearchCost,
		"code_execution_cost":        costs.CodeExecutionCost,
		"attachment_search_cost":     costs.AttachmentSearchCost,
		"collections_search_cost":    costs.CollectionsSearchCost,
		"image_generation_tool_cost": costs.ImageGenerationToolCost,
		"discount_percent":           0.0,
		"margin_fixed_amount":        costs.MarginFixedAmount,
		"margin_total_amount":        costs.MarginTotalAmount,
	}
}

// spendStopInfo is the stop reason the spend row records next to its usage.
type spendStopInfo struct {
	reason, category string
	unbilledRefusal  bool
}

// buildMetadata builds metadata JSON with user/team alias, usage, cost, and optional error info
func buildMetadata(hashedToken string, tokenInfo *litellmdb.TokenInfo, errorMsg string, httpStatus int, usage *converter.TokenUsage, requesterIP string, costs *converter.TokenCosts, modelID string, overheadMs float64, upstreamSendDelayMs float64, kafkaFallbackReason string, errorClass string, stop ...spendStopInfo) string {
	var userID, teamID, organizationID string
	if tokenInfo != nil {
		userID = tokenInfo.UserID
		teamID = tokenInfo.TeamID
		organizationID = tokenInfo.OrganizationID
	}

	// Build usage_object and additional_usage_values
	promptTokensDetails := map[string]interface{}{
		"text_tokens":                  nil,
		"audio_tokens":                 0,
		"image_tokens":                 nil,
		"video_tokens":                 0,
		"cached_tokens":                0,
		"cached_audio_tokens":          0,
		"cache_creation_tokens":        0,
		"cache_creation_token_details": nil,
		"cache_type":                   nil,
	}
	completionTokensDetails := map[string]interface{}{
		"text_tokens":                nil,
		"audio_tokens":               0,
		"image_tokens":               nil,
		"reasoning_tokens":           0,
		"accepted_prediction_tokens": 0,
		"rejected_prediction_tokens": 0,
	}
	serverToolUse := map[string]interface{}{
		"web_search_requests":     0,
		"web_search_context_size": nil,
	}

	var usageObject interface{}
	if usage != nil {
		normalizedUsage := *usage
		usage = normalizedUsage.Normalize()
		promptTokensDetails["audio_tokens"] = usage.AudioInputTokens
		promptTokensDetails["image_tokens"] = usage.ImageTokens
		promptTokensDetails["video_tokens"] = usage.VideoInputTokens
		promptTokensDetails["cached_tokens"] = usage.CachedInputTokens
		promptTokensDetails["cached_audio_tokens"] = usage.CachedAudioInputTokens
		promptTokensDetails["cache_creation_tokens"] = usage.CacheCreationTokens
		if usage.CacheType != "" {
			promptTokensDetails["cache_type"] = usage.CacheType
		}
		if usage.CacheCreation5mTokens > 0 || usage.CacheCreation1hTokens > 0 {
			promptTokensDetails["cache_creation_token_details"] = map[string]interface{}{
				"ephemeral_5m_input_tokens": usage.CacheCreation5mTokens,
				"ephemeral_1h_input_tokens": usage.CacheCreation1hTokens,
			}
		}
		if usage.CacheCreation12hTokens > 0 {
			promptTokensDetails["cache_write_tokens_details"] = map[string]interface{}{
				"ttl_12h_tokens": usage.CacheCreation12hTokens,
			}
		}
		completionTokensDetails["audio_tokens"] = usage.AudioOutputTokens
		if usage.OutputTextTokens > 0 {
			completionTokensDetails["text_tokens"] = usage.OutputTextTokens
		}
		completionTokensDetails["image_tokens"] = usage.OutputImageTokens
		completionTokensDetails["reasoning_tokens"] = usage.ReasoningTokens
		completionTokensDetails["accepted_prediction_tokens"] = usage.AcceptedPredictionTokens
		completionTokensDetails["rejected_prediction_tokens"] = usage.RejectedPredictionTokens
		serverToolUse["web_search_requests"] = usage.WebSearchRequests
		if usage.WebSearchRequests > 0 {
			serverToolUse["web_search_context_size"] = usage.WebSearchContextSize
		}
		if usage.WebFetchRequests > 0 {
			serverToolUse["web_fetch_requests"] = usage.WebFetchRequests
		}
		// The router's own Moonshot calls are counted apart: they are priced
		// by Moonshot's own tariff, not by the model's built-in search
		// tariff, and the operation's type must be known from the call the
		// router actually made.
		if usage.MoonshotSearchRequests > 0 {
			serverToolUse["moonshot_search_requests"] = usage.MoonshotSearchRequests
		}
		if usage.MoonshotSearchProRequests > 0 {
			serverToolUse["moonshot_search_pro_requests"] = usage.MoonshotSearchProRequests
		}
		if usage.MoonshotFetchRequests > 0 {
			serverToolUse["moonshot_fetch_requests"] = usage.MoonshotFetchRequests
		}
		if usage.DeepSeekSearchCalls > 0 {
			serverToolUse["deepseek_search_calls"] = usage.DeepSeekSearchCalls
		}
		if usage.DeepSeekFetchCalls > 0 {
			serverToolUse["deepseek_fetch_calls"] = usage.DeepSeekFetchCalls
		}
		if usage.DeepSeekImageSearchCalls > 0 {
			serverToolUse["deepseek_image_search_calls"] = usage.DeepSeekImageSearchCalls
		}
		if tokens := usage.ImageToolTokens; tokens.Reported {
			report := map[string]any{
				"input_text_tokens":   tokens.InputText,
				"input_image_tokens":  tokens.InputImage,
				"output_image_tokens": tokens.OutputImage,
				"output_text_tokens":  tokens.OutputText,
			}
			if tokens.Model != "" {
				report["model"] = tokens.Model
			}
			serverToolUse["image_generation_tool_tokens"] = report
		}
		if usage.HasServerToolUsage() {
			serverToolUse["x_search_calls"] = usage.XSearchCalls
			serverToolUse["x_posts_fetched"] = usage.XSearchPosts
			serverToolUse["x_users_fetched"] = usage.XSearchProfiles
			serverToolUse["code_execution_calls"] = usage.CodeExecutionCalls
			serverToolUse["attachment_search_calls"] = usage.AttachmentSearchCalls
			serverToolUse["collections_search_calls"] = usage.CollectionsSearchCalls
			serverToolUse["mcp_calls"] = usage.MCPCalls
			serverToolUse["image_generation_calls"] = usage.ImageToolGenerations
			serverToolUse["image_edit_calls"] = usage.ImageToolEdits
		}
		usageObject = map[string]interface{}{
			"total_tokens":              usage.Total(),
			"prompt_tokens":             usage.PromptTokens,
			"completion_tokens":         usage.CompletionTokens,
			"prompt_tokens_details":     promptTokensDetails,
			"completion_tokens_details": completionTokensDetails,
			"server_tool_use":           serverToolUse,
		}
	}

	additionalUsage := map[string]interface{}{
		"prompt_tokens_details": map[string]interface{}{
			"audio_tokens":                 promptTokensDetails["audio_tokens"],
			"image_tokens":                 promptTokensDetails["image_tokens"],
			"video_tokens":                 promptTokensDetails["video_tokens"],
			"cached_tokens":                promptTokensDetails["cached_tokens"],
			"cached_audio_tokens":          promptTokensDetails["cached_audio_tokens"],
			"cache_creation_tokens":        promptTokensDetails["cache_creation_tokens"],
			"cache_creation_token_details": promptTokensDetails["cache_creation_token_details"],
			"cache_type":                   promptTokensDetails["cache_type"],
		},
		"completion_tokens_details": map[string]interface{}{
			"text_tokens":                completionTokensDetails["text_tokens"],
			"audio_tokens":               completionTokensDetails["audio_tokens"],
			"image_tokens":               completionTokensDetails["image_tokens"],
			"reasoning_tokens":           completionTokensDetails["reasoning_tokens"],
			"accepted_prediction_tokens": completionTokensDetails["accepted_prediction_tokens"],
			"rejected_prediction_tokens": completionTokensDetails["rejected_prediction_tokens"],
		},
		"server_tool_use": serverToolUse,
	}

	// Build cost_breakdown
	var costBreakdown interface{}
	if costs != nil {
		costBreakdown = costBreakdownMap(costs)
	}

	metadata := map[string]interface{}{
		"batch_models":                  nil,
		"usage_object":                  usageObject,
		"user_api_key":                  hashedToken,
		"cost_breakdown":                costBreakdown,
		"applied_guardrails":            []interface{}{},
		"user_api_key_org_id":           organizationID,
		"requester_ip_address":          requesterIP,
		"user_api_key_team_id":          teamID,
		"user_api_key_user_id":          userID,
		"guardrail_information":         nil,
		"model_map_information":         map[string]interface{}{"model_map_key": modelID, "model_map_value": nil},
		"mcp_tool_call_metadata":        nil,
		"additional_usage_values":       additionalUsage,
		"cold_storage_object_key":       nil,
		"litellm_overhead_time_ms":      overheadMs,
		"upstream_send_delay_ms":        upstreamSendDelayMs,
		"vector_store_request_metadata": nil,
		"status":                        "success",
	}
	if usage != nil {
		// For reconciliation with the provider's bill only (xAI
		// cost_in_usd_ticks, aggregators' usage.cost); never part of the price.
		if usage.ProviderCostUSD > 0 {
			metadata["provider_reported_cost"] = usage.ProviderCostUSD
		}
		if usage.ReasoningAccounting != "" {
			metadata["reasoning_tokens_accounting"] = usage.ReasoningAccounting
		}
		// A generation continued over several upstream requests (Gemini long
		// decode): prompt_tokens sums them all, this is the context sent.
		if usage.InitialPromptTokens > 0 {
			metadata["initial_prompt_tokens"] = usage.InitialPromptTokens
		}
	}

	// What ended the answer, so a row with zero output (and possibly zero
	// spend) says why without a trip to the Kafka events.
	if len(stop) > 0 {
		if stop[0].reason != "" {
			metadata["stop_reason"] = stop[0].reason
		}
		if stop[0].category != "" {
			metadata["stop_category"] = stop[0].category
		}
		if stop[0].unbilledRefusal {
			metadata["unbilled_reason"] = "refusal_before_output"
		}
	}

	if tokenInfo != nil {
		if tokenInfo.KeyAlias != "" {
			metadata["user_api_key_alias"] = tokenInfo.KeyAlias
		}
		if tokenInfo.UserAlias != "" {
			metadata["user_api_key_user_alias"] = tokenInfo.UserAlias
		}
		if tokenInfo.TeamAlias != "" {
			metadata["user_api_key_team_alias"] = tokenInfo.TeamAlias
		}
	}

	if errorMsg != "" {
		// errorClass is computed once by logSpendToLiteLLMDB from the same
		// http_status stored in this row, so the row is self-consistent: feeding
		// its own error_code back through mapHTTPStatusToErrorClass returns this
		// exact value. Deriving it here as well would let the row drift from the
		// Kafka events describing the same request.
		metadata["error_information"] = map[string]interface{}{
			"error_message": errorMsg,
			"error_code":    httpStatus,
			"error_class":   errorClass,
		}
		metadata["status"] = "failure"
	}

	// kafkaFallbackReason is set by the caller when publishing this event's
	// Kafka copy failed (e.g. queue full after the 5s backpressure wait, see
	// kafkalog.ErrQueueFull). Flagging it here — in the row that's about to be
	// inserted anyway — lets it be found later via metadata->>'kafka_fallback'
	// (e.g. by a DBA script) and re-published to Kafka, instead of the event
	// being lost entirely when Kafka is degraded. AIR intentionally does not
	// run its own resend job — see internal/litellmdb.Manager.MarkSpendLogKafkaFallback.
	if kafkaFallbackReason != "" {
		metadata["kafka_fallback"] = true
		metadata["kafka_fallback_reason"] = kafkaFallbackReason
	}

	jsonBytes, err := json.Marshal(metadata)
	if err != nil {
		return fmt.Sprintf(`{"user_api_key":"%s","user_api_key_org_id":"%s","user_api_key_team_id":"%s","user_api_key_user_id":"%s"}`, hashedToken, organizationID, teamID, userID)
	}
	return string(jsonBytes)
}

func addAIRSpendMetadata(metadata, eventID, providerResponseID string, isProxyRequest bool, modelID, publicModelID, priceModelID string) string {
	var doc map[string]interface{}
	if json.Unmarshal([]byte(metadata), &doc) != nil || doc == nil {
		// Unmarshal leaves doc nil for a decode error and also for the literal
		// "null"; either way a fresh map is needed before assigning into it.
		doc = make(map[string]interface{})
	}
	spendMetadata, _ := doc["spend_logs_metadata"].(map[string]interface{})
	if spendMetadata == nil {
		spendMetadata = make(map[string]interface{})
		doc["spend_logs_metadata"] = spendMetadata
	}
	spendMetadata["air_event_id"] = eventID
	spendMetadata["accounting_eligible"] = !isProxyRequest
	spendMetadata["is_proxy_request"] = isProxyRequest
	if providerResponseID != "" {
		spendMetadata["provider_response_id"] = providerResponseID
	}
	// Only set when the client used a public alias (e.g. a "-highlimits"
	// pricing tier) that differs from the model billing was actually
	// resolved against (priceModelID, from resolveBillingPrice — falls back
	// to modelID when billing was never resolved for this request), so
	// spend rows can be told apart specifically when the alias changed which
	// price row was used, not merely whenever an alias was present.
	// Deliberately kept out of model_map_information: in upstream LiteLLM
	// that field's value is a model_info/pricing object resolved via
	// litellm.model_cost, not an identifier string, and overloading it
	// risks a type mismatch for any future consumer that parses it against
	// that contract.
	billedAgainst := priceModelID
	if billedAgainst == "" {
		billedAgainst = modelID
	}
	// publicModelID != modelID is required here: without it, a request that never
	// used an alias (publicModelID == modelID) can still get flagged whenever price
	// lookup resolves against realModelID instead of modelID — GetPriceAny may match
	// realModelID's price entry when modelID itself has none, making billedAgainst
	// diverge from publicModelID for a reason unrelated to aliasing.
	if publicModelID != "" && publicModelID != modelID && publicModelID != billedAgainst {
		spendMetadata["public_model_name"] = publicModelID
	}
	encoded, err := json.Marshal(doc)
	if err != nil {
		return metadata
	}
	return string(encoded)
}

func addRequestSpendMetadata(metadata string, logCtx *RequestLogContext) string {
	if logCtx == nil {
		return metadata
	}
	var doc map[string]interface{}
	if json.Unmarshal([]byte(metadata), &doc) != nil || doc == nil {
		doc = make(map[string]interface{})
	}
	if logCtx.Credential != nil {
		doc["credential_name"] = logCtx.Credential.Name
	}
	if logCtx.ActualCredentialName != "" {
		doc["credential_name"] = logCtx.ActualCredentialName
	}
	doc["user_agent"] = getClientUserAgent(logCtx.Request)
	spendMetadata, _ := doc["spend_logs_metadata"].(map[string]interface{})
	if spendMetadata == nil {
		spendMetadata = make(map[string]interface{})
		doc["spend_logs_metadata"] = spendMetadata
	}
	spendMetadata["reasoning_requested"] = logCtx.ReasoningRequested
	if logCtx.ReasoningSource != "" {
		spendMetadata["reasoning_source"] = logCtx.ReasoningSource
	}
	if logCtx.ThinkingMode != "" {
		spendMetadata["thinking_mode"] = logCtx.ThinkingMode
	}
	if logCtx.RequestEndpoint != "" {
		spendMetadata["request_endpoint"] = logCtx.RequestEndpoint
	}
	if logCtx.keptEmbeddings > 0 {
		// The request failed, yet these inputs were embedded (and paid for)
		// upstream: the row's cost is theirs.
		spendMetadata["billed_partial_embeddings"] = map[string]interface{}{
			"embedded_inputs": logCtx.keptEmbeddings,
			"inputs":          logCtx.embeddingInputs,
		}
	}
	encoded, err := json.Marshal(doc)
	if err != nil {
		return metadata
	}
	return string(encoded)
}

func addOrganizationPolicySpendMetadata(metadata string, logCtx *RequestLogContext) string {
	if logCtx == nil {
		return metadata
	}
	var doc map[string]interface{}
	if json.Unmarshal([]byte(metadata), &doc) != nil || doc == nil {
		// Unmarshal leaves doc nil for a decode error and also for the literal
		// "null"; either way a fresh map is needed before assigning into it.
		doc = make(map[string]interface{})
	}
	spendMetadata, _ := doc["spend_logs_metadata"].(map[string]interface{})
	if spendMetadata == nil {
		spendMetadata = make(map[string]interface{})
		doc["spend_logs_metadata"] = spendMetadata
	}
	// vat_included is the organization's own tax treatment, recorded on
	// every request the same way the Kafka spend event does (IncludesVAT()
	// is nil-safe for a key/org with no policy at all) -- never omitted,
	// unlike the policy-specific fields below, which need an actual policy
	// to mean anything and so stay conditional on one existing.
	spendMetadata["vat_included"] = logCtx.OrganizationPolicy.IncludesVAT()
	// billing_price_window likewise is not policy-specific: resolveBillingPrice
	// sets it for every request billed from the default/static registry too
	// (a DeepSeek-style scheduled row with no organization policy at all), so
	// it must not be guarded by the policy check below or that traffic's spend
	// records would never say which window applied.
	if logCtx.PriceWindow != "" {
		spendMetadata["billing_price_window"] = logCtx.PriceWindow
	}
	// billing_tool_price_window is a referenced image_generation_tool_model's
	// own window, set by billingPriceResolver when it resolves that row --
	// deliberately independent of billing_price_window (the PRIMARY model's
	// window), since a scheduled tool model referenced by an unscheduled
	// primary model (or vice versa) can land on a different window, or none.
	if logCtx.ToolPriceWindow != "" {
		spendMetadata["billing_tool_price_window"] = logCtx.ToolPriceWindow
	}
	if logCtx.ToolPriceModelID != "" {
		spendMetadata["billing_tool_price_model_name"] = logCtx.ToolPriceModelID
	}
	if logCtx.OrganizationPolicy.HasCustomPricing() || logCtx.BillingProfileID != "" {
		spendMetadata["billing_profile_id"] = logCtx.BillingProfileID
		// billing_profile_sha256 is overwritten in organization_policy.go's
		// applyPriceSourceToLogCtx when billing_price_source is "db": it must
		// always be the checksum of whatever payload was actually charged,
		// not always the organization's file-loaded profile.
		spendMetadata["billing_profile_sha256"] = logCtx.BillingProfileSHA256
		spendMetadata["billing_price_source"] = logCtx.BillingPriceSource
		if logCtx.BillingProfileVersion != "" {
			spendMetadata["billing_profile_version"] = logCtx.BillingProfileVersion
		}
	}
	if logCtx.OrganizationPolicy != nil {
		spendMetadata["public_model_name"] = logCtx.PublicModelID
		spendMetadata["canonical_model_name"] = logCtx.CanonicalModelID
		spendMetadata["billing_price_model_name"] = logCtx.PriceModelID
		spendMetadata["billing_organization_id"] = logCtx.BillingOrganizationID
	}
	encoded, err := json.Marshal(doc)
	if err != nil {
		return metadata
	}
	return string(encoded)
}

// Identity headers, in priority order. They mirror LiteLLM's user_header_mappings for
// the callers this deployment fronts: the *-Email headers carry the end user
// (LiteLLM role "customer": LiteLLM_EndUserTable / DailyEndUserSpend), the *-Id
// headers carry the internal user id (LiteLLM role "internal_user": the SID recorded
// in SpendLogs and DailyUserSpend for an ownerless service key). X-End-User is AIR's
// original end-user header and stays supported.
var (
	endUserHeaders = []string{"X-AIR-User-Email", "X-End-User", "X-OpenWebUI-User-Email", "X-AirClaw-User-Email"}
	userIDHeaders  = []string{"X-AIR-User-Id", "X-OpenWebUI-User-Id", "X-AirClaw-User-Id"}
)

// maxIdentityHeaderLen bounds an identity value; real emails and Windows SIDs are far
// shorter, and the value ends up in indexed database columns.
const maxIdentityHeaderLen = 256

// firstIdentityHeader returns the first usable value among names. A value is unusable
// when it is empty after trimming, too long, invalid UTF-8 or contains control
// characters; such a header is skipped so a lower-priority one can still apply.
func firstIdentityHeader(r *http.Request, names []string) string {
	if r == nil {
		return ""
	}
	for _, name := range names {
		value := strings.TrimSpace(r.Header.Get(name))
		if value == "" || len(value) > maxIdentityHeaderLen || !utf8.ValidString(value) {
			continue
		}
		if strings.ContainsFunc(value, unicode.IsControl) {
			continue
		}
		return value
	}
	return ""
}

// extractEndUser returns the end user (email) the caller identified via headers.
// The key owner's email is never used as a fallback: see logSpend.
func extractEndUser(r *http.Request) string {
	return firstIdentityHeader(r, endUserHeaders)
}

// extractUserID returns the internal user id the caller identified via headers, or "".
func extractUserID(r *http.Request) string {
	return firstIdentityHeader(r, userIDHeaders)
}

// getClientIP gets the client IP address
func getClientIP(r *http.Request) string {
	// X-Forwarded-For header (first IP)
	if xff := r.Header.Get("X-Forwarded-For"); xff != "" {
		parts := strings.Split(xff, ",")
		return strings.TrimSpace(parts[0])
	}
	// X-Real-IP header
	if xri := r.Header.Get("X-Real-IP"); xri != "" {
		return xri
	}
	// RemoteAddr
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		return r.RemoteAddr
	}
	return host
}

// maxUserAgentLen bounds the User-Agent kept in spend records, in characters. Unlike an
// identity header, a longer value is cut rather than dropped: its start names the client.
const maxUserAgentLen = 256

// getClientUserAgent returns the client's User-Agent as sent, cut to maxUserAgentLen
// characters, or "" when there is none.
func getClientUserAgent(r *http.Request) string {
	if r == nil {
		return ""
	}
	value := r.Header.Get("User-Agent")
	runes := 0
	for i := range value {
		if runes == maxUserAgentLen {
			// Copy the prefix so a queued record does not pin the whole header.
			return strings.Clone(value[:i])
		}
		runes++
	}
	return value
}

// extractVersionSuffix returns the version segment (e.g. "/v1", "/v4") from the
// end of a URL base path, or empty string if none found. Only matches /v followed
// by one or more digits at the very end.
func extractVersionSuffix(baseURL string) string {
	idx := strings.LastIndex(baseURL, "/")
	if idx < 0 {
		return ""
	}
	segment := baseURL[idx:] // e.g. "/v1"
	if len(segment) < 3 || segment[1] != 'v' {
		return ""
	}
	for _, c := range segment[2:] {
		if c < '0' || c > '9' {
			return ""
		}
	}
	return segment
}

// extractVersionPrefix returns the version segment (e.g. "/v1") from the
// beginning of a URL path, or empty string if none found.
func extractVersionPrefix(urlPath string) string {
	if len(urlPath) < 3 || urlPath[0] != '/' || urlPath[1] != 'v' {
		return ""
	}
	i := 2
	for i < len(urlPath) && urlPath[i] >= '0' && urlPath[i] <= '9' {
		i++
	}
	if i == 2 {
		return "" // no digits after /v
	}
	// Must end at string end or next slash
	if i < len(urlPath) && urlPath[i] != '/' {
		return ""
	}
	return urlPath[:i]
}
