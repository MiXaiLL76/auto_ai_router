// Package proxy authenticates client requests, forwards them to upstream provider credentials and serves the health, trace and admin ban endpoints.
package proxy

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"math/rand/v2"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/accountevents"
	"github.com/mixaill76/auto_ai_router/internal/auth"
	"github.com/mixaill76/auto_ai_router/internal/balancer"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	promanutils "github.com/mixaill76/auto_ai_router/internal/converter/proman/utils"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/converter/vertex"
	"github.com/mixaill76/auto_ai_router/internal/deepseektools"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/imagepolicycache"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/limit"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/budget"
	"github.com/mixaill76/auto_ai_router/internal/logger"
	"github.com/mixaill76/auto_ai_router/internal/loopgate"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/moderation"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/moonshottools"
	"github.com/mixaill76/auto_ai_router/internal/proxy/modelutils"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/security"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
	"github.com/mixaill76/auto_ai_router/internal/toolhttp"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
	"github.com/mixaill76/auto_ai_router/internal/utils"
	"github.com/valkey-io/valkey-go"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
)

// DefaultResponseBodyMultiplier is the default multiplier for response body size limit
// relative to maxBodySizeMB. Responses can be larger than requests (e.g., base64 images).
// Can be overridden via Config.ResponseBodyMultiplier.
const DefaultResponseBodyMultiplier = 10

// timeoutAttemptBanDuration is the default for how long a credential is banned
// (for the model that just missed ResponseHeaderTimeout on a real streaming
// attempt) after one attempt never got a response at all. Short on purpose:
// this steers the *next* few requests away from a credential that's currently
// dead/unreachable, not a punishment on the scale of a real provider error
// (429/5xx) — see fail2ban's own thresholds for those. A model or credential
// can override it with attempt_timeout_ban (a negative value disables the ban).
//
// Also used as the retryAfterSeconds hint sent to the health worker via
// reportHealth — when ban decisions are external (banDecisionsExternal),
// this is the only place the ban actually gets decided; this replica picks
// it back up through the normal Redis/banreader round trip like every other
// ban reason. The health worker's own error_code_rules must recognize this
// status code (currently reported as 408) with max_attempts small enough to
// act on a single occurrence, or the ban effectively never happens anywhere.
const timeoutAttemptBanDuration = 30 * time.Second

// maxStreamingClients bounds the per-distinct-ResponseHeaderTimeout client
// cache. Each entry is a full connection pool, and per-model fractional
// overrides make it easy to create many distinct values; past this many the
// oldest entry is evicted (its idle connections closed) instead of growing the
// cache for the life of the process. 64 is far above a realistic number of
// hand-tuned timeouts per deployment.
const maxStreamingClients = 64

// attemptTimeoutReason is the marker the router puts in an outcome event's
// "error" field when the failure was an attempt timeout -- an upstream that
// never sent response headers within the per-attempt budget. The health
// worker reads it to tell this 408 apart from the other ones (a provider
// that was merely slow, and which must keep counting towards the
// soft-failure threshold instead of being banned on the first occurrence).
const attemptTimeoutReason = "attempt_timeout"

// respCtx returns the context of the request that produced this upstream
// response (it carries the OTEL span for log/trace correlation), or
// context.Background() when unavailable (e.g. in unit tests).
func respCtx(resp *http.Response) context.Context {
	if resp == nil || resp.Request == nil {
		return context.Background()
	}
	return resp.Request.Context()
}

func requestWithPath(r *http.Request, path string) *http.Request {
	if r == nil || path == "" || r.URL == nil || r.URL.Path == path {
		return r
	}
	clone := r.Clone(r.Context())
	clone.URL.Path = path
	return clone
}

func upstreamErrorForLog(err error, targetURL string) string {
	if err == nil {
		return ""
	}
	if targetURL == "" {
		return err.Error()
	}
	return strings.ReplaceAll(err.Error(), targetURL, security.RedactURLForLog(targetURL))
}

const unsupportedCredentialRequestMessage = "request parameters are not supported by available providers"

func (p *Proxy) applyCredentialCompatibilityRouting(
	w http.ResponseWriter,
	r *http.Request,
	prepared *orchestratedRequest,
	logCtx *RequestLogContext,
	start time.Time,
) bool {
	cred := prepared.cred
	modelID := prepared.modelID
	if cred.Type == config.ProviderTypeProxy {
		return true
	}

	reason, provider := unsupportedCredentialRequest(cred, prepared.body, modelID)
	if reason == "" {
		return true
	}

	nextCred, nextReq, routed, prepErr := p.nextPrimaryAfterUnsupportedCredential(r, prepared, modelID, cred, logCtx.Scope, reason, provider)
	if prepErr != nil {
		// The request itself is at fault: no other credential can accept it
		// either. Answer the client with the classified error instead of
		// letting the pool run out and reporting a generic 5xx.
		writeClientRequestFault(w, logCtx, prepErr)
		return false
	}
	if routed {
		r.URL.Path = nextReq.path
		prepared.useCredential(nextCred, nextReq)
		logCtx.Credential = nextCred
		logCtx.RealModelID = prepared.realModelID
		if span := trace.SpanFromContext(r.Context()); span.IsRecording() {
			span.SetAttributes(
				attribute.String("aar.real_model", prepared.realModelID),
				attribute.String("aar.credential", nextCred.Name),
				attribute.String("aar.provider", string(nextCred.Type)),
				attribute.Bool("aar.provider_compatibility_skip", true),
			)
		}
		return true
	}

	// The price gate at the top of enforceBudgetAndRateLimits runs too late to
	// cover this path: TryFallbackProxy can forward the request and return
	// success below, at which point ProxyRequest returns without ever
	// reaching enforceBudgetAndRateLimits. Gate here too so an unpriced model
	// can't be served (and billed nothing) through the fallback-proxy path.
	if !p.checkModelPriceAvailable(w, r, logCtx, modelID, prepared.realModelID) {
		return false
	}

	success, fallbackReason := p.TryFallbackProxy(
		w,
		requestWithPath(r, prepared.proxyPath),
		modelID,
		cred.Name,
		cred,
		http.StatusBadRequest,
		RetryReasonServerErr,
		prepared.proxyBody,
		start,
		logCtx,
	)
	if success {
		return false
	}

	p.logger.DebugContext(r.Context(), "No fallback handled unsupported provider request",
		"credential", cred.Name,
		"provider", provider,
		"model", modelID,
		"reason", reason,
		"fallback_reason", fallbackReason)
	p.logUpstreamError(r.Context(), "Provider compatibility routing failed with no fallback", http.StatusBadRequest, cred, modelID, nil,
		"provider", provider,
		"reason", reason,
		"fallback_reason", fallbackReason,
		"request_id", logCtx.RequestID)
	logCtx.Credential = cred
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusBadRequest
	logCtx.ErrorMsg = unsupportedCredentialRequestMessage
	WriteErrorBadRequest(w, unsupportedCredentialRequestMessage)
	return false
}

// nextPrimaryAfterUnsupportedCredential picks the next primary credential
// after the current one turned out to be incompatible with the request.
//
// The returned error is non-nil only for a client-side fault (a classified
// *RequestValidationError from the request validators): such a request
// cannot succeed on any other credential either, so the caller must answer
// it instead of trying candidates until the pool runs out and reporting a
// generic 5xx.
func (p *Proxy) nextPrimaryAfterUnsupportedCredential(
	r *http.Request,
	prepared *orchestratedRequest,
	modelID string,
	currentCred *config.CredentialConfig,
	visibility scope.Context,
	reason string,
	provider string,
) (*config.CredentialConfig, credentialPreparedRequest, bool, error) {
	triedCreds := GetTried(r.Context())
	triedCreds[currentCred.Name] = true

	for attempts := 0; attempts < 128; attempts++ {
		candidate, err := p.balancer.NextForModelExcludingScoped(modelID, triedCreds, visibility)
		if err != nil {
			p.logger.DebugContext(r.Context(), "No compatible primary credential available for unsupported provider request",
				"model", modelID,
				"credential", currentCred.Name,
				"provider", provider,
				"reason", reason,
				"error", err)
			return nil, credentialPreparedRequest{}, false, nil
		}
		triedCreds[candidate.Name] = true
		if candidateReason, _ := unsupportedCredentialRequest(candidate, prepared.baseBody, modelID); candidateReason != "" {
			continue
		}

		nextReq, prepErr := p.prepareRequestForCredential(
			r,
			prepared.baseBody,
			prepared.baseProxyBody,
			modelID,
			prepared.baseRealModelID,
			prepared.basePath,
			prepared.streaming,
			candidate,
			prepared.isResponsesAPI,
			prepared.responsesPrevHandled,
			prepared.stickyCacheEligible,
			prepared.autoCacheControlDisabled,
			prepared.forceStreamForTTFTDisabled,
		)
		if prepErr != nil {
			if isClientRequestFault(prepErr) {
				p.logger.WarnContext(r.Context(), "Alternate primary request rejected by the request validators",
					"credential", candidate.Name,
					"provider", string(candidate.Type),
					"model", modelID,
					"reason", reason,
					"error", prepErr)
				return nil, credentialPreparedRequest{}, false, prepErr
			}
			p.logger.WarnContext(r.Context(), "Failed to prepare alternate primary request after provider compatibility skip",
				"credential", candidate.Name,
				"provider", string(candidate.Type),
				"model", modelID,
				"reason", reason,
				"error", prepErr)
			continue
		}

		p.logger.InfoContext(r.Context(), "Skipping incompatible credential for unsupported request",
			"credential", currentCred.Name,
			"provider", provider,
			"next_credential", candidate.Name,
			"model", modelID,
			"reason", reason)
		return candidate, nextReq, true, nil
	}

	p.logger.WarnContext(r.Context(), "Provider compatibility skip exhausted primary credential scan",
		"credential", currentCred.Name,
		"provider", provider,
		"model", modelID,
		"reason", reason)
	return nil, credentialPreparedRequest{}, false, nil
}

// useCredential switches the prepared request to cred and its prepared body.
func (prepared *orchestratedRequest) useCredential(cred *config.CredentialConfig, nextReq credentialPreparedRequest) {
	prepared.cred = cred
	prepared.body = nextReq.body
	prepared.proxyBody = nextReq.proxyBody
	prepared.proxyPath = nextReq.proxyPath
	prepared.realModelID = nextReq.realModelID
	prepared.convertedResp = nextReq.convertedResp
	prepared.convertedMessages = nextReq.convertedMessages
	prepared.convertedToResponses = nextReq.convertedToResponses
	prepared.passthroughResponses = nextReq.passthroughResponses
	prepared.passthroughMessages = nextReq.passthroughMessages
	prepared.nativeResponses = nextReq.nativeResponses
	prepared.forcedNativeNonStream = nextReq.forcedNativeNonStream
	prepared.forcedPassthroughNonStream = nextReq.forcedPassthroughNonStream
	prepared.forcedChatNonStream = nextReq.forcedChatNonStream
	prepared.completionsPath = nextReq.completionsPath
	prepared.messagesMetadata = nextReq.messagesMetadata
	prepared.cacheControlOutcome = nextReq.cacheControlOutcome
}

// nextCrossTypeRetryCredential picks and prepares the next retry credential of any type
// for the model and resolves its billing price. allowProxy=false skips
// proxy/AIR candidates. Returns false when no credential is left.
//
// On a request that came from a peer router, a direct credential never hands
// over to a router: two routers listing each other would bounce it back and forth.
func (p *Proxy) nextCrossTypeRetryCredential(
	r *http.Request,
	prepared *orchestratedRequest,
	logCtx *RequestLogContext,
	cred *config.CredentialConfig,
	triedCreds map[string]bool,
	attemptedCreds map[string]bool,
	attempt int,
	allowProxy bool,
) (*config.CredentialConfig, credentialPreparedRequest, bool, bool, error) {
	modelID := prepared.modelID
	allowProxy = allowProxy && (!logCtx.IsProxyRequest || cred.IsProxyLike())
	exclude := triedCreds
	if !allowProxy {
		// Excluded up front: a candidate the balancer returns already took a rate-limit slot.
		exclude = maps.Clone(triedCreds)
		for _, proxyCred := range p.balancer.GetProxyCredentials() {
			exclude[proxyCred.Name] = true
		}
	}
	for {
		candidate, lease, err := p.balancer.NextRetryForModelExcludingScopedLease(modelID, cred, exclude, attemptedCreds, logCtx.Scope)
		if err != nil {
			p.logger.DebugContext(r.Context(), "No more retry credentials available",
				"model", modelID, "attempt", attempt, "error", err)
			return nil, credentialPreparedRequest{}, false, errors.Is(err, balancer.ErrRateLimitExceeded), nil
		}
		triedCreds[candidate.Name] = true
		exclude[candidate.Name] = true
		if reason, _ := unsupportedCredentialRequest(candidate, prepared.baseBody, modelID); reason != "" {
			p.rateLimiter.ReleaseLease(lease)
			continue
		}
		preparedRetry, prepErr := p.prepareRequestForCredential(
			r,
			prepared.baseBody,
			prepared.baseProxyBody,
			modelID,
			prepared.baseRealModelID,
			prepared.basePath,
			prepared.streaming,
			candidate,
			prepared.isResponsesAPI,
			prepared.responsesPrevHandled,
			prepared.stickyCacheEligible,
			prepared.autoCacheControlDisabled,
			prepared.forceStreamForTTFTDisabled,
		)
		if prepErr != nil {
			if isMessagesReasoningDisabledError(prepErr) {
				// This route forbids disabled thinking while another route of
				// the model may allow it: skip the candidate.
				p.logger.DebugContext(r.Context(), "Retry credential skipped: thinking cannot be disabled on this route",
					"credential", candidate.Name,
					"provider", string(candidate.Type),
					"model", modelID,
					"attempt", attempt,
					"error", prepErr)
				p.rateLimiter.ReleaseLease(lease)
				continue
			}
			if isClientRequestFault(prepErr) {
				// The request itself is at fault: no other credential can
				// accept it either, so the client gets the classified error
				// instead of the transport failure that triggered the retry.
				p.logger.WarnContext(r.Context(), "Retry request rejected by the request validators",
					"credential", candidate.Name,
					"provider", string(candidate.Type),
					"model", modelID,
					"attempt", attempt,
					"error", prepErr)
				return nil, credentialPreparedRequest{}, false, false, prepErr
			}
			p.logger.WarnContext(r.Context(), "Failed to prepare retry request for credential",
				"credential", candidate.Name,
				"provider", string(candidate.Type),
				"model", modelID,
				"attempt", attempt,
				"error", prepErr)
			p.rateLimiter.ReleaseLease(lease)
			continue
		}
		publicModelID := logCtx.PublicModelID
		if publicModelID == "" {
			publicModelID = modelID
		}
		retryPriceModelID, retryPrice, retryWindow, retryPriceSource := p.resolveRetryBillingPriceWithSource(
			logCtx, publicModelID, modelID, preparedRetry.realModelID,
		)
		if retryPrice == nil && p.spendTrackingEnabled() {
			p.logger.ErrorContext(r.Context(), "Retry credential skipped: model price unavailable",
				"credential", candidate.Name,
				"model", modelID,
				"real_model", preparedRetry.realModelID,
				"request_id", logCtx.RequestID)
			p.rateLimiter.ReleaseLease(lease)
			continue
		}
		// Carried on preparedRetry, not written into logCtx here: this
		// candidate can still be rejected by budgetCoversRetry before any
		// request is sent, and the caller applies the price only once it
		// decides to actually use this candidate (useRetryCredential) - see
		// credentialPreparedRequest's doc comment on these fields.
		preparedRetry.billingPriceModelID = retryPriceModelID
		preparedRetry.billingPrice = retryPrice
		preparedRetry.billingPriceWindow = retryWindow
		preparedRetry.billingPriceSource = retryPriceSource
		preparedRetry.rpmLease = lease
		return candidate, preparedRetry, true, false, nil
	}
}

func unsupportedCredentialRequest(cred *config.CredentialConfig, body []byte, selectedModel string) (string, string) {
	if promanutils.IsCredential(cred) {
		return promanutils.UnsupportedRequest(body, selectedModel), "ProMan"
	}
	return "", ""
}

// Context returns the originating client request's context (carrying the OTEL
// span for log/trace correlation), or context.Background() when no request is
// set (e.g. in unit tests).
func (logCtx *RequestLogContext) Context() context.Context {
	if logCtx == nil || logCtx.Request == nil {
		return context.Background()
	}
	return logCtx.Request.Context()
}

// spendModelGroup is the model group recorded in spend: the name the client asked for.
// A public model alias is resolved to its target for routing (so it shares the
// target's limits and balancer state), but LiteLLM records the alias as model_group.
func (logCtx *RequestLogContext) spendModelGroup() string {
	if logCtx.PublicAliasID != "" {
		return logCtx.PublicAliasID
	}
	return logCtx.ModelID
}

// RequestLogContext holds all data needed for logging a request to LiteLLM DB
// Filled throughout request processing and logged at the end via defer
type RequestLogContext struct {
	// bodyScan is the most recent scan of a request body made for this
	// request (see scanBody). Several steps ask about the same body one after
	// another; the scan is made once and reused while the body is the same
	// slice.
	bodyScan            *jsonscan.Top
	RequestID           string        // Internal request UUID; may be adopted from a trusted inbound traceparent (see requestid.Middleware), so two distinct requests can share this value
	EventID             string        // Always server-minted, never client-influenced; used as AirEventID so spend-log collision resolution stays meaningful even when RequestID collides
	ClientResponseID    string        // ID returned to the client
	StartTime           time.Time     // Request start time
	CompletionStartTime time.Time     // Timestamp of the first real content/tool/reasoning delta (TTFT), not just the first byte/chunk; zero if not streamed or never reached
	UpstreamSendTime    time.Time     // Timestamp of the first request handed to an upstream provider (first attempt only; retries do not overwrite). Zero when the request never reached a provider (e.g. all credentials exhausted before send). Together with StartTime this breaks duration_ms into router processing time and upstream time.
	Request             *http.Request // HTTP request
	Token               string        // Auth token (raw, will be hashed)
	imagePolicyCacheKey *imagepolicycache.RequestKey
	// DeepSeekToolUsage is the router-run search/fetch loop's own usage: the
	// summed tokens of its steps and its tool counters. It is applied to the
	// request's usage after the streaming log has written its figures, so the
	// loop's steps are billed (the log reads the last chunk's usage, which
	// carries only the last step's).
	DeepSeekToolUsage *converter.TokenUsage
	PublicModelID     string // Client-facing model before alias resolution
	CanonicalModelID  string // Organization canonical public model after scoped admission
	ModelID           string // Model alias name (what client requested)
	PublicAliasID     string // Client-requested name when it was a public model alias (LiteLLM model_group_alias); ModelID then holds its target
	publicAliasTarget string // Intermediate public alias target for model margins
	RealModelID       string // Real model name sent to provider (for price lookup; equals ModelID if no alias)
	Status            string // "success" or "failure"
	HTTPStatus        int    // HTTP response status code
	ErrorMsg          string // Error message (added to metadata on failure)
	ErrorBodyRaw      string // Upstream provider error body, captured BEFORE any client-facing masking (maskedUpstreamErrorBody/clientResponseBodyForCredential) is applied, and bounded to maxErrorBodyRawBytes for the log. Only ever set on failure paths. Feeds kafkalog.RawBodyEvent.ResponseBody, not SpendEvent. The CLASSIFIER must not read this: the bound can cut a large event mid-string and leave JSON that no longer parses (see StreamErrorPayload).
	// StreamErrorPayload is the provider's terminal stream-error event exactly
	// as it arrived, UNBOUNDED -- the copy the classifier reads.
	//
	// ErrorBodyRaw truncates at maxErrorBodyRawBytes, and that truncation cut
	// a provider's error event mid-string: the event echoed a tool schema back
	// (17 KB and up) and the surviving JSON no longer parsed, so the status fell
	// to the bare 502 catch-all even though the provider's own code said
	// rate_limit_exceeded. Keeping the untruncated copy for classification
	// leaves the bound a log concern and stops it from deciding a status.
	//
	// Never published: it lives only between the capture and the classification
	// in the same attempt.
	StreamErrorPayload string      // The untruncated terminal stream-error event; see above
	ClientResponseBody string      // What the client actually received for this failure, AFTER masking (identical to ErrorBodyRaw when nothing was masked, e.g. mid-stream errors detected after the response already committed -- see markProxyProviderStreamError's clientSaw param). Feeds kafkalog.RawBodyEvent.ClientResponseBody.
	ErrorOrigin        ErrorOrigin // Which code path produced this failure (see ErrorOrigin's doc comment) -- a fixed, filterable tag distinct from ErrorMsg's free text. Empty when the cause is already self-evident from HTTPStatus/ErrorBodyRaw alone. Feeds kafkalog SpendEvent.ErrorOrigin/RawBodyEvent.ErrorOrigin and LiteLLM_SpendLogs.metadata.error_information.error_origin.
	scopedRawMode      scopedRawFilter
	scopedRawUntil     time.Time
	scopedRawRequest   string
	RequestBodyRaw     string // Ordinary capped client request body, captured only when kafka.raw_bodies.store_raw_body is enabled (see readRequestBodyAndSelectModel). Feeds kafkalog.RawBodyEvent.RequestBody. Empty whenever the toggle is off, so it never holds prompt content by default.
	// RouterResponseBody is the body the router sent back to the client,
	// captured only when kafka.router_responses is enabled (see
	// captureRouterResponseBody). It is the response AFTER the router's own
	// transformations -- model alias resolution, the Responses/Chat shape
	// conversion, the cost injection -- so it answers "what did this key
	// actually get". Masked per the config's redact_sensitive_fields: the
	// model's own text becomes a placeholder, the structure survives.
	// Feeds kafkalog.RouterResponseEvent.ResponseBody.
	RouterResponseBody string
	// RouterResponseIsStreaming is true when the client asked for a stream.
	// The captured body for such a request is the reassembled (non-stream)
	// shape the router produced -- not the SSE the client received -- and
	// this flag says so, so nobody reads the row as a byte-exact transcript
	// of what the client got.
	RouterResponseIsStreaming bool
	TokenUsage                *converter.TokenUsage // Token usage with detailed breakdown
	ModelPrice                *models.ModelPrice    // Price resolved before the provider request
	PriceModelID              string                // Model identifier used for price lookup
	// PriceWindow is the pricing_schedule window that applied to the resolved
	// price ("" when the row had no schedule). Recorded for the spend event.
	PriceWindow string
	// ToolPriceWindow is the pricing_schedule window that applied when
	// billingPriceResolver resolved an ImageGenerationToolModel reference's
	// own price ("" when that referenced row had no schedule, or none was
	// referenced). Kept separate from PriceWindow, which is the PRIMARY
	// model's window: the two can legitimately differ (a scheduled tool
	// model referenced by an unscheduled primary model, or vice versa), and
	// overwriting PriceWindow with the tool model's window would misreport
	// which window actually applied to the primary charge.
	ToolPriceWindow string
	// priceAt freezes the instant pricing_schedule windows are resolved at for
	// this request, so estimate, retry and final billing agree even at an hour
	// boundary. Zero means "use StartTime" (or now when StartTime is zero).
	priceAt       time.Time
	UsageSource   string                   // provider, estimated, request_parameters, or missing
	StreamOutcome string                   // completed, client_aborted, or stream_error
	Credential    *config.CredentialConfig // Credential used
	SessionID     string                   // Session ID
	// CacheEligibilitySource records which client-supplied signal, if any,
	// made this request eligible for automatic Anthropic cache_control
	// injection (see anthropicconv.InjectCacheControl / stickyCacheEligible
	// in orchestrator.go): "session_header", "session_body",
	// "safety_identifier", "user_field" (the two fallbacks kept apart --
	// safety_identifier is a deliberate client/session marker, user is
	// routinely just an application-level end-user id with no session
	// intent at all), "previous_response_id", "prompt_hash" (see
	// prompt_sticky.go), or "" when the client gave no
	// such signal at all. This is independent of whether
	// stickyAutoCacheCtrl/org policy ultimately allowed the injection --
	// it answers "did the client try", not "did caching happen".
	CacheEligibilitySource string
	// CacheControlOutcome is set from anthropicconv.CacheControlOutcome:
	// "client_supplied" when the client's own request already carried
	// cache_control, "router_injected" when this router added it, "none"
	// when neither happened, "" when no Anthropic-wire credential was ever
	// attempted for this request at all.
	//
	// CacheControlOutcome only looks at messages/system, so it can say
	// "none" for a request that actually carries a cache_control marker on
	// a tool definition (Anthropic allows that, and the router's own
	// OpenAI->Anthropic tool converter already forwards one verbatim --
	// see tools.go) -- the marker still reaches the provider and can produce
	// real cache reads/writes that CacheControlOutcome's "none" makes look
	// unexplained. CacheMarkersIn/CacheMarkersOut (anthropicconv.CacheMarkerCounts)
	// close that gap: counts only, by location (system/messages/tools) and
	// TTL, no request content.
	//
	// CacheMarkersIn is counted once, on the client's original request body
	// at ingress, independent of which credential ends up serving it --
	// it answers "what did the client actually send", universally.
	CacheMarkersIn anthropicconv.CacheMarkerCounts
	// CacheMarkersOut is counted per credential attempt, on the final body
	// actually handed to that attempt's Anthropic-wire credential (same
	// point, and same retry-survival rule, as CacheControlOutcome below) --
	// it answers "what did this attempt actually send upstream". Zero value
	// for a request that never tried an Anthropic-wire credential.
	CacheMarkersOut           anthropicconv.CacheMarkerCounts
	CacheControlOutcome       string
	StickyHeldCredential      string               // Credential the session stays bound to although it could not take this request (busy or excluded for it)
	stickyBoundCredential     string               // Credential the session was bound to when this request arrived
	stickyExclude             map[string]bool      // Credentials excluded for this request (denylist, reasoning, tried); used to find the model's best tier
	stickyRequestExcluded     map[string]bool      // Subset excluded only because of this request's shape (reasoning-only credentials)
	clientServiceTiers        []string             // service_tier values the client sent, stripped from the body at ingress; checked per credential (see withClientServiceTiers)
	TargetURL                 string               // Target URL (for APIBase extraction)
	TokenInfo                 *litellmdb.TokenInfo // User/team/org info
	IsImageGeneration         bool                 // True if this is an image generation request
	ImageCount                int                  // Number of images requested ('n' param, at least 1)
	WebSearchRequested        bool                 // True when the request enabled the built-in web search tool
	WebSearchContextSize      string               // low|medium|high from web_search_options/tool config
	HideWebSearchResults      bool                 // Z.AI web_search tool without search_result: results are still fetched to bill the search, then stripped from the client response
	ReasoningRequested        bool
	ReasoningSource           string
	ThinkingMode              string
	RequestEndpoint           string
	moderationObservation     *kafkalog.ModerationObservation
	moderationUpstreamRefusal bool
	// Logged is a ROUTING flag its callers consult: several paths check
	// "!logCtx.Logged" to decide whether to attempt a log, and several set it
	// around their call (some before, some after). It is not a guarantee --
	// nothing in logSpendToLiteLLMDB reads it.
	Logged bool
	// spendRowWritten is the INVARIANT: the write-once guard inside
	// logSpendToLiteLLMDB itself, set only once the request is known to be
	// loggable. Per-request deduplication is this flag's job, not Logged's --
	// the two are related only in that a caller that saw Logged set usually
	// does not call at all.
	spendRowWritten bool
	// spendErrorClass is the failure class resolved once by
	// logSpendToLiteLLMDB and shared with the OTel span, so the telemetry
	// attribute and the spend row describe the failure identically.
	spendErrorClass       string
	spendErrorClassSet    bool
	IsResponsesAPI        bool   // True if this is a Responses API request (converted to Chat Completions)
	IsSystemOne           bool   // True for a /v1/systemone request (native System One API, see systemone.go)
	IsRerank              bool   // True for a /v1/rerank request (see rerank.go)
	RequestCompleted      bool   // True only after the response was fully and successfully delivered
	ActualCredentialName  string // Real credential name from upstream when Credential.Type == ProviderTypeProxy
	IsProxyRequest        bool   // True when this request came from another auto_ai_router (HeaderAIRProxyClient)
	Scope                 scope.Context
	OrganizationPolicy    *models.OrganizationPolicy
	BillingProfileID      string
	BillingProfileSHA256  string
	BillingOrganizationID string
	// BillingPriceSource and BillingProfileVersion identify which price
	// actually billed this request: "file" for a config.yaml-loaded
	// organization tariff (BillingProfileVersion stays empty), or "db" for
	// any price that traces back to an air_price_profile row -- either a
	// DB-only organization's own baseline price (its snapshot, taken from
	// the profile at the air_org_policy row's last successful sync) or the
	// profile canary/full selected live from priceProfileStore -- in which
	// case BillingProfileSHA256 above is overwritten with that version's
	// digest. It must always match whichever rate was actually charged, not
	// always claim the file source.
	BillingPriceSource    string
	BillingProfileVersion string
	// BillingPriceLive is true only when BillingPriceSource is "db" because
	// canary/full looked priceProfileStore up live for this request, as
	// opposed to a DB-only organization's own baseline (its policy
	// snapshot). billingPriceResolver (billing_price.go) uses this to decide
	// where an ImageGenerationToolModel reference resolves: a live lookup
	// must re-consult priceProfileStore so the reference follows the same
	// live profile version the base price just did, while a baseline must
	// stay on the policy's own snapshot -- querying priceProfileStore live
	// for the reference there could land on a newer version than the base
	// price's snapshot and bill one request from two different profile
	// versions.
	BillingPriceLive bool

	// visionInject holds image descriptions of this request to prepend to the answer
	// (vision fallback, describe mode); nil when there is nothing to write.
	visionInject *visionResponseInjection
	// loopGateRespawn re-sends the current streaming chat completion upstream
	// for a loop gate restart; nil when the attempt cannot be replayed.
	loopGateRespawn loopGateRespawn
	// loopGateFormat is the wire format of the current attempt's upstream
	// answer when the loop gate watches it (FormatNone otherwise: not
	// watchable, or the gate is off for the attempt's credential and model).
	loopGateFormat loopgate.Format
	// loopGateSettings are the gate's settings for the current attempt,
	// meaningful when loopGateFormat is not FormatNone.
	loopGateSettings config.LoopGateSettings
	// loopGateStripUsage: the gate asked vLLM for the running usage of the
	// current streamed attempt, which the client did not ask for.
	loopGateStripUsage bool
	// Reset these with TokenUsage when starting a new attempt.
	lastUsageInfo           *StreamUsageInfo
	lastUsageAnswerProgress int
	answerProgress          int

	// stopSink records what ended the answer: the finish_reason the client got,
	// the provider's own stop reason, the refusal category and Bedrock's
	// guardrail action. The converters write it as they parse a terminal event
	// (see internal/stopinfo), so no stream is buffered for it; the spend event
	// reads a snapshot once, at the end. Read it through stops(), which is safe
	// on a nil context.
	stopSink *stopinfo.Sink
	// refusedBeforeOutput: Claude declined the request before any output.
	// refusalIsError: the client's API answers that with a 400 (see
	// answerRefusalWithError).
	refusedBeforeOutput bool
	refusalIsError      bool
	// outputChars is the length of the answer text in characters, taken from the
	// completion accumulator where its token count is read. It tells an answer
	// the provider billed as zero output tokens apart from a request that
	// produced nothing at all.
	outputChars int
	// inputMedia holds the images and documents of the CLIENT's request, as
	// analyzed once at ingress (see input_media.go).
	inputMedia *inputMediaInfo
	// errorCodeHint is the classifier's code for the provider error, taken from
	// the COMPLETE body before ErrorBodyRaw truncates it. The spend event reads
	// it in preference to re-classifying the bounded copy.
	errorCodeHint string
	// outputCharsFn evaluates the answer's length in characters at log time,
	// from the stream's own accumulator (see newCompletionTokenAccumulator).
	// The accumulator outlives the request's goroutines (the finalizer joins
	// them first), so this is a plain read at the point the spend event is
	// built. nil on a buffered response, where output_chars is set directly.
	outputCharsFn func() int

	// keptEmbeddings of embeddingInputs: a failed fanned-out embeddings request
	// was billed for the inputs the provider had already embedded (see
	// billKeptEmbedFanOutReplies).
	keptEmbeddings  int
	embeddingInputs int

	reservedEntities       []reservedEntity
	rateLimitedTPMEntities []string
	// budgetReconciled guards against double reconciliation: the first call (from
	// logSpendToLiteLLMDB with the real cost, or the ProxyRequest defer safety-net
	// with cost 0) wins; later calls are no-ops.
	budgetReconciled bool

	// imageBillingRequest holds the request-side facts per-image price tiers
	// need (operation, parameters, edit source images); imageResponse is what
	// the provider response reported, nil until one is observed. Both are
	// combined into TokenUsage by finalizeImageUsage (see image_billing.go).
	// imageResponse is atomic: a stream's handler records it while the
	// response's writer may price the events already read (client_cost.go).
	imageBillingRequest *converter.ImageBillingDetails
	imageResponse       atomic.Pointer[imageResponseFacts]

	// billingPriceResolved/billingPriceModelID/billingPrice cache the result of
	// resolveBillingPrice so budget reservation (estimateRequestCost, at request
	// start) and final spend logging (logSpendToLiteLLMDB, at request end) agree
	// on the same price row instead of independently re-querying the price
	// registry, which could observe two different registry generations if a
	// reload lands between the two calls.
	billingPrices        *models.BillingPrices
	billingPriceResolved bool
	billingPriceModelID  string
	billingPrice         *models.ModelPrice

	// promptTokensEstimateFn lazily computes the local tiktoken-based prompt-token
	// estimate (full body JSON decode + BPE tokenization) for this request. It is armed
	// (non-nil) by the streaming entry paths in proxy.go right before the request body
	// would otherwise go out of scope, but the estimator itself only runs the first time
	// promptTokensEstimate() is actually called — i.e. when a provider genuinely didn't
	// report usage. nil when tiktoken_enabled=false (Proxy.tiktokenEnabled), in which case
	// promptTokensEstimate() always returns 0. Memoized in promptTokensEstimateVal; safe
	// without a mutex because promptTokensEstimate() is only ever called from the single
	// goroutine that owns logCtx after any per-request streaming transform goroutines have
	// already joined (see the wg.Wait() calls guarding logCtx access in stream.go).
	promptTokensEstimateFn    func() int
	promptTokensEstimateVal   int
	promptTokensEstimateReady bool

	// responseCostUSD/responseCostKnown carry the request's final billed cost out
	// of the spend-log path so the response path can surface it as X-Total-Cost —
	// but only for organizations that opted in via response_cost_mode (see
	// setResponseCostHeader). Only the paths whose body is written after that
	// computation can use it (non-streaming and the reassembled
	// force_stream_for_ttft paths); a truly streaming response has already sent
	// its headers. The separate known flag distinguishes a priced $0 request from
	// one that was never priced.
	responseCostUSD   float64
	responseCostKnown bool
	// costInBody records that the node's response_cost_in_body covers this
	// request: a client (not another router) on one of the cost routes. Set
	// once after authentication; read through shouldExposeCostToClient.
	costInBody            bool
	compatStreamCostField string // private field carrying cost through the LiteLLM stream transformer
	// responsesStreamEcho holds the Responses request's store, metadata and
	// previous_response_id for the client-facing SSE rewrite.
	// Nil without a client stream: a forced stream is enriched as JSON.
	responsesStreamEcho *responses.ResponsesMetadata
	// responseCostBreakdown is the per-component cost breakdown (JSON), recorded
	// alongside the total and emitted as X-Cost-Breakdown for organizations whose
	// response_cost_mode is breakdown. Nil until the cost is computed.
	responseCostBreakdown []byte
}

// promptTokensEstimate returns the memoized local tiktoken-based prompt-token estimate,
// computing it on first call via promptTokensEstimateFn (if armed). Returns 0 when no
// estimator was armed for this request (tiktoken_enabled=false, or a non-streaming/
// non-fallback path that never needed one).
func (logCtx *RequestLogContext) promptTokensEstimate() int {
	if logCtx == nil {
		return 0
	}
	if !logCtx.promptTokensEstimateReady && logCtx.promptTokensEstimateFn != nil {
		logCtx.promptTokensEstimateVal = logCtx.promptTokensEstimateFn()
		logCtx.promptTokensEstimateReady = true
		logCtx.promptTokensEstimateFn = nil
	}
	return logCtx.promptTokensEstimateVal
}

// HealthChecker provides cached database health status
type HealthChecker interface {
	IsDBHealthy() bool
}

// Config holds all configuration needed to create a Proxy
type Config struct {
	Moderation                   *moderation.Moderator
	Balancer                     *balancer.RoundRobin
	Logger                       *slog.Logger
	MaxBodySizeMB                int
	ResponseBodyMultiplier       int // Multiplier for response body size limit (default: DefaultResponseBodyMultiplier)
	RequestTimeout               time.Duration
	MaxIdleConns                 int
	MaxIdleConnsPerHost          int
	IdleConnTimeout              time.Duration
	ResponseHeaderTimeout        time.Duration // Per-attempt budget for connect+response-headers only; only applied when an attempt is sent upstream with "stream": true (default: 4s)
	FirstTokenTimeout            time.Duration // Per-attempt budget for the first generated token on a streaming response (default: 0, off)
	CommitDeadline               time.Duration // Wall-clock budget from request arrival to the first generated token, summed across every retry attempt (default: 0, off)
	AttemptReserve               time.Duration // Minimum commit budget that must remain before another retry attempt starts (default: 0, no reserve)
	HTTP2IdlePingTimeout         time.Duration // See httputil.HTTPClientConfig.HTTP2IdlePingTimeout (default: 15s)
	HTTP2PingTimeout             time.Duration // See httputil.HTTPClientConfig.HTTP2PingTimeout (default: 10s)
	MaxConnectionLifetime        time.Duration // See httputil.HTTPClientConfig.MaxConnectionLifetime (default: 0, connections are kept while reused)
	Metrics                      *monitoring.Metrics
	MasterKey                    string
	RateLimiter                  *ratelimit.RPMLimiter
	TokenManager                 *auth.VertexTokenManager
	ModelManager                 *models.Manager
	Version                      string
	Commit                       string
	ServiceName                  string                         // otel.service_name: the deployment's name on every spend event (service_name)
	LiteLLMDB                    litellmdb.Manager              // LiteLLM database integration (optional)
	KafkaLog                     kafkalog.Manager               // Kafka spend-log publishing (optional, analytics write-path)
	RawBodyLog                   kafkalog.RawBodyManager        // Kafka raw-body publishing (optional, separate topic, failure-only)
	RawBodyAllowScopedCapture    bool                           // Permit bounded full capture via identity metadata
	RawBodyStoreRawBody          bool                           // Mirrors KafkaRawBodiesConfig.StoreRawBody
	RawBodyStoreOnlyErrors       bool                           // Mirrors KafkaRawBodiesConfig.StoreOnlyErrors
	RawBodyRedactSensitiveFields bool                           // Mirrors KafkaRawBodiesConfig.RedactSensitiveFields
	RouterResponseLog            kafkalog.RouterResponseManager // Kafka router-response publishing (optional, separate topic, every request)
	RouterResponseRedact         bool                           // Mirrors KafkaRouterResponsesConfig.RedactSensitiveFields
	HealthChecker                HealthChecker                  // Optional: cached DB health status (updated by health monitor)
	Events                       *accountevents.Publisher       // Optional: outcome events -> health worker (kafka)
	// BanDecisionsExternal gates the local fail2ban counters: true only
	// when an external ban source (the worker's reader) is actually wired,
	// so a misconfigured publisher alone never disables local bans.
	BanDecisionsExternal bool
	PriceRegistry        *models.ModelPriceRegistry // Model pricing information (optional)
	OrganizationPolicies *models.OrganizationPolicyRegistry
	// PriceProfileStore, ModelCatalogStore and RolloutStore are optional:
	// nil until an operator turns on litellm_db.sync_config. A custom-priced
	// organization's billed price is shadow-compared against (while
	// air_rollout.prices is "shadow") or served from (canary/full) the
	// DB-sourced price profile -- see effectiveOrganizationPrice in
	// organization_policy.go. ModelCatalogStore itself is consulted by
	// internal/models.Manager, not read here directly; it and
	// PriceProfileStore are only kept on Proxy so HealthCheckScoped can
	// report their current version/SHA-256 on /health.
	PriceProfileStore  *models.PriceProfileStore
	ModelCatalogStore  *models.ModelCatalogStore
	RolloutStore       *models.RolloutStore
	MaxProviderRetries int                        // Max same-type credential retries (default: 2)
	ImageDownload      config.ImageDownloadConfig // Limits on the images the router fetches for a client
	// MaxConcurrentImageGenerations limits concurrent requests to large image models per pod. Zero disables it.
	MaxConcurrentImageGenerations int
	MaxFallbackAttempts           int                        // Max fallback proxy hops per request chain (default: 5)
	AnthropicDefaultMaxTokens     int                        // max_tokens sent to a Claude model when the client sends none (default: 32000)
	DeepSeekTools                 config.DeepSeekToolsConfig // The router-run DeepSeek Search/Fetch adapter's settings
	// DeepSeekToolsRedisClient, when set, backs the adapter's per-account QPS
	// pools so the limit is shared by the router's replicas and platforms. A
	// nil client keeps the pools in-process.
	DeepSeekToolsRedisClient valkey.Client
	// DeepSeekToolsKeyPrefix namespaces the adapter's Redis keys.
	DeepSeekToolsKeyPrefix string
	// MoonshotTools is the router-run Moonshot Search/Search Pro/Fetch
	// adapter's settings.
	MoonshotTools config.MoonshotToolsConfig
	// MoonshotToolsRedisClient, when set, backs the adapter's per-account
	// QPS pools so the limit is shared by the router's replicas and
	// platforms. A nil client keeps the pools in-process.
	MoonshotToolsRedisClient valkey.Client
	// MoonshotToolsKeyPrefix namespaces the adapter's Redis keys.
	MoonshotToolsKeyPrefix     string
	Retry                      config.RetryConfig  // Which upstream errors are replayed on another credential (zero value = built-in policy)
	ResponseStore              responsestore.Store // Optional: Responses API store (bbolt or Redis)
	ImagePolicyCache           *imagepolicycache.RedisCache
	SessionStickyEnabled       bool
	SessionStickyAutoCacheCtrl bool // Auto-inject Anthropic cache_control markers when session is active (default: true)
	SessionStickyPromptHash    bool // Bind requests with explicit cache_control and no session marker by a hash of the prompt prefix
	SessionStoreTTL            time.Duration
	SessionStoreRedis          valkey.Client // Optional: share session bindings between replicas (nil = replica-local)
	SessionStoreKeyPrefix      string        // Redis key prefix for session bindings (the deployment's redis.key_prefix)
	RouterID                   string        // Human-readable name for this router (shown in /trace); defaults to hostname
	DrainUpstreamOnAbort       bool          // When true, keep reading upstream after client disconnect to get real usage (default: false)
	ForceStreamForTTFT         bool          // When true, force stream:true upstream for non-streaming chat requests and reassemble the response back to non-stream JSON (default: false)
	ResponseCostInBody         bool          // When true, add usage.cost to every client response of the text endpoints (default: false)
	ResponseCompatibility      string
	TiktokenEnabled            bool // Local tiktoken-based prompt/completion token fallback estimation (default: true)
	StrictAllTeamModelsACL     bool
	StrictBudgetRetryDecline   bool // When true, decline the whole request (402) on the first retry candidate whose extra budget reservation fails, instead of trying the rest of the pool first (legacy pre-#515-fix behavior; default: false)
	ResponseHeaderMode         config.ResponseHeaderMode
	CredentialNameAsTeamID     bool

	BudgetReserver                   *budget.Reserver      // Atomic Redis budget reservation (nil if Redis disabled — feature is a no-op)
	KeyRateLimiter                   *ratelimit.RPMLimiter // Key/user/team/org RPM/TPM enforcement (nil if Redis disabled)
	BudgetReservationEnabled         bool                  // Config toggle; independent of nil-check for clearer intent
	KeyRateLimitsEnabled             bool
	DefaultEstimatedCompletionTokens int                    // Completion-token estimate when max_tokens is absent (default: 1000)
	KeyMetrics                       *monitoring.KeyMetrics // Per-API-key request counters (nil = disabled)

	VisionFallback     config.VisionFallbackConfig // What to do with images sent to models with supports_vision: false; defaults are applied by config.Load
	LoopGate           config.LoopGateConfig       // Generation loop detector settings; zero value = off
	ServerWriteTimeout time.Duration               // http.Server WriteTimeout; restored after vision describe calls
}

// accountEventReporter is the part of *accountevents.Publisher the proxy
// uses: one method, so a test can observe exactly what the health worker is
// told without a broker, and nothing else in the proxy can reach into the
// publisher. *accountevents.Publisher satisfies it.
type accountEventReporter interface {
	Report(credential, provider, model string, statusCode int, retryAfterSeconds int, reason string, providerStatusCode int, throttleKind string)
}

// budgetReservation is the part of the budget reservation the proxy uses.
//
// It is an interface so a test can observe what the router reserves and
// releases without a Redis: the real implementation is
// *budget.Reserver, and the proxy only ever reserves an estimate and
// reconciles it against the real cost.
type budgetReservation interface {
	// TryReserve reserves estimatedCost on the entity and reports whether
	// the reservation stays within maxBudget.
	TryReserve(ctx context.Context, entity string, dbSpend, estimatedCost, maxBudget float64) (bool, error)
	// Reconcile adjusts a reserved amount by delta (negative when the
	// reservation is given back).
	Reconcile(ctx context.Context, entity string, delta float64) error
}

// accountEventReporterFrom returns a nil interface when the publisher is
// disabled. Assigning a nil *accountevents.Publisher straight into the
// interface field would produce a NON-nil interface holding a nil pointer,
// which makes reportHealth's `p.events == nil` fast path dead: every error
// would then run the body classification even though the feature is off.
func accountEventReporterFrom(publisher *accountevents.Publisher) accountEventReporter {
	if publisher == nil {
		return nil
	}
	return publisher
}

type Proxy struct {
	moderation *moderation.Moderator
	balancer   *balancer.RoundRobin
	client     *http.Client
	// streamingClients holds one *http.Client per distinct positive
	// ResponseHeaderTimeout actually in effect (the server-level default
	// and/or individual credentials'/models' own overrides -- see
	// config.CredentialConfig.ResponseHeaderTimeout and
	// config.ModelRPMConfig.ResponseHeaderTimeout), keyed by that
	// time.Duration. Built lazily by attemptClient: credentials can arrive
	// after New() (DB-sourced, balancer.UpdateDBCredentials), so there is no
	// fixed set to pre-build from at startup. Shared across every credential
	// that resolves to the same value, not one *http.Client per credential:
	// a distinct ResponseHeaderTimeout needs a distinct *http.Transport
	// (Go enforces it per-Transport), which means a distinct connection
	// pool, and handing those out more liberally than "one per distinct
	// value actually configured" is exactly what caused the 2026-11-06
	// gpt-6-luna incident.
	//
	// A plain map behind a mutex, not a sync.Map: the key is a
	// time.Duration, so a sync.Map would box it into an interface on every
	// lookup. The map is capped at maxStreamingClients and evicts the oldest
	// entry (closing its idle connections) past that, so per-model
	// fractional overrides cannot grow it for the life of the process.
	streamingClientsMu   sync.Mutex
	streamingClients     map[time.Duration]*http.Client
	streamingClientOrder []time.Duration // insertion order for eviction
	// streamingClientBaseCfg is httpClientCfg's settings minus
	// ResponseHeaderTimeout -- the template attemptClient clones and sets
	// ResponseHeaderTimeout on when it needs to build a new entry in
	// streamingClients.
	streamingClientBaseCfg httputil.HTTPClientConfig
	// globalResponseHeaderTimeout mirrors Config.ResponseHeaderTimeout (the
	// server-level default): a credential without its own override falls
	// back to this. <= 0 means off, same convention as the per-credential
	// field.
	globalResponseHeaderTimeout time.Duration
	// globalFirstTokenTimeout mirrors Config.FirstTokenTimeout (the server-level
	// default): a credential without its own override falls back to this. <= 0
	// means off, same convention as the per-credential field.
	globalFirstTokenTimeout time.Duration
	// globalCommitDeadline mirrors Config.CommitDeadline (the server-level
	// default): the wall-clock budget from request arrival to the first
	// generated token, summed across every retry attempt. <= 0 means off.
	globalCommitDeadline time.Duration
	// globalAttemptReserve mirrors Config.AttemptReserve (the server-level
	// default): the minimum commit budget that must remain before another retry
	// attempt is started. Only meaningful with a positive commit deadline.
	globalAttemptReserve         time.Duration
	logger                       *slog.Logger
	maxBodySizeMB                int
	maxResponseBodySize          int64 // Pre-computed max response body size in bytes
	requestTimeout               time.Duration
	metrics                      *monitoring.Metrics
	masterKey                    string
	rateLimiter                  *ratelimit.RPMLimiter
	tokenManager                 *auth.VertexTokenManager
	routerID                     string                         // Identifier for this router used in /trace responses
	modelManager                 *models.Manager                // Model manager for getting configured models
	LiteLLMDB                    litellmdb.Manager              // LiteLLM database integration
	kafkaLog                     kafkalog.Manager               // Kafka spend-log publishing (optional, analytics write-path)
	rawBodyLog                   kafkalog.RawBodyManager        // Kafka raw-body publishing (optional, separate topic, failure-only)
	routerResponseLog            kafkalog.RouterResponseManager // Kafka router-response publishing (optional, separate topic, every request)
	routerResponsesEnabled       bool                           // Whether the router-response write-path is on (the manager says so too; this is the cheap check on the hot path)
	routerResponsesRedact        bool                           // Mirrors KafkaRouterResponsesConfig.RedactSensitiveFields
	rawBodyAllowScopedCapture    bool                           // Permit bounded full capture via identity metadata
	rawBodyStoreRawBody          bool                           // Mirrors KafkaRawBodiesConfig.StoreRawBody
	rawBodyStoreOnlyErrors       bool                           // Mirrors KafkaRawBodiesConfig.StoreOnlyErrors
	rawBodyRedactSensitiveFields bool                           // Mirrors KafkaRawBodiesConfig.RedactSensitiveFields
	healthChecker                HealthChecker                  // Cached DB health status (optional)
	events                       accountEventReporter           // Account outcome events publisher (kafka; nil when disabled)
	banDecisionsExternal         bool                           // external ban source wired (see recordBanSignal)
	priceRegistry                *models.ModelPriceRegistry     // Model pricing information (optional)
	// organizationPolicies is hot-swappable (SetOrganizationPolicies): a
	// plain field here would need a restart to pick up a changed policy.
	organizationPolicies atomic.Pointer[models.OrganizationPolicyRegistry]
	// priceProfileStore, modelCatalogStore and rolloutStore are themselves
	// already safe for concurrent hot-swap internally; the Proxy's own
	// reference to them never changes after construction.
	priceProfileStore         *models.PriceProfileStore
	modelCatalogStore         *models.ModelCatalogStore
	rolloutStore              *models.RolloutStore
	maxProviderRetries        int // Max same-type credential retries on provider errors
	downloadImage             anthropicconv.ImageDownloader
	imageDownload             config.ImageDownloadConfig // Limits on the images the router fetches for a client
	retryPolicy               *retryPolicy               // compiled Config.Retry
	maxFallbackAttempts       int                        // Max fallback proxy hops per request chain
	anthropicDefaultMaxTokens int                        // max_tokens sent to a Claude model when the client sends none (0 = config.AnthropicDefaultMaxTokens)
	deepSeekToolsEnabled      bool                       // the router runs DeepSeek's own Search/Fetch tools for models that cannot
	deepSeekToolsTimeout      time.Duration              // timeout of one Search/Fetch call
	deepSeekToolsMaxSteps     int                        // bound of the router-run tool loop
	deepSeekToolsMaxRetries   int                        // retries of a Search/Fetch call after a 429 or 5xx
	deepSeekToolsQuota        *deepseektools.Quota       // per-account QPS pools for Search and Fetch
	// deepSeekToolsClients holds one client per distinct destination, so the
	// router's calls to DeepSeek reuse the connections between the requests
	// instead of paying a fresh handshake each time.
	deepSeekToolsClients *toolhttp.Cache

	// The router-run Moonshot Search/Search Pro/Fetch adapter: the built-in
	// $web_search was switched off, and its replacement is Moonshot's own
	// REST APIs, which the model cannot reach by itself.
	moonshotToolsEnabled    bool                 // the router runs Moonshot's own search/fetch tools for models that cannot
	moonshotToolsTimeout    time.Duration        // timeout of one Search/Search Pro/Fetch call
	moonshotToolsMaxSteps   int                  // bound of the router-run tool loop
	moonshotToolsMaxRetries int                  // retries of a call after a 429 or 5xx
	moonshotToolsQuota      *moonshottools.Quota // per-account QPS pools for Search, Search Pro and Fetch
	// moonshotToolsClients holds one client per distinct destination, so the
	// router's calls to Moonshot reuse the connections between the requests
	// instead of paying a fresh handshake each time.
	moonshotToolsClients *toolhttp.Cache
	responseStore        responsestore.Store // Optional: Responses API store (bbolt or Redis)
	imagePolicyCache     imagePolicyCacheStore
	sessionStore         sessionBindingStore      // Optional: session-sticky credential routing
	realtimeSessions     *realtimeSessionRegistry // Live realtime sessions (GET /v1/realtime)
	// realtimeBudgetInterval is how often a running realtime session
	// re-reserves budget for the next interval of usage. The default is
	// realtimeBudgetInterval; a test shortens it to see the budget paths
	// without waiting for a minute.
	realtimeBudgetInterval time.Duration
	// realtimeCloseGrace is how long the router waits for the provider's
	// last events after the client went away. The default is
	// realtimeCloseGrace; a test shortens it to see the shutdown paths
	// without waiting for the whole grace.
	realtimeCloseGrace               time.Duration
	stickyAutoCacheCtrl              bool           // Auto-inject Anthropic cache_control when session is active
	stickyPromptHash                 bool           // Bind cache_control requests without a session marker by prompt prefix hash
	drainUpstreamOnAbort             bool           // Keep reading upstream after client disconnect to get real usage chunk
	drainTimeout                     time.Duration  // How long a drain may keep reading upstream after a client disconnect; resolved per model/credential, StreamDrainTimeout when unset
	forceStreamForTTFT               bool           // Force stream:true upstream for non-streaming chat requests and reassemble the response back to non-stream JSON (TTFT on every request)
	imageGenerationLimit             limit.InFlight // Caps concurrent requests to a model whose profile asks for it (see Config.MaxConcurrentImageGenerations)
	responseCostInBody               bool           // Add usage.cost to every client response of the text endpoints
	tiktokenEnabled                  bool           // Local tiktoken-based prompt/completion token fallback estimation
	strictAllTeamModelsACL           bool
	strictBudgetRetryDecline         bool // legacy pre-#515-fix behavior: decline on the first retry candidate's budget failure instead of trying the rest of the pool
	responseHeaderMode               config.ResponseHeaderMode
	credentialNameAsTeamID           bool
	bedrockDailyQuota                *bedrockDailyQuotaTracker
	budgetReserver                   budgetReservation
	keyRateLimiter                   *ratelimit.RPMLimiter
	budgetReservationEnabled         bool
	keyRateLimitsEnabled             bool
	defaultEstimatedCompletionTokens int
	visionFallback                   config.VisionFallbackConfig
	loopGate                         config.LoopGateConfig
	visionFlagIgnoredWarned          sync.Map // model name -> struct{}: supports_vision ignored warning already logged
	visionDescribeBlindWarned        sync.Map // model name -> struct{}: text-only describe_model warning already logged
	serverWriteTimeout               time.Duration
	keyMetrics                       *monitoring.KeyMetrics
	responseCompat                   *compatlitellm.Transformer
	version                          string
	commit                           string
	serviceName                      string // Config.ServiceName
}

// imageGenerationSlot is the image-generation slot one request holds across
// its attempts (see Proxy.imageGenerationLimit). A retry may resolve the same
// public name to a different provider model: the slot is taken for the first
// model that limits concurrent generations, and kept while the request stays
// on it. Every loop that sends a retry takes it through acquire before the
// next credential is used, so a model limited to N generations never receives
// more than N from this router.
//
// skipped records limited models whose slot could not be taken when the
// request was pinned to an available unlimited route of the same alias. The
// request was admitted without the cap being free (the unlimited route does
// not need it), and a later retry onto the limited model must stay refused
// rather than jump the cap that was full at admission.
type imageGenerationSlot struct {
	limit   *limit.InFlight
	held    bool
	skipped map[string]bool
}

// acquire reports whether model may be served now: true when the request
// already holds the slot, when the model does not limit concurrent generations
// (vertex.LimitsConcurrentImageGenerations), or when a free slot was taken;
// false when every slot is in use.
func (s *imageGenerationSlot) acquire(model string) bool {
	if s == nil {
		return true
	}
	if s.held || s.limit.Max == 0 || !vertex.LimitsConcurrentImageGenerations(model) {
		return true
	}
	if s.skipped[model] {
		return false
	}
	if !s.limit.Acquire() {
		s.markSkipped(model)
		return false
	}
	s.held = true
	return true
}

// acquireRoute takes the slot for a route whose every credential resolves to
// a model that limits concurrent generations. models lists those resolved
// names: they are all marked skipped when the cap is full, so a retry cannot
// slip onto one of them after the refusal.
func (s *imageGenerationSlot) acquireRoute(models []string) bool {
	if s == nil || s.held || s.limit.Max == 0 {
		return true
	}
	if !s.limit.Acquire() {
		for _, model := range models {
			s.markSkipped(model)
		}
		return false
	}
	s.held = true
	return true
}

func (s *imageGenerationSlot) markSkipped(model string) {
	if s == nil || model == "" {
		return
	}
	if s.skipped == nil {
		s.skipped = make(map[string]bool)
	}
	s.skipped[model] = true
}

func (s *imageGenerationSlot) skippedModel(model string) bool {
	return s != nil && s.skipped[model]
}

// release returns the slot, if one was taken. Deferred by the request handler:
// the slot covers the whole request, every retry included.
func (s *imageGenerationSlot) release() {
	if s == nil {
		return
	}
	if s.held {
		s.limit.Release()
		s.held = false
	}
}

// writeImageSlotBusy is the client-facing refusal for a request that cannot
// take the image-generation slot of its model: a 429 with a Retry-After, so
// the client paces its own retries instead of hammering the model.
func writeImageSlotBusy(w http.ResponseWriter, logCtx *RequestLogContext) {
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusTooManyRequests
	logCtx.ErrorMsg = "Too many concurrent image generations for this model, retry shortly"
	w.Header().Set("Retry-After", "1")
	WriteErrorRateLimit(w, logCtx.ErrorMsg)
}

func New(cfg *Config) *Proxy {
	if cfg.Balancer != nil && cfg.ModelManager != nil {
		cfg.Balancer.SetModelChecker(cfg.ModelManager)
	}

	// Create HTTP client using centralized factory with request-specific timeout
	// Deliberately NOT setting ResponseHeaderTimeout here: this is the client used
	// for any attempt that isn't known to be a real streaming call upstream (image
	// generation, embeddings, non-streaming Responses API, etc.) — those providers
	// hold back headers until the whole answer is ready, so a short header timeout
	// would time out the entire generation, not just a dead connection. See
	// streamingClientCfg below for the short-timeout path.
	httpClientCfg := httputil.DefaultHTTPClientConfig()
	httpClientCfg.Timeout = cfg.RequestTimeout
	httpClientCfg.MaxIdleConns = cfg.MaxIdleConns
	httpClientCfg.MaxIdleConnsPerHost = cfg.MaxIdleConnsPerHost
	httpClientCfg.IdleConnTimeout = cfg.IdleConnTimeout
	httpClientCfg.HTTP2IdlePingTimeout = cfg.HTTP2IdlePingTimeout
	httpClientCfg.HTTP2PingTimeout = cfg.HTTP2PingTimeout
	httpClientCfg.MaxConnectionLifetime = cfg.MaxConnectionLifetime

	client := httputil.NewHTTPClient(httpClientCfg)
	// streamingClientBaseCfg is the template attemptClient clones per distinct
	// ResponseHeaderTimeout it needs to build a client for -- see the field's
	// doc comment on Proxy for why this is lazy and shared, not one client
	// per credential or one shared split pool: both of those are exactly what
	// caused the 2026-11-06 gpt-6-luna incident (see git history of this
	// file). No idle-conn budget split here: a credential opting into this is
	// expected to be the exception, not nearly all traffic, so its pool is
	// sized the same as the default client's rather than carved out of it.
	streamingClientBaseCfg := *httpClientCfg

	// Compute max response body size from multiplier
	multiplier := cfg.ResponseBodyMultiplier
	if multiplier <= 0 {
		multiplier = DefaultResponseBodyMultiplier
	}
	maxResponseBodySize := int64(cfg.MaxBodySizeMB) * int64(multiplier) * 1024 * 1024

	routerID := cfg.RouterID
	if routerID == "" {
		if h, err := os.Hostname(); err == nil {
			routerID = h
		} else {
			routerID = "unknown"
		}
	}

	var sessionStore sessionBindingStore
	if cfg.SessionStickyEnabled {
		ttl := cfg.SessionStoreTTL
		if ttl == 0 {
			ttl = 6 * time.Minute
		}
		if cfg.SessionStoreRedis != nil {
			sessionStore = newRedisSessionStore(cfg.SessionStoreRedis, cfg.SessionStoreKeyPrefix, ttl, cfg.Logger)
		} else {
			sessionStore = NewSessionStore(ttl)
		}
	}

	// A Config built in code (tests) has no loop_gate section parsed: start from
	// the same defaults config.Load gives an absent section.
	loopGate := cfg.LoopGate
	if loopGate.Mode == "" {
		loopGate = config.DefaultLoopGateConfig()
	}
	loopGate.ApplyDefaults()

	var responseCompat *compatlitellm.Transformer
	if cfg.ResponseCompatibility == "litellm" {
		responseCompat = compatlitellm.New()
	}

	var imagePolicyCache imagePolicyCacheStore
	if cfg.ImagePolicyCache != nil {
		imagePolicyCache = cfg.ImagePolicyCache
	}

	p := &Proxy{
		routerID:                         routerID,
		balancer:                         cfg.Balancer,
		moderation:                       cfg.Moderation,
		logger:                           cfg.Logger,
		maxBodySizeMB:                    cfg.MaxBodySizeMB,
		maxResponseBodySize:              maxResponseBodySize,
		requestTimeout:                   cfg.RequestTimeout,
		metrics:                          cfg.Metrics,
		masterKey:                        cfg.MasterKey,
		rateLimiter:                      cfg.RateLimiter,
		tokenManager:                     cfg.TokenManager,
		modelManager:                     cfg.ModelManager,
		LiteLLMDB:                        cfg.LiteLLMDB,
		kafkaLog:                         cfg.KafkaLog,
		rawBodyLog:                       cfg.RawBodyLog,
		rawBodyAllowScopedCapture:        cfg.RawBodyAllowScopedCapture,
		rawBodyStoreRawBody:              cfg.RawBodyStoreRawBody,
		rawBodyStoreOnlyErrors:           cfg.RawBodyStoreOnlyErrors,
		rawBodyRedactSensitiveFields:     cfg.RawBodyRedactSensitiveFields,
		routerResponseLog:                cfg.RouterResponseLog,
		routerResponsesEnabled:           cfg.RouterResponseLog != nil && cfg.RouterResponseLog.IsEnabled(),
		routerResponsesRedact:            cfg.RouterResponseRedact,
		healthChecker:                    cfg.HealthChecker,
		events:                           accountEventReporterFrom(cfg.Events),
		banDecisionsExternal:             cfg.BanDecisionsExternal,
		priceRegistry:                    cfg.PriceRegistry,
		priceProfileStore:                cfg.PriceProfileStore,
		modelCatalogStore:                cfg.ModelCatalogStore,
		rolloutStore:                     cfg.RolloutStore,
		maxProviderRetries:               cfg.MaxProviderRetries,
		imageDownload:                    cfg.ImageDownload,
		maxFallbackAttempts:              cfg.MaxFallbackAttempts,
		anthropicDefaultMaxTokens:        cfg.AnthropicDefaultMaxTokens,
		moonshotToolsTimeout:             cfg.MoonshotTools.RequestTimeout,
		moonshotToolsMaxSteps:            cfg.MoonshotTools.MaxSteps,
		moonshotToolsMaxRetries:          cfg.MoonshotTools.MaxRetries,
		deepSeekToolsTimeout:             cfg.DeepSeekTools.RequestTimeout,
		deepSeekToolsMaxSteps:            cfg.DeepSeekTools.MaxSteps,
		deepSeekToolsMaxRetries:          cfg.DeepSeekTools.MaxRetries,
		retryPolicy:                      newRetryPolicy(cfg.Retry),
		responseStore:                    cfg.ResponseStore,
		imagePolicyCache:                 imagePolicyCache,
		sessionStore:                     sessionStore,
		realtimeSessions:                 newRealtimeSessionRegistry(cfg.Metrics),
		realtimeBudgetInterval:           realtimeBudgetInterval,
		realtimeCloseGrace:               realtimeCloseGrace,
		stickyAutoCacheCtrl:              cfg.SessionStickyAutoCacheCtrl,
		stickyPromptHash:                 cfg.SessionStickyPromptHash,
		drainUpstreamOnAbort:             cfg.DrainUpstreamOnAbort,
		forceStreamForTTFT:               cfg.ForceStreamForTTFT,
		imageGenerationLimit:             limit.InFlight{Max: int64(cfg.MaxConcurrentImageGenerations)},
		responseCostInBody:               cfg.ResponseCostInBody,
		tiktokenEnabled:                  cfg.TiktokenEnabled,
		strictAllTeamModelsACL:           cfg.StrictAllTeamModelsACL,
		strictBudgetRetryDecline:         cfg.StrictBudgetRetryDecline,
		responseHeaderMode:               cfg.ResponseHeaderMode,
		credentialNameAsTeamID:           cfg.CredentialNameAsTeamID,
		bedrockDailyQuota:                newBedrockDailyQuotaTracker(),
		keyRateLimiter:                   cfg.KeyRateLimiter,
		budgetReservationEnabled:         cfg.BudgetReservationEnabled,
		keyRateLimitsEnabled:             cfg.KeyRateLimitsEnabled,
		defaultEstimatedCompletionTokens: cfg.DefaultEstimatedCompletionTokens,
		visionFallback:                   cfg.VisionFallback,
		loopGate:                         loopGate,
		serverWriteTimeout:               cfg.ServerWriteTimeout,
		keyMetrics:                       cfg.KeyMetrics,
		responseCompat:                   responseCompat,
		client:                           client,
		streamingClientBaseCfg:           streamingClientBaseCfg,
		streamingClients:                 make(map[time.Duration]*http.Client),
		globalResponseHeaderTimeout:      cfg.ResponseHeaderTimeout,
		globalFirstTokenTimeout:          cfg.FirstTokenTimeout,
		globalCommitDeadline:             cfg.CommitDeadline,
		globalAttemptReserve:             cfg.AttemptReserve,
		version:                          cfg.Version,
		commit:                           cfg.Commit,
		serviceName:                      cfg.ServiceName,
	}
	// The adapter's own settings fall back to their defaults, so an absent
	// section still gives a working adapter with the provider's own limits.
	// The adapter is on unless the configuration turns it off: it only ever
	// engages for a credential that asked for it (the deepseek_tools opt-in)
	// and a request that asked for one of the built-in tools, so leaving it
	// on by default costs nothing on every other request. An explicit false
	// is the kill-switch, for a provider outage or a runaway cost.
	p.deepSeekToolsEnabled = cfg.DeepSeekTools.Enabled == nil || *cfg.DeepSeekTools.Enabled
	// The budget reservation is only set when there is one: an interface
	// holding a nil pointer would look like a working reservation.
	if cfg.BudgetReserver != nil {
		p.budgetReserver = cfg.BudgetReserver
	}
	if p.deepSeekToolsTimeout <= 0 {
		p.deepSeekToolsTimeout = config.DefaultDeepSeekToolsRequestTimeout
	}
	if p.deepSeekToolsMaxSteps <= 0 {
		p.deepSeekToolsMaxSteps = config.DefaultDeepSeekToolsMaxSteps
	}
	if p.deepSeekToolsMaxRetries < 0 {
		p.deepSeekToolsMaxRetries = config.DefaultDeepSeekToolsMaxRetries
	}
	// The QPS pools are per DeepSeek account, so they have to be shared by
	// the router's replicas: a Redis-backed pool does that, an in-process one
	// does not (it is the fallback when Redis is unavailable).
	p.deepSeekToolsQuota = deepseektools.NewQuota(
		cfg.DeepSeekToolsRedisClient,
		cfg.DeepSeekToolsKeyPrefix,
		cfg.DeepSeekTools.SearchQPS,
		cfg.DeepSeekTools.FetchQPS,
	)
	p.deepSeekToolsClients = toolhttp.NewCache()

	// The Moonshot adapter's settings fall back to their defaults, so an
	// absent section still gives a working adapter with the provider's own
	// limits. It is on unless the configuration turns it off: it only ever
	// engages for a credential that asked for it (the moonshot_tools
	// opt-in) and a request that asked for one of the built-in tools. An
	// explicit false is the kill-switch, for a provider outage or a runaway
	// cost.
	p.moonshotToolsEnabled = cfg.MoonshotTools.Enabled == nil || *cfg.MoonshotTools.Enabled
	if p.moonshotToolsTimeout <= 0 {
		p.moonshotToolsTimeout = config.DefaultMoonshotToolsRequestTimeout
	}
	if p.moonshotToolsMaxSteps <= 0 {
		p.moonshotToolsMaxSteps = config.DefaultMoonshotToolsMaxSteps
	}
	if p.moonshotToolsMaxRetries < 0 {
		p.moonshotToolsMaxRetries = config.DefaultMoonshotToolsMaxRetries
	}
	// The QPS pools are per Moonshot account, so they have to be shared by
	// the router's replicas: a Redis-backed pool does that, an in-process one
	// does not (it is the fallback when Redis is unavailable).
	p.moonshotToolsQuota = moonshottools.NewQuota(
		cfg.MoonshotToolsRedisClient,
		cfg.MoonshotToolsKeyPrefix,
		cfg.MoonshotTools.SearchQPS,
		cfg.MoonshotTools.SearchProQPS,
		cfg.MoonshotTools.FetchQPS,
	)
	p.moonshotToolsClients = toolhttp.NewCache()
	p.organizationPolicies.Store(cfg.OrganizationPolicies)
	return p
}

// SetOrganizationPolicies hot-swaps the live organization policy registry:
// a request already in flight keeps using whatever it already loaded, and
// the next one sees the new registry, all without a restart.
func (p *Proxy) SetOrganizationPolicies(registry *models.OrganizationPolicyRegistry) {
	p.organizationPolicies.Store(registry)
}

// resolveDurationOverride implements the shared three-level chain for the
// layered duration overrides: the model's value wins when it is not zero, then
// the credential's, then the default. Zero always means "inherit the next
// level"; a negative value is a real override (opt-out) and is returned as-is,
// so callers must treat <= 0 on the result as "feature off".
func resolveDurationOverride(modelValue, credentialValue, fallback time.Duration) time.Duration {
	if modelValue != 0 {
		return modelValue
	}
	if credentialValue != 0 {
		return credentialValue
	}
	return fallback
}

// effectiveResponseHeaderTimeout resolves the ResponseHeaderTimeout budget
// that applies to a model served by cred. The chain is model -> credential ->
// server default; see resolveDurationOverride for the zero/negative rules.
func (p *Proxy) effectiveResponseHeaderTimeout(cred *config.CredentialConfig, modelID string) time.Duration {
	var credentialValue time.Duration
	credentialName := ""
	if cred != nil {
		credentialName = cred.Name
		credentialValue = cred.ResponseHeaderTimeout
	}
	var modelValue time.Duration
	if p.modelManager != nil && modelID != "" {
		modelValue = p.modelManager.GetResponseHeaderTimeout(modelID, credentialName)
	}
	return resolveDurationOverride(modelValue, credentialValue, p.globalResponseHeaderTimeout)
}

// effectiveFirstTokenTimeout resolves the first-token budget that applies to a
// streaming attempt of a model served by cred. The chain is model -> credential
// -> server default; see resolveDurationOverride for the zero/negative rules.
// A result <= 0 means the feature is off for this attempt.
func (p *Proxy) effectiveFirstTokenTimeout(cred *config.CredentialConfig, modelID string) time.Duration {
	var credentialValue time.Duration
	credentialName := ""
	if cred != nil {
		credentialName = cred.Name
		credentialValue = cred.FirstTokenTimeout
	}
	var modelValue time.Duration
	if p.modelManager != nil && modelID != "" {
		modelValue = p.modelManager.GetFirstTokenTimeout(modelID, credentialName)
	}
	return resolveDurationOverride(modelValue, credentialValue, p.globalFirstTokenTimeout)
}

// effectiveDrainUpstreamOnAbort resolves whether this attempt should keep
// reading the upstream response after the client disconnects. The chain is
// model -> credential -> server default, the same shape as the timeout
// overrides above; each level carries a Set flag because a bool has no "unset".
// The server default covers every credential, which is why the narrower levels
// exist: holding every aborted upstream open is only right for a provider that
// keeps generating (and billing) after its client leaves.
func (p *Proxy) effectiveDrainUpstreamOnAbort(cred *config.CredentialConfig, modelID string) bool {
	credentialName := ""
	var credentialValue bool
	credentialSet := false
	if cred != nil {
		credentialName = cred.Name
		credentialValue = cred.DrainUpstreamOnAbort
		credentialSet = cred.DrainUpstreamOnAbortSet
	}
	if p.modelManager != nil && modelID != "" {
		if modelValue, ok := p.modelManager.GetDrainUpstreamOnAbort(modelID, credentialName); ok {
			return modelValue
		}
	}
	if credentialSet {
		return credentialValue
	}
	return p.drainUpstreamOnAbort
}

// effectiveDrainTimeout resolves how long a drain may keep reading the upstream
// after the client disconnects, for a model served by cred. The chain is
// model -> credential -> server default, the same shape as the other overrides;
// a non-positive result at every level falls back to StreamDrainTimeout.
//
// The budget has to outlast the provider's generation tail, not the client's
// patience: a client that aborts at 300s while the model needs 430s to finish
// leaves 130s of generation to wait out, and the 60s default would give up
// long before the usage chunk lands.
func (p *Proxy) effectiveDrainTimeout(cred *config.CredentialConfig, modelID string) time.Duration {
	var credentialValue time.Duration
	credentialName := ""
	if cred != nil {
		credentialName = cred.Name
		credentialValue = cred.DrainTimeout
	}
	var modelValue time.Duration
	if p.modelManager != nil && modelID != "" {
		modelValue = p.modelManager.GetDrainTimeout(modelID, credentialName)
	}
	if resolved := resolveDurationOverride(modelValue, credentialValue, p.drainTimeout); resolved > 0 {
		return resolved
	}
	return StreamDrainTimeout
}

// effectiveCommitDeadline resolves the commit_deadline budget that applies to
// a request for a model served by cred: the wall-clock budget from request
// arrival to the first generated token, summed across every retry attempt. The
// chain is model -> credential -> server default; see resolveDurationOverride
// for the zero/negative rules. A result <= 0 means the feature is off. Unlike
// effectiveFirstTokenTimeout this budget is NOT reset per attempt -- it is the
// outer bound the retry loop must fit every attempt inside.
func (p *Proxy) effectiveCommitDeadline(cred *config.CredentialConfig, modelID string) time.Duration {
	var credentialValue time.Duration
	credentialName := ""
	if cred != nil {
		credentialName = cred.Name
		credentialValue = cred.CommitDeadline
	}
	var modelValue time.Duration
	if p.modelManager != nil && modelID != "" {
		modelValue = p.modelManager.GetCommitDeadline(modelID, credentialName)
	}
	return resolveDurationOverride(modelValue, credentialValue, p.globalCommitDeadline)
}

// effectiveAttemptReserve resolves the attempt_reserve that applies to a
// request for a model served by cred: the minimum commit budget that must
// remain before another retry attempt is started. The chain is model ->
// credential -> server default; see resolveDurationOverride for the
// zero/negative rules. A result <= 0 reserves nothing. Only meaningful with a
// positive effectiveCommitDeadline.
func (p *Proxy) effectiveAttemptReserve(cred *config.CredentialConfig, modelID string) time.Duration {
	var credentialValue time.Duration
	credentialName := ""
	if cred != nil {
		credentialName = cred.Name
		credentialValue = cred.AttemptReserve
	}
	var modelValue time.Duration
	if p.modelManager != nil && modelID != "" {
		modelValue = p.modelManager.GetAttemptReserve(modelID, credentialName)
	}
	return resolveDurationOverride(modelValue, credentialValue, p.globalAttemptReserve)
}

// commitDeadlineInstant returns the absolute moment a request that started at
// start must reach its commit point (first generated token for a stream, the
// complete buffered response otherwise) under the model's commit_deadline.
// ok is false when no commit_deadline is configured for this model/credential.
func (p *Proxy) commitDeadlineInstant(start time.Time, cred *config.CredentialConfig, modelID string) (deadline time.Time, ok bool) {
	budget := p.effectiveCommitDeadline(cred, modelID)
	if budget <= 0 {
		return time.Time{}, false
	}
	return start.Add(budget), true
}

// commitStopAt is the single rule every retry cascade uses to decide whether
// the commit_deadline leaves room to start another attempt. It takes the
// already-resolved remaining budget and attempt_reserve so the callers that
// also log those values resolve them only once (see bug about repeated
// re-resolution on the hot retry path).
//
// While another attempt could still follow (lastAttempt=false) the cascade
// must keep attempt_reserve of budget back for it, so it stops when
// remaining <= reserve. On the last allowed attempt there is no future attempt
// whose budget must be protected -- attemptPeekBudget likewise skips the
// reserve then -- so it only stops when the budget is genuinely gone
// (remaining <= 0). A reserve <= 0 reserves nothing (an inherited opt-out).
func commitStopAt(remaining, reserve time.Duration, lastAttempt bool) bool {
	if lastAttempt {
		return remaining <= 0
	}
	return remaining <= reserve
}

// commitCascadeExhausted reports whether the commit_deadline leaves no room to
// start another attempt. It resolves the current credential's budget and
// reserve and applies commitStopAt, so the proxy-like dispatch loop, the
// simulated non-stream retry loop and the post-peek reclassification all use
// the exact same exhaustion definition as the main retry loop (previously those
// paths only checked remaining <= 0 and silently ignored attempt_reserve).
// active is false when no commit_deadline is configured for this model/cred.
func (p *Proxy) commitCascadeExhausted(start time.Time, cred *config.CredentialConfig, modelID string, lastAttempt bool) (exhausted, active bool) {
	remaining, active := p.commitBudgetRemaining(start, cred, modelID)
	if !active {
		return false, false
	}
	var reserve time.Duration
	if !lastAttempt {
		reserve = p.effectiveAttemptReserve(cred, modelID)
	}
	return commitStopAt(remaining, reserve, lastAttempt), true
}

// commitBudgetRemaining reports how much of the model's commit_deadline budget
// is left, measured from the moment the client's request arrived (start), not
// from the current attempt's send -- the whole point of commit_deadline is to
// bound the sum over every retry attempt, so pre-send time on earlier attempts
// must count against it. active is false when no commit_deadline is configured
// for this model/credential (the feature is off). A negative remaining means
// the budget is already exhausted.
func (p *Proxy) commitBudgetRemaining(start time.Time, cred *config.CredentialConfig, modelID string) (remaining time.Duration, active bool) {
	deadline := p.effectiveCommitDeadline(cred, modelID)
	if deadline <= 0 {
		return 0, false
	}
	return deadline - time.Since(start), true
}

// attemptPeekBudget computes the first-token peek budget for one streaming
// attempt under the model's commit_deadline. It never lets the attempt run past
// the commit deadline: with T the commit budget, e the time already spent and r
// the attempt_reserve, the attempt is capped at T-e-r while another attempt
// could still follow (so a miss leaves r for it), or T-e on the last attempt.
// A configured first_token_timeout still applies when it is smaller. ok is
// false only when the budget is genuinely exhausted (T-e <= 0), in which case
// the caller must stop rather than send another attempt.
//
// The reserve is a *lower bound on what must remain to start another attempt*,
// never a reason to abort an attempt that can still run: subtracting it is
// clamped so it can never drive the budget to zero or negative (a reserve >=
// the commit budget, possible when the two are configured at different levels,
// used to abort a healthy first attempt solely from reserve arithmetic). A
// negative reserve (an explicit opt-out inherited from a higher level) reserves
// nothing.
//
// When no commit_deadline is configured the caller's per-attempt
// first_token_timeout is returned unchanged.
func (p *Proxy) attemptPeekBudget(start time.Time, cred *config.CredentialConfig, modelID string, firstTokenBudget time.Duration, lastAttempt bool) (budget time.Duration, ok bool) {
	remaining, active := p.commitBudgetRemaining(start, cred, modelID)
	if !active {
		return firstTokenBudget, true
	}
	if remaining <= 0 {
		return 0, false
	}
	peekCap := remaining
	if !lastAttempt {
		if reserve := p.effectiveAttemptReserve(cred, modelID); reserve > 0 && reserve < remaining {
			peekCap = remaining - reserve
		}
	}
	if firstTokenBudget > 0 && firstTokenBudget < peekCap {
		return firstTokenBudget, true
	}
	return peekCap, true
}

// effectiveAttemptTimeoutBan resolves how long the credential is banned for a
// model after an attempt-timeout miss (see timeoutAttemptBanDuration). The chain
// is model -> credential -> built-in 30s default; see resolveDurationOverride
// for the zero/negative rules. A negative result disables the ban (the attempt
// is still retried on the next credential).
func (p *Proxy) effectiveAttemptTimeoutBan(cred *config.CredentialConfig, modelID string) time.Duration {
	var credentialValue time.Duration
	credentialName := ""
	if cred != nil {
		credentialName = cred.Name
		credentialValue = cred.AttemptTimeoutBan
	}
	var modelValue time.Duration
	if p.modelManager != nil && modelID != "" {
		modelValue = p.modelManager.GetAttemptTimeoutBan(modelID, credentialName)
	}
	return resolveDurationOverride(modelValue, credentialValue, timeoutAttemptBanDuration)
}

// attemptClient returns the *http.Client to send cred's attempt of modelID on,
// and whether the attempt-timeout ban applies to it. useFastHeaderClient must
// already reflect that this specific attempt is sent upstream with
// "stream": true (see its own doc comment at the call site) -- a model or
// credential whose override (or the server default) is positive still gets
// the plain client when that is not the case (image generation, embeddings,
// non-streaming Responses API: see the client field's doc comment for why).
func (p *Proxy) attemptClient(cred *config.CredentialConfig, modelID string, useFastHeaderClient bool) (client *http.Client, timeoutEnabled bool) {
	if !useFastHeaderClient {
		return p.client, false
	}
	timeout := p.effectiveResponseHeaderTimeout(cred, modelID)
	if timeout <= 0 {
		// <= 0 collapses two different sources back into one outcome: the
		// model/credential never had a budget to begin with (every level is
		// zero), or an explicitly negative level opted out of a positive one
		// above it. effectiveResponseHeaderTimeout tells those apart; past
		// this point there is nothing left to tell apart -- neither case has a
		// budget to enforce or a ban to apply.
		return p.client, false
	}
	p.streamingClientsMu.Lock()
	if v, ok := p.streamingClients[timeout]; ok {
		p.streamingClientsMu.Unlock()
		return v, true
	}
	p.streamingClientsMu.Unlock()

	cfg := p.streamingClientBaseCfg
	cfg.ResponseHeaderTimeout = timeout
	built := httputil.NewHTTPClient(&cfg)

	p.streamingClientsMu.Lock()
	defer p.streamingClientsMu.Unlock()
	// A concurrent caller may have built the same timeout first: keep its
	// client so all callers share one pool, and drop ours (it has no
	// connections yet).
	if v, ok := p.streamingClients[timeout]; ok {
		built.CloseIdleConnections()
		return v, true
	}
	if p.streamingClients == nil {
		p.streamingClients = make(map[time.Duration]*http.Client)
	}
	for len(p.streamingClients) >= maxStreamingClients && len(p.streamingClientOrder) > 0 {
		oldest := p.streamingClientOrder[0]
		p.streamingClientOrder = p.streamingClientOrder[1:]
		if evicted, ok := p.streamingClients[oldest]; ok {
			delete(p.streamingClients, oldest)
			evicted.CloseIdleConnections()
		}
	}
	p.streamingClients[timeout] = built
	p.streamingClientOrder = append(p.streamingClientOrder, timeout)
	return built, true
}

// Start launches background workers owned by Proxy.
func (p *Proxy) Start(ctx context.Context) {
	if p.sessionStore != nil {
		go p.sessionStore.StartCleanup(ctx, 2*time.Minute)
	}
}

func (p *Proxy) setSessionBinding(sessionID, modelID, credentialName string) {
	if p.sessionStore == nil || sessionID == "" || modelID == "" || credentialName == "" {
		return
	}
	p.sessionStore.Set(sessionID, modelID, credentialName)
}

func (p *Proxy) clearSessionBinding(sessionID, modelID string) {
	if p.sessionStore == nil || sessionID == "" || modelID == "" {
		return
	}
	p.sessionStore.Delete(sessionID, modelID)
}

// stickySessionKey is the key session bindings are stored under. Client
// session IDs are not unique across tenants (two customers may both send
// user="1" or the same prompt_cache_key), so for client keys the binding is
// scoped by the hashed API key. Master-key traffic (AIR-to-AIR hops, internal
// callers) keeps the raw session ID so a chain of routers shares the binding.
func (p *Proxy) stickySessionKey(logCtx *RequestLogContext) string {
	if logCtx == nil || logCtx.SessionID == "" {
		return ""
	}
	if logCtx.Token == "" || p.isMasterKey(logCtx.Token) {
		return logCtx.SessionID
	}
	sum := sha256.Sum256([]byte(logCtx.Token))
	return "k:" + hex.EncodeToString(sum[:8]) + ":" + logCtx.SessionID
}

// bindSessionAfterSuccess records which credential served a completed turn.
//
// The cascade decides, the binding follows:
//   - a bound credential that was only busy (its own RPM/TPM limit) or excluded
//     for this one request keeps the session: the next turn goes back to it and
//     to its warm prompt cache;
//   - a bound credential that failed or is banned loses the session to the
//     credential that served the turn;
//   - sessions are bound only to credentials in the best priority tier the model
//     has, so a turn served by a lower tier (cascade fallback) leaves the next
//     turn free to return to the primary tier.
func (p *Proxy) bindSessionAfterSuccess(logCtx *RequestLogContext, modelID, credentialName string) {
	if logCtx == nil || p.sessionStore == nil {
		return
	}
	if held := logCtx.StickyHeldCredential; held != "" && held != credentialName {
		return
	}
	if !p.balancer.IsTopPriorityForModel(credentialName, modelID, logCtx.stickyExclude, logCtx.Scope) {
		// The credential that served this turn isn't eligible to become the
		// session's home (reserve/lower tier). Any existing binding must still
		// go: it was never "held" here (that case returned above), so if it
		// pointed at a credential, that credential just failed or was banned
		// on this very request. Leaving it in place would make the next
		// turn's sticky lookup target that dead credential directly again,
		// bypassing the cascade's own fair selection among its live peers -
		// the exact bug this feature exists to fix, just one hop removed
		// (primary fails, reserve rescues, primary stays bound anyway).
		p.clearSessionBinding(p.stickySessionKey(logCtx), modelID)
		return
	}
	p.setSessionBinding(p.stickySessionKey(logCtx), modelID, credentialName)
}

// shouldClearSessionBindingOnFailure decides whether an incomplete request may
// drop the session binding. A client that hung up (499) says nothing about the
// bound credential, neither does a request the router refused before sending it
// upstream, and a binding held while its credential was busy must survive the
// failure of the substitute.
func shouldClearSessionBindingOnFailure(ctx context.Context, logCtx *RequestLogContext) bool {
	if logCtx.StickyHeldCredential != "" || logCtx.ErrorOrigin == ErrorOriginImagePolicyCache {
		return false
	}
	if logCtx.HTTPStatus == StatusClientClosedRequest || logCtx.ErrorOrigin == ErrorOriginClientCanceled ||
		logCtx.StreamOutcome == "client_aborted" {
		return false
	}
	if ctx == nil {
		return true
	}
	return httputil.AttemptsFrom(ctx).Count() > 0 && !errors.Is(ctx.Err(), context.Canceled)
}

// GetMasterKey returns the proxy master key.
func (p *Proxy) GetMasterKey() string {
	return p.masterKey
}

// isMasterKey reports whether token equals the master key using a constant-time
// comparison (timing-attack safe). An empty master key never matches, so an
// empty/absent token can never be mistaken for the master key.
func (p *Proxy) isMasterKey(token string) bool {
	if p.masterKey == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(token), []byte(p.masterKey)) == 1
}

// GetVersion returns the build version string.
func (p *Proxy) GetVersion() string {
	return p.version
}

// GetCommit returns the build commit hash.
func (p *Proxy) GetCommit() string {
	return p.commit
}

// GetRouterID returns this router's identity, the same value the proxy writes
// as kafkalog.SpendEvent.ServerRouterID. Non-LLM handlers that publish their
// own spend events (internal/yandexsearch) read it through this accessor
// rather than duplicating the hostname-fallback logic.
func (p *Proxy) GetRouterID() string {
	return p.routerID
}

// ProxyResponse holds response details from a proxy credential
type ProxyResponse struct {
	StatusCode           int
	Headers              http.Header
	Body                 []byte
	StreamBody           io.ReadCloser
	IsStreaming          bool
	ActualCredentialName string // Credential name from upstream X-Credential-Name header
	refusalSanitized     bool   // This completed non-stream body already passed the refusal boundary.
}

// cancelOnCloseBody wraps an upstream response body so the context that
// governs its lifetime is canceled when the caller closes the body.
type cancelOnCloseBody struct {
	io.ReadCloser
	cancel context.CancelFunc
}

func (b *cancelOnCloseBody) Close() error {
	err := b.ReadCloser.Close()
	b.cancel()
	return err
}

// upstreamRequestContext returns the context to use for the outbound provider
// call, derived from the incoming request's context.
//
// When drainUpstreamOnAbort is false (the default), it returns the client context
// unchanged: a client disconnect cancels the upstream call immediately, same
// as always — no extra spend, no phantom token counting.
//
// When drainUpstreamOnAbort is true, the returned context keeps the client's
// values (so OTEL span/trace propagation still works) but detaches
// cancellation: a client disconnect no longer tears down the upstream
// connection outright, giving streamToClient's abort path a real chance to
// drain the response, capture actual usage, and return the TCP connection to
// the pool. The detached call is still bounded — it gets canceled
// after the configured drain timeout once the client goes away, and by the
// returned cancel func once the upstream attempt finishes normally.
func (p *Proxy) upstreamRequestContext(clientCtx context.Context, cred *config.CredentialConfig, modelID string) (context.Context, context.CancelFunc) {
	if !p.effectiveDrainUpstreamOnAbort(cred, modelID) {
		return clientCtx, func() {}
	}

	ctx, cancel := context.WithCancel(context.WithoutCancel(clientCtx))
	go func() {
		select {
		case <-clientCtx.Done():
			timer := time.NewTimer(p.effectiveDrainTimeout(cred, modelID))
			defer timer.Stop()
			select {
			case <-timer.C:
				cancel()
			case <-ctx.Done():
			}
		case <-ctx.Done():
		}
	}()
	return ctx, cancel
}

// stampFirstUpstreamSend records the first moment this request body is
// handed to an upstream provider. Retries/fallbacks call this again on the
// same logCtx without moving the timestamp, keeping it anchored to the
// first attempt. Also records the router-side processing time (StartTime →
// UpstreamSendTime) as a Prometheus histogram — the whole point of the
// field is to break duration_ms into router cost and upstream cost, and the
// metric is the queryable form of that split.
func (p *Proxy) stampFirstUpstreamSend(logCtx *RequestLogContext) {
	if logCtx == nil {
		return
	}
	if !logCtx.UpstreamSendTime.IsZero() {
		return
	}
	logCtx.UpstreamSendTime = time.Now()
	if logCtx.Credential != nil {
		p.metrics.RecordUpstreamSendDelay(logCtx.Credential.Name,
			endpointFromLogContext(logCtx),
			logCtx.UpstreamSendTime.Sub(logCtx.StartTime))
	}
}

// executeProxyRequest executes a request to a proxy credential and returns response details.
// This is a private helper method to avoid code duplication between forwardToProxy and related functions.
func (p *Proxy) executeProxyRequest(
	r *http.Request,
	cred *config.CredentialConfig,
	modelID string,
	body []byte,
	start time.Time,
	logCtx *RequestLogContext,
) (*ProxyResponse, error) {
	// Build target URL
	proxyBaseURL := strings.TrimSuffix(cred.BaseURL, "/")
	targetURL := proxyBaseURL + r.URL.Path
	if r.URL.RawQuery != "" {
		targetURL += "?" + r.URL.RawQuery
	}

	// A new upstream attempt (see sendToCredential): clear the previous one's
	// stop data and error code before this one is sent.
	if logCtx != nil {
		logCtx.stops().Reset()
		logCtx.errorCodeHint = ""
	}
	// Create proxy request. The incoming request context carries the OTEL span,
	// so the client span parents correctly and traceparent is propagated. By
	// default the upstream call is also canceled if the client disconnects; see
	// upstreamRequestContext for the drainUpstreamOnAbort exception.
	//
	// cancelUpstream is owned by this function until a streaming response hands
	// it off to the returned StreamBody's Close(): the deferred cancel below
	// covers every other return path (request-build error, transport error,
	// non-streaming body read), but a streaming caller drains — and closes —
	// the body well after this function returns, so canceling here would tear
	// down the connection before a single chunk is read.
	upstreamCtx, cancelUpstream := p.upstreamRequestContext(r.Context(), cred, modelID)
	cancelOwned := true
	defer func() {
		if cancelOwned {
			cancelUpstream()
		}
	}()
	var anthropicBetas []string
	if r.URL.Path == "/v1/messages" {
		body, anthropicBetas = anthropicconv.ExtractBetaHeader(body)
	}
	body = forceWebSearchResultsForPath(logCtx, r.URL.Path, body)
	proxyReq, err := http.NewRequestWithContext(httputil.WithProxyURL(upstreamCtx, cred.ProxyURL), r.Method, targetURL, bytes.NewReader(body)) //nolint:gosec // G704: targetURL's host is proxyBaseURL from a configured credential, not attacker-controlled — only the path/query comes from the incoming request
	if err != nil {
		p.logger.ErrorContext(r.Context(), "Failed to create proxy request", "error", upstreamErrorForLog(err, targetURL), "url", security.RedactURLForLog(targetURL))
		return nil, err
	}

	// Copy headers (skip hop-by-hop headers)
	copyRequestHeaders(proxyReq, r, cred.APIKey)
	mergeAnthropicBetaHeader(proxyReq.Header, anthropicBetas)
	// Mark request as coming from an internal proxy client so the upstream router
	// knows to include the X-Credential-Name response header.
	proxyReq.Header.Set(HeaderAIRProxyClient, "1")
	proxyReq.Header.Set(HeaderLegacyAIRProxyClient, "1")
	setForwardedSessionHeader(proxyReq.Header, cred, logCtx)
	if carriesCredentialDenylist(cred) {
		if err := setCredentialDenylistHeader(proxyReq.Header, effectiveCredentialDenylist(r.Context())); err != nil {
			return nil, err
		}
	}

	// Send request
	p.stampFirstUpstreamSend(logCtx)
	httputil.AttemptsFrom(proxyReq.Context()).Begin(cred.Name)
	resp, err := p.client.Do(proxyReq) //nolint:gosec // G704: same targetURL as above, host isn't attacker-controlled
	if err != nil {
		if isClientCanceledTransportError(r, err) {
			// The client is already gone -- don't count this against the
			// credential's error rate, and let the caller's retry loop know
			// (via the same check) that trying another credential is
			// pointless. See ErrorOriginClientCanceled's doc comment.
			p.logger.DebugContext(r.Context(), "Proxy request aborted: client disconnected",
				"credential", cred.Name,
				"model", modelID,
				"error", upstreamErrorForLog(err, targetURL),
				"url", security.RedactURLForLog(targetURL),
			)
			return nil, err
		}
		// Transport failure on one credential — the caller retries with another
		// credential or fallback, so this is WARN; the final outcome (success or
		// exhausted attempts) is logged at the appropriate level by the caller.
		if isTimeoutError(err) {
			p.logger.WarnContext(r.Context(), "Proxy request timeout",
				"credential", cred.Name,
				"model", modelID,
				"error", upstreamErrorForLog(err, targetURL),
				"url", security.RedactURLForLog(targetURL),
			)
		} else {
			p.logger.WarnContext(r.Context(), "Failed to proxy request",
				"credential", cred.Name,
				"model", modelID,
				"error", upstreamErrorForLog(err, targetURL),
				"url", security.RedactURLForLog(targetURL),
			)
		}
		// Proxy/AIR credentials are dynamic relays -- their 429/5xx reflect
		// downstream capacity, not a permanent credential failure, so they are
		// deliberately not recorded in fail2ban or reported to the health
		// worker. This function only runs for a proxy-like credential: the
		// dispatcher enters the proxy branch on cred.IsProxyLike(), and the
		// fallback balancer selects with allowOnlyProxy=true. The old
		// `if !cred.IsProxyLike()` guard here was therefore unreachable, and a
		// 429 on this path was never classified (it could not be, without
		// buffering the body).
		//
		// Per-attempt failure — tracked separately from the client-facing
		// RequestsTotal/RequestDuration metrics, which the caller records exactly
		// once per client request at the final outcome (see ProxyRequest/TryFallbackProxy).
		p.metrics.RecordCredentialAttemptError(cred.Name)
		return nil, err
	}
	// Proxy/AIR credentials are dynamic relays -- their status is not recorded
	// in fail2ban or reported to the health worker (see the transport-error
	// branch above). The old guard here tested !IsProxyLike() inside a function
	// only reached for proxy-like credentials, so it never ran; and the body
	// is handed to the caller for streaming, so classifying it here would have
	// meant buffering the stream.
	if resp.StatusCode != http.StatusOK {
		p.metrics.RecordCredentialAttemptError(cred.Name)
	}

	p.logger.DebugContext(r.Context(), "Proxy request forwarded",
		"credential", cred.Name,
		"target_url", security.RedactURLForLog(targetURL),
		"status_code", resp.StatusCode,
		"duration", time.Since(start),
	)

	actualCredName := resp.Header.Get("X-Credential-Name")

	// For streaming responses, return body reader directly to avoid buffering entire stream.
	// Ownership of cancelUpstream transfers to the wrapped body: the caller
	// always closes StreamBody once it's done reading (normal completion, or
	// after the drainUpstreamOnAbort grace period), which is the correct point
	// to cancel the detached upstream context.
	if IsStreamingResponse(resp) {
		cancelOwned = false
		return &ProxyResponse{
			StatusCode:           resp.StatusCode,
			Headers:              resp.Header,
			StreamBody:           &cancelOnCloseBody{ReadCloser: resp.Body, cancel: cancelUpstream},
			IsStreaming:          true,
			ActualCredentialName: actualCredName,
		}, nil
	}

	defer func() {
		if closeErr := resp.Body.Close(); closeErr != nil {
			p.logger.WarnContext(r.Context(), "Failed to close proxy response body", "error", closeErr)
		}
	}()

	// Read response body with size limit protection
	respBody, err := p.readLimitedResponseBody(resp.Body)
	if err != nil {
		p.logger.WarnContext(r.Context(), "Failed to read proxy response body, caller may retry",
			"credential", cred.Name, "model", modelID, "error", err)
		// This attempt genuinely failed (got a response, then lost the body).
		// Only record here if the StatusOK check above didn't already count it —
		// status 200 with a failed body read is exactly the case that check
		// can't see; guarding on StatusOK keeps this to exactly one record per
		// failed attempt either way.
		if resp.StatusCode == http.StatusOK {
			p.metrics.RecordCredentialAttemptError(cred.Name)
		}
		return nil, err
	}

	if mappedStatus, ok := statusCodeFromProviderBodyError(resp.StatusCode, respBody); ok {
		// resp.StatusCode != http.StatusOK already recorded this attempt as
		// failed above; only record here when the original status was 200,
		// to keep this at exactly one RecordCredentialAttemptError per
		// failed attempt.
		if resp.StatusCode == http.StatusOK {
			p.metrics.RecordCredentialAttemptError(cred.Name)
		}
		resp.StatusCode = mappedStatus
	}

	// Return complete response information
	return &ProxyResponse{
		StatusCode:           resp.StatusCode,
		Headers:              resp.Header,
		Body:                 respBody,
		IsStreaming:          false,
		ActualCredentialName: actualCredName,
	}, nil
}

// forwardToProxy forwards a request to a proxy credential and returns response details.
// This enables fallback retry logic at the caller level.
//
// Protection against infinite fallback recursion:
// - The caller (main proxy handler or TryFallbackProxy) decides if fallback retry should be attempted
// - This function does NOT perform fallback retry
// - The caller can retry an account-bound history refusal before committing the response
func (p *Proxy) forwardToProxy(
	_ http.ResponseWriter,
	r *http.Request,
	modelID string,
	cred *config.CredentialConfig,
	body []byte,
	start time.Time,
	logCtx *RequestLogContext,
) (*ProxyResponse, error) {
	return p.executeProxyRequest(r, cred, modelID, body, start, logCtx)
}

func (p *Proxy) ProxyRequest(w http.ResponseWriter, r *http.Request) {
	p.withModerationResponseCapture(w, r, func(w http.ResponseWriter, r *http.Request) {
		p.WithResponseCompatibility(w, r, p.proxyRequest)
	})
}

func (p *Proxy) WithResponseCompatibility(
	w http.ResponseWriter,
	r *http.Request,
	next func(http.ResponseWriter, *http.Request),
) {
	// Native Anthropic Messages, System One and rerank replies are not shaped
	// like the OpenAI responses the LiteLLM layer knows: it would rewrite and
	// drop fields of them (nulls included).
	if p.responseCompat == nil || r.URL.Path == "/v1/messages" || isSystemOnePath(r.URL.Path) || isRerankPath(r.URL.Path) {
		next(w, r)
		return
	}

	r, _ = withResponseCompatRequest(r)
	r.Header.Del("Accept-Encoding")
	writer := newResponseCompatibilityWriter(w, p.responseCompat, r)
	next(writer, r)
	if err := writer.Close(); err != nil {
		p.logger.DebugContext(r.Context(), "Failed to write LiteLLM-compatible response", "error", err)
	}
}

// nextRetryCredential picks the next untried credential for modelID via the
// balancer (respecting triedCreds/attemptedCreds/logCtx.Scope exactly as
// proxyRequest's main retry loop does), prepares the request for it, and
// resolves its billing price -- skipping (and marking tried) any candidate
// that fails preparation or has no resolvable price. ready=false means no
// usable candidate was found; the caller stops retrying. Shared by
// proxyRequest's own loop and handleSimulatedNonStream's retry
// (stream_simulated.go) -- the only reason this exists as its own method
// rather than staying inlined.
//
// rateLimited reports that the balancer refused because every candidate was
// rate-limited (RPM/TPM saturated or a full tier), as opposed to there being
// no candidate at all. The two are different failures for the client: the
// first is a 429 with a Retry-After ("come back later"), the second a 503
// ("this model has no capacity right now"). The balancer already
// distinguishes them (ErrRateLimitExceeded vs ErrNoCredentialsAvailable);
// without this flag that distinction dies here, and a request whose only
// credential was momentarily over its limit surfaces as a generic 502
// ("All provider attempts failed") instead.
func (p *Proxy) nextRetryCredential(
	r *http.Request,
	logCtx *RequestLogContext,
	modelID string,
	cred *config.CredentialConfig,
	prepared *orchestratedRequest,
	streaming bool,
	attempt int,
	triedCreds, attemptedCreds map[string]bool,
) (nextCred *config.CredentialConfig, nextReq credentialPreparedRequest, ready bool, rateLimited bool, prepFault error) {
	// This helper is used by simulated stream handlers, which send through the
	// direct-provider path. A proxy-like credential needs proxyRequest dispatch.
	exclude := maps.Clone(triedCreds)
	for _, proxyCred := range p.balancer.GetProxyCredentials() {
		exclude[proxyCred.Name] = true
	}
	for {
		candidate, lease, err := p.balancer.NextRetryForModelExcludingScopedLease(modelID, cred, exclude, attemptedCreds, logCtx.Scope)
		if err != nil {
			p.logger.DebugContext(r.Context(), "No more retry credentials available",
				"model", modelID, "attempt", attempt, "error", err)
			return nil, credentialPreparedRequest{}, false, errors.Is(err, balancer.ErrRateLimitExceeded), nil
		}
		preparedRetry, prepErr := p.prepareRequestForCredential(
			r,
			prepared.baseBody,
			prepared.baseProxyBody,
			modelID,
			prepared.baseRealModelID,
			prepared.basePath,
			streaming,
			candidate,
			prepared.isResponsesAPI,
			prepared.responsesPrevHandled,
			prepared.stickyCacheEligible,
			prepared.autoCacheControlDisabled,
			prepared.forceStreamForTTFTDisabled,
		)
		if prepErr != nil && isMessagesReasoningDisabledError(prepErr) {
			triedCreds[candidate.Name] = true
			exclude[candidate.Name] = true
			p.logger.DebugContext(r.Context(), "Retry credential skipped: thinking cannot be disabled on this route",
				"credential", candidate.Name,
				"provider", string(candidate.Type),
				"model", modelID,
				"attempt", attempt,
				"error", prepErr)
			p.rateLimiter.ReleaseLease(lease)
			continue
		}
		if prepErr != nil && isClientRequestFault(prepErr) {
			// The request itself is at fault: no other credential can accept
			// it either, so the client gets the classified error instead of
			// the transport failure that triggered the retry.
			p.logger.WarnContext(r.Context(), "Retry request rejected by the request validators",
				"credential", candidate.Name,
				"provider", string(candidate.Type),
				"model", modelID,
				"attempt", attempt,
				"error", prepErr)
			return nil, credentialPreparedRequest{}, false, false, prepErr
		}
		if prepErr == nil {
			publicModelID := logCtx.PublicModelID
			if publicModelID == "" {
				publicModelID = modelID
			}
			retryPriceModelID, retryPrice, retryWindow, retryPriceSource := p.resolveRetryBillingPriceWithSource(
				logCtx, publicModelID, modelID, preparedRetry.realModelID,
			)
			if retryPrice == nil && p.spendTrackingEnabled() {
				triedCreds[candidate.Name] = true
				exclude[candidate.Name] = true
				p.logger.ErrorContext(r.Context(), "Retry credential skipped: model price unavailable",
					"credential", candidate.Name,
					"model", modelID,
					"real_model", preparedRetry.realModelID,
					"request_id", logCtx.RequestID)
				p.rateLimiter.ReleaseLease(lease)
				continue
			}
			// Carried on preparedRetry, applied only once this candidate is
			// actually used - see credentialPreparedRequest's doc comment and
			// its sibling in nextCrossTypeRetryCredential.
			preparedRetry.billingPriceModelID = retryPriceModelID
			preparedRetry.billingPrice = retryPrice
			preparedRetry.billingPriceWindow = retryWindow
			preparedRetry.billingPriceSource = retryPriceSource
			preparedRetry.rpmLease = lease
			return candidate, preparedRetry, true, false, nil
		}
		triedCreds[candidate.Name] = true
		exclude[candidate.Name] = true
		p.logger.WarnContext(r.Context(), "Failed to prepare retry request for credential",
			"credential", candidate.Name,
			"provider", string(candidate.Type),
			"model", modelID,
			"attempt", attempt,
			"error", prepErr)
		p.rateLimiter.ReleaseLease(lease)
	}
}

// credentialSendOutcome bundles everything proxyRequest needs from a
// successful sendToCredential call to continue processing the response:
// closing the body, classifying isStreamingResp, and the later
// Gemini-continuation / response-conversion code that reads
// conv/provResponses/requestBody/proxyReq, all built inside sendToCredential.
type credentialSendOutcome struct {
	resp             *http.Response
	conv             *converter.ProviderConverter
	provResponses    responses.ProviderResponses
	targetURL        string
	requestBody      []byte
	proxyReq         *http.Request
	loopGateForced   *loopGateForcedStream
	fanOutInputFault bool
	fannedOut        bool
	// attempt is the number of the attempt this outcome belongs to: the one
	// Begin gave it when it was sent. The outcome is reported for that
	// attempt, and the 429's kind is put on it by that number (see
	// reportHealth), so the outcome and the attempt cannot drift apart.
	attempt int
}

// sendToCredential builds and sends the actual upstream request for cred --
// the shared implementation behind proxyRequest's main retry loop and
// handleSimulatedNonStream's retry (stream_simulated.go). On a fatal,
// non-retryable failure (conversion/validation error, request-build failure,
// an oversized fanned-out reply) it writes the client response itself
// (exactly as proxyRequest's inline code did) and returns done=true -- the
// caller must return immediately without writing anything else.
// isClientGone=true means the client already left: stop retrying entirely
// (not a credential failure); transportErr is still set the same way the
// original inline code set it (for the final "no response" tail's
// classification) but shouldRetry is always false here. Otherwise
// shouldRetry=true means a retryable failure the caller should try the next
// credential for, with retryReason and transportErr set exactly the way
// proxyRequest's inline code set them (including its one asymmetry: a Vertex
// token failure sets retryReason but leaves transportErr nil, same as
// today). A local image download failure skips provider health reporting.
// For upstream failures, p.balancer.RecordResponse and p.metrics.RecordCredentialAttemptError
// are already called internally for every retryable case -- the caller must
// not call them again for the same attempt. attemptedCreds is mutated here
// exactly where the original inline code mutated it (marking cred attempted
// right before the actual send).
func (p *Proxy) sendToCredential(
	r *http.Request,
	w http.ResponseWriter,
	logCtx *RequestLogContext,
	cred *config.CredentialConfig,
	prepared *orchestratedRequest,
	modelID, realModelID string,
	body []byte,
	streaming, isEmbeddings, isImageEdit bool,
	attempt int,
	start time.Time,
	attemptedCreds map[string]bool,
	embedFanOutReplies *embedContentFanOutReplies,
) (outcome credentialSendOutcome, done bool, isClientGone bool, shouldRetry bool, retryReason RetryReason, transportErr error) {
	// A new upstream attempt: the previous attempt's classified error code
	// belongs to it, not to the response this one produces (see logErrorCode).
	if logCtx != nil {
		logCtx.errorCodeHint = ""
	}
	// A retry or model switch may replay Gemini's signed tool IDs through an
	// unrelated provider. Keep the suffix only for Gemini and downstream AIR.
	body = stripThoughtSignaturesForCredential(body, cred.EffectiveProviderType())
	body = p.applyAnthropicDefaultMaxTokens(cred, prepared, realModelID, body)

	prepared.imageBudget.BeginAttempt()
	// Create converter and build request body / target URL.
	// nativeResponses path uses ProviderResponses (Vertex AI, Anthropic) directly.
	// All other paths use the Chat Completions ProviderConverter.
	var requestBody []byte
	var conv *converter.ProviderConverter
	var provResponses responses.ProviderResponses
	var targetURL string
	if prepared.nativeResponses {
		// force_stream_for_ttft: when the toggle forced a non-streaming
		// client request to stream upstream, the provider converter must
		// build the streaming request (Vertex's stream switch lives in the
		// URL, driven by IsStreaming). The response path then reassembles
		// the SSE back into non-stream JSON.
		nativeStreaming := streaming || prepared.forcedNativeNonStream
		mode := responses.ResponsesRequestMode{
			ModelID:        realModelID,
			DisplayModelID: modelID,
			IsStreaming:    nativeStreaming,
			ImageBudget:    prepared.imageBudget,
			Stops:          logCtx.stops(),
		}
		provResponses = responses.NewProviderResponses(cred.EffectiveProviderType(), mode)
		if provResponses == nil {
			p.logger.ErrorContext(r.Context(), "Native Responses converter unavailable",
				"error_code", http.StatusInternalServerError,
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID,
				"request_id", logCtx.RequestID)
			logCtx.Status = "failure"
			logCtx.HTTPStatus = http.StatusInternalServerError
			logCtx.ErrorMsg = "Native Responses converter unavailable"
			logCtx.TargetURL = cred.BaseURL
			WriteErrorInternal(w, "Failed to convert request")
			return credentialSendOutcome{}, true, false, false, "", nil
		}
		var convErr error
		requestBody, _, convErr = provResponses.RequestFrom(body)
		if convErr != nil {
			var validationErr *converterutil.RequestValidationError
			if errors.As(convErr, &validationErr) {
				status := statusForValidationError(validationErr)
				p.logger.WarnContext(r.Context(), "Invalid Responses API request for provider format",
					"error_code", status,
					"credential", cred.Name, "provider", string(cred.Type),
					"model", modelID, "error", convErr,
					"request_id", logCtx.RequestID)
				logCtx.Status = "failure"
				logCtx.HTTPStatus = status
				logCtx.ErrorMsg = convErr.Error()
				logCtx.TargetURL = cred.BaseURL
				writeValidationError(w, validationErr, convErr.Error())
				return credentialSendOutcome{}, true, false, false, "", nil
			}
			p.logger.ErrorContext(r.Context(), "Failed to convert Responses API request to provider format",
				"error_code", http.StatusInternalServerError,
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", convErr,
				"request_id", logCtx.RequestID)
			logCtx.Status = "failure"
			logCtx.HTTPStatus = http.StatusInternalServerError
			logCtx.ErrorMsg = fmt.Sprintf("Request conversion failed: %v", convErr)
			logCtx.TargetURL = cred.BaseURL
			WriteErrorInternal(w, "Failed to convert request")
			return credentialSendOutcome{}, true, false, false, "", nil
		}
		targetURL = provResponses.BuildURL(cred)
	} else {
		// Use realModelID for URL construction and body conversion (provider-facing name).
		// modelID (alias) is used for credential selection and rate limiting.
		conv = converter.New(cred.EffectiveProviderType(), converter.RequestMode{
			ImageBudget:              prepared.imageBudget,
			IsImageGeneration:        logCtx.IsImageGeneration,
			IsImageEdit:              isImageEdit,
			ImageEditsViaGenerations: cred.ImageEditsViaGenerations,
			IsEmbeddings:             isEmbeddings,
			// forcedChatNonStream: force_stream_for_ttft forced a non-streaming
			// chat request to stream upstream. For Vertex/Gemini the streaming
			// switch lives in the URL, not the body, so IsStreaming must be true
			// here or the upstream stays non-streaming and TTFT goes unmeasured
			// (see applyForceStream).
			IsStreaming: streaming || prepared.forcedChatNonStream,
			// prepared.convertedToResponses means body is already
			// Responses-shaped here too (orchestrator.go's
			// ChatRequestToResponses, for a responses_only model) -- not
			// just the passthrough case. Without it, the default-provider
			// branch's `!c.mode.IsResponsesAPI` check (converter.go)
			// mistakes it for a Chat-shaped body and runs
			// ConvertWebSearchTools/ForceWebSearchResults on it, which
			// silently drops every non-function/non-web_search hosted
			// tool (code_interpreter, file_search, image_generation, mcp,
			// custom, ...) and its tool_choice -- tools the Responses API
			// (unlike Chat Completions) actually supports.
			IsResponsesAPI:      prepared.passthroughResponses || prepared.convertedToResponses,
			IsSystemOne:         logCtx.IsSystemOne,
			IsRerank:            logCtx.IsRerank,
			AllowDeepSeekNative: deepSeekNativeCapableFor(modelID, realModelID, cred),
			MessagesPassthrough: prepared.convertedMessages && r.URL.Path == "/v1/messages",
			ModelID:             realModelID,
			DisplayModelID:      modelID,
			ContentType:         r.Header.Get("Content-Type"),
			BaseURL:             cred.BaseURL,
			IsVLLM:              cred.Type == config.ProviderTypeVLLM,
			Stops:               logCtx.stops(),
		})
		var convErr error
		requestBody, convErr = conv.RequestFrom(body)
		if convErr != nil {
			var validationErr *converterutil.RequestValidationError
			if errors.As(convErr, &validationErr) {
				status := statusForValidationError(validationErr)
				p.logger.WarnContext(r.Context(), "Invalid request for provider format",
					"error_code", status,
					"credential", cred.Name, "provider", string(cred.Type),
					"model", modelID, "error", convErr,
					"request_id", logCtx.RequestID)
				logCtx.Status = "failure"
				logCtx.HTTPStatus = status
				logCtx.ErrorMsg = convErr.Error()
				logCtx.TargetURL = cred.BaseURL
				writeValidationError(w, validationErr, convErr.Error())
				return credentialSendOutcome{}, true, false, false, "", nil
			}
			// Fatal: conversion error won't be fixed by another credential
			p.logger.ErrorContext(r.Context(), "Failed to convert request to provider format",
				"error_code", http.StatusInternalServerError,
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", convErr,
				"request_id", logCtx.RequestID)
			logCtx.Status = "failure"
			logCtx.HTTPStatus = http.StatusInternalServerError
			logCtx.ErrorMsg = fmt.Sprintf("Request conversion failed: %v", convErr)
			logCtx.TargetURL = cred.BaseURL
			WriteErrorInternal(w, "Failed to convert request")
			return credentialSendOutcome{}, true, false, false, "", nil
		}
		targetURL = conv.BuildURL(cred)
	}
	// The orchestrator and retry loop set r.URL.Path to the outgoing route
	// (including Messages → Chat and Chat → Responses). Only rewrite this attempt.
	if cred.Type == config.ProviderTypeOpenAI && cred.InlineImageURLs {
		inlined, err := p.inlineImageURLs(requestBody, r.URL.Path, prepared.imageBudget)
		if err != nil {
			// Local preparation failed before contacting the provider. Leave its health unchanged.
			attemptedCreds[cred.Name] = true
			p.logger.WarnContext(r.Context(), "Could not inline image URLs for credential", "credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID, "error", err)
			return credentialSendOutcome{}, false, false, true, RetryReasonImageDownload, err
		}
		requestBody = inlined
	}
	if targetURL == "" {
		baseURL := strings.TrimSuffix(cred.BaseURL, "/")
		urlPath := r.URL.Path
		if conv != nil && conv.SendsImageEditAsGeneration() {
			urlPath = "/v1/images/generations"
		}

		// Strip version prefix from urlPath if baseURL already ends with a version.
		// This prevents double-versioning like /v4/v1/... when baseURL contains /v4
		// and the incoming request path starts with /v1.
		if versionPrefix := extractVersionSuffix(baseURL); versionPrefix != "" {
			if pathVersion := extractVersionPrefix(urlPath); pathVersion != "" {
				urlPath = strings.TrimPrefix(urlPath, pathVersion)
			}
		}

		targetURL = baseURL + urlPath
		if r.URL.RawQuery != "" {
			targetURL += "?" + r.URL.RawQuery
		}
	}
	anthropicBetas := append([]string(nil), prepared.messagesMetadata.AnthropicBetas...)
	// The real Anthropic API (and ProMan/CometAPI's own Anthropic-compatible backends)
	// reject "anthropic_beta" as a body field outright ("Extra inputs are not
	// permitted") — it must travel as the anthropic-beta HTTP header instead. This
	// mirrors the unconditional strip forwardToProxy already does for proxy-like
	// credentials on /v1/messages (see ExtractBetaHeader call there).
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeAnthropic, config.ProviderTypeProMan, config.ProviderTypeCometAPI:
		var generatedBetas []string
		requestBody, generatedBetas = anthropicconv.ExtractBetaHeader(requestBody)
		anthropicBetas = append(anthropicBetas, generatedBetas...)
	}
	// Mirrors orchestrator.go's InjectCacheControl call, which runs on the
	// client's original body (Chat/Messages-shaped) before this point. For a
	// nativeResponses credential that body is still Responses-API-shaped
	// (input/instructions, no messages/system) at that earlier point --
	// InjectCacheControl's shape check silently no-ops on it -- and only
	// becomes Anthropic/Bedrock Messages-shaped here, via provResponses.RequestFrom
	// above. Re-running it here is a no-op for every other path (it already
	// bailed out above on seeing an existing cache_control marker), and is the
	// only place that actually marks a /v1/responses request routed through
	// the native Responses converter.
	//
	// logCtx.CacheControlOutcome is set here too, for every Anthropic-wire
	// attempt regardless of eligibility: when InjectCacheControl already ran
	// above (or in orchestrator.go), its outcome is just carried over; when
	// this request was never eligible (no session/previous_response_id
	// signal, or an org opt-out), the body is inspected without being
	// touched, purely so a client's own cache_control still shows up in the
	// logs even though the router never acted on it. This is what lets
	// cache-eligibility analysis (which signal clients actually send, if
	// any) be done from logs alone, instead of re-deriving it after the
	// fact from ambiguous columns like cached_input_tokens.
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan, config.ProviderTypeBedrock:
		switch {
		case prepared.cacheControlOutcome != "":
			logCtx.CacheControlOutcome = prepared.cacheControlOutcome
		case p.stickyAutoCacheCtrl && prepared.stickyCacheEligible && !prepared.autoCacheControlDisabled:
			var outcome anthropicconv.CacheControlOutcome
			requestBody, outcome = anthropicconv.InjectCacheControlOutcome(requestBody)
			logCtx.CacheControlOutcome = string(outcome)
		default:
			// Not eligible for auto-injection: the returned (possibly
			// modified) body is discarded, requestBody is left exactly as
			// it was. Only CacheControlClientSupplied is meaningful to log
			// here -- it is a pure observation, never an action, so it's
			// true regardless of eligibility. CacheControlRouterInjected
			// would be a lie (we deliberately didn't send that body); report
			// CacheControlNone for it and for CacheControlNone itself.
			_, outcome := anthropicconv.InjectCacheControlOutcome(requestBody)
			if outcome == anthropicconv.CacheControlClientSupplied {
				logCtx.CacheControlOutcome = string(outcome)
			} else {
				logCtx.CacheControlOutcome = string(anthropicconv.CacheControlNone)
			}
		}
	default:
		// This attempt's credential doesn't speak Anthropic's wire protocol
		// at all, so it has nothing to report either way. Deliberately not
		// resetting to "" here: on a retry/fallback, an earlier attempt on
		// an Anthropic-wire credential may already have set this to
		// something meaningful (e.g. "router_injected"), and a later
		// fallback to e.g. an OpenAI credential must not erase that --
		// logCtx is reused across every attempt for the same request, and
		// the spend event this feeds is built once, after the last one.
		// Its zero value ("") already covers a request that never tried an
		// Anthropic-wire credential at all.
	}
	logCtx.loopGateFormat, logCtx.loopGateSettings = p.loopGateAttemptFormat(r.Context(), cred, modelID,
		loopGateUpstreamFormat(cred, r.URL.Path, prepared.passthroughResponses, prepared.passthroughMessages))
	var loopGateForced *loopGateForcedStream
	requestBody, loopGateForced = p.loopGateUpstreamBody(r.Context(), logCtx, cred, modelID, streaming, requestBody)
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan, config.ProviderTypeBedrock:
		// Counted here, after loopGateUpstreamBody, not right after the
		// outcome switch above: loop-gate currently never touches
		// cache_control (it only rewrites stream/stream_options for
		// FormatChat), but counting post-loop-gate means this stays correct
		// even if that changes later, instead of silently drifting from what
		// actually gets sent. Same retry-survival rule as CacheControlOutcome:
		// a later non-Anthropic-wire attempt simply isn't in this switch, so
		// it can't reset what an earlier attempt already counted.
		logCtx.CacheMarkersOut = anthropicconv.CountCacheMarkers(requestBody)
	}

	// For Vertex AI, obtain OAuth2 token
	var vertexToken string
	if cred.Type == config.ProviderTypeVertexAI {
		var tokenErr error
		vertexToken, tokenErr = p.tokenManager.GetToken(cred.Name, cred.CredentialsFile, cred.CredentialsJSON, cred.ProxyURL)
		if tokenErr != nil {
			p.logger.ErrorContext(r.Context(), "Failed to get Vertex AI token",
				"error_code", http.StatusInternalServerError,
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", tokenErr)
			// Token error is retryable (different credential may have valid token)
			p.recordBanSignal(cred, modelID, http.StatusInternalServerError, nil)
			// No attempt was begun for this credential (the token is fetched
			// before the request is built), so the outcome belongs to no
			// attempt: 0 says so, and no kind is put on one.
			p.reportHealth(r.Context(), 0, cred, modelID, http.StatusInternalServerError, 0, nil)
			// Per-attempt failure only — the client-facing RequestsTotal/RequestDuration
			// metrics are recorded exactly once at the final outcome below.
			p.metrics.RecordCredentialAttemptError(cred.Name)
			return credentialSendOutcome{}, false, false, true, RetryReasonAuthErr, nil
		}
	}

	upstreamCtx, cancelUpstream := p.upstreamRequestContext(r.Context(), cred, modelID)
	cancelOwned := true
	defer func() {
		if cancelOwned {
			cancelUpstream()
		}
	}()
	// Record only the tier, from the final outgoing body, on this attempt's span.
	// Do not retain prompts or replace the ingress-only RequestBodyRaw snapshot.
	if p.modelManager != nil && p.modelManager.GetServiceTier(modelID, cred.Name) != "" {
		if tier, ok := outgoingServiceTier(requestBody); ok {
			upstreamCtx = httputil.WithServiceTier(upstreamCtx, tier)
		}
	}
	proxyReq, reqErr := http.NewRequestWithContext(httputil.WithProxyURL(upstreamCtx, cred.ProxyURL), r.Method, targetURL, bytes.NewReader(requestBody)) //nolint:gosec // G704: targetURL's host comes from the matched credential's base URL, not the incoming request
	if reqErr != nil {
		// Fatal: request creation error
		p.logger.ErrorContext(r.Context(), "Failed to create proxy request", "error", upstreamErrorForLog(reqErr, targetURL), "url", security.RedactURLForLog(targetURL))
		logCtx.Status = "failure"
		logCtx.HTTPStatus = http.StatusInternalServerError
		logCtx.ErrorMsg = fmt.Sprintf("Failed to create request: %v", reqErr)
		logCtx.TargetURL = targetURL
		WriteErrorInternal(w, "Internal Server Error")
		return credentialSendOutcome{}, true, false, false, "", nil
	}

	// Copy headers and set auth
	copyHeadersSkipAuth(proxyReq, r)
	if conv != nil && conv.SendsImageEditAsGeneration() {
		// A digest of the client's body does not match the converted one.
		dropRepresentationIntegrityHeaders(proxyReq.Header)
	}
	if cred.Type == config.ProviderTypeAnthropic {
		// Client Origin would trigger Anthropic browser CORS authentication.
		proxyReq.Header.Del("Origin")
	}
	mergeAnthropicBetaHeader(proxyReq.Header, anthropicBetas)
	// For passthrough providers (OpenAI/Proxy) with multipart/form-data requests
	// (e.g. /v1/images/edits), preserve the original Content-Type so the boundary
	// parameter is forwarded intact. All other paths (Vertex, Anthropic, Bedrock,
	// and non-multipart OpenAI) always send JSON.
	originalContentType := r.Header.Get("Content-Type")
	isMultipartPassthrough := conv != nil && conv.IsPassthrough() &&
		strings.HasPrefix(strings.ToLower(originalContentType), "multipart/form-data")
	if !isMultipartPassthrough {
		proxyReq.Header.Set("Content-Type", "application/json")
	} else if rewrittenCT := conv.RewrittenContentType(); rewrittenCT != "" {
		// RequestFrom rewrote the multipart body (e.g. fixed image MIME types or
		// stripped response_format).  The boundary has changed so we must update the
		// Content-Type header to match the new boundary.
		proxyReq.Header.Set("Content-Type", rewrittenCT)
	}
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeVertexAI:
		proxyReq.Header.Set("Authorization", "Bearer "+vertexToken)
	case config.ProviderTypeGemini:
		proxyReq.Header.Set("x-goog-api-key", cred.APIKey)
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		if cred.AuthType == "bearer" {
			proxyReq.Header.Set("Authorization", "Bearer "+cred.APIKey)
		} else {
			proxyReq.Header.Set("X-Api-Key", cred.APIKey)
		}
		proxyReq.Header.Set("anthropic-version", "2023-06-01")
	case config.ProviderTypeBedrock:
		proxyReq.Header.Set("Authorization", "Bearer "+cred.APIKey)
	default:
		// A self-hosted vLLM commonly runs without --api-key: send no
		// Authorization header at all rather than a dangling "Bearer ".
		if cred.Type != config.ProviderTypeVLLM || cred.APIKey != "" {
			proxyReq.Header.Set("Authorization", "Bearer "+cred.APIKey)
		}
	}
	// Last, so per-credential request_headers override what the client sent
	// (e.g. a User-Agent the provider's WAF rejects).
	httputil.ApplyCredentialRequestHeaders(proxyReq.Header, cred)
	logCtx.loopGateRespawn = nil
	if streaming && logCtx.loopGateFormat == loopgate.FormatChat && logCtx.loopGateSettings.Mode == config.LoopGateEnforce {
		logCtx.loopGateRespawn = p.loopGateRespawner(r, proxyReq, requestBody, cred, modelID)
	}
	if loopGateForced != nil {
		loopGateForced.respawn = p.loopGateRespawner(r, proxyReq, requestBody, cred, modelID)
		p.setPromptTokensEstimate(logCtx, body, realModelID)
	}

	if p.logger.Enabled(context.Background(), slog.LevelDebug) {
		p.logger.DebugContext(r.Context(), "Proxy request details",
			"target_url", security.RedactURLForLog(targetURL), "credential", cred.Name,
			"request_body", logger.SanitizeRequestBodyForLog(requestBody, 500))
	}

	var configuredHeaders map[string]bool
	if len(cred.RequestHeaders) > 0 {
		configuredHeaders = make(map[string]bool, len(cred.RequestHeaders))
		for name := range cred.RequestHeaders {
			configuredHeaders[http.CanonicalHeaderKey(name)] = true
		}
	}
	debugHeaders := make(map[string]string)
	for key, values := range security.MaskSensitiveHeaders(proxyReq.Header) {
		if configuredHeaders[key] {
			// request_headers values may come from os.environ/ secrets.
			debugHeaders[key] = "[credential request_headers]"
			continue
		}
		debugHeaders[key] = strings.Join(values, ", ")
	}
	p.logger.DebugContext(r.Context(), "Proxy request headers", "headers", debugHeaders)

	// Execute HTTP request
	var doErr error
	var resp *http.Response
	fanOutInputFault := false
	fannedOut := false
	attemptedCreds[cred.Name] = true
	p.stampFirstUpstreamSend(logCtx)
	// The attempt's number is what its outcome is reported for: the
	// transport writes the round trip to that number, and the 429's kind
	// lands on it by the same number (see reportHealth).
	// A new upstream attempt: an earlier attempt's refusal or guardrail block
	// must not leak into the row of the attempt this request ends on.
	logCtx.stops().Reset()
	attemptNumber := httputil.AttemptsFrom(proxyReq.Context()).Begin(cred.Name)
	// useFastHeaderClient: true only when this attempt's body actually carries
	// "stream": true to the provider — the client asked for it, or
	// force_stream_for_ttft injected it (forcedChatNonStream/forcedNativeNonStream/
	// forcedPassthroughNonStream), or the loop gate's force_stream did.
	// A provider that sees stream:true sends response headers almost
	// immediately regardless of how long the generation itself takes, which is
	// what makes a short ResponseHeaderTimeout safe here. Image/embeddings
	// endpoints never emit early headers regardless of what we send upstream
	// (there's no streaming API for them here), so they're excluded even if
	// something upstream of this call mistakenly set the streaming flags.
	useFastHeaderClient := (streaming || prepared.forcedChatNonStream || prepared.forcedNativeNonStream ||
		prepared.forcedPassthroughNonStream || loopGateForced != nil) &&
		!logCtx.IsImageGeneration && !isImageEdit && !isEmbeddings
	// sendClient/responseHeaderTimeoutEnabled: per-credential, not a single
	// fleet-wide choice -- see attemptClient and config.CredentialConfig.
	// ResponseHeaderTimeout's own doc comments for why (a 20-30x spread in
	// normal time-to-first-token between credentials is common here, so one
	// value is never safe for all of them at once).
	sendClient, responseHeaderTimeoutEnabled := p.attemptClient(cred, modelID, useFastHeaderClient)
	// A buffered (non-streaming) client sees nothing until its whole response
	// has been read, so the model's commit_deadline bounds this attempt end to
	// end: the absolute deadline is start+commit_deadline, measured from
	// request arrival so every earlier attempt counts against it. A streaming
	// client is bounded to its first token by attemptPeekBudget instead and
	// must NOT be cut after commit, so it gets no context deadline here.
	var commitCancel context.CancelFunc
	if !streaming && !isEmbeddings && !logCtx.IsRerank && !logCtx.IsImageGeneration && !isImageEdit {
		if deadline, ok := p.commitDeadlineInstant(start, cred, modelID); ok {
			ctx, cancel := context.WithDeadline(proxyReq.Context(), deadline)
			proxyReq = proxyReq.WithContext(ctx)
			commitCancel = cancel
		}
	}
	if fanOut := embeddingFanOutBodies(conv); len(fanOut) > 1 {
		// Vertex AI embedContent takes one content per call: one call per
		// input, each within cred's rate limits, answered as a single
		// merged response.
		fannedOut = true
		resp, fanOutInputFault, doErr = p.doEmbedContentFanOut(embedContentFanOut{ //nolint:bodyclose // resp.Body is closed by sendToCredential's caller (closeBody), once returned here via credentialSendOutcome
			template:   proxyReq,
			model:      realModelID,
			bodies:     fanOut,
			request:    body,
			credential: cred.Name,
			limitModel: modelID,
		}, embedFanOutReplies)
	} else {
		resp, doErr = sendClient.Do(proxyReq) //nolint:gosec,bodyclose // G704: same targetURL as the request built above, host isn't attacker-controlled; resp.Body is closed by sendToCredential's caller (closeBody), once returned here via credentialSendOutcome
	}
	if doErr != nil {
		if commitCancel != nil {
			commitCancel()
		}
		if isClientCanceledTransportError(r, doErr) {
			// The client is already gone -- trying another credential
			// would just fail the same way against a dead context, and
			// counting this attempt against cred's fail2ban/error-rate
			// accounting would blame the credential for the client's own
			// behavior. Stop retrying immediately; the final "no
			// response" block below handles the classification/logging.
			p.logger.DebugContext(r.Context(), "Upstream request aborted: client disconnected",
				"credential", cred.Name, "model", modelID, "error", upstreamErrorForLog(doErr, targetURL), "url", security.RedactURLForLog(targetURL))
			return credentialSendOutcome{}, false, true, false, "", doErr
		}
		if errors.Is(doErr, ErrResponseBodyTooLarge) {
			// A fanned-out embeddings reply over the size limit: fatal, as
			// on the single-call path below.
			p.metrics.RecordCredentialAttemptError(cred.Name)
			p.failResponseTooLarge(w, r, logCtx, cred, modelID, targetURL, doErr, start)
			return credentialSendOutcome{}, true, false, false, "", nil
		}
		if errors.Is(doErr, errEmbedFanOutRateLimited) {
			// cred's own RPM/TPM in this router ran out partway through a
			// fanned-out embeddings request. Nothing failed upstream, so no
			// fail2ban or attempt-error accounting: the next credential gets
			// the inputs still missing.
			p.logger.InfoContext(r.Context(), "Embeddings fan-out reached the credential rate limit, continuing on the next credential",
				"credential", cred.Name, "model", modelID, "detail", doErr,
				"attempt", attempt+1, "max_attempts", p.maxProviderRetries+1,
				"request_id", logCtx.RequestID)
			return credentialSendOutcome{}, false, false, true, RetryReasonRateLimit, doErr
		}
		// Transport failure on one credential — retried with the next one;
		// the final failure is logged at ERROR after the retry loop.
		statusCode := http.StatusBadGateway
		retryAfterSeconds := 0
		reason := ""
		if isTimeoutError(doErr) {
			statusCode = http.StatusRequestTimeout
			p.logger.WarnContext(r.Context(), "Upstream request timeout, will retry",
				"credential", cred.Name, "model", modelID, "error", upstreamErrorForLog(doErr, targetURL), "url", security.RedactURLForLog(targetURL))
			// cred is never proxy-like here (those are diverted to
			// executeProxyRequest before this retry loop, see proxyRequest's
			// "Handle proxy/AIR credential types" branch above -- no separate
			// check needed). isAttemptTimeoutError, not the broader
			// isTimeoutError: excludes Go's HTTP/2 idle-ping teardown
			// ("http2: client connection lost"), which isTimeoutError also
			// classifies as a timeout for the 408/502 split but which means a
			// pooled connection went silent and got pinged out, not that this
			// credential is currently unresponsive.
			//
			// responseHeaderTimeoutEnabled (from attemptClient, above): opt-in
			// per credential. Without a budget actually in effect for THIS
			// credential, the transport fell back to request_timeout, so a
			// timeout then means "the provider needed longer than that" -- a
			// healthy-but-slow credential, which must not be banned.
			if responseHeaderTimeoutEnabled && isAttemptTimeoutError(doErr) {
				// Never got a response at all within ResponseHeaderTimeout on an
				// attempt we expected fast headers from (we sent stream:true) --
				// likely dead/unreachable right now.
				//
				// Same convention as recordBanSignal: when ban decisions are
				// external (account_events wired), this replica must not make
				// its own local ban call -- the health worker is the single
				// source of truth, and this replica picks the ban back up via
				// the normal Redis/banreader round trip like every other ban
				// reason already does. Only ban locally when that pipeline
				// isn't wired at all. reportHealth below always fires either
				// way, so the health worker learns about this outcome
				// regardless (its own error_code_rules decide whether/how
				// long to ban on it).
				// The duration is per model/credential: attempt_timeout_ban
				// lets an operator ban a slow model's credential longer (or
				// shorter) than the 30s default, and a negative value keeps it
				// in rotation entirely. With external ban decisions the same
				// value only travels as the retry-after hint; the health
				// worker's rules remain authoritative.
				banDuration := p.effectiveAttemptTimeoutBan(cred, modelID)
				if banDuration > 0 {
					// retry-after travels on the wire as whole seconds, so
					// round up once and use the same rounded value for the
					// local ban as well: the duration actually applied and
					// the hint the health worker sees must not disagree for
					// a fractional attempt_timeout_ban (2.5s -> 3s in both
					// places).
					banSeconds := int((banDuration + time.Second - 1) / time.Second)
					if !p.banDecisionsExternal {
						p.balancer.BanUntil(cred.Name, modelID, statusCode,
							time.Now().Add(time.Duration(banSeconds)*time.Second), "attempt_timeout")
					}
					retryAfterSeconds = banSeconds
				}
				// On opt-out (banDuration <= 0) the event is still sent with
				// the attempt_timeout marker: the health worker's rules stay
				// authoritative and may still ban on it. retryAfterSeconds
				// stays 0, which the event wire format encodes as an absent
				// field (omitempty) -- "no hint supplied", not "ban 0s".
				reason = attemptTimeoutReason
			}
		} else {
			p.logger.WarnContext(r.Context(), "Upstream request failed, will retry",
				"credential", cred.Name, "model", modelID, "error", upstreamErrorForLog(doErr, targetURL), "url", security.RedactURLForLog(targetURL))
		}
		p.recordBanSignal(cred, modelID, statusCode, nil)
		p.reportHealth(r.Context(), attemptNumber, cred, modelID, statusCode, retryAfterSeconds, nil, reason)
		// Per-attempt failure only — the client-facing RequestsTotal/RequestDuration
		// metrics are recorded exactly once at the final outcome below.
		p.metrics.RecordCredentialAttemptError(cred.Name)
		return credentialSendOutcome{}, false, false, true, RetryReasonNetErr, doErr
	}
	if commitCancel != nil {
		// The attempt answered inside its commit budget: cancel the deadline
		// once the body is closed, so an early finish does not leave the timer
		// armed for the rest of the window.
		resp.Body = &cancelOnCloseBody{ReadCloser: resp.Body, cancel: commitCancel}
	}

	// The caller reads the body after this function returns. Keep the upstream
	// context alive until that body is closed.
	resp.Body = &cancelOnCloseBody{ReadCloser: resp.Body, cancel: cancelUpstream}
	cancelOwned = false

	return credentialSendOutcome{
		resp:             resp,
		conv:             conv,
		provResponses:    provResponses,
		targetURL:        targetURL,
		requestBody:      requestBody,
		proxyReq:         proxyReq,
		loopGateForced:   loopGateForced,
		fanOutInputFault: fanOutInputFault,
		fannedOut:        fannedOut,
		attempt:          attemptNumber,
	}, false, false, false, "", nil
}

func (p *Proxy) proxyRequest(w http.ResponseWriter, r *http.Request) {
	start := utils.NowUTC()
	// Reuse the ID assigned by requestid.Middleware (also used as the OTel
	// trace_id, see internal/telemetry's IDGenerator) so request_id, trace_id,
	// and the X-Request-Id header returned to the client are all identical.
	// Falls back to minting one when the middleware didn't run (e.g. tests
	// calling this handler directly).
	requestID := requestid.FromContext(r.Context())
	if requestID == "" {
		requestID = requestid.New()
	}
	// Normally requestid.Middleware already set this header to the same value;
	// re-set it so the fallback-minted ID (middleware didn't run) still reaches
	// the client and stays consistent with what we log below.
	w.Header().Set(requestid.Header, requestID)
	if info := responseCompatRequestFromContext(r.Context()); info != nil {
		info.RequestID = requestID
	}
	// Minted fresh regardless of requestID's origin: when otel trusts an
	// inbound traceparent, requestID can be client-supplied and shared across
	// distinct requests (retry replay, or a malicious caller), which would
	// otherwise defeat AirEventID's job as the spend-log collision fallback.
	eventID := requestid.New()

	// Save and strip internal proxy markers before normal request handling. Their
	// value is trusted only after authentication proves this is a master-key AIR peer.
	proxyMarkerPresent := r.Header.Get(HeaderAIRProxyClient) == "1" ||
		r.Header.Get(HeaderLegacyAIRProxyClient) == "1"
	r.Header.Del(HeaderAIRProxyClient)
	r.Header.Del(HeaderLegacyAIRProxyClient)
	r = captureCredentialDenylist(r, proxyMarkerPresent)
	// The request's upstream attempts, for its trace and its spend event.
	r = r.WithContext(httputil.WithAttempts(r.Context()))

	// Create logging context that will be filled throughout request processing
	// and logged at the end via defer to ensure all requests are logged
	logCtx := &RequestLogContext{
		RequestID:      requestID,
		EventID:        eventID,
		StartTime:      start,
		Request:        r,
		Status:         "unknown",
		IsProxyRequest: false,
		stopSink:       stopinfo.New(),
	}
	if input, ok := r.Context().Value(moderationInputKey{}).(moderationInput); ok {
		if input.eventID != "" {
			logCtx.EventID = input.eventID
		}
		logCtx.moderationObservation = input.observation
		if logCtx.tracksModerationResponse() {
			moderationResponseCaptureFrom(r.Context()).track(logCtx)
		}
	}
	// Arms w, if it is the LiteLLM response-compatibility writer, to re-add
	// the router's own cost after that writer's transform has already run --
	// see wireCostInjectionForCompatWriter. Safe to call unconditionally and
	// this early: whether to actually act is re-checked lazily against
	// logCtx.OrganizationPolicy, which isn't resolved yet at this point.
	wireCostInjectionForCompatWriter(w, p, logCtx)

	// Ensure request is logged at the end regardless of which path is taken
	defer func() {
		if !logCtx.Logged && logCtx.Token != "" {
			// Log request only if we have a credential (successful auth path)
			// For auth/credential selection errors, log directly at the error point instead
			if logCtx.Credential != nil {
				if err := p.logSpendToLiteLLMDB(logCtx); err != nil {
					p.logger.WarnContext(r.Context(), "Failed to queue spend log",
						"error", err,
						"request_id", requestID,
					)
				}
			}
			logCtx.Logged = true
		}
		// Safety net: release any budget reservation that never reached
		// logSpendToLiteLLMDB (e.g. an early failure before a credential was set).
		// The guard makes this a no-op when reconciliation already happened.
		p.reconcileBudgetAndRateLimits(logCtx, 0)
		if !logCtx.RequestCompleted && shouldClearSessionBindingOnFailure(r.Context(), logCtx) {
			p.clearSessionBinding(p.stickySessionKey(logCtx), logCtx.ModelID)
		}
		if logCtx.RequestCompleted && logCtx.CacheEligibilitySource == "prompt_hash" {
			var cachedTokens, cacheWriteTokens int
			usageReported := logCtx.UsageSource == "provider"
			if usage := logCtx.TokenUsage; usage != nil {
				cachedTokens, cacheWriteTokens = usage.CachedInputTokens, usage.CacheCreationTokens
				// Buffered responses may leave UsageSource unset. A zero-value
				// usage can be synthesized for spend logging.
				usageReported = usageReported || (logCtx.UsageSource == "" && usage.Total() > 0)
			}
			p.metrics.RecordPromptHashRequest(logCtx.ModelID, cachedTokens, cacheWriteTokens, usageReported)
		}
		annotateRequestSpan(logCtx)
	}()

	prepared, ok := p.orchestrateRequest(w, r, logCtx)
	if !ok {
		return
	}
	r = prepared.request
	logCtx.Request = r
	body := prepared.body
	var proxyBody []byte
	modelID := prepared.modelID
	realModelID := prepared.realModelID
	streaming := prepared.streaming
	cred := prepared.cred
	logCtx.IsResponsesAPI = prepared.isResponsesAPI
	logCtx.RealModelID = realModelID

	// Build a callback that saves the completed Responses API response if store=true.
	// Captured by streaming handlers and called when the stream completes.
	// The callback enriches the response with request-echoed fields (store, previous_response_id,
	// metadata) before persisting so GET /responses/{id} returns the canonical record.
	var saveResponseFn func(*responses.Response)
	if prepared.responsesMetadata != nil && prepared.responsesMetadata.Store && p.responseStore != nil {
		apiKeyHash := litellmdb.HashToken(logCtx.Token)
		meta := prepared.responsesMetadata
		saveResponseFn = func(resp *responses.Response) {
			if resp == nil {
				return
			}
			resp.Model = clientVisibleResponseModel(logCtx, resp.Model)
			applyResponsesMetadata(resp, meta)
			if err := p.responseStore.SaveResponse(
				context.Background(), apiKeyHash, resp, meta.Metadata, meta.TTL, meta.AccumulatedInput, cred.Name,
			); err != nil {
				p.logger.WarnContext(r.Context(), "Failed to save response to store", "id", resp.ID, "error", err)
			} else {
				p.logger.DebugContext(r.Context(), "Saved response to store", "id", resp.ID)
			}
		}
	}

	// Annotate the server span (created by otelhttp in main) with routing details.
	// No-op when OTEL tracing is disabled.
	if span := trace.SpanFromContext(r.Context()); span.IsRecording() {
		span.SetAttributes(
			attribute.String("gen_ai.request.model", modelID),
			attribute.String("aar.real_model", realModelID),
			attribute.String("aar.credential", cred.Name),
			attribute.String("aar.provider", string(cred.Type)),
			attribute.Bool("aar.streaming", streaming),
			attribute.String("aar.request_id", requestID),
		)
	}

	// Log request details at DEBUG level
	p.logger.DebugContext(r.Context(), "Processing request",
		"credential", cred.Name,
		"method", r.Method,
		"path", r.URL.Path,
		"model", modelID,
		"type", cred.Type,
	)

	// Track image generation requests before both proxy and direct provider paths
	isImageGeneration := strings.Contains(r.URL.Path, "/images/generations")
	isImageEdit := strings.Contains(r.URL.Path, "/images/edits")
	logCtx.IsImageGeneration = isImageGeneration || isImageEdit
	if logCtx.IsImageGeneration {
		logCtx.ImageCount, logCtx.imageBillingRequest = imageRequestFromBody(body, r.Header.Get("Content-Type"), isImageEdit)
	}
	if webSearchRequested, webSearchContextSize := webSearchRequestUsage(logCtx, body, r.Header.Get("Content-Type")); webSearchRequested {
		logCtx.WebSearchRequested = true
		logCtx.WebSearchContextSize = webSearchContextSize
	}
	logCtx.HideWebSearchResults = webSearchResultsHiddenFromClient(logCtx, r.URL.Path, body)

	if !p.applyCredentialCompatibilityRouting(w, r, prepared, logCtx, start) {
		return
	}
	body = prepared.body
	proxyBody = prepared.proxyBody
	realModelID = prepared.realModelID
	cred = prepared.cred
	// A retry can resolve the same public name to a different provider model.
	// Keep the first slot acquired until the whole request has finished. The
	// slot was also checked before credential selection in orchestrateRequest,
	// so a busy refusal has not consumed the credential's rate-limit slot yet;
	// applyCredentialCompatibilityRouting may have switched the credential
	// since, hence the re-check here.
	imageSlot := prepared.imageSlot
	if imageSlot == nil {
		imageSlot = &imageGenerationSlot{limit: &p.imageGenerationLimit}
	}
	defer imageSlot.release()
	if imageSlot.held && !vertex.LimitsConcurrentImageGenerations(realModelID) {
		imageSlot.release()
	}
	if !imageSlot.acquire(realModelID) {
		writeImageSlotBusy(w, logCtx)
		return
	}
	if !p.enforceBudgetAndRateLimits(w, r, logCtx, modelID, realModelID, body) {
		return
	}
	logCtx.mark(markAdmitted)

	// Retries cross between the proxy/AIR and the direct path: any credential
	// serving the model may take the next attempt, whatever its type. A switch
	// jumps back to dispatch and continues the shared attempt count there.
	triedCreds := GetTried(r.Context())
	attemptedCreds := make(map[string]bool)
	retryStart := 0
	// Keep the last HTTP error across a switch between proxy and direct paths.
	// A later transport failure must not replace a real upstream response with 502.
	var priorRetryResp *ProxyResponse
	var priorRetryCred *config.CredentialConfig
	var priorRetryRealModelID string
	var priorRetryPriceModelID string
	var priorRetryPrice *models.ModelPrice
	var priorRetryPriceWindow string
	var priorRetryPriceSource priceSourceInfo
	rememberRetryResponse := func(resp *ProxyResponse) {
		// 401/402/403 describe the upstream credential, not the client's key.
		// Request-scoped 400/404 already have dedicated classification below.
		if resp == nil || (resp.StatusCode != http.StatusTooManyRequests && resp.StatusCode < http.StatusInternalServerError) {
			return
		}
		priorRetryResp = resp
		priorRetryCred = cred
		priorRetryRealModelID = realModelID
		priorRetryPriceModelID = logCtx.PriceModelID
		priorRetryPrice = logCtx.ModelPrice
		priorRetryPriceWindow = logCtx.PriceWindow
		priorRetryPriceSource = priceSourceFromLogCtx(logCtx)
	}
	restoreRetryResponse := func() {
		cred = priorRetryCred
		logCtx.Credential = cred
		realModelID = priorRetryRealModelID
		logCtx.RealModelID = realModelID
		logCtx.ActualCredentialName = priorRetryResp.ActualCredentialName
		// setBillingPrice keeps PriceWindow in lockstep with the restored
		// price - a later retry attempt that overwrote PriceWindow before
		// this response was chosen as the better one to keep must not leave
		// that newer window attached to the older, now-restored price.
		logCtx.setBillingPrice(priorRetryPriceModelID, priorRetryPrice, priorRetryPriceWindow)
		applyPriceSourceToLogCtx(logCtx, priorRetryPriceSource)
	}
	useRetryCredential := func(next *config.CredentialConfig, nextReq credentialPreparedRequest) bool {
		if !imageSlot.acquire(nextReq.realModelID) {
			// The busy refusal never reached the provider: return the rate-limit
			// slot the balancer committed for this candidate.
			p.rateLimiter.ReleaseLease(nextReq.rpmLease)
			writeImageSlotBusy(w, logCtx)
			return false
		}
		cred = next
		triedCreds[cred.Name] = true
		logCtx.Credential = cred
		// Set by a failed peer router; spend logs and X-Credential-Name must not keep it.
		logCtx.ActualCredentialName = ""
		body = nextReq.body
		proxyBody = nextReq.proxyBody
		realModelID = nextReq.realModelID
		r.URL.Path = nextReq.path
		prepared.useCredential(next, nextReq)
		logCtx.RealModelID = realModelID
		// Applied only now that this candidate is actually being used - see
		// credentialPreparedRequest's doc comment on why nextCrossTypeRetryCredential/
		// nextRetryCredential carry the price here instead of writing it as
		// soon as the candidate is selected.
		logCtx.setBillingPrice(nextReq.billingPriceModelID, nextReq.billingPrice, nextReq.billingPriceWindow)
		applyPriceSourceToLogCtx(logCtx, nextReq.billingPriceSource)
		return true
	}

dispatch:
	// Handle proxy/AIR credential types with retry + fallback.
	if cred.IsProxyLike() {
		logCtx.Credential = cred
		var proxyResp *ProxyResponse
		// respCred is the credential that actually produced proxyResp. It can
		// lag behind `cred`: e.g. attempt A returns a retryable error (proxyResp
		// set, cred==A), attempt B (cred reassigned to B) then fails with a
		// transport error — proxyResp is left untouched from A while `cred` has
		// already moved to B. Restored onto `cred`/logCtx.Credential below,
		// right before proxyResp is used, so metrics/headers/logging attribute
		// the response to the credential that actually produced it.
		var respCred *config.CredentialConfig
		var lastProxyErr error
		var shouldRetry bool
		var retryReason RetryReason
		// lastBudgetDecline is non-nil only right after budgetCoversRetry refused
		// a candidate and the pool was not yet known to be exhausted. If the very
		// next nextCrossTypeRetryCredential call then reports no candidate left
		// at all, the cascade ran out *because of* that decline, not some other
		// reason - the audit's second acceptance scenario (every remaining route
		// budget-insufficient) answers 402, not the generic cascade-exhausted
		// fallback below.
		var lastBudgetDecline *budgetRetryDecline

		for attempt := retryStart; attempt <= p.maxProviderRetries; attempt++ {
			if attempt > retryStart {
				// The commit_deadline bounds the whole cascade, including this
				// proxy-like leg: once what is left cannot fit another attempt
				// (respecting attempt_reserve, exactly like the main loop), stop
				// rather than start a doomed one. A proxy-like attempt cannot be
				// capped mid-flight (it may itself stream), so the only safe
				// enforcement here is to decline to start another.
				lastAttempt := attempt >= p.maxProviderRetries
				if exhausted, active := p.commitCascadeExhausted(start, cred, modelID, lastAttempt); active && exhausted {
					shouldRetry = false
					budget := p.effectiveCommitDeadline(cred, modelID)
					lastProxyErr = fmt.Errorf("commit_deadline %s exhausted before another proxy attempt: %w",
						budget, context.DeadlineExceeded)
					p.metrics.RecordLatencyDeadlineMiss(cred.Name, modelID, "commit")
					p.logger.WarnContext(r.Context(), "Commit deadline exhausted before another proxy attempt, stopping cascade",
						"credential", cred.Name, "model", modelID,
						"commit_deadline", budget,
						"attempt", attempt+1, "request_id", logCtx.RequestID)
					break
				}
				nextCred, nextReq, ok, rateLimited, prepFault := p.nextCrossTypeRetryCredential(r, prepared, logCtx, cred, triedCreds, attemptedCreds, attempt, true)
				if prepFault != nil {
					// The request itself is at fault: no other credential can
					// accept it either, so the client gets the classified error
					// instead of the transport failure that triggered the retry.
					writeClientRequestFault(w, logCtx, prepFault)
					return
				}
				if !p.strictBudgetRetryDecline {
					// A Qodo-flagged Confirmed finding: skipping a budget-rejected
					// candidate by `continue`-ing the outer attempt loop consumed
					// one of the limited attempt slots per skip, so a string of
					// budget-rejected candidates could exhaust maxProviderRetries
					// before ever reaching an affordable one deeper in the pool,
					// even though the pool itself was not exhausted. Candidate
					// selection now loops here, within this same retry
					// opportunity, until it finds an affordable candidate or the
					// pool itself runs out - neither consumes an attempt slot.
					for ok {
						budgetOK, decline := p.budgetCoversRetry(r, logCtx, nextCred, modelID, nextReq.realModelID, nextReq.body, nextReq.billingPrice)
						if budgetOK {
							lastBudgetDecline = nil
							break
						}
						// The balancer's own selection (inside
						// nextCrossTypeRetryCredential, just above) already
						// consumed nextCred's RPM/TPM slot atomically as part of
						// returning it as a candidate - before this budget check
						// ever ran. Rejecting it here without releasing that slot
						// would waste real capacity on a candidate that never
						// actually received a request: a third-party review
						// reproduced this against live Valkey (a route with
						// RPM=1 was reported exhausted after zero provider calls).
						p.rateLimiter.ReleaseLease(nextReq.rpmLease)
						// triedCreds only, not attemptedCreds: this candidate was
						// never actually dispatched to (rejected before the
						// request left), and attemptedCreds is the balancer's
						// history of real attempts - hasTriedPriorityCredential
						// reads it to decide whether this chain has already
						// cascaded through a real priority tier. Marking a
						// budget-skipped priority-tier candidate as attempted
						// made the balancer narrow straight to the unprioritized
						// pool on the next lookup, skipping other untried
						// priority-tier candidates entirely - a confirmed bug a
						// colleague's review caught with a live repro.
						triedCreds[nextCred.Name] = true
						lastBudgetDecline = &decline
						nextCred, nextReq, ok, rateLimited, prepFault = p.nextCrossTypeRetryCredential(r, prepared, logCtx, cred, triedCreds, attemptedCreds, attempt, true)
						if prepFault != nil {
							writeClientRequestFault(w, logCtx, prepFault)
							return
						}
					}
				}
				if !ok {
					// A Qodo-flagged Medium finding: a prior budget decline must
					// not mask a genuine rate-limit exhaustion (the pool's
					// remaining candidates are RPM/TPM-saturated, not
					// unaffordable) with the wrong status - only decline for
					// budget when that is actually why nothing is left.
					if !p.strictBudgetRetryDecline && !rateLimited && lastBudgetDecline != nil {
						p.declineRetryForBudget(w, r, logCtx, *lastBudgetDecline)
						return
					}
					break
				}
				if !useRetryCredential(nextCred, nextReq) {
					return
				}
				if p.strictBudgetRetryDecline {
					if !p.adjustReservationForRetry(w, r, logCtx, nextCred, modelID, nextReq.realModelID, nextReq.body) {
						return
					}
				}
				httputil.AttemptsFrom(r.Context()).Next(httputil.AttemptRetry, string(retryReason))
				p.logger.WarnContext(r.Context(), "Retrying with next credential",
					"credential", cred.Name, "model", modelID,
					"attempt", attempt+1, "max_attempts", p.maxProviderRetries+1,
					"retry_reason", retryReason)
				time.Sleep(time.Duration(rand.IntN(50)) * time.Millisecond)
				if !cred.IsProxyLike() {
					retryStart = attempt
					goto dispatch
				}
			}

			shouldRetry = false
			attemptedCreds[cred.Name] = true

			resp, fwdErr := p.forwardToProxy(w, r, modelID, cred, proxyBody, start, logCtx)
			lastProxyErr = fwdErr
			if fwdErr != nil {
				if isClientCanceledTransportError(r, fwdErr) {
					// No point trying another same-type credential against
					// an already-dead client context; fall straight to the
					// "no upstream response" block below.
					shouldRetry = false
					break
				}
				shouldRetry = true
				retryReason = RetryReasonNetErr
				continue
			}
			proxyResp = resp
			respCred = cred
			if proxyResp.ActualCredentialName != "" {
				logCtx.ActualCredentialName = proxyResp.ActualCredentialName
			}

			if p.retryProxyAfterForeignReasoning(r, cred, proxyResp, triedCreds) {
				shouldRetry, retryReason = true, RetryReasonForeignReasoning
				delete(attemptedCreds, cred.Name)
			} else if proxyResp.IsStreaming {
				break
			} else if !cred.IsFallback {
				shouldRetry, retryReason = p.shouldRetry(cred, proxyResp.StatusCode, proxyResp.Body)
			}

			if !shouldRetry {
				break
			}
			rememberRetryResponse(proxyResp)

			// Mid-retry failure — the request will be retried with another credential.
			// The final failure (if all attempts fail) is logged at ERROR when the
			// response is written to the client.
			retryLogArgs := []any{
				"error_code", proxyResp.StatusCode, "credential", cred.Name,
				"reason", retryReason, "model", modelID,
				"attempt", attempt + 1, "max_attempts", p.maxProviderRetries + 1,
			}
			retryLogArgs = appendResponseBodyForLogs(retryLogArgs, cred, string(proxyResp.Body))
			p.logger.WarnContext(r.Context(), "Proxy credential returned retryable error, will retry", retryLogArgs...)
		}

		// After retry loop: try fallback proxy as last resort
		if shouldRetry {
			fallbackStatus := 0
			if proxyResp != nil {
				// Prefer the last HTTP status code we actually received.
				fallbackStatus = proxyResp.StatusCode
			} else if priorRetryResp != nil {
				fallbackStatus = priorRetryResp.StatusCode
			} else if lastProxyErr != nil {
				fallbackStatus = http.StatusBadGateway
				if isTimeoutError(lastProxyErr) {
					fallbackStatus = http.StatusRequestTimeout
				}
			}

			p.logger.InfoContext(r.Context(), "All retry credentials exhausted, attempting fallback proxy",
				"credential", cred.Name, "model", modelID,
				"last_status", fallbackStatus, "reason", retryReason)
			success, fallbackReason := p.TryFallbackProxy(w, r, modelID, cred.Name, cred, fallbackStatus, retryReason, proxyBody, start, logCtx)
			if success {
				return
			}
			p.logger.DebugContext(r.Context(), "Fallback retry failed, using original response",
				"credential", cred.Name, "fallback_reason", fallbackReason)
			if proxyResp != nil {
				visibility := scope.PublicContext()
				if logCtx != nil {
					visibility = logCtx.Scope
				}
				p.ensureRetryAfterOn429(w, proxyResp.StatusCode, proxyResp.Headers, modelID, visibility)
			}
		}

		// Handle transport error (no successful response at all).
		// If we have a saved proxyResp (e.g. a 429 from an earlier attempt that was
		// followed by a network error on the retry), fall through to writeProxyResponse
		// so the real HTTP status is returned to the client instead of 502.
		if proxyResp == nil && priorRetryResp != nil && !isClientCanceledTransportError(r, lastProxyErr) {
			proxyResp = priorRetryResp
			respCred = priorRetryCred
			restoreRetryResponse()
		}
		if lastProxyErr != nil && proxyResp == nil {
			statusCode := http.StatusBadGateway
			statusMessage := "Bad Gateway"
			errorMsg := fmt.Sprintf("Proxy forward error: %v", lastProxyErr)
			errorOrigin := ErrorOriginProxyForwardError
			clientCanceled := isClientCanceledTransportError(r, lastProxyErr)
			switch {
			case clientCanceled:
				statusCode = StatusClientClosedRequest
				statusMessage = "Client Closed Request"
				errorMsg = "Client disconnected before a response was received"
				errorOrigin = ErrorOriginClientCanceled
			case isTimeoutError(lastProxyErr):
				statusCode = http.StatusRequestTimeout
				statusMessage = "Request Timeout"
				errorMsg = "Request timeout"
				errorOrigin = ""
			case errors.Is(lastProxyErr, ErrResponseBodyTooLarge):
				statusMessage = "Bad Gateway: upstream response too large"
				errorMsg = "Response body too large"
				errorOrigin = ErrorOriginResponseTooLarge
			}
			if clientCanceled {
				p.logger.DebugContext(r.Context(), "Proxy request aborted: client disconnected",
					"error_code", statusCode, "credential", cred.Name, "model", modelID,
					"error", lastProxyErr,
					"url", cred.BaseURL,
					"request_id", logCtx.RequestID)
			} else {
				p.logUpstreamError(r.Context(), "Proxy request failed: no upstream response", statusCode, cred, modelID, nil,
					"error", lastProxyErr,
					"url", cred.BaseURL,
					"request_id", logCtx.RequestID)
			}
			logCtx.Status = "failure"
			logCtx.HTTPStatus = statusCode
			logCtx.ErrorMsg = errorMsg
			logCtx.ErrorOrigin = errorOrigin
			logCtx.TargetURL = cred.BaseURL
			// Client-facing outcome decided (all attempts exhausted, no response at
			// all) — record exactly once here with genuine end-to-end duration.
			p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, statusCode, time.Since(start))
			switch statusCode {
			case http.StatusRequestTimeout:
				WriteErrorTimeout(w, statusMessage)
			case StatusClientClosedRequest:
				WriteErrorClientClosed(w, statusMessage)
			default:
				WriteErrorBadGateway(w, statusMessage)
			}
			return
		}

		// proxyResp may have been left over from an earlier attempt whose
		// credential no longer matches `cred` (see respCred's doc comment
		// above) — realign before attributing anything to a credential.
		if respCred != nil && respCred != cred {
			cred = respCred
			logCtx.Credential = cred
		}
		// Retries reset it; the peer that produced this response named its own credential.
		logCtx.ActualCredentialName = proxyResp.ActualCredentialName

		if !proxyResp.IsStreaming {
			if mappedStatus, ok := statusCodeFromProviderBodyError(proxyResp.StatusCode, proxyResp.Body); ok {
				proxyResp.StatusCode = mappedStatus
			}
		}

		// Client-facing outcome metric (RecordRequest) is recorded further down,
		// after the response has actually been written — see the "Log proxy
		// response" block below. For streaming, the body/SSE-detected error
		// remap (statusCodeFromProviderBodyError, above) only happens for
		// non-streaming; a streaming request's real client-visible status isn't
		// known until the stream write below has resolved it, so recording here
		// with proxyResp.StatusCode would record the pre-remap status instead of
		// what the client actually received.

		logCtx.noteRelayedRefusal(cred, proxyResp)
		refusedWithError := logCtx.answerRefusalWithError(w)
		if refusedWithError {
			saveResponseFn = nil // the client never learns this response's id
		}

		// Write response (streaming or non-streaming)
		tokenUsageOptions := tokenUsageExtractionOptionsForResponse(modelID, realModelID, cred, proxyResp.Headers)
		// Populated in the non-streaming branch below via extractOpenAITokensAndUsage
		// (plan item G — one shared decode of proxyResp.Body instead of the
		// rate-limiter's extractTokensFromResponse and the spend-logging
		// converter.ExtractTokenUsageWithOptions each re-decoding it independently)
		// and consumed further down in the shared !proxyResp.IsStreaming logging block.
		var nonStreamingTokenUsage *converter.TokenUsage
		if proxyResp.IsStreaming {
			prepared.releaseBodies()
			logCtx.bodyScan = nil
			p.logger.DebugContext(r.Context(), "Response is streaming (no retry for streaming)",
				"credential", cred.Name, "status", proxyResp.StatusCode)
			streamCompleted := false

			// A non-2xx response from a proxy-like credential is not a stream to
			// relay -- every format-specific branch below (convertedMessages,
			// passthroughResponses, convertedResp, and the generic writer they
			// fall through to) is written for a 2xx body, and none of them masks
			// an error: a production incident showed exactly this (a credential's
			// raw 400 body -- its own nonstandard error shape -- reaching the
			// client byte-for-byte because nothing here ever classified it, the
			// same gap handlePassthroughResponsesStreaming had for the
			// Codex-passthrough branch specifically, fixed separately). Read the
			// body and classify it the same way the non-streaming path
			// (statusCodeFromProviderBodyError + writeProxyResponse, above) does,
			// instead of falling into any of the branches below.
			if proxyResp.StatusCode >= http.StatusBadRequest {
				body, readErr := p.readLimitedResponseBody(proxyResp.StreamBody)
				_ = proxyResp.StreamBody.Close()
				if readErr != nil {
					body = nil
				}
				masked := maskedUpstreamErrorBody(proxyResp.StatusCode, logCtx.RequestID, body)
				p.logUpstreamErrorWithRetryAfter(r.Context(), "Proxy request completed with error status (streaming)", proxyResp.StatusCode, cred, modelID, body,
					httputil.RetryAfterSeconds(proxyResp.Headers.Get("Retry-After")),
					"url", security.RedactURLForLog(cred.BaseURL),
					"request_id", logCtx.RequestID)
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Content-Length", fmt.Sprintf("%d", len(masked)))
				dropRepresentationIntegrityHeaders(w.Header())
				p.rememberImagePolicyRefusal(logCtx, proxyResp.StatusCode, body)
				w.WriteHeader(proxyResp.StatusCode)
				_, _ = w.Write(masked)
				logCtx.Status = "failure"
				logCtx.HTTPStatus = proxyResp.StatusCode
				logCtx.ErrorMsg = classifiedErrorMessage(proxyResp.StatusCode, body)
				logCtx.noteErrorCode(proxyResp.StatusCode, body)
				logCtx.ErrorBodyRaw = extractErrorBodyRaw(body)
				logCtx.ClientResponseBody = extractErrorBodyRaw(masked)
				logCtx.TargetURL = cred.BaseURL
				p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, proxyResp.StatusCode, time.Since(start))
				return
			}

			if prepared.convertedMessages && proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
				defer func() {
					if closeErr := proxyResp.StreamBody.Close(); closeErr != nil {
						p.logger.WarnContext(r.Context(), "Failed to close proxy streaming response body", "error", closeErr)
					}
				}()
				p.copyResponseHeaders(w, proxyResp.Headers, cred, true)
				setSuccessfulSSEHeaders(w.Header(), proxyResp.StatusCode)
				if logCtx.IsProxyRequest && logCtx.ActualCredentialName != "" {
					w.Header().Set("X-Credential-Name", logCtx.ActualCredentialName)
				}
				p.setPromptTokensEstimate(logCtx, body, realModelID)
				fakeResp := &http.Response{
					StatusCode: proxyResp.StatusCode,
					Header:     proxyResp.Headers,
					Body:       proxyResp.StreamBody,
				}
				if err := p.handleMessagesAPIStreaming(w, fakeResp, cred, realModelID, logCtx, prepared.messagesMetadata, prepared.passthroughMessages); err != nil {
					p.logStreamHandlerError(r.Context(), "Failed to handle proxy Messages API streaming", err,
						"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
				} else {
					streamCompleted = true
				}
			} else if prepared.convertedResp {
				// Proxy streaming + Responses API: need to convert Chat Completions SSE
				// to Responses API SSE. Wrap StreamBody in http.Response for handleResponsesAPIStreaming.
				defer func() {
					if closeErr := proxyResp.StreamBody.Close(); closeErr != nil {
						p.logger.WarnContext(r.Context(), "Failed to close proxy streaming response body", "error", closeErr)
					}
				}()
				p.copyResponseHeaders(w, proxyResp.Headers, cred, false)
				p.setCredentialResponseHeader(w, logCtx, logCtx.ActualCredentialName)
				if proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
					p.markAudioUsageExcludesCachedForClient(w, logCtx)
				}
				p.setPromptTokensEstimate(logCtx, body, realModelID)
				fakeResp := &http.Response{
					StatusCode: proxyResp.StatusCode,
					Header:     proxyResp.Headers,
					Body:       proxyResp.StreamBody,
				}
				err := p.handleResponsesAPIStreaming(w, fakeResp, cred, realModelID, logCtx, saveResponseFn, prepared.responsesMetadata)
				if err != nil {
					p.logStreamHandlerError(r.Context(), "Failed to handle proxy Responses API streaming", err,
						"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
				} else if proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
					streamCompleted = true
				}
			} else if prepared.passthroughResponses {
				// Codex passthrough: provider returns native Responses API SSE — stream as-is.
				defer func() {
					if closeErr := proxyResp.StreamBody.Close(); closeErr != nil {
						p.logger.WarnContext(r.Context(), "Failed to close proxy streaming response body", "error", closeErr)
					}
				}()
				p.copyResponseHeaders(w, proxyResp.Headers, cred, false)
				p.setCredentialResponseHeader(w, logCtx, logCtx.ActualCredentialName)
				if proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
					p.markAudioUsageContractForClient(w, logCtx, tokenUsageOptions.AudioInputIncludesCachedAudio)
				}
				p.setPromptTokensEstimate(logCtx, body, realModelID)
				fakeResp := &http.Response{
					StatusCode: proxyResp.StatusCode,
					Header:     proxyResp.Headers,
					Body:       proxyResp.StreamBody,
				}
				if err := p.handlePassthroughResponsesStreaming(w, fakeResp, cred.Name, realModelID, logCtx, saveResponseFn, tokenUsageOptions); err != nil {
					p.logStreamHandlerError(r.Context(), "Failed to handle proxy passthrough Responses API streaming", err,
						"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
				} else if proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
					streamCompleted = true
				}
			} else {
				p.setCredentialResponseHeader(w, logCtx, logCtx.ActualCredentialName)
				tokenizerModelID := realModelID
				if tokenizerModelID == "" {
					tokenizerModelID = modelID
				}
				p.setPromptTokensEstimate(logCtx, proxyBody, tokenizerModelID)
				streamUsage, err := p.writeProxyStreamingResponseWithTokens(
					w, proxyResp, r, cred, modelID, tokenizerModelID, logCtx, tokenUsageOptions,
				)
				if err != nil {
					p.logStreamHandlerError(r.Context(), "Failed to write streaming proxy response", err,
						"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
				} else if proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
					streamCompleted = true
				}
				if streamUsage != nil {
					logCtx.TokenUsage = streamUsage
					if proxyResp.StatusCode < 400 {
						p.metrics.RecordTokenUsage(cred.Name, modelID,
							streamUsage.PromptTokens, streamUsage.CompletionTokens,
							streamUsage.ReasoningTokens, streamUsage.CachedInputTokens)
						totalTokens := streamUsage.Total()
						if totalTokens > 0 {
							p.rateLimiter.ConsumeTokens(cred.Name, totalTokens)
							if modelID != "" {
								p.rateLimiter.ConsumeModelTokens(cred.Name, modelID, totalTokens)
							}
						}
						p.logger.DebugContext(r.Context(), "Proxy streaming token usage recorded",
							"credential", cred.Name, "model", modelID,
							"prompt_tokens", streamUsage.PromptTokens,
							"completion_tokens", streamUsage.CompletionTokens)
					}
				}
			}
			if streamCompleted {
				logCtx.RequestCompleted = true
				p.bindSessionAfterSuccess(logCtx, modelID, cred.Name)
			}
		} else {
			var providerCost float64
			// Save passthrough Responses API response or convert Chat Completions response if needed
			if prepared.convertedMessages && proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
				messagesBody, convErr := anthropicconv.ChatToMessages(proxyResp.Body, prepared.messagesMetadata,
					tokenUsageOptions.CacheWriteTTLHeader5mTokens, tokenUsageOptions.CacheWriteTTLHeader1hTokens)
				if convErr != nil {
					p.logger.ErrorContext(r.Context(), "Failed to convert proxy response to Messages API format",
						"credential", cred.Name, "model", modelID, "error", convErr,
						"request_id", logCtx.RequestID)
				} else {
					proxyResp.Body = messagesBody
				}
			} else if prepared.passthroughResponses && proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
				// Codex passthrough: body is already in Responses API format — just enrich and save.
				// The enrichment re-encodes the body without the provider's own
				// cost, so it is read first, for provider_reported_cost.
				if bytes.Contains(proxyResp.Body, []byte("cost")) {
					if raw := converter.ExtractTokenUsageWithOptions(proxyResp.Body, tokenUsageOptions); raw != nil {
						providerCost = raw.ProviderCostUSD
					}
				}
				proxyResp.Body = enrichBufferedResponsesBody(proxyResp.Body, prepared.responsesMetadata, applyResponsesMetadata, saveResponseFn)
			} else if prepared.convertedResp && proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
				responsesBody, convErr := responses.ChatToResponse(
					proxyResp.Body,
					responses.WithAudioInputIncludesCachedAudio(tokenUsageOptions.AudioInputIncludesCachedAudio),
				)
				if convErr != nil {
					p.logger.ErrorContext(r.Context(), "Failed to convert proxy response to Responses API format",
						"credential", cred.Name, "model", modelID, "error", convErr,
						"request_id", logCtx.RequestID)
				} else {
					// Enrich the response with request-echoed fields (store, previous_response_id,
					// metadata, text) for both the client payload and the store record.
					responsesBody = enrichBufferedResponsesBody(responsesBody, prepared.responsesMetadata, applyConvertedResponsesMetadata, saveResponseFn)
					proxyResp.Body = responsesBody
					tokenUsageOptions.AudioInputIncludesCachedAudio = false
				}
			}

			if proxyResp.StatusCode >= http.StatusOK && proxyResp.StatusCode < http.StatusMultipleChoices {
				if normalizedBody, changed := modelutils.NormalizeCompletionUsage(
					proxyResp.Body, modelID, logCtx.PublicModelID, logCtx.RealModelID,
				); changed {
					proxyResp.Body = normalizedBody
				}
			}

			// Read before the write, which prices the client's usage.cost from
			// this usage and the image facts below.
			tokens, usage := extractOpenAITokensAndUsage(proxyResp.Body, tokenUsageOptions)
			if usage != nil && providerCost > 0 {
				usage.ProviderCostUSD = providerCost
			}
			// Image responses are billed per image, not by token usage: record what
			// the response delivered for finalizeImageUsage.
			if logCtx.IsImageGeneration && proxyResp.StatusCode < 400 {
				logCtx.observeImageResponseBody(proxyResp.Body)
			}
			p.setCredentialResponseHeader(w, logCtx, logCtx.ActualCredentialName)
			// The provider's own body, before any masking: what ended the answer,
			// and the answer's length. A relayed (proxy-like) response has no
			// converter that would report either.
			if proxyResp.StatusCode >= http.StatusOK && proxyResp.StatusCode < http.StatusMultipleChoices {
				logCtx.stops().ObserveBody(proxyResp.Body)
				logCtx.outputChars = outputCharsFromBody(proxyResp.Body, endpointFromLogContext(logCtx))
			}
			if refusedWithError {
				proxyResp.StatusCode, proxyResp.Body = http.StatusBadRequest, []byte(refusalErrorBody)
			}
			p.writeProxyResponse(w, proxyResp, r, cred, modelID, logCtx, usage, tokenUsageOptions)
			tokens, usage = p.systemOneUsage(r.Context(), logCtx, cred.Name, proxyResp.StatusCode, proxyBody, realModelID, tokens, usage)
			tokens, usage = p.rerankUsage(r.Context(), logCtx, cred.Name, proxyResp.StatusCode, proxyBody, realModelID, tokens, usage)
			nonStreamingTokenUsage = usage
			if tokens > 0 {
				p.rateLimiter.ConsumeTokens(cred.Name, tokens)
				if modelID != "" {
					p.rateLimiter.ConsumeModelTokens(cred.Name, modelID, tokens)
				}
				p.logger.DebugContext(r.Context(), "Proxy token usage recorded",
					"credential", cred.Name, "model", modelID, "tokens", tokens)
			}
			if proxyResp.StatusCode >= 200 && proxyResp.StatusCode < 300 {
				logCtx.RequestCompleted = true
				p.bindSessionAfterSuccess(logCtx, modelID, cred.Name)
			}
		}

		// Log proxy response.
		// For streaming, the write path above may already have classified this
		// request as a terminal stream error or client abort (body-detected
		// provider error remapped mid-stream, or the client disconnecting) and
		// set logCtx.Status/HTTPStatus/ErrorMsg accordingly — via
		// markProxyProviderStreamError / markStreamFailure / finalizeStreamingLog,
		// all reached from the streaming handlers called above. proxyResp.StatusCode
		// itself is never mutated for streaming (only the non-streaming branch
		// remaps it), so blindly overwriting here would silently revert an
		// already-correct 429/500/499 back to the original upstream 200.
		streamTerminalErrorAlreadyLogged := proxyResp.IsStreaming &&
			(logCtx.StreamOutcome == "stream_error" || logCtx.StreamOutcome == "client_aborted")
		if !streamTerminalErrorAlreadyLogged {
			logCtx.Status = "success"
			if proxyResp.StatusCode >= 400 {
				logCtx.Status = "failure"
				// Final error returned to the client — single unified ERROR record.
				// For streaming responses the body was forwarded to the client and is
				// not available here (response_body is omitted).
				p.logUpstreamErrorWithRetryAfter(r.Context(), "Proxy request completed with error status", proxyResp.StatusCode, cred, modelID, proxyResp.Body,
					httputil.RetryAfterSeconds(proxyResp.Headers.Get("Retry-After")),
					"url", cred.BaseURL,
					"streaming", proxyResp.IsStreaming,
					"actual_credential", logCtx.ActualCredentialName,
					"request_id", logCtx.RequestID)
			}
			logCtx.HTTPStatus = proxyResp.StatusCode
		}
		logCtx.TargetURL = cred.BaseURL

		// Client-facing outcome decided (this response — success or the last
		// retryable error with no more attempts left — is what gets written to
		// the client; for streaming, logCtx.HTTPStatus reflects any body/SSE
		// remap applied during the write above) — record exactly once here
		// with genuine end-to-end duration, not once per retry attempt.
		p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, logCtx.HTTPStatus, time.Since(start))

		if !proxyResp.IsStreaming {
			// Reuses the decode already done above (extractOpenAITokensAndUsage)
			// instead of a second independent converter.ExtractTokenUsageWithOptions
			// Unmarshal of the same proxyResp.Body.
			logCtx.TokenUsage = nonStreamingTokenUsage
			if logCtx.TokenUsage != nil && proxyResp.StatusCode < 400 {
				p.metrics.RecordTokenUsage(cred.Name, modelID,
					logCtx.TokenUsage.PromptTokens, logCtx.TokenUsage.CompletionTokens,
					logCtx.TokenUsage.ReasoningTokens, logCtx.TokenUsage.CachedInputTokens)
			}
			if proxyResp.StatusCode >= 400 {
				logCtx.ErrorMsg = extractErrorMessage(proxyResp.Body)
				logCtx.noteErrorCode(proxyResp.StatusCode, proxyResp.Body)
				logCtx.ErrorBodyRaw = extractErrorBodyRaw(proxyResp.Body)
			}
		}
		return
	}

	// === Direct provider path with credential retry ===

	// Track embeddings requests (once, before retry loop)
	isEmbeddings := strings.Contains(r.URL.Path, "/embeddings")
	// commitDeadlineApplies: the commit_deadline bounds the client-visible time
	// to the commit point -- the first generated token for a stream, or the
	// complete buffered response for a plain stream:false request. It does not
	// apply to embeddings, rerank or image requests, whose latency is not a chat
	// TTFT and whose generation can legitimately take far longer.
	commitDeadlineApplies := !isEmbeddings && !logCtx.IsRerank && !logCtx.IsImageGeneration && !isImageEdit

	var (
		resp            *http.Response
		responseBody    []byte
		targetURL       string
		conv            *converter.ProviderConverter
		provResponses   responses.ProviderResponses // non-nil when prepared.nativeResponses
		closeBody       func()
		isStreamingResp bool
		shouldRetry     bool
		retryReason     RetryReason
		transportErr    error
		// commitDeadlineExceeded records that the model's commit_deadline ran
		// out before any credential produced a first token. The miss is
		// reported as the timeout it is (408), never as a fabricated empty
		// success.
		commitDeadlineExceeded bool
		// rateLimitExhausted: the credential cascade ran out because every
		// candidate was rate-limited (RPM/TPM saturated), not because there
		// was no candidate. It only matters when no response was obtained at
		// all: then the outcome is a 429 with a Retry-After (the model is
		// momentarily over its limit), not a 502 that blames the provider.
		rateLimitExhausted bool
		// providerRateLimited: an attempt got a 429 from the provider (the
		// upstream account is over its own rate limit), as opposed to the
		// router's own limiter refusing the candidate. It matters when the
		// later attempts fail on the transport and no response is left to
		// relay: the provider's 429 is the real reason the request could not
		// be served -- the model is momentarily over its limit and answers
		// normally once the window rolls over -- so the client gets a 429
		// with a Retry-After instead of a 502 that blames the provider for
		// being broken.
		providerRateLimitedCred *config.CredentialConfig
		// providerRequestRejected: an attempt got a 4xx from the provider
		// that describes the REQUEST rather than the credential -- a bad
		// prompt, a content-policy refusal, an unknown model. It matters for
		// the same reason providerRateLimited does: when a later attempt
		// fails on the transport there is no response left to relay, and the
		// provider's own 4xx is the truth about why the request could not be
		// served. Answering 502 there blames the provider for being broken
		// and tells the client to retry something that will fail identically
		// on every credential.
		//
		// The status AND the body are remembered: the body is what lets the
		// client-facing message be the classified one ("the prompt was blocked
		// by the provider's content policy") instead of a bare status text. It
		// is masked for the client like any other provider error.
		providerRequestRejected     int
		providerRequestRejectedBody []byte
		providerRequestRejectedCred *config.CredentialConfig
		// Replies of a fanned-out embeddings request kept across attempts, so
		// a retry only re-sends the inputs that did not get one.
		embedFanOutReplies embedContentFanOutReplies
		// fannedOut: this attempt sent an embeddings fan-out, which consumes
		// the tokens of its replies on the credentials that served them.
		fannedOut bool
		// attemptNumber is the number of the attempt the loop is on: the
		// attempt the response came on. Every report of that attempt is made
		// for it, and the 429's kind is put on it by this number.
		attemptNumber int
		// lastBudgetDecline is non-nil only right after budgetCoversRetry
		// refused a candidate and the pool was not yet known to be exhausted;
		// see its sibling declaration in the proxy-like dispatch branch above.
		lastBudgetDecline *budgetRetryDecline
	)
	// A failure that ends the request anywhere below still bills the replies
	// a fan-out kept (the final error response bills them itself before it
	// logs). Runs before the spend-logging defer above.
	defer func() {
		if !logCtx.Logged && logCtx.Status == "failure" {
			p.billKeptEmbedFanOutReplies(r.Context(), logCtx, &embedFanOutReplies)
		}
	}()

	for attempt := retryStart; attempt <= p.maxProviderRetries; attempt++ {
		if attempt > retryStart {
			// The commit_deadline bounds the whole cascade, not one attempt:
			// once what is left of it can no longer fit another attempt (less
			// than attempt_reserve), stop retrying and report the miss rather
			// than spending the last of the budget on a doomed attempt. On the
			// last allowed attempt there is no future attempt to protect, so
			// the reserve is not held back and a still-positive budget is used
			// (matching attemptPeekBudget's lastAttempt handling) -- the router
			// must not give up on a request it is itself willing to let run.
			if commitDeadlineApplies {
				if budget := p.effectiveCommitDeadline(cred, modelID); budget > 0 {
					remaining := budget - time.Since(start)
					lastAttempt := attempt >= p.maxProviderRetries
					reserve := time.Duration(0)
					if !lastAttempt {
						reserve = p.effectiveAttemptReserve(cred, modelID)
					}
					if commitStopAt(remaining, reserve, lastAttempt) {
						commitDeadlineExceeded = true
						shouldRetry = false
						if closeBody != nil {
							closeBody()
							closeBody = nil
						}
						transportErr = fmt.Errorf("commit_deadline %s exceeded before another attempt: %w",
							budget, context.DeadlineExceeded)
						p.metrics.RecordLatencyDeadlineMiss(cred.Name, modelID, "commit")
						p.logger.WarnContext(r.Context(), "Commit deadline exhausted before another attempt, stopping cascade",
							"credential", cred.Name, "model", modelID,
							"commit_deadline", budget,
							"remaining", remaining, "attempt_reserve", reserve,
							"attempt", attempt+1, "request_id", logCtx.RequestID)
						break
					}
				}
			}
			// Check for next credential BEFORE resetting resp/responseBody.
			// If no credential is available, break while preserving the last HTTP response
			// (e.g. a 429 from the provider) so the caller returns it instead of 502.
			// A fan-out's kept replies can't follow the request to a peer router.
			nextCred, nextReq, ok, retryRateLimited, prepFault := p.nextCrossTypeRetryCredential(r, prepared, logCtx, cred, triedCreds, attemptedCreds, attempt, len(embedFanOutReplies.byInput) == 0)
			if prepFault != nil {
				// The request itself is at fault: no other credential can
				// accept it either, so the client gets the classified error
				// instead of the transport failure that triggered the retry.
				writeClientRequestFault(w, logCtx, prepFault)
				return
			}
			if !p.strictBudgetRetryDecline {
				// A Qodo-flagged Confirmed finding: skipping a budget-rejected
				// candidate by `continue`-ing the outer attempt loop consumed
				// one of the limited attempt slots per skip, so a string of
				// budget-rejected candidates could exhaust maxProviderRetries
				// before ever reaching an affordable one deeper in the pool,
				// even though the pool itself was not exhausted. Candidate
				// selection now loops here, within this same retry
				// opportunity, until it finds an affordable candidate or the
				// pool itself runs out - neither consumes an attempt slot.
				for ok {
					budgetOK, decline := p.budgetCoversRetry(r, logCtx, nextCred, modelID, nextReq.realModelID, nextReq.body, nextReq.billingPrice)
					if budgetOK {
						lastBudgetDecline = nil
						break
					}
					// The balancer's own selection already consumed nextCred's
					// RPM/TPM slot atomically - see the sibling proxy-like
					// dispatch branch's identical comment above.
					p.rateLimiter.ReleaseLease(nextReq.rpmLease)
					// triedCreds only, not attemptedCreds - see the sibling
					// proxy-like dispatch branch's identical comment above.
					triedCreds[nextCred.Name] = true
					lastBudgetDecline = &decline
					nextCred, nextReq, ok, retryRateLimited, prepFault = p.nextCrossTypeRetryCredential(r, prepared, logCtx, cred, triedCreds, attemptedCreds, attempt, len(embedFanOutReplies.byInput) == 0)
					if prepFault != nil {
						writeClientRequestFault(w, logCtx, prepFault)
						return
					}
				}
			}
			if !ok {
				// The cascade ran out because every candidate was rate-limited
				// (RPM/TPM saturated), not because there is no candidate at all.
				// Remember it: with no response to relay, the outcome below would
				// otherwise be a generic 502 ("All provider attempts failed")
				// for what is really a 429 -- a rate-limited model, not a broken
				// one. The client gets a 429 with a Retry-After and backs off
				// instead of hammering the pool.
				if retryRateLimited {
					rateLimitExhausted = true
				}
				// A Qodo-flagged Medium finding: a prior budget decline must
				// not mask a genuine rate-limit exhaustion (the pool's
				// remaining candidates are RPM/TPM-saturated, not
				// unaffordable) with the wrong status - only decline for
				// budget when that is actually why nothing is left.
				if !p.strictBudgetRetryDecline && !retryRateLimited && lastBudgetDecline != nil {
					p.declineRetryForBudget(w, r, logCtx, *lastBudgetDecline)
					return
				}
				break
			}

			// Only reset after we know there is a credential to retry with.
			if closeBody != nil {
				closeBody()
				closeBody = nil
			}
			resp = nil
			responseBody = nil

			if !useRetryCredential(nextCred, nextReq) {
				return
			}
			if p.strictBudgetRetryDecline {
				if !p.adjustReservationForRetry(w, r, logCtx, nextCred, modelID, nextReq.realModelID, nextReq.body) {
					return
				}
			}
			httputil.AttemptsFrom(r.Context()).Next(httputil.AttemptRetry, string(retryReason))

			p.logger.InfoContext(r.Context(), "Retrying with next credential",
				"credential", cred.Name, "model", modelID,
				"attempt", attempt+1, "max_attempts", p.maxProviderRetries+1,
				"retry_reason", retryReason)

			time.Sleep(time.Duration(rand.IntN(50)) * time.Millisecond)
			if cred.IsProxyLike() {
				retryStart = attempt
				goto dispatch
			}
		}

		// Reset retry state for this attempt
		shouldRetry = false
		retryReason = ""
		transportErr = nil
		fannedOut = false

		// Build and send the actual upstream request for cred -- shared with
		// handleSimulatedNonStream's own retry (stream_simulated.go); see
		// sendToCredential's doc comment for the outcome contract.
		var sendOutcome credentialSendOutcome
		var sendDone, sendClientGone, sendShouldRetry bool
		var sendRetryReason RetryReason
		var sendTransportErr error
		sendOutcome, sendDone, sendClientGone, sendShouldRetry, sendRetryReason, sendTransportErr = p.sendToCredential(
			r, w, logCtx, cred, prepared, modelID, realModelID, body, streaming, isEmbeddings, isImageEdit,
			attempt, start, attemptedCreds, &embedFanOutReplies,
		)
		if sendDone {
			return
		}
		if sendClientGone {
			transportErr = sendTransportErr
			shouldRetry = false
			break
		}
		if sendShouldRetry {
			shouldRetry = true
			retryReason = sendRetryReason
			transportErr = sendTransportErr
			continue
		}
		resp = sendOutcome.resp
		conv = sendOutcome.conv
		provResponses = sendOutcome.provResponses
		targetURL = sendOutcome.targetURL
		requestBody := sendOutcome.requestBody
		proxyReq := sendOutcome.proxyReq
		fanOutInputFault := sendOutcome.fanOutInputFault
		fannedOut = sendOutcome.fannedOut
		loopGateForced := sendOutcome.loopGateForced
		// The attempt this outcome belongs to. Every report below is about
		// this attempt, and the 429's kind is put on it by this number.
		attemptNumber = sendOutcome.attempt
		if loopGateForced != nil {
			resp = p.collectLoopGateStream(r.Context(), logCtx, resp, loopGateForced)
		}

		// Setup close body with sync.Once to prevent double-close
		var closeOnce sync.Once
		closeBody = func() {
			closeOnce.Do(func() {
				if closeErr := resp.Body.Close(); closeErr != nil {
					p.logger.WarnContext(r.Context(), "Failed to close response body", "error", closeErr)
				}
			})
		}

		// Per-attempt failure only — the client-facing RequestsTotal/RequestDuration
		// metrics are recorded exactly once at the final outcome after the retry loop.
		if resp.StatusCode != http.StatusOK {
			p.metrics.RecordCredentialAttemptError(cred.Name)
		}

		// Debug: log response headers
		maskedRespHeaders := security.MaskSensitiveHeaders(resp.Header)
		debugRespHeaders := make(map[string]string)
		for key, values := range maskedRespHeaders {
			debugRespHeaders[key] = strings.Join(values, ", ")
		}
		p.logger.DebugContext(r.Context(), "Proxy response received",
			"status_code", resp.StatusCode, "credential", cred.Name,
			"headers", debugRespHeaders)

		isStreamingResp = IsStreamingResponse(resp)
		// An HTTP error status is an error, not a stream, even when the provider
		// labels it event-stream: Google's SSE endpoints (Vertex's
		// streamGenerateContent?alt=sse) answer an early 4xx/5xx with the error
		// JSON under a text/event-stream Content-Type. Reading it as
		// non-streaming lets the error be classified and, when retryable,
		// replayed on the next credential; left streaming it hits the "Cannot
		// retry streaming responses" break below, and a force_stream_for_ttft
		// request (whose upstream is now the SSE endpoint) returns the
		// provider's first 400 to the client with no retry at all. Bedrock's
		// HTTP errors were already buffered for the same classification reason;
		// this is the general case.
		if resp.StatusCode >= http.StatusBadRequest {
			isStreamingResp = false
		}
		// Some providers reject a streaming request with HTTP 200 and a stream whose
		// first event is a terminal error (e.g. a Responses API response.failed with
		// rate_limit_exceeded). Nothing has been forwarded to the client at that point,
		// so treat it like the equivalent HTTP error and retry on another credential
		// instead of relaying it.
		if isStreamingResp && cred.Type != config.ProviderTypeBedrock &&
			resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
			// A first-token budget is enforced before anything is forwarded:
			// the peek below holds the stream until the first generated token
			// (or the budget) instead of committing at the first SSE frame.
			// That keeps a transparent retry possible for a provider that sends
			// headers quickly and then stalls -- the case response_header_timeout
			// cannot see. With no budget configured this is the previous
			// first-frame-only peek.
			firstTokenBudget := p.effectiveFirstTokenTimeout(cred, modelID)
			// The budget starts only after the response headers, while
			// request_timeout is the attempt's outer bound; a model/credential
			// combination (or a request_timeout lowered below the model's
			// value) must not let the peek outlive it.
			if p.requestTimeout > 0 && firstTokenBudget > p.requestTimeout {
				firstTokenBudget = p.requestTimeout
			}
			// Cap this attempt at what is left of the model's commit_deadline,
			// which is measured from request arrival (start) and therefore
			// counts pre-send time and every earlier attempt. budgetOK=false
			// means the budget is already exhausted: do not wait on this
			// attempt at all, stop the cascade and degrade.
			peekBudget, budgetOK := firstTokenBudget, true
			if commitDeadlineApplies {
				peekBudget, budgetOK = p.attemptPeekBudget(start, cred, modelID, firstTokenBudget, attempt >= p.maxProviderRetries)
			}
			if !budgetOK {
				closeBody()
				closeBody = nil
				resp = nil
				isStreamingResp = false
				commitDeadlineExceeded = true
				shouldRetry = false
				budget := p.effectiveCommitDeadline(cred, modelID)
				transportErr = fmt.Errorf("commit_deadline %s exhausted before the first token: %w",
					budget, context.DeadlineExceeded)
				p.metrics.RecordLatencyDeadlineMiss(cred.Name, modelID, "commit")
				p.logger.WarnContext(r.Context(), "Commit deadline exhausted before the first token, stopping cascade",
					"credential", cred.Name, "model", modelID,
					"commit_deadline", budget,
					"attempt", attempt+1, "request_id", logCtx.RequestID)
				break
			}
			var payload string
			firstTokenTimedOut := false
			if peekBudget > 0 {
				// The timer closes the body through the same once-guarded
				// closer the rest of this attempt uses, so a budget miss does
				// not close it a second time here.
				currentCloseBody := closeBody
				var firstTokenCapHit bool
				payload, firstTokenTimedOut, firstTokenCapHit = peekStreamFirstToken(resp, peekBudget, currentCloseBody)
				if firstTokenCapHit {
					p.logger.WarnContext(r.Context(), "First-token peek reached its buffer cap, forwarding without the rest of the budget",
						"credential", cred.Name, "model", modelID,
						"first_token_timeout", peekBudget,
						"buffer_limit", streamFirstTokenBufferLimit,
						"attempt", attempt+1, "request_id", logCtx.RequestID)
				}
			} else {
				currentCloseBody := closeBody // capture for timer closure
				peekDeadline := startStreamReadDeadline(closerFunc(currentCloseBody), p.requestTimeout)
				payload = peekStreamStartError(resp)
				peekDeadline.disarm()
			}
			if firstTokenTimedOut {
				// No generated token arrived within the budget. Nothing reached
				// the client (the peek holds the stream), so this is normally
				// retried on the next credential and banned for this model
				// exactly like a response_header_timeout miss. resp is cleared
				// so a cascade that runs out reports the transport-timeout
				// outcome instead of trying to read the closed body.
				closeBody()
				closeBody = nil
				resp = nil
				isStreamingResp = false
				transportErr = fmt.Errorf("upstream first token exceeded first_token_timeout %s: %w", firstTokenBudget, context.DeadlineExceeded)
				shouldRetry = true
				retryReason = RetryReasonNetErr
				// Resolve the commit budget once; it used to be re-derived in
				// the reclassification below and again in the log line.
				commitBudget := p.effectiveCommitDeadline(cred, modelID)
				// commitMiss: the peek was cut short by the router's own
				// end-to-end commit_deadline, not by this credential being
				// unusually slow. It applies the same reserve- and last-attempt-
				// aware rule as the pre-attempt gate, so the same budget state
				// is classified identically on both paths (the pre-gate used
				// remaining <= reserve while this path used remaining <= 0).
				commitMiss := false
				if commitDeadlineApplies && commitBudget > 0 {
					remaining := commitBudget - time.Since(start)
					lastAttempt := attempt >= p.maxProviderRetries
					reserve := time.Duration(0)
					if !lastAttempt {
						reserve = p.effectiveAttemptReserve(cred, modelID)
					}
					if commitStopAt(remaining, reserve, lastAttempt) {
						commitDeadlineExceeded = true
						commitMiss = true
						// On the last attempt there is no next iteration whose
						// pre-attempt check would record the miss, so record
						// it here; otherwise that check counts it exactly once.
						if lastAttempt {
							p.metrics.RecordLatencyDeadlineMiss(cred.Name, modelID, "commit")
						}
					}
				}
				// A commit-deadline miss is the router's shared budget running
				// out on this credential's turn -- possibly after earlier,
				// unrelated credentials already consumed it -- not evidence
				// that THIS credential is slow. Banning or health-penalizing it
				// would degrade a healthy credential for a cross-credential
				// budget problem, so those signals are recorded only for a
				// genuine per-credential first-token timeout.
				if !commitMiss {
					timeoutStatus := http.StatusRequestTimeout
					p.metrics.RecordCredentialAttemptError(cred.Name)
					retryAfterSeconds := 0
					if banDuration := p.effectiveAttemptTimeoutBan(cred, modelID); banDuration > 0 {
						banSeconds := int((banDuration + time.Second - 1) / time.Second)
						if !p.banDecisionsExternal {
							p.balancer.BanUntil(cred.Name, modelID, timeoutStatus,
								time.Now().Add(time.Duration(banSeconds)*time.Second), attemptTimeoutReason)
						}
						retryAfterSeconds = banSeconds
					}
					p.recordBanSignal(cred, modelID, timeoutStatus, nil)
					p.reportHealth(r.Context(), attemptNumber, cred, modelID, timeoutStatus, retryAfterSeconds, nil, attemptTimeoutReason)
				}
				p.logger.WarnContext(r.Context(), "Upstream first token exceeded budget, will retry",
					"credential", cred.Name, "model", modelID,
					"first_token_timeout", firstTokenBudget,
					"peek_budget", peekBudget,
					"commit_deadline", commitBudget,
					"commit_miss", commitMiss,
					"attempt", attempt+1, "max_attempts", p.maxProviderRetries+1,
					"request_id", logCtx.RequestID)
				continue
			}
			if payload != "" {
				status := statusCodeFromProviderStreamError(payload)
				raw := []byte(payload)
				retry, reason := ShouldRetryWithFallback(status, raw)
				if retryAfterForeignReasoning(prepared.request, cred, status, raw, triedCreds) {
					retry, reason = true, RetryReasonForeignReasoning
				}
				// A matched input refusal must be classified before the SSE
				// sanitizer replaces its message with "Request failed".
				if retry || (streaming && status == http.StatusBadRequest && terminalProviderMessage(raw)) {
					closeBody()
					isStreamingResp = false
					resp.StatusCode = status
					resp.Header.Set("Content-Type", "application/json")
					resp.Header.Del("Content-Length")
					responseBody = raw
					// Status was 200, so the per-attempt error check above didn't count it.
					p.metrics.RecordCredentialAttemptError(cred.Name)
					p.recordProviderResponse(r.Context(), attemptNumber, cred, modelID, realModelID, status, resp.Header, responseBody)
					shouldRetry, retryReason = retry, reason
					if !shouldRetry {
						break
					}
					retryLogArgs := []any{
						"error_code", status, "credential", cred.Name,
						"reason", retryReason, "model", modelID,
						"attempt", attempt + 1, "max_attempts", p.maxProviderRetries + 1,
					}
					retryLogArgs = appendResponseBodyForLogs(retryLogArgs, cred, payload)
					p.logger.WarnContext(r.Context(), "Provider stream started with a retryable error event, will retry", retryLogArgs...)
					continue
				}
			}
		}
		// Gemini long decode: past the per-request output cap the generation goes on
		// in follow-up requests to this credential (see gemini_continuation.go).
		var continuation *geminiContinuation
		if resp.StatusCode == http.StatusOK && !isEmbeddings && !logCtx.IsImageGeneration && !isImageEdit {
			continuation = p.newGeminiContinuation(r, cred, modelID, realModelID, proxyReq, requestBody, logCtx)
		}
		if isStreamingResp {
			if continuation != nil {
				resp.Body = continuation.stream(resp.Body)
			}
			p.recordProviderResponse(r.Context(), attemptNumber, cred, modelID, realModelID, resp.StatusCode, resp.Header, nil)
			// Cannot retry streaming responses
			logCtx.TargetURL = targetURL
			break
		}

		// Read response body (non-streaming)
		currentCloseBody := closeBody // capture for timer closure
		bodyReadDeadline := startStreamReadDeadline(closerFunc(currentCloseBody), p.requestTimeout)
		var readErr error
		responseBody, readErr = p.readLimitedResponseBody(resp.Body)
		bodyReadDeadline.disarm()
		// Release the upstream body before the buffered response replaces it.
		closeBody()
		if readErr != nil {
			p.recordBanSignal(cred, modelID, resp.StatusCode, nil)
			p.reportHealth(r.Context(), attemptNumber, cred, modelID, resp.StatusCode,
				httputil.RetryAfterSeconds(resp.Header.Get("Retry-After")), nil)
			// This attempt genuinely failed (got a response, then lost the body).
			// Only record here if the earlier `resp.StatusCode != http.StatusOK`
			// check didn't already count it — status 200 with a failed body read
			// is exactly the case that check can't see; guarding on StatusOK here
			// keeps this to exactly one record per failed attempt either way.
			if resp.StatusCode == http.StatusOK {
				p.metrics.RecordCredentialAttemptError(cred.Name)
			}
			if errors.Is(readErr, ErrResponseBodyTooLarge) {
				p.failResponseTooLarge(w, r, logCtx, cred, modelID, targetURL, readErr, start)
				return
			}
			// Transport error reading body — retryable with another credential
			p.logger.WarnContext(r.Context(), "Failed to read response body, will retry", "error", upstreamErrorForLog(readErr, targetURL),
				"credential", cred.Name, "attempt", attempt+1)
			resp = nil
			shouldRetry = true
			retryReason = RetryReasonNetErr
			transportErr = readErr
			continue
		}
		if continuation != nil {
			responseBody = continuation.complete(responseBody)
		}

		// The provider's own status stays in the attempt record when the
		// client is answered with a mapped status of another kind: a content
		// refusal behind a 403 is still the provider's 403, and the event
		// carries it beside the 400 the client saw. A 429 the provider hid in
		// a 2xx body is the rate limit itself, so that record keeps the
		// mapped 429.
		eventProviderStatus := 0
		if mappedStatus, ok := statusCodeFromProviderBodyError(resp.StatusCode, responseBody); ok {
			if resp.StatusCode == http.StatusForbidden && mappedStatus == http.StatusBadRequest {
				eventProviderStatus = resp.StatusCode
			}
			resp.StatusCode = mappedStatus
		}

		// A 429 from the provider is remembered across attempts: it is the
		// upstream account's own rate limit, and it stays the real reason the
		// request could not be served even if a later attempt fails on the
		// transport and leaves no response to relay (see providerRateLimited).
		if resp.StatusCode == http.StatusTooManyRequests {
			providerRateLimitedCred = cred
		}
		// The same for a status that describes the REQUEST (a bad prompt, a
		// content-policy refusal, a model that does not exist): it stays the
		// real reason the request could not be served when a later attempt
		// fails on the transport. The LAST such status wins, because it is
		// the one closest to the final attempt -- the same credential the
		// client would have been told about had the cascade stopped there.
		//
		// Credential-scoped statuses (401/402/403) are NOT kept: they say
		// something about the one credential that answered, and the next one
		// may serve the same request fine -- relaying them after an
		// unrelated transport failure would tell the client its own key was
		// rejected. 429 is excluded too: providerRateLimited carries it, and
		// it needs its own Retry-After.
		if isRequestScopedStatus(resp.StatusCode) {
			providerRequestRejected = resp.StatusCode
			providerRequestRejectedBody = responseBody
			providerRequestRejectedCred = cred
		}

		p.recordProviderResponse(r.Context(), attemptNumber, cred, modelID, realModelID, resp.StatusCode, resp.Header, responseBody, eventProviderStatus)
		if loopGateForced == nil && !streaming && resp.StatusCode == http.StatusOK {
			p.observeLoopGateBody(r.Context(), logCtx, modelID, responseBody)
		}

		// Check if we should retry with another same-type credential
		shouldRetry, retryReason = p.shouldRetry(cred, resp.StatusCode, responseBody)
		if shouldRetry && fanOutInputFault {
			// The provider refused one input while others of this request got
			// embedded: the input is at fault, and every further credential
			// would refuse it the same way.
			shouldRetry = false
		}
		if retryAfterForeignReasoning(prepared.request, cred, resp.StatusCode, responseBody, triedCreds) {
			shouldRetry, retryReason = true, RetryReasonForeignReasoning
		}
		if !shouldRetry {
			break
		}
		rememberRetryResponse(&ProxyResponse{
			StatusCode: resp.StatusCode,
			Headers:    resp.Header.Clone(),
			Body:       bytes.Clone(responseBody),
		})

		// Mid-retry failure — the request will be retried with another credential.
		// The final failure (if all attempts fail) is logged at ERROR when the
		// response is written to the client.
		retryLogArgs := []any{
			"error_code", resp.StatusCode, "credential", cred.Name,
			"reason", retryReason, "model", modelID,
			"attempt", attempt + 1, "max_attempts", p.maxProviderRetries + 1,
		}
		retryLogArgs = appendResponseBodyForLogs(retryLogArgs, cred, string(responseBody))
		p.logger.WarnContext(r.Context(), "Provider returned retryable error, will retry", retryLogArgs...)
	}

	// After retry loop: try proxy fallback as last resort -- unless the
	// model's commit_deadline already ran out, in which case a further
	// upstream call (with no budget left to bound it) would only push the
	// answer further past the deadline. The miss is reported as a timeout
	// below instead.
	if shouldRetry && !isStreamingResp && !commitDeadlineExceeded {
		fallbackStatus := 0
		if resp == nil && priorRetryResp != nil {
			fallbackStatus = priorRetryResp.StatusCode
		} else if transportErr != nil {
			fallbackStatus = http.StatusBadGateway
			if isTimeoutError(transportErr) {
				fallbackStatus = http.StatusRequestTimeout
			}
			if errors.Is(transportErr, errEmbedFanOutRateLimited) {
				fallbackStatus = http.StatusTooManyRequests
			}
		} else if resp != nil {
			fallbackStatus = resp.StatusCode
		}

		p.logger.InfoContext(r.Context(), "All retry credentials exhausted, attempting fallback proxy",
			"credential", cred.Name, "model", modelID,
			"last_status", fallbackStatus, "reason", retryReason)
		fallbackReq := requestWithPath(r, prepared.proxyPath)
		success, fallbackReason := p.TryFallbackProxy(w, fallbackReq, modelID, cred.Name, cred, fallbackStatus, retryReason, proxyBody, start, logCtx)
		if success {
			if closeBody != nil {
				closeBody()
			}
			return
		}
		p.logger.DebugContext(r.Context(), "Fallback retry failed, using original response",
			"credential", cred.Name, "fallback_reason", fallbackReason)
		if resp != nil {
			visibility := scope.PublicContext()
			if logCtx != nil {
				visibility = logCtx.Scope
			}
			p.ensureRetryAfterOn429(w, resp.StatusCode, resp.Header, modelID, visibility)
		}
	}

	// Handle case where all attempts were transport errors (no response at all)
	if resp == nil {
		if closeBody != nil {
			closeBody()
		}
		if priorRetryResp != nil && !isClientCanceledTransportError(r, transportErr) {
			restoreRetryResponse()
			visibility := logCtx.Scope
			p.ensureRetryAfterOn429(w, priorRetryResp.StatusCode, priorRetryResp.Headers, modelID, visibility)
			p.setCredentialResponseHeader(w, logCtx, logCtx.ActualCredentialName)
			p.writeProxyResponse(w, priorRetryResp, r, cred, modelID, logCtx, nil)
			logCtx.Status = "failure"
			logCtx.HTTPStatus = priorRetryResp.StatusCode
			logCtx.ErrorMsg = extractErrorMessage(priorRetryResp.Body)
			logCtx.noteErrorCode(priorRetryResp.StatusCode, priorRetryResp.Body)
			logCtx.ErrorBodyRaw = extractErrorBodyRaw(priorRetryResp.Body)
			logCtx.TargetURL = cred.BaseURL
			// Retry-After from the same restored response: when it was first
			// received, recordProviderResponse already reported this 429 to the
			// worker and the attempt's history with this header's value, so the
			// ERROR line must read the same header -- otherwise one request's log
			// says "unknown" while its event and attempt say "daily_quota".
			p.logUpstreamErrorWithRetryAfter(r.Context(), "Earlier retry response returned after a later transport error", priorRetryResp.StatusCode, cred, modelID, priorRetryResp.Body,
				httputil.RetryAfterSeconds(priorRetryResp.Headers.Get("Retry-After")),
				"url", cred.BaseURL, "request_id", logCtx.RequestID)
			p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, priorRetryResp.StatusCode, time.Since(start))
			return
		}
		statusCode := http.StatusBadGateway
		statusMessage := "Bad Gateway"
		errorOrigin := ErrorOriginAllAttemptsExhausted
		errorMsg := "All provider attempts failed"
		clientCanceled := isClientCanceledTransportError(r, transportErr)
		rateLimited := errors.Is(transportErr, errEmbedFanOutRateLimited)
		// The credential cascade ran out because every candidate was over its
		// rate limit, and no attempt produced a response to relay. That is a
		// 429 ("this model is momentarily over its limit -- try again in N
		// seconds"), not a 502 that blames the provider for being broken: the
		// same model answers normally once the window rolls over. Answering 502
		// here both misreports the cause and leaves the client without the
		// Retry-After it needs to back off instead of hammering the pool.
		cascadeRateLimited := rateLimitExhausted
		// An earlier attempt got a 429 from the provider (the upstream account
		// is over its own rate limit) and a later one failed on the transport,
		// so nothing is left to relay. The provider's 429 is the real reason
		// the request could not be served: the model answers normally once the
		// window rolls over. Answering 502 here would blame the provider for
		// being broken and leave the client without the Retry-After it needs
		// to back off instead of hammering the pool.
		providerRateLimit := providerRateLimitedCred != nil
		switch {
		case clientCanceled:
			// The client left before any credential attempt produced a
			// response -- this was never actually a 502 from anyone's
			// perspective, so it must not be tagged/counted as one (see
			// ErrorOriginClientCanceled's doc comment).
			statusCode = StatusClientClosedRequest
			statusMessage = "Client Closed Request"
			errorMsg = "Client disconnected before a response was received"
			errorOrigin = ErrorOriginClientCanceled
		case rateLimited:
			statusCode = http.StatusTooManyRequests
			statusMessage = "Rate limit exceeded"
			errorMsg = "Credential rate limits ran out before every embeddings input was sent"
			errorOrigin = ErrorOriginFanOutRateLimited
		case providerRateLimit:
			applyCredentialResponseHeaders(w, providerRateLimitedCred)
			statusCode = http.StatusTooManyRequests
			statusMessage = "Rate limit exceeded"
			errorMsg = "All provider attempts were rate limited"
			errorOrigin = ErrorOriginProviderRateLimited
		case providerRequestRejected != 0:
			// An earlier attempt got a 4xx from the provider and a later one
			// failed on the transport, so there is nothing left to relay. The
			// provider's own status is the truth about the request: it says
			// what was wrong with the request itself (a bad prompt, a
			// content-policy refusal, an unknown model), and every credential
			// would answer the same way. Answering 502 would blame the
			// provider for being broken and send the client off to retry
			// something that cannot succeed.
			statusCode = providerRequestRejected
			statusMessage = http.StatusText(statusCode)
			errorMsg = fmt.Sprintf("Provider rejected the request with %d", statusCode)
			errorOrigin = ErrorOriginProviderRequestRejected
		case cascadeRateLimited:
			statusCode = http.StatusTooManyRequests
			statusMessage = "Rate limit exceeded"
			errorMsg = "All credentials for this model are currently rate limited"
			errorOrigin = ErrorOriginAllCredentialsRateLimited
		case isClientRequestFault(transportErr):
			writeClientRequestFault(w, logCtx, transportErr)
			return
		case transportErr != nil && isTimeoutError(transportErr):
			statusCode = http.StatusRequestTimeout
			statusMessage = "Request Timeout"
			errorOrigin = ""
		}
		switch {
		case clientCanceled:
			p.logger.DebugContext(r.Context(), "All provider attempts aborted: client disconnected",
				"error_code", statusCode, "credential", cred.Name, "provider", string(cred.Type), "model", modelID,
				"error", upstreamErrorForLog(transportErr, targetURL),
				"url", security.RedactURLForLog(targetURL),
				"request_id", logCtx.RequestID)
		case rateLimited:
			p.logger.ErrorContext(r.Context(), "Embeddings request ran out of credential rate limits before every input was sent",
				"error_code", statusCode, "credential", cred.Name, "provider", string(cred.Type), "model", modelID,
				"error", upstreamErrorForLog(transportErr, targetURL),
				"request_id", logCtx.RequestID)
		case cascadeRateLimited:
			p.logger.WarnContext(r.Context(), "All credentials for this model are rate limited",
				"error_code", statusCode, "credential", cred.Name, "provider", string(cred.Type), "model", modelID,
				"request_id", logCtx.RequestID)
		case providerRateLimit:
			p.logger.WarnContext(r.Context(), "All provider attempts were rate limited; a later attempt failed on the transport",
				"error_code", statusCode, "credential", cred.Name, "provider", string(cred.Type), "model", modelID,
				"error", upstreamErrorForLog(transportErr, targetURL),
				"request_id", logCtx.RequestID)
		case providerRequestRejected != 0:
			p.logger.WarnContext(r.Context(), "Provider rejected the request; a later attempt failed on the transport",
				"error_code", statusCode, "credential", cred.Name, "provider", string(cred.Type), "model", modelID,
				"error", upstreamErrorForLog(transportErr, targetURL),
				"request_id", logCtx.RequestID)
		default:
			p.logUpstreamError(r.Context(), "All provider attempts failed: no upstream response", statusCode, cred, modelID, nil,
				"error", upstreamErrorForLog(transportErr, targetURL),
				"url", security.RedactURLForLog(targetURL),
				"request_id", logCtx.RequestID)
		}
		logCtx.Status = "failure"
		logCtx.HTTPStatus = statusCode
		logCtx.ErrorMsg = errorMsg
		logCtx.ErrorOrigin = errorOrigin
		logCtx.TargetURL = targetURL
		// Client-facing outcome decided (all attempts exhausted, no response at
		// all) — record exactly once here with genuine end-to-end duration.
		p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, statusCode, time.Since(start))
		switch statusCode {
		case http.StatusRequestTimeout:
			WriteErrorTimeout(w, statusMessage)
		case StatusClientClosedRequest:
			WriteErrorClientClosed(w, statusMessage)
		case http.StatusTooManyRequests:
			// A 429 must always carry a Retry-After: the client is told to
			// back off instead of retrying immediately. For the cascade case
			// (every credential rate limited) there is no upstream header to
			// relay, so derive the wait from the credential's own limit window.
			p.setRetryAfterFromBan(w, modelID, nil, logCtx.Scope)
			WriteErrorRateLimit(w, statusMessage)
		default:
			if providerRequestRejected != 0 && statusCode == providerRequestRejected {
				// The provider's own status, relayed as it is: the client
				// learns what was actually wrong with the request instead of
				// a generic "Bad Gateway" that blames the provider for being
				// broken. The body is masked like any other provider error --
				// the provider's free text does not reach the client, but the
				// classification does, so a content-policy refusal arrives as
				// the content-policy message and not as a bare "Bad Request".
				clientBody, _, _ := clientResponseBodyForCredential(
					statusCode, providerRequestRejectedBody, providerRequestRejectedCred, modelID, logCtx.RequestID)
				applyCredentialResponseHeaders(w, providerRequestRejectedCred)
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Content-Length", fmt.Sprintf("%d", len(clientBody)))
				p.rememberImagePolicyRefusal(logCtx, statusCode, providerRequestRejectedBody)
				w.WriteHeader(statusCode)
				_, _ = w.Write(clientBody) //nolint:gosec // G705: clientBody is our own masked application/json (clientResponseBodyForCredential), not attacker-controlled HTML
				break
			}
			WriteErrorBadGateway(w, statusMessage)
		}
		return
	}

	if isStreamingResp {
		// Streaming: unlike the non-streaming branch below, resp.StatusCode here
		// is never remapped from a body/SSE-detected provider error (that only
		// resolves once the stream write below finishes, via finalizeStreamingLog).
		// Record the metric at function return instead, using whatever
		// logCtx.HTTPStatus is authoritative by then; fall back to resp.StatusCode
		// if a streaming sub-path returns early without ever setting it.
		fallbackStatus := resp.StatusCode
		defer func() {
			finalStatus := logCtx.HTTPStatus
			if finalStatus == 0 {
				finalStatus = fallbackStatus
			}
			p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, finalStatus, time.Since(start))
		}()
	} else {
		// Client-facing outcome decided (this response — success or the last
		// retryable error with no more attempts left — is what gets written to
		// the client below) — record exactly once here with genuine end-to-end
		// duration, not once per retry attempt.
		defer func() {
			p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, resp.StatusCode, time.Since(start))
		}()
	}

	if isStreamingResp {
		// force_stream_for_ttft: the client asked for a non-streaming response,
		// but applyForceStream sent "stream": true upstream. Consume the SSE,
		// measure TTFT from the first content delta and reassemble the response
		// into the non-stream JSON the client expects.
		chatResponse := p.forceStreamForTTFT && !streaming && !prepared.nativeResponses && !prepared.passthroughResponses
		if (chatResponse || prepared.forcedNativeNonStream || prepared.forcedPassthroughNonStream) && resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
			// The simulated handler owns the initial response and any retries.
			p.handleSimulatedNonStream(w, r, resp, prepared, cred, provResponses, modelID, realModelID, logCtx, saveResponseFn, targetURL, body,
				streaming, isEmbeddings, isImageEdit, start, triedCreds, attemptedCreds, attemptNumber)
			return
		}
	}

	if closeBody != nil {
		defer closeBody()
	}

	// === Process final response ===
	var finalResponseBody []byte
	outgoingAudioUsageContract := audioUsageContractUnknown

	if isStreamingResp {
		p.logger.DebugContext(r.Context(), "Response is streaming", "credential", cred.Name)
	} else {
		var preparedResponse bool
		finalResponseBody, outgoingAudioUsageContract, preparedResponse = p.prepareDirectBufferedResponse(
			w, r, resp, responseBody, prepared, cred, conv, provResponses, logCtx,
			modelID, realModelID, targetURL, body, start, attemptedCreds, saveResponseFn, fannedOut, &embedFanOutReplies,
		)
		if !preparedResponse {
			return
		}
	}
	if isStreamingResp {
		outgoingAudioUsageContract = directStreamingAudioUsageContract(prepared, cred, resp.StatusCode)
	}

	// Copy response headers (skip hop-by-hop headers and transformation-related headers)
	p.copyResponseHeaders(w, resp.Header, cred, false)
	switch outgoingAudioUsageContract {
	case audioUsageContractExcludesCached:
		p.markAudioUsageExcludesCachedForClient(w, logCtx)
	case audioUsageContractIncludesCached:
		p.markAudioUsageIncludesCachedForClient(w, logCtx)
	}
	// Return credential name only to internal proxy clients, not to end users.
	p.setCredentialResponseHeader(w, logCtx, cred.Name)
	// Client-billed cost of this request. Only set when it is already known —
	// for a plain streaming response it is not, and the header is skipped.
	p.setResponseCostHeader(w, logCtx)

	if isStreamingResp {
		prepared.releaseBodies()
		logCtx.bodyScan = nil
		p.writeDirectStreamingResponse(w, r, resp, prepared, cred, provResponses, logCtx,
			modelID, realModelID, targetURL, body, start, attemptedCreds, saveResponseFn)
	} else {
		p.writeDirectBufferedResponse(w, r, resp.StatusCode, finalResponseBody, cred, modelID, logCtx)
	}
}

// toolLoopOutcome is what the router-run tool loop left behind on the
// streaming path: the usage it summed, the last chunk the streaming log
// reads its figures from, the answer's own bytes, and whether those bytes
// are the fragment of a broken first answer.
//
// The fields belong together: they all come from one run of the loop, and
// a caller that picks up one of them has to pick up the others.
type toolLoopOutcome struct {
	// usage is the loop's summed usage.
	usage *converter.TokenUsage
	// totalTokens is the steps' token count, the rate limiter's figure.
	totalTokens int
	// lastChunk is the last chunk of the final stream, which the streaming
	// log reads its figures from.
	lastChunk []byte
	// body is the answer's own bytes: the final stream, or -- when
	// partial is set -- the fragment of a broken first answer.
	body []byte
	// partial marks a body that is the fragment of the provider's FIRST
	// answer, cut short by a broken connection: it carries no tool call
	// of the router's, so it can be relayed to the client as the answer
	// it is. A step of the loop that broke is not partial in this sense
	// -- it may carry the tool call the client never declared -- and is
	// never relayed.
	partial bool
}

func (p *Proxy) writeDirectStreamingResponse(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	provResponses responses.ProviderResponses,
	logCtx *RequestLogContext,
	modelID, realModelID, targetURL string,
	body []byte,
	start time.Time,
	attemptedCreds map[string]bool,
	saveResponseFn func(*responses.Response),
) {
	if resp.StatusCode >= 400 {
		// Error status on a streaming response — the body is forwarded to the
		// client as a stream and is not available here for logging.
		p.logUpstreamErrorWithRetryAfter(r.Context(), "Upstream returned error status on streaming response", resp.StatusCode, cred, modelID, nil,
			httputil.RetryAfterSeconds(resp.Header.Get("Retry-After")),
			"url", security.RedactURLForLog(targetURL),
			"request_id", logCtx.RequestID)
		body := maskedUpstreamErrorBody(resp.StatusCode, logCtx.RequestID)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Content-Length", fmt.Sprintf("%d", len(body)))
		dropRepresentationIntegrityHeaders(w.Header())
		w.WriteHeader(resp.StatusCode)
		_, _ = w.Write(body)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = resp.StatusCode
		// No raw body captured here (streamed, not buffered) — same limitation
		// maskedUpstreamErrorBody above already has, so this stays consistent
		// with what the client just received.
		logCtx.ErrorMsg = classifiedErrorMessage(resp.StatusCode, nil)
		logCtx.TargetURL = targetURL
		return
	}
	if logCtx.noteStreamRefusal(resp, cred, realModelID, p.requestTimeout) {
		err := fmt.Errorf("upstream stream stalled before its first output for %s: %w", p.requestTimeout, context.DeadlineExceeded)
		p.logStreamHandlerError(r.Context(), "Upstream stream stalled", err,
			"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
		markStreamFailure(logCtx, err)
		p.writeSimulatedError(w, cred, logCtx, http.StatusGatewayTimeout, targetURL)
		return
	}
	setSuccessfulSSEHeaders(w.Header(), resp.StatusCode)
	if logCtx.answerRefusalWithError(w) {
		saveResponseFn = nil // the client never learns this response's id
	}

	// Arms the lazy fallback estimate; the actual json-decode + tiktoken pass only
	// runs later, inside finalizeStreamingLog, and only if the provider never sent
	// usage — logging it eagerly here would defeat that (DebugContext's args are
	// evaluated unconditionally regardless of whether debug level is enabled).
	p.setPromptTokensEstimate(logCtx, body, realModelID)

	p.logger.DebugContext(r.Context(), "Streaming handler selection",
		"is_responses_api", prepared.isResponsesAPI,
		"is_messages_api", prepared.isMessagesAPI,
		"converted_resp", prepared.convertedResp,
		"converted_messages", prepared.convertedMessages,
		"converted_to_responses", prepared.convertedToResponses,
		"provider", cred.Type,
		"model", modelID,
		"resp_content_type", resp.Header.Get("Content-Type"),
		"resp_status", resp.StatusCode)

	// Vision fallback: the image descriptions start the answer text. Injected into
	// the upstream stream, before any conversion to the client format.
	if inj := visionInjectionFor(logCtx, prepared, resp.StatusCode); inj != nil {
		resp.Body = newVisionStreamInjector(resp.Body, inj, prepared.passthroughResponses)
	}

	streamCompleted := false
	if prepared.convertedMessages {
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			err := p.handleMessagesAPIStreaming(w, resp, cred, modelID, logCtx, prepared.messagesMetadata, prepared.passthroughMessages)
			if err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle Messages API streaming", err,
					"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
			} else {
				streamCompleted = true
			}
		} else {
			err := p.handleProviderStreaming(w, resp, cred, realModelID, modelID, logCtx)
			if err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle provider streaming response", err,
					"credential", cred.Name, "provider", cred.Type, "model", modelID, "request_id", logCtx.RequestID)
			}
		}
	} else if prepared.nativeResponses {
		// Native Responses converter (Vertex AI, Anthropic): convert provider SSE
		// directly to Responses API SSE via ProviderResponses.StreamTo().
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			err := p.handleNativeResponsesStreaming(w, resp, provResponses, modelID, logCtx, saveResponseFn, prepared.responsesMetadata)
			if err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle native Responses API streaming", err,
					"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
			} else {
				streamCompleted = true
			}
		} else {
			// Error response: stream as-is
			err := p.handleStreamingWithTokens(w, resp, cred.Name, modelID, logCtx, deepSeekNativeCapableFor(modelID, realModelID, cred))
			if err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle streaming response", err,
					"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
			}
		}
	} else if prepared.convertedResp {
		// For Responses API: only transform successful responses (2xx status).
		// For error responses (4xx/5xx), pass through the provider error as-is.
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			// The router-run tool loop, streaming variant: the model may
			// ask for one of the router's tools mid-stream, and the
			// client cannot be shown a tool call for a tool it never
			// declared. The stream is buffered, the tool run, and the
			// model asked again; the final step's stream is what the
			// client gets, converted to the Responses shape on the way
			// out.
			//
			// Without this the client received the model's own tool
			// call -- for the router's own function, which it cannot
			// run -- and no answer at all.
			responsesLoopRan := false
			// As on the Chat path, only a request that offers one of the
			// router's tools needs the buffered loop; without them the
			// stream is relayed as it is.
			if (p.deepSeekToolsEnabled && deepSeekToolsEnabledFor(modelID, realModelID, cred) && !deepSeekNativeMode(modelID, realModelID, cred, body) && deepseektools.ExposesTool(body)) ||
				(p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) && moonshottools.ExposesTool(body)) {
				var buffered []byte
				var loopUsage *converter.TokenUsage
				var loopErr error
				if moonshotToolsEnabledFor(modelID, cred) {
					moonshotRun, moonshotErr := p.runMoonshotStreamToolLoopBuffered(r, w, logCtx, prepared, cred,
						modelID, realModelID, body, resp, start, attemptedCreds)
					loopErr = moonshotErr
					if moonshotRun != nil {
						responsesLoopRan = true
						buffered = moonshotRun.body
						loopUsage = moonshotRun.usage
					}
				} else {
					deepSeekRun, deepSeekErr := p.runDeepSeekStreamToolLoopBuffered(r, w, logCtx, prepared, cred,
						modelID, realModelID, body, resp, start, attemptedCreds)
					loopErr = deepSeekErr
					if deepSeekRun != nil {
						responsesLoopRan = true
						buffered = deepSeekRun.body
						loopUsage = deepSeekRun.usage
					}
				}
				switch {
				case errToolLoopAborted(loopErr):
					// The client went away (or the provider's response was
					// already handled): the loop stops here, and the router
					// must not write anything else to the dead connection.
					return
				case loopErr != nil:
					p.logger.WarnContext(r.Context(), "The router-run search/fetch loop failed",
						"model", modelID, "credential", cred.Name, "error", loopErr,
						"request_id", logCtx.RequestID)
					// A tool that already ran and returned results is
					// billed even though the model that followed it
					// failed, so the loop's usage rides along here too.
					if responsesLoopRan && loopUsage != nil {
						logCtx.DeepSeekToolUsage = loopUsage
					}
				case responsesLoopRan:
					// The loop buffered the stream itself, so the usual
					// streaming handler never ran: it neither counted the
					// tokens nor wrote the spend row. The loop's usage is
					// applied to the request's own usage after the
					// streaming log wrote its figures (the log read the
					// last chunk's usage, which carries only the last
					// step's).
					logCtx.DeepSeekToolUsage = loopUsage
				}
				if responsesLoopRan && buffered != nil {
					// The final step's stream, in the provider's own Chat
					// Completions shape: the conversion to Responses SSE
					// happens below, as it does for a stream without a
					// tool call.
					resp.Body = io.NopCloser(bytes.NewReader(buffered))
					resp.ContentLength = int64(len(buffered))
				}
			}
			// Transform to Responses API SSE format
			err := p.handleResponsesAPIStreaming(w, resp, cred, modelID, logCtx, saveResponseFn, prepared.responsesMetadata)
			if err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle Responses API streaming", err,
					"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
				// Note: finalizeStreamingLog inside handleTransformedStreaming already
				// logged the spend. We only update error metadata here for the defer
				// safety net, but don't reset Logged to avoid double logging.
			} else {
				streamCompleted = true
			}
		} else {
			// Error response: stream using provider's native format instead
			streamCompleted = p.relayDirectProviderStream(w, r, resp, cred, realModelID, modelID, logCtx)
		}
	} else if prepared.passthroughResponses {
		// Codex passthrough: provider returns native Responses API SSE — forward as-is.
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			if err := p.handlePassthroughResponsesStreaming(w, resp, cred.Name, realModelID, logCtx, saveResponseFn, tokenUsageExtractionOptionsForResponse(modelID, realModelID, cred, resp.Header)); err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle passthrough Responses API streaming", err,
					"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
			} else {
				streamCompleted = true
			}
		} else {
			// Error response: stream as-is
			err := p.handleStreamingWithTokens(w, resp, cred.Name, modelID, logCtx, deepSeekNativeCapableFor(modelID, realModelID, cred))
			if err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle streaming response", err,
					"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
			} else if resp.StatusCode >= 200 && resp.StatusCode < 300 {
				streamCompleted = true
			}
		}
	} else if prepared.convertedToResponses {
		// responses_only model: upstream streams native Responses API SSE
		// (we called its /v1/responses) — convert back to Chat Completions
		// SSE for the client, which called /v1/chat/completions.
		if resp.StatusCode >= 200 && resp.StatusCode < 300 {
			err := p.handleChatFromResponsesStreaming(w, resp, cred, modelID, logCtx)
			if err != nil {
				p.logStreamHandlerError(r.Context(), "Failed to handle responses_only streaming", err,
					"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
			} else {
				streamCompleted = true
			}
		} else {
			// Error response: stream using provider's native format instead.
			streamCompleted = p.relayDirectProviderStream(w, r, resp, cred, realModelID, modelID, logCtx)
		}
	} else {
		// The router-run DeepSeek Search/Fetch loop, streaming variant: the
		// model may ask for one of the router's tools mid-stream, and the
		// client cannot be shown a tool call for a tool it never declared.
		// The stream is buffered, the tool run, and the model asked again.
		if resp.StatusCode >= 200 && resp.StatusCode < 300 &&
			((p.deepSeekToolsEnabled && deepSeekToolsEnabledFor(modelID, realModelID, cred) && !deepSeekNativeMode(modelID, realModelID, cred, body) && deepseektools.ExposesTool(body)) ||
				(p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) && moonshottools.ExposesTool(body))) {
			// The two adapters never overlap: each engages only for its
			// own provider's credential, so exactly one of them runs.
			//
			// The outcome is one struct rather than a handful of
			// variables: the fields belong together, and a field added
			// to one adapter's result but forgotten here would otherwise
			// stay at its zero value without the compiler noticing.
			var streamErr error
			var loop toolLoopOutcome
			streamLoopRan := false
			if moonshotToolsEnabledFor(modelID, cred) {
				moonshotRun, moonshotErr := p.runMoonshotStreamToolLoop(r, w, logCtx, prepared, cred,
					modelID, realModelID, body, resp, start, attemptedCreds)
				streamErr = moonshotErr
				if moonshotRun != nil {
					streamLoopRan = true
					loop = toolLoopOutcome{
						usage:       moonshotRun.usage,
						totalTokens: moonshotRun.totalTokens,
						lastChunk:   moonshotRun.lastChunk,
						body:        moonshotRun.body,
						partial:     moonshotRun.partial,
					}
				}
			} else {
				deepSeekRun, deepSeekErr := p.runDeepSeekStreamToolLoop(r, w, logCtx, prepared, cred,
					modelID, realModelID, body, resp, start, attemptedCreds)
				streamErr = deepSeekErr
				if deepSeekRun != nil {
					streamLoopRan = true
					loop = toolLoopOutcome{
						usage:       deepSeekRun.usage,
						totalTokens: deepSeekRun.totalTokens,
						lastChunk:   deepSeekRun.lastChunk,
						body:        deepSeekRun.body,
						partial:     deepSeekRun.partial,
					}
				}
			}
			switch {
			case errToolLoopAborted(streamErr):
				// The client went away (or the provider's response was
				// already handled): the loop stops here, and the router
				// must not write anything else to the dead connection.
				//
				// The request is still logged: a client that went
				// away is an outcome of its own, and the spend row
				// says so.
				markStreamFailure(logCtx, context.Canceled)
				p.finalizeStreamingLog(logCtx, 0, nil, "openai", resp.StatusCode, false, deepSeekNativeCapableFor(modelID, realModelID, cred))
				return
			case streamErr != nil:
				p.logger.WarnContext(r.Context(), "The router-run search/fetch loop failed",
					"model", modelID, "credential", cred.Name, "error", streamErr,
					"request_id", logCtx.RequestID)
				// A tool that already ran and returned results is billed
				// even though the model that followed it failed, so the
				// loop's usage rides along here too.
				if streamLoopRan && loop.usage != nil {
					if logCtx.TokenUsage == nil {
						logCtx.TokenUsage = &converter.TokenUsage{}
					}
					applyDeepSeekToolUsageTo(logCtx.TokenUsage, loop.usage)
					logCtx.DeepSeekToolUsage = loop.usage
				}
				// A provider whose stream broke part-way leaves the loop
				// with the bytes that arrived: the answer the model had
				// already produced. They were relayed to the client as
				// the stream they are (see the loop's own replay), so
				// there is nothing left to write -- a 502 on top of them
				// would corrupt the stream the client is reading.
				if loop.partial {
					// The client has the provider's bytes; the log gets
					// the failure and the tokens counted so far.
					//
					// The count is the LOCAL one, taken from the text
					// the model actually streamed. The loop's own
					// totalTokens is the request-shaped figure (prompt +
					// completion + cache) that the rate limiter
					// wants, and a broken stream carries no usage of
					// its own -- passing it as the fallback for a
					// missing completion count would bill the
					// answer as output for the whole prompt.
					//
					// The whole answer is counted, not just its last
					// chunk: the fragment is the provider's answer
					// from the first byte on.
					logCtx.Status = "failure"
					logCtx.StreamOutcome = "stream_error"
					logCtx.ErrorMsg = "the upstream stream broke before it ended"
					p.finalizeStreamingLog(logCtx, p.countStreamedTextTokens(modelID, loop.body),
						withDeepSeekToolUsage(loop.lastChunk, loop.usage),
						"openai", resp.StatusCode, false, deepSeekNativeCapableFor(modelID, realModelID, cred))
					streamCompleted = true
					break
				}
				// The loop read the provider's stream whole (and closed it)
				// before it ran the tool, so the original response cannot
				// be relayed: reading it would give the client a 200 with
				// an empty stream and the log an "invalid Read on closed
				// Body" instead of the real failure.
				//
				// The client gets the failure instead.
				logCtx.Status = "failure"
				logCtx.HTTPStatus = http.StatusBadGateway
				logCtx.ErrorMsg = "the router-run tool loop failed"
				logCtx.StreamOutcome = "stream_error"
				WriteErrorBadGateway(w, "the upstream failed to answer after the router ran a tool")
				streamCompleted = true
			default:
				if streamLoopRan {
					// The loop buffered the stream itself, so the usual
					// streaming handler never ran: it neither counted the
					// tokens nor wrote the spend row. The loop does both
					// here -- and the streaming log reads its figures from
					// the last chunk, so the chunk carries the loop's
					// summed usage rather than the last step's.
					//
					// The loop's usage is handed to the log rather than
					// applied here: the log reads the chunk's own usage
					// afterwards, and only then does the loop's figure --
					// the sum of every step's -- replace it. Applied
					// before, the log's own reading would overwrite the
					// cached and reasoning tokens with the last step's.
					logCtx.DeepSeekToolUsage = loop.usage
					// The fallback must be a local estimate of the answer text
					// the loop streamed, never the loop's totalTokens (which is
					// request-shaped: prompt + completion). The loop buffered the
					// final answer, so count its delta text here.
					tokenizerModelID := realModelID
					if tokenizerModelID == "" {
						tokenizerModelID = modelID
					}
					p.finalizeStreamingLog(logCtx, p.countStreamedTextTokens(tokenizerModelID, loop.body),
						withDeepSeekToolUsage(loop.lastChunk, loop.usage),
						"openai", resp.StatusCode, false, deepSeekNativeCapableFor(modelID, realModelID, cred))
				}
				streamCompleted = true
			}
		} else {
			streamCompleted = p.relayDirectProviderStream(w, r, resp, cred, realModelID, modelID, logCtx)
		}
	}
	if streamCompleted {
		logCtx.RequestCompleted = true
		p.bindSessionAfterSuccess(logCtx, modelID, cred.Name)
	}
}

func (p *Proxy) relayDirectProviderStream(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	cred *config.CredentialConfig,
	realModelID, modelID string,
	logCtx *RequestLogContext,
) bool {
	if err := p.handleProviderStreaming(w, resp, cred, realModelID, modelID, logCtx); err != nil {
		p.logStreamHandlerError(r.Context(), "Failed to handle provider streaming response", err,
			"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
		return false
	}
	return resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices
}

// prepareDirectBufferedResponse transforms the upstream body and accounts for
// usage before the client response is written. An aborted tool loop ends the request.
func (p *Proxy) prepareDirectBufferedResponse(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	responseBody []byte,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	conv *converter.ProviderConverter,
	provResponses responses.ProviderResponses,
	logCtx *RequestLogContext,
	modelID, realModelID, targetURL string,
	body []byte,
	start time.Time,
	attemptedCreds map[string]bool,
	saveResponseFn func(*responses.Response),
	fannedOut bool,
	embedFanOutReplies *embedContentFanOutReplies,
) ([]byte, audioUsageContract, bool) {
	var finalResponseBody []byte
	outgoingAudioUsageContract := audioUsageContractUnknown
	// Decode the response body for logging (handles gzip, etc.)
	contentEncoding := resp.Header.Get("Content-Encoding")
	decodedBody := decodeResponseBody(responseBody, contentEncoding)
	// Do this before conversion/history storage as well as native Messages
	// passthrough: private refusal extensions must never become client output.
	if isAnthropicResponse(cred, realModelID, r.URL.Path) && resp.StatusCode >= 200 && resp.StatusCode < 300 {
		status, clean, changed := sanitizeRefusalResponse(resp.StatusCode, []byte(decodedBody), logCtx)
		resp.StatusCode = status
		decodedBody = string(clean)
		if changed {
			dropRepresentationIntegrityHeaders(resp.Header)
		}
		logCtx.refusedBeforeOutput = messageRefusedBeforeOutput(clean)
	}
	refusedWithError := logCtx.answerRefusalWithError(w)
	if refusedWithError {
		saveResponseFn = nil // the client never learns this response's id
	}
	// deepSeekToolUsage carries the tool counters of the router-run
	// search/fetch loop. They are applied to the request's own usage
	// below, where the billing path reads it -- not through the body,
	// because a body that is converted between the API shapes (a
	// Responses request answered in Chat, or the other way round) loses
	// the counters on the way.
	var deepSeekToolUsage *converter.TokenUsage

	// The router-run DeepSeek Search/Fetch loop: the model asked for one of
	// the tools the router owns, so the router runs it and asks the model
	// again. The loop's steps are separate upstream requests, so their
	// usage is summed and carried into the final body -- otherwise the
	// client would be billed for the last step only.
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		// The router-run tool loop: the model asked for one of the tools
		// the router owns, so the router runs it and asks the model
		// again. The loop's steps are separate upstream requests, so their
		// usage is summed and carried into the final body -- otherwise
		// the client would be billed for the last step only.
		//
		// The two adapters never overlap: each engages only for its own
		// provider's credential (deepseek_tools / moonshot_tools), so
		// exactly one of them can run for a request.
		// The two adapters never overlap: each engages only for its own
		// provider's credential (deepseek_tools / moonshot_tools), so
		// exactly one of them can run for a request. Both answer with the
		// same shape, so the dispatch is one block.
		var toolRun toolLoopRun
		var toolErr error
		if p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) {
			moonshotRun, moonshotErr := p.runMoonshotToolLoop(r, w, logCtx, prepared, cred, modelID, realModelID,
				body, []byte(decodedBody), start, attemptedCreds)
			toolErr = moonshotErr
			if moonshotRun != nil {
				toolRun = moonshotRun
			}
		} else {
			deepSeekRun, deepSeekErr := p.runDeepSeekToolLoop(r, w, logCtx, prepared, cred, modelID, realModelID,
				body, []byte(decodedBody), start, attemptedCreds)
			toolErr = deepSeekErr
			if deepSeekRun != nil {
				toolRun = deepSeekRun
			}
		}
		switch {
		case toolErr != nil:
			if errToolLoopAborted(toolErr) {
				return nil, audioUsageContractUnknown, false
			}
			p.logger.WarnContext(r.Context(), "The router-run search/fetch loop failed",
				"model", modelID, "credential", cred.Name, "error", toolErr,
				"request_id", logCtx.RequestID)
			// A tool that already ran and returned results is billed even
			// though the model that followed it failed, so the loop's
			// usage rides along here too.
			if toolRun != nil {
				deepSeekToolUsage = toolRun.usage()
			}
		case toolRun != nil:
			decodedBody = string(toolRun.body())
			deepSeekToolUsage = toolRun.usage()
			p.logger.DebugContext(r.Context(), "The router ran the model's search/fetch tools",
				"model", modelID, "credential", cred.Name,
				"search_calls", toolRun.searchCalls(),
				"search_pro_calls", toolRun.searchProCalls(),
				"fetch_calls", toolRun.fetchCalls())
		}
	}

	// Transform response to OpenAI format (only for successful responses).
	// For error responses (4xx/5xx) pass the provider body through unchanged.
	// nativeResponses path skips this step — provider→Responses API conversion
	// happens further down via provResponses.ResponseTo().
	tokenUsageOptions := tokenUsageExtractionOptionsForResponse(modelID, realModelID, cred, resp.Header)
	if resp.StatusCode >= 200 && resp.StatusCode < 300 && !prepared.nativeResponses && conv != nil && !conv.IsPassthrough() {
		convertedBody, convErr := conv.ResponseTo([]byte(decodedBody))
		if convErr != nil {
			args := []any{
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", convErr,
				"request_id", logCtx.RequestID,
			}
			args = appendResponseBodyForLogs(args, cred, decodedBody)
			p.logger.ErrorContext(r.Context(), "Failed to transform provider response to OpenAI format", args...)
			finalResponseBody = []byte(decodedBody)
		} else {
			finalResponseBody = convertedBody
			tokenUsageOptions.AudioInputIncludesCachedAudio = false
			p.logTransformedResponse(r.Context(), cred.Name, string(cred.Type), finalResponseBody)
			if conv.EmbeddingUsageEstimated() {
				// Billed (in part) from a text-length estimate: media parts
				// of the inputs without usage are not in it.
				p.logger.WarnContext(r.Context(), "Embedding response lacked usageMetadata for some or all inputs, their prompt tokens estimated from the request text",
					"credential", cred.Name, "provider", string(cred.Type),
					"model", modelID, "request_id", logCtx.RequestID)
			}
		}
	} else {
		finalResponseBody = []byte(decodedBody)
	}

	if resp.StatusCode >= 200 && resp.StatusCode < 300 && conv != nil && conv.IsPassthrough() {
		p.observeSystemOneReplyModel(r.Context(), logCtx, cred.Name, realModelID, finalResponseBody)
		finalResponseBody = rewriteResponseModelAlias(finalResponseBody, realModelID, modelID)
		// Before billing picks its body: the stripped searches are billed from usage.
		finalResponseBody = openai.StripServerToolCalls(finalResponseBody)
	}

	// Vision fallback: prepend the image descriptions to the answer while the body
	// is still in the upstream format; the conversions below carry them along.
	if inj := visionInjectionFor(logCtx, prepared, resp.StatusCode); inj != nil {
		if injected, ok := injectVisionIntoResponse(finalResponseBody, inj, prepared.passthroughResponses); ok {
			finalResponseBody = injected
			dropRepresentationIntegrityHeaders(resp.Header)
		}
	}

	// bodyForTokenExtraction is set to finalResponseBody now and may be updated
	// after Responses API conversion (for nativeResponses the raw provider body
	// uses a provider-specific format that ExtractTokenUsage cannot parse).
	bodyForTokenExtraction := finalResponseBody
	if len(bodyForTokenExtraction) == 0 {
		bodyForTokenExtraction = []byte(decodedBody)
	}

	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		finalResponseBody, bodyForTokenExtraction, tokenUsageOptions = p.convertDirectBufferedResponse(
			r.Context(), prepared, cred, provResponses, logCtx, modelID, realModelID,
			decodedBody, finalResponseBody, bodyForTokenExtraction, tokenUsageOptions, saveResponseFn,
		)
	}

	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		normalizedBody := normalizeSuccessfulResponseModel(
			finalResponseBody,
			endpointFromLogContext(logCtx),
			clientVisibleResponseModel(logCtx, modelID),
		)
		if !bytes.Equal(normalizedBody, finalResponseBody) {
			finalResponseBody = normalizedBody
			bodyForTokenExtraction = normalizedBody
			for key := range resp.Header {
				if isRepresentationIntegrityHeader(key) {
					resp.Header.Del(key)
				}
			}
		}
		if normalizedBody, changed := modelutils.NormalizeCompletionUsage(
			finalResponseBody,
			clientVisibleResponseModel(logCtx, modelID),
		); changed {
			finalResponseBody = normalizedBody
			bodyForTokenExtraction = normalizedBody
			dropRepresentationIntegrityHeaders(resp.Header)
		}
		// Ensure standard cache-write naming is present whenever it is only
		// known under an alternate spelling (e.g. Requesty's caching_tokens on
		// an OpenAI→OpenAI passthrough). Pricing jsonpaths match the standard
		// name, so without this cache writes are dropped from billing. No-op
		// when the standard count is already set.
		if normalizedBody, changed := modelutils.NormalizeCacheCreationUsage(finalResponseBody); changed {
			finalResponseBody = normalizedBody
			bodyForTokenExtraction = normalizedBody
			dropRepresentationIntegrityHeaders(resp.Header)
		}
	}

	if refusedWithError {
		finalResponseBody = []byte(refusalErrorBody)
	}
	if mappedStatus, ok := statusCodeFromProviderBodyError(resp.StatusCode, finalResponseBody); ok {
		resp.StatusCode = mappedStatus
	}
	rawErrorBody := finalResponseBody
	clientBody, clientBodyChanged, clientBodyMasked := clientResponseBodyForCredential(resp.StatusCode, finalResponseBody, cred, modelID, logCtx.RequestID)
	if clientBodyChanged {
		finalResponseBody = clientBody
		// A refusal is billed from the provider's answer, not from the error.
		if !refusedWithError {
			bodyForTokenExtraction = clientBody
		}
	}
	if logCtx.HideWebSearchResults && resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		if stripped, ok := stripWebSearchResults(finalResponseBody); ok {
			finalResponseBody = stripped
			dropRepresentationIntegrityHeaders(resp.Header)
		}
	}
	if clientBodyChanged || clientBodyMasked {
		dropRepresentationIntegrityHeaders(resp.Header)
	}
	if clientBodyMasked {
		resp.Header.Set("Content-Type", "application/json")
	}
	logCtx.captureClientResponseID(finalResponseBody)
	// The body the client is about to receive, captured for the
	// router-response write-path. Taken here, AFTER the transformations
	// and BEFORE the cost injection below, so the row shows what the
	// client got for the content -- the cost fields are re-derived from
	// the spend log and the row's own usage, and injecting them here
	// would make the body depend on a toggle that is off in most
	// deployments.
	p.captureRouterResponse(logCtx, finalResponseBody, false)

	// Single shared decode of bodyForTokenExtraction for both token-accounting
	// consumers (plan item G) — the rate-limiter's total-tokens count
	// (RPM/TPM accounting) and the spend-logging TokenUsage below used to
	// each run their own independent full-body Unmarshal. They compute
	// genuinely different numbers (see
	// converter.ExtractTotalTokensAndUsageWithOptions's doc comment), so
	// only the decode is shared, not the computation.
	// bodyForTokenExtraction is not mutated between here and its next use
	// below.
	tokens, directProviderTokenUsage := extractOpenAITokensAndUsage(bodyForTokenExtraction, tokenUsageOptions)
	tokens, directProviderTokenUsage = p.systemOneUsage(r.Context(), logCtx, cred.Name, resp.StatusCode, body, realModelID, tokens, directProviderTokenUsage)
	tokens, directProviderTokenUsage = p.rerankUsage(r.Context(), logCtx, cred.Name, resp.StatusCode, body, realModelID, tokens, directProviderTokenUsage)
	// A fan-out consumed its replies' tokens on the credentials that served
	// them, call by call.
	if tokens > 0 && !fannedOut {
		p.rateLimiter.ConsumeTokens(cred.Name, tokens)
		if modelID != "" {
			p.rateLimiter.ConsumeModelTokens(cred.Name, modelID, tokens)
		}
		p.logger.DebugContext(r.Context(), "Token usage recorded",
			"credential", cred.Name, "model", modelID, "tokens", tokens)
	}

	if p.logger.Enabled(context.Background(), slog.LevelDebug) {
		if resp.StatusCode >= 400 && shouldMaskUpstreamErrors(cred) {
			p.logger.DebugContext(r.Context(), "Proxy response body masked",
				"credential", cred.Name,
				"content_encoding", contentEncoding,
				"status_code", resp.StatusCode)
		} else {
			p.logger.DebugContext(r.Context(), "Proxy response body",
				"credential", cred.Name, "content_encoding", contentEncoding,
				"body", logger.TruncateLongFields(string(finalResponseBody), 500))
		}
	}

	resp.Body = io.NopCloser(bytes.NewReader(finalResponseBody))
	// The answer's length in characters, read from the body the client is about
	// to receive: a buffered response has no stream accumulator to take it from.
	// The same body is where a provider that answers without a converter in
	// between (an OpenAI-wire passthrough) says what ended the answer.
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		logCtx.outputChars = outputCharsFromBody(finalResponseBody, endpointFromLogContext(logCtx))
		logCtx.stops().ObserveBody(finalResponseBody)
	}

	// Log to LiteLLM DB (non-streaming)
	logCtx.TokenUsage = directProviderTokenUsage
	// The router-run tool loop's own counters (the billable searches and
	// fetches) and its summed token counts ride alongside the provider's
	// usage: the loop made several upstream requests, and the client is
	// charged for all of them.
	// The loop's usage is applied to the request's own usage here: the
	// spend log (written in the deferred call) reads it from there.
	if logCtx.TokenUsage == nil {
		logCtx.TokenUsage = &converter.TokenUsage{}
	}
	applyDeepSeekToolUsageTo(logCtx.TokenUsage, deepSeekToolUsage)
	logCtx.Status = "success"
	logCtx.HTTPStatus = resp.StatusCode
	logCtx.TargetURL = targetURL

	if resp.StatusCode >= 400 {
		logCtx.Status = "failure"
		// Same classification the client's own response body already went
		// through (clientResponseBodyForCredential -> maskedUpstreamErrorBody)
		// — keeps the spend-log/analytics record in sync with what the client
		// actually saw instead of a generic placeholder.
		logCtx.ErrorMsg = classifiedErrorMessage(resp.StatusCode, rawErrorBody)
		logCtx.noteErrorCode(resp.StatusCode, rawErrorBody)
		// This is the main non-streaming, non-retried direct-provider-error
		// path -- found missing its ErrorBodyRaw capture via an actual
		// end-to-end smoke test (docker-compose.kafka.yml): a request that
		// gets a real upstream error and isn't retried lands here, and
		// air.raw_bodies.response_body came back NULL for it despite the
		// other 4 capture sites all being covered.
		logCtx.ErrorBodyRaw = extractErrorBodyRaw(rawErrorBody)
		// clientBody is already the post-masking body computed above by
		// clientResponseBodyForCredential (line ~2154) -- this is the exact
		// bytes actually written to the client via resp.Body below, not a
		// second, possibly-drifting recomputation.
		logCtx.ClientResponseBody = extractErrorBodyRaw(clientBody)
		// Final error returned to the client — single unified ERROR record
		// with everything needed for debugging.
		p.logUpstreamErrorWithRetryAfter(r.Context(), "Upstream request completed with error status", resp.StatusCode, cred, modelID, rawErrorBody,
			httputil.RetryAfterSeconds(resp.Header.Get("Retry-After")),
			"url", security.RedactURLForLog(targetURL),
			"request_id", logCtx.RequestID)
		p.billKeptEmbedFanOutReplies(r.Context(), logCtx, embedFanOutReplies)
	} else if logCtx.TokenUsage != nil {
		p.metrics.RecordTokenUsage(cred.Name, modelID,
			logCtx.TokenUsage.PromptTokens, logCtx.TokenUsage.CompletionTokens,
			logCtx.TokenUsage.ReasoningTokens, logCtx.TokenUsage.CachedInputTokens)
	}

	if logCtx.IsImageGeneration && resp.StatusCode < 400 {
		logCtx.observeImageResponseBody(bodyForTokenExtraction)
	}
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		if tokenUsageOptions.AudioInputIncludesCachedAudio {
			outgoingAudioUsageContract = audioUsageContractIncludesCached
		} else {
			outgoingAudioUsageContract = audioUsageContractExcludesCached
		}
	}
	if logCtx.Token != "" && logCtx.Credential != nil {
		if err := p.logSpendToLiteLLMDB(logCtx); err != nil {
			p.logger.WarnContext(r.Context(), "Failed to queue spend log",
				"error", err, "request_id", logCtx.RequestID)
		}
	}
	logCtx.Logged = true
	// The client's usage.cost (see client_cost.go), independent of
	// setResponseCostHeader below, which gates the header form on
	// response_cost_mode instead.
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		if withCost := p.withClientCost(logCtx, finalResponseBody, logCtx.TokenUsage); !bytes.Equal(withCost, finalResponseBody) {
			finalResponseBody = withCost
			dropRepresentationIntegrityHeaders(resp.Header)
		}
	}
	p.rememberImagePolicyRefusal(logCtx, resp.StatusCode, rawErrorBody)
	return finalResponseBody, outgoingAudioUsageContract, true
}

func (p *Proxy) convertDirectBufferedResponse(
	ctx context.Context,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	provResponses responses.ProviderResponses,
	logCtx *RequestLogContext,
	modelID, realModelID, decodedBody string,
	finalResponseBody, bodyForTokenExtraction []byte,
	tokenUsageOptions converter.TokenUsageExtractionOptions,
	saveResponseFn func(*responses.Response),
) ([]byte, []byte, converter.TokenUsageExtractionOptions) {
	switch {
	case prepared.passthroughMessages:
		// The provider answered in the Messages API format already: return its body
		// as is, so thinking signatures, block order, server tool blocks and
		// input_transformations survive. Billing keeps reading the Chat form above.
		finalResponseBody = rewriteResponseModelAlias([]byte(decodedBody), realModelID, clientVisibleResponseModel(logCtx, modelID))
	case prepared.convertedMessages:
		messagesBody, convErr := anthropicconv.ChatToMessages(finalResponseBody, prepared.messagesMetadata,
			tokenUsageOptions.CacheWriteTTLHeader5mTokens, tokenUsageOptions.CacheWriteTTLHeader1hTokens)
		if convErr != nil {
			p.logger.ErrorContext(ctx, "Failed to convert to Messages API format",
				"credential", cred.Name, "model", modelID, "error", convErr,
				"request_id", logCtx.RequestID)
		} else {
			finalResponseBody = messagesBody
		}
	case prepared.nativeResponses:
		// Native Responses converter: convert provider response → *responses.Response.
		nativeResp, convErr := provResponses.ResponseTo([]byte(decodedBody), modelID)
		if convErr != nil {
			args := []any{
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", convErr,
				"request_id", logCtx.RequestID,
			}
			args = appendResponseBodyForLogs(args, cred, decodedBody)
			p.logger.ErrorContext(ctx, "Failed to convert native Responses API response", args...)
			// finalResponseBody already holds decodedBody — return as-is
		} else {
			applyConvertedResponsesMetadata(nativeResp, prepared.responsesMetadata)
			if enriched, marshalErr := json.Marshal(nativeResp); marshalErr == nil {
				finalResponseBody = enriched
				// Use the converted Responses API body for token extraction:
				// the raw provider body (e.g. Vertex usageMetadata) is not
				// parseable by ExtractTokenUsage which expects OpenAI-compatible fields.
				bodyForTokenExtraction = finalResponseBody
				tokenUsageOptions.AudioInputIncludesCachedAudio = false
			}
			if saveResponseFn != nil {
				saveResponseFn(nativeResp)
			}
		}
	case prepared.passthroughResponses:
		// Codex passthrough: body is already in Responses API format — enrich and optionally save.
		finalResponseBody = enrichBufferedResponsesBody(finalResponseBody, prepared.responsesMetadata, applyResponsesMetadata, saveResponseFn)
	case prepared.convertedResp:
		// Non-codex: convert Chat Completions response back to Responses API format.
		responsesBody, convErr := responses.ChatToResponse(
			finalResponseBody,
			responses.WithAudioInputIncludesCachedAudio(tokenUsageOptions.AudioInputIncludesCachedAudio),
		)
		if convErr != nil {
			p.logger.ErrorContext(ctx, "Failed to convert to Responses API format",
				"credential", cred.Name, "model", modelID, "error", convErr,
				"request_id", logCtx.RequestID)
			// fallback: use Chat Completions body
		} else {
			// Enrich the response with request-echoed fields (store, previous_response_id,
			// metadata, text) for both the client payload and the store record.
			responsesBody = enrichBufferedResponsesBody(responsesBody, prepared.responsesMetadata, applyConvertedResponsesMetadata, saveResponseFn)
			finalResponseBody = responsesBody
			bodyForTokenExtraction = finalResponseBody
			tokenUsageOptions.AudioInputIncludesCachedAudio = false
		}
	case prepared.convertedToResponses:
		// responses_only model: the upstream call itself was to
		// /v1/responses (see ChatRequestToResponses), so finalResponseBody
		// is currently Responses-API-shaped -- convert it back to Chat
		// Completions shape for the client, which called
		// /v1/chat/completions and expects that shape back.
		chatBody, convErr := responses.ResponseToChat(finalResponseBody)
		if convErr != nil {
			args := []any{
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", convErr,
				"request_id", logCtx.RequestID,
			}
			args = appendResponseBodyForLogs(args, cred, decodedBody)
			p.logger.ErrorContext(ctx, "Failed to convert Responses API response to Chat Completions format", args...)
			// finalResponseBody already holds the raw Responses-API body — return as-is.
		} else {
			finalResponseBody = chatBody
			bodyForTokenExtraction = finalResponseBody
			tokenUsageOptions.AudioInputIncludesCachedAudio = false
		}
	}
	return finalResponseBody, bodyForTokenExtraction, tokenUsageOptions
}

func (p *Proxy) writeDirectBufferedResponse(
	w http.ResponseWriter,
	r *http.Request,
	statusCode int,
	body []byte,
	cred *config.CredentialConfig,
	modelID string,
	logCtx *RequestLogContext,
) {
	rc := http.NewResponseController(w)
	acceptEncoding := r.Header.Get("Accept-Encoding")
	acceptedEncodings := ParseAcceptEncoding(acceptEncoding)
	targetEncoding := SelectBestEncoding(acceptedEncodings)

	outputBody := body
	if targetEncoding != "identity" && len(body) > 0 {
		compressedBody, usedEncoding, compErr := CompressBody(body, targetEncoding)
		if compErr != nil {
			p.logger.WarnContext(r.Context(), "Failed to compress response body",
				"credential", cred.Name, "encoding", targetEncoding, "error", compErr)
		} else {
			p.logger.DebugContext(r.Context(), "Response body compressed for client",
				"credential", cred.Name, "encoding", usedEncoding,
				"original_size", len(body), "compressed_size", len(compressedBody))
			outputBody = compressedBody
			w.Header().Set("Content-Encoding", usedEncoding)
		}
	}

	w.Header().Set("Content-Length", fmt.Sprintf("%d", len(outputBody)))

	_ = rc.SetWriteDeadline(time.Now().Add(30 * time.Second))
	w.WriteHeader(statusCode)

	_ = rc.SetWriteDeadline(time.Now().Add(30 * time.Second))
	if _, err := p.streamResponseBody(w, bytes.NewReader(outputBody)); err != nil {
		if isClientDisconnectError(err) {
			p.logger.DebugContext(r.Context(), "Client disconnected during response body copy", "error", err)
			p.recordAbortedRequest(cred.Name, r.URL.Path, modelID)
		} else {
			p.logger.ErrorContext(r.Context(), "Failed to copy response body", "error", err)
		}
	} else if statusCode >= 200 && statusCode < 300 {
		logCtx.RequestCompleted = true
		p.bindSessionAfterSuccess(logCtx, modelID, cred.Name)
	}
}

// failResponseTooLarge answers 502 for an upstream response over the size
// limit. It is fatal: another credential won't help.
func (p *Proxy) failResponseTooLarge(w http.ResponseWriter, r *http.Request, logCtx *RequestLogContext, cred *config.CredentialConfig, modelID, targetURL string, readErr error, start time.Time) {
	p.logUpstreamError(r.Context(), "Failed to read response body: too large", http.StatusBadGateway, cred, modelID, nil,
		"error", upstreamErrorForLog(readErr, targetURL),
		"url", security.RedactURLForLog(targetURL),
		"request_id", logCtx.RequestID)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusBadGateway
	logCtx.ErrorMsg = fmt.Sprintf("Failed to read response body: %v", readErr)
	logCtx.ErrorOrigin = ErrorOriginResponseTooLarge
	logCtx.TargetURL = targetURL
	// Client-facing outcome decided (502 written to the client, no further
	// attempts) — record exactly once here.
	p.metrics.RecordRequest(cred.Name, r.URL.Path, modelID, http.StatusBadGateway, time.Since(start))
	WriteErrorBadGateway(w, "upstream response too large")
}

// readLimitedResponseBody reads a response body with size limit protection.
// Returns ErrResponseBodyTooLarge if the response exceeds maxResponseBodySize.
// Logs a warning when response size exceeds 50% of the limit for observability.
func (p *Proxy) readLimitedResponseBody(body io.Reader) ([]byte, error) {
	maxSize := p.maxResponseBodySize
	// Read one extra byte to detect overflow without allocating the full oversized buffer
	limitedReader := io.LimitReader(body, maxSize+1)
	data, err := io.ReadAll(limitedReader)
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxSize {
		p.logger.Error("Response body exceeds size limit",
			"limit_mb", maxSize/(1024*1024),
		)
		return nil, ErrResponseBodyTooLarge
	}
	// Warn when response is large (>50% of limit) for observability
	if int64(len(data)) > maxSize/2 {
		p.logger.Warn("Large response body detected",
			"size_bytes", len(data),
			"limit_bytes", maxSize,
			"usage_pct", int(float64(len(data))/float64(maxSize)*100),
		)
	}
	return data, nil
}

// streamResponseBody streams a response body to the client using a pooled buffer
// to minimize memory allocations for large responses
func (p *Proxy) streamResponseBody(w io.Writer, reader io.Reader) (int64, error) {
	buf := streamBufPool.Get().(*[]byte)
	defer streamBufPool.Put(buf)
	return io.CopyBuffer(w, reader, *buf)
}

// applyResponsesMetadata echoes request-side fields (store, previous_response_id, metadata)
// into a Response object so the stored record and the client payload match the request.
// It is safe to call multiple times (idempotent field assignment).
func enrichBufferedResponsesBody(
	body []byte,
	meta *responses.ResponsesMetadata,
	applyMetadata func(*responses.Response, *responses.ResponsesMetadata),
	save func(*responses.Response),
) []byte {
	var resp responses.Response
	if err := json.Unmarshal(body, &resp); err != nil {
		return body
	}
	applyMetadata(&resp, meta)
	if enriched, err := json.Marshal(&resp); err == nil {
		body = enriched
	}
	if save != nil {
		save(&resp)
	}
	return body
}

func applyResponsesMetadata(resp *responses.Response, meta *responses.ResponsesMetadata) {
	if meta == nil || resp == nil {
		return
	}
	resp.Store = meta.Store
	if meta.PreviousResponseID != "" {
		resp.PreviousResponseID = meta.PreviousResponseID
	}
	if meta.Metadata != nil {
		resp.Metadata = meta.Metadata
	}
}

// applyConvertedResponsesMetadata is applyResponsesMetadata for a response the
// router built from another API's reply. It also echoes the request's text
// config, which a provider's own Responses reply (passthrough) already carries.
func applyConvertedResponsesMetadata(resp *responses.Response, meta *responses.ResponsesMetadata) {
	applyResponsesMetadata(resp, meta)
	if meta != nil && resp != nil && meta.Text != nil {
		resp.Text = meta.Text
	}
}

// HandleGetResponse handles GET /v1/responses/{response_id}.
// Returns the stored Responses API response if the caller owns it.
func (p *Proxy) HandleGetResponse(w http.ResponseWriter, r *http.Request) {
	tokenInfo, ok := p.AuthenticateClientRequest(w, r)
	if !ok {
		return
	}

	if p.responseStore == nil {
		WriteErrorNotFound(w, "Response store not enabled")
		return
	}

	// Extract response_id from path (e.g. /v1/responses/resp_abc123)
	const prefix = "/v1/responses/"
	responseID := strings.TrimPrefix(r.URL.Path, prefix)
	if responseID == "" || strings.ContainsRune(responseID, '/') {
		WriteErrorNotFound(w, "Not Found")
		return
	}

	token, _ := extractClientToken(r)

	var resp *responses.Response
	var err error

	if p.isMasterKey(token) {
		resp, err = p.responseStore.GetResponseByID(r.Context(), responseID)
	} else {
		apiKeyHash := tokenInfo.Token
		if apiKeyHash == "" {
			apiKeyHash = litellmdb.HashToken(token)
		}
		resp, err = p.responseStore.GetResponse(r.Context(), responseID, apiKeyHash)
	}

	if err != nil {
		p.logger.DebugContext(r.Context(), "HandleGetResponse: not found or unauthorized", "id", responseID, "error", err)
		WriteErrorNotFound(w, "Not Found")
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	if encErr := json.NewEncoder(w).Encode(resp); encErr != nil {
		p.logger.ErrorContext(r.Context(), "HandleGetResponse: failed to encode response", "id", responseID, "error", encErr)
	}
}

// recordBanSignal forwards the outcome to the ban-decision source. Local
// fail2ban counters are skipped ONLY when an external ban source is truly
// wired (banDecisionsExternal, set together with the ban reader): otherwise,
// even with a kafka publisher running, the router keeps its own bans as a
// fail-safe — a misconfigured or temporarily unavailable Redis must never
// leave the balancer without any ban decisions at all.
//
// The status is judged the same way the health worker judges it (see
// statusForHealthWorker): a content-policy refusal the provider worded as a
// 403 is the request's own fault, and the local fail2ban must not ban a
// working credential for it either. The local counters are a fail-safe, not a
// second, different policy.
func (p *Proxy) recordBanSignal(cred *config.CredentialConfig, modelID string, statusCode int, body []byte) {
	if p.banDecisionsExternal {
		return
	}
	if mapped, ok := statusForHealthWorker(statusCode, body); ok {
		statusCode = mapped
	}
	p.balancer.RecordResponse(cred.Name, modelID, statusCode)
}

// reportHealth forwards one outcome observation to the health worker via
// the kafka events publisher (nil-safe when disabled).
//
// reason is a short machine-readable marker for the outcome kind ("" for
// none); the health worker reads it to tell an attempt timeout apart from
// the other 408s, so it can ban on the first one instead of waiting for the
// soft-failure threshold. See attemptTimeoutReason.
//
// The status the health worker receives is the one the CLIENT was answered
// with, not the one the provider used: a provider that refuses content often
// answers 403 (Azure answers content_filter with a 403), which is the same
// status it uses for a revoked key -- and the health worker, reading only the
// status, bans the credential for a refusal every credential would make
// identically. The client was already told the truth ("The prompt was blocked
// by the provider's content policy", a 400); the worker is told the same thing.
//
// The provider's body is needed to tell the two apart, so the callers that
// have one pass it. A caller without one reports the provider's status
// unchanged -- which is the status it would have reported before.
//
// ctx is the request's own context: the 429's kind also belongs to the
// attempt that carried the 429, and the attempts live there (the spend row
// keeps one row an attempt).
//
// attempt is the number of that attempt -- the number Begin gave it when it
// was sent (0 when the outcome belongs to no attempt: a credential that
// failed before its request was sent). The kind is put on the attempt by
// that number, so the outcome and the attempt it is reported for cannot
// drift apart: the caller knows which attempt it is reporting, and the
// attempt's own status is not consulted (a provider that hides a rate limit
// in the body of a 200 is a 429 the router read out of the body, and the
// attempt's status stays the 200 the provider answered).
func (p *Proxy) reportHealth(ctx context.Context, attempt int, cred *config.CredentialConfig, model string, statusCode int, retryAfterSeconds int, body []byte, reason ...string) {
	p.reportHealthStatus(ctx, attempt, cred, model, statusCode, 0, retryAfterSeconds, body, reason...)
}

// reportHealthStatus is reportHealth with the provider's own status stated
// separately, for a caller that already answered the client with a mapped
// status: providerStatusCode 0 means "the same as statusCode". The worker
// judges the credential by statusCode (a content refusal maps to a 400
// inside), while the event keeps providerStatusCode, so an operator reading
// the topic can still see what the provider actually answered.
func (p *Proxy) reportHealthStatus(ctx context.Context, attempt int, cred *config.CredentialConfig, model string, statusCode, providerStatusCode int, retryAfterSeconds int, body []byte, reason ...string) {
	provider, credential := "", ""
	if cred != nil {
		provider, credential = string(cred.Type), cred.Name
	}
	// The 429 subtype, read here rather than at the caller: every provider
	// 429 that reaches the worker goes through this function, and the body is
	// already in hand (the same decoded copy the ban signal reads). A
	// caller-side tag would have to be repeated at eight call sites and would
	// drift the first time one of them was added.
	//
	// Recorded on the metric even when the event publisher is off: the kind is
	// what makes a 429 storm diagnosable, and a router with kafka disabled
	// still needs it in metrics. A content-policy refusal (a 403 the worker is
	// told to read as 400) is not counted here -- only the raw 429 is.
	throttleKind := ""
	if statusCode == http.StatusTooManyRequests {
		// The Retry-After header is the second signal: a body the vocabulary
		// does not cover (an HTML gateway page, a provider-specific JSON) still
		// states when the provider comes back through that header, and without
		// it such a 429 reaches the worker as "unknown" -- its ordinary
		// 30-second policy -- even when the provider said "12 hours". A body
		// that named a kind keeps it: the provider's own words beat a header a
		// gateway may have set mechanically.
		//
		// The detail carries the same promoted kind, so the attempt's history
		// and the event agree, and it masks the provider's own message for the
		// credentials whose bodies may echo one back (shouldMaskUpstreamErrors):
		// that message is published to the spend event and a durable ClickHouse
		// column, the same sinks the log masks.
		detail := upstreamerror.ClassifyThrottleDetailWithRetryAfter(
			statusCode, body, int64(retryAfterSeconds), shouldMaskUpstreamErrors(cred))
		throttleKind = detail.Kind.String()
		monitoring.ThrottleKindTotal.WithLabelValues(throttleKind, credential, model).Inc()
		// The same kind on the attempt the 429 came on, beside the provider's
		// own code and message: the spend row keeps one row an attempt, and
		// the attempt is what tells a per-minute window from a daily quota in
		// the history -- the status alone cannot, and both look the same in
		// air.attempts. The code and message matter for the recovered 429s:
		// their body is never saved, so this is the only record of what the
		// provider said.
		httputil.AttemptsFrom(ctx).Throttle(attempt, throttleKind, detail.Code, detail.Message)
	}
	if p.events == nil {
		return
	}
	if provider == "" {
		provider = "unknown"
	}
	providerStatus := statusCode
	if providerStatusCode != 0 {
		providerStatus = providerStatusCode
	}
	if mapped, ok := statusForHealthWorker(statusCode, body); ok {
		statusCode = mapped
	}
	marker := ""
	if len(reason) > 0 {
		marker = reason[0]
	}
	p.events.Report(credential, provider, model, statusCode, retryAfterSeconds, marker, providerStatus, throttleKind)
}

// statusForHealthWorker maps a provider's status onto the one the health
// worker should judge the credential by.
//
// A content-policy refusal is the request's own fault: every credential in the
// pool refuses the same content, so the credential is alive and must not be
// banned for it. The provider may say so with any status -- Azure answers
// content_filter with a 403 -- and that status is the same one it uses for a
// revoked key, which IS the credential's fault. The body tells the two apart.
//
// The mapped status is the 400 the client is answered with, and the health
// worker counts a code outside its dead and soft-fail lists towards nothing:
// a request's own fault costs the account nothing.
//
// A credential-scoped block (the session behind this one credential was
// blocked) is NOT a refusal -- a different credential answers the same request
// fine -- so it keeps the provider's status and stays bannable.
func statusForHealthWorker(statusCode int, body []byte) (int, bool) {
	if len(body) == 0 {
		return 0, false
	}
	// Any status may carry a refusal: the provider's own status is not
	// evidence either way -- Azure answers content_filter with a 403, an
	// aggregator forwards the upstream provider's numeric code verbatim, and a
	// provider that states the failure in its own message may answer 500. The
	// BODY is what says what happened, so the status is not a gate here.
	//
	// Two statuses are left alone. A 401 is the provider refusing the
	// credential itself ("invalid subscription key"): a refusal must not
	// unban it, because the ban is the right answer there. A 429 is the
	// account's own rate limit, which the worker bans the account for on
	// purpose.
	if statusCode == http.StatusUnauthorized || statusCode == http.StatusTooManyRequests {
		return 0, false
	}
	if !upstreamerror.IsContentPolicyRefusal(body) {
		return 0, false
	}
	return http.StatusBadRequest, true
}
