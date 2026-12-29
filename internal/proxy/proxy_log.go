package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	promanutils "github.com/mixaill76/auto_ai_router/internal/converter/proman/utils"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/spendlog"
	"github.com/mixaill76/auto_ai_router/internal/logger"
	"github.com/mixaill76/auto_ai_router/internal/security"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
	"github.com/mixaill76/auto_ai_router/internal/utils"
)

// ==================== Unified error logging ====================

// logUpstreamError emits the unified ERROR record for a failed upstream request.
// Every final provider failure must go through this helper so that a single ERROR
// line contains everything needed for debugging:
// error_code, credential (+provider), model, response_body.
// extra accepts additional context pairs (request_id, url, error, ...).
func (p *Proxy) logUpstreamError(ctx context.Context, msg string, errorCode int, cred *config.CredentialConfig, modelID string, responseBody []byte, extra ...any) {
	p.logUpstreamErrorWithRetryAfter(ctx, msg, errorCode, cred, modelID, responseBody, 0, extra...)
}

// logUpstreamErrorWithRetryAfter is logUpstreamError for a caller that still
// has the upstream's Retry-After: the 429's kind is read with it, so the ERROR
// line names the same kind the worker received. Without the header the log
// would say "unknown" for a body that only an HTML gateway page explains, while
// the event carries the kind the header stated -- the two records of one request
// disagreeing is exactly what makes a 429 storm hard to read.
func (p *Proxy) logUpstreamErrorWithRetryAfter(ctx context.Context, msg string, errorCode int, cred *config.CredentialConfig, modelID string, responseBody []byte, retryAfterSeconds int, extra ...any) {
	args := make([]any, 0, 12+len(extra))
	args = append(args, "error_code", errorCode)
	if cred != nil {
		args = append(args, "credential", cred.Name, "provider", string(cred.Type))
	}
	args = append(args, "model", modelID)
	// The 429 subtype, on the ERROR line itself: this is the one level that
	// survives the production logging_level: error, so a per-request record
	// of the kind has to ride along here rather than on a Warn/Info line.
	// The metric (reportHealth) answers "how many of each kind"; this answers
	// "which kind did THIS request end on", with the credential and model
	// already on the same line.
	if errorCode == http.StatusTooManyRequests {
		kind := upstreamerror.ClassifyThrottleWithRetryAfter(errorCode, responseBody, int64(retryAfterSeconds))
		args = append(args, "throttle_kind", kind.String())
	}
	if len(responseBody) > 0 {
		args = appendResponseBodyForLogs(args, cred, string(responseBody))
	}
	args = append(args, extra...)
	p.logger.ErrorContext(ctx, msg, args...)
}

// appendResponseBodyForLogs restores the body for providers whose error text
// is safe to log verbatim and masks it for the ones that are not
// (shouldMaskUpstreamErrors: CometAPI, ProMan — their error bodies have been
// seen to echo back the caller's own credential). A regression briefly made
// every caller of this always redact the body to a bare byte count
// regardless of cred, which defeated this unified error logger's own stated
// purpose ("everything needed for debugging").
func appendResponseBodyForLogs(args []any, cred *config.CredentialConfig, body string) []any {
	if shouldMaskUpstreamErrors(cred) {
		return append(args,
			"response_body_masked", true,
			"response_body", security.RedactBodyForLog(body),
		)
	}
	return append(args, "response_body", logger.TruncateLongFields(body, 500))
}

// stops returns the request's stop sink, creating it on demand so nil-safe
// callers (a context built in a test, a WebSocket turn) never have to check.
func (logCtx *RequestLogContext) stops() *stopinfo.Sink {
	if logCtx == nil {
		return nil
	}
	if logCtx.stopSink == nil {
		logCtx.stopSink = stopinfo.New()
	}
	return logCtx.stopSink
}

// errorMessageForLog prevents a captured provider body from escaping through
// the long-lived spend event/metadata's error_message copy. Preserve internal
// diagnostics when there was no provider body; classify provider failures from
// the body using the allowlisted classifier so reflected free text never reaches this sink.
func errorMessageForLog(logCtx *RequestLogContext) string {
	// The classifier reads the UNTRUNCATED copy -- the same one the status came
	// from. ErrorBodyRaw is bounded for the log, and that bound cuts a large
	// provider event mid-string, leaving JSON that does not parse; classifying
	// the truncated copy logged a generic-but-status-appropriate message while
	// the client's status came from the full body, so the two disagreed and the
	// specific detail (a param, a sub-code) was lost.
	if payload := streamErrorPayloadForClassification(logCtx); payload != "" {
		return classifiedErrorMessage(logCtx.HTTPStatus, []byte(payload))
	}
	return logCtx.ErrorMsg
}

func shouldMaskUpstreamErrors(cred *config.CredentialConfig) bool {
	return isCometAPICredential(cred) || promanutils.IsCredential(cred)
}

func isCometAPICredential(cred *config.CredentialConfig) bool {
	if cred == nil {
		return false
	}
	if cred.Type == config.ProviderTypeCometAPI {
		return true
	}
	name := strings.ToLower(cred.Name)
	return isProviderHost(cred.BaseURL, "cometapi.com") ||
		strings.Contains(name, "cometapi") ||
		strings.Contains(name, "comet-api")
}

// isDeepSeekModel reports whether modelID identifies a DeepSeek model,
// regardless of which OpenAI-compatible backend it's reached through —
// vendor-prefixed ("deepseek/deepseek-v4-flash-0731" on OpenRouter),
// policy-aliased ("policy/deepseek-v4-flash-0731-ateam" on Requesty),
// differently-cased ("deepseek-ai/DeepSeek-V4-Flash-0731" on DeepInfra), or
// a plain client-facing alias ("deepseek-v4-flash-0731"). The "developer"
// role rejection this gates has only been confirmed reproduced for
// DeepSeek; other models reached through the same generic OpenAI-compatible
// credentials are left untouched until confirmed to need it too.
func isDeepSeekModel(modelID string) bool {
	return strings.Contains(strings.ToLower(modelID), "deepseek")
}

func isProviderHost(rawBaseURL, domain string) bool {
	baseURL := strings.TrimSpace(rawBaseURL)
	domain = strings.TrimSuffix(strings.ToLower(strings.TrimSpace(domain)), ".")
	if baseURL == "" || domain == "" {
		return false
	}
	u, err := url.Parse(baseURL)
	if err != nil || u.Hostname() == "" {
		u, err = url.Parse("https://" + baseURL)
		if err != nil {
			return false
		}
	}
	host := strings.TrimSuffix(strings.ToLower(u.Hostname()), ".")
	return host == domain || strings.HasSuffix(host, "."+domain)
}

// logStreamHandlerError logs a streaming handler failure. Client disconnects are
// expected during normal operation and go to DEBUG; real failures go to ERROR.
func (p *Proxy) logStreamHandlerError(ctx context.Context, msg string, err error, extra ...any) {
	args := append([]any{"error", err}, extra...)
	if isClientDisconnectError(err) {
		p.logger.DebugContext(ctx, msg+" (client disconnected)", args...)
		return
	}
	p.logger.ErrorContext(ctx, msg, args...)
}

// logTransformedResponse logs a transformed response at debug level
func (p *Proxy) logTransformedResponse(ctx context.Context, credName, providerName string, body []byte) {
	if p.logger.Enabled(ctx, slog.LevelDebug) {
		p.logger.DebugContext(ctx, "Transformed response to OpenAI format",
			"credential", credName,
			"provider", providerName,
			"body", logger.TruncateLongFields(string(body), 500),
		)
	}
}

// dbUnavailableRetryAfterSeconds is the Retry-After hint sent to clients when
// LiteLLM DB is unreachable during auth. Kept short and fail-fast: AIR never
// blocks the request waiting on the DB, it just tells the client when to try
// again. Independent of litellm_db.health_check_interval — a fixed floor is
// simpler to reason about than deriving it from the pool's reconnect backoff.
const dbUnavailableRetryAfterSeconds = "5"

// ==================== LiteLLM DB Integration ====================
// handleLiteLLMAuthError handles a LiteLLM DB auth error: it always writes a
// client response and updates logCtx (Status/HTTPStatus/ErrorMsg) to match,
// so the access log and the actual response sent never disagree.
func (p *Proxy) handleLiteLLMAuthError(ctx context.Context, w http.ResponseWriter, logCtx *RequestLogContext, err error, token string) {
	logCtx.Status = "failure"

	// Connection failure means AIR cannot confirm or deny the key - fail closed
	// with 503, not 401. A 401 here would tell a client with a perfectly valid
	// key that its credentials are bad; 503+Retry-After correctly signals a
	// transient dependency outage that well-behaved clients retry on.
	if errors.Is(err, litellmdb.ErrConnectionFailed) {
		logCtx.HTTPStatus = http.StatusServiceUnavailable
		logCtx.ErrorMsg = "LiteLLM DB unavailable"
		p.logger.ErrorContext(ctx, "LiteLLM DB unavailable during auth",
			"error_code", http.StatusServiceUnavailable,
			"token_prefix", security.MaskAPIKey(token))
		w.Header().Set("Retry-After", dbUnavailableRetryAfterSeconds)
		WriteErrorServiceUnavailable(w, "Authentication service temporarily unavailable, please retry")
		return
	}

	// Map error types to HTTP status and message
	errorMap := map[error]struct {
		status  int
		message string
		logMsg  string
	}{
		litellmdb.ErrTokenNotFound:  {http.StatusUnauthorized, "Invalid token", "Token not found"},
		litellmdb.ErrTokenBlocked:   {http.StatusForbidden, "Token blocked", "Token blocked"},
		litellmdb.ErrTeamBlocked:    {http.StatusForbidden, "Team blocked", "Team blocked"},
		litellmdb.ErrTokenExpired:   {http.StatusUnauthorized, "Token expired", "Token expired"},
		litellmdb.ErrBudgetExceeded: {http.StatusPaymentRequired, "Budget exceeded", "Budget exceeded"},
		litellmdb.ErrBudgetWindowUnsupported: {
			http.StatusServiceUnavailable, "Key budget window not supported", "Key budget window not supported",
		},
	}

	// Check for known auth errors — client-side issues (bad/blocked/expired token,
	// budget), not service failures, so they are logged at WARN.
	for errType, info := range errorMap {
		if errors.Is(err, errType) {
			logCtx.HTTPStatus = info.status
			logCtx.ErrorMsg = "LiteLLM auth validation failed: " + info.logMsg
			message := info.message
			args := []any{"error_code", info.status, "token_prefix", security.MaskAPIKey(token)}
			if refusal, ok := dbmodels.AsBudgetExceeded(err); ok {
				message = budgetExceededMessage(refusal.Level, refusal.Window)
				args = append(args, "budget_level", string(refusal.Level))
				if refusal.Window != "" {
					args = append(args, "budget_window", refusal.Window)
				}
			}
			p.logger.WarnContext(ctx, info.logMsg, args...)
			switch info.status {
			case http.StatusForbidden:
				WriteErrorForbidden(w, message)
			case http.StatusPaymentRequired:
				WriteErrorPaymentRequired(w, message)
			case http.StatusServiceUnavailable:
				WriteErrorServiceUnavailable(w, message)
			default:
				WriteErrorUnauthorized(w, message)
			}
			return
		}
	}

	// Unknown error — unexpected server-side failure, keep at ERROR
	logCtx.HTTPStatus = http.StatusInternalServerError
	logCtx.ErrorMsg = "LiteLLM auth validation failed"
	p.logger.ErrorContext(ctx, "Auth error",
		"error_code", http.StatusInternalServerError,
		"error", err,
		"token_prefix", security.MaskAPIKey(token))
	WriteErrorInternal(w, "Internal Server Error")
}

// litellmCallType translates an AIR request path into the LiteLLM call_type.
// The single source of truth for the route table is the spendlog package.
func litellmCallType(path string) string {
	return spendlog.LiteLLMCallTypeForPath(path)
}

// isUnstartedClientAbort reports whether this request ended because the client
// left before the provider produced any usage, so the prompt-token count is a
// local estimate rather than provider-reported consumption.
//
// Three conditions together, each narrowing the rule:
//   - the client aborted (499): a completed request has real numbers;
//   - the provider never reported usage: a 499 after the provider answered has
//     a genuine usage object, and those tokens really were consumed;
//   - nothing was produced on the output side: a stream that delivered an answer
//     was served from that input, so the input stays billable even without a
//     usage object.
//
// The output check covers every output-side counter, not just text completion:
// audio, generated images, reasoning and billed web-search calls all mean the
// provider did work whose input must be paid for. Checking completion alone
// would exempt an aborted audio or image stream that produced less text than
// the accumulator could see.
func isUnstartedClientAbort(logCtx *RequestLogContext) bool {
	if logCtx == nil || logCtx.TokenUsage == nil {
		return false
	}
	if logCtx.HTTPStatus != StatusClientClosedRequest {
		return false
	}
	if logCtx.UsageSource == "provider" {
		return false
	}
	usage := logCtx.TokenUsage
	if usage.CompletionTokens > 0 ||
		usage.AudioOutputTokens > 0 ||
		usage.OutputImageTokens > 0 ||
		usage.ReasoningTokens > 0 ||
		usage.WebSearchRequests > 0 ||
		usage.ImageCount > 0 ||
		!usage.ImageToolTokens.IsZero() {
		return false
	}
	return usage.PromptTokens > 0
}

// refusalBillingCredentialTypes are the credential types whose refusals follow
// Anthropic's refusal billing: the ones that reach Claude itself -- Anthropic's
// pricing page says its rules "apply on every platform", Claude on Bedrock,
// Google Cloud and Microsoft Foundry (an anthropic credential) included -- and
// another AIR relaying one (air, proxy). Aggregators and OpenAI-compatible
// providers bill on their own terms, and a finish_reason "refusal" from one of
// them says nothing about Anthropic's billing.
var refusalBillingCredentialTypes = map[config.ProviderType]bool{
	config.ProviderTypeAnthropic: true,
	config.ProviderTypeBedrock:   true,
	config.ProviderTypeVertexAI:  true,
	config.ProviderTypeAIR:       true,
	config.ProviderTypeProxy:     true,
}

// isUnbilledRefusal reports whether the request ended in a refusal Anthropic
// does not bill (anthropicconv.UnbilledRefusal). The stop reason and category
// come from the provider's own stream, or, behind another AIR, from the public
// refusal text or details it relays (see stopinfo; a category it cannot name
// is never taken for a null one). Output is checked as in
// isUnstartedClientAbort: any output-side counter means the refusal is billed.
func isUnbilledRefusal(logCtx *RequestLogContext, usage *converter.TokenUsage) bool {
	if logCtx == nil || usage == nil || logCtx.Credential == nil || !refusalBillingCredentialTypes[logCtx.Credential.Type] {
		return false
	}
	stops := logCtx.stops().Snapshot()
	producedOutput := usage.CompletionTokens > 0 ||
		usage.AudioOutputTokens > 0 ||
		usage.OutputImageTokens > 0 ||
		usage.ReasoningTokens > 0 ||
		usage.WebSearchRequests > 0 ||
		usage.ImageCount > 0
	return anthropicconv.UnbilledRefusal(stops.ProviderStopReason, stops.StopCategory, producedOutput)
}

// prepareBillableUsage applies to usage the corrections the spend log makes
// before pricing a request: the image count and per-image pricing inputs, the
// request's web search context size, and normalization.
func (logCtx *RequestLogContext) prepareBillableUsage(usage *converter.TokenUsage, status string) {
	logCtx.finalizeImageUsage(usage, status)
	logCtx.applyWebSearchUsageDefaults(usage, status)
	usage.Normalize()
}

// priceUsage prices prepared usage the way the spend log bills it: the
// request's billing price and the price rows it refers to, plus the key's
// margin, which a failed request pays only when something was priced. A
// request with no price is billed nothing when it used nothing, and is an
// error otherwise.
func (p *Proxy) priceUsage(logCtx *RequestLogContext, usage *converter.TokenUsage, status string) (string, *converter.TokenCosts, error) {
	priceModelID, modelPrice := p.billingModelPrice(logCtx)
	if isUnbilledRefusal(logCtx, usage) {
		// Anthropic reports a refusal's full usage but does not bill it; neither
		// does the router (no cost, no margin). The tokens stay in the row.
		return priceModelID, &converter.TokenCosts{}, nil
	}
	var tokenCosts *converter.TokenCosts
	if modelPrice == nil {
		// No price and nothing was ever billable (e.g. rejected before any
		// provider was contacted, such as the "no credentials available" 429
		// path in selectCredentialForModel) — write a $0 audit row instead of
		// dropping it silently. Only fail closed when real usage exists that
		// we can't price, which is the actual billing-integrity risk.
		if !usage.IsZero() {
			return priceModelID, nil, fmt.Errorf("model price unavailable for %q", priceModelID)
		}
		tokenCosts = &converter.TokenCosts{}
	} else {
		tokenCosts = modelPrice.CalculateCostsWithResolver(usage, p.billingPriceResolver(logCtx))
		if tokenCosts == nil {
			return priceModelID, nil, fmt.Errorf("cost calculation failed for %q", priceModelID)
		}
		if tokenCosts.ImageGenerationToolCost == 0 {
			// The rows looked up last priced nothing.
			logCtx.ToolPriceModelID, logCtx.ToolPriceWindow = "", ""
		}
		p.warnUnpricedImageTool(logCtx, priceModelID, modelPrice.ImageGenerationToolModel, usage, tokenCosts)
	}
	// LiteLLM bills a fixed margin only on priced responses; AIR also writes
	// $0 audit rows for failed requests, which must not be charged the fee.
	if tokenCosts.TotalCost > 0 || status == "success" {
		logCtx.applyCostMargin(tokenCosts)
	}
	return priceModelID, tokenCosts, nil
}

// logSpendToLiteLLMDB logs request to LiteLLM_SpendLogs table and, if enabled,
// publishes an expanded copy of the same event to Kafka for ClickHouse
// analytics (internal/kafkalog). The two write-paths are independent: either
// can be enabled/disabled on its own (see litellm_db.disable_spend_logs_write
// and kafka.enabled). Pricing and Postgres write errors are returned; Kafka
// publish failures are logged but never affect the caller.
func (p *Proxy) logSpendToLiteLLMDB(logCtx *RequestLogContext) error {
	litellmEnabled := p.postgresSpendTrackingEnabled()
	kafkaEnabled := p.kafkaLog != nil && p.kafkaLog.IsEnabled()
	rawBodyLogEnabled := p.rawBodyLog != nil && p.rawBodyLog.IsEnabled()
	// The router-response path is independent of the spend log: it answers
	// "what did this key get", not "what did it cost", and an operator may
	// want it on a router that publishes no spend log at all (a
	// non-billing deployment, or one whose spend log is disabled). So it
	// keeps the function alive on its own -- otherwise it would silently
	// publish nothing whenever the spend path happens to be off.
	routerResponseEnabled := p.routerResponsesEnabled
	if !litellmEnabled && !kafkaEnabled && !routerResponseEnabled {
		return nil
	}
	if logCtx == nil || logCtx.Credential == nil || logCtx.Request == nil {
		return nil
	}

	// Write once, from inside -- but only after the request is known to be
	// loggable at all. The guard used to be set before these checks, so a call
	// with no credential would set it and return, and a later legitimate call
	// for the same request would find it set and write nothing: a request
	// silently missing from the spend log, with no error anywhere. No caller
	// passes a credential-less request today, which is exactly why the ordering
	// has to be right before one does.
	//
	// The callers also arrange "exactly once" themselves, by setting Logged
	// around the call (some before, some after). That makes it a property of
	// their discipline rather than of this function: a second call used to reach
	// the sinks again, and no duplicate row appeared only because request_id is
	// the table's primary key and the insert is collision-safe -- the database
	// was doing the deduplication this guard now does in memory. The Kafka
	// events have no such key and stayed exposed to a repeat.
	if logCtx.spendRowWritten {
		return nil
	}
	logCtx.spendRowWritten = true

	// Marks entry into the logging path itself, used below to compute the
	// Kafka event's overhead_ms as the cost of this function (cost lookup +
	// metadata/event building), distinct from duration_ms (full request
	// lifetime) — see logSpendToKafka call below.
	spendLogFnStart := time.Now()

	// Capture the outcome -- status and the class derived from it -- exactly
	// once, before any sink runs. Every sink below describes the same logical
	// request and takes this value, so they cannot disagree; each used to read
	// logCtx.HTTPStatus for itself, which made agreement a property of the
	// current call graph rather than of the code. Because the class travels with
	// the status it came from, the row is self-describing: re-deriving the class
	// from the http_status it records always returns the class it records.
	outcome := logCtx.newSpendOutcome()
	// Publish it for the OTel span (annotateRequestSpan), which runs after this
	// and used to derive the same class a fifth time. One derivation per
	// request, one value everywhere it is reported.
	logCtx.spendErrorClass = outcome.errorClass
	logCtx.spendErrorClassSet = true

	// Fallback to request ID if session ID not provided
	if logCtx.SessionID == "" {
		logCtx.SessionID = logCtx.RequestID
	}

	// Build model_id as credential.name:model_name
	// For proxy credentials, use the actual upstream credential name if available
	credName := logCtx.Credential.Name
	if logCtx.ActualCredentialName != "" {
		credName = logCtx.ActualCredentialName
	}
	modelIDFormatted := credName + ":" + logCtx.ModelID
	hashedToken := litellmdb.HashToken(logCtx.Token)

	// Extract user info from tokenInfo (or use empty strings as fallback)
	var userID, teamID, organizationID string
	var payer dbmodels.Payer
	if logCtx.TokenInfo != nil {
		userID = logCtx.TokenInfo.UserID
		teamID = logCtx.TokenInfo.TeamID
		organizationID = logCtx.TokenInfo.OrganizationID
		payer = logCtx.TokenInfo.Payer
	}
	// billingTeamID captures the token's real team assignment before the
	// credential-name substitution below. That substitution exists only to
	// attribute spend logs/Kafka/DailyTeamSpend by provider credential on
	// billing-aggregator instances; it must never make aggregateSpendUpdates
	// think a personal key belongs to a real, billable team.
	billingTeamID := teamID
	if teamID == "" && p.credentialNameAsTeamID {
		teamID = credName
	}

	// LiteLLM's end_user is the caller-supplied end-user identifier. AIR reads it
	// from identity headers only (see endUserHeaders): the *-Email headers set by
	// OpenWebUI/AirClaw or AIR's own X-AIR-User-Email. The key owner's email must
	// NOT be used as a fallback: LiteLLM leaves end_user empty for such traffic, and
	// substituting the email would fabricate EndUserTable/DailyEndUserSpend
	// rows that have no counterpart in the primary accounting.
	endUser := extractEndUser(logCtx.Request)
	// LiteLLM's user_header_mappings (role internal_user) names the person behind a
	// shared service key, so SpendLogs and DailyUserSpend follow that person. The
	// header is honoured only for ownerless service keys (no user_id): the identity
	// headers are not authenticated, and on a key that has an owner they would let
	// its holder bill any other user (LiteLLM_UserTable, team/org member spend) while
	// budget checks keep reading the key's own user. An empty user_id is the marker,
	// not metadata.service_account_id: personal keys carry service_account_id too,
	// whereas the shared keys fronted by OpenWebUI/AirClaw are exactly the ones with
	// no owner, and those are the only callers that need to name the person.
	userIDFromHeader := false
	if userID == "" {
		if headerUserID := extractUserID(logCtx.Request); headerUserID != "" {
			userID = headerUserID
			userIDFromHeader = true
		}
	}

	// Extract domain from targetURL for APIBase (e.g., "https://api.openai.com/..." -> "api.openai.com")
	apiBase := "auto_ai_router"
	if logCtx.TargetURL != "" {
		if u, err := url.Parse(logCtx.TargetURL); err == nil && u.Host != "" {
			apiBase = u.Host
		}
	}

	// Determine final status if not explicitly set
	status := logCtx.finalStatus()

	// Ensure TokenUsage is not nil to prevent nil pointer dereference
	if logCtx.TokenUsage == nil {
		logCtx.TokenUsage = &converter.TokenUsage{}
	}
	logCtx.prepareBillableUsage(logCtx.TokenUsage, status)

	// A request the provider never started answering must not be billed for its
	// input. When a client disconnects before the provider sends a single token,
	// no usage object exists, so the prompt-token count is a local tokenizer
	// estimate of the request body — and because nothing reports a cache split,
	// the whole estimate is charged at the uncached input rate. On DeepSeek that
	// is ~21x the cache-read rate, while its successful traffic runs at 91-97%
	// cache hits: the estimate alone inflated one key by ~1.2k USD in October.
	//
	// The condition is deliberately narrow, so real consumption stays billed:
	// the request ended as a client abort (499) AND the provider never reported
	// any usage (UsageSource is not "provider") AND the whole usage is the
	// prompt-side estimate with no completion. A 499 that already carries
	// provider-reported usage — the provider did answer, then the client left —
	// keeps its numbers.
	if isUnstartedClientAbort(logCtx) {
		p.logger.DebugContext(logCtx.Context(), "Not billing input for a request the provider never started",
			"request_id", logCtx.RequestID,
			"estimated_prompt_tokens", logCtx.TokenUsage.PromptTokens,
			"model", logCtx.ModelID,
		)
		logCtx.TokenUsage.PromptTokens = 0
		logCtx.TokenUsage.Normalize()
	}

	// What the router ANSWERED, published to its own topic (see
	// KafkaRouterResponsesConfig). Unlike the raw bodies above, this is not
	// failures-only and not an error-debugging aid: it is the answer the
	// client received, kept so an operator can reconcile what a key got
	// against what it was billed for.
	//
	// It is published BEFORE the cost is resolved, deliberately. The cost
	// resolution below fails closed when a model's price is missing (it
	// returns an error and the spend row is dropped) -- and a router that
	// cannot price a model must still be able to say what that model
	// answered. Publishing after would make this stream depend on the
	// billing configuration, which has nothing to do with it.
	//
	// The body itself was captured (and masked) at the point the response
	// was produced -- see captureRouterResponse -- so nothing here has to
	// parse it again.
	if p.routerResponsesEnabled && !logCtx.IsProxyRequest && logCtx.moderationObservation == nil && logCtx.RouterResponseBody != "" {
		p.logRouterResponseToKafka(logCtx, outcome, utils.NowUTC())
	}

	logSpendCtx := logCtx.Context()
	priceModelID, tokenCosts, err := p.priceUsage(logCtx, logCtx.TokenUsage, status)
	if err != nil {
		return err
	}
	cost := tokenCosts.TotalCost
	// Record the client-billed cost so the response path can surface it as
	// X-Total-Cost — but only for organizations that opted in (see
	// setResponseCostHeader, which re-checks the mode). Set even for a $0 row: a
	// free or unpriced-but-zero request is still "known".
	logCtx.responseCostUSD = cost
	logCtx.responseCostKnown = true
	// The full breakdown is only needed for the breakdown mode; marshal it once,
	// here, from the same map the spend metadata carries so the two never drift.
	if logCtx.OrganizationPolicy.ReturnsCostBreakdown() {
		if encoded, err := json.Marshal(costBreakdownMap(tokenCosts)); err == nil {
			logCtx.responseCostBreakdown = encoded
		}
	}
	p.logger.DebugContext(logSpendCtx, "Calculated cost for model",
		"model_name", priceModelID,
		"cost", cost,
		"prompt_tokens", logCtx.TokenUsage.PromptTokens,
		"completion_tokens", logCtx.TokenUsage.CompletionTokens)

	// Settle any Redis budget reservation / TPM usage against the real cost.
	// Guarded so it runs exactly once even though a defer safety-net may also call it.
	p.reconcileBudgetAndRateLimits(logCtx, cost)

	customLLMProvider := strings.Replace(string(logCtx.Credential.Type), "-", "_", 1)
	if customLLMProvider == "proxy" {
		customLLMProvider = string(config.ProviderTypeOpenAI)
	}

	endTime := utils.NowUTC()

	// Publish to Kafka *before* building/inserting the Postgres row (not
	// after) so a queue-full failure can be flagged in the same row's
	// metadata at insert time, instead of needing a separate update later —
	// see buildMetadata's kafkaFallbackReason parameter below.
	var kafkaFallbackReason string
	if kafkaEnabled && !logCtx.IsProxyRequest {
		// Deliberately distinct from the Postgres metadata's overheadMs (which
		// measures full elapsed time since the request started, near-identical
		// to duration_ms): kafkaOverheadMs measures only the cost of this
		// logging function itself, matching the ТЗ's intent for overhead_ms to
		// be a small, separate figure from duration_ms.
		kafkaOverheadMs := float64(time.Since(spendLogFnStart).Microseconds()) / 1000.0
		if err := p.logSpendToKafka(logCtx, credName, modelIDFormatted, hashedToken,
			userID, teamID, organizationID, endUser, apiBase, outcome,
			cost, tokenCosts, kafkaOverheadMs, endTime); err != nil {
			if errors.Is(err, kafkalog.ErrQueueFull) {
				kafkaFallbackReason = "queue_full"
			} else {
				kafkaFallbackReason = "publish_error"
			}
		}
	}

	// Raw request/response bodies are supplementary debugging data, never
	// published for the proxy/chain-audit traffic excluded above. By default
	// (StoreOnlyErrors=true) they're also failures-only; an operator can set
	// kafka.raw_bodies.store_only_errors=false to capture every request,
	// which only makes sense once StoreRawBody is also on (see
	// buildRawBodyEvent) -- otherwise a success row would carry nothing
	// but identifying fields.
	if rawBodyLogEnabled && !logCtx.IsProxyRequest && (status == "failure" || !p.rawBodyStoreOnlyErrors || logCtx.scopedBodyActive(endTime, outcome)) {
		p.logRawBodyToKafka(logCtx, outcome, endTime)
	}

	// Build metadata with usage, cost breakdown, requester IP, and optional error
	requesterIP := getClientIP(logCtx.Request)
	overheadMs := float64(time.Since(logCtx.StartTime).Microseconds()) / 1000.0
	upstreamSendDelayMs := 0.0
	if !logCtx.UpstreamSendTime.IsZero() {
		upstreamSendDelayMs = float64(logCtx.UpstreamSendTime.Sub(logCtx.StartTime).Microseconds()) / 1000.0
	}
	stops := logCtx.stops().Snapshot()
	metadata := buildMetadata(hashedToken, logCtx.TokenInfo, errorMessageForLog(logCtx), outcome.httpStatus, logCtx.TokenUsage, requesterIP, tokenCosts, logCtx.ModelID, overheadMs, upstreamSendDelayMs, kafkaFallbackReason, outcome.errorClass, spendStopInfo{
		reason:          stops.ProviderStopReason,
		category:        stops.StopCategory,
		unbilledRefusal: isUnbilledRefusal(logCtx, logCtx.TokenUsage),
	})
	metadata = addAIRSpendMetadata(metadata, logCtx.EventID, logCtx.ClientResponseID, logCtx.IsProxyRequest, logCtx.ModelID, logCtx.PublicModelID, logCtx.billingPriceModelID)
	metadata = addRequestSpendMetadata(metadata, logCtx)
	metadata = addOrganizationPolicySpendMetadata(metadata, logCtx)

	var completionStartTime *time.Time
	if logCtx.StreamOutcome == "" && logCtx.CompletionStartTime.IsZero() {
		// Only requests that never streamed qualify for the definitional
		// fill: a non-streaming response delivers its first (and only) token
		// when the response completes, so TTFT equals total latency. Real
		// streaming paths (including the simulated force_stream_for_ttft
		// reassembly) always stamp StreamOutcome — "completed", "stream_error"
		// or "client_aborted" — by the time the log runs, so a stream that
		// died before its first token, only carried keep-alives, or exhausted
		// the TTFT detector budget keeps its honest null instead of a fake
		// ttft_ms = duration_ms mixed into the same column as real TTFT
		// measurements.
		logCtx.CompletionStartTime = endTime
	}
	if !logCtx.CompletionStartTime.IsZero() {
		// The spend queue can outlive the request. A pointer to the field
		// would keep the whole context, including its body scan, alive.
		stamp := logCtx.CompletionStartTime
		completionStartTime = &stamp
	}

	var pgErr error
	if litellmEnabled {
		pgErr = p.LiteLLMDB.LogSpend(&litellmdb.SpendLogEntry{
			RequestID:           logCtx.spendRequestID(),
			AirEventID:          logCtx.EventID,
			StartTime:           logCtx.StartTime,
			EndTime:             endTime,
			CompletionStartTime: completionStartTime,
			CallType:            litellmCallType(logCtx.Request.URL.Path),
			APIBase:             apiBase,
			Model:               logCtx.ModelID,           // Model name
			ModelID:             modelIDFormatted,         // credential.name:model_name
			ModelGroup:          logCtx.spendModelGroup(), // Model name the client asked for
			CustomLLMProvider:   customLLMProvider,        // Provider type as string
			PromptTokens:        logCtx.TokenUsage.PromptTokens,
			CompletionTokens:    logCtx.TokenUsage.CompletionTokens,
			TotalTokens:         logCtx.TokenUsage.Total(),
			Metadata:            metadata,
			Spend:               cost, // Calculated cost based on model pricing and token usage
			APIKey:              hashedToken,
			UserID:              userID,
			TeamID:              teamID,
			BillingTeamID:       billingTeamID,
			OrganizationID:      organizationID,
			Payer:               payer,
			UserIDFromHeader:    userIDFromHeader,
			EndUser:             endUser,
			RequesterIP:         requesterIP,
			Status:              status,
			SessionID:           logCtx.SessionID,
			SkipAccounting:      logCtx.IsProxyRequest,
		})
	}

	return pgErr
}
