package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/security"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
	"go.opentelemetry.io/otel/trace"
)

// milliseconds is d in whole milliseconds, nil for nil.
func milliseconds(d *time.Duration) *int64 {
	if d == nil {
		return nil
	}
	ms := d.Milliseconds()
	return &ms
}

// spendAttempts is the request's attempts as the spend event carries them.
func spendAttempts(list []httputil.Attempt) []kafkalog.Attempt {
	if len(list) == 0 {
		return nil
	}
	out := make([]kafkalog.Attempt, 0, len(list))
	for _, at := range list {
		out = append(out, kafkalog.Attempt{
			Credential:        at.Credential,
			Exit:              at.Exit,
			Kind:              at.Kind,
			RetryReason:       at.RetryReason,
			HTTPStatus:        at.Status,
			UpstreamRequestID: at.UpstreamRequestID,
			ErrorType:         at.ErrorType,
			ErrorMessage:      at.ErrorMessage,
			ThrottleKind:      at.ThrottleKind,
			ThrottleCode:      at.ThrottleCode,
			ThrottleMessage:   at.ThrottleMessage,
			StartTime:         at.Began.UTC(),
			DurationMs:        at.Duration.Milliseconds(),
			TTFBMs:            milliseconds(at.TTFB),
			ConnReused:        at.Reused,
			IsFinal:           at.IsFinal,
		})
	}
	return out
}

// traceID is the id of the trace that ctx's span belongs to, "" without one.
func traceID(ctx context.Context) string {
	if sc := trace.SpanContextFromContext(ctx); sc.IsValid() {
		return sc.TraceID().String()
	}
	return ""
}

// logSpendToKafka publishes an expanded copy of the spend entry to Kafka
// (internal/kafkalog) for downstream ClickHouse analytics. Best-effort in the
// sense that Kafka availability never affects request processing or blocks
// the caller beyond kafkalog's own bounded wait (kafkalog.Manager.IsHealthy
// reflects broker connectivity independently, see
// auto_ai_router_kafka_spend_log_tz.md section 6) — but the returned error is
// still surfaced to the caller (logSpendToLiteLLMDB) so a queue-full failure
// can be flagged on the request's Postgres row for later re-send, instead of
// being silently dropped.
func (p *Proxy) logSpendToKafka(
	logCtx *RequestLogContext,
	credName, modelIDFormatted, hashedToken string,
	userID, teamID, organizationID, endUser, apiBase string,
	outcome spendOutcome,
	cost float64,
	tokenCosts *converter.TokenCosts,
	overheadMs float64,
	endTime time.Time,
) error {
	event := p.buildKafkaSpendEvent(logCtx, credName, modelIDFormatted, hashedToken,
		userID, teamID, organizationID, endUser, apiBase, outcome,
		cost, tokenCosts, overheadMs, endTime)

	if err := p.kafkaLog.LogSpend(event); err != nil {
		p.logger.WarnContext(logCtx.Context(), "Failed to queue Kafka spend event",
			"error", err,
			"request_id", logCtx.RequestID,
		)
		return err
	}
	return nil
}

// spendOutcome is a request's outcome as the spend log records it, captured
// once and then handed to every sink that describes that request.
//
// It exists because status and class have to be decided together: error_class
// is a pure function of the status, so a sink that reads one and a separately
// passed other can disagree with the row it is describing even when each value
// on its own is "correct". Binding them in one value makes that impossible to
// express -- a sink cannot take the class without the status it was derived
// from, or vice versa. It also replaces the two loose parameters (status,
// errorClass) that were threaded through five signatures.
type spendOutcome struct {
	// status is the canonical success/failure string the spend row records.
	status string
	// httpStatus is the status that same row records; it is the input
	// errorClass was derived from.
	httpStatus int
	// errorClass is meaningful only for a failure.
	errorClass string
	// errorCode is the classifier's code for a failure (content_policy_violation,
	// invalid_image, invalid_model, ...), read from the provider's own body. It is
	// what tells a content-policy refusal from an ordinary bad request, which
	// errorClass cannot (both are BadRequestError).
	errorCode string
	// usageSource is where the billed usage came from: provider, estimated or
	// missing.
	usageSource string
}

// isFailure reports whether this outcome is a failure.
func (o spendOutcome) isFailure() bool { return o.status == "failure" }

// newSpendOutcome captures the request's outcome as the spend log sees it.
//
// The status is read from the same logCtx field the sinks used to read
// themselves, but here it is read once: callers and sinks share this value
// instead of each reaching back into mutable request state at their own moment.
func (logCtx *RequestLogContext) newSpendOutcome() spendOutcome {
	status := logCtx.finalStatus()
	outcome := spendOutcome{status: status, httpStatus: logCtx.HTTPStatus, usageSource: usageSourceForLog(logCtx)}
	if status == "failure" {
		outcome.errorClass = mapHTTPStatusToErrorClass(outcome.httpStatus)
		outcome.errorCode = logErrorCode(logCtx)
	}
	return outcome
}

// logErrorCode is the classifier's code for a request that failed: from the
// provider's untruncated error payload when there is one, else from the client's
// own classified message (a request rejected before any provider answered, such
// as a cached image-policy refusal).
func logErrorCode(logCtx *RequestLogContext) string {
	// The generic codes say only that the classifier recognized nothing; the
	// contract is that error_code is omitted then, not filled with a placeholder.
	if code := logCtx.errorCodeHint; code != "" && code != "invalid_request" && code != "api_error" {
		return code
	}
	payload := streamErrorPayloadForClassification(logCtx)
	if payload == "" {
		payload = logCtx.ErrorBodyRaw
	}
	code := upstreamerror.LogErrorCode(logCtx.HTTPStatus, []byte(payload))
	if code != "" && code != "invalid_request" && code != "api_error" {
		return code
	}
	// The cached image-policy refusal answers with content_policy_violation and
	// no body at all; its ErrorMsg is the classifier's own fixed text.
	if logCtx.ErrorOrigin == ErrorOriginImagePolicyCache {
		return "content_policy_violation"
	}
	if code == "invalid_request" || code == "api_error" {
		return ""
	}
	return code
}

// usageSourceForLog is where the billed usage came from. "missing" is the
// absence of any usage at all -- a provider that reported none and no estimate
// available (tiktoken off, or nothing to estimate from) -- so an answer billed
// as zero output tokens is never mistaken for one that was never counted.
func usageSourceForLog(logCtx *RequestLogContext) string {
	usage := logCtx.TokenUsage
	switch logCtx.UsageSource {
	case "provider":
		return "provider"
	case "estimated":
		// finalizeStreamingLog marks a provider-less stream "estimated" even
		// when tiktoken is off and no estimate was made; with no counts at all
		// nothing was estimated, so the source is missing, not estimated.
		if usage == nil || usage.IsZero() {
			return "missing"
		}
		return "estimated"
	case "":
		// A buffered response leaves this unset: its usage was read out of the
		// provider's own body, which is the same convention the prompt-hash
		// metric reads (see proxy.go's usageReported). Zero and unset means no
		// usage was ever obtained.
		if usage != nil && !usage.IsZero() {
			return "provider"
		}
		return "missing"
	default:
		// request_parameters and any future value pass through as they are.
		return logCtx.UsageSource
	}
}

// buildKafkaSpendEvent maps a RequestLogContext plus the values already
// computed by logSpendToLiteLLMDB (cost, tokenCosts, end time, ...) onto the
// flat kafkalog.SpendEvent schema. Credential/server metadata is broken out
// into typed fields here instead of being folded into one JSON blob, as
// decided in the ТЗ (section 4) so ClickHouse can query it directly.
func (p *Proxy) buildKafkaSpendEvent(
	logCtx *RequestLogContext,
	_, modelIDFormatted, hashedToken string,
	userID, teamID, organizationID, endUser, apiBase string,
	outcome spendOutcome,
	cost float64,
	tokenCosts *converter.TokenCosts,
	overheadMs float64,
	endTime time.Time,
) *kafkalog.SpendEvent {
	usage := logCtx.TokenUsage
	if usage == nil {
		usage = &converter.TokenUsage{}
	} else {
		normalizedUsage := *usage
		usage = normalizedUsage.Normalize()
	}

	realModel := logCtx.RealModelID
	if realModel == "" {
		realModel = logCtx.ModelID
	}

	var completionStartTime *time.Time
	var ttftMs *int64
	if !logCtx.CompletionStartTime.IsZero() {
		cst := logCtx.CompletionStartTime
		completionStartTime = &cst
		ttft := cst.Sub(logCtx.StartTime).Milliseconds()
		ttftMs = &ttft
	}

	var upstreamSendMs *int64
	if !logCtx.UpstreamSendTime.IsZero() {
		us := logCtx.UpstreamSendTime.Sub(logCtx.StartTime).Milliseconds()
		upstreamSendMs = &us
	}

	attempts := httputil.AttemptsFrom(logCtx.Context())
	var retryMs, connWaitMs, ttfbMs, exitRTTMs, exitConnectMs *int64
	var connReused *bool
	if stages, ok := attempts.Stages(logCtx.Credential.Name); ok {
		retryMs = milliseconds(&stages.Retry)
		connWaitMs = milliseconds(stages.ConnWait)
		connReused = stages.Reused
		ttfbMs = milliseconds(stages.TTFB)
		exitRTTMs = milliseconds(stages.ExitRTT)
		exitConnectMs = milliseconds(stages.ExitConnect)
	}

	var keyAlias, userAlias, teamAlias, organizationAlias string
	if logCtx.TokenInfo != nil {
		keyAlias = logCtx.TokenInfo.KeyAlias
		userAlias = logCtx.TokenInfo.UserAlias
		teamAlias = logCtx.TokenInfo.TeamAlias
		organizationAlias = logCtx.TokenInfo.OrganizationAlias
	}

	// Mirrors addOrganizationPolicySpendMetadata's own gate: a request billed
	// from the default price list (no custom pricing) names no tariff at all,
	// the same as that function leaves spend_logs_metadata's billing_profile_*
	// keys unset for it.
	var billingPriceSource, billingProfileID, billingProfileSHA256, billingProfileVersion string
	if logCtx.OrganizationPolicy.HasCustomPricing() {
		billingPriceSource = logCtx.BillingPriceSource
		billingProfileID = logCtx.BillingProfileID
		billingProfileSHA256 = logCtx.BillingProfileSHA256
		billingProfileVersion = logCtx.BillingProfileVersion
	}
	// Unlike the tariff identity above, VAT applies independently of custom
	// pricing -- it's the organization's own tax treatment, not a property
	// of a price profile -- so this is not gated on HasCustomPricing().
	vatIncluded := logCtx.OrganizationPolicy.IncludesVAT()

	event := &kafkalog.SpendEvent{
		RequestID:           logCtx.spendRequestID(),
		AirEventID:          logCtx.EventID,
		TraceID:             traceID(logCtx.Context()),
		StartTime:           logCtx.StartTime,
		EndTime:             endTime,
		CompletionStartTime: completionStartTime,
		UpstreamSendMs:      upstreamSendMs,
		RetryMs:             retryMs,
		ConnWaitMs:          connWaitMs,
		ConnReused:          connReused,
		TTFBMs:              ttfbMs,
		UpstreamAttempts:    attempts.Count(),
		Exit:                attempts.Exit(logCtx.Credential.Name),
		ExitRTTMs:           exitRTTMs,
		ExitConnectMs:       exitConnectMs,
		Attempts:            spendAttempts(attempts.List(logCtx.Credential.Name, endTime)),
		DurationMs:          endTime.Sub(logCtx.StartTime).Milliseconds(),
		TTFTMs:              ttftMs,

		CallType:     litellmCallType(logCtx.Request.URL.Path),
		APIBase:      apiBase,
		Status:       outcome.status,
		HTTPStatus:   outcome.httpStatus,
		ErrorMessage: errorMessageForLog(logCtx),

		Model:      logCtx.ModelID,
		RealModel:  realModel,
		ModelID:    modelIDFormatted,
		ModelGroup: logCtx.spendModelGroup(),

		CredentialName:                 logCtx.Credential.Name,
		CredentialType:                 string(logCtx.Credential.Type),
		CredentialBaseURL:              logCtx.Credential.BaseURL,
		CredentialIsProxyRequest:       logCtx.IsProxyRequest,
		CredentialActualCredentialName: logCtx.ActualCredentialName,
		CredentialRoutingReason:        logCtx.CredentialRoutingReason,

		ServerRouterID: p.routerID,
		ServerVersion:  p.version,
		ServerCommit:   p.commit,
		ServiceName:    p.serviceName,

		PromptTokens:              usage.PromptTokens,
		CompletionTokens:          usage.CompletionTokens,
		TotalTokens:               usage.Total(),
		AudioInputTokens:          usage.AudioInputTokens,
		AudioOutputTokens:         usage.AudioOutputTokens,
		CachedInputTokens:         usage.CachedInputTokens,
		CachedAudioInputTokens:    usage.CachedAudioInputTokens,
		CacheCreationTokens:       usage.CacheCreationTokens,
		CacheCreation5mTokens:     usage.CacheCreation5mTokens,
		CacheCreation1hTokens:     usage.CacheCreation1hTokens,
		CacheCreation12hTokens:    usage.CacheCreation12hTokens,
		CacheType:                 usage.CacheType,
		CachedOutputTokens:        usage.CachedOutputTokens,
		ReasoningTokens:           usage.ReasoningTokens,
		AcceptedPredictionTokens:  usage.AcceptedPredictionTokens,
		RejectedPredictionTokens:  usage.RejectedPredictionTokens,
		ImageCount:                usage.ImageCount,
		ImageTokens:               usage.ImageTokens,
		VideoInputTokens:          usage.VideoInputTokens,
		OutputImageTokens:         usage.OutputImageTokens,
		WebSearchRequests:         usage.WebSearchRequests,
		WebSearchContextSize:      usage.WebSearchContextSize,
		WebFetchRequests:          usage.WebFetchRequests,
		MoonshotSearchRequests:    usage.MoonshotSearchRequests,
		MoonshotSearchProRequests: usage.MoonshotSearchProRequests,
		MoonshotFetchRequests:     usage.MoonshotFetchRequests,
		DeepSeekSearchCalls:       usage.DeepSeekSearchCalls,
		DeepSeekFetchCalls:        usage.DeepSeekFetchCalls,
		DeepSeekImageSearchCalls:  usage.DeepSeekImageSearchCalls,
		XSearchCalls:              usage.XSearchCalls,
		XSearchPosts:              usage.XSearchPosts,
		XSearchProfiles:           usage.XSearchProfiles,
		CodeExecutionCalls:        usage.CodeExecutionCalls,
		AttachmentSearchCalls:     usage.AttachmentSearchCalls,
		CollectionsSearchCalls:    usage.CollectionsSearchCalls,
		MCPCalls:                  usage.MCPCalls,
		ImageToolGenerations:      usage.ImageToolGenerations,
		ImageToolEdits:            usage.ImageToolEdits,

		TotalCost: cost,

		BillingPriceSource:    billingPriceSource,
		BillingProfileID:      billingProfileID,
		BillingProfileSHA256:  billingProfileSHA256,
		BillingProfileVersion: billingProfileVersion,
		VATIncluded:           vatIncluded,

		APIKeyHash:        hashedToken,
		UserID:            userID,
		TeamID:            teamID,
		OrganizationID:    organizationID,
		EndUser:           endUser,
		KeyAlias:          keyAlias,
		UserAlias:         userAlias,
		TeamAlias:         teamAlias,
		OrganizationAlias: organizationAlias,

		RequesterIP: getClientIP(logCtx.Request),
		UserAgent:   getClientUserAgent(logCtx.Request),
		SessionID:   logCtx.SessionID,
		OverheadMs:  overheadMs,

		CacheEligibilitySource: logCtx.CacheEligibilitySource,
		CacheControlOutcome:    logCtx.CacheControlOutcome,

		CacheMarkersInSystem:   logCtx.CacheMarkersIn.System,
		CacheMarkersInMessages: logCtx.CacheMarkersIn.Messages,
		CacheMarkersInTools:    logCtx.CacheMarkersIn.Tools,
		CacheMarkersInTTL1h:    logCtx.CacheMarkersIn.TTL1h,

		CacheMarkersOutSystem:   logCtx.CacheMarkersOut.System,
		CacheMarkersOutMessages: logCtx.CacheMarkersOut.Messages,
		CacheMarkersOutTools:    logCtx.CacheMarkersOut.Tools,
		CacheMarkersOutTTL1h:    logCtx.CacheMarkersOut.TTL1h,
	}

	// What ended the answer, the classifier's own code for a failure, and where
	// the billed usage came from. All three are read once, here, from the state
	// the request ended with.
	stops := logCtx.stops().Snapshot()
	event.FinishReason = stops.FinishReason
	event.ProviderStopReason = stops.ProviderStopReason
	event.StopCategory = stops.StopCategory
	event.GuardrailAction = stops.GuardrailAction
	event.Outcome = stops.Outcome(outcome.isFailure())
	// A body already in hand (a buffered or reassembled answer) is the source
	// of truth and sets outputChars directly; the stream accumulator is only
	// the fallback for a live stream that never had a final body.
	event.OutputChars = logCtx.outputChars
	if event.OutputChars == 0 && logCtx.outputCharsFn != nil {
		event.OutputChars = logCtx.outputCharsFn()
	}
	event.UsageSource = outcome.usageSource
	event.ModerationObservation = logCtx.moderationObservation
	if outcome.isFailure() {
		event.ErrorCode = outcome.errorCode
	}

	// The client's own media: nothing about the images themselves is stored, so
	// the fingerprints (once the background pass has them) are what ties two
	// requests with the same picture together.
	if media := logCtx.inputMedia; media != nil {
		event.InputImageCount = media.imageCount()
		event.InputDocumentCount = media.documents
		event.InputImageBytes = media.imagesBytes()
		event.InputImageFormats = media.imageFormats()
		event.InputImageURLCount = media.imageURLs
		event.InputImageSHA256 = media.sha256s()
	}

	if tokenCosts != nil {
		event.InputCost = tokenCosts.InputCost
		event.OutputCost = tokenCosts.OutputCost
		event.AudioInputCost = tokenCosts.AudioInputCost
		event.AudioOutputCost = tokenCosts.AudioOutputCost
		event.ReasoningCost = tokenCosts.ReasoningCost
		event.CachedInputCost = tokenCosts.CachedInputCost
		event.ExplicitCacheReadCost = tokenCosts.ExplicitCachedInputCost
		event.CacheCreationCost = tokenCosts.CacheCreationCost
		event.CachedOutputCost = tokenCosts.CachedOutputCost
		event.PredictionCost = tokenCosts.PredictionCost
		event.ImageCost = tokenCosts.ImageCost
		event.VideoInputCost = tokenCosts.VideoInputCost
		event.WebSearchCost = tokenCosts.WebSearchCost
		event.WebFetchCost = tokenCosts.WebFetchCost
		event.MoonshotSearchCost = tokenCosts.MoonshotSearchCost
		event.MoonshotSearchProCost = tokenCosts.MoonshotSearchProCost
		event.MoonshotFetchCost = tokenCosts.MoonshotFetchCost
		event.XSearchCost = tokenCosts.XSearchCost
		event.CodeExecutionCost = tokenCosts.CodeExecutionCost
		event.AttachmentSearchCost = tokenCosts.AttachmentSearchCost
		event.CollectionsSearchCost = tokenCosts.CollectionsSearchCost
		event.ImageToolCost = tokenCosts.ImageGenerationToolCost
		event.ToolUsageCost = tokenCosts.ToolUsageCost
	}
	if usage.ProviderCostUSD > 0 {
		providerCost := usage.ProviderCostUSD
		event.ProviderReportedCost = &providerCost
	}

	// Both values come from the captured outcome, so this event cannot report a
	// status its class was not derived from.
	if outcome.isFailure() {
		event.ErrorClass = outcome.errorClass
	}

	return event
}

// logRawBodyToKafka publishes the raw request/response body for an eligible
// request to the separate raw-bodies topic (internal/kafkalog), if that
// write-path is enabled. Best-effort, mirroring logSpendToKafka: never
// affects request processing, failures are logged and swallowed rather than
// surfaced to the caller -- unlike the spend event, there's no Postgres row
// to flag a fallback reason on for this one, it's purely supplementary.
func (p *Proxy) logRawBodyToKafka(logCtx *RequestLogContext, outcome spendOutcome, endTime time.Time) {
	event := p.buildRawBodyEvent(logCtx, outcome, endTime)
	if logCtx.scopedBodyActive(endTime, outcome) {
		// Escaping JSON strings can push an otherwise acceptable body over the limit.
		encoded, err := json.Marshal(event)
		if err != nil || len(encoded) > maxScopedEventBytes {
			p.logger.WarnContext(logCtx.Context(), "Scoped raw-body event exceeds Kafka budget", "request_id", logCtx.RequestID)
			if !outcome.isFailure() && p.rawBodyStoreOnlyErrors {
				return
			}
			event.RequestBody = logCtx.RequestBodyRaw
		} else {
			event.ScopedBytes = len(encoded)
		}
	}
	err := p.rawBodyLog.LogRawBody(event)
	if errors.Is(err, kafkalog.ErrScopedBudget) {
		p.logger.WarnContext(logCtx.Context(), "Scoped raw-body queue budget exhausted", "request_id", logCtx.RequestID)
		if !outcome.isFailure() && p.rawBodyStoreOnlyErrors {
			return
		}
		event.ScopedBytes = 0
		event.RequestBody = logCtx.RequestBodyRaw
		err = p.rawBodyLog.LogRawBody(event)
	}
	if err != nil {
		p.logger.WarnContext(logCtx.Context(), "Failed to queue Kafka raw-body event",
			"error", err,
			"request_id", logCtx.RequestID,
		)
	}
}

// logRouterResponseToKafka publishes what the router answered to the
// client, on its own topic.
func (p *Proxy) logRouterResponseToKafka(logCtx *RequestLogContext, outcome spendOutcome, endTime time.Time) {
	event := p.buildRouterResponseEvent(logCtx, outcome, endTime)
	if err := p.routerResponseLog.LogRouterResponse(event); err != nil {
		p.logger.WarnContext(logCtx.Context(), "Failed to queue Kafka router-response event",
			"error", err,
			"request_id", logCtx.RequestID,
		)
	}
}

// buildRouterResponseEvent maps a RequestLogContext onto
// kafkalog.RouterResponseEvent.
//
// The body was already captured -- and masked -- when the response was
// produced (see captureRouterResponse), so this only carries it over: it
// is not re-read from the response, which is gone by now.
func (p *Proxy) buildRouterResponseEvent(logCtx *RequestLogContext, outcome spendOutcome, endTime time.Time) *kafkalog.RouterResponseEvent {
	event := &kafkalog.RouterResponseEvent{
		RequestID:             logCtx.spendRequestID(),
		AirEventID:            logCtx.EventID,
		ServerRouterID:        p.routerID,
		StartTime:             logCtx.StartTime,
		EndTime:               endTime,
		HTTPStatus:            outcome.httpStatus,
		Status:                outcome.status,
		ResponseBody:          logCtx.RouterResponseBody,
		IsStreaming:           logCtx.RouterResponseIsStreaming,
		ModerationObservation: logCtx.moderationObservation,
	}
	if logCtx.Credential != nil {
		event.Credential = logCtx.Credential.Name
	}
	if logCtx.ModelID != "" {
		event.Model = logCtx.ModelID
	}
	if logCtx.RealModelID != "" {
		event.RealModel = logCtx.RealModelID
	}
	if outcome.isFailure() {
		// Same captured outcome the spend row and the spend event carry -- see
		// buildKafkaSpendEvent. This is a fourth sink describing the same
		// request, so it takes the same value for the same reason.
		event.ErrorClass = outcome.errorClass
		event.ErrorOrigin = string(logCtx.ErrorOrigin)
	}
	return event
}

// buildRawBodyEvent maps a RequestLogContext onto kafkalog.RawBodyEvent.
// Caller (logSpendToLiteLLMDB) calls this for every failure, and additionally
// for successes when StoreOnlyErrors is disabled -- so, unlike
// buildKafkaSpendEvent, this function must check status itself rather than
// trust the caller's gate. Takes the same canonical status string
// buildKafkaSpendEvent uses (not a re-derived one), and gates ErrorClass on
// it rather than on a raw HTTPStatus >= 400 check: a mid-stream SSE error
// (provider returns HTTP 2xx, then sends an error event inside the stream --
// see stream.go's finalizeStreamingLog) sets Status = "failure" without
// touching HTTPStatus, which stays 2xx. Gating on HTTPStatus alone left that
// row's ErrorClass empty despite ResponseBody/ClientResponseBody being
// populated and the row being published -- same bug this function's
// original "don't trust a 2xx HTTPStatus" comment was trying to avoid, just
// missed the case where a 2xx HTTPStatus and a genuine failure coexist.
func (p *Proxy) buildRawBodyEvent(logCtx *RequestLogContext, outcome spendOutcome, endTime time.Time) *kafkalog.RawBodyEvent {
	event := &kafkalog.RawBodyEvent{
		RequestID:          logCtx.spendRequestID(),
		ServerRouterID:     p.routerID,
		StartTime:          logCtx.StartTime,
		EndTime:            endTime,
		HTTPStatus:         outcome.httpStatus,
		ResponseBody:       logCtx.ErrorBodyRaw,
		ClientResponseBody: logCtx.ClientResponseBody,
	}
	// ResponseBody -- the provider's own error text -- is published verbatim:
	// it is what says WHY a request failed, and reducing it to a byte count
	// makes the whole topic useless for its stated purpose ("why did this
	// request fail"). It is the provider's text about the provider's own
	// failure, not the client's prompt. This matches what the router's own
	// error log already does for every credential but CometAPI/ProMan (see
	// appendResponseBodyForLogs).
	//
	// ClientResponseBody -- what the router actually sent the client -- is
	// published verbatim too, for the same reason: it is the other half of
	// the same question ("what did the client actually get, and how did it
	// differ from what the provider said?"). The router already masked this
	// body before writing it to the client (maskedUpstreamErrorBody ->
	// classifiedBadRequestError -> upstreamerror.ClassifyBadRequest), so what
	// lands here is the router's own classified message ("Invalid
	// tool_choice", "Invalid request", "The prompt was blocked by the
	// provider's content policy", and the messages a deployment's
	// provider_messages rules name), a code, and a param -- never the
	// provider's free text. Publishing it verbatim therefore adds the
	// client's view of the failure without adding provider internals.
	//
	// The one body that CAN carry client-side content is RequestBody: the
	// client's own request, prompt included. It requires store_raw_body.
	// Ordinary redaction can be disabled globally or bypassed during an
	// approved scoped window. Treat the topic as containing sensitive data.
	//
	// A provider whose error text echoes the caller's credential (CometAPI,
	// ProMan -- see shouldMaskUpstreamErrors) is the one exception: its
	// ResponseBody is masked too, because publishing it verbatim would
	// publish the credential with it. That exception is NOT gated on the
	// redaction toggle: turning redaction off is a debugging override for
	// the client's own bodies, never a licence to publish a credential.
	//
	// ClientResponseBody needs the same exception, and for one concrete
	// reason: on a mid-stream failure the router had already relayed the
	// provider's raw error bytes to the client before it could mask them
	// (see markProxyProviderStreamError's clientSaw and stream.go's
	// "already streamed to the client live" branch), so there
	// ClientResponseBody IS the provider's raw text -- the same bytes as
	// ResponseBody. Masking one and publishing the other would publish the
	// credential through the back door.
	if shouldMaskUpstreamErrors(logCtx.Credential) {
		event.ResponseBody = security.RedactBodyForLog(event.ResponseBody)
		event.ClientResponseBody = security.RedactBodyForLog(event.ClientResponseBody)
	}
	if outcome.isFailure() {
		// Same captured outcome the spend row and the spend event carry -- see
		// buildKafkaSpendEvent.
		event.ErrorClass = outcome.errorClass
		event.ErrorOrigin = string(logCtx.ErrorOrigin)
	}
	if logCtx.scopedBodyActive(endTime, outcome) {
		event.RequestBody = logCtx.scopedRawRequest
	} else if p.rawBodyStoreRawBody {
		event.RequestBody = logCtx.RequestBodyRaw
	}
	return event
}
