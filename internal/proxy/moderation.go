package proxy

import (
	"cmp"
	"net/http"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/moderation"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

const (
	moderationEnabledMetadataField            = "air_moderation_enabled"
	moderationAttachmentsEnabledMetadataField = "air_moderation_attachments_enabled"
)

// moderationInput describes a transformed request. Compact has already checked
// its public input, while native WebSocket continuations supply user history
// for moderation without changing the request forwarded upstream.
type moderationInput struct {
	eventID     string
	body        *reqbody.Body
	checked     bool
	observation *kafkalog.ModerationObservation
	// oversized marks a native WebSocket turn too large to screen whole. The
	// limit belongs to moderation, not to the transport: the hook decides from
	// the organization's settings and the mode whether that is a refusal.
	oversized bool
	size      int
}

type moderationInputKey struct{}

// moderatesRequest reports whether moderation will actually screen this
// request: the moderator is on, the path is one it covers, the caller is not a
// master key, the organization opted in for text or for attachments, and the
// target model routes through a provider moderation.providers allows. The
// per-request limits (see native WebSocket) belong to exactly these requests --
// a moderator configured for one organization must not narrow anybody else's.
func (p *Proxy) moderatesRequest(r *http.Request, logCtx *RequestLogContext, body *reqbody.Body, modelID string) bool {
	if p.moderation == nil || !p.moderation.AppliesTo(r.URL.Path) || logCtx.TokenInfo == nil || logCtx.TokenInfo.IsMasterKey {
		return false
	}
	enabled, _ := logCtx.TokenInfo.OrganizationMetadata[moderationEnabledMetadataField].(bool)
	attachmentsEnabled, _ := logCtx.TokenInfo.OrganizationMetadata[moderationAttachmentsEnabledMetadataField].(bool)
	if !enabled && !attachmentsEnabled {
		return false
	}
	if !enabled && !moderation.ContainsAttachments(r.URL.Path, body) {
		return false
	}
	if !p.modelMatchesModerationProviders(modelID) {
		return false
	}
	return true
}

// modelMatchesModerationProviders reports whether modelID is in scope under
// moderation.providers: true when that list is empty (no restriction), or
// when at least one credential modelID can route to has an allowed provider
// type. A model pooling an allowed credential alongside others stays in
// scope -- this restricts which models get screened at all, not which
// credential a particular request happens to use, so it does not depend on
// the caller's own routing scope.
func (p *Proxy) modelMatchesModerationProviders(modelID string) bool {
	if p.moderation == nil || !p.moderation.RestrictsProviders() {
		return true
	}
	if p.balancer == nil {
		return false
	}
	// With no model catalog (no models: section, no DB-loaded models) every
	// model name routes generically through whatever credential the balancer
	// picks -- GetCredentialsForModel has nothing to key on and would always
	// say "no pool", silently defeating the restriction for this whole
	// deployment mode (isConfiguredModel treats the same condition as "every
	// model is configured", not as "no model is"). The closest available
	// signal here is whether an allowed provider is configured at all.
	if p.modelManager == nil || !p.modelManager.IsEnabled() {
		return len(p.balancer.CredentialNamesMatching(func(cred *config.CredentialConfig) bool {
			return p.moderation.MatchesProvider(cred.Type)
		})) > 0
	}
	// Resolve the same alias layers readRequestBodyAndSelectModel resolves
	// before any credential-pool lookup (isConfiguredModel included): a
	// caller that passes the client's raw, unresolved model field (the
	// compact handler does, since the alias is only resolved later by the
	// internal request it forwards to) must not be misread as unroutable
	// just because the alias itself was never a modelToCredentials key.
	// Re-resolving an already-resolved modelID (the main request path passes
	// one) is a safe no-op: a canonical name is not itself registered as an
	// alias.
	if canonical, isPublicAlias, err := p.modelManager.ResolvePublicModelAlias(modelID); err == nil && isPublicAlias {
		modelID = canonical
	}
	if resolved, isAlias := p.modelManager.ResolveAlias(modelID); isAlias {
		modelID = resolved
	}
	for _, name := range p.modelManager.GetCredentialsForModel(modelID) {
		cred := p.balancer.CredentialByName(name)
		if cred == nil {
			continue
		}
		if p.moderation.MatchesProvider(cred.Type) {
			return true
		}
	}
	return false
}

func (p *Proxy) rejectModeratedRequest(w http.ResponseWriter, r *http.Request, logCtx *RequestLogContext, body *reqbody.Body, modelID string) bool {
	input, _ := r.Context().Value(moderationInputKey{}).(moderationInput)
	if input.body != nil {
		body = input.body
	}
	if input.checked || !p.moderatesRequest(r, logCtx, body, modelID) {
		return false
	}
	started := time.Now()
	var result moderation.Result
	if input.oversized {
		result = p.moderation.OversizedResult()
		p.logger.WarnContext(r.Context(), "Input exceeds moderation limit",
			"request_id", logCtx.RequestID, "air_event_id", logCtx.EventID,
			"input_bytes", input.size, "limit", nativeWSModerationHistoryLimit, "mode", result.Mode)
	} else {
		result = p.moderation.Check(r.Context(), r.URL.Path, body)
	}
	duration := time.Since(started)
	if result.Outcome == "error" {
		p.logger.WarnContext(r.Context(), "Moderation failed; forwarding request to provider",
			"request_id", logCtx.RequestID, "air_event_id", logCtx.EventID,
			"moderation_error_kind", result.ErrorKind, "moderation_error_message", result.ErrorMessage,
			"moderation_duration_ms", result.DurationMS, "moderation_http_status", result.HTTPStatus,
			"moderation_score", result.Score,
		)
	}
	outcome := result.Outcome
	observing := p.moderation.Observes()
	if observing && result.Block {
		// The published outcome says what actually happened to the request:
		// observe mode forwards it, so the verdict is a would-block, not a
		// block. The metrics label and the audit row use the same value, and
		// would_block stays true either way.
		outcome = "would_block"
	}
	// Retain the observation in both modes. Enforcement publishes it too: a
	// blocked or allowed request must leave a record of the score and questions
	// that decided it, whatever the router-response switch says. The publish
	// still needs that switch (see finishModerationResponse), so an
	// enforce-only deployment keeps it on the log line below.
	{
		var threshold *float64
		if result.Threshold > 0 {
			threshold = &result.Threshold
		}
		logCtx.moderationObservation = &kafkalog.ModerationObservation{
			Mode: string(result.Mode), ModerationModel: result.Model,
			Score: result.Score, Scores: result.Scores, Threshold: threshold,
			QuestionsVersion: result.QuestionsVersion, ErrorKind: result.ErrorKind,
			ErrorMessage: result.ErrorMessage, ModerationHTTPStatus: result.HTTPStatus,
			// LiteLLM resolves the organization metadata from the key first,
			// then from the team. Use the same organization for the audit row.
			OrganizationID: cmp.Or(logCtx.TokenInfo.DirectOrganizationID, logCtx.TokenInfo.TeamOrganizationID, logCtx.TokenInfo.OrganizationID),
			RequestPath:    r.URL.Path, Source: result.Source, Outcome: outcome, RuleID: result.RuleID,
			Safety: result.Safety, Categories: result.Categories, DurationMS: duration.Milliseconds(), WouldBlock: result.Block,
			SkippedAttachments: result.SkippedAttachments,
		}
	}
	if logCtx.tracksModerationResponse() {
		moderationResponseCaptureFrom(r.Context()).track(logCtx)
	}
	monitoring.ModerationDecisions.WithLabelValues(string(result.Mode), outcome).Inc()
	if result.Outcome == "error" {
		monitoring.ModerationErrors.WithLabelValues(string(result.Mode), result.ErrorKind).Inc()
	}
	monitoring.ModerationChecks.WithLabelValues(result.Source, outcome).Inc()
	monitoring.ModerationDuration.WithLabelValues(result.Source).Observe(duration.Seconds())
	if observing {
		return false
	}
	if result.Outcome != "block" || !result.Block {
		return false
	}
	p.logger.InfoContext(r.Context(), "Request blocked by moderation policy",
		"request_id", logCtx.RequestID, "source", result.Source, "rule_id", result.RuleID,
		"moderation_score", result.Score, "moderation_threshold", result.Threshold,
		"moderation_categories", result.Categories,
		"moderation_questions_version", result.QuestionsVersion)

	message := "Request blocked by content moderation"
	if input.oversized {
		message = result.ErrorMessage
	}
	code := "content_policy_violation"
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusBadRequest
	logCtx.ErrorMsg = message
	WriteJSONError(w, logCtx.HTTPStatus, message, errorTypeForStatus(logCtx.HTTPStatus), nil, &code)
	return true
}

func (logCtx *RequestLogContext) tracksModerationResponse() bool {
	return logCtx.moderationObservation != nil
}
