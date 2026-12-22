package proxy

import (
	"cmp"
	"net/http"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/moderation"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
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
	body        []byte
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
// master key, and the organization opted in for text or for attachments. The
// per-request limits (see native WebSocket) belong to exactly these requests --
// a moderator configured for one organization must not narrow anybody else's.
func (p *Proxy) moderatesRequest(r *http.Request, logCtx *RequestLogContext, body []byte) bool {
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
	return true
}

func (p *Proxy) rejectModeratedRequest(w http.ResponseWriter, r *http.Request, logCtx *RequestLogContext, body []byte) bool {
	// Moderation being off leaves p.moderation nil, and the hooks run on every
	// generation and compact request: return before anything dereferences it.
	// (AppliesTo and Observes are nil-safe too, but the rest of this function
	// reads the moderator's config directly.)
	if p.moderation == nil || !p.moderation.AppliesTo(r.URL.Path) || logCtx.TokenInfo == nil || logCtx.TokenInfo.IsMasterKey {
		return false
	}
	enabled, _ := logCtx.TokenInfo.OrganizationMetadata[moderationEnabledMetadataField].(bool)
	attachmentsEnabled, _ := logCtx.TokenInfo.OrganizationMetadata[moderationAttachmentsEnabledMetadataField].(bool)
	if !enabled && !attachmentsEnabled {
		return false
	}
	input, _ := r.Context().Value(moderationInputKey{}).(moderationInput)
	if input.checked {
		return false
	}
	if input.oversized {
		// Every entry of the turn goes upstream, so screening part of it would
		// be a bypass. Enforce refuses it; observe cannot refuse anything and
		// forwards, but says so in the log and in the observation row.
		if !p.moderation.Observes() {
			p.logger.WarnContext(r.Context(), "Request refused: input is too large to moderate",
				"request_id", logCtx.RequestID, "air_event_id", logCtx.EventID,
				"input_bytes", input.size, "limit", nativeWSModerationHistoryLimit)
			const message = "Request is too large to moderate"
			code := "content_policy_violation"
			logCtx.Status = "failure"
			logCtx.HTTPStatus = http.StatusBadRequest
			logCtx.ErrorMsg = message
			WriteJSONError(w, logCtx.HTTPStatus, message, errorTypeForStatus(logCtx.HTTPStatus), nil, &code)
			return true
		}
		p.logger.WarnContext(r.Context(), "Input too large to moderate fully; observing only",
			"request_id", logCtx.RequestID, "air_event_id", logCtx.EventID,
			"input_bytes", input.size, "limit", nativeWSModerationHistoryLimit)
	}
	if input.body != nil {
		body = input.body
	}
	if !enabled && !moderation.ContainsAttachments(r.URL.Path, body) {
		return false
	}

	started := time.Now()
	result := p.moderation.Check(r.Context(), r.URL.Path, body)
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
		logCtx.moderationObservation = &kafkalog.ModerationObservation{
			Mode: string(result.Mode), ModerationModel: result.Model,
			Score: result.Score, Scores: result.Scores, Threshold: &result.Threshold,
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

	const message = "Request blocked by content moderation"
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
