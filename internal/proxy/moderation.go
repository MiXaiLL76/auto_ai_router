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
}

type moderationInputKey struct{}

func (p *Proxy) rejectModeratedRequest(w http.ResponseWriter, r *http.Request, logCtx *RequestLogContext, body []byte) bool {
	if !p.moderation.AppliesTo(r.URL.Path) || logCtx.TokenInfo == nil || logCtx.TokenInfo.IsMasterKey {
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
	if observing {
		if result.Block {
			outcome = "would_block"
		}
	}
	if observing || p.routerResponsesEnabled {
		logCtx.moderationObservation = &kafkalog.ModerationObservation{
			Mode: string(result.Mode), ModerationModel: result.Model,
			Score: result.Score, Scores: result.Scores, Threshold: &result.Threshold,
			QuestionsVersion: result.QuestionsVersion, ErrorKind: result.ErrorKind,
			ErrorMessage: result.ErrorMessage, ModerationHTTPStatus: result.HTTPStatus,
			// LiteLLM resolves the organization metadata from the key first,
			// then from the team. Use the same organization for the audit row.
			OrganizationID: cmp.Or(logCtx.TokenInfo.DirectOrganizationID, logCtx.TokenInfo.TeamOrganizationID, logCtx.TokenInfo.OrganizationID),
			RequestPath:    r.URL.Path, Source: result.Source, Outcome: result.Outcome, RuleID: result.RuleID,
			Safety: result.Safety, Categories: result.Categories, DurationMS: duration.Milliseconds(), WouldBlock: result.Block,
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
		"request_id", logCtx.RequestID, "source", result.Source, "rule_id", result.RuleID)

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
