package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

type moderationResponseCaptureKey struct{}

// Capture the client-facing reply only once a moderation check has run. The
// outermost handler owns this capture, including the compact response conversion.
type moderationResponseCapture struct {
	http.ResponseWriter
	logCtx *RequestLogContext
	body   bytes.Buffer
	status int
}

func moderationResponseCaptureFrom(ctx context.Context) *moderationResponseCapture {
	capture, _ := ctx.Value(moderationResponseCaptureKey{}).(*moderationResponseCapture)
	return capture
}

func (c *moderationResponseCapture) track(logCtx *RequestLogContext) {
	if c != nil {
		c.logCtx = logCtx
	}
}

func (c *moderationResponseCapture) Unwrap() http.ResponseWriter { return c.ResponseWriter }

func (c *moderationResponseCapture) WriteHeader(status int) {
	if c.status == 0 && status >= http.StatusOK {
		c.status = status
	}
	c.ResponseWriter.WriteHeader(status)
}

func (c *moderationResponseCapture) Write(body []byte) (int, error) {
	if c.status == 0 {
		c.status = http.StatusOK
	}
	n, err := c.ResponseWriter.Write(body)
	if c.logCtx != nil {
		limit := maxRouterResponseBodyBytes + 1 - c.body.Len()
		_, _ = c.body.Write(body[:min(n, limit)])
	}
	return n, err
}

type flushingModerationResponseCapture struct{ *moderationResponseCapture }

func (c flushingModerationResponseCapture) Flush() { _ = c.FlushError() }

func (c flushingModerationResponseCapture) FlushError() error {
	if c.status == 0 {
		c.status = http.StatusOK
	}
	return http.NewResponseController(c.ResponseWriter).Flush()
}

func (p *Proxy) withModerationResponseCapture(w http.ResponseWriter, r *http.Request, next http.HandlerFunc) {
	captureResults := p.routerResponsesEnabled && p.moderation != nil
	if !captureResults || !p.moderation.AppliesTo(r.URL.Path) ||
		moderationResponseCaptureFrom(r.Context()) != nil {
		next(w, r)
		return
	}
	capture := &moderationResponseCapture{ResponseWriter: w}
	var writer http.ResponseWriter = capture
	if _, ok := w.(http.Flusher); ok {
		writer = flushingModerationResponseCapture{capture}
	}
	ctx := context.WithValue(r.Context(), moderationResponseCaptureKey{}, capture)
	next(writer, r.WithContext(ctx))
	if capture.logCtx == nil {
		return
	}
	encoded := capture.body.Bytes()
	encoding := w.Header().Get("Content-Encoding")
	body := decodeResponseBodyPrefix(encoded, encoding, maxRouterResponseBodyBytes+1)
	if encoding != "" && encoding != "identity" && bytes.Equal(body, encoded) {
		// The decoder falls back to the original bytes for a cut-off body.
		body = nil
	}
	streaming := strings.Contains(w.Header().Get("Content-Type"), "text/event-stream")
	p.finishModerationResponse(capture.logCtx, capture.status, body, streaming)
}

func (p *Proxy) finishModerationResponse(logCtx *RequestLogContext, httpStatus int, body []byte, streaming bool) {
	observation := logCtx.moderationObservation
	publish := p.routerResponsesEnabled && observation != nil
	if !publish {
		return
	}
	var upstreamStatus int
	var providerOutcome string
	if observation != nil {
		upstreamStatus = observation.ProviderHTTPStatus
		providerOutcome = observation.ProviderOutcome
	}
	endTime := time.Now().UTC()
	// Requests rejected after the moderation check might have no credential.
	// Observe their outcome outside the spend logger, which requires one.
	credential := ""
	if logCtx.Credential != nil {
		credential = logCtx.Credential.Name
	}
	attempts := httputil.AttemptsFrom(logCtx.Context()).List(credential, endTime)
	if len(attempts) != 0 {
		upstreamStatus = attempts[len(attempts)-1].Status
		for _, attempt := range attempts {
			if attempt.IsFinal {
				upstreamStatus = attempt.Status
				break
			}
		}
	}

	outcome := logCtx.newSpendOutcome()
	if outcome.httpStatus == 0 {
		outcome.httpStatus = httpStatus
	}
	if outcome.status == "unknown" {
		outcome.status = "success"
		if outcome.httpStatus >= http.StatusBadRequest {
			outcome.status = "failure"
			outcome.errorClass = mapHTTPStatusToErrorClass(outcome.httpStatus)
		}
	}
	redact := !p.moderation.CapturesResponseText() || (outcome.isFailure() && shouldMaskUpstreamErrors(logCtx.Credential))
	captured, refusal := captureModerationReply(body, streaming, redact, publish)
	if providerOutcome == "" {
		providerOutcome = moderationProviderOutcome(logCtx, outcome, upstreamStatus, len(attempts) != 0, refusal, body)
	}
	observation.ProviderHTTPStatus = upstreamStatus
	observation.ProviderOutcome = providerOutcome
	logCtx.RouterResponseBody = captured
	logCtx.RouterResponseIsStreaming = streaming
	if httpStatus != 0 {
		outcome.httpStatus = httpStatus
	}
	p.logRouterResponseToKafka(logCtx, outcome, endTime)
}

func moderationProviderOutcome(logCtx *RequestLogContext, outcome spendOutcome, upstreamStatus int, attempted bool, refusal bool, body []byte) string {
	if upstreamStatus == 0 && !attempted && logCtx.UpstreamSendTime.IsZero() {
		return "not_called"
	}
	if outcome.httpStatus == StatusClientClosedRequest {
		return "client_aborted"
	}
	if refusal || logCtx.moderationUpstreamRefusal || (outcome.isFailure() &&
		(upstreamerror.IsContentPolicyRefusal([]byte(streamErrorPayloadForClassification(logCtx))) || upstreamerror.IsContentPolicyRefusal(body))) {
		return "content_policy_refusal"
	}
	// A provider can report an error inside a successful HTTP response.
	status := upstreamStatus
	if status < http.StatusBadRequest {
		status = outcome.httpStatus
	}
	switch {
	case status == http.StatusTooManyRequests:
		return "rate_limited"
	case status == http.StatusRequestTimeout || status == http.StatusGatewayTimeout:
		return "timeout"
	case outcome.isFailure() || upstreamStatus >= http.StatusBadRequest:
		return "error"
	default:
		return "response"
	}
}

// Keep complete SSE payloads as JSON lines; a captured prefix may end in
// the middle of an event. Apply the same body policy as for buffered replies.
func captureModerationReply(body []byte, streaming, redact, storeBody bool) (string, bool) {
	if !streaming {
		var captured string
		if storeBody {
			captured = captureRouterResponseBodyWith(body, redact, moderationResponseTextFields)
		}
		return captured, moderationReplyRefused(body)
	}
	truncated := len(body) > maxRouterResponseBodyBytes
	var captured bytes.Buffer
	var frames sseEventBuffer
	refusal := false
	frames.next(body[:min(len(body), maxRouterResponseBodyBytes)], !truncated, func(event []byte) []byte {
		payload := sseEventData(event)
		if !json.Valid(payload) {
			return nil
		}
		refusal = refusal || moderationReplyRefused(payload)
		if !storeBody {
			return nil
		}
		entry := captureRouterResponseBodyWith(payload, redact, moderationResponseTextFields)
		if entry != "" && captured.Len()+len(entry)+1 <= maxRouterResponseBodyBytes {
			captured.WriteString(entry)
			captured.WriteByte('\n')
		} else if entry != "" {
			truncated = true
		}
		return nil
	})
	if storeBody && truncated {
		captured.WriteString("...[truncated]")
	}
	return captured.String(), refusal
}

func moderationReplyRefused(payload []byte) bool {
	var value any
	return json.Unmarshal(payload, &value) == nil && moderationRefusalMarker(value)
}

// Refusals can arrive with HTTP 200. Only use protocol fields for successful
// answers, since ordinary model text can contain words about content policy.
func moderationRefusalMarker(value any) bool {
	switch value := value.(type) {
	case map[string]any:
		for _, key := range []string{"finish_reason", "stop_reason", "reason", "type"} {
			switch signal, _ := value[key].(string); signal {
			case "content_filter", "safety", "SAFETY", "refusal", "response.refusal.delta", "response.refusal.done":
				return true
			}
		}
		if refusal, ok := value["refusal"].(string); ok && refusal != "" {
			return true
		}
		for _, key := range []string{"choices", "message", "delta", "response", "content", "output", "incomplete_details"} {
			if moderationRefusalMarker(value[key]) {
				return true
			}
		}
	case []any:
		for _, item := range value {
			if moderationRefusalMarker(item) {
				return true
			}
		}
	}
	return false
}
