package proxy

import (
	"net/http"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
)

const (
	tracerName     = "github.com/mixaill76/auto_ai_router/internal/proxy"
	maxSpanMessage = 512 // bounds an error message on a span
)

// innerRequestSpan gives a request made inside another (a vision describe, a
// WebSocket turn) a span of its own. The function returned ends it.
func innerRequestSpan(r *http.Request) (*http.Request, func(status int)) {
	outer := trace.SpanFromContext(r.Context())
	ctx, span := outer.TracerProvider().Tracer(tracerName).Start(r.Context(), r.Method+" "+r.URL.Path)
	return r.WithContext(ctx), func(status int) {
		if status > 0 {
			span.SetAttributes(attribute.Int("http.response.status_code", status))
		}
		if status >= http.StatusInternalServerError {
			span.SetStatus(codes.Error, "")
		}
		span.End()
	}
}

// The moments of a request before its first upstream send, as span events.
const (
	markAuthenticated   = "authenticated"       // the key looked up and checked
	markBodyRead        = "body_read"           // the client has sent the request's body
	markRouted          = "credential_selected" // the body parsed, the model resolved, a credential chosen
	markRequestPrepared = "request_prepared"    // the body converted for the credential's provider
	markAdmitted        = "admitted"            // the budget and the rate limits checked
	markFirstTokenEvent = "first_token"
	markFailedAttempt   = "attempt_failed" // a 2xx stream ended in an error
)

// mark names a moment of the request on its span.
func (logCtx *RequestLogContext) mark(name string) {
	if logCtx == nil {
		return
	}
	if span := trace.SpanFromContext(logCtx.Context()); span.IsRecording() {
		span.AddEvent(name)
	}
}

// markAttemptFailed names on the request's span what ended an attempt whose
// 2xx stream had begun: the attempt's own span closed with the stream.
func (logCtx *RequestLogContext) markAttemptFailed(credential string, err error) {
	if logCtx == nil || err == nil {
		return
	}
	span := trace.SpanFromContext(logCtx.Context())
	if !span.IsRecording() {
		return
	}
	said := logCtx.ErrorBodyRaw // the provider's error event, when it sent one
	if said == "" {
		said = err.Error()
	}
	attrs := append([]attribute.KeyValue{
		attribute.String("aar.credential", credential),
		attribute.Int("aar.attempt.number", httputil.AttemptsFrom(logCtx.Context()).Count()),
	}, httputil.ProviderError([]byte(said))...)
	span.AddEvent(markFailedAttempt, trace.WithAttributes(attrs...))
}

// markFirstToken stamps the first token's arrival and marks it on the span.
func (logCtx *RequestLogContext) markFirstToken() {
	logCtx.CompletionStartTime = time.Now()
	logCtx.mark(markFirstTokenEvent)
}

// finalStatus is how the request ended: the handlers' status, else the
// response code's.
func (logCtx *RequestLogContext) finalStatus() string {
	if logCtx.Status != "" {
		return logCtx.Status
	}
	if logCtx.HTTPStatus >= 400 {
		return "failure"
	}
	return "success"
}

// annotateRequestSpan completes the request's span with what its spend row
// says, under the same names: whose it was, what served it, how it ended.
func annotateRequestSpan(logCtx *RequestLogContext) {
	span := trace.SpanFromContext(logCtx.Context())
	if !span.IsRecording() {
		return
	}
	attrs := make([]attribute.KeyValue, 0, 20)
	add := func(key, value string) {
		if value != "" {
			attrs = append(attrs, attribute.String(key, value))
		}
	}

	if logCtx.Token != "" {
		add("aar.api_key_hash", litellmdb.HashToken(logCtx.Token))
	}
	if info := logCtx.TokenInfo; info != nil {
		add("aar.key_alias", info.KeyAlias)
		add("aar.user_id", info.UserID)
		add("aar.team_id", info.TeamID)
		add("aar.team_alias", info.TeamAlias)
		add("aar.organization_id", info.OrganizationID)
		add("aar.organization_alias", info.OrganizationAlias)
	}

	// The spend row's stand-in for "no credential" is not a credential.
	attempts := httputil.AttemptsFrom(logCtx.Context()).Count()
	attrs = append(attrs, attribute.Int("aar.upstream_attempts", attempts))
	if cred := logCtx.Credential; cred != nil && attempts > 0 {
		add("aar.credential", cred.Name)
		add("aar.provider", string(cred.Type))
	}
	add("aar.real_model", logCtx.RealModelID)

	// "unknown" says nothing: the span's HTTP status does.
	switch status := logCtx.finalStatus(); status {
	case "success":
		add("aar.status", status)
	case "failure":
		add("aar.status", status)
		add("error.type", logCtx.resolvedErrorClass())
		add("aar.error.origin", string(logCtx.ErrorOrigin))
		message := logCtx.ErrorMsg
		if len(message) > maxSpanMessage {
			message = message[:maxSpanMessage]
		}
		add("aar.error.message", strings.ToValidUTF8(message, ""))
	}
	add("aar.stream_outcome", logCtx.StreamOutcome)
	add("aar.usage_source", logCtx.UsageSource)
	add("gen_ai.response.id", logCtx.ClientResponseID)
	if usage := logCtx.TokenUsage; usage != nil {
		attrs = append(attrs,
			attribute.Int("gen_ai.usage.input_tokens", usage.PromptTokens),
			attribute.Int("gen_ai.usage.output_tokens", usage.CompletionTokens),
		)
	}
	span.SetAttributes(attrs...)
}

// resolvedErrorClass reports the failure's error class, preferring the value
// logSpendToLiteLLMDB already resolved for the spend row. Falling back to a
// fresh derivation keeps the span usable on a request that never reached the
// spend log (an early rejection), while the normal path reports exactly the
// class the row carries.
func (logCtx *RequestLogContext) resolvedErrorClass() string {
	if logCtx == nil {
		return ""
	}
	if logCtx.spendErrorClassSet {
		return logCtx.spendErrorClass
	}
	if logCtx.finalStatus() != "failure" {
		return ""
	}
	return mapHTTPStatusToErrorClass(logCtx.HTTPStatus)
}
