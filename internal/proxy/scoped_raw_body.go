package proxy

import (
	"context"
	"encoding/json"
	"time"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
)

// Leave room for record framing below franz-go's default 1,000,012 byte
// producer batch limit. Never enqueue a partial prompt as a complete one.
const maxScopedEventBytes = 990_000

type scopedInputKey struct{}
type scopedInput struct {
	body     []byte
	received time.Time
}

// Preserve the submitted turn before restoring history or constructing an
// internal chat request. A missing/invalid snapshot must never fall back to
// logging the synthetic body.
func (p *Proxy) withScopedInput(ctx context.Context, body []byte) context.Context {
	if !p.rawBodyAllowScopedCapture {
		return ctx
	}
	input := scopedInput{received: time.Now()}
	if len(body) <= maxScopedEventBytes && json.Valid(body) {
		if sanitized, err := sanitizeAndExtractRequestBody(body, "application/json", false); err == nil {
			input.body = sanitized.Body
		}
	}
	return context.WithValue(ctx, scopedInputKey{}, input)
}

// Only authenticated metadata may opt in. Report the level and reason only,
// never metadata values. An explicit opt-out blocks inheritance silently.
func rawBodyWindow(info *litellmdb.TokenInfo, now time.Time) (time.Time, string) {
	if info == nil {
		return time.Time{}, ""
	}
	for i, level := range []map[string]any{info.Metadata, info.TeamMetadata, info.OrganizationMetadata} {
		value, found := level["air_raw_bodies"]
		if !found {
			continue
		}
		label := [...]string{"key", "team", "organization"}[i]
		settings, ok := value.(map[string]any)
		if !ok {
			return time.Time{}, label + ": expected object"
		}
		if settings["enabled"] == false {
			return time.Time{}, ""
		}
		if settings["enabled"] != true || len(settings) != 3 {
			return time.Time{}, label + ": expected enabled, starts_at and expires_at"
		}
		startText, _ := settings["starts_at"].(string)
		endText, _ := settings["expires_at"].(string)
		start, err := time.Parse(time.RFC3339, startText)
		end, endErr := time.Parse(time.RFC3339, endText)
		if err != nil || endErr != nil {
			return time.Time{}, label + ": invalid RFC3339 timestamps"
		}
		if !end.After(start) || end.Sub(start) > 24*time.Hour {
			return time.Time{}, label + ": interval must be positive and at most 24 hours"
		}
		if !now.Before(start) && now.Before(end) {
			return end, ""
		}
	}
	return time.Time{}, ""
}

// Keep the ordinary, redacted snapshot independent so a stream that outlives
// its window can still publish normal failure diagnostics.
func (p *Proxy) captureScopedBody(ctx *RequestLogContext, body []byte) {
	if !p.rawBodyStoreRawBody || ctx.IsProxyRequest ||
		p.rawBodyLog == nil || !p.rawBodyLog.IsEnabled() {
		return
	}
	input, original := ctx.Context().Value(scopedInputKey{}).(scopedInput)
	now := time.Now()
	received := now
	if original {
		received = input.received
	}
	until, reason := rawBodyWindow(ctx.TokenInfo, received)
	if reason != "" {
		p.logger.WarnContext(ctx.Context(), "Invalid air_raw_bodies setting", "reason", reason, "request_id", ctx.RequestID)
		return
	}
	if !now.Before(until) {
		return
	}
	if original {
		if len(input.body) == 0 {
			p.logger.WarnContext(ctx.Context(), "Skipping invalid or oversized scoped input", "request_id", ctx.RequestID)
			return
		}
		body = input.body
	}

	if len(body) > maxScopedEventBytes || !utf8.Valid(body) {
		p.logger.WarnContext(ctx.Context(), "Skipping oversized or non-UTF8 scoped request body", "request_id", ctx.RequestID, "bytes", len(body))
		return
	}
	ctx.scopedRawUntil = until
	ctx.scopedRawRequest = string(body)
}

func (ctx *RequestLogContext) scopedBodyActive(now time.Time) bool {
	return !ctx.IsProxyRequest && now.Before(ctx.scopedRawUntil)
}
