package proxy

import (
	"context"
	"time"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// Leave room for record framing below franz-go's default 1,000,012 byte
// producer batch limit. Never enqueue a partial prompt as a complete one.
const maxScopedEventBytes = 990_000

// A window is diagnostics, not an archive: keep it bounded, but long enough
// for a weekly incident to reproduce.
const maxScopedWindow = 7 * 24 * time.Hour

// Which requests of a scoped window publish their full body.
type scopedRawFilter uint8

const (
	scopedRawAll scopedRawFilter = iota
	scopedRawErrors
	scopedRawContentPolicy
)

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
	if len(body) <= maxScopedEventBytes {
		if sanitized, err := sanitizeAndExtractRequestBody(body, "application/json", false); err == nil && sanitized.Body.Top() != nil {
			input.body = sanitized.Body.Bytes()
		}
	}
	return context.WithValue(ctx, scopedInputKey{}, input)
}

// Only authenticated metadata may opt in. Report the level and reason only,
// never metadata values. An explicit opt-out blocks inheritance silently.
func rawBodyWindow(info *litellmdb.TokenInfo, now time.Time) (time.Time, scopedRawFilter, string) {
	if info == nil {
		return time.Time{}, scopedRawAll, ""
	}
	for i, level := range []map[string]any{info.Metadata, info.UserMetadata, info.TeamMetadata, info.OrganizationMetadata} {
		value, found := level["air_raw_bodies"]
		if !found {
			continue
		}
		label := [...]string{"key", "user", "team", "organization"}[i]
		settings, ok := value.(map[string]any)
		if !ok {
			return time.Time{}, scopedRawAll, label + ": expected object"
		}
		if settings["enabled"] == false {
			return time.Time{}, scopedRawAll, ""
		}
		filter := scopedRawAll
		expected := 3
		onlyErrors := false
		if raw, exists := settings["store_only_errors"]; exists {
			expected++
			onlyErrors, ok = raw.(bool)
			if !ok {
				return time.Time{}, scopedRawAll, label + ": store_only_errors must be boolean"
			}
			if onlyErrors {
				filter = scopedRawErrors
			}
		}
		onlyContentPolicy := false
		if raw, exists := settings["store_only_content_policy"]; exists {
			expected++
			onlyContentPolicy, ok = raw.(bool)
			if !ok {
				return time.Time{}, scopedRawAll, label + ": store_only_content_policy must be boolean"
			}
			if onlyContentPolicy {
				filter = scopedRawContentPolicy
			}
		}
		if onlyErrors && onlyContentPolicy {
			return time.Time{}, scopedRawAll, label + ": store_only_errors and store_only_content_policy are mutually exclusive"
		}
		if settings["enabled"] != true || len(settings) != expected {
			return time.Time{}, scopedRawAll, label + ": expected enabled, starts_at and expires_at"
		}
		startText, _ := settings["starts_at"].(string)
		endText, _ := settings["expires_at"].(string)
		start, err := time.Parse(time.RFC3339, startText)
		end, endErr := time.Parse(time.RFC3339, endText)
		if err != nil || endErr != nil {
			return time.Time{}, scopedRawAll, label + ": invalid RFC3339 timestamps"
		}
		if !end.After(start) || end.Sub(start) > maxScopedWindow {
			return time.Time{}, scopedRawAll, label + ": interval must be positive and at most 7 days"
		}
		if !now.Before(start) && now.Before(end) {
			return end, filter, ""
		}
	}
	return time.Time{}, scopedRawAll, ""
}

// Keep the ordinary, redacted snapshot independent so a stream that outlives
// its window can still publish normal failure diagnostics.
func (p *Proxy) captureScopedBody(ctx *RequestLogContext, request *reqbody.Body) {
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
	until, filter, reason := rawBodyWindow(ctx.TokenInfo, received)
	if reason != "" {
		p.logger.WarnContext(ctx.Context(), "Invalid air_raw_bodies setting", "reason", reason, "request_id", ctx.RequestID)
		return
	}
	if !now.Before(until) {
		return
	}
	body := request.Bytes()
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
	ctx.scopedRawMode = filter
	ctx.scopedRawRequest = string(body)
}

func (ctx *RequestLogContext) scopedBodyActive(now time.Time, outcome spendOutcome) bool {
	if ctx.IsProxyRequest || !now.Before(ctx.scopedRawUntil) {
		return false
	}
	switch ctx.scopedRawMode {
	case scopedRawErrors:
		return outcome.isFailure()
	case scopedRawContentPolicy:
		return outcome.isFailure() && outcome.errorCode == "content_policy_violation"
	default:
		return true
	}
}
