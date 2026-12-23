package proxy

import (
	"time"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
)

// Leave room for record framing below franz-go's default 1,000,012 byte
// producer batch limit. Never enqueue a partial prompt as a complete one.
const maxScopedEventBytes = 990_000

// Only authenticated database metadata may opt in. Never consult the request's
// metadata, headers or query parameters. Windows are half-open and bounded.
func rawBodyWindow(info *litellmdb.TokenInfo, now time.Time) time.Time {
	if info == nil {
		return time.Time{}
	}
	for _, level := range []map[string]any{info.Metadata, info.TeamMetadata, info.OrganizationMetadata} {
		value, found := level["air_raw_bodies"]
		if !found {
			continue
		}
		settings, ok := value.(map[string]any)
		if !ok || settings["enabled"] != true || len(settings) != 3 {
			return time.Time{}
		}
		startText, _ := settings["starts_at"].(string)
		endText, _ := settings["expires_at"].(string)
		start, err := time.Parse(time.RFC3339, startText)
		end, endErr := time.Parse(time.RFC3339, endText)
		if err != nil || endErr != nil || !end.After(start) || end.Sub(start) > 24*time.Hour {
			return time.Time{}
		}
		if !now.Before(start) && now.Before(end) {
			return end
		}
	}
	return time.Time{}
}

// Keep the ordinary, redacted snapshot independent so a stream that outlives
// its window can still publish normal failure diagnostics.
func (p *Proxy) captureScopedBody(ctx *RequestLogContext, body []byte) {
	if !p.rawBodyStoreRawBody || ctx.IsProxyRequest ||
		p.rawBodyLog == nil || !p.rawBodyLog.IsEnabled() {
		return
	}
	until := rawBodyWindow(ctx.TokenInfo, time.Now())
	if !until.IsZero() {
		if len(body) > maxScopedEventBytes || !utf8.Valid(body) {
			p.logger.WarnContext(ctx.Context(), "Skipping oversized or non-UTF8 scoped request body", "request_id", ctx.RequestID, "bytes", len(body))
			return
		}
		ctx.scopedRawUntil = until
		ctx.scopedRawRequest = string(body)
	}
}

func (ctx *RequestLogContext) scopedBodyActive(now time.Time) bool {
	return !ctx.IsProxyRequest && now.Before(ctx.scopedRawUntil)
}
