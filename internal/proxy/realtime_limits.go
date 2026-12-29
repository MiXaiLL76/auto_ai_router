package proxy

// Per-key admission for realtime sessions.
//
// A key's concurrent realtime sessions are capped by
// server.realtime_key_session_limit, and the key, team or organization
// metadata field "realtime_session_limit" overrides that cap for the
// identity. The master key is exempt: it is the operator's (and an internal
// hop's) key, and the process-wide cap still bounds it.

import (
	"context"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
)

// realtimeKeyAdmission resolves the identity key used by the per-key session
// counter and the cap that applies to it. keyID is empty for the master key
// (and for a token without any identity), which disables the per-key cap for
// that session.
func (p *Proxy) realtimeKeyAdmission(ctx context.Context, logCtx *RequestLogContext) (keyID string, keyLimit int) {
	keyLimit = p.realtimeKeySessionLimit
	if logCtx == nil || logCtx.TokenInfo == nil || logCtx.TokenInfo.IsMasterKey {
		return "", keyLimit
	}

	override := logCtx.TokenInfo.RealtimeSessionLimitOverride()
	if override.Configured {
		p.warnMalformedRealtimeSessionLimit(ctx, logCtx, dbmodels.RealtimeSessionLimitMetadataField, override.Malformed)
	}
	if override.Value != 0 {
		keyLimit = override.Value
	}

	keyID = logCtx.TokenInfo.Token
	if keyID == "" && logCtx.Token != "" {
		keyID = litellmdb.HashToken(logCtx.Token)
	}
	return keyID, keyLimit
}

// warnMalformedRealtimeSessionLimit reports a metadata field that was
// present but not a usable integer, so an operator can tell "the override is
// working" from "the override was ignored".
func (p *Proxy) warnMalformedRealtimeSessionLimit(ctx context.Context, logCtx *RequestLogContext, field string, levels []string) {
	if len(levels) == 0 {
		return
	}
	p.logger.WarnContext(ctx, "Realtime session limit metadata is not a usable integer; ignoring that level",
		"field", field,
		"levels", levels,
		"request_id", logCtx.RequestID,
	)
}
