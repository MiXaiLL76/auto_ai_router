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

	"github.com/mixaill76/auto_ai_router/internal/config"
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

// realtimeLocalFallbackLimit is the per-process cap used when Redis is
// configured but a cluster admission call fails. Without it a Redis outage
// would let every replica admit the full cluster cap on its own, multiplying
// the session count by the replica count. A configured cap below the fallback
// is kept as is, and an explicit unlimited (-1) stays unlimited: the operator
// turned the cap off, so there is no cap to multiply.
func realtimeLocalFallbackLimit(configured int) int {
	if configured < 0 {
		return configured
	}
	if configured > 0 && configured < config.DefaultRealtimeLocalFallbackLimit {
		return configured
	}
	return config.DefaultRealtimeLocalFallbackLimit
}

// acquireRealtimeGlobalAndKey takes the session's process/cluster slot and
// its per-key slot. It returns cluster=true when the slots are held in the
// cluster store (so release and refresh must go there too) and a non-empty
// refusal outcome when the session may not start.
//
// With Redis configured the cluster store is the source of truth; if it is
// unreachable the in-process registry admits the session under the
// conservative fallback cap, so a Redis outage degrades the limit instead of
// failing every session or letting it multiply by the replica count.
func (p *Proxy) acquireRealtimeGlobalAndKey(
	ctx context.Context,
	member, keyID string,
	keyLimit, globalLimit int,
) (cluster bool, reason string) {
	useCluster := p.realtimeCluster != nil && (globalLimit > 0 || (keyID != "" && keyLimit > 0))
	if useCluster {
		clusterReason, err := p.realtimeCluster.acquireGlobalAndKey(ctx, member, keyID, keyLimit, globalLimit)
		if err == nil {
			if clusterReason != "" {
				return false, clusterReason
			}
			p.realtimeSessions.trackGlobalAndKey(keyID)
			return true, ""
		}
		p.logger.WarnContext(ctx, "Realtime cluster admission unavailable; falling back to the per-process cap",
			"error", err)
		// The per-key cap becomes per-process too: clamp it like the global
		// cap so a high configured key limit cannot multiply by replicas.
		globalLimit = realtimeLocalFallbackLimit(globalLimit)
		keyLimit = realtimeLocalFallbackLimit(keyLimit)
	}
	reason = p.realtimeSessions.acquireGlobalAndKey(keyID, keyLimit, globalLimit)
	return false, reason
}

// releaseRealtimeGlobalAndKey gives back the global and per-key slots,
// whichever store admitted them. A failed Redis release is harmless: the
// lease expires on its own, and the local counter is still decremented.
func (p *Proxy) releaseRealtimeGlobalAndKey(ctx context.Context, member, keyID string, cluster bool) {
	if cluster && p.realtimeCluster != nil {
		if err := p.realtimeCluster.releaseGlobalAndKey(ctx, member, keyID); err != nil {
			p.logger.WarnContext(ctx, "Failed to release realtime cluster session slot", "error", err)
		}
	}
	p.realtimeSessions.releaseGlobalAndKey(keyID)
}

// acquireRealtimeCredential takes a credential's session slot. It mirrors
// acquireRealtimeGlobalAndKey: cluster-wide with Redis, conservative local
// fallback on a Redis error.
func (p *Proxy) acquireRealtimeCredential(
	ctx context.Context,
	member, credential string,
	limit int,
) (cluster bool, admitted bool) {
	if p.realtimeCluster != nil && limit > 0 {
		ok, err := p.realtimeCluster.acquireCredential(ctx, member, credential, limit)
		if err == nil {
			if !ok {
				return false, false
			}
			p.realtimeSessions.trackCredential(credential)
			return true, true
		}
		p.logger.WarnContext(ctx, "Realtime cluster credential admission unavailable; falling back to the per-process cap",
			"credential", credential, "error", err)
		limit = realtimeLocalFallbackLimit(limit)
	}
	if !p.realtimeSessions.acquireCredential(credential, limit) {
		return false, false
	}
	return false, true
}

// releaseRealtimeCredential gives back a credential's session slot.
func (p *Proxy) releaseRealtimeCredential(ctx context.Context, member, credential string, cluster bool) {
	if cluster && p.realtimeCluster != nil {
		if err := p.realtimeCluster.releaseCredential(ctx, member, credential); err != nil {
			p.logger.WarnContext(ctx, "Failed to release realtime cluster credential slot",
				"credential", credential, "error", err)
		}
	}
	p.realtimeSessions.releaseCredential(credential)
}

// refreshRealtimeLease extends the cluster leases of a live session. The
// session loop calls it on its ping tick; the lease outlives three ticks, so
// one missed refresh does not free a live session's slot.
func (p *Proxy) refreshRealtimeLease(
	ctx context.Context,
	member, keyID, credential string,
	clusterGlobal, clusterCredential bool,
) {
	if p.realtimeCluster == nil || (!clusterGlobal && !clusterCredential) {
		return
	}
	if !clusterGlobal {
		keyID = ""
	}
	if !clusterCredential {
		credential = ""
	}
	if err := p.realtimeCluster.refresh(ctx, member, keyID, credential); err != nil {
		p.logger.WarnContext(ctx, "Failed to refresh realtime cluster session lease", "error", err)
	}
}
