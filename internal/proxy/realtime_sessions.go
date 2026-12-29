package proxy

// The registry of live realtime sessions.
//
// A realtime session outlives the HTTP request that opened it: http.Server
// .Shutdown does not wait for hijacked connections, so a session would
// simply be cut when the pod is replaced. The registry makes the sessions
// visible, so the router can close them deliberately (Qwen gets a
// session.finish, so the provider sends the last usage event) and let their
// spend reach the sinks before those are drained.
//
// The concurrent-session counters live here too: a provider caps the number
// of simultaneous sessions per account (Vertex allows 20 per project), a key
// caps how many sessions one client may hold, and a process caps how many
// sessions it serves at all. The router refuses the session that would exceed
// any of the caps instead of letting the provider reject it with an opaque
// error or the pod run out of memory.
//
// The registry keeps the in-process counters. When Redis is configured the
// admission checks run against the cluster-wide lease counters (see
// realtime_cluster_limits.go) and the registry only tracks the local sessions
// (and is the conservative fallback when Redis is unavailable). Without
// Redis the counters are per router instance: a deployment with several
// replicas then admits up to <replicas> x <limit> sessions per credential or
// key.
//
// Every limit is overridden by -1 (unlimited); a limit <= 0 is not enforced.
// The callers resolve 0 to the configured default before calling.

import (
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/monitoring"
)

// Outcome values recorded in auto_ai_router_realtime_sessions_total for a
// session refused at a limit before the WebSocket upgrade.
const (
	realtimeOutcomeCredentialLimit = "session_limit"
	realtimeOutcomeKeyLimit        = "key_session_limit"
	realtimeOutcomeGlobalLimit     = "global_session_limit"
)

// realtimeSessionRegistry tracks the live realtime sessions and the number
// of sessions per credential, per API key and in total.
type realtimeSessionRegistry struct {
	mu        sync.Mutex
	sessions  map[*realtimeSession]struct{}
	counts    map[string]int
	keyCounts map[string]int
	total     int
	metrics   *monitoring.Metrics
}

func newRealtimeSessionRegistry(metrics *monitoring.Metrics) *realtimeSessionRegistry {
	return &realtimeSessionRegistry{
		sessions:  make(map[*realtimeSession]struct{}),
		counts:    make(map[string]int),
		keyCounts: make(map[string]int),
		metrics:   metrics,
	}
}

// add registers a started session.
func (r *realtimeSessionRegistry) add(session *realtimeSession) {
	if r == nil || session == nil {
		return
	}
	r.mu.Lock()
	r.sessions[session] = struct{}{}
	r.mu.Unlock()
	if r.metrics != nil {
		r.metrics.RecordRealtimeSessionOpened(session.credential.Name, session.log.ModelID)
	}
}

// remove forgets a finished session.
func (r *realtimeSessionRegistry) remove(session *realtimeSession) {
	if r == nil || session == nil {
		return
	}
	r.mu.Lock()
	delete(r.sessions, session)
	r.mu.Unlock()
	if r.metrics != nil {
		r.metrics.RecordRealtimeSessionClosed(session.credential.Name, session.log.ModelID)
	}
}

// snapshot returns the live sessions.
func (r *realtimeSessionRegistry) snapshot() []*realtimeSession {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	sessions := make([]*realtimeSession, 0, len(r.sessions))
	for session := range r.sessions {
		sessions = append(sessions, session)
	}
	return sessions
}

// count returns the number of live sessions.
func (r *realtimeSessionRegistry) count() int {
	if r == nil {
		return 0
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.sessions)
}

// acquireGlobalAndKey reserves a process-wide slot and, when keyID is not
// empty, a slot for that key. It reports the refusal outcome ("" when the
// session may proceed). A limit <= 0 is unlimited.
//
// The two are checked and taken under one lock so a session never holds one
// slot without the other. The per-credential slot is taken separately, once
// a credential is selected: a credential at its cap is skipped in favour of
// the next one, while a key or process cap refuses the whole session.
func (r *realtimeSessionRegistry) acquireGlobalAndKey(keyID string, keyLimit, globalLimit int) string {
	if r == nil {
		return ""
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if keyID != "" && keyLimit > 0 && r.keyCounts[keyID] >= keyLimit {
		return realtimeOutcomeKeyLimit
	}
	if globalLimit > 0 && r.total >= globalLimit {
		return realtimeOutcomeGlobalLimit
	}
	r.total++
	if keyID != "" {
		r.keyCounts[keyID]++
	}
	return ""
}

// trackGlobalAndKey records a process-wide slot and a key slot that were
// already admitted by the cluster store. The local counters stay accurate so
// that a later Redis failure falls back to a count that includes these
// sessions.
func (r *realtimeSessionRegistry) trackGlobalAndKey(keyID string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.total++
	if keyID != "" {
		r.keyCounts[keyID]++
	}
}

// releaseGlobalAndKey gives back the process-wide slot and the key's slot.
func (r *realtimeSessionRegistry) releaseGlobalAndKey(keyID string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.total > 0 {
		r.total--
	}
	if keyID != "" && r.keyCounts[keyID] > 0 {
		r.keyCounts[keyID]--
		if r.keyCounts[keyID] == 0 {
			delete(r.keyCounts, keyID)
		}
	}
}

// acquireCredential reserves a session slot on a credential. It reports
// whether the session may use that credential: a limit <= 0 means unlimited.
func (r *realtimeSessionRegistry) acquireCredential(credential string, limit int) bool {
	if r == nil {
		return true
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if limit > 0 && r.counts[credential] >= limit {
		return false
	}
	r.counts[credential]++
	return true
}

// trackCredential records a credential slot already admitted by the cluster
// store, keeping the local counter accurate for the fallback path.
func (r *realtimeSessionRegistry) trackCredential(credential string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.counts[credential]++
}

// releaseCredential gives a credential's session slot back.
func (r *realtimeSessionRegistry) releaseCredential(credential string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.counts[credential] > 0 {
		r.counts[credential]--
	}
}

// CloseRealtimeSessions closes the live realtime sessions and waits for
// them to book their last usage.
//
// It runs after the HTTP server has drained and before the spend sinks are
// shut down: a session that is cut in the middle loses the money of the
// segment it was in.
//
// Every session is stopped explicitly: the client is told why the session
// ends, the provider is asked to finish (Qwen sends its last usage only
// after session.finish), and the session's own loop is cancelled, so a
// provider without a finishing handshake (Gemini) ends too.
func (p *Proxy) CloseRealtimeSessions(grace time.Duration) {
	if p == nil || p.realtimeSessions == nil {
		return
	}
	sessions := p.realtimeSessions.snapshot()
	if len(sessions) == 0 {
		return
	}
	p.logger.Info("Closing realtime sessions before shutdown",
		"count", len(sessions), "grace", grace)
	for _, session := range sessions {
		session.notifyClient("server_shutdown", "The router is shutting down; reconnect to continue the session")
		session.requestUpstreamFinish()
		session.requestShutdown()
	}
	deadline := time.Now().Add(grace)
	for time.Now().Before(deadline) {
		if p.realtimeSessions.count() == 0 {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	p.logger.Warn("Realtime sessions did not close within the grace period",
		"remaining", p.realtimeSessions.count())
}
