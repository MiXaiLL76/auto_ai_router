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
// The concurrent-session counter lives here too: a provider caps the number
// of simultaneous sessions per account (Vertex allows 20 per project), and
// the router refuses the session that would exceed the cap instead of
// letting the provider reject it with an opaque error.
//
// The counter is per router instance. A deployment with several replicas
// therefore admits up to <replicas> x <limit> sessions per credential; the
// provider's own quota is the hard limit. Sharing the counter between
// replicas needs the Redis-backed session store the router already has for
// sticky routing.

import (
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/monitoring"
)

// realtimeSessionRegistry tracks the live realtime sessions and the number
// of sessions per credential.
type realtimeSessionRegistry struct {
	mu       sync.Mutex
	sessions map[*realtimeSession]struct{}
	counts   map[string]int
	metrics  *monitoring.Metrics
}

func newRealtimeSessionRegistry(metrics *monitoring.Metrics) *realtimeSessionRegistry {
	return &realtimeSessionRegistry{
		sessions: make(map[*realtimeSession]struct{}),
		counts:   make(map[string]int),
		metrics:  metrics,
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

// acquire reserves a session slot on a credential. It reports whether the
// session may start: a limit of zero means the credential has no limit.
func (r *realtimeSessionRegistry) acquire(credential string, limit int) bool {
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

// release gives a session slot back.
func (r *realtimeSessionRegistry) release(credential string) {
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
