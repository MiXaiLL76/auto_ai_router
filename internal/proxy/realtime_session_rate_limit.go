package proxy

// Per-session rate limits for the client-to-provider direction.
//
// The frame limit bounds one WebSocket message, not how many messages a
// client may send: a key holding a handful of sessions could otherwise drive
// the provider and the router's relay as fast as its network allows for the
// whole session duration. A token bucket per session caps the sustained
// message rate and byte rate; a burst is allowed up to one second's worth
// (and at least one maximum-size frame, so a single legitimate large frame
// is never refused outright).

import (
	"sync"
	"time"
)

// realtimeRateLimiter is a two-dimensional token bucket (messages and bytes)
// for one session. It is not safe for concurrent use: only the client relay
// goroutine calls allow.
type realtimeRateLimiter struct {
	mu         sync.Mutex
	last       time.Time
	msgTokens  float64
	msgRate    float64 // tokens per second; <= 0 disables this dimension
	msgBurst   float64
	byteTokens float64
	byteRate   float64 // bytes per second; <= 0 disables this dimension
	byteBurst  float64
}

// newRealtimeSessionRateLimiter builds the limiter for one session.
//
// msgLimit and mbPerSecond are the configured per-second caps (<= 0 means
// unlimited). frameLimitBytes is the largest message the session accepts; the
// byte bucket's burst is at least one such frame so a single large frame is
// admitted when the bucket is full.
func newRealtimeSessionRateLimiter(msgLimit, mbPerSecond int, frameLimitBytes int64) *realtimeRateLimiter {
	if msgLimit <= 0 && mbPerSecond <= 0 {
		return nil
	}
	l := &realtimeRateLimiter{last: time.Now()}
	if msgLimit > 0 {
		l.msgRate = float64(msgLimit)
		l.msgBurst = float64(max(msgLimit, 1))
		l.msgTokens = l.msgBurst
	}
	if mbPerSecond > 0 {
		l.byteRate = float64(mbPerSecond) * 1024 * 1024
		l.byteBurst = l.byteRate
		if float64(frameLimitBytes) > l.byteBurst {
			l.byteBurst = float64(frameLimitBytes)
		}
		l.byteTokens = l.byteBurst
	}
	return l
}

// allow reports whether one message of size bytes may be sent now, consuming
// the tokens if so. A rejected message consumes nothing.
func (l *realtimeRateLimiter) allow(at time.Time, size int) bool {
	if l == nil {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if at.Before(l.last) {
		at = l.last
	}
	elapsed := at.Sub(l.last).Seconds()
	l.last = at
	if l.msgRate > 0 {
		l.msgTokens += elapsed * l.msgRate
		if l.msgTokens > l.msgBurst {
			l.msgTokens = l.msgBurst
		}
	}
	if l.byteRate > 0 {
		l.byteTokens += elapsed * l.byteRate
		if l.byteTokens > l.byteBurst {
			l.byteTokens = l.byteBurst
		}
	}
	if l.msgRate > 0 && l.msgTokens < 1 {
		return false
	}
	if l.byteRate > 0 && l.byteTokens < float64(size) {
		return false
	}
	if l.msgRate > 0 {
		l.msgTokens--
	}
	if l.byteRate > 0 {
		l.byteTokens -= float64(size)
	}
	return true
}
