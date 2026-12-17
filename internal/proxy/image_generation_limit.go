package proxy

import "sync/atomic"

// imageGenerationLimit caps, per pod, the client requests in flight at once
// for a model whose profile asks for it (server.max_concurrent_image_generations;
// see vertex.LimitsConcurrentImageGenerations). Nano Banana 3 is the first such
// model: its 8K images are large enough that an unbounded burst risks the
// pod's memory, and the final value is meant to come from a load test rather
// than a guess — 0 is no cap in the meantime.
type imageGenerationLimit struct {
	max     int64
	current atomic.Int64
}

// acquire takes a slot, or reports false at the cap.
func (l *imageGenerationLimit) acquire() bool {
	if l.max <= 0 {
		return true
	}
	if l.current.Add(1) > l.max {
		l.current.Add(-1)
		return false
	}
	return true
}

func (l *imageGenerationLimit) release() {
	if l.max > 0 {
		l.current.Add(-1)
	}
}
