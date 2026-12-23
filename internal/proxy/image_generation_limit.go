package proxy

import "sync/atomic"

// imageGenerationLimit counts in-flight requests to large image models on this router.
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
