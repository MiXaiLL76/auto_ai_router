// Package limit holds in-process concurrency limits shared by the router and proxy.
package limit

import "sync/atomic"

// InFlight caps concurrent work at Max; 0 (or less) means no cap.
type InFlight struct {
	Max     int64
	current atomic.Int64
}

// Acquire takes a slot, or reports false at the cap.
func (l *InFlight) Acquire() bool {
	if l.Max <= 0 {
		return true
	}
	if l.current.Add(1) > l.Max {
		l.current.Add(-1)
		return false
	}
	return true
}

// Release returns a slot taken by Acquire.
func (l *InFlight) Release() {
	if l.Max > 0 {
		l.current.Add(-1)
	}
}

// Current reports the slots currently held.
func (l *InFlight) Current() int64 { return l.current.Load() }
