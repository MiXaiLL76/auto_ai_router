package reqbody

import "sync/atomic"

// Limiter counts body bytes held by requests in flight; maxBytes <= 0 counts without refusing.
type Limiter struct {
	max      int64
	cur      atomic.Int64
	onChange func(int64)
}

// NewLimiter returns a Limiter that refuses a charge past maxBytes and reports every new total to onChange.
func NewLimiter(maxBytes int64, onChange func(inFlight int64)) *Limiter {
	return &Limiter{max: maxBytes, onChange: onChange}
}

// InFlight returns the body bytes held now.
func (l *Limiter) InFlight() int64 {
	if l == nil {
		return 0
	}
	return l.cur.Load()
}

func (l *Limiter) tryAdd(n int64) bool {
	if l == nil {
		return true
	}
	for {
		cur := l.cur.Load()
		if l.max > 0 && cur+n > l.max {
			return false
		}
		if l.cur.CompareAndSwap(cur, cur+n) {
			l.changed(cur + n)
			return true
		}
	}
}

func (l *Limiter) add(n int64) {
	if l == nil || n == 0 {
		return
	}
	l.changed(l.cur.Add(n))
}

func (l *Limiter) changed(cur int64) {
	if l.onChange != nil {
		l.onChange(cur)
	}
}

// account is a group's charge on its limiter; its finalizer refunds what a leaked group did not free.
type account struct {
	lim   *Limiter
	held  atomic.Int64
	probe [1]byte // the byte read past a full buffer
}

func (a *account) tryCharge(n int64) bool {
	if !a.lim.tryAdd(n) {
		return false
	}
	a.held.Add(n)
	return true
}

func (a *account) charge(n int64) {
	a.lim.add(n)
	a.held.Add(n)
}

func (a *account) refund(n int64) {
	a.held.Add(-n)
	a.lim.add(-n)
}

func (a *account) refundAll() {
	if n := a.held.Swap(0); n != 0 {
		a.lim.add(-n)
	}
}
