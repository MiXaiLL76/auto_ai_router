package reqbody

import (
	"errors"
	"io"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"
)

func TestLimiter(t *testing.T) {
	var last atomic.Int64
	l := NewLimiter(100, func(n int64) { last.Store(n) })
	steps := []struct {
		add  int64
		try  bool
		ok   bool
		cur  int64
		desc string
	}{
		{add: 60, try: true, ok: true, cur: 60},
		{add: 50, try: true, ok: false, cur: 60},
		{add: 40, try: true, ok: true, cur: 100},
		{add: 1, try: true, ok: false, cur: 100},
		{add: 30, cur: 130},
		{add: -90, cur: 40},
		{add: 50, try: true, ok: true, cur: 90},
	}
	for i, s := range steps {
		if s.try {
			if got := l.tryAdd(s.add); got != s.ok {
				t.Fatalf("step %d: tryAdd(%d) = %v", i, s.add, got)
			}
		} else {
			l.add(s.add)
		}
		if l.InFlight() != s.cur || last.Load() != s.cur {
			t.Fatalf("step %d: InFlight = %d, onChange saw %d, want %d", i, l.InFlight(), last.Load(), s.cur)
		}
	}
	unlimited := NewLimiter(0, nil)
	if !unlimited.tryAdd(1<<40) || unlimited.InFlight() != 1<<40 {
		t.Fatalf("a limiter without a max refused or miscounted")
	}
	var nilLimiter *Limiter
	if !nilLimiter.tryAdd(1) || nilLimiter.InFlight() != 0 {
		t.Fatalf("nil limiter refused or counted")
	}
}

func TestLimiterConcurrent(t *testing.T) {
	const limit = 1000
	l := NewLimiter(limit, nil)
	var over atomic.Bool
	var wg sync.WaitGroup
	for g := range 16 {
		wg.Go(func() {
			for i := range 2000 {
				n := int64(1 + (g+i)%300)
				if l.tryAdd(n) {
					if l.InFlight() > limit {
						over.Store(true)
					}
					l.add(-n)
				}
			}
		})
	}
	wg.Wait()
	if over.Load() || l.InFlight() != 0 {
		t.Fatalf("over limit = %v, InFlight = %d", over.Load(), l.InFlight())
	}
}

// failReader fails the test on any read.
type failReader struct{ t *testing.T }

func (r failReader) Read([]byte) (int, error) {
	r.t.Fatalf("body read before the size and limiter checks")
	return 0, io.EOF
}

func TestReadRefusesBeforeReading(t *testing.T) {
	lim := NewLimiter(100, nil)
	if _, err := Read(failReader{t}, 101, 100, lim); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("Content-Length over max = %v, want ErrTooLarge", err)
	}
	held := FromBytes(make([]byte, 60), lim)
	if _, err := Read(failReader{t}, 50, 1000, lim); !errors.Is(err, ErrOverloaded) {
		t.Fatalf("Content-Length over the limiter = %v, want ErrOverloaded", err)
	}
	if lim.InFlight() != 60 {
		t.Fatalf("InFlight = %d after refusals", lim.InFlight())
	}
	held.Release()
	b, err := Read(strings.NewReader(`{"a":1}`), 7, 1000, lim)
	if err != nil || lim.InFlight() != 7 {
		t.Fatalf("after Release: %v, InFlight %d", err, lim.InFlight())
	}
	b.Release()
}

func TestReadChunked(t *testing.T) {
	big := `{"a":"` + strings.Repeat("x", 3*minGrowStep+17) + `"}`
	for _, tc := range []struct {
		name string
		in   string
		cl   int64
		r    func(string) io.Reader
	}{
		{"known length", big, int64(len(big)), func(s string) io.Reader { return strings.NewReader(s) }},
		{"chunked", big, -1, func(s string) io.Reader { return strings.NewReader(s) }},
		{"chunked one byte", `{"model":"m"}`, -1, func(s string) io.Reader { return iotest.OneByteReader(strings.NewReader(s)) }},
		{"chunked data and EOF", big, -1, func(s string) io.Reader { return iotest.DataErrReader(strings.NewReader(s)) }},
		{"zero length header with a body", `{"a":1}`, 0, func(s string) io.Reader { return strings.NewReader(s) }},
		{"short body", `{"a":1}`, 100, func(s string) io.Reader { return strings.NewReader(s) }},
		{"empty", ``, -1, func(s string) io.Reader { return strings.NewReader(s) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lim := NewLimiter(0, nil)
			b, err := Read(tc.r(tc.in), tc.cl, 1<<30, lim)
			if err != nil {
				t.Fatal(err)
			}
			if string(b.Bytes()) != tc.in || b.Valid() != (tc.in != "") {
				t.Fatalf("Read = %d bytes, valid %v", len(b.Bytes()), b.Valid())
			}
			if lim.InFlight() < int64(len(tc.in)) || lim.InFlight() != bufCap(b) {
				t.Fatalf("InFlight = %d for %d bytes, cap %d", lim.InFlight(), len(tc.in), bufCap(b))
			}
			b.Release()
			if lim.InFlight() != 0 {
				t.Fatalf("InFlight = %d after Release", lim.InFlight())
			}
		})
	}
}

func TestReadChunkedLimits(t *testing.T) {
	big := strings.Repeat("x", 3*minGrowStep)
	lim := NewLimiter(0, nil)
	if _, err := Read(strings.NewReader(big), -1, int64(len(big)-1), lim); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("chunked over max = %v", err)
	}
	if b, err := Read(strings.NewReader(big), -1, int64(len(big)), lim); err != nil || len(b.Bytes()) != len(big) {
		t.Fatalf("chunked at max = %v", err)
	} else {
		b.Release()
	}
	if _, err := Read(strings.NewReader(big), int64(len(big)-1), int64(len(big)-1), lim); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("body longer than its Content-Length = %v", err)
	}
	if _, err := Read(strings.NewReader("x"), -1, 0, lim); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("one byte with max 0 = %v", err)
	}
	if b, err := Read(strings.NewReader(""), -1, 0, lim); err != nil || len(b.Bytes()) != 0 {
		t.Fatalf("empty with max 0 = %v", err)
	} else {
		b.Release()
	}
	small := NewLimiter(2*minGrowStep, nil)
	if _, err := Read(strings.NewReader(big), -1, 1<<30, small); !errors.Is(err, ErrOverloaded) {
		t.Fatalf("chunked over the limiter = %v", err)
	}
	broken := iotest.TimeoutReader(iotest.HalfReader(strings.NewReader(big)))
	if _, err := Read(broken, -1, 1<<30, small); !errors.Is(err, iotest.ErrTimeout) {
		t.Fatalf("reader error = %v", err)
	}
	if lim.InFlight() != 0 || small.InFlight() != 0 {
		t.Fatalf("refused reads kept charges: %d, %d", lim.InFlight(), small.InFlight())
	}
}

func TestRefundOnce(t *testing.T) {
	var refunds atomic.Int64
	lim := NewLimiter(0, func(n int64) {
		if n == 0 {
			refunds.Add(1)
		}
	})
	for range 200 {
		b := FromBytes([]byte(`{"model":"m"}`), lim)
		d := b.Derive([]byte(`{"x":1}`))
		_ = d.Hold()
		var wg sync.WaitGroup
		start := make(chan struct{})
		for i := range 8 {
			wg.Go(func() {
				<-start
				if i%2 == 0 {
					b.Commit()
				}
				d.Release()
			})
		}
		close(start)
		wg.Wait()
		if lim.InFlight() != 0 {
			t.Fatalf("InFlight = %d", lim.InFlight())
		}
	}
	if refunds.Load() < 200 {
		t.Fatalf("InFlight reached 0 only %d times", refunds.Load())
	}
}

func TestCleanupRefundsLeakedBody(t *testing.T) {
	lim := NewLimiter(0, nil)
	func() {
		b := FromBytes([]byte(`{"leaked":true}`), lim)
		b.Derive([]byte(`{"derived":true}`))
	}()
	deadline := time.Now().Add(10 * time.Second)
	for lim.InFlight() != 0 {
		if time.Now().After(deadline) {
			t.Fatalf("leaked body not refunded: InFlight = %d", lim.InFlight())
		}
		runtime.GC()
		time.Sleep(10 * time.Millisecond)
	}
}
