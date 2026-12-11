package reqbody

import (
	"io"
	"sync"
)

// reader streams a snapshot of a view's output and drops it at EOF or Close; Close may run concurrently with Read and WriteTo.
type reader struct {
	mu     sync.Mutex
	chunks [][]byte
	inline [12][]byte
	closed bool
}

func (r *reader) Read(p []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return 0, errReaderClosed
	}
	if len(r.chunks) == 0 {
		r.drop()
		if len(p) == 0 {
			return 0, nil
		}
		return 0, io.EOF
	}
	n := 0
	for n < len(p) && len(r.chunks) > 0 {
		c := copy(p[n:], r.chunks[0])
		n += c
		if c == len(r.chunks[0]) {
			r.chunks[0] = nil
			r.chunks = r.chunks[1:]
		} else {
			r.chunks[0] = r.chunks[0][c:]
		}
	}
	if len(r.chunks) == 0 {
		r.drop()
	}
	return n, nil
}

func (r *reader) WriteTo(w io.Writer) (int64, error) {
	var n int64
	for {
		r.mu.Lock()
		if r.closed {
			r.mu.Unlock()
			return n, errReaderClosed
		}
		if len(r.chunks) == 0 {
			r.drop()
			r.mu.Unlock()
			return n, nil
		}
		c := r.chunks[0]
		r.mu.Unlock()
		m, err := w.Write(c)
		n += int64(m)
		if err == nil && m < len(c) {
			err = io.ErrShortWrite
		}
		r.mu.Lock()
		if !r.closed {
			if err != nil {
				r.chunks[0] = c[m:]
			} else {
				r.chunks[0] = nil
				r.chunks = r.chunks[1:]
			}
		}
		r.mu.Unlock()
		if err != nil {
			return n, err
		}
	}
}

func (r *reader) Close() error {
	r.mu.Lock()
	r.closed = true
	r.drop()
	r.mu.Unlock()
	return nil
}

func (r *reader) drop() {
	r.chunks = nil
	r.inline = [len(r.inline)][]byte{}
}
