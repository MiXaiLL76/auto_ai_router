package stopinfo

import (
	"bytes"
	"io"
)

// maxPendingLine bounds the partial line an Observer holds between writes. A
// longer line is dropped unsplit (it cannot be a terminal event worth the
// memory: a streamed base64 image, a huge tool schema).
const maxPendingLine = 4 << 20

// Observer is an io.Writer that feeds complete SSE data lines to a Sink. It is
// used on routes where the provider's stream is forwarded rather than
// converted (an OpenAI-wire passthrough, Azure in compatibility mode, a native
// Responses relay): there is no converter parsing the events, but their
// finish_reason (and an Azure content_filter_results) still has to reach the
// log. A chunk without a non-null terminal marker costs one substring scan and
// no JSON decode.
//
// It never buffers more than one incomplete line, and a line it cannot hold is
// discarded rather than kept: observation must not grow with a stream.
type Observer struct {
	sink    *Sink
	pending []byte
	// skipping is set when the current line outgrew maxPendingLine: bytes up to
	// the next newline belong to the discarded line and are dropped with it,
	// while the line after it starts fresh.
	skipping bool
}

// NewObserver returns an Observer feeding sink, nil when sink is nil.
func NewObserver(sink *Sink) *Observer {
	if sink == nil {
		return nil
	}
	return &Observer{sink: sink}
}

// Write observes every complete line in p and holds the rest.
func (o *Observer) Write(p []byte) (int, error) {
	if o == nil || len(p) == 0 {
		return len(p), nil
	}
	n := len(p)
	// During the tail of an oversized line only its newline matters: the line
	// itself is discarded, and dropping the newline with it would glue the next
	// line's start onto nothing (and lose that line's marker if it were there).
	if o.skipping {
		end := bytes.IndexByte(p, '\n')
		if end < 0 {
			return n, nil
		}
		o.skipping = false
		p = p[end+1:]
		if len(p) == 0 {
			return n, nil
		}
	}
	o.pending = append(o.pending, p...)
	for {
		end := bytes.IndexByte(o.pending, '\n')
		if end < 0 {
			break
		}
		o.observeLine(o.pending[:end])
		o.pending = o.pending[end+1:]
	}
	if len(o.pending) > maxPendingLine {
		o.pending = nil
		o.skipping = true
	}
	if len(o.pending) == 0 {
		// Release the backing array of a drained buffer rather than keeping the
		// largest line of the stream alive for the rest of it.
		o.pending = nil
	}
	return n, nil
}

// observeLine feeds one SSE line's data (a "data: {...}" payload or a bare
// JSON object) to the sink.
func (o *Observer) observeLine(line []byte) {
	line = bytes.TrimSuffix(line, []byte("\r"))
	payload := line
	if rest, ok := bytes.CutPrefix(line, []byte("data:")); ok {
		payload = bytes.TrimPrefix(rest, []byte(" "))
	}
	payload = bytes.TrimSpace(payload)
	if len(payload) == 0 || bytes.Equal(payload, []byte("[DONE]")) || payload[0] != '{' {
		return
	}
	o.sink.ObservePayload(payload)
}

// Tee returns src wrapped so that every byte read is also observed, or src
// itself when the observer is nil.
func (o *Observer) Tee(src io.Reader) io.Reader {
	if o == nil {
		return src
	}
	return io.TeeReader(src, o)
}
