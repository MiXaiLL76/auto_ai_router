package proxy

import (
	"errors"
	"io"
	"net/http"
	"sync"
)

// releaseBodyMinBytes is the body size from which release_request_body applies.
const releaseBodyMinBytes = 64 << 10

var errRequestBodyReleased = errors.New("request body released")

func (p *Proxy) releasesBody(body []byte) bool {
	return p.releaseRequestBody && len(body) >= releaseBodyMinBytes
}

// releaseBodyAfterSend makes req, built with body, drop body once it is sent.
// The returned func, called when the client's Do returns, ends resends of it.
func (p *Proxy) releaseBodyAfterSend(req *http.Request, body []byte) (sent func()) {
	if !p.releasesBody(body) {
		return func() {}
	}
	src := &releasableBody{buf: body}
	req.Body = &droppingReader{buf: body}
	req.GetBody = src.reader
	return src.release
}

// takeFallbackBody returns proxyBody for TryFallbackProxy, the last one to send the request:
// a body to release is dropped here, so that only the fallback holds it. A 2xx answer (status)
// keeps it: without a fallback it is processed as a success, which may need the body.
func (p *Proxy) takeFallbackBody(prepared *orchestratedRequest, body, proxyBody *[]byte, status int) []byte {
	taken := *proxyBody
	if p.releasesBody(taken) && status >= http.StatusBadRequest {
		*body, *proxyBody = nil, nil
		prepared.releaseBodies()
	}
	return taken
}

// releasableBody serves http.Request.GetBody until it is released.
type releasableBody struct {
	mu  sync.Mutex
	buf []byte
}

func (b *releasableBody) reader() (io.ReadCloser, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.buf == nil {
		return nil, errRequestBodyReleased
	}
	return &droppingReader{buf: b.buf}, nil
}

func (b *releasableBody) release() {
	b.mu.Lock()
	b.buf = nil
	b.mu.Unlock()
}

// droppingReader drops its buffer at the end or on Close, which the transport may call during a Read.
type droppingReader struct {
	mu  sync.Mutex
	buf []byte
}

func (r *droppingReader) Read(dst []byte) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	n := copy(dst, r.buf)
	r.buf = r.buf[n:]
	if len(r.buf) == 0 {
		r.buf = nil
		if n == 0 && len(dst) > 0 {
			return 0, io.EOF
		}
	}
	return n, nil
}

func (r *droppingReader) Close() error {
	r.mu.Lock()
	r.buf = nil
	r.mu.Unlock()
	return nil
}
