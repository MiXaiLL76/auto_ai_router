package reqbody

import (
	"io"
	"runtime"
)

const (
	minGrowStep = 64 << 10
	maxGrowStep = 4 << 20
)

// Read checks maxBytes and charges lim before the first byte when contentLength >= 0, and per growth step when chunked.
// It reads into one exact-size buffer and indexes the top-level object in one jsontext pass.
// Invalid JSON, a non-object, empty or multipart input give Valid()==false, not an error.
// A negative maxBytes reads without a size limit.
func Read(r io.Reader, contentLength, maxBytes int64, lim *Limiter) (*Body, error) {
	if maxBytes >= 0 && contentLength > maxBytes {
		return nil, ErrTooLarge
	}
	acct := &account{lim: lim}
	var buf []byte
	if contentLength > 0 {
		if !acct.tryCharge(contentLength) {
			return nil, ErrOverloaded
		}
		buf = make([]byte, 0, contentLength)
	}
	buf, err := readAll(r, buf, maxBytes, acct)
	if err != nil {
		acct.refundAll()
		return nil, err
	}
	return ingest(buf, acct), nil
}

// FromBytes takes ownership of buf and charges its capacity to lim without refusal.
func FromBytes(buf []byte, lim *Limiter) *Body {
	acct := &account{lim: lim}
	acct.charge(int64(cap(buf)))
	return ingest(buf, acct)
}

// readAll appends r to buf, growing it in charged steps; a full buffer is probed for one more byte before it grows.
func readAll(r io.Reader, buf []byte, maxBytes int64, acct *account) ([]byte, error) {
	for {
		if len(buf) < cap(buf) {
			n, err := r.Read(buf[len(buf):cap(buf)])
			buf = buf[:len(buf)+n]
			if err == io.EOF {
				return buf, nil
			}
			if err != nil {
				return nil, err
			}
			continue
		}
		n, err := r.Read(acct.probe[:])
		if n == 0 {
			if err == io.EOF {
				return buf, nil
			}
			if err != nil {
				return nil, err
			}
			continue
		}
		if maxBytes >= 0 && int64(len(buf)) >= maxBytes {
			return nil, ErrTooLarge
		}
		newCap := int64(cap(buf) + min(max(cap(buf), minGrowStep), maxGrowStep))
		if maxBytes >= 0 && newCap > maxBytes {
			newCap = maxBytes
		}
		if !acct.tryCharge(newCap - int64(cap(buf))) {
			return nil, ErrOverloaded
		}
		grown := make([]byte, len(buf), newCap)
		copy(grown, buf)
		grown = append(grown, acct.probe[0])
		buf = grown
		if err == io.EOF {
			return buf, nil
		}
		if err != nil {
			return nil, err
		}
	}
}

// ingest builds the group and the first view of a client body; acct already holds cap(data).
func ingest(data []byte, acct *account) *Body {
	g := &group{acct: acct}
	runtime.SetFinalizer(acct, (*account).refundAll)
	root := &g.rootBuf
	out, ms, table, anomaly, valid := parseRoot(data, g.rootMembers[:0])
	root.data, root.members, root.table = out, ms, table
	root.indexed, root.valid = true, valid
	root.charged = int64(cap(data))
	if anomaly != 0 {
		canonicalized.Add(1)
		acct.charge(int64(cap(out)) - root.charged)
		root.charged = int64(cap(out))
	}
	g.root, g.anomaly = root, anomaly
	g.bufArr[0] = root
	g.bufs = g.bufArr[:1]
	g.view = Body{g: g, buf: root}
	return &g.view
}
