// Package reqbody holds the one JSON request body of a request; nothing else keeps body bytes.
package reqbody

import (
	"bytes"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"net/http"
	"runtime"
	"runtime/debug"
	"slices"
	"sync"
	"sync/atomic"
	"unicode/utf8"
)

var (
	// ErrTooLarge is a body over the max size; the caller answers 413.
	ErrTooLarge = errors.New("reqbody: body over max size")
	// ErrOverloaded is a body that does not fit the limiter; the caller answers 503 with Retry-After: 1.
	ErrOverloaded = errors.New("reqbody: body bytes in flight over limit")
	// ErrReleased is an access to a freed body.
	ErrReleased = errors.New("reqbody: body released")
	// ErrInvalidValue is an edit with an invalid JSON value or name, or an edit of a body that is not an object.
	ErrInvalidValue = errors.New("reqbody: invalid JSON value")
	// ErrUndeclared is a rule output that changes a field outside the names given to Apply.
	ErrUndeclared = errors.New("reqbody: rule changed a field it did not declare")

	errReaderClosed = errors.New("reqbody: reader closed")
)

// largeValue is the edit value size from which the value belongs to the group and is charged.
const largeValue = 64 << 10

var (
	lbrace = []byte("{")
	rbrace = []byte("}")
	comma  = []byte(",")
)

var flattens, canonicalized atomic.Int64

// Flattens returns the number of Bytes calls that copied an edited view.
func Flattens() int64 { return flattens.Load() }

// Canonicalized returns the number of rare bodies rewritten by Read or FromBytes.
func Canonicalized() int64 { return canonicalized.Load() }

// group owns every buffer of one request: the client body, derived bodies, flattens and large edit values.
type group struct {
	mu         sync.Mutex
	acct       *account
	root       *buffer
	anomaly    Anomaly
	committed  bool
	released   bool
	bufs       []*buffer
	releasedAt []byte

	view        Body
	rootBuf     buffer
	bufArr      [4]*buffer
	rootMembers [lookupThreshold]member
}

// buffer is one byte slice of a group with its top-level index, built on first use.
type buffer struct {
	data    []byte
	members []member
	table   []uint32
	freedAt []byte
	charged int64
	holds   int
	indexed bool
	valid   bool
	freed   bool
}

// edit is a change of one top-level member in one view.
type edit struct {
	name string
	orig int     // index of the replaced or deleted buffer member, -1 for an added member
	key  []byte  // quoted name and colon of an added member
	val  []byte  // nil with big == nil deletes the member orig
	big  *buffer // group buffer holding a large value
}

func (e *edit) value() []byte {
	v := e.val
	if e.big != nil {
		v = e.big.data
	}
	return v[:len(v):len(v)]
}

func (e *edit) deletes() bool {
	return e.val == nil && e.big == nil
}

// hold is one Hold of a view: every buffer it pins.
type hold struct {
	bufs []*buffer
}

// Body is one view of a request body: a buffer of its group plus this view's own edits.
type Body struct {
	g      *group
	buf    *buffer
	edits  []edit // replaced and deleted members ordered by orig, then added members in set order
	nrepl  int    // edits[:nrepl] replace or delete buffer members
	shared bool   // edits is shared with another view and is copied before a change
	flat   *buffer
	holds  []*hold
}

// newBufferLocked registers data as a buffer of g and charges it without refusal.
func (g *group) newBufferLocked(data []byte) *buffer {
	buf := &buffer{data: data}
	if g.released {
		buf.freed, buf.data, buf.freedAt = true, nil, g.releasedAt
		return buf
	}
	buf.charged = int64(cap(data))
	g.acct.charge(buf.charged)
	g.bufs = append(g.bufs, buf)
	return buf
}

func (g *group) freeLocked(buf *buffer, stack []byte) {
	if buf.freed {
		return
	}
	buf.freed = true
	buf.data, buf.members, buf.table = nil, nil, nil
	buf.freedAt = stack
	g.acct.refund(buf.charged)
	buf.charged = 0
}

func releaseStack() []byte {
	if debugRelease {
		return debug.Stack()
	}
	return nil
}

func (buf *buffer) indexLocked() {
	if buf.indexed || buf.freed {
		return
	}
	buf.indexed = true
	ms, _, err := scanObject(buf.data, nil)
	if err != nil {
		return
	}
	table, dup := indexNames(buf.data, ms)
	if dup {
		return
	}
	buf.members, buf.table, buf.valid = ms, table, true
}

func (buf *buffer) find(name string) int {
	return lookup(buf.data, buf.members, buf.table, name)
}

// value returns the raw value of member i.
func (buf *buffer) value(i int) []byte {
	m := &buf.members[i]
	return buf.data[m.valStart:m.valEnd:m.valEnd]
}

// freedLocked returns the freed buffer this view reads, nil when there is none.
func (b *Body) freedLocked() *buffer {
	if b.buf.freed {
		return b.buf
	}
	for i := range b.edits {
		if big := b.edits[i].big; big != nil && big.freed {
			return big
		}
	}
	return nil
}

// liveLocked reports whether this view can be read; under reqbodydebug a freed view panics.
func (b *Body) liveLocked() bool {
	freed := b.freedLocked()
	if freed == nil {
		b.buf.indexLocked()
		return true
	}
	if debugRelease {
		panic("reqbody: body used after release; released at:\n" + string(freed.freedAt))
	}
	return false
}

func (b *Body) live() bool {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	return b.liveLocked()
}

// replEdit returns the edit of buffer member i, or the position for one and false.
func (b *Body) replEdit(i int) (int, bool) {
	for k := range b.nrepl {
		if o := b.edits[k].orig; o >= i {
			return k, o == i
		}
	}
	return b.nrepl, false
}

func (b *Body) addedEdit(name string) int {
	for k := b.nrepl; k < len(b.edits); k++ {
		if b.edits[k].name == name {
			return k
		}
	}
	return -1
}

// own gives this view its own copy of a shared edit list.
func (b *Body) own() {
	if b.shared {
		b.edits = slices.Clone(b.edits)
		b.shared = false
	}
}

// pinLocked adds buf to every hold of this view.
func (b *Body) pinLocked(buf *buffer) {
	for _, h := range b.holds {
		h.bufs = append(h.bufs, buf)
		buf.holds++
	}
}

func (b *Body) fieldLocked(name string) ([]byte, bool) {
	if !b.buf.valid {
		return nil, false
	}
	if i := b.buf.find(name); i >= 0 {
		k, ok := b.replEdit(i)
		if !ok {
			return b.buf.value(i), true
		}
		if !b.edits[k].deletes() {
			return b.edits[k].value(), true
		}
	}
	if k := b.addedEdit(name); k >= 0 {
		return b.edits[k].value(), true
	}
	return nil, false
}

func (b *Body) touchedLocked() {
	if b.flat != nil && b.flat.holds == 0 {
		b.g.freeLocked(b.flat, nil)
	}
	b.flat = nil
}

// newEditLocked returns an edit that sets name to val, which the view owns from now on.
func (b *Body) newEditLocked(name string, orig int, val []byte) edit {
	e := edit{name: name, orig: orig}
	if len(val) >= largeValue {
		e.big = b.g.newBufferLocked(val)
		b.pinLocked(e.big)
	} else {
		e.val = val
	}
	return e
}

// setLocked sets name to val, which the view owns from now on; an equal value is no edit.
func (b *Body) setLocked(name string, val []byte) {
	if i := b.buf.find(name); i >= 0 {
		k, ok := b.replEdit(i)
		switch {
		case !ok:
			if bytes.Equal(b.buf.value(i), val) {
				return
			}
			b.own()
			b.edits = slices.Insert(b.edits, k, b.newEditLocked(name, i, val))
			b.nrepl++
			b.touchedLocked()
			return
		case !b.edits[k].deletes():
			if bytes.Equal(b.edits[k].value(), val) {
				return
			}
			b.own()
			if bytes.Equal(b.buf.value(i), val) {
				b.edits = slices.Delete(b.edits, k, k+1)
				b.nrepl--
			} else {
				b.edits[k] = b.newEditLocked(name, i, val)
			}
			b.touchedLocked()
			return
		}
	}
	if k := b.addedEdit(name); k >= 0 {
		if bytes.Equal(b.edits[k].value(), val) {
			return
		}
		b.own()
		key := b.edits[k].key
		b.edits[k] = b.newEditLocked(name, -1, val)
		b.edits[k].key = key
	} else {
		b.own()
		e := b.newEditLocked(name, -1, val)
		e.key, _ = jsontext.AppendQuote(make([]byte, 0, len(name)+3), name)
		e.key = append(e.key, ':')
		b.edits = append(b.edits, e)
	}
	b.touchedLocked()
}

func (b *Body) deleteLocked(name string) {
	if i := b.buf.find(name); i >= 0 {
		k, ok := b.replEdit(i)
		if !ok {
			b.own()
			b.edits = slices.Insert(b.edits, k, edit{name: name, orig: i})
			b.nrepl++
			b.touchedLocked()
			return
		}
		if !b.edits[k].deletes() {
			b.own()
			b.edits[k] = edit{name: name, orig: i}
			b.touchedLocked()
			return
		}
	}
	if k := b.addedEdit(name); k >= 0 {
		b.own()
		b.edits = slices.Delete(b.edits, k, k+1)
		b.touchedLocked()
	}
}

// walkLocked yields the output of this view; runs of untouched members go out as one buffer range.
func (b *Body) walkLocked(yield func([]byte)) {
	data := b.buf.data
	if len(b.edits) == 0 {
		yield(data)
		return
	}
	ms := b.buf.members
	yield(lbrace)
	first, next := true, 0
	for k := range b.nrepl {
		e := &b.edits[k]
		if e.deletes() {
			if next < e.orig {
				if !first {
					yield(comma)
				}
				first = false
				yield(data[ms[next].keyStart:ms[e.orig-1].valEnd])
			}
		} else {
			if !first {
				yield(comma)
			}
			first = false
			yield(data[ms[next].keyStart:ms[e.orig].valStart])
			yield(e.value())
		}
		next = e.orig + 1
	}
	if next < len(ms) {
		if !first {
			yield(comma)
		}
		first = false
		yield(data[ms[next].keyStart:ms[len(ms)-1].valEnd])
	}
	for k := b.nrepl; k < len(b.edits); k++ {
		if !first {
			yield(comma)
		}
		first = false
		yield(b.edits[k].key)
		yield(b.edits[k].value())
	}
	yield(rbrace)
}

func (b *Body) lenLocked() int64 {
	if len(b.edits) == 0 {
		return int64(len(b.buf.data))
	}
	var n int64
	b.walkLocked(func(c []byte) { n += int64(len(c)) })
	return n
}

func (b *Body) readerLocked() *reader {
	r := &reader{}
	r.chunks = r.inline[:0]
	b.walkLocked(func(c []byte) { r.chunks = append(r.chunks, c) })
	if len(r.chunks) > len(r.inline) {
		r.inline = [len(r.inline)][]byte{}
	}
	return r
}

// Valid reports whether the body is one JSON object.
func (b *Body) Valid() bool {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	return b.liveLocked() && b.buf.valid
}

// Anomaly reports which rare shapes Read or FromBytes rewrote.
func (b *Body) Anomaly() Anomaly {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return 0
	}
	return b.g.anomaly
}

// Has reports whether the top-level member exists, null included.
func (b *Body) Has(name string) bool {
	_, ok := b.Field(name)
	return ok
}

// Field returns the raw value of a top-level member; the value is borrowed and must not be kept.
func (b *Body) Field(name string) (jsontext.Value, bool) {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return nil, false
	}
	return b.fieldLocked(name)
}

// String returns an unescaped copy of a top-level string member.
func (b *Body) String(name string) (string, bool) {
	v, ok := b.Field(name)
	if !ok || v.Kind() != '"' {
		return "", false
	}
	if bytes.IndexByte(v, '\\') < 0 {
		return string(v[1 : len(v)-1]), true
	}
	s, err := jsontext.AppendUnquote(nil, v)
	if err != nil {
		return "", false
	}
	return string(s), true
}

// Contains reports whether needle occurs in the bytes this view would send.
func (b *Body) Contains(needle string) bool {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return false
	}
	nb := []byte(needle)
	if len(b.edits) == 0 || len(nb) == 0 {
		return bytes.Contains(b.buf.data, nb)
	}
	keep := len(nb) - 1
	var tailBuf, jointBuf [128]byte
	tail := tailBuf[:0]
	found := false
	b.walkLocked(func(c []byte) {
		if found {
			return
		}
		if len(tail) > 0 {
			joint := append(append(jointBuf[:0], tail...), c[:min(len(c), keep)]...)
			if bytes.Contains(joint, nb) {
				found = true
				return
			}
		}
		if bytes.Contains(c, nb) {
			found = true
			return
		}
		if len(c) >= keep {
			tail = append(tail[:0], c[len(c)-keep:]...)
		} else if tail = append(tail, c...); len(tail) > keep {
			tail = append(tail[:0], tail[len(tail)-keep:]...)
		}
	})
	return found
}

// FieldContains reports whether needle occurs in the value of a top-level member.
func (b *Body) FieldContains(name, needle string) bool {
	v, ok := b.Field(name)
	return ok && bytes.Contains(v, []byte(needle))
}

// eachSelectedLocked yields the members of names in output order: quoted key with colon, then value.
func (b *Body) eachSelectedLocked(names []string, yield func(key []byte, colon bool, val []byte)) {
	data, ms := b.buf.data, b.buf.members
	k := 0
	for i := range ms {
		for k < b.nrepl && b.edits[k].orig < i {
			k++
		}
		if !slices.ContainsFunc(names, func(n string) bool { return nameIs(data, &ms[i], n) }) {
			continue
		}
		key := data[ms[i].keyStart:ms[i].keyEnd]
		switch {
		case k < b.nrepl && b.edits[k].orig == i:
			if !b.edits[k].deletes() {
				yield(key, true, b.edits[k].value())
			}
		default:
			yield(key, true, b.buf.value(i))
		}
	}
	for k := b.nrepl; k < len(b.edits); k++ {
		if e := &b.edits[k]; slices.Contains(names, e.name) {
			yield(e.key, false, e.value())
		}
	}
}

// Subset returns a new object of the present names in output order with their values byte-exact.
func (b *Body) Subset(names ...string) []byte {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() || !b.buf.valid {
		return nil
	}
	n := 2
	b.eachSelectedLocked(names, func(key []byte, _ bool, val []byte) {
		n += len(key) + len(val) + 2
	})
	out := append(make([]byte, 0, n), '{')
	b.eachSelectedLocked(names, func(key []byte, colon bool, val []byte) {
		if len(out) > 1 {
			out = append(out, ',')
		}
		out = append(out, key...)
		if colon {
			out = append(out, ':')
		}
		out = append(out, val...)
	})
	return append(out, '}')
}

// Edited reports whether this view's output differs from the body Read or FromBytes received.
func (b *Body) Edited() bool {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return false
	}
	return len(b.edits) > 0 || b.buf != b.g.root || b.g.anomaly != 0
}

// Set replaces a top-level member in place or appends it at the end; v is copied.
func (b *Body) Set(name string, v jsontext.Value) error {
	v = bytes.Trim(v, " \t\r\n")
	if !v.IsValid() || !utf8.ValidString(name) {
		return ErrInvalidValue
	}
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return ErrReleased
	}
	if !b.buf.valid {
		return ErrInvalidValue
	}
	b.setLocked(name, bytes.Clone(v))
	return nil
}

// SetString sets a top-level member to a JSON string.
func (b *Body) SetString(name, s string) error {
	v, err := jsontext.AppendQuote(nil, s)
	if err != nil || !utf8.ValidString(name) {
		return ErrInvalidValue
	}
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return ErrReleased
	}
	if !b.buf.valid {
		return ErrInvalidValue
	}
	b.setLocked(name, v)
	return nil
}

// Delete removes a top-level member.
func (b *Body) Delete(name string) {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() || !b.buf.valid {
		return
	}
	b.deleteLocked(name)
}

// Apply runs fn on Subset(names) and turns the difference into edits of this view.
// A changed or added name becomes Set, a missing name becomes Delete, the same slice or equal bytes mean no edit.
// An output name outside names gives ErrUndeclared when the body has it and is set otherwise;
// under reqbody_strict both panic. With names == nil or an invalid body fn gets Bytes() and a
// different output switches this view to Derive(out).
func (b *Body) Apply(names []string, fn func(subset []byte) ([]byte, error)) error {
	if !b.live() {
		return ErrReleased
	}
	if names == nil || !b.Valid() {
		return b.applyWhole(fn)
	}
	sub := b.Subset(names...)
	out, err := fn(sub)
	if err != nil {
		return err
	}
	if sameBytes(sub, out) {
		return nil
	}
	outMembers, _, err := scanObject(out, nil)
	if err != nil {
		return ErrInvalidValue
	}
	if _, dup := indexNames(out, outMembers); dup {
		return ErrInvalidValue
	}
	outNames := make([]string, len(outMembers))
	for i := range outMembers {
		outNames[i] = memberName(out, &outMembers[i])
	}
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return ErrReleased
	}
	for _, name := range outNames {
		if slices.Contains(names, name) {
			continue
		}
		_, exists := b.fieldLocked(name)
		if strictApply {
			panic(fmt.Sprintf("reqbody: rule wrote %q, which it did not declare", name))
		}
		if exists {
			return ErrUndeclared
		}
	}
	for i, name := range outNames {
		m := &outMembers[i]
		val := out[m.valStart:m.valEnd]
		if cur, ok := b.fieldLocked(name); ok && bytes.Equal(cur, val) {
			continue
		}
		b.setLocked(name, bytes.Clone(val))
	}
	for _, name := range names {
		if slices.Contains(outNames, name) {
			continue
		}
		if _, ok := b.fieldLocked(name); ok {
			b.deleteLocked(name)
		}
	}
	return nil
}

// applyWhole runs fn on Bytes() and switches this view to a different output.
func (b *Body) applyWhole(fn func([]byte) ([]byte, error)) error {
	in := b.Bytes()
	out, err := fn(in[:len(in):len(in)])
	if err != nil {
		return err
	}
	if sameBytes(in, out) {
		return nil
	}
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return ErrReleased
	}
	b.touchedLocked()
	b.buf = b.g.newBufferLocked(out)
	b.pinLocked(b.buf)
	b.edits, b.nrepl, b.shared = nil, 0, false
	return nil
}

// Clone returns a view of the same buffer whose edit list is copied on its first change.
func (b *Body) Clone() *Body {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	b.liveLocked()
	b.shared = true
	return &Body{g: b.g, buf: b.buf, edits: b.edits, nrepl: b.nrepl, shared: true}
}

// Derive returns a view of out, a new buffer of the same group indexed on first use and charged without refusal.
func (b *Body) Derive(out []byte) *Body {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	b.liveLocked()
	return &Body{g: b.g, buf: b.g.newBufferLocked(out)}
}

// Len returns the length of the bytes this view would send.
func (b *Body) Len() int64 {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return 0
	}
	return b.lenLocked()
}

// Reader returns a reader of a snapshot of this view's output; it drops its references at EOF or Close.
func (b *Body) Reader() (io.ReadCloser, error) {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return nil, ErrReleased
	}
	return b.readerLocked(), nil
}

// GetBody returns a new Reader, or ErrReleased once the buffer is freed.
func (b *Body) GetBody() (io.ReadCloser, error) {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if b.freedLocked() != nil {
		return nil, ErrReleased
	}
	return b.readerLocked(), nil
}

// AttachTo sets req.Body (http.NoBody for an empty body), req.GetBody and req.ContentLength.
func (b *Body) AttachTo(req *http.Request) error {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return ErrReleased
	}
	n := b.lenLocked()
	if n == 0 {
		req.Body = http.NoBody
		req.GetBody = func() (io.ReadCloser, error) { return http.NoBody, nil }
	} else {
		req.Body = b.readerLocked()
		req.GetBody = b.GetBody
	}
	req.ContentLength = n
	return nil
}

// Bytes returns the output as one slice: the buffer itself when unedited, otherwise a flatten counted once per edit state.
func (b *Body) Bytes() []byte {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if !b.liveLocked() {
		return nil
	}
	if len(b.edits) == 0 {
		d := b.buf.data
		return d[:len(d):len(d)]
	}
	if b.flat != nil && !b.flat.freed {
		d := b.flat.data
		return d[:len(d):len(d)]
	}
	out := make([]byte, 0, b.lenLocked())
	b.walkLocked(func(c []byte) { out = append(out, c...) })
	b.flat = b.g.newBufferLocked(out)
	b.pinLocked(b.flat)
	flattens.Add(1)
	return out
}

// Hold pins the buffers this view reads, now and until unhold, past Commit.
func (b *Body) Hold() (unhold func()) {
	if b == nil || b.g == nil {
		return func() {}
	}
	g := b.g
	g.mu.Lock()
	defer g.mu.Unlock()
	if !b.liveLocked() {
		return func() {}
	}
	h := &hold{bufs: []*buffer{b.buf}}
	for i := range b.edits {
		if big := b.edits[i].big; big != nil {
			h.bufs = append(h.bufs, big)
		}
	}
	if b.flat != nil && !b.flat.freed {
		h.bufs = append(h.bufs, b.flat)
	}
	for _, buf := range h.bufs {
		buf.holds++
	}
	b.holds = append(b.holds, h)
	var once sync.Once
	return func() {
		once.Do(func() {
			g.mu.Lock()
			defer g.mu.Unlock()
			b.holds = slices.DeleteFunc(b.holds, func(x *hold) bool { return x == h })
			var stack []byte
			for _, buf := range h.bufs {
				buf.holds--
				if buf.holds == 0 && g.committed {
					if stack == nil {
						stack = releaseStack()
					}
					g.freeLocked(buf, stack)
				}
			}
			h.bufs = nil
		})
	}
}

// Commit frees every unheld buffer of the group now; a held one is freed at its last unhold.
func (b *Body) Commit() {
	if b == nil || b.g == nil {
		return
	}
	g := b.g
	g.mu.Lock()
	defer g.mu.Unlock()
	g.committed = true
	stack := releaseStack()
	live := g.bufs[:0]
	for _, buf := range g.bufs {
		if buf.holds == 0 {
			g.freeLocked(buf, stack)
		}
		if !buf.freed {
			live = append(live, buf)
		}
	}
	clear(g.bufs[len(live):])
	g.bufs = live
}

// Release frees every buffer of the group, holds ignored, and refunds the limiter; it is idempotent.
func (b *Body) Release() {
	if b == nil || b.g == nil {
		return
	}
	g := b.g
	g.mu.Lock()
	if g.released {
		g.mu.Unlock()
		return
	}
	g.released, g.committed = true, true
	g.releasedAt = releaseStack()
	for _, buf := range g.bufs {
		g.freeLocked(buf, g.releasedAt)
	}
	clear(g.bufs)
	g.bufs = nil
	g.mu.Unlock()
	runtime.SetFinalizer(g.acct, nil)
	g.acct.refundAll()
}

// Released reports whether this view's buffer is freed.
func (b *Body) Released() bool {
	if b == nil || b.g == nil {
		return true
	}
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	return b.freedLocked() != nil
}

func sameBytes(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	return len(a) == 0 || &a[0] == &b[0] || bytes.Equal(a, b)
}
