package jsonscan

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"slices"
	"strconv"
)

// maxDepth is encoding/json's own nesting limit.
const maxDepth = 10000

// plainStringByte marks the bytes that can appear inside a string without
// ending it or starting an escape: everything from 0x20 up except '"' and
// '\'. Bytes above 0x7f are plain too -- UTF-8 is not validated.
var plainStringByte = func() (t [256]bool) {
	for c := 0x20; c < 256; c++ {
		t[c] = c != '"' && c != '\\'
	}
	return t
}()

// syntaxScanner finds where JSON values end.
//
// ScanTop and ScanArray have to walk an entire request body to learn where a
// few top-level values start and stop, and nearly all of that body is string
// content nobody asked about. A general-purpose tokenizer validates UTF-8 and
// prepares each token for decoding as it goes; this one does neither, which
// makes the walk several times cheaper.
//
// It accepts exactly the documents encoding/json accepts: the JSON grammar of
// RFC 8259, with invalid UTF-8 inside strings allowed, duplicate object names
// allowed, and nesting limited to maxDepth. The tests hold it to that by
// comparing it with encoding/json on every input the fuzzers produce.
type syntaxScanner struct {
	b []byte
	i int
	// escapedASCII is set when a string contained an escape of a printable
	// ASCII character (see HasEscapedASCII), i.e. when some key or value in
	// the document may be spelled differently from its text.
	escapedASCII bool
	// float64Numbers makes a number that does not fit float64 a syntax
	// error, as it is an error for a decode into interface{}.
	float64Numbers bool
}

func (s *syntaxScanner) skipSpace() {
	for s.i < len(s.b) {
		switch s.b[s.i] {
		case ' ', '\t', '\n', '\r':
			s.i++
		default:
			return
		}
	}
}

// skipString consumes a string starting at the opening quote. escaped
// reports whether it contained a backslash.
func (s *syntaxScanner) skipString() (escaped, ok bool) {
	b, i := s.b, s.i+1
	for {
		// Skip words without quotes, backslashes, or control bytes.
		for len(b)-i >= 8 {
			word := binary.LittleEndian.Uint64(b[i:])
			const high = 0x8080808080808080
			const ones = 0x0101010101010101
			quotes := word ^ 0x2222222222222222
			slashes := word ^ 0x5c5c5c5c5c5c5c5c
			// Each byte from 0x20 through 0x7f sets its high bit without carrying into its neighbor.
			printable := word | ((word &^ high) + 0x6060606060606060)
			if ((quotes-ones)&^quotes|(slashes-ones)&^slashes|^printable)&high != 0 {
				break
			}
			i += 8
		}
		for i < len(b) && plainStringByte[b[i]] {
			i++
		}
		if i >= len(b) {
			return escaped, false
		}
		switch b[i] {
		case '"':
			s.i = i + 1
			return escaped, true
		case '\\':
			escaped = true
			if i+1 >= len(b) {
				return escaped, false
			}
			switch b[i+1] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				i += 2
			case 'u':
				if i+6 > len(b) || !isHex(b[i+2]) || !isHex(b[i+3]) || !isHex(b[i+4]) || !isHex(b[i+5]) {
					return escaped, false
				}
				if b[i+2] == '0' && b[i+3] == '0' && b[i+4] >= '2' && b[i+4] <= '7' {
					s.escapedASCII = true
				}
				i += 6
			default:
				return escaped, false
			}
		default: // a raw control character
			return escaped, false
		}
	}
}

func isHex(c byte) bool {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
}

func isDigit(c byte) bool { return c >= '0' && c <= '9' }

// skipNumber consumes a number: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
func (s *syntaxScanner) skipNumber() bool {
	b, i := s.b, s.i
	if i < len(b) && b[i] == '-' {
		i++
	}
	switch {
	case i < len(b) && b[i] == '0':
		i++
	case i < len(b) && b[i] >= '1' && b[i] <= '9':
		for i < len(b) && isDigit(b[i]) {
			i++
		}
	default:
		return false
	}
	if i < len(b) && b[i] == '.' {
		i++
		if i >= len(b) || !isDigit(b[i]) {
			return false
		}
		for i < len(b) && isDigit(b[i]) {
			i++
		}
	}
	if i < len(b) && (b[i] == 'e' || b[i] == 'E') {
		i++
		if i < len(b) && (b[i] == '+' || b[i] == '-') {
			i++
		}
		if i >= len(b) || !isDigit(b[i]) {
			return false
		}
		for i < len(b) && isDigit(b[i]) {
			i++
		}
	}
	s.i = i
	return true
}

func (s *syntaxScanner) skipLiteral(lit string) bool {
	if len(s.b)-s.i < len(lit) || string(s.b[s.i:s.i+len(lit)]) != lit {
		return false
	}
	s.i += len(lit)
	return true
}

// skipValue consumes one value starting at s.i (no leading whitespace).
// depth is the number of arrays and objects already open around it.
func (s *syntaxScanner) skipValue(depth int) bool {
	if s.i >= len(s.b) {
		return false
	}
	switch c := s.b[s.i]; {
	case c == '"':
		_, ok := s.skipString()
		return ok
	case c == '{':
		if depth >= maxDepth {
			return false
		}
		s.i++
		s.skipSpace()
		if s.i < len(s.b) && s.b[s.i] == '}' {
			s.i++
			return true
		}
		for {
			if s.i >= len(s.b) || s.b[s.i] != '"' {
				return false
			}
			if _, ok := s.skipString(); !ok {
				return false
			}
			s.skipSpace()
			if s.i >= len(s.b) || s.b[s.i] != ':' {
				return false
			}
			s.i++
			s.skipSpace()
			if !s.skipValue(depth + 1) {
				return false
			}
			s.skipSpace()
			if s.i >= len(s.b) {
				return false
			}
			switch s.b[s.i] {
			case ',':
				s.i++
				s.skipSpace()
			case '}':
				s.i++
				return true
			default:
				return false
			}
		}
	case c == '[':
		if depth >= maxDepth {
			return false
		}
		s.i++
		s.skipSpace()
		if s.i < len(s.b) && s.b[s.i] == ']' {
			s.i++
			return true
		}
		for {
			if !s.skipValue(depth + 1) {
				return false
			}
			s.skipSpace()
			if s.i >= len(s.b) {
				return false
			}
			switch s.b[s.i] {
			case ',':
				s.i++
				s.skipSpace()
			case ']':
				s.i++
				return true
			default:
				return false
			}
		}
	case c == '-' || isDigit(c):
		start := s.i
		return s.skipNumber() && (!s.float64Numbers || numberFitsFloat64(s.b[start:s.i]))
	case c == 't':
		return s.skipLiteral("true")
	case c == 'f':
		return s.skipLiteral("false")
	case c == 'n':
		return s.skipLiteral("null")
	}
	return false
}

// atEnd reports whether only whitespace is left.
func (s *syntaxScanner) atEnd() bool {
	s.skipSpace()
	return s.i == len(s.b)
}

// numberFitsFloat64 reports whether a JSON number literal decodes into float64,
// which is what a decode into interface{} requires of every number. Only a
// literal with an exponent or hundreds of digits can fail, so nothing is
// parsed for an ordinary number.
func numberFitsFloat64(literal []byte) bool {
	if len(literal) < 300 && bytes.IndexByte(literal, 'e') < 0 && bytes.IndexByte(literal, 'E') < 0 {
		return true
	}
	_, err := strconv.ParseFloat(string(literal), 64)
	return err == nil
}

type patch struct {
	start, end int
	raw        []byte
}

type objectEditor struct {
	syntaxScanner
	opaque  func(name []byte) bool
	visit   func(parent []byte, members []Member)
	members []Member // of every open object, innermost last
	patches []patch
}

// EditObjects calls visit for every object of body, inner objects first, and
// returns body with the edits visit made to their members. parent is the name
// the object, or the arrays it is in, is stored under. An edit of a member
// discards the edits made inside its value. Objects inside a member opaque reports
// true for are not visited. members is valid only during the
// call. Untouched bytes stay as they are, and body itself is returned when
// nothing is edited. ok is false when body is not one valid JSON value.
func EditObjects(body []byte, opaque func(name []byte) bool, visit func(parent []byte, members []Member)) (edited []byte, ok bool) {
	e := objectEditor{syntaxScanner: syntaxScanner{b: body}, opaque: opaque, visit: visit}
	e.skipSpace()
	if !e.walk(nil, 0) || !e.atEnd() {
		return nil, false
	}
	return e.apply(), true
}

func (e *objectEditor) walk(parent []byte, depth int) bool {
	if e.i >= len(e.b) {
		return false
	}
	switch e.b[e.i] {
	case '{':
		return depth < maxDepth && e.walkObject(parent, depth)
	case '[':
		return depth < maxDepth && e.walkArray(parent, depth)
	default:
		return e.skipValue(depth)
	}
}

func (e *objectEditor) walkArray(parent []byte, depth int) bool {
	e.i++
	e.skipSpace()
	if e.i < len(e.b) && e.b[e.i] == ']' {
		e.i++
		return true
	}
	for {
		if !e.walk(parent, depth+1) {
			return false
		}
		e.skipSpace()
		if e.i >= len(e.b) {
			return false
		}
		switch e.b[e.i] {
		case ',':
			e.i++
			e.skipSpace()
		case ']':
			e.i++
			return true
		default:
			return false
		}
	}
}

func (e *objectEditor) walkObject(parent []byte, depth int) bool {
	frame := len(e.members)
	e.i++
	prevEnd := e.i
	e.skipSpace()
	if e.i < len(e.b) && e.b[e.i] == '}' {
		e.i++
		return true
	}
	for {
		if e.i >= len(e.b) || e.b[e.i] != '"' {
			return false
		}
		m := Member{prevEnd: prevEnd, start: e.i, patchFrom: len(e.patches)}
		escaped, ok := e.skipString()
		if !ok {
			return false
		}
		m.Name = e.b[m.start+1 : e.i-1]
		if escaped {
			name, ok := decodeName(e.b[m.start:e.i], true)
			if !ok {
				return false
			}
			m.Name = []byte(name)
		}
		e.skipSpace()
		if e.i >= len(e.b) || e.b[e.i] != ':' {
			return false
		}
		e.i++
		e.skipSpace()
		m.valueStart = e.i
		if e.opaque(m.Name) {
			ok = e.skipValue(depth + 1)
		} else {
			ok = e.walk(m.Name, depth+1)
		}
		if !ok {
			return false
		}
		m.end, m.patchTo = e.i, len(e.patches)
		m.Value = e.b[m.valueStart:m.end:m.end]
		prevEnd = m.end
		e.members = append(e.members, m)
		e.skipSpace()
		if e.i >= len(e.b) {
			return false
		}
		switch e.b[e.i] {
		case ',':
			e.i++
			e.skipSpace()
		case '}':
			e.i++
			members := e.members[frame:]
			e.visit(parent, members)
			e.record(members)
			clear(members)
			e.members = e.members[:frame]
			return true
		default:
			return false
		}
	}
}

// record turns the edits of an object's members into patches of the document.
func (e *objectEditor) record(members []Member) {
	for i := 0; i < len(members); i++ {
		m := &members[i]
		if m.edit == memberKept {
			continue
		}
		e.discard(m)
		if m.edit == memberReplaced {
			e.patches = append(e.patches, patch{start: m.valueStart, end: m.end, raw: m.replacement})
			continue
		}
		first := m
		for i+1 < len(members) && members[i+1].edit == memberRemoved {
			i++
			e.discard(&members[i])
		}
		if i+1 < len(members) {
			e.patches = append(e.patches, patch{start: first.start, end: members[i+1].start})
		} else {
			e.patches = append(e.patches, patch{start: first.prevEnd, end: members[i].end})
		}
	}
}

func (e *objectEditor) discard(m *Member) {
	if m.patchFrom < 0 || m.patchFrom > m.patchTo || m.patchTo > len(e.patches) {
		panic("jsonscan: member carried an invalid patch range")
	}
	for i := m.patchFrom; i < m.patchTo; i++ {
		e.patches[i] = patch{}
	}
}

func (e *objectEditor) apply() []byte {
	e.patches = slices.DeleteFunc(e.patches, func(p patch) bool { return p.end == 0 })
	if len(e.patches) == 0 {
		return e.b
	}
	slices.SortFunc(e.patches, func(a, b patch) int { return cmp.Compare(a.start, b.start) })
	size := len(e.b)
	at := 0
	for _, p := range e.patches {
		if p.start < at || p.end < p.start || p.end > len(e.b) {
			panic("jsonscan: invalid editor patches")
		}
		at = p.end
		size += len(p.raw) - (p.end - p.start)
	}
	out := make([]byte, 0, size)
	at = 0
	for _, p := range e.patches {
		out = append(append(out, e.b[at:p.start]...), p.raw...)
		at = p.end
	}
	return append(out, e.b[at:]...)
}
