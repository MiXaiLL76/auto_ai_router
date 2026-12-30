//go:build !cgo || jsonscan_go

package jsonscan

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/json"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

func scanTop(body []byte, float64Numbers bool) (*Top, bool) {
	s := syntaxScanner{b: body, float64Numbers: float64Numbers}
	s.skipSpace()
	if s.i >= len(body) || body[s.i] != '{' {
		return nil, false
	}
	s.i++
	s.skipSpace()
	top := &Top{body: body, entries: make([]entry, 0, 16)}
	if s.i < len(body) && body[s.i] == '}' {
		s.i++
		if !s.atEnd() {
			return nil, false
		}
		return top, true
	}
	for {
		if s.i >= len(body) || body[s.i] != '"' {
			return nil, false
		}
		keyStart := s.i
		escaped, ok := s.skipString()
		if !ok {
			return nil, false
		}
		top.escapedNames = top.escapedNames || escaped
		name, ok := decodeName(body[keyStart:s.i], escaped)
		if !ok {
			return nil, false
		}
		if !utf8.Valid(body[keyStart:s.i]) {
			top.invalidNames = true
		}
		s.skipSpace()
		if s.i >= len(body) || body[s.i] != ':' {
			return nil, false
		}
		s.i++
		s.skipSpace()
		start := s.i
		if !s.skipValue(1) {
			return nil, false
		}
		top.entries = append(top.entries, entry{name: name, start: int64(start), end: int64(s.i)})
		s.skipSpace()
		if s.i >= len(body) {
			return nil, false
		}
		switch body[s.i] {
		case ',':
			s.i++
			s.skipSpace()
		case '}':
			s.i++
			if !s.atEnd() {
				return nil, false
			}
			top.escapedASCII = s.escapedASCII
			return top, true
		default:
			return nil, false
		}
	}
}

func decodeNameBackend(quoted []byte, escaped bool) (string, bool) {
	inner := quoted[1 : len(quoted)-1]
	if !escaped && quoted[len(quoted)-1] == '"' {
		ascii := true
		for _, c := range inner {
			if c >= 0x80 || !plainStringByte[c] {
				ascii = false
				break
			}
		}
		if ascii {
			return string(inner), true
		}
	}
	var name string
	if err := json.Unmarshal(quoted, &name); err != nil {
		return "", false
	}
	return name, true
}

func scanArrayBackend(raw []byte) ([][]byte, bool) {
	s := syntaxScanner{b: raw}
	s.skipSpace()
	if s.i >= len(raw) || raw[s.i] != '[' {
		return nil, false
	}
	s.i++
	s.skipSpace()
	elements := make([][]byte, 0, 64)
	if s.i < len(raw) && raw[s.i] == ']' {
		s.i++
		if !s.atEnd() {
			return nil, false
		}
		return elements, true
	}
	for {
		start := s.i
		if !s.skipValue(1) {
			return nil, false
		}
		elements = append(elements, raw[start:s.i:s.i])
		s.skipSpace()
		if s.i >= len(raw) {
			return nil, false
		}
		switch raw[s.i] {
		case ',':
			s.i++
			s.skipSpace()
		case ']':
			s.i++
			if !s.atEnd() {
				return nil, false
			}
			return elements, true
		default:
			return nil, false
		}
	}
}

var escapePrefix = []byte(`\u00`)

// HasEscapedASCII reports whether data contains a \u00XX escape of a
// printable ASCII character (  to \u007f).
//
// It makes substring pre-checks exact. A JSON string can spell a letter,
// digit or underscore without writing it only through such an escape, so a
// body that contains neither the text of a key (or of a value like a type
// name) nor one of these escapes cannot contain that key or value at all.
// Escapes of control characters (\u0000 to \u001f, common in captured
// terminal output) and of non-ASCII characters cannot spell one and are not
// reported.
func hasEscapedASCIIBackend(data []byte) bool {
	for {
		i := bytes.Index(data, escapePrefix)
		if i < 0 {
			return false
		}
		data = data[i+len(escapePrefix):]
		if len(data) > 0 && data[0] >= '2' && data[0] <= '7' {
			return true
		}
	}
}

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

// maxWalkObjectKeys bounds the duplicate-name check FindKey makes on every
// object it walks (each new name is compared with the names before it). An
// object with more members than this is not walked; FindKey reports that it
// cannot answer and the caller decodes instead.
const maxWalkObjectKeys = 128

// FindKey walks a JSON value and returns the raw value of every object
// member named key, at any depth, in document order. It does not descend
// into the values it returns.
//
// It exists to replace "decode the value into interface{} and search the
// result" where the search is for one key: nothing is allocated for the
// parts of the document that do not match.
//
// ok is false whenever the walk cannot promise the answer a decode-and-search
// would give, and the caller should then do exactly that instead:
//   - raw is not one valid JSON value;
//   - some object has two members with the same name (a decode keeps only
//     the last, so anything under the earlier one would be found here but
//     not there), or has more than maxWalkObjectKeys members;
//   - some object name is written with an escape or is not valid UTF-8 (it
//     may then equal key, or another name, without being the same bytes);
//   - some number does not fit float64 (a decode into interface{} fails).
func FindKey(raw []byte, key string) (values [][]byte, ok bool) {
	w := keyWalker{syntaxScanner: syntaxScanner{b: raw, float64Numbers: true}, key: key}
	w.skipSpace()
	if !w.walk(0) || !w.atEnd() {
		return nil, false
	}
	return w.found, true
}

type keyWalker struct {
	syntaxScanner
	key   string
	found [][]byte
	// names holds the raw names (without quotes) of the members seen so far
	// in every object currently open, innermost last; an object's names start
	// at the index its frame recorded.
	names [][]byte
}

func (w *keyWalker) walk(depth int) bool {
	if w.i >= len(w.b) {
		return false
	}
	switch w.b[w.i] {
	case '{':
		if depth >= maxDepth {
			return false
		}
		w.i++
		w.skipSpace()
		if w.i < len(w.b) && w.b[w.i] == '}' {
			w.i++
			return true
		}
		frame := len(w.names)
		for {
			if w.i >= len(w.b) || w.b[w.i] != '"' {
				return false
			}
			nameStart := w.i + 1
			escaped, ok := w.skipString()
			if !ok || escaped {
				return false
			}
			name := w.b[nameStart : w.i-1]
			if !utf8.Valid(name) || len(w.names)-frame >= maxWalkObjectKeys {
				return false
			}
			for _, earlier := range w.names[frame:] {
				if bytes.Equal(earlier, name) {
					return false
				}
			}
			w.names = append(w.names, name)

			w.skipSpace()
			if w.i >= len(w.b) || w.b[w.i] != ':' {
				return false
			}
			w.i++
			w.skipSpace()
			if string(name) == w.key {
				start := w.i
				if !w.skipValue(depth + 1) {
					return false
				}
				w.found = append(w.found, w.b[start:w.i:w.i])
			} else if !w.walk(depth + 1) {
				return false
			}
			w.skipSpace()
			if w.i >= len(w.b) {
				return false
			}
			switch w.b[w.i] {
			case ',':
				w.i++
				w.skipSpace()
			case '}':
				w.i++
				w.names = w.names[:frame]
				return true
			default:
				return false
			}
		}
	case '[':
		if depth >= maxDepth {
			return false
		}
		w.i++
		w.skipSpace()
		if w.i < len(w.b) && w.b[w.i] == ']' {
			w.i++
			return true
		}
		for {
			if !w.walk(depth + 1) {
				return false
			}
			w.skipSpace()
			if w.i >= len(w.b) {
				return false
			}
			switch w.b[w.i] {
			case ',':
				w.i++
				w.skipSpace()
			case ']':
				w.i++
				return true
			default:
				return false
			}
		}
	default:
		return w.skipValue(depth)
	}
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

// ScanArrayMembers is ScanArray that also reports, for every element that is
// an object, the raw value of its top-level member named member (the last
// one, as a decode would keep): values[i] is nil for an element that is not
// an object or has no such member.
//
// It answers "what is the type of each item" for a whole array in the same
// single pass that finds the items, so a caller that acts on a few item types
// never has to look into the others. member must be valid UTF-8 (it is a key
// name from the caller's own code).
func ScanArrayMembers(raw []byte, member string) (elements, values [][]byte, ok bool) {
	s := syntaxScanner{b: raw}
	s.skipSpace()
	if s.i >= len(raw) || raw[s.i] != '[' {
		return nil, nil, false
	}
	s.i++
	s.skipSpace()
	elements = make([][]byte, 0, 64)
	values = make([][]byte, 0, 64)
	if s.i < len(raw) && raw[s.i] == ']' {
		s.i++
		if !s.atEnd() {
			return nil, nil, false
		}
		return elements, values, true
	}
	for {
		start := s.i
		var value []byte
		if s.i < len(raw) && raw[s.i] == '{' {
			var elementOK bool
			if value, elementOK = s.skipObjectFinding(member); !elementOK {
				return nil, nil, false
			}
		} else if !s.skipValue(1) {
			return nil, nil, false
		}
		elements = append(elements, raw[start:s.i:s.i])
		values = append(values, value)
		s.skipSpace()
		if s.i >= len(raw) {
			return nil, nil, false
		}
		switch raw[s.i] {
		case ',':
			s.i++
			s.skipSpace()
		case ']':
			s.i++
			if !s.atEnd() {
				return nil, nil, false
			}
			return elements, values, true
		default:
			return nil, nil, false
		}
	}
}

// skipObjectFinding consumes an object that is an element of the array being
// scanned (so one level deep) and returns the raw value of its last member
// named member, nil if it has none.
func (s *syntaxScanner) skipObjectFinding(member string) (value []byte, ok bool) {
	s.i++ // '{'
	s.skipSpace()
	if s.i < len(s.b) && s.b[s.i] == '}' {
		s.i++
		return nil, true
	}
	for {
		if s.i >= len(s.b) || s.b[s.i] != '"' {
			return nil, false
		}
		nameStart := s.i
		escaped, strOK := s.skipString()
		if !strOK {
			return nil, false
		}
		quoted := s.b[nameStart:s.i]
		matches := false
		if !escaped && len(quoted) == len(member)+2 && string(quoted[1:len(quoted)-1]) == member {
			matches = true
		} else if escaped {
			// An escaped spelling is decoded; rare, and exact.
			name, nameOK := decodeName(quoted, true)
			if !nameOK {
				return nil, false
			}
			matches = name == member
		}
		s.skipSpace()
		if s.i >= len(s.b) || s.b[s.i] != ':' {
			return nil, false
		}
		s.i++
		s.skipSpace()
		start := s.i
		if !s.skipValue(2) {
			return nil, false
		}
		if matches {
			value = s.b[start:s.i:s.i]
		}
		s.skipSpace()
		if s.i >= len(s.b) {
			return nil, false
		}
		switch s.b[s.i] {
		case ',':
			s.i++
			s.skipSpace()
		case '}':
			s.i++
			return value, true
		default:
			return nil, false
		}
	}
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
	for _, p := range e.patches {
		size += len(p.raw) - (p.end - p.start)
	}
	out := make([]byte, 0, size)
	at := 0
	for _, p := range e.patches {
		out = append(append(out, e.b[at:p.start]...), p.raw...)
		at = p.end
	}
	return append(out, e.b[at:]...)
}

func validBackend(data []byte) bool {
	return validGoValue(data, 0, false)
}

// FitsFloat64 reports whether raw is valid JSON and all its numbers fit float64.
func FitsFloat64(raw []byte) bool {
	return validGoValue(raw, 0, true)
}

func validGoValue(data []byte, depth int, float64Numbers bool) bool {
	scanner := syntaxScanner{b: data, float64Numbers: float64Numbers}
	scanner.skipSpace()
	return scanner.skipValue(depth) && scanner.atEnd()
}

func decodeValueBackend(raw []byte) (any, bool) {
	var value any
	err := json.Unmarshal(raw, &value)
	return value, err == nil
}

// ScanItems indexes role, type, content and output in every object element.
func ScanItems(raw []byte) ([]Item, bool) {
	elements, ok := ScanArray(raw)
	if !ok {
		return nil, false
	}
	items := make([]Item, len(elements))
	for i, element := range elements {
		item := &items[i]
		item.Raw = element
		if element[0] != '{' {
			continue
		}
		top, ok := ScanTop(element)
		if !ok {
			return nil, false
		}
		for _, field := range top.entries {
			span := itemSpan{int(field.start), int(field.end)}
			switch field.name {
			case "role":
				item.role = span
			case "type":
				item.kind = span
			case "content":
				item.content = span
			case "output":
				item.output = span
			}
		}
	}
	return items, true
}

// Normalize repairs invalid UTF-8, expands safe printable ASCII escapes and
// keeps the last value for each top-level name.
func Normalize(body []byte) (*Top, bool) {
	top, ok := ScanTop(body)
	if !ok {
		return nil, false
	}
	if top.EscapedASCII() || !utf8.Valid(body) {
		out := make([]byte, 0, len(body))
		for at := 0; at < len(body); {
			switch {
			case body[at] == '\\':
				end := at + 2
				if body[at+1] == 'u' {
					end = at + 6
					value, _ := strconv.ParseUint(string(body[at+2:end]), 16, 16)
					if value >= 0x20 && value <= 0x7e && !strings.ContainsRune("\"&'<>\\", rune(value)) {
						out = append(out, byte(value))
						at = end
						continue
					}
				}
				out = append(out, body[at:end]...)
				at = end
			default:
				value, width := utf8.DecodeRune(body[at:])
				out = utf8.AppendRune(out, value)
				at += width
			}
		}
		if !bytes.Equal(out, body) {
			top, ok = ScanTop(out)
			if !ok {
				return nil, false
			}
		}
	}
	if top.HasDuplicates() || top.HasEscapedNames() {
		top = top.RewriteTop()
	}
	return top, true
}

// ReplaceValue replaces one existing value and retains the surrounding bytes.
func (t *Top) ReplaceValue(name string, raw []byte) (*Top, bool) {
	if t == nil || t.HasDuplicates() {
		return nil, false
	}
	old, offset, ok := t.RawSpan(name)
	raw = bytes.Trim(raw, " \t\r\n")
	if !ok || !validGoValue(raw, 1, false) {
		return nil, false
	}
	out := make([]byte, 0, len(t.body)-len(old)+len(raw))
	out = append(out, t.body[:offset]...)
	out = append(out, raw...)
	out = append(out, t.body[offset+len(old):]...)
	return ScanTop(out)
}

// ReplaceArray replaces one existing value with a JSON array of raw elements.
func (t *Top) ReplaceArray(name string, elements [][]byte) (*Top, bool) {
	if t == nil || t.HasDuplicates() {
		return nil, false
	}
	old, offset, ok := t.RawSpan(name)
	if !ok {
		return nil, false
	}
	for _, element := range elements {
		if !validGoValue(element, 2, false) {
			return nil, false
		}
	}
	return ScanTop(SpliceArray(t.body, offset, len(old), elements))
}

const nativeStructCodec = false

func unmarshalRustStruct([]byte, any) bool { return false }
func marshalRustStruct(any) ([]byte, bool) { return nil, false }
