//go:build !cgo || jsonscan_go

package jsonscan

import (
	"bytes"
	"encoding/json"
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
