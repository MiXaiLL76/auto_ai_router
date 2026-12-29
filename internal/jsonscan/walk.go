package jsonscan

import (
	"bytes"
	"cmp"
	"math"
	"slices"
	"strconv"
)

// FindKey walks a JSON value and returns the raw value of every object
// member named key, at any depth, in document order. It does not descend
// into the values it returns. ok is false when raw is not one valid JSON value.
//
// It exists to replace "decode the value into interface{} and search the
// result" where the search is for one key: nothing is allocated for the
// parts of the document that do not match. Of a name repeated in one object
// the last value counts.
func FindKey(raw []byte, key string) (values [][]byte, ok bool) {
	w := keyWalker{syntaxScanner: syntaxScanner{b: raw}, key: key}
	if len(raw) > math.MaxUint32 {
		return nil, false
	}
	w.skipSpace()
	if !w.walk(0) || !w.atEnd() {
		return nil, false
	}
	return w.effective(), true
}

type keyWalker struct {
	syntaxScanner
	key     string
	found   [][]byte
	dropped []span // of found: values under a member a later one replaced
}

// span is a range of positions. A document of 4 GB or more is not scanned.
type span struct{ from, to uint32 }

// effective returns what was found without the dropped values.
func (w *keyWalker) effective() [][]byte {
	if len(w.dropped) == 0 {
		return w.found
	}
	slices.SortFunc(w.dropped, func(a, b span) int { return cmp.Compare(a.from, b.from) })
	kept, next := w.found[:0], uint32(0)
	for _, d := range w.dropped {
		if d.from > next {
			kept = append(kept, w.found[next:d.from]...)
		}
		next = max(next, d.to)
	}
	return append(kept, w.found[next:]...)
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
		var holders map[string]span // members with a find in them
		for {
			if w.i >= len(w.b) || w.b[w.i] != '"' {
				return false
			}
			name, ok := w.skipName()
			if !ok {
				return false
			}
			w.skipSpace()
			if w.i >= len(w.b) || w.b[w.i] != ':' {
				return false
			}
			w.i++
			w.skipSpace()
			if old, repeated := holders[string(name)]; repeated {
				w.dropped = append(w.dropped, old)
				delete(holders, string(name))
			}
			from := len(w.found)
			if string(name) == w.key {
				start := w.i
				if !w.skipValue(depth + 1) {
					return false
				}
				w.found = append(w.found, w.b[start:w.i:w.i])
			} else if !w.walk(depth + 1) {
				return false
			}
			if len(w.found) > from {
				if holders == nil {
					holders = make(map[string]span, 1)
				}
				holders[string(name)] = span{from: uint32(from), to: uint32(len(w.found))} //nolint:gosec // FindKey bounds the document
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

// FitsFloat64 reports whether a JSON number literal decodes into float64,
// which is what a decode into interface{} requires of every number. Only a
// literal with an exponent or hundreds of digits can fail, so nothing is
// parsed for an ordinary number.
func FitsFloat64(literal []byte) bool {
	if len(literal) < 300 && bytes.IndexByte(literal, 'e') < 0 && bytes.IndexByte(literal, 'E') < 0 {
		return true
	}
	_, err := strconv.ParseFloat(string(literal), 64)
	return err == nil
}

// Item is one element of an array with the places of the members the request
// rules ask about. A member is nil when the element has none of that name or is
// not an object; of repeated members the last one counts.
type Item struct {
	Raw                         []byte
	role, kind, content, output span
}

func (item *Item) Role() []byte    { return item.member(item.role) }
func (item *Item) Type() []byte    { return item.member(item.kind) }
func (item *Item) Content() []byte { return item.member(item.content) }
func (item *Item) Output() []byte  { return item.member(item.output) }

func (item *Item) member(at span) []byte {
	if at.to == 0 {
		return nil
	}
	return item.Raw[at.from:at.to:at.to]
}

// ScanItems returns the elements of a JSON array in a single pass. It returns
// false unless raw is exactly one syntactically valid JSON array.
func ScanItems(raw []byte) ([]Item, bool) {
	s := syntaxScanner{b: raw}
	s.skipSpace()
	if s.i >= len(raw) || raw[s.i] != '[' || len(raw) > math.MaxUint32 {
		return nil, false
	}
	s.i++
	s.skipSpace()
	items := make([]Item, 0, min(64, len(raw)/512+1))
	var item Item
	start := 0
	visit := func(name, value []byte) { item.set(name, s.i-start, len(value)) }
	if s.i < len(raw) && raw[s.i] == ']' {
		s.i++
		return items, s.atEnd()
	}
	for {
		start = s.i
		item = Item{}
		if s.i < len(raw) && raw[s.i] == '{' {
			if !s.skipObject(visit) {
				return nil, false
			}
		} else if !s.skipValue(1) {
			return nil, false
		}
		item.Raw = raw[start:s.i:s.i]
		items = append(items, item)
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
			return items, s.atEnd()
		default:
			return nil, false
		}
	}
}

// ScanItemList is ScanItems that also takes a single object, as a list of one.
func ScanItemList(raw []byte) ([]Item, bool) {
	s := syntaxScanner{b: raw}
	s.skipSpace()
	if s.i >= len(raw) || raw[s.i] != '{' || len(raw) > math.MaxUint32 {
		return ScanItems(raw)
	}
	start := s.i
	var item Item
	if !s.skipObject(func(name, value []byte) { item.set(name, s.i-start, len(value)) }) {
		return nil, false
	}
	item.Raw = raw[start:s.i:s.i]
	return []Item{item}, s.atEnd()
}

// set records the member name, whose value of size bytes ends at end in the element.
func (item *Item) set(name []byte, end, size int) {
	at := span{from: uint32(end - size), to: uint32(end)} //nolint:gosec // ScanItems bounds the document
	switch string(name) {
	case "role":
		item.role = at
	case "type":
		item.kind = at
	case "content":
		item.content = at
	case "output":
		item.output = at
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
		return elements, values, s.atEnd()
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
// scanned and returns the raw value of its last member named member, nil if it
// has none.
func (s *syntaxScanner) skipObjectFinding(member string) (value []byte, ok bool) {
	ok = s.skipObject(func(name, raw []byte) {
		if string(name) == member {
			value = raw
		}
	})
	return value, ok
}

// skipObject consumes an object that is an element of the array being scanned
// (so one level deep) and calls visit with the decoded name and the raw value
// of each member, in document order.
func (s *syntaxScanner) skipObject(visit func(name, raw []byte)) bool {
	s.i++ // '{'
	s.skipSpace()
	if s.i < len(s.b) && s.b[s.i] == '}' {
		s.i++
		return true
	}
	for {
		if s.i >= len(s.b) || s.b[s.i] != '"' {
			return false
		}
		name, ok := s.skipName()
		if !ok {
			return false
		}
		s.skipSpace()
		if s.i >= len(s.b) || s.b[s.i] != ':' {
			return false
		}
		s.i++
		s.skipSpace()
		start := s.i
		if !s.skipValue(2) {
			return false
		}
		visit(name, s.b[start:s.i:s.i])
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
}

// skipName consumes the name of a member and returns it decoded.
func (s *syntaxScanner) skipName() (name []byte, ok bool) {
	start := s.i
	escaped, ok := s.skipString()
	if !ok {
		return nil, false
	}
	if escaped {
		decoded, ok := decodeName(s.b[start:s.i], true)
		return []byte(decoded), ok
	}
	return s.b[start+1 : s.i-1], true
}
