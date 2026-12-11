package reqbody

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"hash/maphash"
	"io"
)

// Anomaly says what Read rewrote into the canonical form; 0 keeps the client bytes.
//
// The canonical form is the body decoded as encoding/json with UseNumber reads it into a map
// (the last duplicate wins, U+FFFD replaces bad bytes) and encoded again with sorted keys,
// no HTML escaping and no trailing newline.
type Anomaly uint8

const (
	// DuplicateNames is a duplicate member name at any depth.
	DuplicateNames Anomaly = 1 << iota
	// EscapedIdent is a \u00XX escape of [0-9A-Za-z_] anywhere, or a top-level name with escapes.
	EscapedIdent
	// InvalidUTF8 is invalid UTF-8 or a lone surrogate in any string.
	InvalidUTF8
)

// lookupThreshold is the member count above which names are looked up in a hash table.
const lookupThreshold = 16

// identEscape is the start of the escapes hasIdentEscape looks for.
const identEscape = `\u00`

var (
	errNotObject = errors.New("reqbody: body is not a JSON object")
	errTrailing  = errors.New("reqbody: trailing data after the object")

	laxOptions = []jsontext.Options{jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true)}

	nameSeed = maphash.MakeSeed()

	scanners = make(chan *scanner, 64)
)

// member is a top-level member of a buffer.
type member struct {
	keyStart int    // offset of the opening quote of the name
	keyEnd   int    // offset after the closing quote of the name
	valStart int    // offset of the value
	valEnd   int    // offset after the value
	esc      string // unescaped name when the name has escapes
}

// nameIs reports whether member m of data is called name.
func nameIs(data []byte, m *member, name string) bool {
	if m.esc != "" {
		return m.esc == name
	}
	return string(data[m.keyStart+1:m.keyEnd-1]) == name
}

// memberName returns the unescaped name of member m of data.
func memberName(data []byte, m *member) string {
	if m.esc != "" {
		return m.esc
	}
	return string(data[m.keyStart+1 : m.keyEnd-1])
}

func sameName(data []byte, a, b *member) bool {
	switch {
	case a.esc != "":
		return nameIs(data, b, a.esc)
	case b.esc != "":
		return nameIs(data, a, b.esc)
	}
	return bytes.Equal(data[a.keyStart+1:a.keyEnd-1], data[b.keyStart+1:b.keyEnd-1])
}

func hashName(data []byte, m *member) uint64 {
	if m.esc != "" {
		return maphash.String(nameSeed, m.esc)
	}
	return maphash.Bytes(nameSeed, data[m.keyStart+1:m.keyEnd-1])
}

// scanner is a reusable decoder that reads a byte slice in place.
type scanner struct {
	in  bytes.Buffer
	dec *jsontext.Decoder
}

func getScanner(data []byte, opts []jsontext.Options) *scanner {
	var s *scanner
	select {
	case s = <-scanners:
	default:
		s = new(scanner)
		s.dec = jsontext.NewDecoder(&s.in)
	}
	s.in = *bytes.NewBuffer(data)
	s.dec.Reset(&s.in, opts...)
	return s
}

func (s *scanner) put() {
	s.in = bytes.Buffer{}
	s.dec.Reset(&s.in)
	select {
	case scanners <- s:
	default:
	}
}

// parseRoot indexes a client body and rewrites a rare one into the canonical form.
func parseRoot(data []byte, ms []member) (out []byte, members []member, table []uint32, anomaly Anomaly, valid bool) {
	members, escapedName, err := scanObject(data, ms)
	if err == nil {
		var dup bool
		table, dup = indexNames(data, members)
		if dup {
			anomaly |= DuplicateNames
		}
		if escapedName || hasIdentEscape(data) {
			anomaly |= EscapedIdent
		}
		if anomaly == 0 {
			return data, members, table, 0, true
		}
	} else {
		if errors.Is(err, errNotObject) {
			return data, nil, nil, 0, false
		}
		lax, laxEscapedName, laxErr := scanObject(data, ms[:0], laxOptions...)
		if laxErr != nil {
			return data, nil, nil, 0, false
		}
		_, dup := indexNames(data, lax)
		if !jsontext.Value(data).IsValid(jsontext.AllowDuplicateNames(true)) {
			anomaly |= InvalidUTF8
		}
		if dup || !jsontext.Value(data).IsValid(jsontext.AllowInvalidUTF8(true)) {
			anomaly |= DuplicateNames
		}
		if laxEscapedName || hasIdentEscape(data) {
			anomaly |= EscapedIdent
		}
	}
	canon, err := canonicalJSON(data)
	if err != nil {
		return data, nil, nil, 0, false
	}
	members, _, err = scanObject(canon, ms[:0])
	if err != nil {
		return data, nil, nil, 0, false
	}
	table, dup := indexNames(canon, members)
	if dup {
		return data, nil, nil, 0, false
	}
	return canon, members, table, anomaly, true
}

// canonicalJSON decodes an object as encoding/json with UseNumber and encodes it again.
func canonicalJSON(data []byte) ([]byte, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var v map[string]any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if v == nil {
		return nil, errNotObject
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errTrailing
	}
	var out bytes.Buffer
	out.Grow(len(data))
	enc := json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	canon := bytes.TrimSuffix(out.Bytes(), []byte("\n"))
	return canon[:len(canon):len(canon)], nil
}

// scanObject reads data as one top-level object, validates all of it and appends its members to ms.
func scanObject(data []byte, ms []member, opts ...jsontext.Options) ([]member, bool, error) {
	s := getScanner(data, opts)
	defer s.put()
	dec := s.dec
	tok, err := dec.ReadToken()
	if err != nil {
		return nil, false, wrapSyntax(err)
	}
	if tok.Kind() != '{' {
		return nil, false, errNotObject
	}
	escapedName := false
	for dec.PeekKind() != '}' {
		rawName, err := dec.ReadValue()
		if err != nil {
			return nil, false, wrapSyntax(err)
		}
		m := member{keyEnd: int(dec.InputOffset())}
		m.keyStart = m.keyEnd - len(rawName)
		if bytes.IndexByte(rawName, '\\') >= 0 {
			name, _ := jsontext.AppendUnquote(nil, rawName)
			m.esc, escapedName = string(name), true
		}
		val, err := dec.ReadValue()
		if err != nil {
			return nil, false, wrapSyntax(err)
		}
		m.valEnd = int(dec.InputOffset())
		m.valStart = m.valEnd - len(val)
		ms = append(ms, m)
	}
	if _, err := dec.ReadToken(); err != nil {
		return nil, false, wrapSyntax(err)
	}
	if _, err := dec.ReadToken(); err != io.EOF {
		if err == nil {
			err = errTrailing
		}
		return nil, false, wrapSyntax(err)
	}
	return ms, escapedName, nil
}

// indexNames builds the name table of a large object and reports a duplicate name.
func indexNames(data []byte, ms []member) ([]uint32, bool) {
	if len(ms) <= lookupThreshold {
		for i := 1; i < len(ms); i++ {
			for j := range i {
				if sameName(data, &ms[i], &ms[j]) {
					return nil, true
				}
			}
		}
		return nil, false
	}
	size := 1
	for size < 2*len(ms) {
		size <<= 1
	}
	table := make([]uint32, size)
	mask := uint64(size - 1) //nolint:gosec // G115: size is a positive power of two
	dup := false
	for i := range ms {
		for j := hashName(data, &ms[i]) & mask; ; j = (j + 1) & mask {
			k := table[j]
			if k == 0 {
				table[j] = uint32(i + 1)
				break
			}
			if sameName(data, &ms[k-1], &ms[i]) {
				dup = true
				break
			}
		}
	}
	return table, dup
}

// lookup returns the index of the member called name, -1 when there is none.
func lookup(data []byte, ms []member, table []uint32, name string) int {
	if table == nil {
		for i := range ms {
			if nameIs(data, &ms[i], name) {
				return i
			}
		}
		return -1
	}
	mask := uint64(len(table) - 1) //nolint:gosec // G115: the table length is a positive power of two
	for j := maphash.String(nameSeed, name) & mask; ; j = (j + 1) & mask {
		k := table[j]
		if k == 0 {
			return -1
		}
		if nameIs(data, &ms[k-1], name) {
			return int(k - 1)
		}
	}
}

// hasIdentEscape reports whether valid JSON data holds a \u00XX escape of [0-9A-Za-z_]; it scans for the rarest byte of `\u00`.
func hasIdentEscape(data []byte) bool {
	at, best := 0, bytes.Count(data, []byte{identEscape[0]})
	for _, k := range []int{1, 2} {
		if best == 0 {
			return false
		}
		if n := bytes.Count(data, []byte{identEscape[k]}); n < best {
			at, best = k, n
		}
	}
	if best == 0 {
		return false
	}
	c := identEscape[at]
	for i := at; i < len(data); {
		j := bytes.IndexByte(data[i:], c)
		if j < 0 {
			return false
		}
		p := i + j - at
		i += j + 1
		if p+6 > len(data) || string(data[p:p+4]) != identEscape {
			continue
		}
		hi, lo := unhex(data[p+4]), unhex(data[p+5])
		if hi < 0 || lo < 0 || !isIdent(byte(hi<<4|lo)) { //nolint:gosec // G115: two hex digits fit a byte
			continue
		}
		n := 1
		for p-n >= 0 && data[p-n] == '\\' {
			n++
		}
		if n%2 == 1 {
			return true
		}
	}
	return false
}

func unhex(c byte) int {
	switch {
	case '0' <= c && c <= '9':
		return int(c - '0')
	case 'a' <= c && c <= 'f':
		return int(c-'a') + 10
	case 'A' <= c && c <= 'F':
		return int(c-'A') + 10
	}
	return -1
}

func isIdent(c byte) bool {
	return '0' <= c && c <= '9' || 'A' <= c && c <= 'Z' || 'a' <= c && c <= 'z' || c == '_'
}

func wrapSyntax(err error) error {
	if errors.Is(err, io.EOF) {
		err = io.ErrUnexpectedEOF
	}
	return fmt.Errorf("reqbody: %w", err)
}
