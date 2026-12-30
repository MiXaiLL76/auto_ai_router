// Package jsonscan answers questions about a JSON request body from one pass
// over its top-level keys, without decoding the values nobody asked for.
//
// A request body is mostly one large value ("messages" or "input"); the
// router's routing and bookkeeping decisions depend on a handful of small
// top-level fields next to it. Decoding the whole document into
// map[string]interface{} for each such decision costs a full pass and ~2.5x
// the body in allocations every time. ScanTop walks the document once,
// remembers where each top-level value starts and ends, and lets callers
// decode only the values they read.
package jsonscan

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"slices"
	"strings"
)

type entry struct {
	name       string
	start, end int64 // value bytes are body[start:end]
}

// Top is the top-level layout of a JSON object document. The zero value and
// a nil *Top are valid and describe "no keys", which is what every accessor
// reports for a body that is not a JSON object.
type Top struct {
	body    []byte
	entries []entry

	numberFitKnown bool
	numbersFit     bool
	// escapedASCII: see EscapedASCII.
	escapedASCII bool
	// invalidNames: see HasInvalidNames.
	invalidNames bool
	escapedNames bool
}

// ScanTop indexes the top-level keys of body. It returns nil, false unless
// body is exactly one syntactically valid JSON object (surrounding whitespace
// allowed). The returned Top keeps referring to body: do not modify body while
// the Top is in use.
//
// Like encoding/json, it accepts duplicate names (the last one wins in every
// accessor) and invalid UTF-8 inside strings. Unlike a decode into
// map[string]interface{}, it does not convert numbers, so a number literal
// outside the float64 range (1e999) does not make the document invalid.
func ScanTop(body []byte) (*Top, bool) {
	return scanTop(body, false)
}

// EscapedASCII reports whether any string in the document -- at any depth,
// key or value -- contains an escape of a printable ASCII character. It is
// HasEscapedASCII's answer for the whole body, learned during the scan
// instead of by another pass over the bytes.
//
// When it is false, every key and every word in the document is spelled as
// its own text, so "this key does not occur in these bytes" can be decided
// by a substring search with no false negatives.
func (t *Top) EscapedASCII() bool {
	return t != nil && t.escapedASCII
}

// HasEscapedNames reports whether any top-level name contains a JSON escape.
func (t *Top) HasEscapedNames() bool {
	return t != nil && t.escapedNames
}

// HasInvalidNames reports whether a top-level name is not valid UTF-8 as
// written. encoding/json decodes such a name with replacement characters and
// writes that repaired name when it encodes the object again, so a document
// with one is not left byte-for-byte alone by a decode/encode round trip even
// when nothing in it was changed.
func (t *Top) HasInvalidNames() bool {
	return t != nil && t.invalidNames
}

// decodeName returns the name a quoted object key decodes to. A key of plain
// ASCII with no escapes is its own text; anything else is decoded by
// encoding/json, so that escapes and invalid UTF-8 come out exactly as they
// do in a map decoded by it.
func decodeName(quoted []byte, escaped bool) (string, bool) {
	return decodeNameBackend(quoted, escaped)
}

// String decodes a raw JSON string value; ok is false for any other value.
func String(raw []byte) (value string, ok bool) {
	if len(raw) < 2 || raw[0] != '"' {
		return "", false
	}
	return decodeName(raw, bytes.IndexByte(raw, '\\') >= 0)
}

// Has reports whether the document has a top-level key name (even when its
// value is null).
func (t *Top) Has(name string) bool {
	_, ok := t.Raw(name)
	return ok
}

// Raw returns the bytes of the value of top-level key name (a sub-slice of
// the scanned body, not a copy). With duplicate names the last one wins,
// matching encoding/json.
func (t *Top) Raw(name string) ([]byte, bool) {
	raw, _, ok := t.RawSpan(name)
	return raw, ok
}

// RawSpan returns Raw and its starting byte offset in Bytes.
func (t *Top) RawSpan(name string) (raw []byte, offset int, ok bool) {
	if t == nil {
		return nil, 0, false
	}
	for i := len(t.entries) - 1; i >= 0; i-- {
		if e := t.entries[i]; e.name == name {
			return t.body[e.start:e.end], int(e.start), true
		}
	}
	return nil, 0, false
}

// RawFold returns the last value whose name matches under Unicode case folding.
func (t *Top) RawFold(name string) []byte {
	if t != nil {
		for i := len(t.entries) - 1; i >= 0; i-- {
			if e := t.entries[i]; strings.EqualFold(e.name, name) {
				return t.body[e.start:e.end]
			}
		}
	}
	return nil
}

// RawFoldAll returns, in document order, the value of every top-level key
// that encoding/json would store into a struct field named name: keys equal
// to name under Unicode case folding. Decoding each returned value in order
// into the same destination reproduces what decoding the whole body into a
// struct with that one field does, duplicates included.
func (t *Top) RawFoldAll(name string) [][]byte {
	if t == nil {
		return nil
	}
	var values [][]byte
	for _, e := range t.entries {
		if strings.EqualFold(e.name, name) {
			values = append(values, t.body[e.start:e.end])
		}
	}
	return values
}

// IsNull reports whether raw is the JSON literal null.
func IsNull(raw []byte) bool {
	return string(raw) == "null"
}

// Project decodes only the named top-level keys into a
// map[string]interface{}, exactly as json.Unmarshal of the whole body into a
// map[string]interface{} would have decoded them. Keys that are absent from
// the body are absent from the result. It returns false when one of the
// requested values cannot be decoded (a number outside the float64 range).
//
// Code that reads a fixed set of top-level keys from the fully decoded map
// gets the same answers from the projection, for the price of the values it
// actually reads.
func (t *Top) Project(names ...string) (map[string]interface{}, bool) {
	fields := make(map[string]interface{}, len(names))
	for _, name := range names {
		raw, ok := t.Raw(name)
		if !ok {
			continue
		}
		value, decoded := decodeValueBackend(raw)
		if !decoded {
			return nil, false
		}
		fields[name] = value
	}
	return fields, true
}

// Range calls fn for every top-level member in document order, duplicates
// included (a later duplicate is the one encoding/json keeps).
func (t *Top) Range(fn func(name string, raw []byte)) {
	if t == nil {
		return
	}
	for _, e := range t.entries {
		fn(e.name, t.body[e.start:e.end])
	}
}

// RangeMembers calls fn for each member in document order, including duplicates.
// member covers the original quoted name, colon and value, without separators.
func (t *Top) RangeMembers(fn func(name string, member []byte)) {
	if t == nil {
		return
	}
	var previousEnd int64
	for _, e := range t.entries {
		// Before the next name there are only delimiters and whitespace.
		start := previousEnd + int64(bytes.IndexByte(t.body[previousEnd:e.start], '"'))
		fn(e.name, t.body[start:e.end])
		previousEnd = e.end
	}
}

// HasDuplicates reports whether a top-level name occurs more than once.
func (t *Top) HasDuplicates() bool {
	if t == nil || len(t.entries) < 2 {
		return false
	}
	seen := make(map[string]struct{}, len(t.entries))
	for _, entry := range t.entries {
		if _, ok := seen[entry.name]; ok {
			return true
		}
		seen[entry.name] = struct{}{}
	}
	return false
}

// Edit changes one top-level member in Rewrite: Raw replaces the value of
// Name (or adds the member when the document has none), a nil Raw removes it.
type Edit struct {
	Name string
	Raw  []byte
}

// Rewrite returns a new document with edits applied. Members that are not
// edited are copied byte for byte, in their original order; this is what
// lets a request body be changed in a small field without decoding and
// re-encoding the conversation next to it. Like a decode into a map, the
// result has each name once: of duplicated members only the last survives.
// Added members follow the existing ones in the order given.
//
// The result is equivalent JSON to "decode into a map, apply the edits,
// encode", not the same bytes: that round trip also sorts keys and rewrites
// string escapes and whitespace, which Rewrite leaves as the client sent them.
func (t *Top) Rewrite(edits ...Edit) []byte {
	if t == nil {
		return nil
	}
	return t.RewriteTop(edits...).body
}

// RewriteTop is Rewrite returning the result already scanned: the layout of
// the new document is known while it is being written, so the next reader
// does not have to scan it again. Bytes returns the document.
func (t *Top) RewriteTop(edits ...Edit) *Top {
	if t == nil {
		return nil
	}
	size := len(t.body) + 2
	lastEdit := make(map[string][]byte, len(edits))
	for _, e := range edits {
		size += len(e.Name) + len(e.Raw) + 8
		lastEdit[e.Name] = e.Raw
	}
	out := make([]byte, 0, size)
	out = append(out, '{')
	entries := make([]entry, 0, len(t.entries)+len(edits))
	lastPosition := make(map[string]int, len(t.entries))
	for i, entry := range t.entries {
		lastPosition[entry.name] = i
	}
	for i, entry := range t.entries {
		if lastPosition[entry.name] != i {
			continue
		}
		raw := t.body[entry.start:entry.end]
		if edited, ok := lastEdit[entry.name]; ok {
			if edited != nil {
				out, entries = appendMember(out, entries, entry.name, bytes.Trim(edited, " \t\r\n"))
			}
			delete(lastEdit, entry.name)
			continue
		}
		out, entries = appendMember(out, entries, entry.name, raw)
	}
	for _, e := range edits {
		// An added name takes the position of its first non-delete edit,
		// with the value (or deletion) from its last edit.
		if e.Raw == nil {
			continue
		}
		raw := lastEdit[e.Name]
		delete(lastEdit, e.Name)
		if raw == nil {
			continue
		}
		out, entries = appendMember(out, entries, e.Name, bytes.Trim(raw, " \t\r\n"))
	}
	// Keep the flag conservative for escapes in the source or any edit.
	escaped := t.escapedASCII
	for _, e := range edits {
		escaped = escaped || HasEscapedASCII(e.Raw)
	}
	// Names are written from their decoded form, so they are valid now.
	return &Top{body: append(out, '}'), entries: entries, escapedASCII: escaped}
}

func appendMember(out []byte, entries []entry, name string, raw []byte) ([]byte, []entry) {
	if len(out) > 1 {
		out = append(out, ',')
	}
	out, _ = jsontext.AppendQuote(out, name)
	out = append(out, ':')
	start := len(out)
	out = append(out, raw...)
	return out, append(entries, entry{name: name, start: int64(start), end: int64(len(out))})
}

// FitsFloat64 reports whether every number in the object fits in float64.
func (t *Top) FitsFloat64() bool {
	if t == nil {
		return false
	}
	if t.numberFitKnown {
		return t.numbersFit
	}
	return FitsFloat64(t.body)
}

// Bytes returns the document the Top describes.
func (t *Top) Bytes() []byte {
	if t == nil {
		return nil
	}
	return t.body
}

// Describes reports whether t is a scan of exactly this slice (the same
// memory, not merely equal contents), so that it can stand in for scanning
// body again.
func (t *Top) Describes(body []byte) bool {
	return t != nil && len(t.body) == len(body) && (len(body) == 0 || &t.body[0] == &body[0])
}

// ScanArray returns the elements of a JSON array as sub-slices of raw, in
// order, without decoding them. It returns false unless raw is exactly one
// syntactically valid JSON array.
func ScanArray(raw []byte) ([][]byte, bool) {
	return scanArrayBackend(raw)
}

// SpliceArray returns body with body[offset:offset+n] replaced by a JSON array
// of elements, in a single allocation.
func SpliceArray(body []byte, offset, n int, elements [][]byte) []byte {
	size := len(body) - n + 2 + max(0, len(elements)-1)
	for _, e := range elements {
		size += len(e)
	}
	out := make([]byte, 0, size)
	out = append(out, body[:offset]...)
	out = append(out, '[')
	for i, e := range elements {
		if i > 0 {
			out = append(out, ',')
		}
		out = append(out, e...)
	}
	out = append(out, ']')
	return append(out, body[offset+n:]...)
}

// Member is one member of an object EditObjects is visiting. Name and Value are
// the document's own bytes, before any edit; Name is decoded and unquoted.
type Member struct {
	Name  []byte
	Value []byte

	prevEnd, start     int // end of the previous member, start of this name
	valueStart, end    int
	patchFrom, patchTo int // patches made inside the value
	replacement        []byte
	edit               memberEdit
}

type memberEdit uint8

const (
	memberKept memberEdit = iota
	memberReplaced
	memberRemoved
)

// Replace gives the member the value raw.
func (m *Member) Replace(raw []byte) { m.replacement, m.edit = raw, memberReplaced }

// Remove drops the member.
func (m *Member) Remove() { m.edit = memberRemoved }

// LastMember returns the last member called name, the one encoding/json keeps, or nil.
func LastMember(members []Member, name string) *Member {
	for i := len(members) - 1; i >= 0; i-- {
		if string(members[i].Name) == name {
			return &members[i]
		}
	}
	return nil
}

// Item is an array element with byte ranges for common message fields.
// All values refer to Raw. Its bytes must be treated as read-only.
type Item struct {
	Raw                         []byte
	role, kind, content, output itemSpan
}

type itemSpan struct{ start, end int }

func (item *Item) Role() []byte    { return item.rawMember(item.role) }
func (item *Item) Type() []byte    { return item.rawMember(item.kind) }
func (item *Item) Content() []byte { return item.rawMember(item.content) }
func (item *Item) Output() []byte  { return item.rawMember(item.output) }

func (item *Item) rawMember(span itemSpan) []byte {
	if span.end == 0 {
		return nil
	}
	return item.Raw[span.start:span.end:span.end]
}

// ScanItemList is ScanItems that also takes a single object, as a list of one.
func ScanItemList(raw []byte) ([]Item, bool) {
	element := bytes.Trim(raw, " \t\r\n")
	if len(element) == 0 || element[0] != '{' {
		return ScanItems(raw)
	}
	top, ok := ScanTop(element)
	if !ok {
		return nil, false
	}
	return []Item{itemFromTop(top)}, true
}

func itemFromTop(top *Top) Item {
	element := top.body
	item := Item{Raw: element[:len(element):len(element)]}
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
	return item
}

// JoinArray is the inverse of ScanArray: a JSON array of the given raw
// elements.
func JoinArray(elements [][]byte) []byte {
	return SpliceArray(nil, 0, 0, elements)
}

// Object is a request body opened for editing its top-level members. It
// stands in for the pattern
//
//	var fields map[string]json.RawMessage
//	json.Unmarshal(body, &fields)
//	... read and change fields ...
//	body, _ = json.Marshal(fields)
//
// which copies every member on the way in and re-encodes every member on the
// way out. Fields holds the same names and the same raw values, but as
// sub-slices of the body, and Encode writes back only what was changed.
type Object struct {
	// Fields are the top-level members, last duplicate winning, exactly as
	// json.Unmarshal into map[string]json.RawMessage yields them. Callers add,
	// replace and delete entries freely; the values must not be modified in
	// place.
	Fields map[string]json.RawMessage

	top      *Top
	original map[string]json.RawMessage
}

// ParseObject opens body. It returns false for anything json.Unmarshal would
// not decode into a non-nil map[string]json.RawMessage.
func ParseObject(body []byte) (*Object, bool) {
	return parseObject(body, false)
}

// ParseObjectWithFloat64Numbers indexes body and checks that every number
// can be decoded into float64, as required by a decode into map[string]any.
func ParseObjectWithFloat64Numbers(body []byte) (*Object, bool) {
	return parseObject(body, true)
}

func parseObject(body []byte, float64Numbers bool) (*Object, bool) {
	top, ok := scanTop(body, float64Numbers)
	if !ok {
		return nil, false
	}
	return top.Object(), true
}

// Object opens an editable view of the top-level members from this scan.
func (t *Top) Object() *Object {
	if t == nil {
		return nil
	}
	return objectFromTop(t)
}

func objectFromTop(top *Top) *Object {
	fields := make(map[string]json.RawMessage, len(top.entries)+2)
	for _, e := range top.entries {
		fields[e.name] = top.body[e.start:e.end:e.end]
	}
	original := make(map[string]json.RawMessage, len(fields))
	for name, raw := range fields {
		original[name] = raw
	}
	return &Object{Fields: fields, top: top, original: original}
}

// Top returns the scan the object was opened from.
func (o *Object) Top() *Top { return o.top }

// Changed reports whether Fields differs from the body the object was opened
// from.
func (o *Object) Changed() bool {
	if o == nil {
		return false
	}
	if o.top == nil {
		return o.Fields != nil
	}
	return o.Fields == nil || len(o.Edits()) > 0
}

// Edits reports the changes made to the object since opening its scan.
func (o *Object) Edits() []Edit {
	if o == nil || o.top == nil {
		return nil
	}
	var edits []Edit
	for _, e := range o.top.entries {
		raw, kept := o.Fields[e.name]
		switch {
		case !kept:
			edits = append(edits, Edit{Name: e.name})
		case !sameBytes(raw, o.original[e.name]):
			edits = append(edits, Edit{Name: e.name, Raw: rawFieldValue(raw)})
		}
	}
	var added []string
	for name := range o.Fields {
		if _, existed := o.original[name]; !existed {
			added = append(added, name)
		}
	}
	slices.Sort(added)
	for _, name := range added {
		edits = append(edits, Edit{Name: name, Raw: rawFieldValue(o.Fields[name])})
	}
	return edits
}

// A present nil RawMessage encodes as null. Only deleting the map entry
// produces a removal edit.
func rawFieldValue(raw json.RawMessage) []byte {
	if raw == nil {
		return []byte("null")
	}
	return raw
}

func sameBytes(a, b []byte) bool {
	return len(a) == len(b) && (len(a) == 0 || &a[0] == &b[0] || bytes.Equal(a, b))
}

// Encode returns the body with the changes made to Fields. Members that were
// not changed keep their bytes and their order; added members follow, sorted
// by name. With nothing changed -- and nothing a decode/encode round trip
// would have normalised on its own: no duplicate names to resolve, no name
// that is invalid UTF-8 to repair -- the result is the original body itself,
// not a copy.
//
// The result is the same JSON value json.Marshal(Fields) encodes, in a
// different layout: json.Marshal also sorts the members, compacts them and
// re-escapes their strings. Encode returns nil for invalid field values.
// Call MarshalJSON for the encoding error.
func (o *Object) Encode() []byte {
	body, _ := o.MarshalJSON()
	return body
}

func (o *Object) encode(edits []Edit) []byte {
	if len(edits) == 0 && !o.top.HasDuplicates() && !o.top.HasInvalidNames() {
		return o.top.body
	}
	return o.top.Rewrite(edits...)
}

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
func HasEscapedASCII(data []byte) bool {
	return hasEscapedASCIIBackend(data)
}

// ObjectView represents a request-scoped object. When decoded by this
// package's Unmarshal, its fields refer to the input buffer. Keep the input
// unchanged while using the view and replace field values instead of editing
// their bytes.
type ObjectView struct {
	Object
}

// Unmarshal decodes JSON. ObjectView indexes the input without copying it.
// The Rust codec also reads flat structs with scalar fields and RawMessage.
// Other destinations and unsupported inputs use the standard Go decoder.
func Unmarshal(data []byte, dst any) error {
	if view, ok := dst.(*ObjectView); ok && view != nil {
		if obj, ok := ParseObject(data); ok {
			view.Object = *obj
			return nil
		}
	}
	if unmarshalRustStruct(data, dst) {
		return nil
	}
	return json.Unmarshal(data, dst)
}

// Marshal encodes JSON. For ObjectView it preserves the layout of untouched
// fields. Other values use the standard Go encoder.
func Marshal(value any) ([]byte, error) {
	if view, ok := value.(*ObjectView); ok && view != nil {
		return view.MarshalJSON()
	}
	return json.Marshal(value)
}

// UnmarshalJSON replaces the object and owns a copy of the input. Raw field
// values remain valid after the caller reuses its input buffer.
func (o *Object) UnmarshalJSON(data []byte) error {
	top, ok := ScanTop(data)
	if !ok {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(data, &fields); err != nil {
			return err
		}
		*o = Object{Fields: fields}
		return nil
	}
	top.body = bytes.Clone(data)
	*o = *objectFromTop(top)
	return nil
}

// MarshalJSON encodes this object, validating newly supplied raw values. The
// scanner already validated the values retained from the original input.
func (o *Object) MarshalJSON() ([]byte, error) {
	if o == nil || o.top == nil || o.Fields == nil {
		if o == nil {
			return json.Marshal(nil)
		}
		return json.Marshal(o.Fields)
	}
	edits := o.Edits()
	for _, edit := range edits {
		if edit.Raw != nil && !validBackend(edit.Raw) {
			// Use encoding/json's error for invalid values.
			return json.Marshal(o.Fields)
		}
	}
	return o.encode(edits), nil
}
