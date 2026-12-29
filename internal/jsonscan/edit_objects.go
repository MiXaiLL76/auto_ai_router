package jsonscan

import (
	"cmp"
	"slices"
)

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

// LastMember returns the last member called name, the one encoding/json keeps, or nil.
func LastMember(members []Member, name string) *Member {
	for i := len(members) - 1; i >= 0; i-- {
		if string(members[i].Name) == name {
			return &members[i]
		}
	}
	return nil
}
