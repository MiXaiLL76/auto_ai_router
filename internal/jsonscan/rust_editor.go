package jsonscan

/*
#include "rust_editor.h"

extern int jsonscanGoOpaque(uintptr_t, size_t, size_t, size_t);
extern int jsonscanGoVisit(uintptr_t, size_t, editor_member *, size_t, size_t);
extern void jsonscanGoFinish(uintptr_t, editor_patch *, size_t);

#cgo noescape jsonscan_apply_patches
#cgo nocallback jsonscan_apply_patches
*/
import "C"

import (
	"runtime"
	"runtime/cgo"
	"unsafe"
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

// LastMember returns the last member called name, the one encoding/json keeps, or nil.
func LastMember(members []Member, name string) *Member {
	for i := len(members) - 1; i >= 0; i-- {
		if string(members[i].Name) == name {
			return &members[i]
		}
	}
	return nil
}

type nativeEditor struct {
	body         []byte
	opaque       func([]byte) bool
	visit        func([]byte, []Member)
	names        map[int][]byte
	members      []Member
	replacements [][]byte
	result       []byte
	panicValue   any
}

const noNativeIndex = ^C.size_t(0)

// EditObjects calls visit for every object of body, inner objects first, and
// returns body with the edits visit made to their members. parent is the name
// the object, or the arrays it is in, is stored under. An edit of a member
// discards the edits made inside its value. Objects inside a member opaque reports
// true for are not visited. members is valid only during the
// call. Untouched bytes stay as they are, and body itself is returned when
// nothing is edited. ok is false when body is not one valid JSON value.
func EditObjects(body []byte, opaque func([]byte) bool, visit func([]byte, []Member)) ([]byte, bool) {
	editor := nativeEditor{body: body, opaque: opaque, visit: visit, names: make(map[int][]byte)}
	handle := cgo.NewHandle(&editor)
	defer handle.Delete()
	ok := C.jsonscan_edit_objects(
		nativeBytes(body), C.uintptr_t(handle),
		C.editor_opaque(C.jsonscanGoOpaque), C.editor_visit(C.jsonscanGoVisit), C.editor_finish(C.jsonscanGoFinish),
	)
	if editor.panicValue != nil {
		panic(editor.panicValue)
	}
	if !ok {
		return nil, false
	}
	if editor.result == nil {
		return body, true
	}
	return editor.result, true
}

//export jsonscanGoOpaque
func jsonscanGoOpaque(handle C.uintptr_t, start, end, escaped C.size_t) (result C.int) {
	editor := cgo.Handle(handle).Value().(*nativeEditor)
	defer func() {
		if value := recover(); value != nil {
			editor.panicValue = value
			result = -1
		}
	}()
	name := editor.body[start+1 : end-1]
	if escaped != 0 {
		decoded, ok := decodeName(editor.body[start:end], true)
		if !ok {
			return -1
		}
		name = []byte(decoded)
	}
	editor.names[int(start)] = name
	if editor.opaque(name) {
		return 1
	}
	return 0
}

//export jsonscanGoVisit
func jsonscanGoVisit(handle C.uintptr_t, parent C.size_t, data *C.editor_member, count, patchCount C.size_t) (result C.int) {
	editor := cgo.Handle(handle).Value().(*nativeEditor)
	defer func() {
		if value := recover(); value != nil {
			editor.panicValue = value
			result = -1
		}
	}()
	spans := unsafe.Slice(data, int(count))
	if int(count) > cap(editor.members) {
		editor.members = make([]Member, count)
	}
	members := editor.members[:count]
	for i, span := range spans {
		members[i] = Member{
			Name: editor.names[int(span.name_start)], Value: editor.body[span.value_start:span.end:span.end],
			start: int(span.name_start), prevEnd: int(span.prev_end), valueStart: int(span.value_start),
			end: int(span.end), patchFrom: int(span.patch_from), patchTo: int(span.patch_to),
		}
		delete(editor.names, int(span.name_start))
	}
	var parentName []byte
	if parent != noNativeIndex {
		parentName = editor.names[int(parent)]
	}
	editor.visit(parentName, members)
	for i, member := range members {
		if member.edit != memberKept && (member.patchFrom < 0 ||
			member.patchFrom > member.patchTo || member.patchTo > int(patchCount)) {
			panic("jsonscan: member carried an invalid patch range")
		}
		span := &spans[i]
		span.name_start, span.prev_end = C.size_t(member.start), C.size_t(member.prevEnd)
		span.value_start, span.end = C.size_t(member.valueStart), C.size_t(member.end)
		span.patch_from, span.patch_to = C.size_t(member.patchFrom), C.size_t(member.patchTo)
		span.edit = C.size_t(member.edit)
		if member.edit == memberReplaced {
			span.replacement = C.size_t(len(editor.replacements))
			editor.replacements = append(editor.replacements, member.replacement)
		}
	}
	clear(members)
	return 0
}

//export jsonscanGoFinish
func jsonscanGoFinish(handle C.uintptr_t, data *C.editor_patch, count C.size_t) {
	editor := cgo.Handle(handle).Value().(*nativeEditor)
	defer func() {
		if value := recover(); value != nil {
			editor.panicValue = value
		}
	}()
	size := len(editor.body)
	patches := unsafe.Slice(data, int(count))
	var pins runtime.Pinner
	defer pins.Unpin()
	views := make([]C.jsonscan_bytes, len(editor.replacements))
	var at C.size_t
	for _, patch := range patches {
		// Defer malformed callback edits to a recoverable Go bounds panic.
		_ = editor.body[at:patch.start]
		_ = editor.body[patch.start:patch.end]
		at = patch.end
		size -= int(patch.end - patch.start)
		if patch.replacement != noNativeIndex {
			raw := editor.replacements[patch.replacement]
			size += len(raw)
			if views[patch.replacement].data == nil {
				views[patch.replacement] = pinNativeBytes(&pins, raw)
			}
		}
	}
	out := make([]byte, size)
	// A replacement may make the document empty. Supply a non-null empty
	// buffer to the native slice constructor in that case.
	var empty C.uint8_t
	destination := &empty
	if len(out) != 0 {
		destination = (*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(out)))
	}
	C.jsonscan_apply_patches(
		nativeBytes(editor.body), data, count,
		unsafe.SliceData(views), C.size_t(len(views)), destination, C.size_t(len(out)),
	)
	editor.result = out
}
