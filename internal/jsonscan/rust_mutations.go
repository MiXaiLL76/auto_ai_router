//go:build cgo && !jsonscan_go

package jsonscan

/*
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rust.h"
#cgo noescape jsonscan_splice
#cgo nocallback jsonscan_splice
ptrdiff_t jsonscan_splice(jsonscan_bytes, size_t, size_t, jsonscan_bytes, const size_t *, size_t,
	uint8_t *, size_t);
#cgo noescape jsonscan_escaped_ascii
#cgo nocallback jsonscan_escaped_ascii
ptrdiff_t jsonscan_escaped_ascii(jsonscan_bytes);
#cgo noescape jsonscan_decode_string
#cgo nocallback jsonscan_decode_string
ptrdiff_t jsonscan_decode_string(jsonscan_bytes, uint8_t *, size_t);
#cgo noescape jsonscan_replace
#cgo nocallback jsonscan_replace
ptrdiff_t jsonscan_replace(jsonscan_bytes, size_t, size_t, jsonscan_bytes, uint8_t *, size_t);
#cgo noescape jsonscan_normalize
#cgo nocallback jsonscan_normalize
ptrdiff_t jsonscan_normalize(jsonscan_bytes, uint8_t *, size_t, bool *);
*/
import "C"

import (
	"bytes"
	"slices"
	"unicode/utf8"
	"unsafe"
)

func nativeBytes(data []byte) C.jsonscan_bytes {
	return C.jsonscan_bytes{
		data: (*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(data))),
		len:  C.size_t(len(data)),
	}
}

// Negative statuses other than -2 describe ordinary input rejection.
// -2 is reserved for an unwinding Rust panic at the FFI boundary.
func checkedRustResult(operation string, status int) int {
	if status == -2 {
		panic("jsonscan: Rust panic in " + operation)
	}
	return status
}

func spliceArray(body []byte, offset, n int, elements [][]byte) ([]byte, int) {
	// Keep Go's slice-bound checks before passing indices to native code.
	_ = body[:offset]
	_ = body[offset+n:]
	var smallLengths [32]C.size_t
	var smallPacked [4096]byte
	lengths := smallLengths[:0]
	if len(elements) > len(smallLengths) {
		lengths = make([]C.size_t, 0, len(elements))
	}
	total := 0
	for _, element := range elements {
		lengths = append(lengths, C.size_t(len(element)))
		total += len(element)
	}
	packed := smallPacked[:0]
	if total > len(smallPacked) {
		packed = make([]byte, 0, total)
	}
	for _, element := range elements {
		packed = append(packed, element...)
	}
	size := len(body) - n + 2 + total + max(0, len(elements)-1)
	out := make([]byte, size)
	flags := C.jsonscan_splice(
		nativeBytes(body), C.size_t(offset), C.size_t(offset+n), nativeBytes(packed),
		unsafe.SliceData(lengths), C.size_t(len(lengths)),
		(*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(out))), C.size_t(size),
	)
	return out, checkedRustResult("splice", int(flags))
}

func hasEscapedASCIIBackend(data []byte) bool {
	return len(data) >= 5 && checkedRustResult("escaped_ascii", int(C.jsonscan_escaped_ascii(nativeBytes(data)))) != 0
}

func decodeNameBackend(quoted []byte, escaped bool) (string, bool) {
	inner := quoted[1 : len(quoted)-1]
	if !escaped {
		ascii := true
		for _, character := range inner {
			if character >= 0x80 {
				ascii = false
				break
			}
		}
		if ascii {
			return string(inner), true
		}
	}
	var small [768]byte
	capacity := 3 * len(inner)
	output := small[:]
	if capacity > len(small) {
		output = make([]byte, capacity)
	}
	size := C.jsonscan_decode_string(
		nativeBytes(quoted), (*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(output))),
		C.size_t(len(output)),
	)
	n := checkedRustResult("decode_string", int(size))
	if n < 0 {
		return "", false
	}
	return string(output[:n]), true
}

// Normalize gives an incoming JSON object a stable spelling for byte searches.
// It repairs invalid UTF-8, expands safe printable ASCII escapes, and keeps
// the last value for each top-level name. Input needing no edits shares its buffer.
func Normalize(body []byte) (*Top, bool) {
	top, ok := ScanTop(body)
	if !ok {
		return nil, false
	}
	if top.EscapedASCII() || !utf8.Valid(body) {
		out := make([]byte, len(body))
		var changed C.bool
		normalize := func() int {
			return checkedRustResult("normalize", int(C.jsonscan_normalize(nativeBytes(body),
				(*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(out))), C.size_t(len(out)), &changed)))
		}
		size := normalize()
		if size > len(out) {
			out = make([]byte, size)
			size = normalize()
		}
		if changed {
			top, ok = ScanTop(out[:size])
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
// It declines missing and duplicate member names and invalid replacement JSON.
func (t *Top) ReplaceValue(name string, raw []byte) (*Top, bool) {
	raw = bytes.Trim(raw, " \t\r\n")
	return t.replace(name, func(old entry) ([]byte, int) {
		out := make([]byte, len(t.body)-int(old.end-old.start)+len(raw))
		flags := C.jsonscan_replace(nativeBytes(t.body), C.size_t(old.start), C.size_t(old.end), nativeBytes(raw),
			(*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(out))), C.size_t(len(out)))
		return out, checkedRustResult("replace", int(flags))
	})
}

// ReplaceArray replaces one existing value with a JSON array of raw elements.
func (t *Top) ReplaceArray(name string, elements [][]byte) (*Top, bool) {
	return t.replace(name, func(old entry) ([]byte, int) {
		return spliceArray(t.body, int(old.start), int(old.end-old.start), elements)
	})
}

func (t *Top) replace(name string, splice func(entry) ([]byte, int)) (*Top, bool) {
	if t == nil || t.HasDuplicates() {
		return nil, false
	}
	index := slices.IndexFunc(t.entries, func(e entry) bool { return e.name == name })
	if index < 0 {
		return nil, false
	}
	body, flags := splice(t.entries[index])
	if flags < 0 {
		return nil, false
	}
	next := *t
	next.body = body
	next.escapedASCII = t.escapedASCII || flags&scanEscapedASCII != 0
	// An overflowing replacement proves the result is wide. Otherwise, a
	// previously wide number may have been inside the replaced value.
	next.numbersFit = t.numbersFit && flags&scanWideNumber == 0
	next.numberFitKnown = flags&scanWideNumber != 0 || (t.numberFitKnown && t.numbersFit)
	next.entries = slices.Clone(t.entries)
	shift := int64(len(body) - len(t.body))
	next.entries[index].end += shift
	for i := index + 1; i < len(next.entries); i++ {
		next.entries[i].start += shift
		next.entries[i].end += shift
	}
	return &next, true
}
