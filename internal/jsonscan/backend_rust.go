package jsonscan

/*
#cgo LDFLAGS: ${SRCDIR}/rust/target/release/libjsonscan_native.a
#cgo linux LDFLAGS: -ldl -lpthread -lm
#cgo noescape jsonscan_scan
#cgo nocallback jsonscan_scan
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
	size_t start, end, name_start, name_end, escaped;
} scan_span;

ptrdiff_t jsonscan_scan(const uint8_t *, size_t, const uint8_t *, size_t,
	uint32_t, bool, scan_span *, size_t, uint8_t *);
*/
import "C"

import (
	"bytes"
	"math"
	"unicode/utf8"
	"unsafe"
)

const (
	rustTop = iota
	rustArray
	rustArrayMembers
	rustFind
	rustValidate
	rustDecode
	rustItems
)

const (
	scanEscapedASCII = 1 << iota
	scanWideNumber
)

// maxWalkObjectKeys bounds the duplicate-name check FindKey makes on every
// object it walks (each new name is compared with the names before it). An
// object with more members than this is not walked; FindKey reports that it
// cannot answer and the caller decodes instead.
const maxWalkObjectKeys = 128

func rustScan(body []byte, key string, op uint32, float64Numbers bool, spans []C.scan_span) (int, uint8) {
	var flags C.uint8_t
	count := C.jsonscan_scan(
		(*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(body))), C.size_t(len(body)),
		(*C.uint8_t)(unsafe.Pointer(unsafe.StringData(key))), C.size_t(len(key)),
		C.uint32_t(op), C.bool(float64Numbers), unsafe.SliceData(spans),
		C.size_t(len(spans)), &flags,
	)
	return int(count), uint8(flags)
}

func scanTop(body []byte, float64Numbers bool) (*Top, bool) {
	var local [16]C.scan_span
	spans := local[:]
	count, flags := rustScan(body, "", rustTop, float64Numbers, spans)
	if count < 0 {
		return nil, false
	}
	if count > len(spans) {
		spans = make([]C.scan_span, count)
		rustScan(body, "", rustTop, float64Numbers, spans)
	}
	top := &Top{body: body, entries: make([]entry, count, max(16, count)), escapedASCII: flags&scanEscapedASCII != 0, numberFitKnown: true, numbersFit: flags&scanWideNumber == 0}
	for i, span := range spans[:count] {
		quoted := body[span.name_start:span.name_end]
		nameEscaped := span.escaped != 0
		name, ok := decodeName(quoted, nameEscaped)
		if !ok {
			return nil, false
		}
		top.entries[i] = entry{name: name, start: int64(span.start), end: int64(span.end)}
		top.escapedNames = top.escapedNames || nameEscaped
		top.invalidNames = top.invalidNames || !utf8.Valid(quoted)
	}
	return top, true
}

func scanArrayBackend(raw []byte) ([][]byte, bool) {
	elements, _, ok := rustArraySpans(raw, "", rustArray)
	return elements, ok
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
	return rustArraySpans(raw, member, rustArrayMembers)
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

// ScanItems indexes role, type, content and output in every object element.
// It retains the last occurrence of a member, including escaped spellings.
func ScanItems(raw []byte) ([]Item, bool) {
	const spansPerItem = 5
	var local [16 * spansPerItem]C.scan_span
	spans := local[:]
	count, _ := rustScan(raw, "", rustItems, false, spans)
	if count < 0 {
		return nil, false
	}
	if count > len(spans) {
		spans = make([]C.scan_span, count)
		rustScan(raw, "", rustItems, false, spans)
	}
	items := make([]Item, count/spansPerItem)
	for i := range items {
		group := spans[i*spansPerItem:][:spansPerItem]
		element := group[0]
		field := func(span C.scan_span) itemSpan {
			if span.end == 0 {
				return itemSpan{}
			}
			return itemSpan{int(span.start - element.start), int(span.end - element.start)}
		}
		items[i] = Item{
			Raw:  raw[element.start:element.end:element.end],
			role: field(group[1]), kind: field(group[2]), content: field(group[3]), output: field(group[4]),
		}
	}
	return items, true
}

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
func FindKey(raw []byte, key string) ([][]byte, bool) {
	values, _, ok := rustArraySpans(raw, key, rustFind)
	return values, ok
}

func rustArraySpans(raw []byte, key string, op uint32) (elements, values [][]byte, ok bool) {
	var local [64]C.scan_span
	spans := local[:]
	count, _ := rustScan(raw, key, op, op == rustFind, spans)
	if count < 0 {
		// Historically an empty array followed by garbage returns empty slices.
		if op != rustFind {
			tail := bytes.TrimLeft(raw, " \t\r\n")
			if len(tail) != 0 && tail[0] == '[' {
				tail = bytes.TrimLeft(tail[1:], " \t\r\n")
				if len(tail) != 0 && tail[0] == ']' {
					if op == rustArrayMembers {
						values = make([][]byte, 0, 64)
					}
					return make([][]byte, 0, 64), values, false
				}
			}
		}
		return nil, nil, false
	}
	if op == rustFind && count == 0 {
		return nil, nil, true
	}
	if count > len(spans) {
		spans = make([]C.scan_span, count)
		rustScan(raw, key, op, op == rustFind, spans)
	}
	elements = make([][]byte, count)
	if op == rustArrayMembers {
		values = make([][]byte, count)
	}
	for i, span := range spans[:count] {
		elements[i] = raw[span.start:span.end:span.end]
		if values != nil && span.name_end != 0 {
			values[i] = raw[span.name_start:span.name_end:span.name_end]
		}
	}
	return elements, values, true
}

func validBackend(data []byte) bool {
	var local [1]C.scan_span
	count, _ := rustScan(data, "", rustValidate, false, local[:])
	return count >= 0
}

// FitsFloat64 reports whether raw is a valid JSON value whose numbers fit in float64.
func FitsFloat64(raw []byte) bool {
	var local [1]C.scan_span
	count, _ := rustScan(raw, "", rustValidate, true, local[:])
	return count >= 0
}

func decodeValueBackend(raw []byte) (any, bool) {
	var local [64]C.scan_span
	tape := local[:]
	count, _ := rustScan(raw, "", rustDecode, false, tape)
	if count < 0 {
		return nil, false
	}
	if count > len(tape) {
		tape = make([]C.scan_span, count)
		rustScan(raw, "", rustDecode, false, tape)
	}
	at := 0
	return decodeTape(raw, tape[:count], &at), true
}

func decodeTape(raw []byte, tape []C.scan_span, at *int) any {
	token := tape[*at]
	(*at)++
	switch token.escaped {
	case '{':
		object := make(map[string]any)
		for tape[*at].escaped != '}' {
			key := decodeTape(raw, tape, at).(string)
			object[key] = decodeTape(raw, tape, at)
		}
		(*at)++
		return object
	case '[':
		array := []any{}
		for tape[*at].escaped != ']' {
			array = append(array, decodeTape(raw, tape, at))
		}
		(*at)++
		return array
	case '"':
		value, _ := String(raw[token.start:token.end])
		return value
	case 't':
		return true
	case 'f':
		return false
	case '0':
		return math.Float64frombits(uint64(token.start) | uint64(token.end)<<32)
	default: // null
		return nil
	}
}
