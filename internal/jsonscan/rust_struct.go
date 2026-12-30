//go:build cgo && !jsonscan_go

package jsonscan

/*
#include "rust.h"

typedef struct { size_t start, end; uint8_t kind; } typed_field;
typedef struct { size_t start, end; uint64_t bits; } typed_value;

#cgo noescape jsonscan_struct_decode
#cgo nocallback jsonscan_struct_decode
ptrdiff_t jsonscan_struct_decode(jsonscan_bytes, jsonscan_bytes, const typed_field *, size_t, typed_value *);
#cgo noescape jsonscan_struct_encode
#cgo nocallback jsonscan_struct_encode
ptrdiff_t jsonscan_struct_encode(jsonscan_bytes, jsonscan_bytes, const typed_field *,
	const typed_value *, size_t, uint32_t, uint8_t *, size_t);
*/
import "C"

import (
	"bytes"
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"sync"
	"unsafe"
)

const (
	structString = iota + 1
	structBool
	structSigned
	structUnsigned
	structFloat32
	structFloat64
	structRaw
)

const maxStructFields = 32

type structPlan struct {
	names     []byte
	fields    []C.typed_field
	indices   []int
	omitEmpty uint32
	canEncode bool
}

var structPlans sync.Map // reflect.Type -> *structPlan; a nil plan selects encoding/json.

func structPlanFor(typ reflect.Type) *structPlan {
	if plan, found := structPlans.Load(typ); found {
		return plan.(*structPlan)
	}
	plan, _ := structPlans.LoadOrStore(typ, makeStructPlan(typ))
	return plan.(*structPlan)
}

// Keep method-bearing types on the standard codec. This includes custom
// encoding hooks and types such as json.Number with a special representation.
func hasCodecMethods(typ reflect.Type) bool {
	return reflect.PointerTo(typ).NumMethod() != 0
}

func rustStructKind(typ reflect.Type) C.uint8_t {
	if typ == reflect.TypeFor[json.RawMessage]() {
		return structRaw
	}
	if hasCodecMethods(typ) {
		return 0
	}
	switch typ.Kind() {
	case reflect.String:
		return structString
	case reflect.Bool:
		return structBool
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return structSigned
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return structUnsigned
	case reflect.Float32:
		return structFloat32
	case reflect.Float64:
		return structFloat64
	default:
		return 0
	}
}

func makeStructPlan(typ reflect.Type) *structPlan {
	if typ.Kind() != reflect.Struct || typ.NumField() > maxStructFields || hasCodecMethods(typ) {
		return nil
	}
	plan := &structPlan{canEncode: true}
	for i := 0; i < typ.NumField(); i++ {
		field := typ.Field(i)
		if field.Anonymous {
			return nil
		}
		if !field.IsExported() || field.Tag.Get("json") == "-" {
			continue
		}
		name, options, _ := strings.Cut(field.Tag.Get("json"), ",")
		if name == "" {
			name = field.Name
		}
		if !simpleStructName(name) || options != "" && options != "omitempty" {
			return nil
		}
		for _, other := range plan.fields {
			if strings.EqualFold(name, string(plan.names[other.start:other.end])) {
				return nil
			}
		}
		kind := rustStructKind(field.Type)
		if kind == 0 {
			return nil
		}
		if options == "omitempty" {
			plan.omitEmpty |= 1 << len(plan.fields)
		}
		start := len(plan.names)
		plan.names = append(plan.names, name...)
		plan.fields = append(plan.fields, C.typed_field{
			start: C.size_t(start), end: C.size_t(len(plan.names)), kind: kind,
		})
		plan.indices = append(plan.indices, i)
		plan.canEncode = plan.canEncode && kind <= structUnsigned
	}
	if len(plan.fields) == 0 {
		return nil
	}
	return plan
}

func simpleStructName(name string) bool {
	for _, c := range name {
		switch {
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9', c == '_', c == '-':
		default:
			return false
		}
	}
	return true
}

func unmarshalRustStruct(data []byte, dst any) bool {
	value := reflect.ValueOf(dst)
	if value.Kind() != reflect.Pointer || value.IsNil() || value.Elem().Kind() != reflect.Struct {
		return false
	}
	value = value.Elem()
	plan := structPlanFor(value.Type())
	if plan == nil {
		return false
	}
	var local [maxStructFields]C.typed_value
	values := local[:len(plan.fields)]
	status := C.jsonscan_struct_decode(
		nativeBytes(data), nativeBytes(plan.names), unsafe.SliceData(plan.fields),
		C.size_t(len(values)), unsafe.SliceData(values),
	)
	if checkedRustResult("struct_decode", int(status)) == 0 {
		return false
	}
	// Check everything before changing dst. Errors and observable RawMessage
	// buffer reuse use the standard decoder with the original destination.
	for i, raw := range values {
		if raw.end == 0 {
			continue
		}
		field := value.Field(plan.indices[i])
		switch plan.fields[i].kind {
		case structSigned:
			if field.OverflowInt(int64(raw.bits)) {
				return false
			}
		case structUnsigned:
			if field.OverflowUint(uint64(raw.bits)) {
				return false
			}
		case structRaw:
			if field.Cap() != 0 {
				return false
			}
		}
	}
	for i, raw := range values {
		if raw.end == 0 {
			continue
		}
		field := value.Field(plan.indices[i])
		switch plan.fields[i].kind {
		case structString:
			text, _ := String(data[raw.start:raw.end])
			field.SetString(text)
		case structBool:
			field.SetBool(raw.bits != 0)
		case structSigned:
			field.SetInt(int64(raw.bits))
		case structUnsigned:
			field.SetUint(uint64(raw.bits))
		case structFloat32, structFloat64:
			field.SetFloat(math.Float64frombits(uint64(raw.bits)))
		case structRaw:
			field.SetBytes(bytes.Clone(data[raw.start:raw.end]))
		}
	}
	return true
}

func marshalRustStruct(input any) ([]byte, bool) {
	value := reflect.ValueOf(input)
	if value.Kind() == reflect.Pointer && !value.IsNil() {
		value = value.Elem()
	}
	if value.Kind() != reflect.Struct {
		return nil, false
	}
	plan := structPlanFor(value.Type())
	if plan == nil || !plan.canEncode {
		return nil, false
	}
	var local [maxStructFields]C.typed_value
	values := local[:len(plan.fields)]
	var small [512]byte
	packed := small[:0]
	var omit uint32
	size := 2 + len(plan.names) + 4*len(values)
	for i, kind := range plan.fields {
		field := value.Field(plan.indices[i])
		if bit := uint32(1) << i; plan.omitEmpty&bit != 0 && field.IsZero() {
			omit |= bit
			continue
		}
		switch kind.kind {
		case structString:
			text := field.String()
			if len(text) > 64*1024 {
				return nil, false
			}
			start := len(packed)
			packed = append(packed, text...)
			values[i].start, values[i].end = C.size_t(start), C.size_t(len(packed))
			size += 6*len(text) + 2
		case structBool:
			if field.Bool() {
				values[i].bits = 1
			}
			size += len("false")
		case structSigned:
			values[i].bits = C.uint64_t(field.Int())
			size += 20
		case structUnsigned:
			values[i].bits = C.uint64_t(field.Uint())
			size += 20
		}
	}
	var output [2048]byte
	if size <= len(output) {
		n := rustEncodeStruct(plan, packed, values, omit, output[:])
		return bytes.Clone(output[:n]), true
	}
	out := make([]byte, size)
	n := rustEncodeStruct(plan, packed, values, omit, out)
	return out[:n], true
}

func rustEncodeStruct(plan *structPlan, packed []byte, values []C.typed_value, omit uint32, out []byte) int {
	status := C.jsonscan_struct_encode(
		nativeBytes(plan.names), nativeBytes(packed), unsafe.SliceData(plan.fields),
		unsafe.SliceData(values), C.size_t(len(values)), C.uint32_t(omit),
		(*C.uint8_t)(unsafe.Pointer(unsafe.SliceData(out))), C.size_t(len(out)),
	)
	return checkedRustResult("struct_encode", int(status))
}
