//go:build cgo && !jsonscan_go

package jsonscan

/*
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rust.h"
#cgo noescape jsonscan_escaped_ascii
#cgo nocallback jsonscan_escaped_ascii
ptrdiff_t jsonscan_escaped_ascii(jsonscan_bytes);
#cgo noescape jsonscan_decode_string
#cgo nocallback jsonscan_decode_string
ptrdiff_t jsonscan_decode_string(jsonscan_bytes, uint8_t *, size_t);
*/
import "C"

import (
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
