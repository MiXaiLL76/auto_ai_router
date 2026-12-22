package jsonscan

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestSpliceArrayReplacesOneValue(t *testing.T) {
	body := []byte(`{"a":1, "list":[ 1 , 2 ], "z":"\u003c"}`)
	top, _ := ScanTop(body)
	raw, offset, _ := top.RawSpan("list")

	got := SpliceArray(body, offset, len(raw), [][]byte{[]byte("1"), []byte(`{"x":2}`)})

	assert.Equal(t, `{"a":1, "list":[1,{"x":2}], "z":"\u003c"}`, string(got))
	assert.Equal(t, 1.0, testing.AllocsPerRun(10, func() {
		SpliceArray(body, offset, len(raw), [][]byte{[]byte("1")})
	}))
}

func TestStringDecodesOnlyStrings(t *testing.T) {
	for raw, want := range map[string]string{`"user"`: "user", `"\u0075ser"`: "user", `"a\"b"`: `a"b`, `""`: ""} {
		got, ok := String([]byte(raw))
		if !ok || got != want {
			t.Fatalf("String(%s) = %q, %v", raw, got, ok)
		}
	}
	for _, raw := range []string{``, `null`, `1`, `{"a":1}`, `"`, `"\u00zz"`} {
		if _, ok := String([]byte(raw)); ok {
			t.Fatalf("String(%s) must not decode", raw)
		}
	}
}
