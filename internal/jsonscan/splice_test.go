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
