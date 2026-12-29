package reqbody

import (
	"bytes"
	"encoding/json"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

const chatBody = `{"model":"alias","stream":false,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"text","text":"ok"}]}]}`

// assertFresh checks that b answers like a body scanned from the same bytes.
func assertFresh(t testing.TB, b *Body, texts ...string) {
	t.Helper()
	fresh := New(bytes.Clone(b.Bytes()))
	require.Equal(t, fresh.Top() == nil, b.Top() == nil)
	for _, text := range texts {
		assert.Equal(t, fresh.Contains(text), b.Contains(text), text)
	}
	if fresh.Top() == nil {
		return
	}
	assert.Equal(t, fresh.Top().FitsFloat64(), b.Top().FitsFloat64())
	assert.Equal(t, fresh.Top().HasDuplicates(), b.Top().HasDuplicates())
	for _, name := range []string{"model", "stream", "messages", "temperature"} {
		want, wantOK := fresh.Top().Raw(name)
		got, gotOK := b.Top().Raw(name)
		assert.Equal(t, wantOK, gotOK, name)
		assert.Equal(t, string(want), string(got), name)
	}
}

func TestBodyIsScannedOnce(t *testing.T) {
	b := New([]byte(chatBody))
	assert.Same(t, b.Top(), b.Top())

	items, ok := b.Items("messages")
	require.True(t, ok)
	require.Len(t, items, 2)
	assert.Equal(t, `"assistant"`, string(items[1].Role()))
	again, _ := b.Items("messages")
	assert.Same(t, &items[0], &again[0])

	_, ok = b.Items("model")
	assert.False(t, ok, "not an array")
	_, ok = b.Items("absent")
	assert.False(t, ok)
}

func TestBodyEditKeepsTheOriginal(t *testing.T) {
	b := New([]byte(chatBody))
	b.Contains(`"cache_control"`)
	next := b.Edit(jsonscan.Edit{Name: "stream", Raw: []byte("true")})
	assert.Equal(t, chatBody, string(b.Bytes()))
	assert.JSONEq(t, `true`, rawOf(next, "stream"))
	assertFresh(t, next, `"cache_control"`)

	assert.Same(t, b, b.Encode(b.Object()), "nothing was changed")
}

func TestBodyEncode(t *testing.T) {
	b := New([]byte(chatBody))
	obj := b.Object()
	obj.Fields["temperature"] = []byte("0.5")
	next := b.Encode(obj)
	assert.Equal(t, "0.5", rawOf(next, "temperature"))
	assertFresh(t, next)
}

func TestBodySet(t *testing.T) {
	b := New([]byte(`{ "model" : "alias" , "n":1, "x":2}`))
	next := b.Set("model", []byte(`"a-longer-name"`))
	assert.Equal(t, `{ "model" : "a-longer-name" , "n":1, "x":2}`, string(next.Bytes()))
	assertFresh(t, next)
	assert.Equal(t, "2", rawOf(next, "x"), "members after the edit are found")

	wide := New([]byte(`{"n":1e999,"x":2}`))
	assertFresh(t, wide.Set("n", []byte("1")))
	assertFresh(t, wide.Set("x", []byte("1")))

	next = b.Set("added", []byte("1"))
	assert.Equal(t, "1", rawOf(next, "added"))
	assertFresh(t, next)
}

func TestBodyWithout(t *testing.T) {
	b := New([]byte(chatBody))
	assert.Same(t, b, b.Without("absent", "tools"))
	next := b.Without("stream", "absent", "model")
	assert.JSONEq(t, `{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"text","text":"ok"}]}]}`, string(next.Bytes()))
	assertFresh(t, next)
}

func TestBodyEditItems(t *testing.T) {
	b := New([]byte(`{"model":"m","input":[ {"type":"a","n":1} , {"type":"b"}, {"type":"a"} ],"x":1}`))
	keep := func(item jsonscan.Item) []byte { return item.Raw }
	assert.Same(t, b, b.EditItems("input", keep))
	assert.Same(t, b, b.EditItems("absent", keep))
	assert.Same(t, b, b.EditItems("model", keep))

	next := b.EditItems("input", func(item jsonscan.Item) []byte {
		if string(item.Type()) == `"b"` {
			return nil
		}
		return item.Raw
	})
	assert.JSONEq(t, `{"model":"m","input":[{"type":"a","n":1},{"type":"a"}],"x":1}`, string(next.Bytes()))
	assertFresh(t, next)

	next = b.EditItems("input", func(item jsonscan.Item) []byte { return []byte(`{"type":"c"}`) })
	items, ok := next.Items("input")
	require.True(t, ok)
	assert.Len(t, items, 3)
	assert.Equal(t, `"c"`, string(items[2].Type()))

	next = b.EditItems("input", func(jsonscan.Item) []byte { return nil })
	assert.Equal(t, "[]", rawOf(next, "input"))
	assertFresh(t, next)
}

func TestBodySetItems(t *testing.T) {
	b := New([]byte(`{"input":"text","x":1}`))
	next := b.SetItems("input", [][]byte{[]byte(`1`), []byte(`{"a":2}`)})
	assert.JSONEq(t, `{"input":[1,{"a":2}],"x":1}`, string(next.Bytes()))
	assertFresh(t, next)
	assert.Equal(t, `[1]`, rawOf(b.SetItems("messages", [][]byte{[]byte(`1`)}), "messages"))
}

// What Parse promises: the same JSON, spelled so that a text search and a
// lookup by name need no second thought; a body already so is not copied.
func TestParse(t *testing.T) {
	plain := []byte(`{"model":"m","messages":[{"content":"caf\u00e9 \n \u001b[0m \"q\""}]}`)
	assert.Same(t, &plain[0], &Parse(plain).Bytes()[0])

	for _, tc := range []struct{ name, raw, want string }{
		{"escaped words", `{"\u006dodel":"\u0061b","messages":[{"r\u006fle":"us\u0065r"}]}`, `{"model":"ab","messages":[{"role":"user"}]}`},
		{"escaped quote stays", `{"a":"\u0022\u005c\u003c"}`, `{"a":"\u0022\u005c\u003c"}`},
		{"an escaped backslash is not an escape", `{"a":"\\u0061"}`, `{"a":"\\u0061"}`},
		{"invalid UTF-8", "{\"a\":\"x\xffy\"}", "{\"a\":\"x\ufffdy\"}"},
		{"the last of a repeated name", `{"a":1,"b":2,"a":3}`, `{"b":2,"a":3}`},
		{"names equal once unescaped", `{"a":1,"\u0061":2}`, `{"a":2}`},
		{"numbers as sent", `{"n":1e999,"i":12345678901234567890}`, `{"n":1e999,"i":12345678901234567890}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := Parse([]byte(tc.raw))
			require.NotNil(t, b.Top())
			assertFresh(t, b)
			members := func(raw string) map[string]string {
				out := map[string]string{}
				var fields map[string]json.RawMessage
				require.NoError(t, json.Unmarshal([]byte(raw), &fields))
				for name, value := range fields {
					out[name] = string(value)
				}
				return out
			}
			assert.Equal(t, members(tc.want), members(string(b.Bytes())))
			assert.Len(t, b.Bytes(), len(tc.want))
		})
	}
	for _, raw := range []string{"", "null", "[1]", `{"a":1} x`, `{"a":`, "--boundary"} {
		b := Parse([]byte(raw))
		assert.Nil(t, b.Top(), raw)
		assert.Equal(t, raw, string(b.Bytes()))
	}
}

func TestBodyKeepOutlivesRelease(t *testing.T) {
	b := New([]byte(chatBody))
	b.Items("messages")
	kept := b.Keep()
	b.Release()
	assert.Empty(t, b.Bytes())
	assert.Equal(t, chatBody, string(kept.Bytes()))
	items, _ := kept.Items("messages")
	assert.Len(t, items, 2)
	assert.Nil(t, (*Body)(nil).Keep())
}

// An answer is passed to the edited body only when the edit cannot change it.
func TestBodyPassesOnAnswers(t *testing.T) {
	texts := []string{`"cache_control"`, "image", `"stream":true`, `"x":1,`}
	for _, edit := range []jsonscan.Edit{
		{Name: "stream", Raw: []byte("true")},
		{Name: "stream"},
		{Name: "x", Raw: []byte("1")},
		{Name: "cache_control", Raw: []byte("{}")},
		{Name: "temperature", Raw: []byte(`"image"`)},
		{Name: "temperature", Raw: []byte("\"\xff\"")},
	} {
		b := New([]byte(chatBody))
		for _, text := range texts {
			b.Contains(text)
		}
		assertFresh(t, b.Edit(edit), texts...)
	}
}

func TestBodyWith(t *testing.T) {
	b := New([]byte(chatBody))
	assert.Same(t, b, b.With(b.Bytes()))
	assert.NotSame(t, b, b.With(bytes.Clone(b.Bytes())))
	assert.Equal(t, "x", string(b.With([]byte("x")).Bytes()))
}

func TestBodyNotAnObject(t *testing.T) {
	for _, raw := range []string{"", "[]", `{"a":`, "--boundary\r\n"} {
		b := New([]byte(raw))
		assert.Nil(t, b.Top(), raw)
		assert.Same(t, b, b.Edit(jsonscan.Edit{Name: "a", Raw: []byte("1")}))
		assert.Same(t, b, b.Set("a", []byte("1")))
		assert.Same(t, b, b.SetItems("a", nil))
		assert.Same(t, b, b.Without("a"))
		_, ok := b.Items("a")
		assert.False(t, ok)
	}
}

func TestBodyRelease(t *testing.T) {
	b := New([]byte(chatBody))
	b.Top()
	holder := b
	b.Release()
	assert.Empty(t, holder.Bytes())
	assert.Nil(t, holder.Top())
	assert.False(t, holder.Contains("model"))

	var none *Body
	none.Release()
	assert.Nil(t, none.Bytes())
	assert.Nil(t, none.Top())
	assert.False(t, none.Contains("a"))
	assert.Nil(t, none.Raw("a"))
}

func rawOf(b *Body, name string) string {
	raw, _ := b.Top().Raw(name)
	return string(raw)
}

// An edited body answers like the same bytes scanned anew.
func FuzzBodyEdit(f *testing.F) {
	f.Add([]byte(chatBody), "model", []byte(`"real"`))
	f.Add([]byte(`{"\u006dodel":"a","n":1e999}`), "n", []byte(`1`))
	f.Add([]byte(`{"a":1,"a":2}`), "a", []byte(`"\u0061"`))
	f.Add([]byte(chatBody), "model", []byte(" true\n"))
	f.Fuzz(func(t *testing.T, raw []byte, name string, value []byte) {
		if top, ok := jsonscan.ScanTop([]byte(`{"v":` + string(value) + `}`)); !ok || !json.Valid(value) || !top.FitsFloat64() || !utf8.ValidString(name) {
			t.Skip()
		}
		b := Parse(raw)
		texts := []string{"model", `"a"`, "\\u00", `"n":1`}
		for _, text := range texts {
			b.Contains(text)
		}
		before := bytes.Clone(raw)
		assertFresh(t, b.Edit(jsonscan.Edit{Name: name, Raw: value}), texts...)
		if len(value) > 0 {
			assertFresh(t, b.Set(name, value), texts...)
		}
		assert.Equal(t, before, raw)
	})
}

// Parse changes the spelling of a body, never what it says.
func FuzzParse(f *testing.F) {
	for _, raw := range []string{chatBody, `{"\u006dodel":"\u0061","n":1e9,"a":"\ud83d\ude00\u0022"}`, `{"a":1,"a":{"b":1,"b":2}}`, "{\"\xff\":\"\xfe\"}", `{"a":"\\u0061"}`} {
		f.Add([]byte(raw))
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		before := bytes.Clone(raw)
		b := Parse(raw)
		assert.Equal(t, before, raw)
		var want, got map[string]any
		wantErr, gotErr := json.Unmarshal(raw, &want), json.Unmarshal(b.Bytes(), &got)
		require.Equal(t, wantErr == nil, gotErr == nil)
		assert.Equal(t, want, got)
		if b.Top() == nil {
			return
		}
		assertFresh(t, b)
		assert.True(t, utf8.Valid(b.Bytes()))
		assert.False(t, b.Top().HasDuplicates())
		assert.False(t, b.Top().HasEscapedNames())
		assert.Equal(t, b.Bytes(), Parse(b.Bytes()).Bytes(), "a second pass has nothing to do")
	})
}
