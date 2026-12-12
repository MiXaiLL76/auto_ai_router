package reqbody

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
)

func mustFrom(t testing.TB, s string) *Body {
	t.Helper()
	b := FromBytes([]byte(s), nil)
	if !b.Valid() {
		t.Fatalf("FromBytes(%q) is not valid", s)
	}
	return b
}

// decodeV1 decodes data as encoding/json reads it into a map, with numbers kept as text.
func decodeV1(data []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var m map[string]any
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("trailing data")
	}
	return m, nil
}

// names returns the top-level member names of b in output order.
func names(b *Body) []string {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	if b.freedLocked() != nil || !b.buf.valid {
		return nil
	}
	var out []string
	for i := range b.buf.members {
		if k, ok := b.replEdit(i); !ok || !b.edits[k].deletes() {
			out = append(out, memberName(b.buf.data, &b.buf.members[i]))
		}
	}
	for _, e := range b.edits[b.nrepl:] {
		out = append(out, e.name)
	}
	return out
}

// bufCap returns the capacity of the buffer this view reads.
func bufCap(b *Body) int64 {
	b.g.mu.Lock()
	defer b.g.mu.Unlock()
	return int64(cap(b.buf.data))
}

// checkOutput verifies that Bytes, Len and Reader agree and that the output holds the view's members.
func checkOutput(t *testing.T, b *Body) []byte {
	t.Helper()
	out := b.Bytes()
	if got := b.Len(); got != int64(len(out)) {
		t.Fatalf("Len = %d, len(Bytes) = %d", got, len(out))
	}
	got, err := io.ReadAll(mustReader(t, b))
	if err != nil || !bytes.Equal(got, out) {
		t.Fatalf("Reader = %q, %v; Bytes = %q", got, err, out)
	}
	var w bytes.Buffer
	n, err := mustReader(t, b).(io.WriterTo).WriteTo(&w)
	if err != nil || n != int64(len(out)) || !bytes.Equal(w.Bytes(), out) {
		t.Fatalf("WriteTo = %q, %d, %v; Bytes = %q", w.Bytes(), n, err, out)
	}
	if err := iotest.TestReader(mustReader(t, b), out); err != nil {
		t.Fatalf("TestReader: %v", err)
	}
	if !jsontext.Value(out).IsValid() {
		t.Fatalf("output is not valid JSON: %q", out)
	}
	ms, _, err := scanObject(out, nil)
	_, dup := indexNames(out, ms)
	if err != nil || dup {
		t.Fatalf("output does not index: %v, dup %v; output %q", err, dup, out)
	}
	var outNames []string
	for _, m := range ms {
		name := memberName(out, &m)
		outNames = append(outNames, name)
		v, _ := b.Field(name)
		if !bytes.Equal(v, out[m.valStart:m.valEnd]) {
			t.Fatalf("output field %q = %q, body field = %q", name, out[m.valStart:m.valEnd], v)
		}
	}
	if !slices.Equal(outNames, names(b)) {
		t.Fatalf("output names %q, body names %q", outNames, names(b))
	}
	return out
}

func mustReader(t testing.TB, b *Body) io.ReadCloser {
	t.Helper()
	r, err := b.Reader()
	if err != nil {
		t.Fatalf("Reader: %v", err)
	}
	return r
}

func readAllOrFail(t testing.TB, r io.Reader) []byte {
	t.Helper()
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	return out
}

func noErr(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

type kv struct{ name, raw string }

var indexCases = []struct {
	name    string
	in      string
	members []kv
}{
	{"compact", `{"model":"gpt","stream":true,"n":1}`, []kv{{"model", `"gpt"`}, {"stream", `true`}, {"n", `1`}}},
	{"empty", `{}`, nil},
	{"empty with whitespace", " \n{ \t}\r\n ", nil},
	{"whitespace everywhere", " \t\n{ \"a\" :\t1 ,\n \"b\" : [ 1 , 2 ] , \"c\":{ \"d\" : null } }\r\n",
		[]kv{{"a", `1`}, {"b", `[ 1 , 2 ]`}, {"c", `{ "d" : null }`}}},
	{"pretty", "{\n  \"model\": \"m\",\n  \"messages\": [\n    {\n      \"role\": \"user\"\n    }\n  ]\n}\n",
		[]kv{{"model", `"m"`}, {"messages", "[\n    {\n      \"role\": \"user\"\n    }\n  ]"}}},
	{"nested", `{"messages":[{"role":"user","content":[{"type":"text","text":"}{][,:"}]}],"tools":{"a":{"b":{"c":[[],{}]}}},"x":0}`,
		[]kv{{"messages", `[{"role":"user","content":[{"type":"text","text":"}{][,:"}]}]`}, {"tools", `{"a":{"b":{"c":[[],{}]}}}`}, {"x", `0`}}},
	{"unicode", `{"имя":"значение","emoji":"😀","cjk":"漢字","mixed":"éé"}`,
		[]kv{{"имя", `"значение"`}, {"emoji", `"😀"`}, {"cjk", `"漢字"`}, {"mixed", `"éé"`}}},
	{"escapes in values", `{"a":"x\"y\\z\né😀\/","b":"\u0000\b\f\r\t","c":"\"}","d":"<é "}`,
		[]kv{{"a", `"x\"y\\z\né😀\/"`}, {"b", `"\u0000\b\f\r\t"`}, {"c", `"\"}"`}, {"d", `"<é "`}}},
	{"all kinds", `{"s":"","n":-1.5e+10,"i":0,"big":123456789012345678901234567890,"huge":1e999,"t":true,"f":false,"z":null,"o":{},"a":[]}`,
		[]kv{{"s", `""`}, {"n", `-1.5e+10`}, {"i", `0`}, {"big", `123456789012345678901234567890`}, {"huge", `1e999`}, {"t", `true`}, {"f", `false`}, {"z", `null`}, {"o", `{}`}, {"a", `[]`}}},
	{"names that look like values", `{"a":"b","b":"a","true":"null"}`, []kv{{"a", `"b"`}, {"b", `"a"`}, {"true", `"null"`}}},
	{"empty name", `{"":4}`, []kv{{"", `4`}}},
}

func manyMembers(n int) (string, []kv) {
	var sb strings.Builder
	var members []kv
	sb.WriteByte('{')
	for i := range n {
		if i > 0 {
			sb.WriteByte(',')
		}
		name, raw := fmt.Sprintf("k%03d", i), fmt.Sprintf(`[%d,"v%d"]`, i, i)
		fmt.Fprintf(&sb, "%q:%s", name, raw)
		members = append(members, kv{name, raw})
	}
	sb.WriteByte('}')
	return sb.String(), members
}

func TestIndex(t *testing.T) {
	cases := indexCases
	in, members := manyMembers(lookupThreshold * 3)
	cases = append(cases, struct {
		name    string
		in      string
		members []kv
	}{"many members", in, members})
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			buf := []byte(tc.in)
			b := FromBytes(buf, nil)
			if !b.Valid() || b.Anomaly() != 0 || b.Edited() {
				t.Fatalf("Valid = %v, Anomaly = %b, Edited = %v", b.Valid(), b.Anomaly(), b.Edited())
			}
			var want []string
			for _, m := range tc.members {
				want = append(want, m.name)
				v, ok := b.Field(m.name)
				if !ok || string(v) != m.raw {
					t.Errorf("Field(%q) = %q, %v; want %q", m.name, v, ok, m.raw)
				}
				if !b.Has(m.name) {
					t.Errorf("Has(%q) = false", m.name)
				}
			}
			if got := names(b); !slices.Equal(got, want) {
				t.Errorf("names = %q, want %q", got, want)
			}
			if _, ok := b.Field("missing"); ok || b.Has("missing") {
				t.Errorf("missing member found")
			}
			out := b.Bytes()
			if !bytes.Equal(out, buf) || &out[0] != &buf[0] {
				t.Errorf("Bytes is not the input buffer")
			}
			if b.Len() != int64(len(buf)) {
				t.Errorf("Len = %d, want %d", b.Len(), len(buf))
			}
			checkOutput(t, b)
			ref, err := decodeV1(buf)
			if err != nil {
				t.Fatalf("encoding/json: %v", err)
			}
			if len(ref) != len(tc.members) {
				t.Errorf("encoding/json sees %d members, want %d", len(ref), len(tc.members))
			}
		})
	}
}

func TestIndexFieldIsAView(t *testing.T) {
	buf := []byte(`{"a":"xyz","b":1}`)
	b := FromBytes(buf, nil)
	v, _ := b.Field("a")
	if &v[0] != &buf[5] {
		t.Fatalf("Field copied the value")
	}
	if cap(v) != len(v) {
		t.Fatalf("Field view has spare capacity %d", cap(v))
	}
}

func TestInvalid(t *testing.T) {
	for _, in := range []string{
		"", " ", "{", "}", `{"a"`, `{"a":`, `{"a":}`, `{"a":1,}`, `{,}`, `{"a":1} x`, `{"a":1}{}`,
		`{"a":1} {"b":2}`, `{a:1}`, `{"a":1 "b":2}`, `{"a":1,"b"}`, `{1:2}`, `{"a":01}`, `{"a":"\x"}`,
		`{"a":"\u12"}`, "{\"a\":\"line\nbreak\"}", `{"a":[1,2}`, `{"a":NaN}`, `{"a":'s'}`, `{"a":1}}`,
		"{\"a\":\"\xff\"", "\xff{}", `{"a":tru}`,
		"[]", "[1]", "1", `"s"`, "null", "true", " [ {} ] ",
		"--x\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n--x--\r\n",
	} {
		buf := []byte(in)
		b := FromBytes(buf, nil)
		if b.Valid() {
			t.Errorf("FromBytes(%q) is valid", in)
			continue
		}
		if out := b.Bytes(); !bytes.Equal(out, buf) || b.Edited() || b.Anomaly() != 0 {
			t.Errorf("FromBytes(%q): Bytes = %q, Edited = %v, Anomaly = %b", in, out, b.Edited(), b.Anomaly())
		}
		if b.Has("a") || b.Subset("a") != nil || b.Set("a", jsontext.Value("1")) != ErrInvalidValue {
			t.Errorf("FromBytes(%q): invalid body answers field access", in)
		}
		b.Delete("a")
		if b.Edited() {
			t.Errorf("FromBytes(%q): Delete edited an invalid body", in)
		}
		r, err := Read(strings.NewReader(in), int64(len(in)), 1<<20, nil)
		if err != nil || r.Valid() || !bytes.Equal(r.Bytes(), buf) {
			t.Errorf("Read(%q) = %v, valid %v", in, err, r != nil && r.Valid())
		}
	}
}

type op struct {
	desc string
	do   func(*Body) error
}

func set(name, raw string) op {
	return op{"Set " + name, func(b *Body) error { return b.Set(name, jsontext.Value(raw)) }}
}

func setString(name, s string) op {
	return op{"SetString " + name, func(b *Body) error { return b.SetString(name, s) }}
}

func setBool(name string, v bool) op {
	return set(name, strconv.FormatBool(v))
}

func setInt(name string, v int64) op {
	return set(name, strconv.FormatInt(v, 10))
}

func del(name string) op {
	return op{"Delete " + name, func(b *Body) error { b.Delete(name); return nil }}
}

func TestEdits(t *testing.T) {
	const base = `{"model":"a", "stream":false,"messages":[1,2],"user":"u"}`
	cases := []struct {
		name string
		in   string
		ops  []op
		want string
	}{
		{"replace first", base, []op{set("model", `"b"`)}, `{"model":"b","stream":false,"messages":[1,2],"user":"u"}`},
		{"replace middle", base, []op{setBool("stream", true)}, `{"model":"a", "stream":true,"messages":[1,2],"user":"u"}`},
		{"replace last", base, []op{setString("user", "v")}, `{"model":"a", "stream":false,"messages":[1,2],"user":"v"}`},
		{"replace twice", base, []op{set("model", `"b"`), set("model", `"c"`)}, `{"model":"c","stream":false,"messages":[1,2],"user":"u"}`},
		{"replace with other kind", base, []op{set("messages", `{"x":[null]}`)}, `{"model":"a", "stream":false,"messages":{"x":[null]},"user":"u"}`},
		{"delete first", base, []op{del("model")}, `{"stream":false,"messages":[1,2],"user":"u"}`},
		{"delete middle", base, []op{del("stream")}, `{"model":"a","messages":[1,2],"user":"u"}`},
		{"delete last", base, []op{del("user")}, `{"model":"a", "stream":false,"messages":[1,2]}`},
		{"delete all", base, []op{del("model"), del("stream"), del("messages"), del("user")}, `{}`},
		{"delete missing", base, []op{del("nope")}, base},
		{"delete twice", base, []op{del("user"), del("user")}, `{"model":"a", "stream":false,"messages":[1,2]}`},
		{"delete edited", base, []op{set("stream", `true`), del("stream")}, `{"model":"a","messages":[1,2],"user":"u"}`},
		{"add", base, []op{setBool("x", true)}, `{"model":"a", "stream":false,"messages":[1,2],"user":"u","x":true}`},
		{"add in set order", base, []op{setInt("z", 1), setInt("y", 2), setInt("z", 3)}, `{"model":"a", "stream":false,"messages":[1,2],"user":"u","z":3,"y":2}`},
		{"delete then set goes last", base, []op{del("model"), set("model", `"b"`)}, `{"stream":false,"messages":[1,2],"user":"u","model":"b"}`},
		{"delete added", base, []op{setInt("x", 1), setInt("y", 2), del("x")}, `{"model":"a", "stream":false,"messages":[1,2],"user":"u","y":2}`},
		{"add then delete restores input", base, []op{setInt("x", 1), del("x")}, base},
		{"add to empty", `{}`, []op{setString("model", "m"), setBool("stream", true)}, `{"model":"m","stream":true}`},
		{"add to empty with whitespace", " { } ", []op{setInt("n", -7)}, `{"n":-7}`},
		{"delete all then add", `{"a":1}`, []op{del("a"), setInt("b", 2)}, `{"b":2}`},
		{"multiple", base, []op{set("model", `"b"`), del("stream"), setInt("max_tokens", 100), set("user", `null`), setBool("stream", true)},
			`{"model":"b","messages":[1,2],"user":null,"max_tokens":100,"stream":true}`},
		{"pretty input keeps member formatting", "{\n  \"a\": 1,\n  \"b\": [\n    2\n  ],\n  \"c\": 3\n}\n", []op{set("c", `4`)},
			"{\"a\": 1,\n  \"b\": [\n    2\n  ],\n  \"c\": 4}"},
		{"raw value is trimmed", `{"a":1}`, []op{set("a", " \n\t[1, 2]\r\n ")}, `{"a":[1, 2]}`},
		{"string escaping", `{}`, []op{setString("s", "he said \"hi\" \\ é 😀 \n\x01 <>&")}, `{"s":"he said \"hi\" \\ é 😀 \n\u0001 <>&"}`},
		{"name escaping", `{}`, []op{setInt("a\"b", 1), setInt("é", 2)}, `{"a\"b":1,"é":2}`},
		{"int limits", `{}`, []op{setInt("min", -9223372036854775808), setInt("max", 9223372036854775807)}, `{"min":-9223372036854775808,"max":9223372036854775807}`},
		{"large value", `{"a":1,"b":2}`, []op{set("a", `"`+strings.Repeat("x", largeValue)+`"`)}, `{"a":"` + strings.Repeat("x", largeValue) + `","b":2}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			buf := []byte(tc.in)
			orig := bytes.Clone(buf)
			b := FromBytes(buf, nil)
			for _, o := range tc.ops {
				if err := o.do(b); err != nil {
					t.Fatalf("%s: %v", o.desc, err)
				}
			}
			out := checkOutput(t, b)
			if string(out) != tc.want {
				t.Fatalf("output\n got %s\nwant %s", out, tc.want)
			}
			if want := tc.want != tc.in; b.Edited() != want {
				t.Errorf("Edited = %v, want %v", b.Edited(), want)
			}
			if !b.Edited() && &out[0] != &buf[0] {
				t.Errorf("unedited Bytes is a copy")
			}
			if !bytes.Equal(buf, orig) {
				t.Fatalf("input buffer modified: %q", buf)
			}
			want := mustFrom(t, tc.want)
			if !slices.Equal(names(b), names(want)) {
				t.Errorf("names = %q, want %q", names(b), names(want))
			}
			for _, name := range names(want) {
				got, ok := b.Field(name)
				exp, _ := want.Field(name)
				if !ok || !bytes.Equal(got, exp) {
					t.Errorf("Field(%q) = %q, %v; want %q", name, got, ok, exp)
				}
			}
		})
	}
}

func TestSetRejects(t *testing.T) {
	const in = `{"a":1}`
	b := mustFrom(t, in)
	for _, raw := range []string{"", " ", "{", "1 2", `"x`, "\"\xff\"", `{"k":1,"k":2}`, `"\ud800"`, "nul", "[1,]", "01"} {
		if err := b.Set("a", jsontext.Value(raw)); !errors.Is(err, ErrInvalidValue) {
			t.Errorf("Set(%q) = %v, want ErrInvalidValue", raw, err)
		}
		if err := b.Set("new", jsontext.Value(raw)); !errors.Is(err, ErrInvalidValue) {
			t.Errorf("Set(new, %q) = %v, want ErrInvalidValue", raw, err)
		}
	}
	if err := b.SetString("a", "\xff"); !errors.Is(err, ErrInvalidValue) {
		t.Errorf("SetString invalid UTF-8 = %v", err)
	}
	if err := b.Set("\xff", jsontext.Value("1")); !errors.Is(err, ErrInvalidValue) {
		t.Errorf("Set with invalid name = %v", err)
	}
	if b.Edited() || string(b.Bytes()) != in {
		t.Fatalf("rejected edits changed the body: %q", b.Bytes())
	}
}

func TestSetCopiesRaw(t *testing.T) {
	b := mustFrom(t, `{"a":1}`)
	raw := []byte(`"xyz"`)
	noErr(t, b.Set("a", raw))
	raw[1] = 'Q'
	if got := string(b.Bytes()); got != `{"a":"xyz"}` {
		t.Fatalf("Set kept the caller's slice: %s", got)
	}
}

func TestBytesFlatten(t *testing.T) {
	b := mustFrom(t, `{"a":1,"b":2}`)
	noErr(t, b.Set("a", jsontext.Value("5")))
	before := Flattens()
	first := b.Bytes()
	second := b.Bytes()
	if &first[0] != &second[0] || Flattens() != before+1 {
		t.Fatalf("Bytes flattened again without edits: Flattens +%d", Flattens()-before)
	}
	noErr(t, b.Set("b", jsontext.Value("6")))
	third := b.Bytes()
	if string(first) != `{"a":5,"b":2}` || string(third) != `{"a":5,"b":6}` || Flattens() != before+2 {
		t.Fatalf("Bytes = %s then %s, Flattens +%d", first, third, Flattens()-before)
	}
	if b.Delete("a"); string(b.Bytes()) != `{"b":6}` {
		t.Fatalf("Bytes after Delete = %s", b.Bytes())
	}
	if got := string(readAllOrFail(t, mustReader(t, b))); got != `{"b":6}` {
		t.Fatalf("Reader after flatten disagrees: %s", got)
	}
	u := mustFrom(t, `{"a":1}`)
	n := Flattens()
	u.Bytes()
	if Flattens() != n {
		t.Fatalf("unedited Bytes counted as a flatten")
	}
}

func TestString(t *testing.T) {
	b := mustFrom(t, `{"s":"aé\n","n":1,"z":null,"e":""}`)
	for _, tc := range []struct {
		name string
		want string
		ok   bool
	}{{"s", "aé\n", true}, {"n", "", false}, {"z", "", false}, {"e", "", true}, {"missing", "", false}} {
		if got, ok := b.String(tc.name); got != tc.want || ok != tc.ok {
			t.Errorf("String(%q) = %q, %v; want %q, %v", tc.name, got, ok, tc.want, tc.ok)
		}
	}
	if !b.Has("z") {
		t.Errorf("Has(null member) = false")
	}
}

func TestContains(t *testing.T) {
	b := mustFrom(t, `{"model":"gpt-4o","stream":false,"messages":[{"role":"user","content":"hi"}],"tools":[]}`)
	noErr(t, b.SetString("model", "claude"))
	b.Delete("tools")
	noErr(t, b.Set("stream_options", jsontext.Value(`{"include_usage":true}`)))
	out := b.Bytes()
	for i := range out {
		for j := i + 1; j <= len(out) && j-i <= 64; j++ {
			if !b.Contains(string(out[i:j])) {
				t.Fatalf("Contains(%q) = false in %s", out[i:j], out)
			}
		}
	}
	for _, needle := range []string{`"tools"`, `gpt-4o`, `"stream":true`, `}}x`} {
		if b.Contains(needle) {
			t.Errorf("Contains(%q) = true in %s", needle, out)
		}
	}
	if !b.FieldContains("messages", `"user"`) || b.FieldContains("messages", "claude") || b.FieldContains("tools", "[") {
		t.Errorf("FieldContains disagrees with the fields")
	}
	if !mustFrom(t, `{"a":"\"web_search\""}`).Contains(`"web_search\"`) {
		t.Errorf("Contains on an unedited body")
	}
}

func TestSubset(t *testing.T) {
	b := mustFrom(t, `{"model":"m", "tools" : [ 1 ],"stream":true,"user":"u"}`)
	if got := string(b.Subset("user", "tools", "absent", "model")); got != `{"model":"m","tools":[ 1 ],"user":"u"}` {
		t.Fatalf("Subset = %s", got)
	}
	noErr(t, b.SetString("model", "n"))
	b.Delete("tools")
	noErr(t, b.Set("added", jsontext.Value("1")))
	if got := string(b.Subset("added", "tools", "model", "stream")); got != `{"model":"n","stream":true,"added":1}` {
		t.Fatalf("Subset after edits = %s", got)
	}
	if got := string(b.Subset()); got != `{}` {
		t.Fatalf("empty Subset = %s", got)
	}
}

func TestApply(t *testing.T) {
	const in = `{"model":"m","tools":[],"tool_choice":"auto","stream":true}`
	setTo := func(out string) func([]byte) ([]byte, error) {
		return func([]byte) ([]byte, error) { return []byte(out), nil }
	}
	cases := []struct {
		name   string
		names  []string
		fn     func([]byte) ([]byte, error)
		want   string
		err    error
		strict bool
	}{
		{"same slice", []string{"tools"}, func(s []byte) ([]byte, error) { return s, nil }, in, nil, false},
		{"equal bytes", []string{"tools", "stream"}, setTo(`{"tools":[],"stream":true}`), in, nil, false},
		{"reordered output", []string{"tools", "tool_choice"}, setTo(`{"tool_choice":"none","tools":[]}`),
			`{"model":"m","tools":[],"tool_choice":"none","stream":true}`, nil, false},
		{"deleted names", []string{"tools", "tool_choice", "parallel_tool_calls"}, setTo(`{}`), `{"model":"m","stream":true}`, nil, false},
		{"added declared name", []string{"stream", "stream_options"}, setTo(`{"stream":true,"stream_options":{"include_usage":true}}`),
			`{"model":"m","tools":[],"tool_choice":"auto","stream":true,"stream_options":{"include_usage":true}}`, nil, false},
		{"undeclared existing name", []string{"tools"}, setTo(`{"tools":[],"model":"x"}`), in, ErrUndeclared, true},
		{"undeclared new name", []string{"tools"}, setTo(`{"tools":[1],"extra":1}`),
			`{"model":"m","tools":[1],"tool_choice":"auto","stream":true,"extra":1}`, nil, true},
		{"rule error", []string{"tools"}, func([]byte) ([]byte, error) { return nil, io.ErrUnexpectedEOF }, in, io.ErrUnexpectedEOF, false},
		{"invalid output", []string{"tools"}, setTo(`{"tools":`), in, ErrInvalidValue, false},
		{"duplicate output", []string{"tools"}, setTo(`{"tools":1,"tools":2}`), in, ErrInvalidValue, false},
		{"whole body", nil, setTo(`{"a":1}`), `{"a":1}`, nil, false},
		{"whole body same", nil, func(s []byte) ([]byte, error) { return s, nil }, in, nil, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := mustFrom(t, in)
			var seen []byte
			fn := func(s []byte) ([]byte, error) {
				seen = bytes.Clone(s)
				return tc.fn(s)
			}
			if strictApply && tc.strict {
				defer func() {
					if recover() == nil {
						t.Fatalf("Apply did not panic under reqbody_strict")
					}
				}()
			}
			err := b.Apply(tc.names, fn)
			if !errors.Is(err, tc.err) {
				t.Fatalf("Apply = %v, want %v", err, tc.err)
			}
			if tc.names == nil {
				if string(seen) != in {
					t.Fatalf("whole-body rule got %s", seen)
				}
			} else if want := string(mustFrom(t, in).Subset(tc.names...)); string(seen) != want {
				t.Fatalf("rule got %s, want %s", seen, want)
			}
			if got := string(checkOutput(t, b)); got != tc.want {
				t.Fatalf("output\n got %s\nwant %s", got, tc.want)
			}
			if b.Edited() != (tc.want != in) {
				t.Errorf("Edited = %v", b.Edited())
			}
		})
	}
}

func TestApplyInvalidBody(t *testing.T) {
	b := FromBytes([]byte(`not json`), nil)
	var seen string
	noErr(t, b.Apply([]string{"model"}, func(s []byte) ([]byte, error) {
		seen = string(s)
		return []byte(`{"model":"m"}`), nil
	}))
	if seen != `not json` || !b.Valid() || !b.Edited() {
		t.Fatalf("seen %q, Valid %v, Edited %v", seen, b.Valid(), b.Edited())
	}
	if got, _ := b.String("model"); got != "m" {
		t.Fatalf("derived view model = %q", got)
	}
}

func TestCloneIsolation(t *testing.T) {
	base := mustFrom(t, `{"model":"a","messages":[1],"n":1}`)
	noErr(t, base.SetString("model", "b"))
	c := base.Clone()
	noErr(t, c.Set("n", jsontext.Value("2")))
	c.Delete("messages")
	noErr(t, base.Set("x", jsontext.Value("true")))
	if got := string(base.Bytes()); got != `{"model":"b","messages":[1],"n":1,"x":true}` {
		t.Fatalf("base = %s", got)
	}
	if got := string(c.Bytes()); got != `{"model":"b","n":2}` {
		t.Fatalf("clone = %s", got)
	}
	v1, _ := base.Field("messages")
	m := mustFrom(t, `{"messages":[1]}`)
	if v2, _ := m.Field("messages"); !bytes.Equal(v1, v2) {
		t.Fatalf("Field = %s", v1)
	}
	if base.buf != c.buf {
		t.Fatalf("Clone copied the buffer")
	}
}

func TestDerive(t *testing.T) {
	lim := NewLimiter(0, nil)
	b, err := Read(strings.NewReader(`{"model":"a"}`), 13, 1<<20, lim)
	noErr(t, err)
	d := b.Derive([]byte(`{"contents":[],"model":"b"}`))
	if !d.Valid() || !d.Edited() || d.Anomaly() != 0 {
		t.Fatalf("Valid %v, Edited %v", d.Valid(), d.Edited())
	}
	if got, _ := d.String("model"); got != "b" {
		t.Fatalf("derived model = %q", got)
	}
	if lim.InFlight() <= 13 {
		t.Fatalf("derived buffer not charged: %d", lim.InFlight())
	}
	b.Commit()
	if !d.Released() || !b.Released() || lim.InFlight() != 0 {
		t.Fatalf("Commit left Released %v/%v, InFlight %d", b.Released(), d.Released(), lim.InFlight())
	}
	if inv := mustFrom(t, `{}`).Derive([]byte(`[1]`)); inv.Valid() {
		t.Fatalf("derived non-object is valid")
	}
}

func TestAttachTo(t *testing.T) {
	b := mustFrom(t, `{"model":"a","stream":false}`)
	noErr(t, b.Set("stream", jsontext.Value("true")))
	req, _ := http.NewRequest(http.MethodPost, "http://example.com/v1/chat/completions", nil)
	noErr(t, b.AttachTo(req))
	const want = `{"model":"a","stream":true}`
	if req.ContentLength != int64(len(want)) || string(readAllOrFail(t, req.Body)) != want {
		t.Fatalf("attached body, ContentLength %d", req.ContentLength)
	}
	again, err := req.GetBody()
	if err != nil || string(readAllOrFail(t, again)) != want {
		t.Fatalf("GetBody = %v", err)
	}
	b.Commit()
	if _, err := req.GetBody(); !errors.Is(err, ErrReleased) {
		t.Fatalf("GetBody after Commit = %v", err)
	}
	empty := FromBytes(nil, nil)
	noErr(t, empty.AttachTo(req))
	if req.Body != http.NoBody || req.ContentLength != 0 {
		t.Fatalf("empty body attached as %v, %d", req.Body, req.ContentLength)
	}
}

func TestReaderIsRecreatable(t *testing.T) {
	b := mustFrom(t, `{"model":"a","messages":[1,2,3],"stream":true}`)
	noErr(t, b.SetString("model", "b"))
	want := `{"model":"b","messages":[1,2,3],"stream":true}`
	r1, r2 := mustReader(t, b), mustReader(t, b)
	half := make([]byte, 10)
	if _, err := io.ReadFull(r1, half); err != nil {
		t.Fatal(err)
	}
	if got := string(readAllOrFail(t, r2)); got != want {
		t.Fatalf("second reader = %s", got)
	}
	if got := string(half) + string(readAllOrFail(t, r1)); got != want {
		t.Fatalf("interleaved first reader = %s", got)
	}
	for range 3 {
		r := mustReader(t, b)
		if got := string(readAllOrFail(t, iotest.OneByteReader(r))); got != want {
			t.Fatalf("one-byte reader = %s", got)
		}
		noErr(t, r.Close())
	}
}

func TestReaderSnapshot(t *testing.T) {
	b := mustFrom(t, `{"a":1}`)
	r := mustReader(t, b)
	noErr(t, b.Set("a", jsontext.Value("2")))
	if got := string(readAllOrFail(t, r)); got != `{"a":1}` {
		t.Fatalf("reader saw a later edit: %s", got)
	}
	r = mustReader(t, b)
	b.Delete("a")
	if got := string(readAllOrFail(t, r)); got != `{"a":2}` {
		t.Fatalf("reader saw a later delete: %s", got)
	}
}

func TestReaderDropsBuffers(t *testing.T) {
	b := mustFrom(t, `{"a":1,"b":2}`)
	noErr(t, b.Set("a", jsontext.Value("3")))
	r := mustReader(t, b).(*reader)
	chunks := r.chunks
	readAllOrFail(t, r)
	if r.chunks != nil {
		t.Fatalf("chunks kept at EOF")
	}
	for i, c := range chunks {
		if c != nil {
			t.Fatalf("chunk %d kept at EOF", i)
		}
	}
	r = mustReader(t, b).(*reader)
	noErr(t, r.Close())
	if r.chunks != nil {
		t.Fatalf("chunks kept after Close")
	}
	if _, err := r.Read(make([]byte, 1)); err == nil {
		t.Fatalf("Read after Close succeeded")
	}
}

func TestReaderDropsInlineChunks(t *testing.T) {
	var src strings.Builder
	src.WriteString("{")
	for i := range 20 {
		if i > 0 {
			src.WriteString(",")
		}
		fmt.Fprintf(&src, `"k%d":%d`, i, i)
	}
	src.WriteString("}")
	b := mustFrom(t, src.String())
	for i := range 20 {
		noErr(t, b.Set(fmt.Sprintf("k%d", i), jsontext.Value("0")))
	}
	inlineEmpty := func(r *reader) bool {
		for _, c := range r.inline {
			if c != nil {
				return false
			}
		}
		return true
	}
	r := mustReader(t, b).(*reader)
	if len(r.chunks) <= len(r.inline) || !inlineEmpty(r) {
		t.Fatalf("overflowed reader keeps inline chunks: %d", len(r.chunks))
	}
	readAllOrFail(t, r)
	if !inlineEmpty(r) {
		t.Fatalf("inline chunks kept at EOF")
	}
	small := mustFrom(t, `{"a":1,"b":2}`)
	noErr(t, small.Set("a", jsontext.Value("3")))
	r = mustReader(t, small).(*reader)
	noErr(t, r.Close())
	if !inlineEmpty(r) {
		t.Fatalf("inline chunks kept after Close")
	}
}

type shortWriter struct{ n int }

func (w *shortWriter) Write(p []byte) (int, error) {
	if len(p) > w.n {
		return w.n, nil
	}
	return len(p), nil
}

func TestWriteToShortWrite(t *testing.T) {
	b := mustFrom(t, `{"a":1,"b":2}`)
	noErr(t, b.Set("a", jsontext.Value("3")))
	if _, err := mustReader(t, b).(io.WriterTo).WriteTo(&shortWriter{n: 2}); !errors.Is(err, io.ErrShortWrite) {
		t.Fatalf("WriteTo = %v, want ErrShortWrite", err)
	}
	if _, err := mustReader(t, b).(io.WriterTo).WriteTo(iotest.TruncateWriter(io.Discard, 3)); err != nil {
		t.Fatalf("WriteTo: %v", err)
	}
}

// afterRelease runs an access to a released body, which must panic under reqbodydebug.
func afterRelease(t *testing.T, what string, fn func()) {
	t.Helper()
	if !debugRelease {
		fn()
		return
	}
	defer func() {
		if recover() == nil {
			t.Errorf("%s after release did not panic under reqbodydebug", what)
		}
	}()
	fn()
}

func TestRelease(t *testing.T) {
	lim := NewLimiter(0, nil)
	b := FromBytes([]byte(`{"a":1,"b":2}`), lim)
	noErr(t, b.Set("c", jsontext.Value("3")))
	clone := b.Clone()
	before := mustReader(t, b)
	b.Release()
	b.Release()
	if !b.Released() || !clone.Released() || lim.InFlight() != 0 {
		t.Fatalf("Released = %v/%v, InFlight = %d", b.Released(), clone.Released(), lim.InFlight())
	}
	if got := string(readAllOrFail(t, before)); got != `{"a":1,"b":2,"c":3}` {
		t.Errorf("reader opened before Release = %s", got)
	}
	if r, err := b.GetBody(); r != nil || !errors.Is(err, ErrReleased) {
		t.Errorf("GetBody after Release = %v, %v", r, err)
	}
	afterRelease(t, "Field", func() {
		if v, ok := b.Field("a"); ok || v != nil {
			t.Errorf("Field after Release = %q, %v", v, ok)
		}
	})
	afterRelease(t, "accessors", func() {
		if b.Valid() || b.Has("a") || b.Edited() || b.Len() != 0 || b.Bytes() != nil || b.Subset("a") != nil || b.Contains("a") {
			t.Errorf("accessors after Release return data")
		}
	})
	afterRelease(t, "String", func() {
		if _, ok := b.String("a"); ok {
			t.Errorf("String after Release")
		}
	})
	afterRelease(t, "Set", func() {
		if err := b.Set("a", jsontext.Value("1")); !errors.Is(err, ErrReleased) {
			t.Errorf("Set after Release = %v", err)
		}
	})
	afterRelease(t, "SetString", func() {
		if err := b.SetString("a", "s"); !errors.Is(err, ErrReleased) {
			t.Errorf("SetString after Release = %v", err)
		}
	})
	afterRelease(t, "Apply", func() {
		if err := b.Apply(nil, func(s []byte) ([]byte, error) { return s, nil }); !errors.Is(err, ErrReleased) {
			t.Errorf("Apply after Release = %v", err)
		}
	})
	afterRelease(t, "Reader", func() {
		if r, err := b.Reader(); r != nil || !errors.Is(err, ErrReleased) {
			t.Errorf("Reader after Release = %v, %v", r, err)
		}
	})
	afterRelease(t, "AttachTo", func() {
		req, _ := http.NewRequest(http.MethodPost, "http://example.com", nil)
		if err := b.AttachTo(req); !errors.Is(err, ErrReleased) {
			t.Errorf("AttachTo after Release = %v", err)
		}
	})
	b.Commit()
	afterRelease(t, "Hold", func() { b.Hold()() })
	if lim.InFlight() != 0 {
		t.Fatalf("InFlight = %d after a second Commit", lim.InFlight())
	}
	if b.buf.data != nil || b.g.bufs != nil {
		t.Errorf("Release kept references")
	}
}

func TestCommitAndHold(t *testing.T) {
	lim := NewLimiter(0, nil)
	b := FromBytes([]byte(`{"model":"a","messages":[1,2,3]}`), lim)
	proxy := b.Clone()
	noErr(t, proxy.SetString("model", "alias"))
	big := b.Derive([]byte(`{"contents":[1,2,3]}`))
	noErr(t, big.Set("x", jsontext.Value(`"`+strings.Repeat("y", largeValue)+`"`)))
	open := mustReader(t, proxy)
	unhold := big.Hold()
	b.Commit()
	if !b.Released() || !proxy.Released() || big.Released() {
		t.Fatalf("after Commit: client %v, proxy %v, held %v", b.Released(), proxy.Released(), big.Released())
	}
	if got := string(readAllOrFail(t, open)); got != `{"model":"alias","messages":[1,2,3]}` {
		t.Fatalf("open reader after Commit = %s", got)
	}
	if got, _ := big.Field("contents"); string(got) != `[1,2,3]` {
		t.Fatalf("held view after Commit = %s", got)
	}
	held := lim.InFlight()
	if held < largeValue {
		t.Fatalf("held bytes not charged: %d", held)
	}
	unhold()
	unhold()
	if !big.Released() || lim.InFlight() != 0 {
		t.Fatalf("last unhold: Released %v, InFlight %d", big.Released(), lim.InFlight())
	}
	b.Release()
	if lim.InFlight() != 0 {
		t.Fatalf("InFlight = %d after Release", lim.InFlight())
	}
}

func TestHoldThenRelease(t *testing.T) {
	lim := NewLimiter(0, nil)
	b := FromBytes([]byte(`{"a":1}`), lim)
	unhold := b.Hold()
	b.Release()
	if !b.Released() || lim.InFlight() != 0 {
		t.Fatalf("Release with a hold: Released %v, InFlight %d", b.Released(), lim.InFlight())
	}
	unhold()
	if lim.InFlight() != 0 {
		t.Fatalf("unhold after Release refunded twice: %d", lim.InFlight())
	}
}

func TestConcurrentUseAndRelease(t *testing.T) {
	if debugRelease {
		t.Skip("reads after release panic under reqbodydebug")
	}
	in, _ := manyMembers(40)
	for range 50 {
		lim := NewLimiter(0, nil)
		root := FromBytes([]byte(in), lim)
		var wg sync.WaitGroup
		start := make(chan struct{})
		for g := range 8 {
			b := root.Clone()
			wg.Go(func() {
				<-start
				for i := range 50 {
					name := fmt.Sprintf("k%03d", (g*7+i)%40)
					switch i % 7 {
					case 0:
						b.Field(name)
					case 1:
						_ = b.Set(name, jsontext.Value(strconv.Itoa(i)))
					case 2:
						if r, err := b.Reader(); err == nil {
							_, _ = io.Copy(io.Discard, r)
						}
					case 3:
						_ = b.Bytes()
					case 4:
						b.Contains(name)
					case 5:
						b.Delete(name)
					case 6:
						_ = b.Apply([]string{name}, func(s []byte) ([]byte, error) { return []byte(`{}`), nil })
					}
				}
			})
		}
		wg.Go(func() {
			<-start
			root.Commit()
			root.Release()
		})
		close(start)
		wg.Wait()
		if !root.Released() || lim.InFlight() != 0 {
			t.Fatalf("Released %v, InFlight %d", root.Released(), lim.InFlight())
		}
	}
}

func TestFieldValueIsJSON(t *testing.T) {
	b := mustFrom(t, `{"model":"gpt-é","n":3}`)
	v, _ := b.Field("model")
	if v.Kind() != '"' {
		t.Fatalf("Kind = %v", v.Kind())
	}
	s, err := jsontext.AppendUnquote(nil, v)
	if err != nil || string(s) != "gpt-é" {
		t.Fatalf("unquote = %q, %v", s, err)
	}
	var ref map[string]any
	if err := json.Unmarshal(b.Bytes(), &ref); err != nil || !reflect.DeepEqual(ref["n"], float64(3)) {
		t.Fatalf("encoding/json = %v, %v", ref, err)
	}
}
