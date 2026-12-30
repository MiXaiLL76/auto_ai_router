package jsonscan

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"io"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"

	goccyjson "github.com/goccy/go-json"
)

// corpus is shared by the tests below: documents that must index, and
// documents that must be refused.
var validDocs = []string{
	`{}`,
	` { } `,
	`{"model":"m","stream":true}`,
	"{\n  \"model\" : \"m\" ,\n\t\"input\" :\r\n [1,2,{\"a\":null}] }\n",
	`{"a":null,"b":false,"c":0,"d":-1.5e3,"e":"","f":[],"g":{}}`,
	`{"a":{"a":{"a":[{"a":"}"}]}},"b":"\"}{\\"}`,
	`{"model":"first","model":"second"}`,
	`{"input":[],"messages":1}`,
	`{"text":"` + "\xff\xfe" + `","k":1}`,
	`{"big":1e999,"k":"v"}`,
	`{"Tools":[1],"tools":[2],"TOOLS":[3]}`,
}

var invalidDocs = []string{
	``, ` `, `null`, `[]`, `"s"`, `1`, `true`,
	`{`, `}`, `{"a"}`, `{"a":}`, `{"a":1,}`, `{a:1}`, `{"a":1}{"b":2}`, `{"a":1} x`,
	`{"a":01}`, `{"a":"unterminated}`, `{"a":[1,2}`, `{'a':1}`, `{"a":tru}`,
}

func TestRawSpanAndRangeMembers(t *testing.T) {
	body := []byte(realEscapes(` {"outer" : {"value":42}, "value":42, "v%u0061lue" : 42} `)[0])
	top, ok := ScanTop(body)
	if !ok {
		t.Fatal("ScanTop rejected a valid object")
	}
	raw, offset, ok := top.RawSpan("value")
	if !ok || string(raw) != "42" || offset != strings.LastIndex(string(body), "42") {
		t.Fatalf("RawSpan(value) = %q at %d, found %t", raw, offset, ok)
	}
	var members []string
	top.RangeMembers(func(_ string, member []byte) { members = append(members, string(member)) })
	want := realEscapes(`"outer" : {"value":42}`, `"value":42`, `"v%u0061lue" : 42`)
	if !reflect.DeepEqual(members, want) {
		t.Fatalf("RangeMembers = %q, want %q", members, want)
	}

	rewritten := top.RewriteTop(Edit{Name: "value", Raw: []byte("7")})
	members = nil
	rewritten.RangeMembers(func(_ string, member []byte) { members = append(members, string(member)) })
	if !reflect.DeepEqual(members, []string{`"outer":{"value":42}`, `"value":7`}) {
		t.Fatalf("RangeMembers on rewritten object = %q", members)
	}
}

func TestScanTopAgreesWithEncodingJSON(t *testing.T) {
	for _, doc := range validDocs {
		top, ok := ScanTop([]byte(doc))
		if !ok {
			t.Fatalf("ScanTop refused valid document %q", doc)
		}
		var want map[string]json.RawMessage
		if err := json.Unmarshal([]byte(doc), &want); err != nil {
			t.Fatalf("test corpus: encoding/json refused %q: %v", doc, err)
		}
		seen := map[string]bool{}
		for _, e := range top.entries {
			seen[e.name] = true
		}
		if len(seen) != len(want) {
			t.Fatalf("%q: keys %v, want %d keys", doc, seen, len(want))
		}
		for name, wantRaw := range want {
			got, ok := top.Raw(name)
			if !ok {
				t.Fatalf("%q: key %q missing", doc, name)
			}
			// encoding/json returns the raw value verbatim as well.
			if string(got) != string(wantRaw) {
				t.Fatalf("%q: key %q = %q, want %q", doc, name, got, wantRaw)
			}
			if !top.Has(name) {
				t.Fatalf("%q: Has(%q) = false", doc, name)
			}
		}
	}
}

func TestScanTopRefusesWhatEncodingJSONRefuses(t *testing.T) {
	for _, doc := range invalidDocs {
		if top, ok := ScanTop([]byte(doc)); ok || top != nil {
			t.Fatalf("ScanTop accepted %q", doc)
		}
		var m map[string]interface{}
		err := json.Unmarshal([]byte(doc), &m)
		if err == nil && m != nil {
			t.Fatalf("test corpus: encoding/json decoded %q into a map", doc)
		}
	}
}

func TestScanTopStringBoundaries(t *testing.T) {
	for lane := 0; lane < 8; lane++ {
		prefix := `{"s":"` + strings.Repeat("x", 16+lane)
		for _, tail := range []string{
			`"}`,
			`\n\u0061"}`,
			"\x00" + `"}`,
			"\xff" + `"}`,
			`\q"}`,
			`"more"}`,
		} {
			raw := []byte(prefix + tail)
			_, ok := ScanTop(raw)
			if want := json.Valid(raw); ok != want {
				t.Errorf("ScanTop(%q) = %v, want %v", raw, ok, want)
			}
		}
	}
}

func TestScanTopDoesNotModifyOrCopyBody(t *testing.T) {
	body := []byte(`{"model":"m","input":[{"role":"user","content":"hi"}]}`)
	before := string(body)
	top, ok := ScanTop(body)
	if !ok {
		t.Fatal("ScanTop failed")
	}
	if string(body) != before {
		t.Fatalf("body modified: %q", body)
	}
	raw, _ := top.Raw("input")
	if len(raw) == 0 || &raw[0] != &body[strings.Index(before, "[")] {
		t.Fatal("Raw must return a sub-slice of the scanned body")
	}
}

func TestNilTop(t *testing.T) {
	var top *Top
	if top.Has("a") {
		t.Fatal("nil Top has no keys")
	}
	if _, ok := top.Raw("a"); ok {
		t.Fatal("nil Top has no values")
	}
	if got := top.RawFoldAll("a"); got != nil {
		t.Fatal("nil Top has no values")
	}
	if fields, ok := top.Project("a", "b"); !ok || len(fields) != 0 {
		t.Fatalf("nil Top projects to an empty map, got %v %v", fields, ok)
	}
}

// Decoding RawFoldAll's values in order into one destination must give what
// encoding/json gives for a struct field of that name, including its merging
// of repeated keys.
func TestRawFoldAllReproducesStructDecoding(t *testing.T) {
	docs := []string{
		`{"Tools":[1],"tools":[2],"TOOLS":[3],"other":0}`,
		`{"opts":{"a":1},"OPTS":{"b":2},"Opts":{"a":3}}`,
		`{"tools":[{"a":1},{"b":2}],"Tools":[{"c":3}]}`,
		`{"tools":null,"opts":null}`,
		`{"other":1}`,
	}
	type fields struct {
		Tools []interface{}          `json:"tools"`
		Opts  map[string]interface{} `json:"opts"`
	}
	for _, doc := range docs {
		var want fields
		if err := json.Unmarshal([]byte(doc), &want); err != nil {
			t.Fatal(err)
		}
		top, ok := ScanTop([]byte(doc))
		if !ok {
			t.Fatalf("ScanTop refused %q", doc)
		}
		var got fields
		for _, raw := range top.RawFoldAll("tools") {
			if err := json.Unmarshal(raw, &got.Tools); err != nil {
				t.Fatal(err)
			}
		}
		for _, raw := range top.RawFoldAll("opts") {
			if err := json.Unmarshal(raw, &got.Opts); err != nil {
				t.Fatal(err)
			}
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%q: got %#v, want %#v", doc, got, want)
		}
	}
	if raw, _ := scanTopMust(t, `{"Tools":[1],"tools":[2]}`).Raw("tools"); string(raw) != `[2]` {
		t.Fatalf("Raw is exact-match only, got %s", raw)
	}
}

func scanTopMust(t *testing.T, doc string) *Top {
	t.Helper()
	top, ok := ScanTop([]byte(doc))
	if !ok {
		t.Fatalf("ScanTop refused %q", doc)
	}
	return top
}

// Project must hand back exactly what a full decode holds under the same keys.
func TestProjectMatchesFullDecode(t *testing.T) {
	docs := []string{
		`{"store":true,"metadata":{"a":"b","n":1},"ttl":60,"input":[1,2,3],"text":{"format":{"type":"text"}}}`,
		`{"store":null,"metadata":null}`,
		`{"reasoning":{"effort":"high"},"reasoning":{"effort":"none"},"extra_body":{"thinking":{"type":"enabled"}}}`,
		`{"metadata":{"a":1},"metadata":{"b":2}}`,
		`{"store":true}`,
		`{}`,
	}
	keys := []string{"store", "metadata", "ttl", "text", "reasoning", "extra_body", "absent"}
	for _, doc := range docs {
		var full map[string]interface{}
		if err := json.Unmarshal([]byte(doc), &full); err != nil {
			t.Fatal(err)
		}
		want := map[string]interface{}{}
		for _, k := range keys {
			if v, ok := full[k]; ok {
				want[k] = v
			}
		}
		top, ok := ScanTop([]byte(doc))
		if !ok {
			t.Fatalf("ScanTop refused %q", doc)
		}
		got, ok := top.Project(keys...)
		if !ok || !reflect.DeepEqual(got, want) {
			t.Fatalf("%q: Project = %#v (%v), want %#v", doc, got, ok, want)
		}
	}
}

func TestProjectReportsUndecodableValue(t *testing.T) {
	top, ok := ScanTop([]byte(`{"ttl":1e999,"store":true}`))
	if !ok {
		t.Fatal("ScanTop validates syntax only and must accept an out-of-range number")
	}
	if _, ok := top.Project("store"); !ok {
		t.Fatal("a key that decodes must project")
	}
	if _, ok := top.Project("store", "ttl"); ok {
		t.Fatal("an out-of-range number must fail the projection, as it fails json.Unmarshal")
	}
}

func FuzzScanTop(f *testing.F) {
	for _, doc := range append(append([]string{}, validDocs...), invalidDocs...) {
		f.Add([]byte(doc))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		top, ok := ScanTop(body)
		var want map[string]json.RawMessage
		err := json.Unmarshal(body, &want)
		isObject := err == nil && want != nil
		if ok != isObject {
			t.Fatalf("ScanTop ok=%v, encoding/json object=%v (err %v) for %q", ok, isObject, err, body)
		}
		for name, wantRaw := range want {
			got, found := top.Raw(name)
			if !found || string(got) != string(wantRaw) {
				t.Fatalf("key %q: got %q (%v), want %q in %q", name, got, found, wantRaw, body)
			}
		}
	})
}

// Every key or word the pre-checks look for is made of printable ASCII, so
// any escaped spelling of one must trip HasEscapedASCII.
func TestHasEscapedASCIICoversEveryEscapedSpelling(t *testing.T) {
	for _, word := range []string{"cache_control", "input", "reasoning", "thinking", "tools", "tool_choice", "compaction", "developer", "stream_options"} {
		for i := range word {
			for _, format := range []string{`%s\u%04x%s`, `%s\u%04X%s`} {
				escaped := fmt.Sprintf(format, word[:i], word[i], word[i+1:])
				var decoded string
				if err := json.Unmarshal([]byte(`"`+escaped+`"`), &decoded); err != nil || decoded != word {
					t.Fatalf("test bug: %s decodes to %q (%v)", escaped, decoded, err)
				}
				if !HasEscapedASCII([]byte(escaped)) {
					t.Errorf("escaped spelling %s of %q not detected", escaped, word)
				}
			}
		}
	}
}

// scanTopTokenizer is ScanTop written on encoding/json/jsontext, the
// implementation the hand-written syntax scanner replaced. It is kept as a
// second, independent reference next to encoding/json itself.
func scanTopTokenizer(body []byte) (map[string]string, bool) {
	if len(body) == 0 {
		return nil, false
	}
	dec := jsontext.NewDecoder(bytes.NewBuffer(body),
		jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true))
	if tok, err := dec.ReadToken(); err != nil || tok.Kind() != '{' {
		return nil, false
	}
	fields := map[string]string{}
	for dec.PeekKind() != '}' {
		key, err := dec.ReadToken()
		if err != nil || key.Kind() != '"' {
			return nil, false
		}
		name := key.String()
		start := dec.InputOffset()
		if err := dec.SkipValue(); err != nil {
			return nil, false
		}
		raw := bytes.TrimLeft(body[start:dec.InputOffset()], ": \t\r\n")
		fields[name] = string(raw)
	}
	if _, err := dec.ReadToken(); err != nil {
		return nil, false
	}
	if _, err := dec.ReadToken(); err != io.EOF {
		return nil, false
	}
	return fields, true
}

var syntaxCases = []string{
	// numbers
	`{"n":0}`, `{"n":-0}`, `{"n":10}`, `{"n":-1.5}`, `{"n":1e5}`, `{"n":1E+5}`, `{"n":1.25e-3}`, `{"n":0.0}`, `{"n":1e999}`,
	`{"n":01}`, `{"n":-}`, `{"n":1.}`, `{"n":.5}`, `{"n":1e}`, `{"n":1e+}`, `{"n":+1}`, `{"n":0x10}`, `{"n":1.2.3}`, `{"n":--1}`, `{"n":1 2}`, `{"n":Infinity}`, `{"n":NaN}`,
	// literals
	`{"a":true,"b":false,"c":null}`, `{"a":tru}`, `{"a":True}`, `{"a":nul}`, `{"a":nulll}`, `{"a":falsey}`, `{"a":truefalse}`,
	// strings
	`{"s":""}`, `{"s":"a\"b\\c\/d\b\f\n\r\t"}`, `{"s":"\a"}`, `{"s":"\x41"}`, `{"s":"\"}`, `{"s":"\`, `{"s":"tab	inside"}`, "{\"s\":\"nl\ninside\"}", "{\"s\":\"\x00\"}", "{\"s\":\"\x1f\"}", "{\"s\":\"\x7f\"}",
	"{\"s\":\"\xff\xfe\xc0\"}", "{\"\xff\":1}", `{"s":"unterminated`, `{"s":'single'}`,
	// structure
	`{}`, ` {} `, "\t\n\r {\"a\" \t:\n [ ] \r} \n", `{"a":{}}`, `{"a":[]}`, `{"a":[[],{},[{}]]}`, `{"a":[1,2,]}`, `{"a":[,1]}`, `{"a":[1 2]}`, `{"a":{"b":1,}}`, `{"a":{,}}`,
	`{"a":1,}`, `{,"a":1}`, `{"a" 1}`, `{"a"::1}`, `{"a":}`, `{:1}`, `{1:1}`, `{"a":1 "b":2}`, `{"a":1}}`, `{{"a":1}`, `{"a":[1}`, `{"a":{]}`, `{"a":1}x`, `{"a":1}{}`, `x{"a":1}`,
	`{"":1}`, `{"a":1,"a":2,"":3,"":4}`, "\ufeff{}", `{"a":/*c*/1}`, `{"a":1 // c` + "\n}",
	// not objects
	``, ` `, `[]`, `[{}]`, `null`, `true`, `1`, `"s"`,
}

func TestSyntaxScannerAgreesWithBothReferences(t *testing.T) {
	cases := append(append([]string{}, syntaxCases...), realEscapes(
		`{"s":"%u0041%u00e9%u4e2d%uD83D%uDE00"}`, `{"s":"%ud83d"}`, `{"s":"%udc00%ud83d"}`, `{"s":"%u12"}`, `{"s":"%u12G4"}`, `{"s":"%U0041"}`, `{"s":"%u"}`,
		`{"k%u0065y":1}`, `{"%u0000":1}`, `{"%ud800":1,"%udfff":2}`,
	)...)
	cases = append(cases, validDocs...)
	cases = append(cases, invalidDocs...)
	for _, doc := range cases {
		assertScanTopMatchesReferences(t, []byte(doc))
	}
}

func assertScanTopMatchesReferences(t testing.TB, body []byte) {
	t.Helper()
	top, ok := ScanTop(body)

	var std map[string]json.RawMessage
	stdOK := json.Unmarshal(body, &std) == nil && std != nil
	tok, tokOK := scanTopTokenizer(body)
	if ok != stdOK || ok != tokOK {
		t.Fatalf("ScanTop ok=%v, encoding/json=%v, tokenizer=%v for %q", ok, stdOK, tokOK, body)
	}
	if !ok {
		return
	}
	seen := map[string]string{}
	top.Range(func(name string, raw []byte) { seen[name] = string(raw) })
	if len(seen) != len(std) || len(seen) != len(tok) {
		t.Fatalf("%q: %d names, encoding/json %d, tokenizer %d", body, len(seen), len(std), len(tok))
	}
	for name, raw := range std {
		if seen[name] != string(raw) || tok[name] != string(raw) {
			t.Fatalf("%q: %q = %q, encoding/json %q, tokenizer %q", body, name, seen[name], raw, tok[name])
		}
	}
}

// The nesting limit must sit exactly where encoding/json puts it.
func TestSyntaxScannerNestingLimit(t *testing.T) {
	for _, depth := range []int{1, 2, 9998, 9999, 10000, 10001, 10002, 20000} {
		for _, shape := range []struct{ open, close string }{{"[", "]"}, {`{"a":`, "}"}} {
			inner := strings.Repeat(shape.open, depth)
			if shape.open != "[" {
				inner += "0"
			}
			body := []byte(`{"v":` + inner + strings.Repeat(shape.close, depth) + `}`)
			var std map[string]json.RawMessage
			stdOK := json.Unmarshal(body, &std) == nil
			if _, ok := ScanTop(body); ok != stdOK {
				t.Fatalf("depth %d of %q: ScanTop ok=%v, encoding/json ok=%v", depth, shape.open, ok, stdOK)
			}
			arr := []byte(`[` + inner + strings.Repeat(shape.close, depth) + `]`)
			var stdArr []json.RawMessage
			stdArrOK := json.Unmarshal(arr, &stdArr) == nil
			if _, ok := ScanArray(arr); ok != stdArrOK {
				t.Fatalf("array depth %d of %q: ScanArray ok=%v, encoding/json ok=%v", depth, shape.open, ok, stdArrOK)
			}
		}
	}
}

func FuzzSyntaxScanner(f *testing.F) {
	for _, doc := range syntaxCases {
		f.Add([]byte(doc))
	}
	for _, doc := range append(append([]string{}, validDocs...), invalidDocs...) {
		f.Add([]byte(doc))
	}
	for _, doc := range realEscapes(`{"s":"%u0041%u00e9%uD83D%uDE00","k%u0065y":[1,{"%u0061":null}]}`, `{"s":"%ud83d","t":"%u12G4"}`) {
		f.Add([]byte(doc))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		assertScanTopMatchesReferences(t, body)
		// The same bytes as an array element and as a nested value.
		wrapped := append(append([]byte(`[`), body...), ']')
		var std []json.RawMessage
		stdOK := json.Unmarshal(wrapped, &std) == nil
		got, ok := ScanArray(wrapped)
		if ok != stdOK {
			t.Fatalf("ScanArray ok=%v, encoding/json=%v for %q", ok, stdOK, wrapped)
		}
		if ok {
			if len(got) != len(std) {
				t.Fatalf("%q: %d elements, encoding/json %d", wrapped, len(got), len(std))
			}
			for i := range std {
				if string(got[i]) != string(std[i]) {
					t.Fatalf("%q[%d] = %q, encoding/json %q", wrapped, i, got[i], std[i])
				}
			}
		}
	})
}

func BenchmarkScanTop(b *testing.B) {
	msg := `{"role":"user","content":"` + strings.Repeat(`line of code with \"quotes\" and a newline\n and кириллица, `, 60) + `"},`
	body := []byte(`{"model":"m","messages":[` + strings.Repeat(msg, 300) + `{}],"stream":true}`)
	b.Run("syntax_scanner", func(b *testing.B) {
		b.SetBytes(int64(len(body)))
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, ok := ScanTop(body); !ok {
				b.Fatal("refused")
			}
		}
	})
	b.Run("jsontext_tokenizer", func(b *testing.B) {
		b.SetBytes(int64(len(body)))
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, ok := scanTopTokenizer(body); !ok {
				b.Fatal("refused")
			}
		}
	})
	b.Run("json_valid", func(b *testing.B) {
		b.SetBytes(int64(len(body)))
		for i := 0; i < b.N; i++ {
			_ = json.Valid(body)
		}
	})
}

// findKeyByDecoding is what FindKey replaces: decode the value, search the
// result for the key at any depth, not descending into matches. It returns
// the matches re-encoded, in the order a decode can still tell (sorted
// encoding), and false when the value does not decode.
func findKeyByDecoding(raw []byte, key string) ([]string, bool) {
	var v interface{}
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, false
	}
	var out []string
	var visit func(v interface{})
	visit = func(v interface{}) {
		switch t := v.(type) {
		case map[string]interface{}:
			for k, child := range t {
				if k == key {
					b, _ := json.Marshal(child)
					out = append(out, string(b))
					continue
				}
				visit(child)
			}
		case []interface{}:
			for _, child := range t {
				visit(child)
			}
		}
	}
	visit(v)
	return out, true
}

func normalizeFound(t testing.TB, values [][]byte) []string {
	t.Helper()
	out := make([]string, 0, len(values))
	for _, raw := range values {
		var v interface{}
		if err := json.Unmarshal(raw, &v); err != nil {
			t.Fatalf("FindKey returned an undecodable value %q: %v", raw, err)
		}
		b, _ := json.Marshal(v)
		out = append(out, string(b))
	}
	return out
}

func sortedCopy(in []string) []string {
	out := append([]string(nil), in...)
	for i := range out {
		for j := i + 1; j < len(out); j++ {
			if out[j] < out[i] {
				out[i], out[j] = out[j], out[i]
			}
		}
	}
	return out
}

// Whenever FindKey answers, the answer is the decode-and-search answer.
// Whenever it declines, that is allowed (the caller decodes) -- but it must
// not decline documents of the ordinary shape, checked separately below.
func assertFindKeyMatchesDecoding(t testing.TB, raw []byte, key string) (answered bool) {
	t.Helper()
	got, ok := FindKey(raw, key)
	want, decodes := findKeyByDecoding(raw, key)
	if !ok {
		return false
	}
	if !decodes {
		t.Fatalf("FindKey answered for a value that does not decode: %q", raw)
	}
	if !reflect.DeepEqual(sortedCopy(normalizeFound(t, got)), sortedCopy(want)) {
		t.Fatalf("FindKey(%q, %q)\n got %v\nwant %v", raw, key, normalizeFound(t, got), want)
	}
	return true
}

var findKeyCases = []string{
	`null`, `1`, `"cc"`, `[]`, `{}`,
	`{"cc":1}`, `{"a":{"cc":{"cc":2,"x":[{"cc":3}]}}}`, `[{"cc":1},[{"cc":[1,2]}],{"b":{"c":{"cc":null}}}]`,
	`{"a":"cc","b":["cc"],"ccc":1,"c":{"Cc":2}}`,
	"[ {\n \"a\" : 1 ,\n \"cc\" : { \"type\" : \"ephemeral\" } } ,\n { \"cc\" : \"x\" } ]",
	`[{"n":1e308,"cc":1},{"n":-0.0e-400,"cc":2},{"n":12345678901234567890,"cc":3}]`,
	"[{\"s\":\"\xff\xfe\",\"cc\":1}]",
}

var findKeyDeclined = []string{
	``, `{`, `[1,]`, `{"cc":1} x`,
	`{"cc":1,"cc":2}`, `{"a":{"x":{"cc":1}},"a":{"x":2}}`, `[{"b":1,"b":2,"cc":3}]`,
	`[{"n":1e999,"cc":1}]`, `[{"cc":{"n":1e999}}]`,
	"[{\"\xff\":1,\"cc\":2}]",
}

func TestFindKeyMatchesDecodeAndSearch(t *testing.T) {
	for _, doc := range findKeyCases {
		if !assertFindKeyMatchesDecoding(t, []byte(doc), "cc") {
			t.Errorf("FindKey declined an ordinary document: %q", doc)
		}
	}
	for _, doc := range findKeyDeclined {
		if got, ok := FindKey([]byte(doc), "cc"); ok {
			t.Errorf("FindKey must decline %q, answered %q", doc, got)
		}
	}
	// A name written with an escape is declined whether or not it spells the key.
	for _, doc := range realEscapes(`[{"c%u0063":1}]`, `[{"%u0061":1,"cc":2}]`, `[{"a":{"k%u0065y":1},"cc":2}]`) {
		if _, ok := FindKey([]byte(doc), "cc"); ok {
			t.Errorf("FindKey must decline a document with an escaped name: %s", doc)
		}
	}
	// Escapes in values are fine.
	for _, doc := range realEscapes(`[{"s":"%u0063c %u001b","cc":"%u0041"}]`) {
		if !assertFindKeyMatchesDecoding(t, []byte(doc), "cc") {
			t.Errorf("FindKey declined an escaped value: %s", doc)
		}
	}
}

func TestFindKeyObjectSizeLimit(t *testing.T) {
	build := func(n int) []byte {
		var b strings.Builder
		b.WriteString(`{`)
		for i := 0; i < n; i++ {
			b.WriteString(`"k` + strings.Repeat("x", i%7) + string(rune('a'+i%26)) + strings.Repeat("y", i/26) + `":0,`)
		}
		b.WriteString(`"cc":1}`)
		return []byte(b.String())
	}
	if !assertFindKeyMatchesDecoding(t, build(maxWalkObjectKeys-1), "cc") {
		t.Fatal("an object within the limit must be walked")
	}
	if _, ok := FindKey(build(maxWalkObjectKeys+5), "cc"); ok {
		t.Fatal("an object over the limit must be declined")
	}
}

func TestFindKeyDoesNotAllocateForNonMatches(t *testing.T) {
	doc := []byte(`[` + strings.Repeat(`{"role":"user","content":[{"type":"text","text":"0123456789 0123456789"}]},`, 2000) + `{"cc":1}]`)
	allocs := testing.AllocsPerRun(10, func() {
		if got, ok := FindKey(doc, "cc"); !ok || len(got) != 1 {
			t.Fatal("unexpected result")
		}
	})
	if allocs > 12 {
		t.Fatalf("%v allocations walking %d bytes with one match", allocs, len(doc))
	}
}

func FuzzFindKey(f *testing.F) {
	for _, doc := range append(append([]string{}, findKeyCases...), findKeyDeclined...) {
		f.Add([]byte(doc), "cc")
	}
	f.Add([]byte(`{"messages":[{"content":[{"cache_control":{"type":"ephemeral"}}]}]}`), "cache_control")
	f.Fuzz(func(t *testing.T, raw []byte, key string) {
		assertFindKeyMatchesDecoding(t, raw, key)
	})
}

func TestScanArrayMembersMatchesDecoding(t *testing.T) {
	docs := append([]string{
		`[]`, `[1,"type",null,[{"type":"x"}]]`,
		`[{"type":"message","content":"a"},{"content":"b"},{"type":"reasoning","type":"compaction"},{"x":{"type":"nested"}},{}]`,
		"[ { \"a\" : 1 , \"type\" : \"spaced\" } , { \"type\" : [ 1 , { \"type\" : 2 } ] } ]",
		`[{"type":null},{"type":7},{"Type":"case"},{"typ":"short"},{"types":"long"}]`,
	}, realEscapes(`[{"t%u0079pe":"escaped key"},{"type":"reas%u006fning"},{"%u0074ype":"a","type":"b"},{"type":"a","typ%u0065":"b"}]`)...)
	for _, doc := range docs {
		var want []json.RawMessage
		if err := json.Unmarshal([]byte(doc), &want); err != nil {
			t.Fatal(err)
		}
		elements, values, ok := ScanArrayMembers([]byte(doc), "type")
		if !ok || len(elements) != len(want) || len(values) != len(want) {
			t.Fatalf("%s: %d elements, %d values (%v), want %d", doc, len(elements), len(values), ok, len(want))
		}
		for i := range want {
			if string(elements[i]) != string(want[i]) {
				t.Fatalf("%s[%d] = %s, want %s", doc, i, elements[i], want[i])
			}
			var fields map[string]json.RawMessage
			_ = json.Unmarshal(want[i], &fields) // nil for a non-object
			wantValue, has := fields["type"]
			if has != (values[i] != nil) || string(values[i]) != string(wantValue) {
				t.Fatalf("%s[%d].type = %q, want %q (present %v)", doc, i, values[i], wantValue, has)
			}
		}
	}
	for _, doc := range []string{``, `{}`, `[`, `[{"type":}]`, `[{"type":1,}]`, `[{}] x`, `[{"a"}]`} {
		if _, _, ok := ScanArrayMembers([]byte(doc), "type"); ok {
			t.Fatalf("ScanArrayMembers accepted %q", doc)
		}
	}
}

func TestScanArrayMembersBufferBoundaries(t *testing.T) {
	for _, size := range []int{64, 65, 256, 257, 1000} {
		item := `{"type":"item"}`
		body := []byte("[" + strings.Repeat(item+",", size-1) + item + "]")
		elements, values, ok := ScanArrayMembers(body, "type")
		if !ok || len(elements) != size || len(values) != size {
			t.Fatalf("ScanArrayMembers with %d items returned %d elements, %d values, ok=%v", size, len(elements), len(values), ok)
		}
		for i, value := range values {
			if string(value) != `"item"` || string(elements[i]) != item {
				t.Fatalf("ScanArrayMembers with %d items returned wrong spans at %d", size, i)
			}
		}
	}
	body := []byte("[] trailing")
	if elements, values, ok := ScanArrayMembers(body, "type"); ok || elements != nil || values != nil {
		t.Fatalf("ScanArrayMembers accepted trailing bytes: %v, %v, %v", elements, values, ok)
	}
}

func FuzzScanArrayMembers(f *testing.F) {
	f.Add([]byte(`[{"type":"a","x":[1,{"type":2}]},3,{"type":"b","type":"c"}]`), "type")
	f.Fuzz(func(t *testing.T, doc []byte, member string) {
		if !utf8.ValidString(member) {
			t.Skip() // callers pass key names from their own source; see ScanArrayMembers
		}
		var want []json.RawMessage
		err := json.Unmarshal(doc, &want)
		elements, values, ok := ScanArrayMembers(doc, member)
		if ok != (err == nil && want != nil) {
			t.Fatalf("ScanArrayMembers ok=%v, encoding/json err=%v for %q", ok, err, doc)
		}
		if !ok {
			return
		}
		if len(elements) != len(want) {
			t.Fatalf("%q: %d elements, want %d", doc, len(elements), len(want))
		}
		for i := range want {
			if string(elements[i]) != string(want[i]) {
				t.Fatalf("%q[%d] = %q, want %q", doc, i, elements[i], want[i])
			}
			var fields map[string]json.RawMessage
			_ = json.Unmarshal(want[i], &fields)
			wantValue, has := fields[member]
			if has != (values[i] != nil) || string(values[i]) != string(wantValue) {
				t.Fatalf("%q[%d].%q = %q, want %q (present %v)", doc, i, member, values[i], wantValue, has)
			}
		}
	})
}

func TestTopEscapedASCIIMatchesByteSearch(t *testing.T) {
	docs := append(append([]string{}, validDocs...), realEscapes(
		`{"a":"%u001b[0m","b":"caf%u00e9"}`, `{"a":[{"k":"x%u0041"}]}`, `{"a":{"k%u0065y":1}}`, `{"%u0020":1}`, `{"a":"%u007f%u0080"}`,
	)...)
	for _, doc := range docs {
		top, ok := ScanTop([]byte(doc))
		if !ok {
			continue
		}
		if got, want := top.EscapedASCII(), HasEscapedASCII([]byte(doc)); got != want {
			// The byte search also fires on an escaped backslash followed by
			// the text u00XX, which is not an escape; the scan knows better.
			if !want || got {
				t.Errorf("EscapedASCII(%s) = %v, byte search says %v", doc, got, want)
			}
		}
	}
}

// Test inputs with escaped spellings are written with a %u marker and turned
// into real backslash-u escapes here. Writing the escape directly in a source
// literal is easy to get wrong without noticing (an editor or tool that
// decodes it leaves a test that still passes but no longer tests an escape),
// so the marker form is used throughout and checked below.
const backslash = "\\"

func realEscapes(cases ...string) []string {
	out := make([]string, len(cases))
	for i, c := range cases {
		out[i] = strings.ReplaceAll(c, "%u", backslash+"u")
	}
	return out
}

var escapedValidDocs = realEscapes(
	`{"%u0069nput":[],"mess%u0061ges":1}`,
	`{"%u0073tore":true,"k%u0065y":"v%u0061lue","%u043a":"%u043f"}`,
	`{"a":"%u001b[0m","b":"caf%u00e9","c":"%ud83d%ude00","d":"%u0022"}`,
	`{"%u0061":1,"a":2}`,
)

func init() {
	validDocs = append(validDocs, escapedValidDocs...)
	invalidDocs = append(invalidDocs, realEscapes(`{"a":"%u00"}`, `{"a":"%u12G4"}`, `{"%u00":1}`)...)
}

func TestEscapedTestInputsAreReallyEscaped(t *testing.T) {
	if !strings.Contains(escapedValidDocs[0], backslash+"u0069nput") || strings.Contains(escapedValidDocs[0], "input") {
		t.Fatalf("test inputs lost their escapes: %s", escapedValidDocs[0])
	}
	top := scanTopMust(t, escapedValidDocs[0])
	if !top.Has("input") || !top.Has("messages") {
		t.Fatal("an escaped key must be found under its decoded name")
	}
	if raw, _ := scanTopMust(t, escapedValidDocs[3]).Raw("a"); string(raw) != "2" {
		t.Fatalf("an escaped and a plain spelling are the same key, last wins; got %s", raw)
	}
}

func TestHasEscapedASCII(t *testing.T) {
	yes := realEscapes(`"%u0069nput"`, `x%u005fy`, `%u001b[0m then %u0041`, `%u007F`, `%u0020`, `%u007a%u0030`)
	no := realEscapes(``, `plain`, `%u001b[31mred%u001b[0m`, `%u0000%u0009%u000a%u001f`, `caf%u00e9 %u00a0`, `%u043f%u0440`, `%u00`, `%u008f`, `%u00ff`)
	for _, s := range yes {
		if !HasEscapedASCII([]byte(s)) {
			t.Errorf("missed an ASCII escape in %s", s)
		}
	}
	for _, s := range no {
		if HasEscapedASCII([]byte(s)) {
			t.Errorf("false positive on %s", s)
		}
	}
}

func TestProjectRewriteAndObjectWithEscapedKeys(t *testing.T) {
	doc := escapedValidDocs[1]
	var full map[string]interface{}
	if err := json.Unmarshal([]byte(doc), &full); err != nil {
		t.Fatal(err)
	}
	if _, ok := full["store"]; !ok {
		t.Fatal("test bug: the escaped key does not decode to store")
	}
	top := scanTopMust(t, doc)
	got, ok := top.Project("store", "key")
	if !ok || !reflect.DeepEqual(got, map[string]interface{}{"store": full["store"], "key": full["key"]}) {
		t.Fatalf("Project = %v (%v)", got, ok)
	}
	edits := []Edit{{Name: "store"}, {Name: "key", Raw: []byte(`"new"`)}}
	if rewritten := top.Rewrite(edits...); !reflect.DeepEqual(decodeAny(t, rewritten), mapRoundTrip(t, []byte(doc), edits)) {
		t.Fatalf("Rewrite = %s", rewritten)
	}
	// An untouched value keeps its escapes exactly as written.
	keep := string(scanTopMust(t, escapedValidDocs[2]).Rewrite(Edit{Name: "d"}))
	if !strings.Contains(keep, backslash+"u001b[0m") || !strings.Contains(keep, "caf"+backslash+"u00e9") {
		t.Fatalf("escapes in untouched members must survive: %s", keep)
	}
	for _, d := range escapedValidDocs {
		assertObjectMatchesStdlib(t, []byte(d), []mutation{{"input", ""}, {"a", "5"}, {"store", "false"}})
		assertObjectMatchesStdlib(t, []byte(d), nil)
	}
}

func TestScanArrayWithEscapes(t *testing.T) {
	doc := realEscapes(`["%u0041","]%u005d",{"k%u0065y":"%u005b"}]`)[0]
	var want []json.RawMessage
	if err := json.Unmarshal([]byte(doc), &want); err != nil {
		t.Fatal(err)
	}
	got, ok := ScanArray([]byte(doc))
	if !ok || len(got) != len(want) {
		t.Fatalf("ScanArray = %q (%v)", got, ok)
	}
	for i := range want {
		if string(got[i]) != string(want[i]) {
			t.Fatalf("[%d] = %s, want %s", i, got[i], want[i])
		}
	}
}

// The request sanitizer used to read bodies with goccy/go-json; it now reads
// the ones ScanTop accepts through ScanTop. This pins the assumption that the
// two agree on what an object document is and on every top-level value.
func FuzzGoccyVsScanTop(f *testing.F) {
	for _, doc := range append(append([]string{}, validDocs...), invalidDocs...) {
		f.Add([]byte(doc))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		var g map[string]goccyjson.RawMessage
		gerr := goccyjson.Unmarshal(body, &g)
		top, ok := ScanTop(body)
		if (gerr == nil && g != nil) != ok {
			t.Fatalf("goccy err=%v nilmap=%v, scan ok=%v for %q", gerr, g == nil, ok, body)
		}
		if gerr != nil {
			return
		}
		for name, raw := range g {
			got, found := top.Raw(name)
			if !found || !bytes.Equal(bytes.TrimSpace(got), bytes.TrimSpace(raw)) {
				t.Fatalf("key %q: scan %q (%v) goccy %q in %q", name, got, found, raw, body)
			}
		}
	})
}

func FuzzRustDecodeMatchesEncodingJSON(f *testing.F) {
	for _, raw := range []string{
		`{}`, `[]`, `[]x`, `[{}]`, `{"cc":[{"cc":1}],"other":{"cc":2}}`,
		`[{"cc":1,"c\u0063":2},{"cc":3,"cc":4},["cc"],null]`,
		`[{"\uD83D\uDE00":1,"\ud83d":2,"\u00e0":3}]`,
		"[{\"\xff\":1,\"\\u0061\xff\":2}]",
		`{"cc":1e999,"text":"some long text to scan in blocks\u007f"}`,
		strings.Repeat("[", 10000) + strings.Repeat("]", 10000),
		strings.Repeat("[", 10001) + strings.Repeat("]", 10001),
	} {
		f.Add([]byte(raw))
	}
	f.Fuzz(func(t *testing.T, raw []byte) {
		if validBackend(raw) != json.Valid(raw) {
			t.Fatal("JSON validation differs")
		}
		var expected any
		decoded := json.Unmarshal(raw, &expected) == nil
		actual, nativeDecoded := decodeValueBackend(raw)
		if decoded != nativeDecoded || decoded && !reflect.DeepEqual(expected, actual) {
			t.Fatalf("dynamic decode differs: Go %v, Rust %v", expected, actual)
		}
	})
}

func TestNormalizeRequestBody(t *testing.T) {
	plain := []byte(` { "model": "m", "text": "\u0022 \u005c \u003c \u00e9 \\u0061" } `)
	top, ok := Normalize(plain)
	if !ok || !top.Describes(plain) {
		t.Fatal("Normalize should reuse the buffer when its spelling needs no changes")
	}
	raw := []byte("{\"a\":0,\"\\u0061\":1,\"messages\":[{\"r\\u006fle\":\"us\\u0065r\",\"text\":\"\xff\xfe\"}],\"wide\":1e999}")
	before := bytes.Clone(raw)
	top, ok = Normalize(raw)
	want := `{"a":1,"messages":[{"role":"user","text":"��"}],"wide":1e999}`
	if !ok || string(top.Bytes()) != want || top.HasDuplicates() || top.HasEscapedNames() {
		t.Fatalf("Normalize = %q, want %q", top.Bytes(), want)
	}
	if top.FitsFloat64() || !bytes.Equal(raw, before) {
		t.Fatal("Normalize changed the number or the source buffer")
	}
	again, ok := Normalize(top.Bytes())
	if !ok || !again.Describes(top.Bytes()) {
		t.Fatal("Normalize did not reach a stable spelling")
	}
	for _, raw := range []string{`[]`, `null`, `{"a":`, `{} trailing`} {
		if top, ok := Normalize([]byte(raw)); ok || top != nil {
			t.Fatalf("Normalize accepted %q", raw)
		}
	}
}

func TestScanItemsIndexesRawMembers(t *testing.T) {
	raw := []byte(`[{"role":"old","r\u006fle":"new","type":1,"content":[{"type":3}],"output":null},42,[],{},{"output":false}]`)
	items, ok := ScanItems(raw)
	if !ok || len(items) != 5 {
		t.Fatalf("ScanItems = %v, %v", items, ok)
	}
	first := &items[0]
	if &first.Raw[0] != &raw[1] {
		t.Fatal("item must share the original buffer")
	}
	wantFields := []string{`"new"`, `1`, `[{"type":3}]`, `null`}
	for i, field := range [][]byte{first.Role(), first.Type(), first.Content(), first.Output()} {
		if string(field) != wantFields[i] || cap(field) != len(field) ||
			&field[0] != &first.Raw[bytes.Index(first.Raw, field)] {
			t.Fatalf("field %d = %q, want a bounded span of %q", i, field, wantFields[i])
		}
	}
	for _, item := range items[1:4] {
		if item.Role() != nil || item.Type() != nil || item.Content() != nil || item.Output() != nil {
			t.Fatalf("unexpected fields in %s", item.Raw)
		}
	}
	if string(items[4].Output()) != "false" || items[4].Role() != nil {
		t.Fatal("field offsets leaked between elements")
	}
	many := []byte("[" + strings.Repeat(`{"type":1},`, 20) + `{"type":2}]`)
	if items, ok := ScanItems(many); !ok || len(items) != 21 || string(items[20].Type()) != "2" {
		t.Fatal("array larger than the initial span buffer was not indexed")
	}
	if empty, ok := ScanItems([]byte("[]")); !ok || empty == nil || len(empty) != 0 {
		t.Fatalf("empty array = %v, %v", empty, ok)
	}
	for _, raw := range []string{`{}`, `[1,]`, `[{}]x`} {
		if _, ok := ScanItems([]byte(raw)); ok {
			t.Fatalf("ScanItems accepted %q", raw)
		}
	}
}

// Used by the upcoming internal/reqbody package. Do not remove as unused.
var (
	_ func([]byte) (*Top, bool)                 = Normalize
	_ func([]byte) ([]Item, bool)               = ScanItems
	_ func([]byte) ([]Item, bool)               = ScanItemList
	_ func(*Top, string, []byte) (*Top, bool)   = (*Top).ReplaceValue
	_ func(*Top, string, [][]byte) (*Top, bool) = (*Top).ReplaceArray
	_ func(*Top) *Object                        = (*Top).Object
	_ func(*Top) bool                           = (*Top).FitsFloat64
	_ func(*Object) []Edit                      = (*Object).Edits
)

func TestScanItemList(t *testing.T) {
	for doc, want := range map[string]int{` {"role":"user"} `: 1, `[{},{}]`: 2, `[]`: 0} {
		if items, ok := ScanItemList([]byte(doc)); !ok || len(items) != want {
			t.Errorf("%s: %d items (%v), want %d", doc, len(items), ok, want)
		}
	}
	for _, doc := range []string{`"text"`, `null`, `{"a":1} x`, `{`, ``} {
		if _, ok := ScanItemList([]byte(doc)); ok {
			t.Errorf("%q is not a list of items", doc)
		}
	}
	text := []byte(`"` + strings.Repeat("a", 1<<20) + `"`)
	if allocs := testing.AllocsPerRun(10, func() { ScanItemList(text) }); allocs > 0 {
		t.Errorf("%v allocations for a plain text input", allocs)
	}
}
