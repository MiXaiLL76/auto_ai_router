package jsonscan

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mutation is one step of a caller's edit of the top-level members.
type mutation struct {
	name string
	raw  string // "" deletes
}

func applyMutations(fields map[string]json.RawMessage, steps []mutation) {
	for _, s := range steps {
		if s.raw == "" {
			delete(fields, s.name)
		} else {
			fields[s.name] = json.RawMessage(s.raw)
		}
	}
}

// Object must be interchangeable with the Unmarshal / edit / Marshal pattern
// it replaces: same members on the way in, same JSON value on the way out.
func assertObjectMatchesStdlib(t testing.TB, body []byte, steps []mutation) {
	t.Helper()
	var want map[string]json.RawMessage
	err := json.Unmarshal(body, &want)
	obj, ok := ParseObject(body)
	if ok != (err == nil && want != nil) {
		t.Fatalf("ParseObject ok=%v, encoding/json err=%v nil=%v for %q", ok, err, want == nil, body)
	}
	if !ok {
		return
	}
	if len(obj.Fields) != len(want) {
		t.Fatalf("%q: %d fields, encoding/json has %d", body, len(obj.Fields), len(want))
	}
	for name, raw := range want {
		if string(obj.Fields[name]) != string(raw) {
			t.Fatalf("%q: field %q = %q, encoding/json has %q", body, name, obj.Fields[name], raw)
		}
	}
	applyMutations(want, steps)
	applyMutations(obj.Fields, steps)
	wantBytes, err := json.Marshal(want)
	if err != nil {
		t.Skip("a mutation is not valid JSON")
	}
	got := obj.Encode()
	gotValue, wantValue := decodeAny(t, got), decodeAny(t, wantBytes)
	if !reflect.DeepEqual(gotValue, wantValue) {
		t.Fatalf("Encode after %v on %q\n got %s\nwant %s", steps, body, got, wantBytes)
	}
}

func TestObjectMatchesStdlibRoundTrip(t *testing.T) {
	bodies := []string{
		``, `null`, `[]`, `{`, `{} x`, `{}`,
		`{"model":"m","messages":[{"role":"user","content":"<hi> & bye"}],"stream":true}`,
		"{ \"model\" : \"m\" ,\n \"messages\" : [ ] , \"n\" : 1.50 , \"seed\" : 12345678901234567890 }",
		`{"a":1,"b":2,"a":3}`,
		`{"key":1,"ключ":"з"}`,
		"{\"text\":\"\xff\xfe\",\"k\":1}",
	}
	scripts := [][]mutation{
		nil,
		{{"stream", ""}},
		{{"stream_options", `{"include_usage":true}`}},
		{{"model", `"other"`}, {"absent", ""}, {"zz", `[1]`}, {"aa", `null`}},
		{{"a", ""}, {"a", `"back"`}},
		{{"a", `7`}, {"a", ""}},
		{{"model", `"m"`}},                        // replaced with an equal value
		{{"max_tokens", `1`}, {"max_tokens", ""}}, // added then removed
		{{"key", `2`}, {"ключ", `"x"`}},
	}
	for _, body := range bodies {
		for _, steps := range scripts {
			assertObjectMatchesStdlib(t, []byte(body), steps)
		}
	}
}

func TestObjectEncodeReturnsBodyWhenUnchanged(t *testing.T) {
	body := []byte(`{"model":"m","messages":[1,2,3]}`)
	obj, _ := ParseObject(body)
	if obj.Changed() {
		t.Fatal("nothing changed yet")
	}
	// Reading, and writing back a value equal to the one already there, is not a change.
	obj.Fields["model"] = json.RawMessage(`"m"`)
	out := obj.Encode()
	if &out[0] != &body[0] || len(out) != len(body) {
		t.Fatal("an unchanged object must encode to the original body, not a copy")
	}
	obj.Fields["model"] = json.RawMessage(`"n"`)
	if !obj.Changed() || string(obj.Encode()) != `{"model":"n","messages":[1,2,3]}` {
		t.Fatalf("got %s", obj.Encode())
	}
	if string(body) != `{"model":"m","messages":[1,2,3]}` {
		t.Fatal("Encode must not modify the original body")
	}
	// Duplicates are resolved even without edits, as a decode would.
	dup, _ := ParseObject([]byte(`{"a":1,"a":2}`))
	if string(dup.Encode()) != `{"a":2}` {
		t.Fatalf("got %s", dup.Encode())
	}
}

// encoding/json repairs a name that is not valid UTF-8 whenever it encodes
// the object again, edits or not; Encode does the same, and says so.
func TestObjectEncodeRepairsInvalidNames(t *testing.T) {
	body := []byte("{\"\xf3\":[1],\"ok\":\"v\\u0041 \xff\"}")
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		t.Fatal(err)
	}
	want, err := json.Marshal(fields)
	if err != nil {
		t.Fatal(err)
	}
	obj, ok := ParseObject(body)
	if !ok || !obj.Top().HasInvalidNames() || obj.Changed() {
		t.Fatalf("ok=%v invalidNames=%v changed=%v", ok, obj.Top().HasInvalidNames(), obj.Changed())
	}
	got := obj.Encode()
	// Same members as the round trip gives (in the body's own order, not
	// sorted): the name repaired, the value's own bytes untouched -- a raw
	// value keeps even its invalid UTF-8 through encoding/json.
	if !reflect.DeepEqual(decodeAny(t, got), decodeAny(t, want)) {
		t.Fatalf("Encode\n got %q\nwant %q", got, want)
	}
	gotTop, _ := ScanTop(got)
	wantTop, _ := ScanTop(want)
	if gotTop.HasInvalidNames() || wantTop.HasInvalidNames() {
		t.Fatalf("a name is still invalid UTF-8\n got %q\nwant %q", got, want)
	}
	gotValue, _ := gotTop.Raw("ok")
	wantValue, _ := wantTop.Raw("ok")
	if string(gotValue) != string(wantValue) || utf8.Valid(gotValue) {
		t.Fatalf("the value must keep its bytes: got %q, want %q", gotValue, wantValue)
	}
	if valid, _ := ParseObject([]byte(`{"ok":1}`)); valid.Top().HasInvalidNames() {
		t.Fatal("a valid name reported as invalid")
	}
}

// A caller appending to a field value must not write into the body.
func TestObjectFieldsCannotGrowIntoBody(t *testing.T) {
	body := []byte(`{"a":[1],"b":2}`)
	obj, _ := ParseObject(body)
	_ = append(obj.Fields["a"], "XXXX"...)
	if string(body) != `{"a":[1],"b":2}` {
		t.Fatalf("append to a field value overwrote the body: %s", body)
	}
}

func FuzzObject(f *testing.F) {
	f.Add([]byte(`{"a":1,"b":[1,2],"a":"x"}`), "a", `true`, "c", ``, "b", `{"k":null}`)
	f.Add([]byte(`{"model":"m","stream":true}`), "stream_options", `{"include_usage":true}`, "model", ``, "model", `"z"`)
	f.Fuzz(func(t *testing.T, body []byte, n1, r1, n2, r2, n3, r3 string) {
		var probe map[string]interface{}
		var asRaw map[string]json.RawMessage
		if json.Unmarshal(body, &asRaw) == nil && json.Unmarshal(body, &probe) != nil {
			t.Skip() // number outside float64: decodeAny keeps literals, nothing else to check
		}
		if !utf8.ValidString(n1) || !utf8.ValidString(n2) || !utf8.ValidString(n3) {
			t.Skip() // see FuzzRewrite
		}
		steps := []mutation{{n1, r1}, {n2, r2}, {n3, r3}}
		for _, s := range steps {
			if s.raw != "" && !json.Valid([]byte(s.raw)) {
				t.Skip()
			}
		}
		assertObjectMatchesStdlib(t, body, steps)
	})
}

func TestObjectJSONCodecs(t *testing.T) {
	codecs := []struct {
		name      string
		unmarshal func([]byte, any) error
		marshal   func(any) ([]byte, error)
	}{
		{"standard", json.Unmarshal, json.Marshal},
		{"scanner", Unmarshal, Marshal},
	}
	for _, codec := range codecs {
		t.Run(codec.name, func(t *testing.T) {
			input := []byte(realEscapes(`{"remove":true,"text":"first","text":"%u003c","number":12345678901234567890}`)[0])
			var obj ObjectView
			if err := codec.unmarshal(input, &obj); err != nil {
				t.Fatal(err)
			}
			delete(obj.Fields, "remove")
			obj.Fields["empty"] = nil
			out, err := codec.marshal(&obj)
			if err != nil {
				t.Fatal(err)
			}
			decode := func(data []byte) map[string]any {
				t.Helper()
				var fields map[string]any
				dec := json.NewDecoder(bytes.NewReader(data))
				dec.UseNumber()
				if err := dec.Decode(&fields); err != nil {
					t.Fatal(err)
				}
				return fields
			}
			want := decode([]byte(`{"text":"<","number":12345678901234567890,"empty":null}`))
			if got := decode(out); !reflect.DeepEqual(got, want) {
				t.Fatalf("got %s, want %v", out, want)
			}
			obj.Fields["invalid"] = json.RawMessage("invalid")
			if _, err := codec.marshal(&obj); err == nil {
				t.Fatal("marshal accepted an invalid raw value")
			}
			if err := codec.unmarshal([]byte(`[]`), &obj); err == nil {
				t.Fatal("unmarshal accepted an array as an object")
			}
			if err := codec.unmarshal([]byte(`null`), &obj); err != nil || obj.Fields != nil {
				t.Fatalf("unmarshal null: fields = %v, error = %v", obj.Fields, err)
			}
			if obj.Changed() || string(obj.Encode()) != "null" {
				t.Fatal("decoded null should encode unchanged")
			}
		})
	}
}

func TestObjectEncodeRawFieldValues(t *testing.T) {
	obj, ok := ParseObject([]byte(`{"replace":1,"remove":2}`))
	if !ok {
		t.Fatal("failed to parse object")
	}
	obj.Fields["replace"] = nil
	obj.Fields["add"] = nil
	delete(obj.Fields, "remove")
	if got := string(obj.Encode()); got != `{"replace":null,"add":null}` {
		t.Fatalf("unexpected encoded object: %s", got)
	}
	obj.Fields["add"] = json.RawMessage{}
	if got := obj.Encode(); got != nil {
		t.Fatalf("encoded an empty raw value: %s", got)
	}
	if _, err := obj.MarshalJSON(); err == nil {
		t.Fatal("marshal accepted an empty raw value")
	}
}

func TestObjectViewJSONInputOwnership(t *testing.T) {
	input := []byte(`{"key":123}`)
	var borrowed, owned ObjectView
	if err := Unmarshal(input, &borrowed); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(input, &owned); err != nil {
		t.Fatal(err)
	}
	if &borrowed.Fields["key"][0] != &input[7] {
		t.Fatal("fast decoder copied the input")
	}
	clear(input)
	if got := string(owned.Fields["key"]); got != "123" {
		t.Fatalf("standard decoder retained the input buffer: %q", got)
	}
}

// mapRoundTrip is the operation Rewrite replaces: decode the whole document
// into a map, apply the edits, encode it again.
func mapRoundTrip(t testing.TB, doc []byte, edits []Edit) map[string]interface{} {
	t.Helper()
	var m map[string]json.RawMessage
	if err := json.Unmarshal(doc, &m); err != nil {
		t.Fatalf("reference decode of %q: %v", doc, err)
	}
	for _, e := range edits {
		if e.Raw == nil {
			delete(m, e.Name)
		} else {
			m[e.Name] = json.RawMessage(e.Raw)
		}
	}
	encoded, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("reference encode: %v", err)
	}
	return decodeAny(t, encoded)
}

func decodeAny(t testing.TB, doc []byte) map[string]interface{} {
	t.Helper()
	dec := json.NewDecoder(strings.NewReader(string(doc)))
	dec.UseNumber() // number literals must survive untouched, not merely round to the same float
	var m map[string]interface{}
	if err := dec.Decode(&m); err != nil {
		t.Fatalf("decode of %q: %v", doc, err)
	}
	if dec.More() {
		t.Fatalf("trailing data after %q", doc)
	}
	return m
}

func TestRewriteMatchesMapRoundTrip(t *testing.T) {
	docs := []string{
		`{}`,
		`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi <b>&</b>"}]}`,
		"{\n  \"model\": \"m\",\n  \"stream\": true,\n  \"messages\": [ { \"role\": \"user\" } ]\n}",
		`{"a":1,"a":2,"b":3,"a":4}`,
		`{"stream_options":{"include_usage":false},"seed":12345678901234567890,"t":1.0,"big":1e400}`,
		`{"key":"v","к":"привет","q\"uote":1}`,
		`{"service_tier":"priority","extra_body":{"service_tier":"flex"},"session_id":"s"}`,
	}
	editSets := [][]Edit{
		nil,
		{{Name: "stream_options", Raw: []byte(`{"include_usage":true}`)}},
		{{Name: "service_tier"}, {Name: "session_id"}, {Name: "absent"}},
		{{Name: "a", Raw: []byte(`"replaced"`)}},
		{{Name: "a"}},
		{{Name: "new", Raw: []byte(`[1,2]`)}, {Name: "model", Raw: []byte(`"other"`)}},
		{{Name: "x", Raw: []byte(`1`)}, {Name: "x", Raw: []byte(`2`)}},
		{{Name: "x", Raw: []byte(`1`)}, {Name: "x"}},
		{{Name: "model"}, {Name: "model", Raw: []byte(`"back"`)}},
		{{Name: "model", Raw: []byte(`"gone"`)}, {Name: "model"}},
		{{Name: "q\"uote", Raw: []byte(`null`)}, {Name: "new \"quoted\" \\ key", Raw: []byte(`true`)}},
	}
	for _, doc := range docs {
		for _, edits := range editSets {
			top, ok := ScanTop([]byte(doc))
			if !ok {
				t.Fatalf("ScanTop refused %q", doc)
			}
			got := decodeAny(t, top.Rewrite(edits...))
			want := mapRoundTrip(t, []byte(doc), edits)
			if !reflect.DeepEqual(got, want) {
				t.Errorf("Rewrite(%q, %v)\n got %v\nwant %v", doc, edits, got, want)
			}
		}
	}
}

func TestRewriteCopiesUntouchedMembersVerbatim(t *testing.T) {
	doc := []byte(`{ "model" : "m" , "messages" : [ { "content" : "a b <tag>" , "n" : 1.50 } ] , "stream" : true }`)
	top, _ := ScanTop(doc)
	got := string(top.Rewrite(Edit{Name: "stream"}, Edit{Name: "stream_options", Raw: []byte(`{"include_usage":true}`)}))
	want := `{"model":"m","messages":[ { "content" : "a b <tag>" , "n" : 1.50 } ],"stream_options":{"include_usage":true}}`
	if got != want {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
	if string(doc) != `{ "model" : "m" , "messages" : [ { "content" : "a b <tag>" , "n" : 1.50 } ] , "stream" : true }` {
		t.Fatal("Rewrite must not modify the scanned body")
	}
}

func TestRewritePreservesLastMemberAndEditOrder(t *testing.T) {
	top := scanTopMust(t, realEscapes(`{"a":1,"b":2,"%u0061":3,"c":4}`)[0])
	got := top.RewriteTop(
		Edit{Name: "new"},
		Edit{Name: "other", Raw: []byte("5")},
		Edit{Name: "new", Raw: []byte("6")},
		Edit{Name: "a"},
		Edit{Name: "a", Raw: []byte(" \t7\r\n")},
		Edit{Name: "other", Raw: []byte(" \t8\r\n")},
		Edit{Name: "c"},
	)
	if want := `{"b":2,"a":7,"other":8,"new":6}`; string(got.Bytes()) != want || got.HasDuplicates() {
		t.Fatalf("got %s, want %s without duplicate fields", got.Bytes(), want)
	}
}

func BenchmarkWideObject(b *testing.B) {
	for _, fields := range []int{1_000, 4_000, 16_000} {
		var body strings.Builder
		body.WriteByte('{')
		for i := range fields {
			if i != 0 {
				body.WriteByte(',')
			}
			fmt.Fprintf(&body, `"field_%05d":0`, i)
		}
		body.WriteByte('}')
		top, ok := ScanTop([]byte(body.String()))
		if !ok {
			b.Fatal("failed to scan benchmark object")
		}
		b.Run(fmt.Sprintf("RewriteTop/%d", fields), func(b *testing.B) {
			edit := Edit{Name: "stream_options", Raw: []byte(`{"include_usage":true}`)}
			b.ReportAllocs()
			for b.Loop() {
				_ = top.RewriteTop(edit)
			}
		})
		b.Run(fmt.Sprintf("HasDuplicates/%d", fields), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if top.HasDuplicates() {
					b.Fatal("unexpected duplicate fields")
				}
			}
		})
	}
}

func TestRewriteAllocatesOnce(t *testing.T) {
	doc := []byte(`{"model":"m","messages":[` + strings.Repeat(`{"role":"user","content":"0123456789"},`, 5000) + `{}],"stream":true}`)
	top, _ := ScanTop(doc)
	edit := Edit{Name: "stream_options", Raw: []byte(`{"include_usage":true}`)}
	// One allocation for the document; the rest are the few dozen bytes of its layout.
	if allocs := testing.AllocsPerRun(20, func() { _ = top.Rewrite(edit) }); allocs > 4 {
		t.Fatalf("%v allocations to rewrite one small member", allocs)
	}
}

func TestHasDuplicatesAndRange(t *testing.T) {
	if scanTopMust(t, `{"a":1,"b":2}`).HasDuplicates() {
		t.Fatal("no duplicates")
	}
	top := scanTopMust(t, `{"a":1,"b":2,"a":3}`)
	if !top.HasDuplicates() {
		t.Fatal("duplicate not reported")
	}
	var seen []string
	top.Range(func(name string, raw []byte) { seen = append(seen, name+"="+string(raw)) })
	if got := strings.Join(seen, ","); got != "a=1,b=2,a=3" {
		t.Fatalf("Range order: %s", got)
	}
	var nilTop *Top
	nilTop.Range(func(string, []byte) { t.Fatal("nil Top has no members") })
	if nilTop.HasDuplicates() || nilTop.Rewrite() != nil {
		t.Fatal("nil Top")
	}
}

func FuzzRewrite(f *testing.F) {
	f.Add([]byte(`{"a":1,"b":[1,2],"a":"x"}`), "a", []byte(`true`), "c", false)
	f.Add([]byte(`{"model":"m","stream":true}`), "stream_options", []byte(`{"include_usage":true}`), "model", true)
	f.Fuzz(func(t *testing.T, doc []byte, name string, raw []byte, name2 string, deleteSecond bool) {
		top, ok := ScanTop(doc)
		// Edit names come from the router's own code and are plain ASCII; a name
		// that is not valid UTF-8 has no single JSON spelling to compare.
		if !ok || !json.Valid(raw) || !utf8.ValidString(name) || !utf8.ValidString(name2) {
			t.Skip()
		}
		var probe map[string]interface{}
		if json.Unmarshal(doc, &probe) != nil || json.Unmarshal(raw, new(interface{})) != nil {
			t.Skip() // number outside float64: nothing to compare against
		}
		edits := []Edit{{Name: name, Raw: raw}}
		if deleteSecond {
			edits = append(edits, Edit{Name: name2})
		}
		got := decodeAny(t, top.Rewrite(edits...))
		want := mapRoundTrip(t, doc, edits)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("Rewrite(%q, %q=%q, del %q=%v)\n got %v\nwant %v", doc, name, raw, name2, deleteSecond, got, want)
		}
	})
}

func TestScanArrayMatchesEncodingJSON(t *testing.T) {
	valid := []string{`[]`, ` [ ] `, `[1]`, `[1,"a",null,true,{"a":[1,2]},[3,[4]]]`, "[\n  {\"a\": 1} ,\n  \"x,y\" , [ ] \n]", `["]","[",",","\"]"]`}
	for _, doc := range valid {
		var want []json.RawMessage
		if err := json.Unmarshal([]byte(doc), &want); err != nil {
			t.Fatal(err)
		}
		got, ok := ScanArray([]byte(doc))
		if !ok || len(got) != len(want) {
			t.Fatalf("%q: got %d elements (%v), want %d", doc, len(got), ok, len(want))
		}
		for i := range want {
			if string(got[i]) != string(want[i]) {
				t.Fatalf("%q[%d] = %q, want %q", doc, i, got[i], want[i])
			}
		}
		var back, orig interface{}
		if err := json.Unmarshal(JoinArray(got), &back); err != nil {
			t.Fatal(err)
		}
		_ = json.Unmarshal([]byte(doc), &orig)
		if !reflect.DeepEqual(back, orig) {
			t.Fatalf("JoinArray(ScanArray(%q)) = %v", doc, back)
		}
	}
	for _, doc := range []string{``, `{}`, `null`, `"a"`, `[`, `[1,]`, `[1 2]`, `[1] x`, `[1]]`, `[,1]`} {
		if got, ok := ScanArray([]byte(doc)); ok {
			t.Fatalf("ScanArray accepted %q: %q", doc, got)
		}
	}
}

func FuzzScanArray(f *testing.F) {
	f.Add([]byte(`[1,"a",{"b":[2]}]`))
	f.Add([]byte(`[ ]`))
	f.Fuzz(func(t *testing.T, doc []byte) {
		var want []json.RawMessage
		err := json.Unmarshal(doc, &want)
		got, ok := ScanArray(doc)
		if ok != (err == nil && want != nil) {
			t.Fatalf("ScanArray ok=%v, encoding/json err=%v for %q", ok, err, doc)
		}
		if !ok {
			return
		}
		if len(got) != len(want) {
			t.Fatalf("%q: %d elements, want %d", doc, len(got), len(want))
		}
		for i := range want {
			if string(got[i]) != string(want[i]) {
				t.Fatalf("%q[%d] = %q, want %q", doc, i, got[i], want[i])
			}
		}
	})
}

// RewriteTop must describe its own output exactly as a fresh scan would.
func TestRewriteTopLayoutMatchesFreshScan(t *testing.T) {
	docs := []string{`{}`, `{"a":1,"b":[1,2],"a":"x","c":{"k":null}}`, "{ \"model\" : \"m\" , \"messages\" : [ { } ] }"}
	editSets := [][]Edit{nil, {{Name: "a"}}, {{Name: "b", Raw: []byte(`"new"`)}, {Name: "zz", Raw: []byte(`[true]`)}}, {{Name: "model"}, {Name: "messages"}}}
	for _, doc := range docs {
		for _, edits := range editSets {
			got := scanTopMust(t, doc).RewriteTop(edits...)
			fresh, ok := ScanTop(got.Bytes())
			if !ok {
				t.Fatalf("RewriteTop produced an invalid document: %s", got.Bytes())
			}
			var a, b []string
			got.Range(func(name string, raw []byte) { a = append(a, name+"="+string(raw)) })
			fresh.Range(func(name string, raw []byte) { b = append(b, name+"="+string(raw)) })
			if !reflect.DeepEqual(a, b) {
				t.Fatalf("layout of %s\n got %v\nwant %v", got.Bytes(), a, b)
			}
			if !got.Describes(got.Bytes()) || got.Describes([]byte(string(got.Bytes()))) || fresh.Describes(nil) {
				t.Fatal("Describes is about the slice, not its contents")
			}
		}
	}
}

// opaqueK makes the members named "k" opaque.
func opaqueK(name []byte) bool { return string(name) == "k" }

// dropAndMark removes the members named "x" and replaces those named "y" by 0.
func dropAndMark(_ []byte, members []Member) {
	for i := range members {
		switch string(members[i].Name) {
		case "x":
			members[i].Remove()
		case "y":
			members[i].Replace([]byte("0"))
		}
	}
}

func dropAndMarkDecoded(value any) any {
	switch v := value.(type) {
	case map[string]any:
		delete(v, "x")
		for name, member := range v {
			switch name {
			case "y":
				v[name] = 0.0
			case "k":
			default:
				v[name] = dropAndMarkDecoded(member)
			}
		}
	case []any:
		for i := range v {
			v[i] = dropAndMarkDecoded(v[i])
		}
	}
	return value
}

func TestEditObjects(t *testing.T) {
	for body, want := range map[string]string{
		`{"x":1}`:                             `{}`,
		`{"x":1,"a":2}`:                       `{"a":2}`,
		`{"a":2 , "x":1 }`:                    `{"a":2 }`,
		`{"a":1,"x":1,"x":2,"b":3}`:           `{"a":1,"b":3}`,
		`{"x":1,"a":1,"x":2,"x":3}`:           `{"a":1}`,
		`{"y":{"x":1,"y":2},"x":{"y":1}}`:     `{"y":0}`,
		`[{"a":[{"y":[1]},{"\u0078":1}]}, 7]`: `[{"a":[{"y":0},{}]}, 7]`,
	} {
		got, ok := EditObjects([]byte(body), opaqueK, dropAndMark)
		require.True(t, ok, body)
		assert.Equal(t, want, string(got), body)
	}
	body := []byte(` {"a":[{}],"k":{"x":1}} `)
	got, ok := EditObjects(body, opaqueK, dropAndMark)
	require.True(t, ok)
	assert.Same(t, &body[0], &got[0])
}

func TestEditObjectsParent(t *testing.T) {
	var parents []string
	_, ok := EditObjects([]byte(`{"a":[[{"b":{}}]],"c":{"d":1}}`), opaqueK, func(parent []byte, members []Member) {
		parents = append(parents, string(parent)+":"+string(members[0].Name))
	})
	require.True(t, ok)
	assert.Equal(t, []string{"a:b", "c:d", ":a"}, parents)
}

func FuzzEditObjects(f *testing.F) {
	f.Add([]byte(`{"a":1,"x":[{"y":1}],"y":{"x":2},"k":{"x":1},"b":[{"x":1,"x":2},{"y":1,"x":3}]}`))
	f.Add([]byte(` [ {"x":1 , "a" : 2 , "x" : 3 } , {} ] `))
	f.Fuzz(func(t *testing.T, body []byte) {
		got, ok := EditObjects(body, opaqueK, dropAndMark)
		require.Equal(t, json.Valid(body), ok)
		var want, have any
		if json.Unmarshal(body, &want) != nil {
			return
		}
		require.NoError(t, json.Unmarshal(got, &have), "%s", got)
		require.Equal(t, dropAndMarkDecoded(want), have, "%s", body)
	})
}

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

func TestJoinLargeArrayAllocatesOnce(t *testing.T) {
	element := []byte(`{"content":"` + strings.Repeat("x", 1024) + `"}`)
	elements := make([][]byte, 200)
	for i := range elements {
		elements[i] = element
	}
	out := JoinArray(elements)
	got, ok := ScanArray(out)
	if !ok || !reflect.DeepEqual(got, elements) {
		t.Fatal("joined array did not preserve the raw elements")
	}
	if allocs := testing.AllocsPerRun(10, func() { JoinArray(elements) }); allocs != 1 {
		t.Fatalf("JoinArray allocated %g times, want 1", allocs)
	}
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

func TestRustEditorPropagatesPanic(t *testing.T) {
	sentinel := new(int)
	for _, panicOnName := range []bool{false, true} {
		func() {
			defer func() {
				if got := recover(); got != sentinel {
					t.Fatalf("callback panic = %v, want %v", got, sentinel)
				}
			}()
			EditObjects([]byte(`{"a":1}`), func([]byte) bool {
				if panicOnName {
					panic(sentinel)
				}
				return false
			}, func([]byte, []Member) {
				panic(sentinel)
			})
		}()
	}
}

func TestTopReplacementRetainsLayout(t *testing.T) {
	const input = ` { "m" : 0, "list" : [ 1 ], "last" : true } `
	top := scanTopMust(t, input)
	next, ok := top.ReplaceValue("m", []byte("  \"long\" \n"))
	if !ok || string(next.Bytes()) != ` { "m" : "long", "list" : [ 1 ], "last" : true } ` {
		t.Fatalf("ReplaceValue = %q", next.Bytes())
	}
	next, ok = next.ReplaceArray("list", [][]byte{[]byte(`{"a":1e999}`), []byte(" 3 ")})
	if !ok || string(next.Bytes()) != ` { "m" : "long", "list" : [{"a":1e999}, 3 ], "last" : true } ` {
		t.Fatalf("ReplaceArray = %q", next.Bytes())
	}
	fresh := scanTopMust(t, string(next.Bytes()))
	if !reflect.DeepEqual(next.entries, fresh.entries) || next.FitsFloat64() || fresh.FitsFloat64() {
		t.Fatal("replacement layout or number metadata differs from a fresh scan")
	}
	next, ok = next.ReplaceArray("list", nil)
	if !ok || !next.FitsFloat64() || string(top.Bytes()) != input {
		t.Fatal("the wide value should be gone without modifying the original")
	}
	for _, top := range []*Top{nil, scanTopMust(t, `{"x":1,"x":2}`), scanTopMust(t, `{"y":1}`)} {
		if next, ok := top.ReplaceValue("x", []byte("0")); next != nil || ok {
			t.Fatal("ReplaceValue should decline an ambiguous or missing member")
		}
	}
	if _, ok := top.ReplaceValue("m", []byte("1,2")); ok {
		t.Fatal("ReplaceValue accepted invalid JSON")
	}
	if _, ok := top.ReplaceArray("list", [][]byte{nil}); ok {
		t.Fatal("ReplaceArray accepted an invalid element")
	}
}

func TestTopObjectViewsAndEditedNumberMetadata(t *testing.T) {
	top := scanTopMust(t, `{"wide":1e999,"keep":0,"remove":true}`)
	if top.FitsFloat64() || (*Top)(nil).Object() != nil {
		t.Fatal("unexpected object or number status")
	}
	obj := top.Object()
	if obj.Top() != top || len(obj.Edits()) != 0 {
		t.Fatal("opening an object should reuse its scan and preserve the original fields")
	}
	obj.Fields["wide"] = []byte(" 1 \n")
	obj.Fields["added"] = nil
	delete(obj.Fields, "remove")
	updated := top.RewriteTop(obj.Edits()...)
	want := `{"wide":1,"keep":0,"added":null}`
	if string(updated.Bytes()) != want || !updated.FitsFloat64() {
		t.Fatalf("updated body = %q; float64 safe = %v", updated.Bytes(), updated.FitsFloat64())
	}
	if fresh := scanTopMust(t, want); !reflect.DeepEqual(updated.entries, fresh.entries) {
		t.Fatal("edited value spans differ from a fresh scan")
	}
	if old, _ := top.Raw("wide"); string(old) != "1e999" {
		t.Fatal("editing the view changed the original object")
	}
}

func TestTopReplacementChecksEnclosingDepth(t *testing.T) {
	top := scanTopMust(t, `{"x":0}`)
	nested := func(depth int) []byte {
		return []byte(strings.Repeat("[", depth) + "0" + strings.Repeat("]", depth))
	}
	if next, ok := top.ReplaceValue("x", nested(9999)); !ok || !next.FitsFloat64() {
		t.Fatal("replacement at the depth limit should be valid")
	}
	if _, ok := top.ReplaceValue("x", nested(10000)); ok {
		t.Fatal("replacement overflowed the enclosing object's depth limit")
	}
	if next, ok := top.ReplaceArray("x", [][]byte{nested(9998)}); !ok || !next.FitsFloat64() {
		t.Fatal("array replacement at the depth limit should be valid")
	}
	if _, ok := top.ReplaceArray("x", [][]byte{nested(9999)}); ok {
		t.Fatal("array replacement overflowed the enclosing array's depth limit")
	}
}

func TestRustStructDecodeMatchesStdlib(t *testing.T) {
	if !nativeStructCodec {
		t.Skip("Rust codec is unavailable")
	}
	type envelope struct {
		Name  string          `json:"name"`
		Flag  bool            `json:"flag"`
		Count int8            `json:"count"`
		ID    uint64          `json:"id"`
		Rate  float32         `json:"rate"`
		Wide  float64         `json:"wide"`
		Raw   json.RawMessage `json:"raw"`
	}
	cases := []struct {
		raw    string
		native bool
	}{
		{`{"NAME":"héllo\n","flag":true,"count":-128,"id":18446744073709551615,"rate":0.1,"wide":-0,"raw":[ 1, 2 ],"unknown":1e999}`, true},
		{`{"name":null,"flag":null,"count":null,"raw":null}`, true},
		{`{"name":"old","Name":"new"}`, false},
		{`{"\u006eame":"escaped"}`, false},
		{`{"name":"set","count":128,"id":3}`, false},
		{`{"id":18446744073709551616,"rate":1e99}`, false},
		{`{"raw":[1,]}`, false},
		{`null`, false},
	}
	for _, tc := range cases {
		original := envelope{Name: "original", Flag: true, Count: 9, ID: 5}
		got, want := original, original
		raw := []byte(tc.raw)
		if native := unmarshalRustStruct(raw, &got); native != tc.native {
			t.Fatalf("native path for %s = %v, want %v", raw, native, tc.native)
		}
		if !tc.native && !reflect.DeepEqual(got, original) {
			t.Fatalf("fallback changed destination for %s", raw)
		}
		got = original
		gotErr := Unmarshal(raw, &got)
		wantErr := json.Unmarshal(raw, &want)
		if !reflect.DeepEqual(got, want) || !reflect.DeepEqual(gotErr, wantErr) ||
			math.Float64bits(got.Wide) != math.Float64bits(want.Wide) {
			t.Fatalf("decode %s: got %+v (%v), want %+v (%v)", raw, got, gotErr, want, wantErr)
		}
		clear(raw)
		if len(want.Raw) != 0 && !bytes.Equal(got.Raw, want.Raw) {
			t.Fatal("decoded RawMessage aliases the source")
		}
	}
}

func TestRustStructEncodeMatchesStdlib(t *testing.T) {
	if !nativeStructCodec {
		t.Skip("Rust codec is unavailable")
	}
	type envelope struct {
		Text    string `json:"text"`
		Count   int64  `json:"count"`
		ID      uint64 `json:"id"`
		Active  bool   `json:"active"`
		Omitted string `json:"omitted,omitempty"`
		Ignored string `json:"-"`
	}
	value := envelope{Text: "quote \"\\ <>&\t\n\x7f\u2028\u2029 � \xff", Count: math.MinInt64, ID: math.MaxUint64, Ignored: "hidden"}
	for _, input := range []any{value, &value, envelope{Omitted: "included", Active: true}} {
		want, err := json.Marshal(input)
		if err != nil {
			t.Fatal(err)
		}
		got, native := marshalRustStruct(input)
		if !native || !bytes.Equal(got, want) {
			t.Fatalf("encode got %q (native %v), want %q", got, native, want)
		}
	}
}

type structCodecHook struct{ Value int }

func (h *structCodecHook) UnmarshalJSON([]byte) error {
	h.Value = 42
	return nil
}

func (h *structCodecHook) MarshalJSON() ([]byte, error) {
	return []byte(`"custom"`), nil
}

func TestRustStructPreservesCodecHooks(t *testing.T) {
	var hook structCodecHook
	if unmarshalRustStruct([]byte(`{"Value":1}`), &hook) {
		t.Fatal("native decoder bypassed a custom method")
	}
	if err := Unmarshal([]byte(`{"Value":1}`), &hook); err != nil || hook.Value != 42 {
		t.Fatalf("custom decoder = %+v, %v", hook, err)
	}
	if _, native := marshalRustStruct(&hook); native {
		t.Fatal("native encoder bypassed a custom method")
	}
	if out, err := Marshal(&hook); err != nil || string(out) != `"custom"` {
		t.Fatalf("custom encoder = %s, %v", out, err)
	}
}

func FuzzTypedStructAgainstEncodingJSON(f *testing.F) {
	type event struct {
		Type  string          `json:"type"`
		Error json.RawMessage `json:"error"`
		Index int32           `json:"index"`
		Full  uint64          `json:"full"`
		Rate  float32         `json:"rate"`
		Done  bool            `json:"done"`
	}
	for _, seed := range []string{
		`{}`, `null`, `{"type":"response.failed","error":{"code":"oops"}}`,
		`{"TYPE":"first","type":"second","full":18446744073709551615,"rate":-0}`,
		`{"done":true,"type":"\ud83d\ude03","index":2147483648}`,
	} {
		f.Add([]byte(seed))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		initial := event{Type: "preset", Index: 42, Done: true}
		got, want := initial, initial
		gotErr := Unmarshal(data, &got)
		wantErr := json.Unmarshal(data, &want)
		if !reflect.DeepEqual(got, want) || !reflect.DeepEqual(gotErr, wantErr) ||
			math.Float32bits(got.Rate) != math.Float32bits(want.Rate) {
			t.Fatalf("got %+v (%v), want %+v (%v)", got, gotErr, want, wantErr)
		}
	})
}

func BenchmarkTypedEventDecode(b *testing.B) {
	type event struct {
		Type  string          `json:"type"`
		Error json.RawMessage `json:"error"`
		Index int             `json:"index"`
	}
	for _, size := range []int{160, 4096} {
		data := []byte(`{"type":"response.output_text.delta","error":null,"index":1,"delta":"` +
			strings.Repeat("x", size) + `"}`)
		b.Run(fmt.Sprint(size), func(b *testing.B) {
			b.Run("stdlib", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					var dst event
					if err := json.Unmarshal(data, &dst); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("rust", func(b *testing.B) {
				if !nativeStructCodec {
					b.Skip("Rust codec is unavailable")
				}
				b.ReportAllocs()
				for b.Loop() {
					var dst event
					if !unmarshalRustStruct(data, &dst) {
						b.Fatal("Rust path declined the fixture")
					}
				}
			})
		})
	}
}

func TestRustStructPreservesJSONNumber(t *testing.T) {
	type event struct {
		Number json.Number `json:"number"`
	}
	value := event{Number: "18446744073709551615"}
	if got, err := Marshal(value); err != nil || string(got) != `{"number":18446744073709551615}` {
		t.Fatalf("json.Number encoded as %q, %v", got, err)
	}
	if err := Unmarshal([]byte(`{"number":"not a number"}`), &value); err == nil {
		t.Fatal("invalid json.Number was accepted")
	}
}

func BenchmarkTypedEventEncode(b *testing.B) {
	value := struct {
		Type  string `json:"type"`
		Text  string `json:"text,omitempty"`
		Index int    `json:"index"`
		Done  bool   `json:"done"`
	}{Type: "response.output_text.delta", Text: strings.Repeat("x", 160), Index: 42, Done: true}
	b.Run("stdlib", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := json.Marshal(value); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("rust", func(b *testing.B) {
		if !nativeStructCodec {
			b.Skip("Rust codec is unavailable")
		}
		b.ReportAllocs()
		for b.Loop() {
			if _, native := marshalRustStruct(value); !native {
				b.Fatal("Rust path declined the fixture")
			}
		}
	})
}
