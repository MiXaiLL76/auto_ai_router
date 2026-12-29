package jsonscan

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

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

var findKeyDeclined = []string{``, `{`, `[1,]`, `{"cc":1} x`}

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
	// Repeated names count as in a decode; a number that does not fit is no obstacle.
	for doc, want := range map[string]int{
		`{"cc":1,"cc":2}`:                                             1,
		`{"cc":1,"a":{"cc":3},"cc":2}`:                                2,
		`{"a":{"x":{"cc":1}},"a":{"x":2}}`:                            0,
		`{"a":{"cc":1},"b":{"cc":2},"c":{"cc":3},"a":1,"b":{"cc":4}}`: 2,
		`[{"n":1e999,"cc":1}]`:                                        1,
		realEscapes(`[{"c%u0063":1}]`)[0]:                             1,
		realEscapes(`{"%u0451":{"cc":1},"ё":1}`)[0]:                   0,
	} {
		if got, ok := FindKey([]byte(doc), "cc"); !ok || len(got) != want {
			t.Errorf("FindKey(%s) = %q, %v, want %d values", doc, got, ok, want)
		}
	}
	if got, _ := FindKey([]byte(`{"cc":1,"a":{"cc":3},"cc":2}`), "cc"); string(got[0]) != "3" || string(got[1]) != "2" {
		t.Errorf("the last value of a repeated name counts, got %q", got)
	}
	// Escapes in values are fine.
	for _, doc := range realEscapes(`[{"s":"%u0063c %u001b","cc":"%u0041"}]`) {
		if !assertFindKeyMatchesDecoding(t, []byte(doc), "cc") {
			t.Errorf("FindKey declined an escaped value: %s", doc)
		}
	}
}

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

func TestFindKeyIsLinearInMatches(t *testing.T) {
	var members strings.Builder
	for i := range 200_000 {
		fmt.Fprintf(&members, `,"k%d":{"cc":1}`, i)
	}
	doc := []byte(`{` + members.String()[1:] + members.String() + `}`)
	start := time.Now()
	if got, ok := FindKey(doc, "cc"); !ok || len(got) != 200_000 {
		t.Fatalf("%d values, %v", len(got), ok)
	}
	if spent := time.Since(start); spent > 10*time.Second {
		t.Fatalf("400,000 members took %v", spent)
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
		top, ok := Normalize([]byte(`{"v":` + string(raw) + `}`))
		if !ok || !utf8.ValidString(key) {
			t.Skip()
		}
		value, _ := top.Raw("v")
		var decoded interface{}
		if json.Unmarshal(value, &decoded) != nil {
			return // a number a decode refuses
		}
		assertFindKeyMatchesDecoding(t, value, key)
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

func FuzzScanItemsAgainstEncodingJSON(f *testing.F) {
	for _, doc := range findKeyCases {
		f.Add([]byte(doc))
	}
	for _, doc := range findKeyDeclined {
		f.Add([]byte(doc))
	}
	f.Add([]byte(` [ {"role":"user","content":[{"type":"text"}]}, {"type":"x","output":{},"type":"y"}, 1, {"\u0072ole":"tool"} ] `))
	f.Fuzz(func(t *testing.T, doc []byte) {
		items, ok := ScanItems(doc)
		var want []json.RawMessage
		err := json.Unmarshal(doc, &want)
		if isArray := err == nil && want != nil; ok != isArray {
			t.Fatalf("ScanItems(%q) ok=%v, encoding/json: %v", doc, ok, err)
		}
		if !ok {
			return
		}
		if len(items) != len(want) {
			t.Fatalf("%q: %d items, want %d", doc, len(items), len(want))
		}
		for i, item := range items {
			var fields map[string]json.RawMessage
			_ = json.Unmarshal(want[i], &fields)
			if string(item.Raw) != string(want[i]) {
				t.Fatalf("%q[%d] = %q, want %q", doc, i, item.Raw, want[i])
			}
			for name, got := range map[string][]byte{"role": item.Role(), "type": item.Type(), "content": item.Content(), "output": item.Output()} {
				if string(got) != string(fields[name]) {
					t.Fatalf("%q[%d].%s = %q, want %q", doc, i, name, got, fields[name])
				}
			}
		}
	})
}

func TestTopReplaceValueKeepsTheIndex(t *testing.T) {
	for _, doc := range validDocs {
		top, ok := ScanTop([]byte(doc))
		if !ok {
			continue
		}
		var members map[string]json.RawMessage
		if json.Unmarshal([]byte(doc), &members) != nil {
			continue
		}
		for name := range members {
			next, ok := top.ReplaceValue(name, []byte(`{"replaced":[1,2,3]}`))
			if !ok {
				continue
			}
			fresh, ok := ScanTop(next.Bytes())
			if !ok {
				t.Fatalf("ReplaceValue(%q, %q) made an invalid body %q", doc, name, next.Bytes())
			}
			for other := range members {
				got, _ := next.Raw(other)
				want, _ := fresh.Raw(other)
				if string(got) != string(want) {
					t.Fatalf("%q after replacing %q: %q = %q, want %q", doc, name, other, got, want)
				}
			}
		}
	}
}
