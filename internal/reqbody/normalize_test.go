package reqbody

import (
	"bytes"
	"encoding/json/jsontext"
	"reflect"
	"regexp"
	"strings"
	"testing"
)

const fffd = "\uFFFD"

func TestCanonicalize(t *testing.T) {
	cases := []struct {
		name    string
		in      string
		want    string // empty: check semantics only
		anomaly Anomaly
		atLeast bool // anomaly holds at least these flags
	}{
		{"duplicate last wins", `{"b":2,"a":1,"a":3}`, `{"a":3,"b":2}`, DuplicateNames, false},
		{"duplicate three times", `{"a":1,"a":2,"a":3}`, `{"a":3}`, DuplicateNames, false},
		{"duplicate of another kind", `{"a":{"x":1},"b":2,"a":[1]}`, `{"a":[1],"b":2}`, DuplicateNames, false},
		{"duplicates with whitespace", " { \"a\" : 1 , \"b\" : [ 2 ] , \"a\" : 3 } ", `{"a":3,"b":[2]}`, DuplicateNames, false},
		{"two duplicated names", `{"a":1,"b":2,"b":3,"a":4,"c":5}`, `{"a":4,"b":3,"c":5}`, DuplicateNames, false},
		{"duplicates among many", manyWithDuplicate(), "", DuplicateNames, false},
		{"nested duplicate", `{"o":{"x":1,"x":2},"n":[{"y":1,"y":{}}]}`, `{"n":[{"y":{}}],"o":{"x":2}}`, DuplicateNames, false},
		{"escaped name", `{"mod\u0065l":"x"}`, `{"model":"x"}`, EscapedIdent, false},
		{"escaped ident in value", `{"a":"\u0041\n\/\"\\","b":1}`, `{"a":"A\n/\"\\","b":1}`, EscapedIdent, false},
		{"escaped ident nested name", `{"o":{"\u0078":1}}`, `{"o":{"x":1}}`, EscapedIdent, false},
		{"escaped underscore and digit", `{"a":"x\u005fy\u0039"}`, `{"a":"x_y9"}`, EscapedIdent, false},
		{"escaped slash in name", `{"\/a":1,"b":"\/"}`, `{"/a":1,"b":"/"}`, EscapedIdent, false},
		{"escaped unicode name", `{"\u0438\u043c\u044f":1}`, `{"имя":1}`, EscapedIdent, false},
		{"name with needed escapes", `{"a\"b":1,"\\":2,"\u001f":3}`, `{"\u001f":3,"\\":2,"a\"b":1}`, EscapedIdent, false},
		{"escaped name collides", `{"model":"a","mod\u0065l":"b"}`, `{"model":"b"}`, EscapedIdent | DuplicateNames, false},
		{"invalid UTF-8 in value", "{\"a\":\"x\xffy\"}", `{"a":"x` + fffd + `y"}`, InvalidUTF8, false},
		{"invalid UTF-8 nested", "{\"m\":[{\"c\":\"ok \\n\",\"d\":\"\xc3\"}],\"k\":\"\\u00e9 keep\"}",
			`{"k":"é keep","m":[{"c":"ok \n","d":"` + fffd + `"}]}`, InvalidUTF8, false},
		{"invalid UTF-8 in name", "{\"a\xff\":1}", `{"a` + fffd + `":1}`, InvalidUTF8, false},
		{"invalid UTF-8 in nested name", "{\"o\":{\"\xff\":1}}", `{"o":{"` + fffd + `":1}}`, InvalidUTF8, false},
		{"lone high surrogate escape", `{"a":"\ud800x"}`, `{"a":"` + fffd + `x"}`, InvalidUTF8, false},
		{"lone low surrogate escape", `{"a":["\udc00"]}`, `{"a":["` + fffd + `"]}`, InvalidUTF8, false},
		{"reversed surrogate pair", `{"a":"\ude00\ud83d"}`, "", InvalidUTF8, false},
		{"bad string", "{\"a\":\"\\u00e9\\n\xff\",\"b\":\"\\u00e9\"}", `{"a":"é\n` + fffd + `","b":"é"}`, InvalidUTF8, false},
		{"overlong encoding", "{\"a\":\"\xc0\xaf\"}", "", InvalidUTF8, false},
		{"truncated sequence", "{\"a\":\"\xe2\x82\"}", "", InvalidUTF8, false},
		{"UTF-8 encoded surrogate", "{\"a\":\"\xed\xa0\x80\"}", "", InvalidUTF8, false},
		{"invalid names collapse", "{\"\xff\":1,\"\xfe\":2}", `{"` + fffd + `":2}`, InvalidUTF8, true},
		{"all three", "{\"m\\u006fdel\":\"\xff\",\"model\":\"x\xfe\",\"n\":1}", `{"model":"x` + fffd + `","n":1}`, InvalidUTF8 | EscapedIdent | DuplicateNames, false},
		{"numbers keep their digits", `{"a":1,"a":1e999,"b":123456789012345678901234567890,"c":-0.10}`, `{"a":1e999,"b":123456789012345678901234567890,"c":-0.10}`, DuplicateNames, false},
		{"html and separators", `{"a":"<>&","b":"\u2028","b":"x"}`, `{"a":"<>&","b":"x"}`, DuplicateNames, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			buf := []byte(tc.in)
			orig := bytes.Clone(buf)
			lim := NewLimiter(0, nil)
			before := Canonicalized()
			b, err := Read(bytes.NewReader(buf), int64(len(buf)), 1<<20, lim)
			if err != nil {
				t.Fatalf("Read: %v", err)
			}
			if !b.Valid() {
				t.Fatalf("Valid = false")
			}
			if got := b.Anomaly(); got != tc.anomaly && (!tc.atLeast || got&tc.anomaly != tc.anomaly) {
				t.Errorf("Anomaly = %b, want %b", got, tc.anomaly)
			}
			if !b.Edited() || Canonicalized() != before+1 {
				t.Errorf("Edited = %v, Canonicalized +%d", b.Edited(), Canonicalized()-before)
			}
			out := checkOutput(t, b)
			if tc.want != "" && string(out) != tc.want {
				t.Errorf("output\n got %s\nwant %s", out, tc.want)
			}
			if !bytes.Equal(buf, orig) {
				t.Fatalf("input buffer modified")
			}
			if lim.InFlight() != bufCap(b) {
				t.Errorf("InFlight = %d, canonical buffer cap %d", lim.InFlight(), bufCap(b))
			}
			ref, err := decodeV1(buf)
			if err != nil {
				t.Fatalf("encoding/json rejects input: %v", err)
			}
			got, err := decodeV1(out)
			if err != nil {
				t.Fatalf("encoding/json rejects output: %v", err)
			}
			if !reflect.DeepEqual(got, ref) {
				t.Errorf("encoding/json reads\n output %#v\n  input %#v", got, ref)
			}
			again := FromBytes(bytes.Clone(out), nil)
			if out := again.Bytes(); again.Anomaly() != 0 && !strings.Contains(tc.name, "needed escapes") || !bytes.Equal(out, b.Bytes()) {
				t.Errorf("output is not a fixed point: Anomaly %b", again.Anomaly())
			}
			noErr(t, b.Set("added", jsontext.Value("1")))
			noErr(t, b.SetString(names(b)[0], "edited"))
			checkOutput(t, b)
			b.Release()
			if lim.InFlight() != 0 {
				t.Errorf("InFlight = %d after Release", lim.InFlight())
			}
		})
	}
}

func manyWithDuplicate() string {
	in, _ := manyMembers(lookupThreshold * 2)
	return in[:len(in)-1] + `,"k005":"dup"}`
}

func TestNotCanonicalized(t *testing.T) {
	for _, in := range []string{
		`{"a":"\n\/\"\\\t\b\f\r"}`,
		`{"e":"\ud83d\ude00","f":"\uD83D\uDE00"}`,
		`{"a":"\u003c\u003e\u0026","b":"\u0000\u001f\u007f\u0080"}`,
		`{"a":"\\u0041"}`,
		`{"a":"é","b":"\u00e9","c":"\u0040\u005b\u0060\u007b"}`,
		`{"o":{"a\"b":1,"\n":2}}`,
		` {"pretty" : [ 1 , 2 ] } `,
	} {
		buf := []byte(in)
		b := FromBytes(buf, nil)
		if !b.Valid() || b.Anomaly() != 0 || b.Edited() {
			t.Errorf("FromBytes(%s): Valid = %v, Anomaly = %b, Edited = %v", in, b.Valid(), b.Anomaly(), b.Edited())
		}
		if out := b.Bytes(); &out[0] != &buf[0] {
			t.Errorf("FromBytes(%s): Bytes is a copy", in)
		}
	}
}

// guardNeedles are the identifier needles Contains guards rely on after Read.
var guardNeedles = []string{
	`"web_search"`, `"cache_control"`, `"document"`, `"developer"`, `__thought__`, `thought_signature`,
	`best_of`, `use_beam_search`,
}

func TestGuardNeedles(t *testing.T) {
	re := regexp.MustCompile(`^"?[0-9A-Za-z_]+"?$`)
	for _, needle := range guardNeedles {
		if !re.MatchString(needle) {
			t.Errorf("needle %q is not an identifier", needle)
		}
		name := strings.Trim(needle, `"`)
		var escaped strings.Builder
		for _, c := range []byte(name) {
			escaped.WriteString(`\u00`)
			escaped.WriteByte("0123456789abcdef"[c>>4])
			escaped.WriteByte("0123456789abcdef"[c&15])
		}
		b := FromBytes([]byte(`{"`+escaped.String()+`":["`+escaped.String()+`"]}`), nil)
		if !b.Contains(needle) {
			t.Errorf("escaped %q is not found after FromBytes: %s", needle, b.Bytes())
		}
	}
}
