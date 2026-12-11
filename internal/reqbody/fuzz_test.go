package reqbody

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"io"
	"reflect"
	"slices"
	"strconv"
	"testing"
)

var fuzzValues = []string{`1`, `"s"`, `{"k":[1,2,{"z":null}]}`, ` true `, `"\u00e9\n"`, `[]`, `-0.5e3`, `null`}

var fuzzNames = []string{"a", "model", "x\"y", "é", ""}

var fuzzDocs = []string{
	`{"a":1,"b":2,"a":3}`, `{"mod\u0065l":"x","model":1}`, `{"a":"\u0041","b":"\u003c"}`,
	"{\"a\":\"x\xffy\",\"\xfe\":[\"\\ud800\"]}", "{\"\xff\":1}", `{"a":"\ude00\ud83d"}`, `{"a":["\udc00"]}`,
	`{"o":{"x":1,"x":2}}`, `{"n":[{"y":1,"y":{}}]}`, `{"a":1e999,"b":-0.10}`,
	`{"a":"\\u0041"}`, `{"a":"\\\u0041"}`, `{"a\"b":1,"\\":2}`,
	`[]`, `null`, `1`, `{"a":1}x`, `{"a":1} {"b":2}`, `{"a":01}`, "", " ",
}

// chunkReader returns at most n bytes per Read.
type chunkReader struct {
	data []byte
	n    int
}

func (r *chunkReader) Read(p []byte) (int, error) {
	if len(r.data) == 0 {
		return 0, io.EOF
	}
	n := copy(p[:min(len(p), r.n)], r.data)
	r.data = r.data[n:]
	return n, nil
}

// FuzzRead checks Read against encoding/json: the same object, and the client bytes unless the body is rare.
func FuzzRead(f *testing.F) {
	for _, tc := range indexCases {
		f.Add([]byte(tc.in), uint8(0x10))
	}
	for _, in := range fuzzDocs {
		f.Add([]byte(in), uint8(0x10))
		f.Add([]byte(in), uint8(0x2b))
	}
	f.Fuzz(func(t *testing.T, doc []byte, mode uint8) {
		cl := int64(len(doc))
		if mode&1 == 1 {
			cl = -1
		}
		maxBytes := max(0, int64(len(doc))+int64(mode>>4&3)-1)
		lim := NewLimiter(0, nil)
		b, err := Read(&chunkReader{data: doc, n: int(mode>>1&7) + 1}, cl, maxBytes, lim)
		if int64(len(doc)) > maxBytes {
			if !errors.Is(err, ErrTooLarge) || lim.InFlight() != 0 {
				t.Fatalf("Read over max = %v, InFlight %d", err, lim.InFlight())
			}
			return
		}
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if lim.InFlight() != bufCap(b) {
			t.Fatalf("InFlight = %d, buffer cap %d", lim.InFlight(), bufCap(b))
		}
		ref, refErr := decodeV1(doc)
		out := b.Bytes()
		if !b.Valid() {
			if refErr == nil && ref != nil {
				t.Fatalf("Read rejects a body encoding/json reads")
			}
			if !bytes.Equal(out, doc) || b.Anomaly() != 0 || b.Edited() {
				t.Fatalf("invalid body: bytes kept %v, Anomaly %b, Edited %v", bytes.Equal(out, doc), b.Anomaly(), b.Edited())
			}
		} else {
			if refErr != nil || ref == nil {
				t.Fatalf("Read accepts a body encoding/json rejects: %v", refErr)
			}
			if got, err := decodeV1(out); err != nil || !reflect.DeepEqual(got, ref) {
				t.Fatalf("body reads %#v, %v\n want %#v", got, err, ref)
			}
			if len(names(b)) != len(ref) {
				t.Fatalf("names %q, encoding/json sees %d members", names(b), len(ref))
			}
			if b.Anomaly() == 0 {
				if !bytes.Equal(out, doc) || b.Edited() {
					t.Fatalf("body without anomaly changed its bytes")
				}
				var raw map[string]json.RawMessage
				if err := json.Unmarshal(doc, &raw); err != nil {
					t.Fatalf("encoding/json raw map: %v", err)
				}
				for name, want := range raw {
					if got, ok := b.Field(name); !ok || !bytes.Equal(got, want) {
						t.Fatalf("Field(%q) = %q, %v; encoding/json raw %q", name, got, ok, want)
					}
				}
			} else {
				if !b.Edited() || hasIdentEscape(out) {
					t.Fatalf("rare body: Edited %v, identifier escapes left %v", b.Edited(), hasIdentEscape(out))
				}
				again := FromBytes(bytes.Clone(out), nil)
				if !bytes.Equal(again.Bytes(), out) || again.Anomaly()&^EscapedIdent != 0 {
					t.Fatalf("canonical form is not a fixed point: Anomaly %b", again.Anomaly())
				}
			}
		}
		b.Release()
		if lim.InFlight() != 0 {
			t.Fatalf("InFlight = %d after Release", lim.InFlight())
		}
	})
}

// FuzzEdits checks edit sequences on a body against the same operations on a map.
func FuzzEdits(f *testing.F) {
	for _, tc := range indexCases {
		f.Add([]byte(tc.in), []byte{0, 1, 4, 0, 2, 2, 5, 9, 6, 3})
	}
	for _, in := range fuzzDocs {
		f.Add([]byte(in), []byte{3, 1, 0, 5, 4, 0, 1, 6, 5, 12, 6, 40})
	}
	f.Fuzz(func(t *testing.T, doc, ops []byte) {
		b := FromBytes(bytes.Clone(doc), nil)
		if !b.Valid() {
			return
		}
		ref, err := decodeV1(b.Bytes())
		if err != nil {
			t.Fatalf("encoding/json rejects a valid body: %v", err)
		}
		order := names(b)
		pool := append(slices.Clone(order), fuzzNames...)
		set := func(name string, v any) {
			if _, ok := ref[name]; !ok {
				order = append(order, name)
			}
			ref[name] = v
		}
		del := func(name string) {
			delete(ref, name)
			order = slices.DeleteFunc(order, func(s string) bool { return s == name })
		}
		for i := 0; i+1 < len(ops); i += 2 {
			arg := int(ops[i+1])
			name := pool[arg%len(pool)]
			val := fuzzValues[arg%len(fuzzValues)]
			switch ops[i] % 7 {
			case 0:
				noErr(t, b.Set(name, jsontext.Value(val)))
				set(name, decodeValue(t, val))
			case 1:
				noErr(t, b.SetString(name, val))
				set(name, val)
			case 2:
				val = strconv.Itoa(arg - 128)
				noErr(t, b.Set(name, jsontext.Value(val)))
				set(name, decodeValue(t, val))
			case 3:
				b.Delete(name)
				del(name)
			case 4:
				before := bytes.Clone(b.Bytes())
				c := b.Clone()
				noErr(t, c.SetString(name, "clone"))
				if !bytes.Equal(b.Bytes(), before) {
					t.Fatalf("an edit of a clone changed the original")
				}
				if arg&1 == 1 {
					b = c
					set(name, "clone")
				}
			case 5:
				other := pool[arg/7%len(pool)]
				declared := []string{name, other}
				v := decodeValue(t, val)
				noErr(t, b.Apply(declared, func(sub []byte) ([]byte, error) {
					m, err := decodeV1(sub)
					if err != nil {
						t.Fatalf("subset %q: %v", sub, err)
					}
					want := map[string]any{}
					for _, n := range declared {
						if x, ok := ref[n]; ok {
							want[n] = x
						}
					}
					if !reflect.DeepEqual(m, want) {
						t.Fatalf("subset %q reads %#v, want %#v", sub, m, want)
					}
					m[name] = v
					if other != name {
						delete(m, other)
					}
					return json.Marshal(m)
				}))
				set(name, v)
				if other != name {
					del(other)
				}
			case 6:
				out := b.Bytes()
				if len(out) > 0 {
					s := arg % len(out)
					if needle := out[s:min(len(out), s+1+arg%64)]; !b.Contains(string(needle)) {
						t.Fatalf("Contains(%q) = false in %q", needle, out)
					}
				}
				for _, needle := range []string{`"model"`, `"a"`, `1,`, `}`, `":"`} {
					if b.Contains(needle) != bytes.Contains(out, []byte(needle)) {
						t.Fatalf("Contains(%q) disagrees with %q", needle, out)
					}
				}
			}
		}
		out := checkOutput(t, b)
		got, err := decodeV1(out)
		if err != nil {
			t.Fatalf("encoding/json rejects output %q: %v", out, err)
		}
		if !reflect.DeepEqual(got, ref) {
			t.Fatalf("output %q\n reads %#v\n want %#v", out, got, ref)
		}
		if !slices.Equal(names(b), order) {
			t.Fatalf("names = %q, want %q", names(b), order)
		}
		b.Release()
		if !debugRelease {
			if _, err := b.Reader(); !errors.Is(err, ErrReleased) {
				t.Fatalf("Reader after Release = %v", err)
			}
		}
	})
}

func decodeValue(t *testing.T, raw string) any {
	t.Helper()
	var v any
	dec := json.NewDecoder(bytes.NewReader([]byte(raw)))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		t.Fatalf("reference value %q: %v", raw, err)
	}
	return v
}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}
