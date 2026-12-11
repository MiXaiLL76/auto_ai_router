package jsonscan

import (
	"bytes"
	"encoding/json"
	"reflect"
	"testing"
)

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
