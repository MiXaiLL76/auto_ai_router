package jsonscan

import (
	"encoding/json"
	"testing"
)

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
