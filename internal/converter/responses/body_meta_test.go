package responses

import (
	"bytes"
	"encoding/json"
	"reflect"
	"slices"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

var metaBodies = []string{
	`{"model":"test-gpt","input":"hi"}`,
	`{"model":"test-gpt","input":[{"role":"user","content":[{"type":"input_text","text":"a"}]}],"store":true,"previous_response_id":"resp_1","ttl":30,"metadata":{"a":"b","n":1},"text":{"format":{"type":"json_schema","name":"x","schema":{"type":"object"},"strict":true},"verbosity":"low"}}`,
	`{"model":"test-gpt","input":{"role":"user","content":"x"},"store":"yes","ttl":"30","metadata":[1],"text":{"format":{"type":"bogus"}}}`,
	`{"model":"test-gpt","store":false,"text":{"format":{"type":"text"}},"input":[]}`,
	`{"model":"test-gpt","input":null,"metadata":null}`,
	`{"model":"test-gpt","ttl":1e999,"input":"x"}`,
	`{"model":"test-gpt","input":"x","store":true}`,
	`{"input":"a","input":"b"}`,
	`[1]`,
	`not json`,
	``,
}

var metaEdgeSeeds = []string{
	``, `null`, `[]`, `{`, `{"input":[]`, `{"input":[]} trailing`,
	`{}`,
	`{"model":"m","input":"hi"}`,
	`{"model":"m","input":[{"role":"user","content":"line\nbreak \"quoted\""}]}`,
	`{"model":"m","messages":[{"role":"user","content":"mentions \"input\" in text"}]}`,
	`{"model":"m","input":[],"messages":[]}`,
	`{"model":"m","input":null}`,
	`{"model":"m","tools":[{"name":"t","input_schema":{"properties":{"input":{"type":"string"}}}}],"messages":[]}`,
	`{"input":[1]}`,
	`{"input":[1],"messages":[]}`,
	`{"input":[1],"input":[2],"store":true,"store":false}`,
	`{"input":[],"store":true,"previous_response_id":"resp_1","metadata":{"a":"b","n":1,"z":null},"ttl":3600}`,
	`{"input":[],"store":"yes","previous_response_id":7,"metadata":[1],"ttl":"60"}`,
	`{"input":[],"ttl":12.9,"metadata":{}}`,
	`{"input":[],"metadata":{"a":"1"},"metadata":{"b":"2"}}`,
	`{"input":[],"text":{"format":{"type":"text"},"verbosity":"low"}}`,
	`{"input":[],"text":{"format":{"type":"json_object"}}}`,
	`{"input":[],"text":{"format":{"type":"json_schema","name":"n","schema":{"type":"object"},"strict":true}}}`,
	`{"input":[],"text":{"format":{"type":"json_schema","schema":{}}}}`,
	`{"input":[],"text":{"format":{"type":"bogus"}}}`,
	`{"input":[],"text":"plain"}`,
	`{"input":[],"store":true,"text":null,"metadata":null,"ttl":null}`,
	"{\"input\":[\"\xff\xfe\"],\"store\":true}",
}

func TestResponsesMetaBodyMatchesBytes(t *testing.T) {
	for _, body := range append(slices.Clone(metaBodies), metaEdgeSeeds...) {
		checkMetaBody(t, []byte(body))
	}
}

func FuzzResponsesMetaBody(f *testing.F) {
	for _, body := range append(slices.Clone(metaBodies), metaEdgeSeeds...) {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		checkMetaBody(t, body)
	})
}

// checkMetaBody compares the Body metadata functions on a view of body with their []byte counterparts on the bytes the view holds.
func checkMetaBody(t *testing.T, body []byte) {
	t.Helper()
	b := reqbody.FromBytes(bytes.Clone(body), nil)
	view := b.Bytes()
	var probe any
	if b.Valid() && json.Unmarshal(view, &probe) != nil {
		return
	}
	if got, want := ExtractResponsesMetadataBody(b), ExtractResponsesMetadata(view); !reflect.DeepEqual(got, want) {
		t.Fatalf("ExtractResponsesMetadataBody(%s) = %+v, want %+v", body, got, want)
	}
	if got, want := InputArrayBody(b), ExtractInputArray(view); !bytes.Equal(got, want) {
		t.Fatalf("InputArrayBody(%s) = %s, want %s", body, got, want)
	}
}
