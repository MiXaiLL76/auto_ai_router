package responses

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"reflect"
	"regexp"
	"testing"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

var codexSeeds = []string{
	``, `null`, `[]`, `{`, `{"input":[}`, `{} x`, `{}`,
	`{"model":"openai/gpt-5","input":"hi"}`, `{"model":"openai/gpt-5","input":null}`, `{"model":"openai/gpt-5","input":7}`,
	`{"model":"openai/gpt-5","input":"hi","store":true,"metadata":{"a":"b"},"ttl":60,"previous_response_id":"resp_1"}`,
	`{"model":"openai/gpt-5","input":"hi","store":null,"metadata":null,"ttl":null,"previous_response_id":null}`,
	`{"model":"openai/gpt-5","input":{"role":"user","content":"single"}}`,
	`{"model":"openai/gpt-5","input":{"type":"compaction","encrypted_content":"sum"}}`,
	`{"model":"openai/gpt-5","input":{"type":"compaction"}}`,
	`{"model":"openai/gpt-5","input":{"type":"reasoning","id":"rs_1"}}`,
	`{"model":"openai/gpt-5","input":[]}`,
	`{"model":"openai/gpt-5","input":[{"role":"user","content":"a"},"plain string",7,null,[1,2]]}`,
	`{"model":"openai/gpt-5","input":[{"type":"compaction","id":"c1","encrypted_content":"summary"},{"type":"compaction","id":"c2"},{"type":"compaction","encrypted_content":""},{"type":"compaction","encrypted_content":5}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","id":"r1","summary":[{"type":"summary_text","text":"s"}]},{"type":"reasoning","id":"r2","summary":[]},{"type":"reasoning","id":"r3","summary":"not a list","encrypted_content":"e"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","id":"r1","summary":[{"type":"summary_text","text":"s"}]},{"type":"reasoning","id":"r2","summary":[]}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","id":"r1","content":[{"type":"reasoning_text","text":"t1"},{"type":"reasoning_text","text":""},"x",{"text":"t2"}]}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","id":"r1","content":[{"type":"reasoning_text","text":""}],"encrypted_content":"enc"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","id":"r1","content":[]},{"type":"reasoning","id":"r2","encrypted_content":""},{"type":"reasoning","id":"r3","encrypted_content":7},{"type":"reasoning"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","id":"r1","summary":null,"content":"text","encrypted_content":"enc"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"function_call_output","call_id":"c","output":"the word reasoning and compaction in tool output"},{"type":"message","role":"user","content":[{"type":"input_text","text":"reasoning"}]}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"function_call_output","call_id":"c","output":"\"reasoning\" \"compaction\""},{"type":"message","summary":"x","content":"reasoning"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","id":"r1"},{"type":"compaction","encrypted_content":"s"},{"type":"compaction","encrypted_content":"s2"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"message","content":"café"},{"type":"reasoning","encrypted_content":"e"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"message","type":"compaction","encrypted_content":"dup"},{"type":"compaction","type":"message","encrypted_content":"dup2"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","summary":"a","summary":[],"encrypted_content":"e"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","summary":[],"summary":"a","encrypted_content":"e"}]}`,
	`{"model":"openai/gpt-5","input":[{"type":7,"summary":"a"},{"type":["reasoning"]},{"type":{"x":"compaction"}}]}`,
	`{"model":"openai/gpt-5","input":"a","input":[{"type":"compaction","encrypted_content":"last wins"}]}`,
	`{"model":"openai/gpt-5","input":"hi","instructions":"plain"}`, `{"model":"openai/gpt-5","input":"hi","instructions":null}`,
	`{"model":"openai/gpt-5","input":"hi","instructions":[{"role":"system","content":"a"},{"role":"developer","content":"b"}]}`,
	`{"model":"openai/gpt-5","input":"hi","instructions":[{"content":""},{"content":7},"x",{"other":1}]}`, `{"model":"openai/gpt-5","input":"hi","instructions":[]}`,
	`{"model":"test-gpt","input":"hi","reasoning":{"effort":"none"}}`, `{"model":"test-gpt","input":"hi","reasoning":{"effort":"low"}}`,
	`{"model":"openai/gpt-5.1","input":"hi","reasoning":{"effort":"none"}}`, `{"input":"hi","reasoning":{"effort":"none"}}`, `{"model":7,"input":"hi","reasoning":{"effort":"none","summary":"auto"}}`,
	`{"model":"test-gpt","input":"hi","reasoning":"none"}`, `{"model":"test-gpt","input":"hi","reasoning":null}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[]}`, `{"model":"openai/gpt-5","input":"hi","tools":[],"tool_choice":"auto"}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[],"tool_choice":"auto","additional_tools":[{"type":"web_search"}]}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[],"tool_choice":"auto","additional_tools":[]}`, `{"model":"openai/gpt-5","input":"hi","tools":null,"tool_choice":"auto"}`,
	`{"model":"openai/gpt-5","input":"hi","tools":"x","tool_choice":"auto"}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[{"type":"function","name":"flat","parameters":{"type":"object"}}]}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[{"type":"function","function":{"name":"nested","description":"d","parameters":{"type":"object"}},"strict":true}]}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[{"type":"function","name":"outer","function":{"name":"inner"}},{"type":"web_search"},"str",{"type":"function","function":"notobj"},{"type":"custom","function":{"name":"n"}}]}`,
	`{"model":"openai/gpt-5","input":[{"role":"user","content":"x"}],"stream":true,"seed":12345678901234567890,"temperature":1.0,"top_p":0.10}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","encrypted_content":"e"}],"store":false,"store":true,"model":"test-gpt","reasoning":{"effort":"none"}}`,
	"{\n \"model\" : \"openai/gpt-5\" ,\n \"input\" : [ { \"type\" : \"message\" , \"content\" : \"a  <b> & c\" } , { \"type\" : \"reasoning\" , \"summary\" : [ ] } ] ,\n \"store\" : false , \"tools\" : [ { \"type\" : \"function\" , \"function\" : { \"name\" : \"f\" } } ] }",
	`{"model":"openai/gpt-5","input":[{"type":"compaction","encrypted_content":"escaped"}],"store":true}`,
	"{\"model\":\"openai/gpt-5\",\"input\":[{\"type\":\"message\",\"content\":\"\xff\xfe\"},{\"type\":\"reasoning\"}],\"metadata\":{\"k\":\"\xff\"}}",
}

func TestCodexInputNeedsWork(t *testing.T) {
	cases := []struct {
		body string
		want bool
	}{
		{`{"input":"hi"}`, false},
		{`{"input":null}`, false},
		{`{"input":7}`, false},
		{`{"model":"m"}`, false},
		{`{"input":{"role":"user","content":"single"}}`, true},
		{`{"input":[]}`, false},
		{`{"input":[{"type":"message","content":"reasoning"}]}`, false},
		{`{"input":[{"type":"message","content":"\"reasoning\" \"compaction\""}]}`, false},
		{`{"input":[{"type":"compaction"}]}`, true},
		{`{"input":[{"type":"reasoning","summary":[]}]}`, false},
		{`{"input":[{"type":"reasoning","summary":[{"type":"summary_text","text":"s"}]},{"type":"message"}]}`, false},
		{`{"input":[{"type":"reasoning"}]}`, true},
		{`{"input":[{"type":"reasoning","summary":null}]}`, true},
		{`{"input":[{"type":"reasoning","summary":"text"}]}`, true},
		{`{"input":[{"type":"reasoning","summary":[],"summary":"a"}]}`, true},
		{`{"input":[{"type":"reasoning","summary":"a","summary":[]}]}`, false},
		{`{"input":[{"type":"message","type":"compaction"}]}`, true},
		{`{"input":[{"type":"compaction","type":"message"}]}`, false},
		{`{"input":[{"type":"reasoning","type":7}]}`, false},
		{`{"input":["reasoning",["compaction"],{"x":{"type":"compaction"}}]}`, false},
		{`{"input":[{"summary":"x","type":"reasoning"}]}`, true},
		{`{"input":[{"type":"compaction"}]}`, true},
	}
	for _, c := range cases {
		b := reqbody.FromBytes([]byte(c.body), nil)
		if got := codexInputNeedsWork(b); got != c.want {
			t.Errorf("codexInputNeedsWork(%s) = %v, want %v", c.body, got, c.want)
		}
	}
}

func TestCodexGuardNeedles(t *testing.T) {
	ident := regexp.MustCompile(`^"?[0-9A-Za-z_]+"?$`)
	for _, needle := range []string{compactionNeedle, reasoningNeedle} {
		if !ident.MatchString(needle) {
			t.Errorf("guard needle %q is not an identifier", needle)
		}
	}
}

func TestPrepareCodexPassthroughBodyMatchesBytes(t *testing.T) {
	for _, body := range codexSeeds {
		assertCodexMatchesBytes(t, []byte(body))
	}
}

// An input left out of the edit is one PrepareCodexPassthrough keeps as it is.
func TestCodexInputLeftOutIsKept(t *testing.T) {
	for _, body := range codexSeeds {
		b := reqbody.FromBytes([]byte(body), nil)
		input, ok := b.Field("input")
		if !ok || codexInputNeedsWork(b) {
			continue
		}
		in := append(append([]byte(`{"input":`), input...), '}')
		out := PrepareCodexPassthrough(bytes.Clone(in), true)
		if c := codexJSONClass(in, out); c == 'X' {
			t.Errorf("input changed although codexInputNeedsWork is false:\n in %s\nout %s", in, out)
		}
	}
}

func TestPrepareCodexPassthroughBodyNoFlatten(t *testing.T) {
	body := []byte(`{"model":"openai/gpt-5","input":[{"type":"message","content":"hi"},{"type":"reasoning","summary":[]},{"type":"compaction","encrypted_content":"s"}],"store":true,"tools":[]}`)
	b := reqbody.FromBytes(body, nil)
	if err := b.SetString("model", "openai/gpt-5.1"); err != nil {
		t.Fatal(err)
	}
	before := reqbody.Flattens()
	if err := PrepareCodexPassthroughBody(b, true); err != nil {
		t.Fatal(err)
	}
	if n := reqbody.Flattens() - before; n != 0 {
		t.Fatalf("PrepareCodexPassthroughBody flattened %d times", n)
	}
}

func FuzzPrepareCodexPassthroughBody(f *testing.F) {
	for _, body := range codexSeeds {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		var raw map[string]json.RawMessage
		var full map[string]any
		if json.Unmarshal(body, &raw) == nil && json.Unmarshal(body, &full) != nil {
			t.Skip()
		}
		assertCodexMatchesBytes(t, body)
	})
}

func assertCodexMatchesBytes(t testing.TB, body []byte) {
	t.Helper()
	in := bytes.Clone(reqbody.FromBytes(bytes.Clone(body), nil).Bytes())
	for _, prev := range []bool{false, true} {
		want := PrepareCodexPassthrough(bytes.Clone(in), prev)
		b := reqbody.FromBytes(bytes.Clone(in), nil)
		if err := PrepareCodexPassthroughBody(b, prev); err != nil {
			t.Fatalf("PrepareCodexPassthroughBody(prev=%v): %v\n for %.400q", prev, err, in)
		}
		if got := b.Bytes(); codexJSONClass(want, got) == 'X' {
			t.Fatalf("PrepareCodexPassthroughBody(prev=%v)\n got %.600q\nwant %.600q\n for %.400q", prev, got, want, in)
		}

		edited := reqbody.FromBytes(bytes.Clone(in), nil)
		if !edited.Valid() || edited.SetString("model", "openai/gpt-5.1") != nil {
			continue
		}
		ref := bytes.Clone(edited.Clone().Bytes())
		want = PrepareCodexPassthrough(ref, prev)
		if err := PrepareCodexPassthroughBody(edited, prev); err != nil {
			t.Fatalf("PrepareCodexPassthroughBody(prev=%v) on an edited view: %v", prev, err)
		}
		if got := edited.Bytes(); codexJSONClass(want, got) == 'X' {
			t.Fatalf("PrepareCodexPassthroughBody(prev=%v) on an edited view\n got %.600q\nwant %.600q\n for %.400q", prev, got, want, ref)
		}
	}
}

// codexJSONClass is S for equal bytes, L for equal JSON, N for JSON equal up to float64 rounding, X otherwise.
func codexJSONClass(want, got []byte) byte {
	switch {
	case bytes.Equal(want, got):
		return 'S'
	case utf8.Valid(want) != utf8.Valid(got):
		return 'X'
	case codexSameJSON(want, got, true):
		return 'L'
	case codexSameJSON(want, got, false):
		return 'N'
	}
	return 'X'
}

func codexSameJSON(a, b []byte, useNumber bool) bool {
	av, aerr := codexDecode(a, useNumber)
	bv, berr := codexDecode(b, useNumber)
	return aerr == nil && berr == nil && reflect.DeepEqual(av, bv)
}

func codexDecode(data []byte, useNumber bool) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	if useNumber {
		dec.UseNumber()
	}
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("trailing data")
	}
	return v, nil
}
