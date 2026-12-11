package anthropic

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

var passthroughSeeds = []string{
	``, `null`, `[]`, `{`, `{"model":"m"`, `{} x`, `{}`,
	`{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":"hi"}]}`,
	`{"model":"m","max_tokens":1024,"temperature":0.3,"top_p":0.9,"top_k":40,"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":2000},"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":20000},"temperature":0.2,"messages":[]}`,
	`{"model":"m","max_tokens":64000,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"adaptive"},"output_config":{"format":{"type":"json_schema"}},"anthropic_beta":["a","b"],"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"disabled"},"messages":[]}`, `{"model":"m","max_tokens":1024,"thinking":{"type":"between_tools"},"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"between_tools"},"output_config":{"effort":"max"},"messages":[]}`,
	`{"model":"m","thinking":{"type":"enabled","budget_tokens":1024},"messages":[]}`, `{"model":"m","max_tokens":"lots","thinking":{"type":"enabled","budget_tokens":1024},"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":"enabled","messages":[]}`, `{"model":"m","max_tokens":1024,"thinking":null,"messages":[]}`, `{"model":"m","max_tokens":1024,"thinking":{"type":"weird"},"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"enabled"},"output_config":"x","anthropic_beta":"single-beta","messages":[]}`,
	`{"model":"m","max_tokens":1024,"output_config":{"effort":"low"},"messages":[]}`, `{"model":"m","max_tokens":1024,"anthropic_beta":[1,"x"," y ",""],"thinking":{"type":"adaptive"},"messages":[]}`,
	`{"model":"m","max_tokens":1024,"anthropic_beta":[" ",""],"messages":[]}`, `{"model":"m","anthropic_beta":7,"messages":[]}`, `{"model":"m","anthropic_beta":null,"messages":[]}`,
	`{"model":"m","max_tokens":1024,"temperature":null,"top_p":null,"thinking":{"type":"enabled","budget_tokens":5000,"extra":true},"messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"disabled"},"thinking":{"type":"enabled","budget_tokens":3000},"max_tokens":2048,"messages":[]}`,
	"{\n \"model\" : \"m\" , \"max_tokens\" : 4096 , \"thinking\" : { \"type\" : \"enabled\" , \"budget_tokens\" : 2048 } ,\n \"messages\" : [ { \"role\" : \"user\" , \"content\" : \"<a> & b\" } ] , \"seed\" : 12345678901234567890 , \"stream\" : true }",
	"{\"model\":\"m\",\"max_tokens\":10,\"thinking\":{\"type\":\"adaptive\"},\"messages\":[{\"role\":\"user\",\"content\":\"\xff\xfe\"}]}",
	`{"model":"m","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":4000},"temperature":0.5,"messages":[]}`,
	`{"system":"s","messages":[{"role":"user","content":"u1"},{"role":"assistant","content":"a1"},{"role":"user","content":"u2"}],"anthropic_beta":["x"]}`,
	`{"tools":[{"name":"t"}],"tool_choice":"required"}`, `{"tools":[{"name":"t"}],"tool_choice":"auto"}`, `{"tools":[],"tool_choice":"required"}`,
	`{"tools":[{"name":"t"}],"tool_choice":{"type":"any"}}`, `{"tools":[{"name":"t"}],"tool_choice":{"type":"tool","name":"t"}}`,
	`{"tools":[{"name":"t"}],"tool_choice":{"type":"allowed_tools","mode":"any"}}`, `{"tools":[{"name":"t"}],"tool_choice":{"type":"function","function":{"name":"f"}}}`,
	`{"tools":[{"name":"t"}],"tool_choice":{"type":"function","name":"f"}}`, `{"tools":[{"name":"t"}],"tool_choice":{"type":"web_search_preview"}}`,
	`{"tools":[{"name":"t"}],"tool_choice":"auto","extra_body":{"tool_choice":{"type":"tool","name":"t"}}}`, `{"tools":"x","tool_choice":"required"}`,
	`{"tools":[{"name":"t"}],"extra_body":"x","tool_choice":"required"}`,
	`{"thinking":{"type":"disabled"}}`, `{"thinking":{"type":"adaptive","effort":"bogus"}}`, `{"thinking":{"type":"enabled","budget_tokens":100}}`,
	`{"reasoning_effort":"none"}`, `{"reasoning_effort":"minimal"}`, `{"reasoning":{"effort":"minimal"}}`, `{"reasoning":{"effort":"none"}}`,
	`{"output_config":{"effort":"max"}}`, `{"output_config":{"effort":"none"}}`, `{"output_config":{"effort":"minimal"}}`,
	`{"extra_body":{"thinking":{"type":"enabled","budget_tokens":100},"reasoning":{"effort":"low"}}}`, `{"extra_body":{"reasoning":{"effort":"none"}}}`,
}

var passthroughModels = []struct {
	model string
	real  bool
}{
	{"test-claude-sonnet-4-5", true}, {"test-claude-sonnet-5-5", true}, {"test-claude-opus-4-7", true}, {"test-claude-haiku-5-5", false},
	{"test-claude", true}, {"test-model", false}, {"", false},
}

var validatorModels = []string{"test-claude-sonnet-5-5", "test-claude-opus-5-5", "test-minimax-m4", "test-claude"}

func TestNormalizeMessagesForPassthroughBodyMatchesBytes(t *testing.T) {
	for _, body := range passthroughSeeds {
		assertNormalizeMatchesBytes(t, []byte(body))
	}
}

func TestExtractBetaHeaderBodyMatchesBytes(t *testing.T) {
	for _, body := range passthroughSeeds {
		assertExtractBetaMatchesBytes(t, []byte(body))
	}
}

func TestValidateBodyMatchesBytes(t *testing.T) {
	for _, body := range passthroughSeeds {
		assertValidatorsMatchBytes(t, []byte(body))
	}
}

func TestPassthroughBodyNoFlatten(t *testing.T) {
	body := []byte(`{"model":"m","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":2000},"temperature":0.3,"anthropic_beta":["x"],"tools":[{"name":"t"}],"tool_choice":"required","messages":[{"role":"user","content":"hi"}]}`)
	b := reqbody.FromBytes(body, nil)
	if err := b.SetString("model", "test-claude-opus-4-7"); err != nil {
		t.Fatal(err)
	}
	before := reqbody.Flattens()
	if err := NormalizeMessagesForPassthroughBody(b, "test-claude-opus-4-7", true); err != nil {
		t.Fatal(err)
	}
	if betas := ExtractBetaHeaderBody(b); len(betas) == 0 {
		t.Fatal("no betas")
	}
	_ = ValidateToolChoiceBody(b, "test-claude-sonnet-5-5", MessagesAPI)
	_ = ValidateThinkingControlsBody(b, "test-minimax-m4", MessagesAPI)
	if n := reqbody.Flattens() - before; n != 0 {
		t.Fatalf("passthrough *Body functions flattened %d times", n)
	}
	if b.Has("anthropic_beta") {
		t.Fatal("anthropic_beta left in the body")
	}
}

func FuzzPassthroughBody(f *testing.F) {
	for _, body := range passthroughSeeds {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		var raw map[string]json.RawMessage
		var full map[string]any
		if json.Unmarshal(body, &raw) == nil && json.Unmarshal(body, &full) != nil {
			t.Skip()
		}
		assertNormalizeMatchesBytes(t, body)
		assertExtractBetaMatchesBytes(t, body)
		if !hasCaseVariantName(body, toolChoiceFields, thinkingControlsFields) {
			assertValidatorsMatchBytes(t, body)
		}
	})
}

// canonicalInput is body as Read hands it out.
func canonicalInput(body []byte) []byte {
	return bytes.Clone(reqbody.FromBytes(bytes.Clone(body), nil).Bytes())
}

// editedView is a view of in with a model edit, and the bytes it sends; nil for a body that takes no edit.
func editedView(in []byte) (*reqbody.Body, []byte) {
	b := reqbody.FromBytes(bytes.Clone(in), nil)
	if !b.Valid() || b.SetString("model", "test-edited") != nil {
		return nil, nil
	}
	return b, bytes.Clone(b.Clone().Bytes())
}

func assertNormalizeMatchesBytes(t testing.TB, body []byte) {
	t.Helper()
	in := canonicalInput(body)
	for _, m := range passthroughModels {
		check := func(b *reqbody.Body, ref []byte) {
			t.Helper()
			want, wantErr, wantPanic := normalizeBytes(ref, m.model, m.real)
			gotErr, gotPanic := normalizeBody(b, m.model, m.real)
			if gotPanic != wantPanic {
				t.Fatalf("NormalizeMessagesForPassthroughBody(%q, %v): panicked=%v, []byte panicked=%v\n for %.400q", m.model, m.real, gotPanic, wantPanic, ref)
			}
			if gotPanic {
				return
			}
			if errText(gotErr) != errText(wantErr) {
				t.Fatalf("NormalizeMessagesForPassthroughBody(%q, %v): error %v, []byte %v\n for %.400q", m.model, m.real, gotErr, wantErr, ref)
			}
			if wantErr != nil {
				return
			}
			if got := b.Bytes(); passthroughJSONClass(want, got) == 'X' {
				t.Fatalf("NormalizeMessagesForPassthroughBody(%q, %v)\n got %.600q\nwant %.600q\n for %.400q", m.model, m.real, got, want, ref)
			}
		}
		check(reqbody.FromBytes(bytes.Clone(in), nil), in)
		if b, ref := editedView(in); b != nil {
			check(b, ref)
		}
	}
}

func normalizeBytes(body []byte, model string, real bool) (out []byte, err error, panicked bool) {
	defer func() {
		if recover() != nil {
			panicked = true
		}
	}()
	out, err = NormalizeMessagesForPassthrough(bytes.Clone(body), model, real)
	return out, err, false
}

func normalizeBody(b *reqbody.Body, model string, real bool) (err error, panicked bool) {
	defer func() {
		if recover() != nil {
			panicked = true
		}
	}()
	return NormalizeMessagesForPassthroughBody(b, model, real), false
}

func assertExtractBetaMatchesBytes(t testing.TB, body []byte) {
	t.Helper()
	in := canonicalInput(body)
	check := func(b *reqbody.Body, ref []byte) {
		t.Helper()
		want, wantBetas := ExtractBetaHeader(bytes.Clone(ref))
		gotBetas := ExtractBetaHeaderBody(b)
		if fmt.Sprintf("%q", gotBetas) != fmt.Sprintf("%q", wantBetas) {
			t.Fatalf("ExtractBetaHeaderBody: betas %q, []byte %q\n for %.400q", gotBetas, wantBetas, ref)
		}
		if got := b.Bytes(); passthroughJSONClass(want, got) == 'X' {
			t.Fatalf("ExtractBetaHeaderBody\n got %.600q\nwant %.600q\n for %.400q", got, want, ref)
		}
	}
	check(reqbody.FromBytes(bytes.Clone(in), nil), in)
	if b, ref := editedView(in); b != nil {
		check(b, ref)
	}
}

func assertValidatorsMatchBytes(t testing.TB, body []byte) {
	t.Helper()
	in := canonicalInput(body)
	b := reqbody.FromBytes(bytes.Clone(in), nil)
	for _, model := range validatorModels {
		for _, api := range []RequestAPI{ChatAPI, MessagesAPI, ResponsesAPI} {
			if got, want := ValidateToolChoiceBody(b, model, api), ValidateToolChoice(in, model, api); errText(got) != errText(want) {
				t.Fatalf("ValidateToolChoiceBody(%q, %d): %v, []byte %v\n for %.400q", model, api, got, want, in)
			}
			if got, want := ValidateThinkingControlsBody(b, model, api), ValidateThinkingControls(in, model, api); errText(got) != errText(want) {
				t.Fatalf("ValidateThinkingControlsBody(%q, %d): %v, []byte %v\n for %.400q", model, api, got, want, in)
			}
		}
	}
}

// hasCaseVariantName reports whether body has a top-level name that differs from one of names only in case.
func hasCaseVariantName(body []byte, lists ...[]string) bool {
	var top map[string]json.RawMessage
	if json.Unmarshal(body, &top) != nil {
		return false
	}
	for name := range top {
		for _, list := range lists {
			for _, want := range list {
				if name != want && strings.EqualFold(name, want) {
					return true
				}
			}
		}
	}
	return false
}

func errText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// passthroughJSONClass is S for equal bytes, L for equal JSON, N for JSON equal up to float64 rounding, X otherwise.
func passthroughJSONClass(want, got []byte) byte {
	switch {
	case bytes.Equal(want, got):
		return 'S'
	case utf8.Valid(want) != utf8.Valid(got):
		return 'X'
	case passthroughSameJSON(want, got, true):
		return 'L'
	case passthroughSameJSON(want, got, false):
		return 'N'
	}
	return 'X'
}

func passthroughSameJSON(a, b []byte, useNumber bool) bool {
	av, aerr := passthroughDecode(a, useNumber)
	bv, berr := passthroughDecode(b, useNumber)
	return aerr == nil && berr == nil && reflect.DeepEqual(av, bv)
}

func passthroughDecode(data []byte, useNumber bool) (any, error) {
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
