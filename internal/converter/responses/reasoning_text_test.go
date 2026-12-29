package responses

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestDropReasoningHistoryKeepsTextOfEncryptedReasoning(t *testing.T) {
	out := DropReasoningHistory(reqbody.Parse([]byte(`{"model":"m","input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"r_1","summary":[],"content":[{"type":"reasoning_text","text":"think"}],"encrypted_content":"3f2c0a5e-ref"},` +
		`{"type":"function_call","id":"fc_1","call_id":"c","name":"f","arguments":"{}"}]}`))).Bytes()
	input := decodeInput(t, out)
	if len(input) != 3 {
		t.Fatalf("expected 3 items: %s", out)
	}
	reasoning := input[1]
	if reasoning["type"] != "reasoning" || reasoning["content"] == nil || reasoning["id"] != nil || reasoning["encrypted_content"] != nil {
		t.Fatalf("unexpected reasoning: %s", out)
	}
}

func TestFillReasoningText(t *testing.T) {
	const placeholder = `{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":" "}]}`
	const user = `{"role":"user","content":"hi"}`
	call := func(id string) string {
		return `{"type":"function_call","call_id":"` + id + `","name":"f","arguments":"{}"}`
	}
	output := func(id string) string { return `{"type":"function_call_output","call_id":"` + id + `","output":"ok"}` }
	for name, tc := range map[string]struct{ input, want string }{
		"no reasoning": {user + "," + call("a") + "," + output("a"), user + "," + placeholder + "," + call("a") + "," + output("a")},
		"parallel calls get one": {user + "," + call("a") + "," + call("b") + "," + output("a") + "," + output("b"),
			user + "," + placeholder + "," + call("a") + "," + call("b") + "," + output("a") + "," + output("b")},
		"each step of the loop": {user + "," + call("a") + "," + output("a") + "," + call("b"),
			user + "," + placeholder + "," + call("a") + "," + output("a") + "," + placeholder + "," + call("b")},
		"before the message of the turn": {user + "," + call("a") + "," + output("a") + `,{"type":"message","role":"assistant","content":"m"},` + call("b"),
			user + "," + placeholder + "," + call("a") + "," + output("a") + "," + placeholder + `,{"type":"message","role":"assistant","content":"m"},` + call("b")},
		"summary becomes the text": {user + `,{"type":"reasoning","summary":[{"type":"summary_text","text":"plan"}]},` + call("a"),
			user + `,{"type":"reasoning","summary":[{"type":"summary_text","text":"plan"}],"content":[{"type":"reasoning_text","text":"plan"}]},` + call("a")},
		"empty text is replaced": {user + `,{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":""}]},` + call("a"),
			user + `,{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":" "}]},` + call("a")},
		"after a developer message": {user + "," + call("a") + "," + output("a") + `,{"type":"message","role":"developer","content":"d"},` + call("b"),
			user + "," + placeholder + "," + call("a") + "," + output("a") + `,{"type":"message","role":"developer","content":"d"},` + placeholder + "," + call("b")},
		"reasoning after the message does not open the turn": {user + `,{"role":"assistant","content":"m"},{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"think"}]},` + call("a"),
			user + "," + placeholder + `,{"role":"assistant","content":"m"},{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"think"}]},` + call("a")},
		"summary of the opening reasoning, not of a later one": {user + `,{"type":"reasoning","summary":[{"type":"summary_text","text":"plan"}]},{"role":"assistant","content":"m"},{"type":"reasoning","summary":[]},` + call("a"),
			user + `,{"type":"reasoning","summary":[{"type":"summary_text","text":"plan"}],"content":[{"type":"reasoning_text","text":"plan"}]},{"role":"assistant","content":"m"},{"type":"reasoning","summary":[]},` + call("a")},
		"text in the second opening reasoning is enough": {user + `,{"type":"reasoning","summary":[]},{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"think"}]},` + call("a"), ""},
		"text is kept":          {user + `,{"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"think"}]},` + call("a"), ""},
		"finished loop is left": {call("a") + "," + output("a") + "," + user, ""},
		"no tool calls":         {user, ""},
	} {
		t.Run(name, func(t *testing.T) {
			body := `{"model":"m","input":[` + tc.input + `],"stream":true}`
			want := body
			if tc.want != "" {
				want = `{"model":"m","input":[` + tc.want + `],"stream":true}`
			}
			if got := string(FillReasoningText(reqbody.Parse([]byte(body))).Bytes()); got != want {
				t.Fatalf("got  %s\nwant %s", got, want)
			}
		})
	}
	for _, body := range []string{`{"model":"m","input":"hi"}`, `{"model":"m"}`, `not json`} {
		if got := string(FillReasoningText(reqbody.Parse([]byte(body))).Bytes()); got != body {
			t.Fatalf("body changed: %s -> %s", body, got)
		}
	}
}
