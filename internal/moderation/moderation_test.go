package moderation

import (
	"github.com/stretchr/testify/require"
	"testing"
)

func TestModerationInput(t *testing.T) {
	for _, tc := range []struct {
		name string
		path string
		body string
		want []string
	}{
		{
			"chat messages and text parts", "/v1/chat/completions",
			`{"messages":[{"role":"system","content":"instructions"},{"role":"user","content":"first"},
				{"role":"assistant","content":"reply"},{"role":"tool","content":"result"},
				{"role":"user","content":[{"type":"text","text":"part one"},{"type":"ignored","text":"ignored"},
					{"type":"text","text":"part two"}]},{"role":"user","content":" "}]}`,
			[]string{"first", "part one", "part two"},
		},
		{
			"messages with tool result", "/v1/messages",
			`{"system":"internal","messages":[{"role":"user","content":"first"},
				{"role":"user","content":[{"type":"tool_result","text":"ignored"},{"type":"text","text":"second"}]}]}`,
			[]string{"first", "second"},
		},
		{
			"responses messages and items", "/v1/responses",
			`{"input":[{"type":"message","role":"developer","content":"instructions"},
				{"type":"message","role":"user","content":[{"type":"input_text","text":"first"}]},
				{"type":"function_call_output","output":"ignored"},
				{"type":"compaction","encrypted_content":"ignored"},
				{"role":"user","content":"second"}]}`,
			[]string{"first", "second"},
		},
		{"responses object", "/v1/responses", `{"input":{"role":"user","content":"prompt"}}`, []string{"prompt"}},
		{"responses prompt", "/v1/responses", `{"input":"prompt","instructions":"internal"}`, []string{"prompt"}},
		{"compact prompt", "/v1/responses/compact", `{"input":"prompt"}`, []string{"prompt"}},
		{
			"compact conversation", "/v1/responses/compact",
			`{"input":["first",{"role":"assistant","content":"ignored"},{"role":"user","content":[{"text":"second"}]}]}`,
			[]string{"first", "second"},
		},
		{"legacy prompt", "/v1/completions", `{"prompt":"prompt"}`, []string{"prompt"}},
		{"legacy prompt batch", "/v1/completions", `{"prompt":["one","two"]}`, []string{"one", "two"}},
		{"legacy token IDs", "/v1/completions", `{"prompt":[[1,2],[3,4]]}`, nil},
		// An image generation asks in `prompt` as well: what it requests is that
		// text, and the provider refuses it on its own content policy if nobody
		// screened it first.
		{"image prompt", "/v1/images/generations", `{"model":"m","prompt":"a picture of"}`, []string{"a picture of"}},
		{"image prompt batch", "/v1/images/generations", `{"prompt":["one","two"]}`, []string{"one", "two"}},
		{"image without a prompt", "/v1/images/generations", `{"model":"m","n":1}`, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			blocks, _, err := inputForRequest(t.Context(), tc.path, []byte(tc.body))
			var got []string
			for _, block := range blocks {
				got = append(got, block.Text)
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, got)
		})
	}
}
