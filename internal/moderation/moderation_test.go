package moderation

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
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
	} {
		t.Run(tc.name, func(t *testing.T) {
			blocks, _, err := inputForRequest(t.Context(), tc.path, reqbody.Parse([]byte(tc.body)))
			var got []string
			for _, block := range blocks {
				got = append(got, block.Text)
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, got)
		})
	}
}

// The converters decode into structs, which match names without regard to case:
// a text they pass to the model is a text to screen.
func TestScreeningMatchesNamesLikeTheConverters(t *testing.T) {
	for _, tc := range []struct{ path, body string }{
		{"/v1/chat/completions", `{"messages":[{"Role":"user","Content":"hidden"}]}`},
		{"/v1/chat/completions", `{"Messages":[{"role":"user","content":"hidden"}]}`},
		{"/v1/chat/completions", `{"messages":[{"role":"assistant","ROLE":"user","content":"a","CONTENT":"hidden"}]}`},
		{"/v1/responses", `{"Input":{"role":"user","content":"hidden"}}`},
		{"/v1/responses", `{"input":[{"role":"user","ROLE":null,"type":"message","TYPE":null,"content":"hidden"}]}`},
		{"/v1/completions", `{"Prompt":"hidden"}`},
	} {
		blocks, _, err := inputForRequest(t.Context(), tc.path, reqbody.Parse([]byte(tc.body)))
		require.NoError(t, err, tc.body)
		require.Equal(t, []InputBlock{{Type: "text", Text: "hidden"}}, blocks, tc.body)
	}
	require.True(t, ContainsAttachments("/v1/chat/completions",
		reqbody.Parse([]byte(`{"Messages":[{"role":"user","Content":[{"Type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`))))
	require.True(t, ContainsAttachments("/v1/chat/completions",
		reqbody.Parse([]byte(`{"messages":[{"role":"user","content":[{"type":"image_url","TYPE":null,"image_url":{"url":"https://example.com/a.png"}}]}]}`))))
	_, _, err := inputForRequest(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":[{"role":"user","ROLE":1,"content":"hidden"}]}`)))
	require.Error(t, err)
}
