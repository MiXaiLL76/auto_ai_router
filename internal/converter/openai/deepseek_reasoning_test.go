package openai

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestFillMissingReasoningContentFillsOnlyTheToolLoop(t *testing.T) {
	tc := `"tool_calls":[{"id":"1"}]`
	body := []byte(`{"seed":9007199254740993,"messages":[` +
		`{"role":"user","content":"old"},{"role":"assistant","content":"past"},` +
		`{"role":"user","content":"hi \u003cb\u003e"},` +
		`{"role":"assistant","content":"a",` + tc + `},{"role":"tool","tool_call_id":"1","content":"ok"},` +
		`{"role":"assistant","content":"b","reasoning":"r",` + tc + `},` +
		`{"role":"assistant","content":"d","reasoning_content":null},` +
		`{"role":"assistant","content":"e","reasoning_content":"kept"}]}`)

	got := string(FillMissingReasoningContent(reqbody.Parse(body)).Bytes())

	assert.Contains(t, got, `"seed":9007199254740993`)
	assert.Contains(t, got, `"hi \u003cb\u003e"`, "untouched messages keep their bytes")
	assert.JSONEq(t, `{"seed":9007199254740993,"messages":[`+
		`{"role":"user","content":"old"},{"role":"assistant","content":"past"},`+
		`{"role":"user","content":"hi <b>"},`+
		`{"role":"assistant","content":"a",`+tc+`,"reasoning_content":""},{"role":"tool","tool_call_id":"1","content":"ok"},`+
		`{"role":"assistant","content":"b","reasoning":"r",`+tc+`,"reasoning_content":"r"},`+
		`{"role":"assistant","content":"d","reasoning_content":""},`+
		`{"role":"assistant","content":"e","reasoning_content":"kept"}]}`, got)
}

func TestFillMissingReasoningContentLeavesBodyWithNothingToFill(t *testing.T) {
	for name, body := range map[string]string{
		"no tool loop":    `{"messages":[{"role":"assistant","content":"past"},{"role":"user","content":"hi"}]}`,
		"loop has it":     `{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a","reasoning_content":"r"}]}`,
		"no messages":     `{"input":[{"role":"assistant"}]}`,
		"messages object": `{"messages":{"role":"assistant"}}`,
		"not json":        `{"messages":[{"role":"assistant"`,
	} {
		t.Run(name, func(t *testing.T) {
			in := []byte(body)
			got := FillMissingReasoningContent(reqbody.Parse(in)).Bytes()
			require.Equal(t, body, string(got))
			assert.Same(t, &in[0], &got[0], "the body itself, not a copy")
		})
	}
}

func TestFillMissingReasoningContentReadsEscapedRoles(t *testing.T) {
	body := []byte(`{"messages":[` +
		`{"role":"assistant","content":"past"},` +
		`{"role":"\u0075ser","content":"hi"},` +
		`{"role":"\u0061ssistant","content":"a"}]}`)

	assert.JSONEq(t, `{"messages":[`+
		`{"role":"assistant","content":"past"},`+
		`{"role":"user","content":"hi"},`+
		`{"role":"assistant","content":"a","reasoning_content":""}]}`, string(FillMissingReasoningContent(reqbody.Parse(body)).Bytes()))
}
