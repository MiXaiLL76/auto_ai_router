package moderation

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestContainsAttachments(t *testing.T) {
	for _, tc := range []struct {
		name, path, body string
		want             bool
	}{
		{"chat", "/v1/chat/completions", `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}]}]}`, true},
		{"messages", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64"}}]}]}`, true},
		{"nested tool result", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"tool_result","content":[{"type":"image"}]}]}]}`, true},
		{"responses", "/v1/responses", `{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file-test"}]}]}`, true},
		{"compact object", "/v1/responses/compact", `{"input":{"role":"user","content":[{"type":"input_image"}]}}`, true},
		{"earlier image", "/v1/chat/completions", `{"messages":[{"role":"user","content":[{"type":"image_url"}]},{"role":"user","content":"text"}]}`, true},
		{"assistant image", "/v1/chat/completions", `{"messages":[{"role":"assistant","content":[{"type":"image_url"}]},{"role":"user","content":"text"}]}`, true},
		{"text mentioning image", "/v1/responses", `{"input":"image_url data:image/png;base64,eA=="}`, false},
		{"JSON in text", "/v1/chat/completions", `{"messages":[{"role":"user","content":"{\"type\":\"image_url\"}"}]}`, false},
		{"unrelated metadata", "/v1/responses", `{"input":"text","metadata":{"type":"input_image"}}`, false},
		{"legacy", "/v1/completions", `{"prompt":"image"}`, false},
		{"empty", "/v1/messages", `{}`, false},
		{"malformed", "/v1/responses", `{`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, ContainsAttachments(tc.path, reqbody.Parse([]byte(tc.body))))
		})
	}
}
