package moderation

import (
	"context"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestMultimodalInputFormats(t *testing.T) {
	for _, tc := range []struct {
		name, path, body   string
		attachments, texts int
		invalid            bool
	}{
		{"chat data URL", "/v1/chat/completions", `{"messages":[{"role":"user","content":[{"type":"text","text":"check"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,aGVsbG8="}}]}]}`, 1, 1, false},
		{"Responses data URL", "/v1/responses", `{"input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/webp;base64,aGVsbG8="}]}]}`, 1, 0, false},
		{"Messages base64", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}]}]}`, 1, 0, false},
		{"nested tool image", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"tool_result","content":[{"type":"text","text":"check"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}]}]}]}`, 1, 1, false},
		{"assistant image ignored", "/v1/responses", `{"input":[{"role":"assistant","content":[{"type":"input_image","image_url":"data:image/png;base64,aGVsbG8="}]},{"role":"user","content":"check"}]}`, 0, 1, false},
		{"compact image", "/v1/responses/compact", `{"input":{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,aGVsbG8="}]}}`, 1, 0, false},
		{"legacy batch", "/v1/completions", `{"prompt":["one","two"]}`, 0, 2, false},
		{"unresolved file", "/v1/responses", `{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file-test"}]}]}`, 0, 0, true},
		{"base64 forwarded without decoding", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"!"}}]}]}`, 1, 0, false},
		{"MIME forwarded without filtering", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/gif","data":"aGVsbG8="}}]}]}`, 1, 0, false},
		{"malformed body", "/v1/responses", `{`, 0, 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			blocks, err := inputForRequest(ctx, tc.path, []byte(tc.body))
			if tc.invalid {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			var attachments, texts int
			for _, block := range blocks {
				if block.Type == "attachment" {
					attachments++
					require.NotEmpty(t, block.Data)
					require.NotEmpty(t, block.MIMEType)
				} else {
					texts++
				}
			}
			require.Equal(t, tc.attachments, attachments)
			require.Equal(t, tc.texts, texts)
		})
	}
}

func TestUnresolvableImageDoesNotCallGoogle(t *testing.T) {
	m, tokens := testModerator(t, func(_ http.ResponseWriter, _ *http.Request) { t.Error("Google must not receive incomplete input") })
	result := m.Check(t.Context(), "/v1/responses", []byte(`{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file-test"}]}]}`))
	require.Equal(t, "input", result.ErrorKind)
	require.False(t, result.Block)
	require.Nil(t, result.Score)
	require.Zero(t, tokens.Load())
}

func TestAttachmentReferencesForwardedWithoutFetching(t *testing.T) {
	for _, tc := range []struct {
		name, path, body string
		want             InputBlock
	}{
		{"image URL", "/v1/chat/completions", `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/a.png"}}]}]}`, InputBlock{Type: "attachment", URL: "https://example.invalid/a.png", MIMEType: "image/png"}},
		{"PDF inline", "/v1/responses", `{"input":[{"role":"user","content":[{"type":"input_file","filename":"a.pdf","file_data":"data:application/pdf;base64,eA=="}]}]}`, InputBlock{Type: "attachment", Data: "eA==", MIMEType: "application/pdf"}},
		{"JSON file", "/v1/chat/completions", `{"messages":[{"role":"user","content":[{"type":"file","file":{"filename":"a.json","file_data":"e30="}}]}]}`, InputBlock{Type: "attachment", Data: "e30=", MIMEType: "application/json"}},
		{"custom attachment", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"custom_blob","source":{"url":"https://example.invalid/a.bin","media_type":"application/octet-stream"}}]}]}`, InputBlock{Type: "attachment", URL: "https://example.invalid/a.bin", MIMEType: "application/octet-stream"}},
		{"archive", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"document","source":{"type":"url","url":"gs://bucket/a.zip","media_type":"application/zip"}}]}]}`, InputBlock{Type: "attachment", URL: "gs://bucket/a.zip", MIMEType: "application/zip"}},
		{"audio", "/v1/chat/completions", `{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"eA==","format":"wav"}}]}]}`, InputBlock{Type: "attachment", Data: "eA==", MIMEType: "audio/wav"}},
		{"video", "/v1/responses", `{"input":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"https://example.invalid/a.mp4"}}]}]}`, InputBlock{Type: "attachment", URL: "https://example.invalid/a.mp4", MIMEType: "video/mp4"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.True(t, ContainsAttachments(tc.path, []byte(tc.body)))
			blocks, err := inputForRequest(t.Context(), tc.path, []byte(tc.body))
			require.NoError(t, err)
			require.Equal(t, []InputBlock{tc.want}, blocks)
		})
	}
}
