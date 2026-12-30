package moderation

import (
	"context"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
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
		// A provider-native file id cannot be read, but it no longer aborts the
		// extraction: it becomes a note and the rest is screened.
		{"unresolved file", "/v1/responses", `{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file-test"}]}]}`, 0, 0, false},
		{"base64 forwarded without decoding", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"!"}}]}]}`, 1, 0, false},
		{"MIME forwarded without filtering", "/v1/messages", `{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/gif","data":"aGVsbG8="}}]}]}`, 1, 0, false},
		{"malformed body", "/v1/responses", `{`, 0, 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			blocks, notes, err := inputForRequest(ctx, tc.path, reqbody.Parse([]byte(tc.body)))
			if tc.invalid {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			if strings.Contains(tc.body, "file_id") && !strings.Contains(tc.body, "file_data") {
				require.NotEmpty(t, notes, "an unreadable attachment is reported as a note")
			}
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

// An attachment the router cannot resolve is skipped, not fatal: with nothing
// else to screen the request has no input, and Google is not called.
func TestUnresolvableAttachmentAloneIsNoInput(t *testing.T) {
	m, tokens := testModerator(t, func(_ http.ResponseWriter, _ *http.Request) { t.Error("Google must not receive incomplete input") })
	result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":[{"role":"user","content":[{"type":"input_image","file_id":"file-test"}]}]}`)))
	require.Equal(t, "no_input", result.Outcome)
	require.NotEmpty(t, result.SkippedAttachments)
	require.False(t, result.Block)
	require.Nil(t, result.Score)
	require.Zero(t, tokens.Load())
}

// An unresolvable attachment must not let the accompanying text skip
// screening: the text still reaches Google, and the skipped attachment is
// reported alongside the verdict.
func TestUnresolvableAttachmentDoesNotSkipTextScreening(t *testing.T) {
	m, tokens := testModerator(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.99}}}`))
	})
	result := m.Check(t.Context(), "/v1/responses", reqbody.Parse([]byte(`{"input":[{"role":"user","content":[`+
		`{"type":"input_text","text":"policy-violating text"},`+
		`{"type":"input_file","file_id":"file-test"}]}]}`)))
	require.EqualValues(t, 1, tokens.Load(), "the text must still be screened")
	require.True(t, result.Block)
	require.NotEmpty(t, result.SkippedAttachments)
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
			require.True(t, ContainsAttachments(tc.path, reqbody.Parse([]byte(tc.body))))
			blocks, _, err := inputForRequest(t.Context(), tc.path, reqbody.Parse([]byte(tc.body)))
			require.NoError(t, err)
			require.Equal(t, []InputBlock{tc.want}, blocks)
		})
	}
}

// A skipped attachment is named by position, type and a label, so an operator
// can tell WHICH one was left out in a multi-attachment request.
func TestSkippedAttachmentIsIdentified(t *testing.T) {
	body := []byte(`{"input":[{"role":"user","content":[` +
		`{"type":"input_text","text":"check"},` +
		`{"type":"input_image","file_id":"file-abc"},` +
		`{"type":"input_file","filename":"a.pdf"}]}]}`)
	blocks, notes, err := inputForRequest(t.Context(), "/v1/responses", reqbody.Parse(body))
	require.NoError(t, err)
	require.Len(t, blocks, 1)
	require.Len(t, notes, 2)
	require.Contains(t, notes[0], "content[1]")
	require.Contains(t, notes[0], "input_image")
	require.Contains(t, notes[0], "file-abc")
	require.Contains(t, notes[1], "content[2]")
	require.Contains(t, notes[1], "a.pdf")
}
