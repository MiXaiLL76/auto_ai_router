package openai

import (
	"encoding/json"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConvertDocumentParts(t *testing.T) {
	tests := []struct {
		name string
		body string
		// wantPart is the converted first content part of the first message;
		// nil means the body is returned unchanged.
		wantPart map[string]any
	}{
		{
			name: "base64 document becomes a file without cache_control",
			body: `{"model":"gpt","messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="},"cache_control":{"type":"ephemeral"}}]}]}`,
			wantPart: map[string]any{
				"type": "file",
				"file": map[string]any{"file_data": "data:application/pdf;base64,JVBERi0=", "filename": "document.pdf"},
			},
		},
		{
			name: "escaped keys and document type are recognized",
			body: `{"mess\u0061ges":[{"role":null,"cont\u0065nt":[{"t\u0079pe":"doc\u0075ment","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]}`,
			wantPart: map[string]any{
				"type": "file",
				"file": map[string]any{"file_data": "data:application/pdf;base64,JVBERi0=", "filename": "document.pdf"},
			},
		},
		{
			name: "the last type key wins",
			body: `{"messages":[{"role":"user","content":[{"type":"document","t\u0079pe":"text"}]}]}`,
		},
		{
			name: "malformed body is left alone",
			body: `{"messages":[{"role":"user","content":[{"type":"document"}]}]} trailing`,
		},
		{
			name: "only the exact type key counts",
			body: `{"messages":[{"role":"user","content":[{"type":"text","TYPE":"document","text":"keep me","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]}`,
		},
		{
			name: "url document has no Chat form",
			body: `{"messages":[{"role":"user","content":[{"type":"document","source":{"type":"url","url":"https://example.com/a.pdf"}}]}]}`,
		},
		{
			name: "tool message is left alone",
			body: `{"messages":[{"role":"tool","tool_call_id":"call_1","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]}`,
		},
		{
			name: "no document",
			body: `{"messages":[{"role":"user","content":"read the document"}]}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ConvertDocumentParts([]byte(tt.body))
			require.NoError(t, err)
			if tt.wantPart == nil {
				assert.Equal(t, tt.body, string(got))
				return
			}
			var parsed struct {
				Messages []struct {
					Content []map[string]any `json:"content"`
				} `json:"messages"`
			}
			require.NoError(t, json.Unmarshal(got, &parsed))
			assert.Equal(t, tt.wantPart, parsed.Messages[0].Content[0])
		})
	}
}

func TestConvertDocumentParts_KeepsOtherFields(t *testing.T) {
	body := []byte(`{"model":"gpt","seed":12345678901234567890,"messages":[{"role":"system","content":"<b>a & b</b>"},` +
		`{"role":"user","content":[{"type":"text","text":"<keep>"},{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]}`)

	converted, err := ConvertDocumentParts(body)
	require.NoError(t, err)
	got := string(converted)

	assert.Contains(t, got, `"seed":12345678901234567890`)
	assert.Contains(t, got, `"content":"<b>a & b</b>"`)
	assert.Contains(t, got, `"text":"<keep>"`)
	assert.Contains(t, got, `"type":"file"`)
}

func TestConvertDocumentParts_UnsupportedSourceIsRejected(t *testing.T) {
	for _, source := range []string{
		`{"type":"url"}`,
		`{"type":"base64","data":"JVBERi0="}`,
		`{"type":"base64","media_type":"text/plain","data":"aGk="}`,
		`{"type":"file","file_id":"file_1"}`,
	} {
		body := `{"messages":[{"role":"user","content":[{"type":"document","source":` + source + `}]}]}`

		_, err := ConvertDocumentParts([]byte(body))

		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, source)
		assert.Equal(t, "document.source", validationErr.Param)
	}
}

func TestConvertDocumentParts_InvalidBase64(t *testing.T) {
	body := []byte(`{"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"invalid!"}}]}]}`)
	_, err := ConvertDocumentParts(body)
	var validationErr *converterutil.RequestValidationError
	require.ErrorAs(t, err, &validationErr)
	assert.Equal(t, "document.source.data", validationErr.Param)
}
