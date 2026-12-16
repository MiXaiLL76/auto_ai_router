package vertex

import (
	"encoding/base64"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConvertContentToParts_InputAudioOversizedReturns413(t *testing.T) {
	withMaxBase64Size(t, 16)
	oversized := strings.Repeat("A", 17)
	content := []interface{}{
		map[string]interface{}{
			"type": "input_audio",
			"input_audio": map[string]interface{}{
				"data":   oversized,
				"format": "wav",
			},
		},
	}

	parts, err := convertContentToParts(content)

	require.Nil(t, parts)
	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.ErrorAs(t, err, &validationErr)
	assert.Equal(t, http.StatusRequestEntityTooLarge, validationErr.StatusCode)
}

func TestConvertContentToParts_InputAudioValidDecodes(t *testing.T) {
	raw := []byte("fake wav bytes")
	encoded := base64.StdEncoding.EncodeToString(raw)
	content := []interface{}{
		map[string]interface{}{
			"type": "input_audio",
			"input_audio": map[string]interface{}{
				"data":   encoded,
				"format": "wav",
			},
		},
	}

	parts, err := convertContentToParts(content)

	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, raw, parts[0].InlineData.Data)
	assert.Equal(t, "audio/wav", parts[0].InlineData.MIMEType)
}

func TestConvertContentToParts_FileData(t *testing.T) {
	pdf := []byte("%PDF-1.4")
	encoded := base64.StdEncoding.EncodeToString(pdf)
	tests := []struct {
		name string
		file map[string]interface{}
	}{
		{"data URL", map[string]interface{}{"file_data": "data:application/pdf;base64," + encoded, "filename": "a.pdf"}},
		{"data URL type wins over format", map[string]interface{}{"file_data": "data:application/pdf;base64," + encoded, "format": "report.txt"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parts, err := convertContentToParts([]interface{}{
				map[string]interface{}{"type": "file", "file": tt.file},
			})

			require.NoError(t, err)
			require.Len(t, parts, 1)
			require.NotNil(t, parts[0].InlineData)
			assert.Equal(t, "application/pdf", parts[0].InlineData.MIMEType)
			assert.Equal(t, pdf, parts[0].InlineData.Data)
		})
	}
}

func TestConvertContentToParts_VideoURL(t *testing.T) {
	video := []byte("synthetic video")
	encoded := base64.StdEncoding.EncodeToString(video)
	parts, err := convertContentToParts([]interface{}{
		map[string]interface{}{"type": "video_url", "video_url": map[string]interface{}{
			"url": "data:video/mp4;base64," + encoded,
		}},
		map[string]interface{}{"type": "video_url", "video_url": map[string]interface{}{
			"url": "https://example.org/clip.mp4",
		}},
		map[string]interface{}{"type": "video_url", "video_url": map[string]interface{}{
			"url": "data:Video/WebM;base64," + encoded,
		}},
	})

	require.NoError(t, err)
	require.Len(t, parts, 3)
	require.NotNil(t, parts[0].InlineData)
	assert.Nil(t, parts[0].FileData)
	assert.Equal(t, "video/mp4", parts[0].InlineData.MIMEType)
	assert.Equal(t, video, parts[0].InlineData.Data)
	require.NotNil(t, parts[1].FileData)
	assert.Equal(t, "https://example.org/clip.mp4", parts[1].FileData.FileURI)
	require.NotNil(t, parts[2].InlineData)
	assert.Equal(t, video, parts[2].InlineData.Data)
}

func TestConvertContentToParts_InvalidInlineVideo(t *testing.T) {
	withMaxBase64Size(t, 8)
	for _, tc := range []struct {
		url    string
		status int
	}{
		{"data:video/mp4,AAAA", 0}, // Default validation status is 400.
		{"data:image/png;base64,AAAA", 0},
		{"data:audio/mp4;base64,AAAA", 0},
		{"data:application/pdf;base64,AAAA", 0},
		{"data:video/*;base64,AAAA", 0},
		{"data:video/mp4;base64,!!!", 0},
		{"data:video/mp4;base64,", 0},
		{"data:video/mp4;base64,AAAAAAAAAAAA", http.StatusRequestEntityTooLarge},
	} {
		parts, err := convertContentToParts([]interface{}{
			map[string]interface{}{"type": "video_url", "video_url": map[string]interface{}{
				"url": tc.url,
			}},
		})
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr)
		require.Nil(t, parts)
		assert.Equal(t, "video_url.url", validationErr.Param)
		assert.Equal(t, 1, strings.Count(err.Error(), "video_url.url"))
		assert.Equal(t, tc.status, validationErr.StatusCode)
	}
}

func TestConvertContentToParts_FileIDBeforeFileData(t *testing.T) {
	pdf := []byte("%PDF-1.4")
	encoded := base64.StdEncoding.EncodeToString(pdf)

	parts, err := convertContentToParts([]interface{}{
		map[string]interface{}{"type": "file", "file": map[string]interface{}{
			"file_data": "JVBERi0=", "file_id": "gs://bucket/a.pdf",
		}},
		map[string]interface{}{"type": "file", "file": map[string]interface{}{
			"file_data": "data:application/pdf;base64," + encoded, "file_id": "file-abc123",
		}},
	})

	require.NoError(t, err)
	require.Len(t, parts, 2)
	require.NotNil(t, parts[0].FileData, "a usable file_id wins")
	assert.Equal(t, "gs://bucket/a.pdf", parts[0].FileData.FileURI)
	require.NotNil(t, parts[1].InlineData, "file_data is read when file_id gives no source")
	assert.Equal(t, pdf, parts[1].InlineData.Data)
}

func TestConvertContentToParts_NonStringFileDataIsAbsent(t *testing.T) {
	parts, err := convertContentToParts([]interface{}{
		map[string]interface{}{"type": "text", "text": "hi"},
		map[string]interface{}{"type": "file", "file": map[string]interface{}{"file_data": nil, "filename": nil}},
		map[string]interface{}{"type": "file", "file": map[string]interface{}{"file_data": 42}},
		map[string]interface{}{"type": "file", "file": map[string]interface{}{
			"file_id": "https://93.184.216.34/download?id=42", "file_data": nil,
		}},
	})

	require.NoError(t, err)
	require.Len(t, parts, 1)
	assert.Equal(t, "hi", parts[0].Text)
}

func TestConvertContentToParts_FileDataMustBeDataURL(t *testing.T) {
	for _, file := range []map[string]interface{}{
		{"file_data": "JVBERi0="},
		{"file_data": "JVBERi0=", "mime_type": "application/pdf"},
		{"file_data": "JVBERi0=", "filename": "a.pdf"},
		{"file_data": "data:;base64,JVBERi0="},
		{"file_data": "data:application/;base64,JVBERi0="},
		{"file_data": "data:application/pdf/extra;base64,JVBERi0="},
		{"file_data": "data:application/pdf,JVBERi0="},
		{"file_data": ""},
	} {
		parts, err := convertContentToParts([]interface{}{
			map[string]interface{}{"type": "file", "file": file},
		})

		require.Nil(t, parts, file)
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, file)
		assert.Equal(t, "file.file_data", validationErr.Param)
	}
}

func TestConvertContentToParts_DocumentBase64(t *testing.T) {
	parts, err := convertContentToParts([]interface{}{
		map[string]interface{}{"type": "document", "source": map[string]interface{}{
			"type": "base64", "media_type": "application/pdf", "data": "JVBERi0=",
		}},
	})

	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, "application/pdf", parts[0].InlineData.MIMEType)
	assert.Equal(t, []byte("%PDF-"), parts[0].InlineData.Data)
}

func TestConvertContentToParts_DocumentURLIsAPDF(t *testing.T) {
	parts, err := convertContentToParts([]interface{}{
		map[string]interface{}{"type": "document", "source": map[string]interface{}{
			"type": "url", "url": "https://93.184.216.34/download?id=42",
		}},
	})

	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].FileData)
	assert.Equal(t, "application/pdf", parts[0].FileData.MIMEType)
	assert.Equal(t, "https://93.184.216.34/download?id=42", parts[0].FileData.FileURI)
}

func TestConvertContentToParts_DocumentURLNotAllowed(t *testing.T) {
	for _, url := range []string{"http://127.0.0.1/a.pdf", "file:///etc/passwd"} {
		_, err := convertContentToParts([]interface{}{
			map[string]interface{}{"type": "document", "source": map[string]interface{}{"type": "url", "url": url}},
		})

		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, url)
		var imageErr *converterutil.ImageError
		assert.False(t, errors.As(err, &imageErr), url)
		assert.Equal(t, "document.source.url", validationErr.Param)
		assert.Contains(t, validationErr.Message, "document URL is not allowed")
	}
}

func TestConvertContentToParts_DocumentRejected(t *testing.T) {
	tests := []struct {
		name   string
		source map[string]interface{}
	}{
		{"base64 without media_type", map[string]interface{}{"type": "base64", "data": "JVBERi0="}},
		{"base64 that is not a PDF", map[string]interface{}{"type": "base64", "media_type": "text/plain", "data": "aGk="}},
		{"data: URL as a url", map[string]interface{}{"type": "url", "url": "data:application/pdf;base64,JVBERi0="}},
		{"private URL", map[string]interface{}{"type": "url", "url": "http://127.0.0.1/a.pdf"}},
		{"file id", map[string]interface{}{"type": "file", "file_id": "file_1"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parts, err := convertContentToParts([]interface{}{
				map[string]interface{}{"type": "document", "source": tt.source},
			})

			require.Nil(t, parts)
			require.Error(t, err)
		})
	}
}
