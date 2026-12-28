package vertexresponses

import (
	"encoding/base64"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDetectMIMEFromURL(t *testing.T) {
	tests := []struct {
		url  string
		want string
	}{
		{"https://example.com/photo.jpg", "image/jpeg"},
		{"https://example.com/photo.png", "image/png"},
		{"https://example.com/doc.pdf", "application/pdf"},
		{"https://example.com/clip.mp4", "video/mp4"},
		// Nothing to go on: previously "application/octet-stream", which Gemini
		// rejects outright. Now empty, so callers can fail the request themselves.
		{"https://example.com/noext", ""},
		{"https://example.com/download?id=42", ""},
	}
	for _, tt := range tests {
		t.Run(tt.url, func(t *testing.T) {
			assert.Equal(t, tt.want, detectMIMEFromURL(tt.url))
		})
	}
}

func TestConvertInputImageParts_UndetectableMIMEIsRejected(t *testing.T) {
	// A URL whose type cannot be determined is refused here rather than forwarded
	// with a placeholder MIME that the upstream is guaranteed to reject.
	parts, err := convertInputImageParts(map[string]interface{}{
		"image_url": "https://example.com/noext",
	})
	require.Error(t, err)
	assert.Nil(t, parts)
}

func TestConvertInputImageParts_KnownExtensionStillWorks(t *testing.T) {
	parts, err := convertInputImageParts(map[string]interface{}{
		"image_url": "https://example.com/photo.jpg",
	})
	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].FileData)
	assert.Equal(t, "image/jpeg", parts[0].FileData.MIMEType)
	assert.Equal(t, "https://example.com/photo.jpg", parts[0].FileData.FileURI)
}

func TestConvertInputFilePart_UndetectableMIMEIsRejected(t *testing.T) {
	parts, err := convertInputFilePart(map[string]interface{}{
		"file_url": "https://example.com/attachment",
	})
	require.Error(t, err)
	assert.Nil(t, parts)
}

func TestConvertInputFilePart_KnownExtensionStillWorks(t *testing.T) {
	parts, err := convertInputFilePart(map[string]interface{}{
		"file_url": "https://example.com/report.pdf",
	})
	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].FileData)
	assert.Equal(t, "application/pdf", parts[0].FileData.MIMEType)
}

func TestConvertInputFilePart_FileData(t *testing.T) {
	parts, err := convertInputFilePart(map[string]interface{}{
		"file_data": "data:application/pdf;base64,JVBERi0=",
		"filename":  "report.pdf",
	})
	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, "application/pdf", parts[0].InlineData.MIMEType)
	assert.Equal(t, []byte("%PDF-"), parts[0].InlineData.Data)
}

func TestConvertInputFilePart_FileDataMustBeDataURL(t *testing.T) {
	for _, fileData := range []string{"JVBERi0=", "data:application/pdf,JVBERi0="} {
		parts, err := convertInputFilePart(map[string]interface{}{
			"file_data": fileData,
			"filename":  "report.pdf",
		})

		require.Nil(t, parts, fileData)
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, fileData)
		assert.Equal(t, "input_file.file_data", validationErr.Param)
	}
}

func TestConvertInputFilePart_FileURLComesFirst(t *testing.T) {
	parts, err := convertInputFilePart(map[string]interface{}{
		"file_url":  "https://93.184.216.34/report.pdf",
		"file_data": "data:application/pdf;base64,JVBERi0=",
	})
	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].FileData)
	assert.Equal(t, "https://93.184.216.34/report.pdf", parts[0].FileData.FileURI)
}

func TestParseDataURLToPart_EmptyPayloadIsNotUsable(t *testing.T) {
	// Base64 of "" decodes without error; the resulting blob has no bytes and is
	// rejected by Gemini with "required oneof field 'data' must have one
	// initialized field". Treated as "not a usable data URL" instead.
	part, err := parseDataURLToPart("data:image/png;base64,")
	require.NoError(t, err)
	assert.Nil(t, part)

	part, err = parseDataURLToPart("data:image/png;base64,====")
	require.NoError(t, err)
	assert.Nil(t, part)
}

func TestConvertInputAudioPart_AudioURL(t *testing.T) {
	raw := []byte("fake wav bytes")
	encoded := base64.StdEncoding.EncodeToString(raw)
	parts, err := convertInputAudioPart(map[string]interface{}{
		"type":      "input_audio",
		"audio_url": "data:audio/wav;base64," + encoded,
	})
	require.NoError(t, err)
	require.Len(t, parts, 1)
	require.NotNil(t, parts[0].InlineData)
	assert.Equal(t, "audio/wav", parts[0].InlineData.MIMEType)
	assert.Equal(t, raw, parts[0].InlineData.Data)
}

func TestConvertInputAudioPart_AudioURLRejected(t *testing.T) {
	for _, audioURL := range []string{
		"msaudio/wav;base64,QQ==",
		"data:text/plain;base64,QQ==",
		"data:audio/wav;base64,!!!not-base64!!!",
	} {
		parts, err := convertInputAudioPart(map[string]interface{}{
			"type":      "input_audio",
			"audio_url": audioURL,
		})
		assert.Nil(t, parts, audioURL)
		var validationErr *converterutil.RequestValidationError
		assert.ErrorAs(t, err, &validationErr, audioURL)
	}
}

func TestConvertInputAudioPart_FileIDRejected(t *testing.T) {
	parts, err := convertInputAudioPart(map[string]interface{}{
		"type":    "input_audio",
		"file_id": "file-audio",
	})
	assert.Nil(t, parts)
	var validationErr *converterutil.RequestValidationError
	require.ErrorAs(t, err, &validationErr)
	assert.Equal(t, "input_audio.file_id", validationErr.Param)
}

func TestContentPartToVertexParts_VideoPartsRejected(t *testing.T) {
	for _, part := range []map[string]interface{}{
		{"type": "input_video_reference", "video_id": "vid_1", "execution": "client"},
		{"type": "video_url", "video_url": map[string]interface{}{"url": "https://example.com/a.mp4"}},
		{"type": "input_video", "video_url": "https://example.com/a.mp4"},
		{"type": "video"},
	} {
		parts, err := contentPartToVertexParts(part)
		assert.Nil(t, parts, part["type"])
		var validationErr *converterutil.RequestValidationError
		require.ErrorAs(t, err, &validationErr, part["type"])
	}
}
