package responses

import (
	"fmt"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// Audio and video content parts shared by the Chat <-> Responses converters.
//
// Chat Completions carries audio as {"type":"input_audio","input_audio":{"data","format"}},
// the Responses API as {"type":"input_audio","audio_url":"data:<mime>;base64,<data>"}.
// The two directions below translate between the forms in the same way: an
// unrecognized format is a 400 naming the accepted ones, never a guess.
var audioInputMIMETypes = map[string]string{
	"wav":  "audio/wav",
	"mp3":  "audio/mpeg",
	"m4a":  "audio/mp4",
	"webm": "audio/webm",
	"ogg":  "audio/ogg",
}

// audioInputFormats lists the accepted formats in a stable order for error
// messages.
var audioInputFormats = []string{"wav", "mp3", "m4a", "webm", "ogg"}

// audioInputMIMETypesList lists the MIME types of the accepted audio formats
// (in audioInputFormats order) for error messages.
func audioInputMIMETypesList() []string {
	out := make([]string, 0, len(audioInputFormats))
	for _, format := range audioInputFormats {
		out = append(out, audioInputMIMETypes[format])
	}
	return out
}

// audioInputMIME maps a Chat Completions audio format onto its MIME type.
func audioInputMIME(format string) (string, bool) {
	mime, ok := audioInputMIMETypes[strings.ToLower(strings.TrimSpace(format))]
	return mime, ok
}

// audioInputMIMEAliases maps common non-canonical MIME spellings (sent by
// browsers and audio tools) onto the canonical format names.
var audioInputMIMEAliases = map[string]string{
	"audio/x-wav":    "wav",
	"audio/wave":     "wav",
	"audio/vnd.wave": "wav",
	"audio/mp3":      "mp3",
	"audio/x-mp3":    "mp3",
	"audio/x-m4a":    "m4a",
	"audio/m4a":      "m4a",
}

// audioFormatFromMIME is the reverse of audioInputMIME. A data URL's media
// type is matched after stripping parameters (such as ";codecs=opus") and
// lowercasing, with common MIME aliases accepted as their canonical format.
func audioFormatFromMIME(mime string) (string, bool) {
	if i := strings.IndexByte(mime, ';'); i >= 0 {
		mime = mime[:i]
	}
	mime = strings.ToLower(strings.TrimSpace(mime))
	if format, ok := audioInputMIMEAliases[mime]; ok {
		return format, true
	}
	for format, mapped := range audioInputMIMETypes {
		if mapped == mime {
			return format, true
		}
	}
	return "", false
}

// audioURLToChatAudio splits a Responses input_audio audio_url data URL into
// the Chat Completions input_audio {data, format} shape.
func audioURLToChatAudio(audioURL string) (data, format string, ok bool) {
	token := ";base64,"
	i := strings.Index(audioURL, token)
	if i < 0 || !strings.HasPrefix(audioURL, "data:") {
		return "", "", false
	}
	mime := audioURL[len("data:"):i]
	format, ok = audioFormatFromMIME(mime)
	if !ok {
		return "", "", false
	}
	return audioURL[i+len(token):], format, true
}

// errVideoNotSupportedInChat is returned when a Responses request carrying a
// video part (video_url / input_video) would have to be converted to Chat
// Completions, which has no video input part.
func errVideoNotSupportedInChat() error {
	return converterutil.NewRequestValidationError(
		"content[].video_url",
		"video input is not supported on the Chat Completions route; use the Responses API (video_read)",
	)
}

// errChatVideoNotSupported is returned when a Chat Completions request carrying
// a video part would have to be converted to the Responses API, whose video
// input is the video_read tool rather than a message content part.
func errChatVideoNotSupported() error {
	return converterutil.NewRequestValidationError(
		"content[].video_url",
		"video input for this model is supported only in the Responses API (video_read)",
	)
}

// errVideoToolNotSupportedInChat is returned when a Responses request declares
// the video_read tool (or an input_video_reference / video_* history item) and
// would have to be converted to Chat Completions, which has no such tool.
func errVideoToolNotSupportedInChat(param, what string) error {
	return converterutil.NewRequestValidationError(
		param,
		fmt.Sprintf("%s is supported only in the Responses API", what),
	)
}
