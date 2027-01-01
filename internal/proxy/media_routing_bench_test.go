package proxy

import (
	"bytes"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// mainMediaDetectionTokens and mainMediaBodyMentions/mainDetectMediaNeeds
// replicate main's original detectMediaNeeds exactly (the escaped-ASCII check
// plus one bytes.Contains per concrete token, 7 scans of the whole body),
// kept here only so BenchmarkRequestMedia_OriginalMain can measure against
// the real baseline this PR replaces, not just against its own intermediate
// step.
var mainMediaDetectionTokens = [][]byte{
	[]byte("input_audio"),
	[]byte("video_read"),
	[]byte("video_metadata_call"),
	[]byte("input_video"),
	[]byte("video_url"),
	[]byte(`"video"`),
}

func mainMediaBodyMentions(body []byte) bool {
	if jsonscan.HasEscapedASCII(body) {
		return true
	}
	for _, token := range mainMediaDetectionTokens {
		if bytes.Contains(body, token) {
			return true
		}
	}
	return false
}

func mainDetectMediaNeeds(body []byte) mediaNeeds {
	var needs mediaNeeds
	if len(body) == 0 || !mainMediaBodyMentions(body) {
		return needs
	}
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return needs
	}
	if raw, ok := top.Raw("instructions"); ok {
		scanMediaInput(raw, &needs)
		needs.instructionsMedia = needs.any()
	}
	if raw, ok := top.Raw("messages"); ok {
		scanMediaMessages(raw, &needs)
	}
	if raw, ok := top.Raw("input"); ok {
		scanMediaInput(raw, &needs)
	}
	if raw, ok := top.Raw("tools"); ok {
		scanMediaTools(raw, &needs)
	}
	return needs
}

// BenchmarkRequestMedia_OriginalMain is main before this PR: detectMediaNeeds
// gated by the 7-scan mediaBodyMentions prefilter, plus a separate
// analyzeInputMedia walk.
func BenchmarkRequestMedia_OriginalMain(b *testing.B) {
	body := benchMediaBody(b)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = mainDetectMediaNeeds(body)
		_ = analyzeInputMedia(body, visionFormatChat)
	}
}

// benchMediaBody is a synthetic ~0.5 MB Chat body with many plain message
// items (no audio/video).
func benchMediaBody(b *testing.B) []byte {
	b.Helper()
	var sb strings.Builder
	sb.WriteString(`{"model":"gpt-6.3-astra","messages":[`)
	paragraph := strings.Repeat("the quick brown fox jumps over the lazy dog and keeps running past the hill. ", 40)
	for i := 0; i < 180; i++ {
		if i > 0 {
			sb.WriteByte(',')
		}
		sb.WriteString(`{"role":"user","content":"`)
		sb.WriteString(paragraph)
		sb.WriteString(`"}`)
	}
	sb.WriteString(`]}`)
	return []byte(sb.String())
}

// BenchmarkRequestMedia_TwoWalks is what orchestrator.go used to do: a
// standalone detectMediaNeeds (its own jsonscan.ScanTop and messages/input
// scan) followed by a separate analyzeInputMedia walk (another
// jsonscan.ScanTop and messages/input scan) of the same body.
func BenchmarkRequestMedia_TwoWalks(b *testing.B) {
	body := benchMediaBody(b)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = detectMediaNeeds(body)
		_ = analyzeInputMedia(body, visionFormatChat)
	}
}

// BenchmarkRequestMedia_OneWalk is analyzeRequestMedia: the same two outputs
// from one jsonscan.ScanTop and one messages/input scan.
func BenchmarkRequestMedia_OneWalk(b *testing.B) {
	body := benchMediaBody(b)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = analyzeRequestMedia(body, visionFormatChat)
	}
}
