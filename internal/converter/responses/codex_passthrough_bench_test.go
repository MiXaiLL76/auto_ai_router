package responses

import (
	"strings"
	"testing"
)

// benchCodexResponsesBody is a synthetic ~1.2 MB Responses-shaped body with
// many plain message items (no audio/video), matching the size the perf
// report benchmarked against. Its "input" array is what normalizeCodexInput
// walks item by item.
func benchCodexResponsesBody(b *testing.B) []byte {
	b.Helper()
	var sb strings.Builder
	sb.WriteString(`{"model":"gpt-6.3-astra","input":[`)
	paragraph := strings.Repeat("the quick brown fox jumps over the lazy dog and keeps running past the hill. ", 40)
	for i := 0; i < 170; i++ {
		if i > 0 {
			sb.WriteByte(',')
		}
		sb.WriteString(`{"type":"message","role":"user","content":[{"type":"input_text","text":"`)
		sb.WriteString(paragraph)
		sb.WriteString(`"}]}`)
	}
	sb.WriteString(`]}`)
	return []byte(sb.String())
}

// BenchmarkPrepareCodexPassthrough_SingleCall is the cost of one
// PrepareCodexPassthrough call on a realistic no-media Responses body --
// what orchestrator.go's responsesPassthrough branch now does once and reuses
// for proxyBody when body and proxyBody are still byte-identical (the common
// case: no per-credential real-model override), instead of calling it twice.
func BenchmarkPrepareCodexPassthrough_SingleCall(b *testing.B) {
	body := benchCodexResponsesBody(b)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = PrepareCodexPassthrough(body, false)
	}
}

// BenchmarkPrepareCodexPassthrough_DoubleCall is the old orchestrator
// behavior: body and proxyBody walked separately even when identical.
func BenchmarkPrepareCodexPassthrough_DoubleCall(b *testing.B) {
	body := benchCodexResponsesBody(b)
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = PrepareCodexPassthrough(body, false)
		_ = PrepareCodexPassthrough(body, false)
	}
}
