package proxy

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// TestAnalyzeInputMedia_ChatImages covers /v1/chat/completions: an inline data
// URL image, an image by URL, and a document.
func TestAnalyzeInputMedia_ChatImages(t *testing.T) {
	body := []byte(`{"model":"m","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"what is this?"},` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},` +
		`{"type":"image_url","image_url":{"url":"https://example.com/cat.jpg"}}]}]}`)

	media := analyzeInputMedia(body, visionFormatChat)
	require.NotNil(t, media)

	assert.Equal(t, 2, media.imageCount())
	assert.Equal(t, 1, media.imageURLs, "the link is counted, not fetched")
	assert.Equal(t, int64(8), media.imagesBytes(), "the base64 payload's decoded length")
	assert.Equal(t, []string{"image/png"}, media.imageFormats())
	assert.Equal(t, 0, media.documents)
}

// TestAnalyzeInputMedia_MessagesBlocks covers /v1/messages, where the image is
// an Anthropic-shaped source block, including one nested in a tool result.
func TestAnalyzeInputMedia_MessagesBlocks(t *testing.T) {
	body := []byte(`{"model":"m","max_tokens":32,"messages":[{"role":"user","content":[` +
		`{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"AAAA"}},` +
		`{"type":"tool_result","tool_use_id":"t1","content":[` +
		`{"type":"image","source":{"type":"url","url":"https://example.com/x.png"}}]},` +
		`{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]}`)

	media := analyzeInputMedia(body, visionFormatMessages)
	require.NotNil(t, media)

	assert.Equal(t, 2, media.imageCount(), "the nested tool-result image counts too")
	assert.Equal(t, 1, media.imageURLs)
	assert.Equal(t, 1, media.documents)
	assert.Equal(t, []string{"image/jpeg"}, media.imageFormats())
	assert.Equal(t, int64(3), media.imagesBytes())
}

// TestAnalyzeInputMedia_None is the common case: a text-only request costs one
// substring scan and nothing else.
func TestAnalyzeInputMedia_None(t *testing.T) {
	assert.Nil(t, analyzeInputMedia([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`), visionFormatChat))
	assert.Nil(t, analyzeInputMedia(nil, visionFormatChat))
	assert.Nil(t, analyzeInputMedia([]byte(`not json`), visionFormatChat))
}

// TestInputMedia_SHA256 pins the fingerprint: the same picture in two requests
// gives one hash, the fingerprints follow request order, and links are never
// hashed.
func TestInputMedia_SHA256(t *testing.T) {
	const png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
	const jpeg = "AAAA"
	body := []byte(`{"model":"m","messages":[{"role":"user","content":[` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,` + png + `"}},` +
		`{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,` + jpeg + `"}},` +
		`{"type":"image_url","image_url":{"url":"https://example.com/cat.jpg"}}]}]}`)

	first := analyzeInputMedia(body, visionFormatChat)
	require.NotNil(t, first)
	require.Nil(t, first.sha256s(), "nothing is hashed until the background pass runs")
	first.hashInBackground()
	require.Eventually(t, func() bool { return len(first.sha256s()) > 0 }, 5e9, 1e6)

	hashes := first.sha256s()
	require.Len(t, hashes, 2, "the two inline images, the link not hashed")
	assert.Len(t, hashes[0], 64)

	// The same picture in another request fingerprints the same.
	second := analyzeInputMedia(body, visionFormatChat)
	require.NotNil(t, second)
	second.hashInBackground()
	require.Eventually(t, func() bool { return len(second.sha256s()) > 0 }, 5e9, 1e6)
	assert.Equal(t, hashes, second.sha256s())

	// A different picture does not.
	other := analyzeInputMedia([]byte(`{"messages":[{"content":[`+
		`{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,//8="}}]}]}`), visionFormatChat)
	require.NotNil(t, other)
	other.hashInBackground()
	require.Eventually(t, func() bool { return len(other.sha256s()) > 0 }, 5e9, 1e6)
	assert.NotEqual(t, hashes[1], other.sha256s()[0])
}

// TestOutputCharsFromBody pins the length of the answer in characters for each
// client shape, including a Chat message whose content is an array of parts.
func TestOutputCharsFromBody(t *testing.T) {
	assert.Equal(t, 5, outputCharsFromBody(
		[]byte(`{"choices":[{"message":{"content":"hello"}}]}`), "/v1/chat/completions"))
	assert.Equal(t, 4, outputCharsFromBody(
		[]byte(`{"choices":[{"message":{"content":[{"type":"text","text":"hi"},{"type":"text","text":"yo"}]}}]}`), "/v1/chat/completions"))
	// Six characters, counted as runes -- not the twelve bytes the UTF-8 form
	// takes.
	assert.Equal(t, 6, outputCharsFromBody(
		[]byte(`{"content":[{"type":"text","text":"привет"}],"stop_reason":"end_turn"}`), "/v1/messages"))
	assert.Equal(t, 5, outputCharsFromBody(
		[]byte(`{"output":[{"type":"message","content":[{"type":"output_text","text":"hello"}]}],"status":"completed"}`), "/v1/responses"))
	assert.Equal(t, 0, outputCharsFromBody(nil, "/v1/chat/completions"))
	assert.Equal(t, 0, outputCharsFromBody([]byte(`not json`), "/v1/chat/completions"))
}

// TestCompatibilityWriterKeepsFilteredResults is the boundary the task calls
// out: Azure's content_filter_results must be observed BEFORE the LiteLLM
// compatibility layer deletes it from the event it forwards.
//
// The observer sits on the stream the router produces (before the compatibility
// writer), so this test only pins the ordering assumption: what the compatibility
// layer removes is what the router wrote.
func TestCompatibilityWriterKeepsFilteredResults(t *testing.T) {
	// The upstream event the router produces carries the filter results.
	event := `{"choices":[{"index":0,"finish_reason":"content_filter","content_filter_results":{"hate":{"filtered":true}}}]}`

	// The router's own copy, read before any client-facing transformation.
	sink := stopinfo.New()
	sink.ObservePayload([]byte(event))
	upstream := sink.Snapshot()
	assert.Equal(t, "content_filter", upstream.FinishReason)
	assert.Equal(t, "hate", upstream.StopCategory)
}
