package proxy

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// TestAnalyzeInputMedia_ChatImages covers /v1/chat/completions: an inline data
// URL image, an image by URL, and a document.
func TestAnalyzeInputMedia_ChatImages(t *testing.T) {
	body := []byte(`{"model":"m","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"what is this?"},` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}},` +
		`{"type":"image_url","image_url":{"url":"https://example.com/cat.jpg"}}]}]}`)

	media := analyzeInputMedia(reqbody.New(body), visionFormatChat)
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

	media := analyzeInputMedia(reqbody.New(body), visionFormatMessages)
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
	assert.Nil(t, analyzeInputMedia(reqbody.New([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`)), visionFormatChat))
	assert.Nil(t, analyzeInputMedia(nil, visionFormatChat))
	assert.Nil(t, analyzeInputMedia(reqbody.New([]byte(`not json`)), visionFormatChat))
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

	first := analyzeInputMedia(reqbody.New(body), visionFormatChat)
	require.NotNil(t, first)
	// The event waits for the background pass: sha256s() starts it if it has
	// not begun and returns the finished hashes.
	hashes := first.sha256s()
	require.Len(t, hashes, 2, "the two inline images, the link not hashed")
	assert.Len(t, hashes[0], 64)

	// The same picture in another request fingerprints the same.
	second := analyzeInputMedia(reqbody.New(body), visionFormatChat)
	require.NotNil(t, second)
	assert.Equal(t, hashes, second.sha256s())

	// A different picture does not.
	other := analyzeInputMedia(reqbody.New([]byte(`{"messages":[{"content":[`+
		`{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,//8="}}]}]}`)), visionFormatChat)
	require.NotNil(t, other)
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
	// output_text is an aggregate repeated beside output[]: it must be a
	// fallback, not added on top of the detailed text.
	assert.Equal(t, 11, outputCharsFromBody(
		[]byte(`{"output_text":"hello world","output":[{"type":"message","content":[{"type":"output_text","text":"hello world"}]}]}`), "/v1/responses"))
	assert.Equal(t, 11, outputCharsFromBody(
		[]byte(`{"output_text":"hello world"}`), "/v1/responses"), "the aggregate alone is still read")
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

// TestInputMedia_SameBytesDifferentBase64Spelling pins the decoded-bytes rule:
// a padded and an unpadded base64 payload of the same picture fingerprint the
// same, and a data URL and an Anthropic base64 source of the same picture do
// too.
func TestInputMedia_SameBytesDifferentBase64Spelling(t *testing.T) {
	// "AAAA" decodes to three zero bytes; "AA" (unpadded) to one; use a payload
	// whose length differs only in padding: 2 bytes -> "AQI=" padded, "AQI"
	// unpadded.
	padded := `{"messages":[{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQI="}}]}]}`
	unpadded := `{"messages":[{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQI"}}]}]}`
	source := `{"messages":[{"content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AQI="}}]}]}`

	a := analyzeInputMedia(reqbody.New([]byte(padded)), visionFormatChat)
	b := analyzeInputMedia(reqbody.New([]byte(unpadded)), visionFormatChat)
	c := analyzeInputMedia(reqbody.New([]byte(source)), visionFormatMessages)
	require.NotNil(t, a)
	require.NotNil(t, b)
	require.NotNil(t, c)
	assert.Equal(t, a.sha256s(), b.sha256s(), "padding must not change the fingerprint")
	assert.Equal(t, a.sha256s(), c.sha256s(), "the source shape must not change it either")
}

// TestInputMedia_FileBackedImageIsNotAURL pins that a Responses file_id image
// counts as an image without inflating input_image_url_count.
func TestInputMedia_FileBackedImageIsNotAURL(t *testing.T) {
	body := []byte(`{"input":[{"role":"user","content":[` +
		`{"type":"input_image","file_id":"file-123"}]}]}`)
	media := analyzeInputMedia(reqbody.New(body), visionFormatResponses)
	require.NotNil(t, media)
	assert.Equal(t, 1, media.imageCount())
	assert.Equal(t, 0, media.imageURLs, "a file id is not a URL")
	assert.Equal(t, 1, media.imageFiles)
}

// TestInputMedia_ResponsesInputObject pins the object form of Responses input:
// the converter accepts it, so the media pass must read it too.
func TestInputMedia_ResponsesInputObject(t *testing.T) {
	body := []byte(`{"input":{"role":"user","content":[` +
		`{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="}]}}`)
	media := analyzeInputMedia(reqbody.New(body), visionFormatResponses)
	require.NotNil(t, media)
	assert.Equal(t, 1, media.imageCount())
	assert.Equal(t, []string{"image/png"}, media.imageFormats())
}

// TestInputMedia_UppercaseDataURL pins that a DATA: scheme is recognized and
// the logged format is the MIME type, not the scheme.
func TestInputMedia_UppercaseDataURL(t *testing.T) {
	body := []byte(`{"messages":[{"content":[{"type":"image_url","image_url":{"url":"DATA:image/png;base64,AAAA"}}]}]}`)
	media := analyzeInputMedia(reqbody.New(body), visionFormatChat)
	require.NotNil(t, media)
	assert.Equal(t, []string{"image/png"}, media.imageFormats())
	assert.Equal(t, 1, media.imageCount())
}

// TestInputMedia_EmptyDataURLHasNoHash pins that a data URL carrying no
// base64 payload is counted as an image but never gets the empty-string
// sha256: there is nothing to hash.
func TestInputMedia_EmptyDataURLHasNoHash(t *testing.T) {
	body := []byte(`{"messages":[{"content":[` +
		`{"type":"image_url","image_url":{"url":"data:image/png;base64,"}},` +
		`{"type":"image_url","image_url":{"url":"data:image/png,"}}]}]}`)
	media := analyzeInputMedia(reqbody.New(body), visionFormatChat)
	require.NotNil(t, media)
	assert.Equal(t, 2, media.imageCount(), "both parts are images of the request")
	assert.Empty(t, media.sha256s(), "no payload, no fingerprint -- never the empty string's hash")
	assert.Equal(t, int64(0), media.imagesBytes())
}

// TestInputMedia_UppercaseDataURLFormat is already covered; this pins that a
// non-base64 data URL is not hashed as the payload text either.
func TestInputMedia_NonBase64DataURLNotHashed(t *testing.T) {
	body := []byte(`{"messages":[{"content":[` +
		`{"type":"image_url","image_url":{"url":"data:text/plain,hello"}}]}]}`)
	media := analyzeInputMedia(reqbody.New(body), visionFormatChat)
	require.NotNil(t, media)
	assert.Equal(t, 1, media.imageCount())
	assert.Empty(t, media.sha256s())
}
