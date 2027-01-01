package proxy

// What the CLIENT's request carried as images and documents, described in the
// spend log without the images themselves.
//
// The fields exist for the security question "was this the same picture the
// provider refused last time, and for whom", which the router could not answer
// before: air.logs knew the number of images the MODEL was asked to generate
// (ImageCount) and nothing about what the request carried. Images are not
// stored, so their sha256 is the only correlator -- and it has to be written
// from the first request on, because a fingerprint cannot be calculated
// retroactively.
//
// The analysis runs on the body the router already parsed and, for the hashes,
// in the background after the request has been sent (see
// RequestLogContext.hashInputImages): a large base64 payload costs a few
// milliseconds to fingerprint, and that must not stand between the client and
// the provider.
//
// The walk itself is jsonscan, not a map[string]any decode: a decode pays for
// every tool schema and every turn of history even though only the type (and,
// for a match, a couple more fields) of each content part is ever read, and a
// substring gate in front of it ("does the body contain \"file") still fires on
// an ordinary tool parameter named file_path -- the decode then runs anyway on
// a request that carries no media at all.

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"strings"
	"sync"

	goccyjson "github.com/goccy/go-json"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// inputImagePart is one inline image of the request.
type inputImagePart struct {
	mediaType string // e.g. "image/png"; "" when the part names none
	// data is the payload as the body carries it: the base64 text for both a
	// data URL and an Anthropic base64 source (base64 is true), or raw bytes
	// when the caller already decoded them. decodedLen is the byte length the
	// payload decodes to.
	data       []byte
	base64     bool
	decodedLen int
}

// inputMediaInfo is a request's media, as the spend event describes it.
type inputMediaInfo struct {
	images    []inputImagePart
	documents int
	// imageURLs counts images given by URL: no bytes to hash, and the router
	// does not fetch them just to fingerprint a request it already forwarded.
	imageURLs int
	// imageFiles counts images referenced by a provider file id: no bytes of
	// their own, and not a URL either.
	imageFiles int

	mu       sync.Mutex
	hashes   []string
	hashed   bool
	done     chan struct{}
	hashOnce sync.Once
}

// imageCount is the number of images the request carried: inline, by URL and
// by file id.
func (m *inputMediaInfo) imageCount() int {
	if m == nil {
		return 0
	}
	return len(m.images) + m.imageURLs + m.imageFiles
}

// imagesBytes is the decoded size of the request's inline images.
func (m *inputMediaInfo) imagesBytes() int64 {
	if m == nil {
		return 0
	}
	var total int64
	for _, image := range m.images {
		total += int64(image.decodedLen)
	}
	return total
}

// imageFormats lists the distinct media types of the request's inline images.
func (m *inputMediaInfo) imageFormats() []string {
	if m == nil {
		return nil
	}
	seen := make(map[string]struct{}, len(m.images))
	formats := make([]string, 0, len(m.images))
	for _, image := range m.images {
		if image.mediaType == "" {
			continue
		}
		if _, ok := seen[image.mediaType]; ok {
			continue
		}
		seen[image.mediaType] = struct{}{}
		formats = append(formats, image.mediaType)
	}
	return formats
}

// sha256s returns the fingerprints of the request's inline images, waiting for
// the background pass if it is still running. A pass that has not finished by
// the time the event is built is completed here rather than left out of the
// row: a fingerprint cannot be calculated retroactively, so a missing one is
// lost for good.
func (m *inputMediaInfo) sha256s() []string {
	if m == nil || len(m.images) == 0 {
		return nil
	}
	m.hashInBackground()
	m.mu.Lock()
	done := m.done
	m.mu.Unlock()
	<-done
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.hashes
}

// hashInBackground fingerprints the request's inline images on another
// goroutine. The work is bounded by the request's own bodies (the maximum body
// size the router accepts), so it cannot grow into an unbounded task. The
// background pass starts as soon as the media is known -- before the credential
// is picked, so a request rejected before any upstream send still has its
// fingerprints.
func (m *inputMediaInfo) hashInBackground() {
	if m == nil || len(m.images) == 0 {
		return
	}
	m.hashOnce.Do(func() {
		done := make(chan struct{})
		m.mu.Lock()
		m.done = done
		m.mu.Unlock()
		go func() {
			hashes := make([]string, 0, len(m.images))
			for _, image := range m.images {
				if decoded, ok := imageBytesForHash(image); ok {
					sum := sha256.Sum256(decoded)
					hashes = append(hashes, hex.EncodeToString(sum[:]))
				}
			}
			m.mu.Lock()
			m.hashes = hashes
			m.hashed = true
			m.mu.Unlock()
			close(done)
		}()
	})
}

// imageBytesForHash returns the bytes a fingerprint is taken over: the DECODED
// image, not the spelling of its base64. Two requests carrying the same picture
// with different padding (or a data URL in one and a base64 source in the
// other) must produce one hash. A payload that does not decode as base64 is
// hashed as it stands, so the field is never silently empty.
func imageBytesForHash(image inputImagePart) ([]byte, bool) {
	if len(image.data) == 0 {
		return nil, false
	}
	if !image.base64 {
		return image.data, true
	}
	if decoded, err := base64.StdEncoding.DecodeString(string(image.data)); err == nil && len(decoded) > 0 {
		return decoded, true
	}
	// Unpadded base64 (some clients omit the trailing "=") is valid input for a
	// provider; decode it the same way.
	if decoded, err := base64.RawStdEncoding.DecodeString(strings.TrimRight(string(image.data), "=")); err == nil && len(decoded) > 0 {
		return decoded, true
	}
	// A payload that does not decode as base64 (encoded by no spelling we
	// know): hash it as it stands so a real payload is never silently dropped.
	return image.data, true
}

// analyzeInputMedia reads the images and documents a client request carries.
// It is a thin wrapper around analyzeRequestMedia for the one caller
// (inline_images.go) that has no use for mediaNeeds; see analyzeRequestMedia
// for the walk itself.
func analyzeInputMedia(body []byte, format visionBodyFormat) *inputMediaInfo {
	media, _ := analyzeRequestMedia(body, format)
	return media
}

// analyzeRequestMedia walks a client request once for both of its callers:
// the media the spend log describes (images and documents -- inputMediaInfo)
// and what the request requires of the serving credential (audio, client/server
// video -- mediaNeeds, media_routing.go). It understands the three body
// shapes the router accepts:
//
//   - /v1/chat/completions: messages[].content[] with image_url / image /
//     file / document / input_audio / video_url parts;
//   - /v1/responses: input[].content[] with input_image / input_file /
//     input_audio / video_url parts, plus the video history item types
//     (video_metadata_call(_output), video_read_call(_output),
//     input_video_reference) and a top-level input_audio item;
//   - /v1/messages: messages[].content[] with image / document / video
//     blocks (including nested tool_result content).
//
// Only messages[]/input[] is scanned, and only each item's own content/output
// array and each part's own fields -- tool definitions and everything else
// next to it are skipped as bytes, never decoded. A request with no media
// pays for walking past the conversation's own bytes (unavoidable: that is
// how the scan knows where one part ends and the next begins) but allocates
// nothing for it, unlike a map[string]any decode of the whole body.
//
// instructions (structured instructions RequestToChat also accepts as input
// items) and tools (a video_read tool declaring its execution mode) are
// comparatively small and read separately, with detectMediaNeeds's own
// scanMediaInput/scanMediaTools -- unlike messages[]/input[], folding them in
// here would not save a second walk of the conversation's own bytes.
//
// A multipart image edit (`/v1/images/edits`) is not analyzed here: its
// pictures are the request's own operation inputs rather than conversation
// media, and its base64 rarely repeats across requests.
func analyzeRequestMedia(body []byte, format visionBodyFormat) (*inputMediaInfo, mediaNeeds) {
	var needs mediaNeeds
	if len(body) == 0 {
		return nil, needs
	}
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return nil, needs
	}
	if raw, ok := top.Raw("instructions"); ok {
		scanMediaInput(raw, &needs)
		needs.instructionsMedia = needs.any()
	}
	if raw, ok := top.Raw("tools"); ok {
		scanMediaTools(raw, &needs)
	}
	itemsRaw, ok := top.Raw(visionItemsKey(format))
	if !ok {
		return nil, needs
	}
	media := &inputMediaInfo{}
	collectRequestMediaItems(itemsRaw, format, media, &needs)
	if len(media.images) == 0 && media.documents == 0 && media.imageURLs == 0 && media.imageFiles == 0 {
		media = nil
	}
	return media, needs
}

// collectRequestMediaItems walks the request's conversation items once,
// gathering the image/document parts of every turn (history included: the
// whole request carried them) and, on /v1/responses, the video history item
// types.
func collectRequestMediaItems(itemsRaw []byte, format visionBodyFormat, media *inputMediaInfo, needs *mediaNeeds) {
	if elements, ok := jsonscan.ScanArray(itemsRaw); ok {
		for _, raw := range elements {
			collectRequestMediaItem(raw, format, media, needs)
		}
		return
	}
	// A Responses request may give a single item as an object instead of a
	// one-element array; the converter accepts that shape, so this pass has
	// to read it too. ScanTop (inside collectRequestMediaItem) rejects
	// anything that is neither an object nor reaches here from the array
	// branch above, so a malformed items value (null, a string, a number) is
	// simply skipped.
	collectRequestMediaItem(itemsRaw, format, media, needs)
}

// collectRequestMediaItem reads one conversation item's content/output array,
// and -- only for /v1/responses, the one shape that has them -- the item's
// own type for a top-level input_audio item or a video history item.
// Chat/Messages messages[] items carry neither, matching
// detectMediaNeeds's own scanMediaMessages (no item-type check there either).
func collectRequestMediaItem(raw []byte, format visionBodyFormat, media *inputMediaInfo, needs *mediaNeeds) {
	item, ok := jsonscan.ScanTop(raw)
	if !ok {
		return
	}
	itemType := rawTopString(item, "type")
	if format == visionFormatResponses {
		switch itemType {
		case "input_audio":
			needs.audio = true
		case "input_video_reference":
			markVideoExecution(rawTopString(item, "execution"), needs)
		case "video_url", "input_video":
			needs.videoInputClient = true
		case "video_metadata_call", "video_metadata_call_output", "video_read_call", "video_read_call_output":
			markVideoExecution(rawTopString(item, "execution"), needs)
		}
	}
	if content, ok := item.Raw("content"); ok {
		collectRequestMediaParts(content, format, media, needs, 0)
	}
	// A function_call_output item's "output" array is a tool result, not the
	// conversation turn itself: audio there only requires passthrough
	// (toolOutputAudio), and only on /v1/responses -- scanMediaMessages's
	// Chat/Messages items have no "output" field to begin with.
	if output, ok := item.Raw("output"); ok {
		if format != visionFormatResponses {
			collectRequestMediaParts(output, format, media, needs, 0)
			return
		}
		var outNeeds mediaNeeds
		collectRequestMediaParts(output, format, media, &outNeeds, 0)
		needs.audio = needs.audio || outNeeds.audio
		needs.toolOutputAudio = needs.toolOutputAudio || (itemType == "function_call_output" && outNeeds.audio)
		needs.videoReadClient = needs.videoReadClient || outNeeds.videoReadClient
		needs.videoInputClient = needs.videoInputClient || outNeeds.videoInputClient
		needs.videoServer = needs.videoServer || outNeeds.videoServer
	}
}

// collectRequestMediaParts reads one content array, descending into nested
// tool-result content (depth-capped, like detectMediaNeeds's own
// scanMediaParts: a conversation nests a handful of levels deep at most).
func collectRequestMediaParts(partsRaw []byte, format visionBodyFormat, media *inputMediaInfo, needs *mediaNeeds, depth int) {
	if depth > 4 {
		return
	}
	elements, ok := jsonscan.ScanArray(partsRaw)
	if !ok {
		return
	}
	for _, raw := range elements {
		part, ok := jsonscan.ScanTop(raw)
		if !ok {
			continue
		}
		switch rawTopString(part, "type") {
		case "image_url", "input_image", "image":
			addInputImage(part, format, media)
		case "document", "input_file", "file":
			media.documents++
		case "input_audio":
			needs.audio = true
		case "input_video_reference":
			markVideoExecution(rawTopString(part, "execution"), needs)
		case "video_url", "input_video":
			needs.videoInputClient = true
		case "video":
			// Messages API video block (Anthropic-compatible providers accept
			// it; MessagesToChat preserves it as a {"type":"video"} part).
			needs.videoInputClient = true
		}
		if nested, ok := part.Raw("content"); ok {
			collectRequestMediaParts(nested, format, media, needs, depth+1)
		}
	}
}

// addInputImage records one image part: inline bytes with its media type, or a
// URL when that is all the part has.
func addInputImage(part *jsonscan.Top, format visionBodyFormat, media *inputMediaInfo) {
	url, source := inputImageSource(part, format)
	switch {
	case url != "" && isInlineImageURL(url):
		mediaType, data, decodedLen := splitImageDataURL(url)
		if len(data) == 0 {
			// A data URL that carries no base64 payload (empty, or not
			// base64-encoded and so not forwarded as bytes): counted as an
			// inline image, but there are no bytes to hash -- hashing an empty
			// payload would put the empty-string sha256 in the log.
			media.images = append(media.images, inputImagePart{mediaType: mediaType})
			return
		}
		media.images = append(media.images, inputImagePart{
			mediaType: mediaType, data: data, base64: true, decodedLen: decodedLen,
		})
	case url != "":
		media.imageURLs++
	case source != nil:
		mediaType := rawTopString(source, "media_type")
		encoded := rawTopString(source, "data")
		if encoded == "" {
			return
		}
		media.images = append(media.images, inputImagePart{
			mediaType:  strings.ToLower(mediaType),
			data:       []byte(encoded),
			base64:     true,
			decodedLen: base64DecodedLen(encoded),
		})
	default:
		// An image part with neither a URL nor a source (a Responses file_id):
		// counted as an image, but it is not a URL.
		media.imageFiles++
	}
}

// inputImageSource returns an image part's URL, or its Anthropic-shaped
// source when the part carries the bytes inline.
func inputImageSource(part *jsonscan.Top, format visionBodyFormat) (string, *jsonscan.Top) {
	if format == visionFormatMessages || rawTopString(part, "type") == "image" {
		if sourceRaw, ok := part.Raw("source"); ok {
			if source, ok := jsonscan.ScanTop(sourceRaw); ok {
				if data := rawTopString(source, "data"); data != "" {
					return "", source
				}
				if url := rawTopString(source, "url"); url != "" {
					return url, nil
				}
			}
		}
	}
	if imageURLRaw, ok := part.Raw("image_url"); ok {
		if url, ok := rawStringValue(imageURLRaw); ok {
			return url, nil
		}
		if imageURL, ok := jsonscan.ScanTop(imageURLRaw); ok {
			return rawTopString(imageURL, "url"), nil
		}
	}
	if url := rawTopString(part, "url"); url != "" {
		return url, nil
	}
	return "", nil
}

// rawTopString reads name off top as a JSON string, "" when absent or not a
// string -- the jsonscan counterpart of a `.(string)` type assertion on a
// decoded map[string]any value.
func rawTopString(top *jsonscan.Top, name string) string {
	raw, ok := top.Raw(name)
	if !ok {
		return ""
	}
	value, _ := rawStringValue(raw)
	return value
}

// rawStringValue decodes raw as a JSON string. ok is false for anything else
// (an object, a number, null, ...), matching a `.(string)` type assertion.
func rawStringValue(raw []byte) (string, bool) {
	return rawJSONString(goccyjson.RawMessage(raw))
}

// isInlineImageURL reports whether a URL carries the image's bytes. Only the
// scheme is inspected: lowering the whole URL would copy a multi-megabyte
// base64 payload for a prefix check.
func isInlineImageURL(url string) bool {
	return len(url) >= 5 && strings.EqualFold(url[:5], "data:")
}

// splitImageDataURL splits a data URL into its media type, its base64 payload
// and the decoded length. A data URL that is not base64-encoded yields no
// payload: there is nothing to hash that a provider would have received.
func splitImageDataURL(url string) (mediaType string, data []byte, decodedLen int) {
	header, payload, ok := strings.Cut(url, ",")
	if !ok {
		return "", nil, 0
	}
	// The header is a short prefix (data:<type>;base64); the payload is what must
	// not be touched. A header longer than the type can be is not a data URL this
	// code understands, so nothing is sliced out of the payload.
	if len(header) > 256 {
		return "", nil, 0
	}
	// The scheme was validated case-insensitively (isInlineImageURL); remove its
	// five bytes rather than the lowercase spelling, or an uppercase DATA: URL
	// leaves "DATA:image/png" as the format.
	mediaType = header[5:]
	if idx := strings.IndexByte(mediaType, ';'); idx >= 0 {
		mediaType = mediaType[:idx]
	}
	mediaType = strings.ToLower(strings.TrimSpace(mediaType))
	if !strings.Contains(strings.ToLower(header), ";base64") {
		return mediaType, nil, 0
	}
	return mediaType, []byte(payload), base64DecodedLen(payload)
}

// base64DecodedLen is the byte length a base64 payload decodes to, without
// decoding it: the value is only logged, and a wrong byte of it never matters
// as much as the allocation a full decode of a multi-megabyte string costs.
func base64DecodedLen(encoded string) int {
	trimmed := strings.TrimRight(encoded, "=")
	return len(trimmed) * 3 / 4
}
