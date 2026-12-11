package proxy

import (
	"bytes"
	"encoding/json/jsontext"
	"io"
	"mime"
	"strings"
	"sync"
	"unicode/utf8"

	goccyjson "github.com/goccy/go-json"

	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// billingParamFields are the top-level members stripClientControlledBillingParams reads or removes.
var billingParamFields = []string{"service_tier", "deferred", "search_parameters", "background", "speed", "extra_body"}

// requestIdentityFields are the top-level members the session, client id, model and stream are read from.
var requestIdentityFields = []string{"model", "stream", "extra_body", "litellm_session_id", "session_id",
	"prompt_cache_key", "metadata", "safety_identifier", "user"}

// ingressDroppedFields are the internal-only members removed from every JSON request.
var ingressDroppedFields = [...]string{"litellm_session_id", "session_id", "inference_geo", "trace"}

// reasoningRequestFields are the top-level members requestReasoningDetails reads.
var reasoningRequestFields = []string{"reasoning_effort", "reasoning", "thinking", "thinking_budget", "thinkingBudget",
	"thinking_level", "thinkingLevel", "thinking_config", "thinkingConfig", "extra_body"}

// sanitizeBody is sanitizeAndExtractRequestBody as edits of b; the returned Body is nil.
func sanitizeBody(b *reqbody.Body, contentType string, isMessagesAPI bool) (sanitizedRequestBody, error) {
	mediaType, params, mediaTypeErr := mime.ParseMediaType(contentType)
	if mediaTypeErr != nil {
		if strings.EqualFold(mediaType, "multipart/form-data") ||
			strings.EqualFold(declaredMediaType(contentType), "multipart/form-data") {
			return sanitizedRequestBody{}, invalidMultipartError(mediaTypeErr)
		}
	} else if strings.EqualFold(mediaType, "multipart/form-data") {
		var result sanitizedRequestBody
		err := b.Apply(nil, func(body []byte) ([]byte, error) {
			var err error
			result, err = sanitizeMultipartRequestBody(body, params)
			if err != nil {
				return nil, err
			}
			return result.Body, nil
		})
		if err != nil {
			return sanitizedRequestBody{}, err
		}
		result.Body = nil
		result.Changed = b.Edited()
		return result, nil
	}
	if b.Len() == 0 || !b.Valid() {
		return sanitizedRequestBody{Changed: b.Edited()}, nil
	}
	return sanitizeJSONBody(b, isMessagesAPI)
}

// sanitizeJSONBody is sanitizeJSONRequestBody as edits of b, a JSON object.
func sanitizeJSONBody(b *reqbody.Body, isMessagesAPI bool) (sanitizedRequestBody, error) {
	var result sanitizedRequestBody
	var billing map[string]goccyjson.RawMessage
	if err := goccyjson.Unmarshal(b.Subset(billingParamFields...), &billing); err != nil {
		return sanitizedRequestBody{Changed: b.Edited()}, nil
	}
	stripped, serviceTiers, err := stripClientControlledBillingParams(billing)
	if err != nil {
		return sanitizedRequestBody{}, err
	}
	result.ServiceTiers = serviceTiers

	model, ok := b.String("model")
	if !ok {
		result.Changed = b.Edited()
		return result, nil
	}
	result.ModelID = model
	if stripped {
		for _, name := range billingParamFields {
			if value, kept := billing[name]; kept {
				if current, ok := b.Field(name); !ok || !bytes.Equal(current, value) {
					if err := b.Set(name, []byte(value)); err != nil {
						return sanitizedRequestBody{}, err
					}
				}
			} else if b.Has(name) {
				b.Delete(name)
			}
		}
	}

	var identity map[string]goccyjson.RawMessage
	if err := goccyjson.Unmarshal(b.Subset(requestIdentityFields...), &identity); err != nil {
		return sanitizedRequestBody{}, err
	}
	result.SessionID = extractSessionIDFromRawBody(identity)
	result.ClientID, result.ClientIDSource = clientIDWithSource(identity)
	for _, name := range ingressDroppedFields {
		if b.Has(name) {
			b.Delete(name)
		}
	}

	stream, _ := rawJSONBool(identity["stream"])
	result.Streaming = stream
	streamUsage := stream && (!b.Has("input") || b.Has("messages")) && !isMessagesAPI
	if streamUsage {
		options := make(map[string]goccyjson.RawMessage, 1)
		current, hasOptions := b.Field("stream_options")
		if hasOptions {
			options["stream_options"] = goccyjson.RawMessage(current)
		}
		if err := injectIncludeUsageRaw(options); err != nil {
			return sanitizedRequestBody{}, err
		}
		if merged := options["stream_options"]; !hasOptions || !bytes.Equal(current, merged) {
			if err := b.Set("stream_options", []byte(merged)); err != nil {
				return sanitizedRequestBody{}, err
			}
		}
	}
	result.Changed = b.Edited() || streamUsage
	return result, nil
}

// setModel sets the top-level model of b unless it already is model.
func setModel(b *reqbody.Body, model string) {
	if current, ok := b.String("model"); ok && current == model {
		return
	}
	_ = b.SetString("model", model)
}

// requestReasoningDetailsBody is requestReasoningDetails of b.
func requestReasoningDetailsBody(b *reqbody.Body) (bool, string, string) {
	return requestReasoningDetails(b.Subset(reasoningRequestFields...))
}

// isResponsesBody reports whether a request to path with body b is a Responses API request.
func isResponsesBody(path string, b *reqbody.Body) bool {
	return strings.Contains(path, "/responses") && b.Valid() && b.Has("input") && !b.Has("messages")
}

// webSearchRequestFields are the members extractWebSearchRequestUsage decodes, matched case-insensitively.
var webSearchRequestFields = []string{"web_search_options", "tools", "plugins"}

// webSearchUsageBody is extractWebSearchRequestUsage of b.
func webSearchUsageBody(b *reqbody.Body, contentType string) (bool, string) {
	if b.Len() == 0 || strings.HasPrefix(strings.ToLower(contentType), "multipart/form-data") || !b.Valid() {
		return false, ""
	}
	if hasFoldedName(b, webSearchRequestFields) {
		return extractWebSearchRequestUsage(b.Bytes(), contentType)
	}
	return extractWebSearchRequestUsage(b.Subset(webSearchRequestFields...), contentType)
}

const foldScanChunk = 32 << 10

var foldScanBuffers = sync.Pool{New: func() any {
	buf := make([]byte, 0, foldScanChunk)
	return &buf
}}

// hasFoldedName reports whether a JSON string in b's output equals one of names case-insensitively but not exactly.
func hasFoldedName(b *reqbody.Body, names []string) bool {
	r, err := b.Reader()
	if err != nil {
		return false
	}
	defer func() { _ = r.Close() }()
	window := 2
	for _, name := range names {
		window = max(window, 6*len(name)+2)
	}
	bufp := foldScanBuffers.Get().(*[]byte)
	defer foldScanBuffers.Put(bufp)
	buf := (*bufp)[:0]
	for eof := false; !eof; {
		n, err := r.Read(buf[len(buf):cap(buf)])
		buf = buf[:len(buf)+n]
		switch {
		case err == io.EOF:
			eof = true
		case err != nil:
			return false
		}
		limit := len(buf)
		if !eof {
			limit -= window
		}
		i := 0
		for i < limit {
			q := bytes.IndexByte(buf[i:limit], '"')
			if q < 0 {
				i = limit
				break
			}
			i += q + 1
			if foldedNameAt(buf[i:min(len(buf), i+window)], names) {
				return true
			}
		}
		buf = buf[:copy(buf, buf[i:])]
	}
	return false
}

// foldedNameAt reports whether p starts with the rest of a JSON string that folds to one of names without equalling it.
func foldedNameAt(p []byte, names []string) bool {
	if len(p) == 0 {
		return false
	}
	switch p[0] {
	case 't', 'T', 'p', 'P', 'w', 'W', '\\':
	default:
		return false
	}
	end := bytes.IndexByte(p, '"')
	if end < 0 {
		return false
	}
	name := p[:end]
	var quoted, unquoted [128]byte
	if bytes.IndexByte(name, '\\') >= 0 {
		if !bytes.Contains(name, []byte(`\u`)) || end+2 > len(quoted) {
			return false
		}
		src := append(append(quoted[:0], '"'), p[:end+1]...)
		var err error
		if name, err = jsontext.AppendUnquote(unquoted[:0], src); err != nil {
			return false
		}
	}
	for _, want := range names {
		if string(name) != want && foldsTo(name, want) {
			return true
		}
	}
	return false
}

// foldsTo reports whether name equals the lower-case ASCII want under Unicode simple case folding.
func foldsTo(name []byte, want string) bool {
	i := 0
	for j := 0; j < len(want); j++ {
		if i >= len(name) {
			return false
		}
		r, size := rune(name[i]), 1
		if r >= utf8.RuneSelf {
			r, size = utf8.DecodeRune(name[i:])
		}
		i += size
		c := rune(want[j])
		switch {
		case r == c, 'a' <= c && c <= 'z' && r == c-'a'+'A':
		case c == 's' && r == '\u017f', c == 'k' && r == '\u212a':
		default:
			return false
		}
	}
	return i == len(name)
}

// webSearchHiddenBody is openai.WebSearchResultsHidden of b.
func webSearchHiddenBody(b *reqbody.Body) bool {
	if !b.Contains(`"web_search"`) {
		return false
	}
	return openai.WebSearchResultsHidden(b.Subset("tools"))
}

// forcedStreamKeysBody is forcedStreamHasKeys of b.
func forcedStreamKeysBody(b *reqbody.Body) bool {
	return b.Contains(string(forcedStreamBestOfKey)) || b.Contains(string(forcedStreamBeamSearchKey))
}

// streamUsageRequestedBody is clientRequestedStreamUsage of b.
func streamUsageRequestedBody(b *reqbody.Body) bool {
	return clientRequestedStreamUsage(b.Subset("stream_options"))
}
