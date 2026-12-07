package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"

	"github.com/mixaill76/auto_ai_router/internal/converter"
)

// ==================== Client-facing cost exposure ====================
//
// The request's cost can travel to the client in the response body, as the
// usage object's "cost" field -- the usage.cost convention OpenRouter uses.
// The node's server.response_cost_in_body turns it on for every client of
// the text endpoints; an organization's response_cost_in_body turns it on
// for that organization. Independent of response_cost_mode
// (setResponseCostHeader's X-Total-Cost/X-Cost-Breakdown headers): the body
// also works for streaming, where the headers are long gone by the time
// usage is known.
//
// The figure is clientCost: the spend log's own pricing (prepareBillableUsage
// and priceUsage) applied to the usage known when the response, or the
// stream event carrying usage, is written. A JSON response therefore reports
// exactly what is billed. A stream reports it in every event that carries
// usage, from the usage accumulated for the spend log so far, once that holds
// some; its last value is the total, except where the spend log still
// corrects usage after that event (an error or abort after it, the local
// estimates the finalizer makes when a provider reported no or partial
// usage).
//
// While cost is on, "cost" under usage belongs to the router: a provider's
// own figure (aggregators report one) is replaced, or removed where the
// router has none to put there, so the client never reads the provider's
// price under usage.cost. The provider's other fields stay as they are. The provider's figure has already been read for
// reconciliation (provider_reported_cost) from the bytes before the rewrite.
//
// Every rewrite splices the original bytes (see spliceBytesFrom) instead of
// decoding and remarshaling the document: a remarshal would re-sort keys and
// re-escape "<", ">" and "&" anywhere in the response, not just in "usage".

// shouldExposeCostToClient reports whether the response to this request
// carries usage.cost: the node's response_cost_in_body covers it (see
// costInBody), or its organization opted in.
func shouldExposeCostToClient(logCtx *RequestLogContext) bool {
	return logCtx != nil && (logCtx.costInBody || logCtx.OrganizationPolicy.ReturnsCostInBody())
}

// isCostInBodyPath reports whether the node's response_cost_in_body applies
// to a request path: the endpoints whose responses carry usage.
func isCostInBodyPath(path string) bool {
	switch strings.TrimSuffix(path, "/") {
	case "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages", "/v1/embeddings",
		"/v1/images/generations", "/v1/images/edits":
		return true
	}
	return false
}

// clientCost is the cost a successful response reports for usage: what the
// spend log would bill for it if the request ended now. It works on a copy,
// so it never changes the usage the spend log will price, and needs no spend
// log sink. ok is false when the usage has no price.
func (p *Proxy) clientCost(logCtx *RequestLogContext, usage *converter.TokenUsage) (float64, bool) {
	if p == nil || logCtx == nil {
		return 0, false
	}
	// The spend log bills a model without a price nothing when it used
	// nothing; the client gets no figure for it.
	if _, price := p.billingModelPrice(logCtx); price == nil {
		return 0, false
	}
	// No usage counts as none at all, as the spend log prices it.
	var billable converter.TokenUsage
	if usage != nil {
		billable = *usage
	}
	logCtx.prepareBillableUsage(&billable, "success")
	_, costs, err := p.priceUsage(logCtx, &billable, "success")
	if err != nil {
		return 0, false
	}
	return costs.TotalCost, true
}

// topLevelEntry is one key's value from topLevelEntries, plus where to start
// searching for its exact byte occurrence (see topLevelEntries).
type topLevelEntry struct {
	value      json.RawMessage
	searchFrom int
}

// topLevelEntries decodes a JSON object's own top-level key/value pairs
// (never descending into a value to look for the same key again), recording
// for each not just its raw bytes but the byte offset to search from to
// find that exact occurrence back in objectRaw.
//
// Searching from that offset (via spliceBytesFrom), instead of from the
// start of objectRaw (bytes.Index(objectRaw, value)), is what makes the
// splice land on the right occurrence: a map[string]json.RawMessage decode
// only gives the value's bytes, and a content-based search for those bytes
// can match an earlier, byte-identical span instead -- a sibling object
// with the same content (e.g. {"metadata":{"usage":{"prompt_tokens":10}},
// "usage":{"prompt_tokens":10}}) or a duplicate key (the last one, which is
// also what a standards-conforming decoder returns, since dec.Token()/
// dec.Decode() walk keys in document order and a later entry overwrites an
// earlier one here the same way). searchFrom is exactly where this decoder
// started reading this key's value, so an identical span anywhere before it
// can never be mistaken for it.
//
// ok=false if objectRaw isn't a well-formed JSON object.
func topLevelEntries(objectRaw []byte) (map[string]topLevelEntry, bool) {
	dec := json.NewDecoder(bytes.NewReader(objectRaw))
	tok, err := dec.Token()
	if err != nil {
		return nil, false
	}
	if delim, isDelim := tok.(json.Delim); !isDelim || delim != '{' {
		return nil, false
	}
	entries := make(map[string]topLevelEntry)
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, false
		}
		key, isString := keyTok.(string)
		if !isString {
			return nil, false
		}
		searchFrom := int(dec.InputOffset())
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return nil, false
		}
		entries[key] = topLevelEntry{value: raw, searchFrom: searchFrom}
	}
	if _, err := dec.Token(); err != nil { // closing '}'
		return nil, false
	}
	return entries, true
}

// spliceBytesFrom replaces the first occurrence of old found at or after
// byte offset from within frame, with replacement. Reports ok=false when
// old cannot be found there (from out of range, or old genuinely absent
// from frame[from:]).
func spliceBytesFrom(frame []byte, from int, old, replacement []byte) ([]byte, bool) {
	if from < 0 || from > len(frame) {
		return nil, false
	}
	offset := bytes.Index(frame[from:], old)
	if offset < 0 {
		return nil, false
	}
	offset += from
	result := make([]byte, 0, len(frame)+len(replacement)-len(old))
	result = append(result, frame[:offset]...)
	result = append(result, replacement...)
	result = append(result, frame[offset+len(old):]...)
	return result, true
}

// appendCostField sets "cost" on a JSON object's raw bytes to the given
// value: replaced in place via topLevelEntries+spliceBytesFrom if the key
// already exists (a provider-reported cost survives in non-compat mode --
// only the LiteLLM compatibility transform strips it, see dropProviderCost
// -- and an aggregator-style provider can send one), appended just before
// the closing brace otherwise. Never writes a second, duplicate "cost" key,
// which would be invalid JSON. Touches no other byte either way: no
// remarshal, no key reordering, no re-escaping.
func appendCostField(objectRaw []byte, cost float64) ([]byte, bool) {
	trimmed := bytes.TrimSpace(objectRaw)
	entries, ok := topLevelEntries(trimmed)
	if !ok {
		return nil, false
	}
	costField := []byte(strconv.FormatFloat(cost, 'f', -1, 64))
	if existing, has := entries["cost"]; has {
		return spliceBytesFrom(trimmed, existing.searchFrom, existing.value, costField)
	}
	inner := bytes.TrimSpace(trimmed[1 : len(trimmed)-1])
	result := make([]byte, 0, len(trimmed)+len(costField)+8)
	if len(inner) == 0 {
		result = append(result, trimmed[0])
	} else {
		result = append(result, trimmed[:len(trimmed)-1]...)
		result = append(result, ',')
	}
	result = append(result, `"cost":`...)
	result = append(result, costField...)
	result = append(result, '}')
	return result, true
}

// withClientCost returns a successful JSON response body with the router's
// usage.cost for usage, when its client gets one.
func (p *Proxy) withClientCost(logCtx *RequestLogContext, body []byte, usage *converter.TokenUsage) []byte {
	if !shouldExposeCostToClient(logCtx) {
		return body
	}
	cost, known := p.clientCost(logCtx, usage)
	withCost, _ := setUsageCost(body, cost, known)
	return withCost
}

// withoutCostField returns a JSON object's raw bytes without any top-level
// "cost" key, every occurrence of it: a repeated key would otherwise leave a
// provider's figure in the document next to the router's. The other entries
// keep their bytes. removed reports whether there was one; ok is false when
// objectRaw isn't a well-formed JSON object.
func withoutCostField(objectRaw []byte) (result []byte, removed bool, ok bool) {
	dec := json.NewDecoder(bytes.NewReader(objectRaw))
	tok, err := dec.Token()
	if err != nil {
		return nil, false, false
	}
	if delim, isDelim := tok.(json.Delim); !isDelim || delim != '{' {
		return nil, false, false
	}
	var kept [][]byte
	prevEnd := int(dec.InputOffset())
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, false, false
		}
		key, isString := keyTok.(string)
		if !isString {
			return nil, false, false
		}
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return nil, false, false
		}
		end := int(dec.InputOffset())
		// Between the previous value and this key there is only whitespace
		// and a comma, so the first quote is where this entry starts.
		start := prevEnd + bytes.IndexByte(objectRaw[prevEnd:end], '"')
		prevEnd = end
		if key == "cost" {
			removed = true
			continue
		}
		kept = append(kept, objectRaw[start:end])
	}
	if _, err := dec.Token(); err != nil { // closing '}'
		return nil, false, false
	}
	if !removed {
		return objectRaw, false, true
	}
	result = append(result, '{')
	result = append(result, bytes.Join(kept, []byte{','})...)
	result = append(result, '}')
	return result, true, true
}

// setCostField makes the router's figure the only "cost" of a JSON object:
// any existing one is removed, then cost is added when known. changed
// reports whether the bytes differ from objectRaw.
func setCostField(objectRaw []byte, cost float64, known bool) (result []byte, changed bool) {
	stripped, removed, ok := withoutCostField(bytes.TrimSpace(objectRaw))
	if !ok {
		return objectRaw, false
	}
	if !known {
		return stripped, removed
	}
	withCost, ok := appendCostField(stripped, cost)
	if !ok {
		return objectRaw, false
	}
	return withCost, true
}

// isJSONObject reports whether raw is a JSON object (not null, not a scalar).
func isJSONObject(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && trimmed[0] == '{'
}

// setUsageCost sets the cost of the "usage" object of a JSON document: a
// response body, or one SSE event's payload. A document without a usage
// object is returned unchanged.
func setUsageCost(document []byte, cost float64, known bool) ([]byte, bool) {
	entries, ok := topLevelEntries(document)
	if !ok {
		return document, false
	}
	usage, ok := entries["usage"]
	if !ok || !isJSONObject(usage.value) {
		return document, false
	}
	newUsage, changed := setCostField(usage.value, cost, known)
	if !changed {
		return document, false
	}
	result, ok := spliceBytesFrom(document, usage.searchFrom, usage.value, newUsage)
	if !ok {
		return document, false
	}
	return result, true
}

// rewriteUsageCost sets usage.cost in one SSE event's payload, in whichever
// place the protocol keeps its usage: top-level "usage" (Chat Completions,
// Completions, Messages' message_delta), or response.usage (the Responses
// API's events). message.usage (Messages' message_start) holds only the
// opening counts, so it gets no cost; a provider's figure there is removed.
// price is asked only when the payload has usage to price.
func rewriteUsageCost(payload []byte, price func() (float64, bool)) ([]byte, bool) {
	entries, ok := topLevelEntries(payload)
	if !ok {
		return payload, false
	}
	if usage, ok := entries["usage"]; ok && isJSONObject(usage.value) {
		cost, known := price()
		return setUsageCost(payload, cost, known)
	}
	for _, parent := range []string{"response", "message"} {
		nested, ok := entries[parent]
		if !ok || !isJSONObject(nested.value) {
			continue
		}
		cost, known := 0.0, false
		if parent == "response" {
			if inner, ok := topLevelEntries(nested.value); !ok || !isJSONObject(inner["usage"].value) {
				continue
			}
			cost, known = price()
		}
		newNested, changed := setUsageCost(nested.value, cost, known)
		if !changed {
			return payload, false
		}
		result, ok := spliceBytesFrom(payload, nested.searchFrom, nested.value, newNested)
		if !ok {
			return payload, false
		}
		return result, true
	}
	return payload, false
}

// ==================== Streams ====================

// sseCostRewriter puts the router's cost into the usage of the SSE events a
// stream sends the client. It works on whole events, reassembled across
// writes; an event split over several network reads waits for its end. From
// a provider error event on (the same recognizer the spend log uses, see
// extractStreamErrorEvent) no event gets a cost, and a provider's figure is
// still removed.
type sseCostRewriter struct {
	// price returns the cost to report in an event carrying payload.
	price func(payload []byte) (float64, bool)
	// beforeTail, when set, runs once when the stream ends, before its last
	// bytes are priced: it lets the usage observer take in an unterminated
	// last line, which it otherwise only does after the stream.
	beforeTail func()
	// upstreamError, when set, watches the provider's stream before a
	// converter, which can drop its error events or turn them into text; an
	// error there stops pricing too.
	upstreamError *proxyStreamErrorCapture
	// stopped is the response's streamCostStopped.
	stopped *atomic.Bool
	events  sseEventBuffer
}

// newSSECostRewriter returns the rewriter for a stream whose client gets
// usage.cost, nil otherwise. usage returns the usage to price for an event
// carrying payload: on a stream the handler reads as it goes, what the spend
// log has accumulated so far. An event gets a cost only once that holds
// some usage, or an image request's image counts: a stream cannot tell a
// report of all zeros from usage the spend log has not read (a Responses
// terminal event cut before its line ends, a usage object split over data
// lines), so it gives no figure rather than a wrong one. A nil usage means
// the stream has no usage to price, and only a provider's figure is removed.
// header (the response's, not yet written) loses its representation-integrity
// headers: the rewrite changes the bytes they cover.
func (p *Proxy) newSSECostRewriter(logCtx *RequestLogContext, header http.Header, usage func(payload []byte) *converter.TokenUsage, beforeTail func()) *sseCostRewriter {
	if !shouldExposeCostToClient(logCtx) {
		return nil
	}
	if header != nil {
		dropRepresentationIntegrityHeaders(header)
	}
	price := func(payload []byte) (float64, bool) {
		if usage == nil {
			return 0, false
		}
		u := usage(payload)
		var consumed converter.TokenUsage
		if u != nil {
			consumed = *u
		}
		consumed.ProviderCostUSD = 0 // the provider's figure is not usage
		if consumed.IsZero() && !logCtx.imageUsageReported() {
			return 0, false
		}
		return p.clientCost(logCtx, u)
	}
	return &sseCostRewriter{price: price, beforeTail: beforeTail, stopped: &logCtx.streamCostStopped}
}

// streamUsageSoFar is the usage a stream has reported so far, with a
// router-run tool loop's usage folded in the way the streaming log folds it.
func (logCtx *RequestLogContext) streamUsageSoFar() *converter.TokenUsage {
	if logCtx.TokenUsage == nil || logCtx.DeepSeekToolUsage == nil {
		return logCtx.TokenUsage
	}
	usage := *logCtx.TokenUsage
	applyDeepSeekToolUsageTo(&usage, logCtx.DeepSeekToolUsage)
	return &usage
}

// rewrite returns the bytes of chunk ready for the client: every event
// completed by it, rewritten. The incomplete rest is held for the next call;
// final releases it.
func (r *sseCostRewriter) rewrite(chunk []byte, final bool) []byte {
	if r == nil {
		return chunk
	}
	if final && r.beforeTail != nil {
		r.beforeTail()
		r.beforeTail = nil
	}
	if len(r.events.pending) == 0 && !mayNeedCostRewrite(chunk) && (final || endsWithSSEFrame(chunk)) {
		return chunk
	}
	out := r.events.next(chunk, final, r.rewriteEvent)
	if len(r.events.pending) > maxSSEModelRewriteLineBytes {
		// Far larger than any usage event: pass it on rather than buffer
		// without bound.
		out = append(out, r.events.pending...)
		r.events = sseEventBuffer{}
	}
	return out
}

// rewriteEvent rewrites one whole SSE event.
func (r *sseCostRewriter) rewriteEvent(event []byte) []byte {
	if !r.stopped.Load() && r.upstreamError != nil && r.upstreamError.Seen() {
		r.stopped.Store(true)
	}
	if !r.stopped.Load() && frameMayCarryStreamError(event) && extractStreamErrorEvent(event) != "" {
		r.stopped.Store(true)
	}
	if !bytes.Contains(event, sseUsageNeedle) {
		return event
	}
	payload := sseEventData(event)
	newPayload, changed := rewriteUsageCost(payload, func() (float64, bool) {
		if r.stopped.Load() {
			return 0, false
		}
		return r.price(payload)
	})
	if !changed {
		return event
	}
	return withSSEEventData(event, newPayload)
}

// mayNeedCostRewrite reports whether chunk could hold an event rewrite
// changes or one that stops pricing.
func mayNeedCostRewrite(chunk []byte) bool {
	return bytes.Contains(chunk, sseUsageNeedle) || frameMayCarryStreamError(chunk)
}

func endsWithSSEFrame(chunk []byte) bool {
	return bytes.HasSuffix(chunk, []byte("\n\n")) || bytes.HasSuffix(chunk, []byte("\r\n\r\n"))
}

// sseCostReader applies an sseCostRewriter to a stream that is copied rather
// than written chunk by chunk.
type sseCostReader struct {
	source   io.Reader
	rewriter *sseCostRewriter
	buf      []byte
	out      []byte
	err      error
}

func newSSECostReader(source io.Reader, rewriter *sseCostRewriter) io.Reader {
	if rewriter == nil {
		return source
	}
	return &sseCostReader{source: source, rewriter: rewriter, buf: make([]byte, 32*1024)}
}

func (r *sseCostReader) Read(dst []byte) (int, error) {
	for len(r.out) == 0 {
		if r.err != nil {
			return 0, r.err
		}
		n, err := r.source.Read(r.buf)
		r.out = r.rewriter.rewrite(r.buf[:n], err != nil)
		r.err = err
	}
	n := copy(dst, r.out)
	r.out = r.out[n:]
	return n, nil
}

// ==================== LiteLLM response-compatibility interop ====================
//
// response_compatibility: litellm (see response_compat.go) reshapes every
// response through compatlitellm.Transformer, which strips any usage cost it
// finds (dropProviderCost) and cannot tell the router's apart from a
// provider's. So the cost is added after the transform: the JSON body once
// written, the stream as it leaves the transformer. The stream runs on the
// compatibility writer's own goroutine, so it prices each event's own usage
// instead of reading the accumulators the handler is still updating. A no-op
// when w isn't that writer; whether cost is on is checked lazily, since w is
// wrapped before the organization policy is resolved.
func wireCostInjectionForCompatWriter(w http.ResponseWriter, proxy *Proxy, logCtx *RequestLogContext) {
	cw, ok := w.(*responseCompatibilityWriter)
	if !ok || cw == nil {
		return
	}
	cw.costInjector = func(body []byte) []byte {
		return proxy.withClientCost(logCtx, body, logCtx.TokenUsage)
	}
	cw.streamCostInjector = func(stream io.Reader) io.Reader {
		return newSSECostReader(stream, proxy.newSSECostRewriter(logCtx, nil, func(payload []byte) *converter.TokenUsage {
			return converter.ExtractTokenUsageWithOptions(payload, converter.TokenUsageExtractionOptions{})
		}, nil))
	}
}
