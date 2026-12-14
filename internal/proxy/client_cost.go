package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/google/uuid"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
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
// Every rewrite splices the original bytes at the scanned value offset instead of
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

// replaceJSONValue edits only the value at a byte offset supplied by jsonscan.
func replaceJSONValue(body []byte, offset, length int, replacement []byte) []byte {
	result := make([]byte, 0, len(body)-length+len(replacement))
	result = append(result, body[:offset]...)
	result = append(result, replacement...)
	return append(result, body[offset+length:]...)
}

// withClientCost returns a successful JSON response body with the router's
// usage.cost for usage, when its client gets one.
func (p *Proxy) withClientCost(logCtx *RequestLogContext, body []byte, usage *converter.TokenUsage) []byte {
	if !shouldExposeCostToClient(logCtx) {
		return body
	}
	cost, known := p.clientCost(logCtx, usage)
	withCost, _ := setUsageCost(body, "cost", cost, known)
	return withCost
}

// setCostField removes every provider cost and optionally writes the router's
// cost. Other members retain their original bytes and order, including duplicates.
func setCostField(objectRaw []byte, field string, cost float64, known bool) ([]byte, bool) {
	top, ok := jsonscan.ScanTop(objectRaw)
	if !ok {
		return objectRaw, false
	}
	hasProviderCost := top.Has("cost")
	if !hasProviderCost && !known {
		return objectRaw, false
	}

	var result []byte
	if hasProviderCost {
		result = make([]byte, 0, len(objectRaw))
		result = append(result, '{')
		top.RangeMembers(func(name string, member []byte) {
			if name == "cost" || (known && name == field) {
				return
			}
			if len(result) > 1 {
				result = append(result, ',')
			}
			result = append(result, member...)
		})
		if !known {
			return append(result, '}'), true
		}
	} else {
		if raw, offset, exists := top.RawSpan(field); exists {
			value := strconv.AppendFloat(nil, cost, 'f', -1, 64)
			return replaceJSONValue(objectRaw, offset, len(raw), value), true
		}
		// ScanTop verified the closing brace. Copy through the last member,
		// preserving whitespace in the existing object.
		trimmed := bytes.TrimSpace(objectRaw)
		withoutBrace := trimmed[:len(trimmed)-1]
		result = make([]byte, 0, len(trimmed)+len(field)+24)
		if len(bytes.TrimSpace(withoutBrace[1:])) == 0 {
			result = append(result, '{')
		} else {
			result = append(result, withoutBrace...)
		}
	}

	if len(result) > 1 {
		result = append(result, ',')
	}
	result = strconv.AppendQuote(result, field)
	result = append(result, ':')
	result = strconv.AppendFloat(result, cost, 'f', -1, 64)
	return append(result, '}'), true
}

func isJSONObject(raw []byte) bool {
	return len(raw) > 0 && raw[0] == '{'
}

// setUsageCost changes a buffered response's top-level usage object.
func setUsageCost(document []byte, field string, cost float64, known bool) ([]byte, bool) {
	top, _ := jsonscan.ScanTop(document)
	usage, offset, _ := top.RawSpan("usage")
	return setUsageCostAt(document, usage, offset, field, cost, known)
}

func setUsageCostAt(document, usage []byte, offset int, field string, cost float64, known bool) ([]byte, bool) {
	newUsage, changed := setCostField(usage, field, cost, known)
	if !changed {
		return document, false
	}
	return replaceJSONValue(document, offset, len(usage), newUsage), true
}

// rewriteUsageCost handles top-level usage (Chat Completions, Completions
// and Messages message_delta), response.usage (Responses), and message.usage
// (Messages message_start). The opening Messages counts carry no cost.
func rewriteUsageCost(payload []byte, field string, price func() (float64, bool)) ([]byte, bool) {
	top, _ := jsonscan.ScanTop(payload)
	if usage, offset, _ := top.RawSpan("usage"); isJSONObject(usage) {
		cost, known := price()
		return setUsageCostAt(payload, usage, offset, field, cost, known)
	}
	for _, parent := range []string{"response", "message"} {
		nested, offset, _ := top.RawSpan(parent)
		inner, _ := jsonscan.ScanTop(nested)
		usage, usageOffset, _ := inner.RawSpan("usage")
		if !isJSONObject(usage) {
			continue
		}
		var cost float64
		var known bool
		if parent == "response" {
			cost, known = price()
		}
		return setUsageCostAt(payload, usage, offset+usageOffset, field, cost, known)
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
	// beforeTail finalizes observed usage before pricing the end of the stream,
	// including a last data line without a newline.
	beforeTail func()
	// upstreamError, when set, watches the provider's stream before a
	// converter, which can drop its error events or turn them into text; an
	// error there stops pricing too.
	upstreamError *proxyStreamErrorCapture
	// observe updates usage from the original event before it is priced.
	observe func([]byte)
	field   string
	stopped bool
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
	field := logCtx.compatStreamCostField
	if field == "" {
		field = "cost"
	}
	return &sseCostRewriter{price: price, beforeTail: beforeTail, field: field}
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
	if r.observe == nil && r.beforeTail == nil && len(r.events.pending) == 0 && !mayNeedCostRewrite(chunk) && (final || endsWithSSEFrame(chunk)) {
		return chunk
	}
	out := r.events.next(chunk, final, func(event []byte) []byte {
		if r.observe != nil && len(event) > 0 {
			r.observe(event)
		}
		if final && r.beforeTail != nil {
			r.beforeTail()
		}
		return r.rewriteEvent(event)
	})
	if len(r.events.pending) > maxSSEModelRewriteLineBytes {
		if r.observe != nil {
			r.observe(r.events.pending)
		}
		out = append(out, r.events.pending...)
		r.events = sseEventBuffer{}
	}
	return out
}

// rewriteEvent rewrites one whole SSE event.
func (r *sseCostRewriter) rewriteEvent(event []byte) []byte {
	if !r.stopped && r.upstreamError != nil && r.upstreamError.Seen() {
		r.stopped = true
	}
	if !r.stopped && frameMayCarryStreamError(event) && extractStreamErrorEvent(event) != "" {
		r.stopped = true
	}
	if !mayCarryCostUsage(event) {
		return event
	}
	payload := sseEventData(event)
	newPayload, changed := rewriteUsageCost(payload, r.field, func() (float64, bool) {
		if r.stopped {
			return 0, false
		}
		return r.price(payload)
	})
	if !changed {
		return event
	}
	if r.field != "cost" && bytes.IndexByte(newPayload, '\n') >= 0 {
		// The compatibility transformer reads JSON from a single data line.
		var compact bytes.Buffer
		if err := json.Compact(&compact, newPayload); err != nil {
			return event
		}
		newPayload = compact.Bytes()
	}
	return withSSEEventData(event, newPayload)
}

// mayNeedCostRewrite reports whether chunk could hold an event rewrite
// changes or one that stops pricing.
func mayNeedCostRewrite(chunk []byte) bool {
	return mayCarryCostUsage(chunk) || frameMayCarryStreamError(chunk)
}

func mayCarryCostUsage(data []byte) bool {
	return bytes.Contains(data, sseUsageNeedle) || jsonscan.HasEscapedASCII(data)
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

// The compatibility transformer strips provider prices. Give the router's
// streaming cost a private per-response field so it survives transformation
// without exposing provider prices, even when an event bypasses rewriting.
func wireCostInjectionForCompatWriter(w http.ResponseWriter, proxy *Proxy, logCtx *RequestLogContext) {
	cw, ok := w.(*responseCompatibilityWriter)
	if !ok || cw == nil {
		return
	}
	cw.costInjector = func(body []byte) []byte {
		return proxy.withClientCost(logCtx, body, logCtx.TokenUsage)
	}
	field := "air_cost_" + uuid.NewString()
	logCtx.compatStreamCostField = field
	cw.streamCostField = field
}
