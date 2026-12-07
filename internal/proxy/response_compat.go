package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strings"
	"sync"

	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
)

type responseCompatContextKey struct{}

type responseStreamErrorSink interface {
	setStreamError(error)
}

type responseCompatRequest struct {
	RequestID      string
	RequestedModel string
	IncludeUsage   bool
	Streaming      bool
}

func withResponseCompatRequest(r *http.Request) (*http.Request, *responseCompatRequest) {
	info := &responseCompatRequest{}
	return r.WithContext(context.WithValue(r.Context(), responseCompatContextKey{}, info)), info
}

func responseCompatRequestFromContext(ctx context.Context) *responseCompatRequest {
	info, _ := ctx.Value(responseCompatContextKey{}).(*responseCompatRequest)
	return info
}

func clientRequestedStreamUsage(body []byte) bool {
	var request map[string]any
	if json.Unmarshal(body, &request) != nil {
		return false
	}
	options, _ := request["stream_options"].(map[string]any)
	includeUsage, _ := options["include_usage"].(bool)
	return includeUsage
}

func applyLiteLLMRequestCompatibility(path string, body []byte) []byte {
	if path != "/v1/embeddings" {
		return body
	}
	var request map[string]any
	if json.Unmarshal(body, &request) != nil {
		return body
	}
	if _, exists := request["encoding_format"]; exists {
		return body
	}
	request["encoding_format"] = "float"
	compatible, err := json.Marshal(request)
	if err != nil {
		return body
	}
	return compatible
}

type responseCompatibilityWriter struct {
	credentialHeaders map[string]string
	target            http.ResponseWriter
	transformer       *compatlitellm.Transformer
	request           *http.Request
	// endpoint is the client-facing path, captured before proxying. The
	// orchestrator rewrites request.URL.Path to the provider path (e.g.
	// /v1/responses -> /v1/chat/completions when converting), and the URL is
	// shared with this request, so reading it at transform time would reshape
	// a Responses body as a chat completion.
	endpoint       string
	header         http.Header
	initialHeaders http.Header
	body           bytes.Buffer
	statusCode     int
	stream         bool
	streamPipe     *io.PipeWriter
	streamDone     chan error
	streamErr      error
	closeOnce      sync.Once
	closeErr       error
	// costInjector and streamCostInjector, when set, let the router re-add
	// its own final cost to the body/stream after the LiteLLM transform has
	// already stripped any provider-reported cost from "usage" -- see
	// wireCostInjectionForCompatWriter in client_cost.go. Set from
	// proxyRequest, once logCtx exists -- which is after this writer is
	// already constructed in WithResponseCompatibility, hence the late,
	// mutable fields rather than constructor parameters.
	costInjector       func([]byte) []byte
	streamCostInjector func(io.Reader) io.Reader
}

func newResponseCompatibilityWriter(
	target http.ResponseWriter,
	transformer *compatlitellm.Transformer,
	request *http.Request,
) *responseCompatibilityWriter {
	initial := target.Header().Clone()
	return &responseCompatibilityWriter{
		target:         target,
		transformer:    transformer,
		request:        request,
		endpoint:       request.URL.Path,
		header:         initial.Clone(),
		initialHeaders: initial,
	}
}

func (w *responseCompatibilityWriter) Header() http.Header {
	return w.header
}

func (w *responseCompatibilityWriter) WriteHeader(statusCode int) {
	if w.statusCode != 0 {
		return
	}
	w.statusCode = statusCode
	contentType := strings.ToLower(w.header.Get("Content-Type"))
	if statusCode < http.StatusBadRequest && strings.Contains(contentType, "text/event-stream") {
		w.startStream()
	}
}

func (w *responseCompatibilityWriter) Write(body []byte) (int, error) {
	if w.statusCode == 0 {
		w.WriteHeader(http.StatusOK)
	}
	if w.stream {
		return w.streamPipe.Write(body)
	}
	n, err := w.body.Write(body)
	if err != nil || !w.shouldDetectStream() || !looksLikeEventStream(w.body.Bytes()) {
		return n, err
	}
	if err := w.startBufferedStream(); err != nil {
		return 0, err
	}
	return n, nil
}

func (w *responseCompatibilityWriter) Flush() {
	_ = w.FlushError()
}

func (w *responseCompatibilityWriter) FlushError() error {
	return nil
}

func (w *responseCompatibilityWriter) Unwrap() http.ResponseWriter {
	return w.target
}

func (w *responseCompatibilityWriter) setStreamError(err error) {
	if w.streamErr == nil {
		w.streamErr = err
	}
}

func (w *responseCompatibilityWriter) Close() error {
	w.closeOnce.Do(func() {
		if w.statusCode == 0 {
			w.statusCode = http.StatusOK
		}
		if !w.stream && w.shouldDetectStream() && looksLikeEventStream(w.body.Bytes()) {
			w.closeErr = w.startBufferedStream()
		}
		if w.stream {
			if w.closeErr != nil {
				return
			}
			if w.streamErr != nil {
				w.closeErr = w.streamPipe.CloseWithError(w.streamErr)
			} else {
				w.closeErr = w.streamPipe.Close()
			}
			if streamErr := <-w.streamDone; w.closeErr == nil {
				w.closeErr = streamErr
			}
			return
		}

		providerHeaders, preservedHeaders := w.splitHeaders()
		result := w.transformer.Transform(w.compatContext(), compatlitellm.Response{
			StatusCode: w.statusCode,
			Headers:    providerHeaders,
			Body:       w.body.Bytes(),
		})
		// Re-add the router's own cost after the transform: Transform already
		// stripped any provider-reported one from "usage", and cannot tell
		// AIR's own injected figure apart from that (see
		// wireCostInjectionForCompatWriter).
		if w.costInjector != nil && result.StatusCode >= http.StatusOK && result.StatusCode < http.StatusMultipleChoices {
			result.Body = w.costInjector(result.Body)
		}
		mergeHeaders(result.Headers, preservedHeaders)
		copyHeaders(w.target.Header(), result.Headers)
		w.target.Header().Set("Content-Length", itoa(len(result.Body)))
		w.target.WriteHeader(result.StatusCode)
		if len(result.Body) > 0 {
			_, w.closeErr = w.target.Write(result.Body)
		}
	})
	return w.closeErr
}

func (w *responseCompatibilityWriter) startStream() {
	w.stream = true
	providerHeaders, preservedHeaders := w.splitHeaders()
	headers := w.transformer.TransformHeaders(w.compatContext(), providerHeaders)
	mergeHeaders(headers, preservedHeaders)
	headers.Set("Content-Type", "text/event-stream")
	copyHeaders(w.target.Header(), headers)
	w.target.WriteHeader(w.statusCode)

	reader, writer := io.Pipe()
	w.streamPipe = writer
	w.streamDone = make(chan error, 1)
	go func() {
		stream := w.transformer.Stream(w.compatContext(), reader)
		// Same re-add-after-transform as Close(), for the streaming case:
		// Stream already strips any provider-reported cost from every
		// event's usage the same way Transform does for the whole body.
		if w.streamCostInjector != nil {
			stream = w.streamCostInjector(stream)
		}
		_, err := io.Copy(flushingWriter{target: w.target}, stream)
		_ = reader.CloseWithError(err)
		w.streamDone <- err
	}()
}

func (w *responseCompatibilityWriter) startBufferedStream() error {
	body := bytes.Clone(w.body.Bytes())
	w.body.Reset()
	w.startStream()
	_, err := w.streamPipe.Write(body)
	return err
}

func (w *responseCompatibilityWriter) shouldDetectStream() bool {
	if w.statusCode < http.StatusOK || w.statusCode >= http.StatusMultipleChoices {
		return false
	}
	info := responseCompatRequestFromContext(w.request.Context())
	return info != nil && info.Streaming
}

func looksLikeEventStream(body []byte) bool {
	trimmed := bytes.TrimSpace(body)
	return bytes.HasPrefix(trimmed, []byte("data:")) ||
		bytes.HasPrefix(trimmed, []byte("event:")) ||
		bytes.HasPrefix(trimmed, []byte("id:")) ||
		bytes.HasPrefix(trimmed, []byte("retry:")) ||
		bytes.HasPrefix(trimmed, []byte(":"))
}

// preservedRouterHeaders are the response headers the router writes itself
// after the compatibility writer has been constructed. The cost headers are
// computed only once the request's cost is known (setResponseCostHeader runs at
// the end of proxyRequest), so they are not in initialHeaders; without this set
// splitHeaders would hand them to the LiteLLM transformer as provider headers
// and TransformHeaders would drop them — a client served in
// response_compatibility: litellm never sees the cost header.
//
// The set is deliberately limited to the cost headers. Everything else the
// router adds late stays on the provider path: X-Credential-Name and the AIR
// signaling headers are internal and must not be surfaced to end users, and the
// compatibility layer dropping them is the existing, intended behaviour.
//
// The names are router-owned: setResponseCostHeader is the only writer and it
// is gated by the organization's response_cost_mode, and copyResponseHeaders
// already refuses to copy a provider's value under either name, so preserving
// them cannot leak an upstream header or bypass the policy.
var preservedRouterHeaders = map[string]struct{}{
	http.CanonicalHeaderKey(HeaderResponseCost):  {},
	http.CanonicalHeaderKey(HeaderCostBreakdown): {},
}

func (w *responseCompatibilityWriter) splitHeaders() (http.Header, http.Header) {
	provider := w.header.Clone()
	preserved := make(http.Header)
	for key, initialValues := range w.initialHeaders {
		if slices.Equal(provider.Values(key), initialValues) {
			preserved[key] = append([]string(nil), initialValues...)
			provider.Del(key)
		}
	}
	// Router-set cost headers are preserved even when they were added after the
	// constructor snapshot; the transformer must only filter provider headers.
	for key := range provider {
		if _, ok := preservedRouterHeaders[http.CanonicalHeaderKey(key)]; ok {
			preserved[key] = append([]string(nil), provider.Values(key)...)
			provider.Del(key)
		}
	}
	for name, value := range w.credentialHeaders {
		provider.Del(name)
		preserved.Set(name, value)
	}
	return provider, preserved
}

func (w *responseCompatibilityWriter) compatContext() compatlitellm.Context {
	ctx := compatlitellm.Context{Endpoint: w.endpoint}
	if info := responseCompatRequestFromContext(w.request.Context()); info != nil {
		ctx.RequestID = info.RequestID
		ctx.RequestedModel = info.RequestedModel
		ctx.IncludeUsage = info.IncludeUsage
	}
	return ctx
}

func copyHeaders(target, source http.Header) {
	for key := range target {
		target.Del(key)
	}
	for key, values := range source {
		target[key] = append([]string(nil), values...)
	}
}

func mergeHeaders(target, source http.Header) {
	for key, values := range source {
		target[key] = append([]string(nil), values...)
	}
}

type flushingWriter struct {
	target http.ResponseWriter
}

func (w flushingWriter) Write(body []byte) (int, error) {
	written, err := w.target.Write(body)
	if err == nil {
		if flusher, ok := w.target.(http.Flusher); ok {
			flusher.Flush()
		}
	}
	return written, err
}
