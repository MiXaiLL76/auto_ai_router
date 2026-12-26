package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	promanutils "github.com/mixaill76/auto_ai_router/internal/converter/proman/utils"
	"github.com/mixaill76/auto_ai_router/internal/proxy/modelutils"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

func clientResponseBodyForCredential(statusCode int, body []byte, _ *config.CredentialConfig, displayModel, requestID string) ([]byte, bool, bool) {
	if statusCode >= 400 {
		masked := maskedUpstreamErrorBody(statusCode, requestID, body)
		return masked, !bytes.Equal(body, masked), true
	}
	if statusCode >= 200 && statusCode < 300 {
		sanitized, changed := promanutils.SanitizeUpstreamJSONBody(body, displayModel)
		return sanitized, changed, false
	}
	return body, false, false
}

// statusCodeFromProviderBodyError classifies a provider's response body as
// an error, and maps it onto the status the client should see.
//
// The body is decoded into a map rather than a struct with string fields: a
// provider may put a NUMBER in "code" (an aggregator forwarding the upstream
// provider's own code verbatim), and a struct decode then fails with
// "cannot unmarshal number into Go struct field" -- taking the WHOLE
// document with it, including the "error" object nested beside it. That is
// the same principle upstreamerror.ExtractProviderErrorInfo follows for the
// nested error object itself: one mistyped field must not cost us the
// fields around it.
//
// A map decode has no such failure mode: a non-string value is simply not a
// string, and every other key is read normally. Only a body that is not JSON
// at all yields nothing.
func statusCodeFromProviderBodyError(statusCode int, body []byte) (int, bool) {
	success := statusCode >= http.StatusOK && statusCode < http.StatusMultipleChoices
	if !success && (statusCode < http.StatusBadRequest || statusCode == http.StatusTooManyRequests) {
		return 0, false
	}
	// Escaped keys and values still need decoding. Match the status key
	// rather than the value because "failed" is compared case-insensitively.
	if bytes.IndexByte(body, '\\') < 0 &&
		!bytes.Contains(body, []byte(`"error"`)) &&
		!bytes.Contains(body, []byte(`"status"`)) &&
		(success || (!bytes.Contains(body, []byte(`"code"`)) && !bytes.Contains(body, []byte(`"message"`)))) {
		return 0, false
	}

	var doc map[string]any
	if err := json.Unmarshal(body, &doc); err != nil {
		return 0, false
	}

	text := func(key string) string {
		s, _ := doc[key].(string)
		return s
	}
	raw := func(key string) json.RawMessage {
		value, ok := doc[key]
		if !ok {
			return nil
		}
		encoded, err := json.Marshal(value)
		if err != nil {
			return nil
		}
		return encoded
	}

	evtStatus := text("status")
	evtCode := text("code")
	evtMessage := text("message")

	responseStatus := ""
	var responseError json.RawMessage
	if response, ok := doc["response"].(map[string]any); ok {
		responseStatus, _ = response["status"].(string)
		if errValue, ok := response["error"]; ok {
			if encoded, err := json.Marshal(errValue); err == nil {
				responseError = encoded
			}
		}
	}

	// The provider's own words, codes and parameter are read ONCE, by the
	// reader every path shares (upstreamerror.ExtractProviderErrorInfo), so
	// that the status this function computes and the message the client is
	// given are read out of the same body in the same way. The paths used to
	// read it differently -- one of them descended into a nested "detail"
	// and read a machine-readable reason out of "metadata", the others did
	// not -- so the same body was a content refusal on one path and an
	// unclassified failure on another.
	info := upstreamerror.ProviderErrorInfo{}
	hasTopError := false
	hasResponseError := false
	for _, key := range []string{"type", "status", "code", "message"} {
		if text, ok := doc[key].(string); ok && text != "" {
			info.AddSignal(text)
		}
	}
	if responseStatus != "" {
		info.AddSignal(responseStatus)
	}
	if topError, ok := upstreamerror.ExtractProviderErrorInfo(raw("error")); ok {
		info.Merge(topError)
		hasTopError = true
	}
	if responseErr, ok := upstreamerror.ExtractProviderErrorInfo(responseError); ok {
		info.Merge(responseErr)
		hasResponseError = true
	}

	hasFailedStatus := strings.EqualFold(evtStatus, "failed") || strings.EqualFold(responseStatus, "failed")
	hasTopLevelError := strings.TrimSpace(evtCode) != "" || strings.TrimSpace(evtMessage) != ""

	if success {
		if !hasTopError && !hasResponseError && !hasFailedStatus {
			return 0, false
		}
		return upstreamerror.ClassifyProviderErrorInfo(info), true
	}

	if statusCode >= http.StatusBadRequest {
		if !hasTopError && !hasResponseError && !hasTopLevelError && !hasFailedStatus {
			return 0, false
		}
		mappedStatus := upstreamerror.ClassifyProviderErrorInfo(info)
		if mappedStatus == http.StatusTooManyRequests && statusCode != http.StatusTooManyRequests {
			return mappedStatus, true
		}
		// A content-policy refusal is the request's fault: the client gets
		// 400, as for any other refusal. A 403 about the key or the account
		// keeps its status.
		if statusCode == http.StatusForbidden && upstreamerror.IsContentPolicyRefusal(body) {
			return http.StatusBadRequest, true
		}
	}

	return 0, false
}

const maxProxyStreamErrorCaptureBytes = 256 * 1024

// proxyProviderStreamError reports an error event carried by an otherwise
// successful HTTP/SSE response. Most instances are detected after the response
// has already been forwarded to the client, so callers must not try to replace
// that response. beforeCommit is set only when streamToClient catches the
// terminal event before writing any downstream byte and has already replaced it
// with a normal HTTP error response.
type proxyProviderStreamError struct {
	payload      string
	statusCode   int
	beforeCommit bool
}

func (e proxyProviderStreamError) Error() string {
	return "provider sent terminal error event in stream: " + e.payload
}

// proxyStreamErrorCapture reconstructs SSE frames across arbitrary network
// reads. Keeping only the unfinished frame bounds memory for long successful
// streams while still recognizing an error JSON object split across reads.
// A converter may read the stream on its own goroutine while the cost
// rewriter asks Seen on another, hence mu.
type proxyStreamErrorCapture struct {
	mu      sync.Mutex
	pending []byte
	payload string
}

type proxyStreamErrorObserver struct {
	capture *proxyStreamErrorCapture
}

type readerReadCloser struct {
	io.Reader
	io.Closer
}

func (w proxyStreamErrorObserver) Write(chunk []byte) (int, error) {
	w.capture.Observe(chunk)
	return len(chunk), nil
}

func (c *proxyStreamErrorCapture) Observe(chunk []byte) string {
	if c == nil {
		return ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.payload != "" || len(chunk) == 0 {
		return c.payload
	}

	c.pending = append(c.pending, chunk...)
	for {
		frameEnd := nextSSEFrameEnd(c.pending)
		if frameEnd < 0 {
			break
		}
		frame := c.pending[:frameEnd]
		c.pending = c.pending[frameEnd:]
		if frameMayCarryStreamError(frame) {
			if payload := extractStreamErrorEvent(frame); payload != "" {
				c.payload = payload
				c.pending = nil
				return payload
			}
		}
	}

	if len(c.pending) > maxProxyStreamErrorCaptureBytes {
		start := len(c.pending) - maxProxyStreamErrorCaptureBytes
		c.pending = append([]byte(nil), c.pending[start:]...)
	}
	return ""
}

// Seen reports whether an error event has arrived, an unterminated last one
// included, without ending the capture as Finalize does.
func (c *proxyStreamErrorCapture) Seen() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.payload != "" {
		return true
	}
	return frameMayCarryStreamError(c.pending) && extractStreamErrorEvent(c.pending) != ""
}

func (c *proxyStreamErrorCapture) Finalize() string {
	if c == nil {
		return ""
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.payload != "" {
		return c.payload
	}
	if frameMayCarryStreamError(c.pending) {
		if payload := extractStreamErrorEvent(c.pending); payload != "" {
			c.payload = payload
		}
	}
	c.pending = nil
	return c.payload
}

func nextSSEFrameEnd(data []byte) int {
	lf := bytes.Index(data, []byte("\n\n"))
	crlf := bytes.Index(data, []byte("\r\n\r\n"))
	switch {
	case lf < 0 && crlf < 0:
		return -1
	case crlf < 0 || (lf >= 0 && lf < crlf):
		return lf + len("\n\n")
	default:
		return crlf + len("\r\n\r\n")
	}
}

// markProxyProviderStreamError records a streaming provider error. clientSaw
// is whatever the client actually received for it: the masked replacement
// body when the caller can still rewrite the response (an error caught
// before any bytes committed, see writeProviderStreamErrorBeforeCommit), or
// simply payload again when the error was only detected after streaming had
// already relayed those exact raw bytes through and nothing could be masked
// in hindsight (see resolveCapturedProviderStreamError).
func markProxyProviderStreamError(logCtx *RequestLogContext, statusCode int, payload string, clientSaw string) {
	if logCtx == nil || payload == "" {
		return
	}
	logCtx.Status = "failure"
	logCtx.HTTPStatus = statusCode
	logCtx.ErrorMsg = payload
	logCtx.noteErrorCode(statusCode, []byte(payload))
	logCtx.ErrorBodyRaw = extractErrorBodyRaw([]byte(payload))
	// The classifier reads THIS, not ErrorBodyRaw: the log copy above truncates
	// at maxErrorBodyRawBytes, which cut a large provider event mid-string
	// (a tool schema echoed back in the error) and left JSON that no longer
	// parsed, so a stated rate_limit_exceeded became a bare 502.
	logCtx.StreamErrorPayload = payload
	logCtx.ClientResponseBody = extractErrorBodyRaw([]byte(clientSaw))
	// statusCode only ever lands on 502 here via statusCodeFromErrorSignals'
	// own catch-all (no known keyword in the stream's terminal error event
	// matched) -- a genuinely classified mid-stream status (429/408/503/500)
	// never does, so this check alone safely identifies the unclassified case
	// without needing statusCodeFromProviderStreamError to report it explicitly.
	if statusCode == http.StatusBadGateway {
		logCtx.ErrorOrigin = ErrorOriginUnclassifiedStreamError
	}
}

// statusCodeFromProviderStreamError classifies a provider's terminal stream
// error event into the status the client should see.
//
// The decode goes through upstreamerror.ExtractProviderErrorInfo (a map decode)
// rather than a struct with string fields, for the same reason: a provider
// may send a NUMBER in "code", and a struct decode would then fail the whole
// object and lose the message that says what actually went wrong.
func statusCodeFromProviderStreamError(payload string) int {
	var evt struct {
		Type     string          `json:"type"`
		Error    json.RawMessage `json:"error"`
		Response struct {
			Status string          `json:"status"`
			Error  json.RawMessage `json:"error"`
		} `json:"response"`
	}
	if err := json.Unmarshal([]byte(payload), &evt); err != nil {
		return http.StatusBadGateway
	}

	// Responses events can carry the error on the event itself. Empty
	// placeholders do not override it, but a real nested error takes precedence.
	top, hasTop := upstreamerror.ExtractProviderErrorInfo(evt.Error)
	response, hasResponse := upstreamerror.ExtractProviderErrorInfo(evt.Response.Error)
	if evt.Type == "error" && !hasTop && !hasResponse {
		raw := []byte(payload)
		if flat, ok := upstreamerror.ExtractProviderErrorInfo(raw); ok {
			if upstreamerror.IsContentPolicyRefusal(raw) {
				return upstreamerror.ClassifyProviderErrorInfo(flat)
			}
			if rule, matched := upstreamerror.ClassifyProviderMessage(flat); matched {
				return rule.Status
			}
		}
	}

	// The same single reader the other paths use, so a terminal stream event
	// is read exactly like the body of a failed request: a nested "detail"
	// and a machine-readable reason are read here too, and a rule that names
	// the failure's code is matched against the provider's own code field.
	info := upstreamerror.ProviderErrorInfo{}
	if evt.Type != "" {
		info.AddSignal(evt.Type)
	}
	if evt.Response.Status != "" {
		info.AddSignal(evt.Response.Status)
	}
	info.Merge(top)
	info.Merge(response)
	return upstreamerror.ClassifyProviderErrorInfo(info)
}

// writeProviderStreamErrorBeforeCommit sends the masked body of a terminal stream error.
func writeProviderStreamErrorBeforeCommit(w http.ResponseWriter, statusCode int, body []byte) {
	header := w.Header()
	header.Set("Content-Type", "application/json")
	header.Set("Content-Length", itoa(len(body)))
	header.Del(accelBufferingHeader)
	dropRepresentationIntegrityHeaders(header)
	w.WriteHeader(statusCode)
	_, _ = w.Write(body) //nolint:gosec // G705: body is our own application/json (maskedUpstreamErrorBody), not attacker-controlled HTML
}

// logContextRequestID returns the raw request ID from logCtx (nil-safe). The
// value is canonicalized at the sink (errorBodyRequestID), so callers pass it
// through unnormalized — matching the other clientResponseBodyForCredential /
// maskedUpstreamErrorBody call sites in proxy.go.
func logContextRequestID(logCtx *RequestLogContext) string {
	if logCtx == nil {
		return ""
	}
	return logCtx.RequestID
}

// resolveCapturedProviderStreamError finalizes one or more bounded stream
// observers once the stream ends — whether upstream bytes were already
// forwarded to the client, or the terminal error was caught before any byte
// was committed (see the beforeCommit case on proxyProviderStreamError). Raw
// provider and transformed-output observers may both be supplied; the first
// decoded terminal payload is retained as the authoritative error detail. A
// pre-existing transport/client error keeps precedence for StreamOutcome
// classification.
func resolveCapturedProviderStreamError(
	logCtx *RequestLogContext,
	statusCode int,
	streamErr error,
	captures ...*proxyStreamErrorCapture,
) error {
	if statusCode < http.StatusOK || statusCode >= http.StatusMultipleChoices {
		return streamErr
	}

	var earlyErr proxyProviderStreamError
	if err, ok := streamErr.(proxyProviderStreamError); ok && err.beforeCommit {
		earlyErr = err
	}

	payload := ""
	for _, capture := range captures {
		if capture == nil {
			continue
		}
		if captured := capture.Finalize(); payload == "" && captured != "" {
			payload = captured
		}
	}
	if payload == "" && earlyErr.payload != "" {
		payload = earlyErr.payload
	}
	if payload == "" {
		return streamErr
	}

	if earlyErr.statusCode >= http.StatusBadRequest {
		statusCode = earlyErr.statusCode
	}
	// Detected after the stream had already committed and relayed these
	// bytes live -- nothing left to mask, the client already saw exactly
	// this payload.
	markProxyProviderStreamError(logCtx, statusCode, payload, payload)
	if streamErr == nil {
		return proxyProviderStreamError{payload: payload, statusCode: statusCode}
	}
	return streamErr
}

// writeProxyResponse writes raw upstream proxy response to client.
// Respects the client's Accept-Encoding header to compress the response appropriately.
// Used by both primary proxy path and fallback retry path to avoid duplication.
// usage is the usage the caller bills for resp, which the client's usage.cost
// is priced from.
func (p *Proxy) writeProxyResponse(w http.ResponseWriter, resp *ProxyResponse, clientReq *http.Request, cred *config.CredentialConfig, modelID string, logCtx *RequestLogContext, usage *converter.TokenUsage, usageOptions ...converter.TokenUsageExtractionOptions) {
	if resp == nil {
		return
	}

	tokenUsageOptions := converter.TokenUsageExtractionOptions{AudioInputIncludesCachedAudio: true}
	if len(usageOptions) > 0 {
		tokenUsageOptions = usageOptions[0]
	}

	credName := ""
	if cred != nil {
		credName = cred.Name
	}

	if mappedStatus, ok := statusCodeFromProviderBodyError(resp.StatusCode, resp.Body); ok {
		resp.StatusCode = mappedStatus
	}
	if clientReq != nil && clientReq.URL != nil && clientReq.URL.Path == "/v1/messages" {
		sanitizeProxyRefusalResponse(resp, logCtx)
	}
	responseBody, responseBodyChanged, responseBodyMasked := clientResponseBodyForCredential(resp.StatusCode, resp.Body, cred, modelID, logContextRequestID(logCtx))
	p.rememberImagePolicyRefusal(logCtx, resp.StatusCode, resp.Body)
	// writeProxyResponse serves both the primary proxy-credential path
	// (proxy.go) and the fallback retry path (retry.go); both separately set
	// logCtx.ErrorBodyRaw from the untouched resp.Body after this function
	// returns, but only here do we have the masked/client-facing body, so
	// capture it now rather than recomputing masking a second time at either
	// caller.
	if logCtx != nil && resp.StatusCode >= 400 {
		logCtx.ClientResponseBody = extractErrorBodyRaw(responseBody)
	}
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		endpoint := endpointFromRequest(clientReq)
		if logCtx != nil && logCtx.Request != nil {
			endpoint = endpointFromRequest(logCtx.Request)
		}
		normalizedModelBody := normalizeSuccessfulResponseModel(
			responseBody,
			endpoint,
			clientVisibleResponseModel(logCtx, modelID),
		)
		if !bytes.Equal(normalizedModelBody, responseBody) {
			responseBody = normalizedModelBody
			responseBodyChanged = true
		}
		if normalizedBody, changed := modelutils.NormalizeCompletionUsage(
			responseBody,
			clientVisibleResponseModel(logCtx, modelID),
		); changed {
			responseBody = normalizedBody
			responseBodyChanged = true
		}
		// Same as the primary proxy path (proxy.go): synthesize the standard
		// cache_creation_tokens when the upstream reported the cache write only
		// under Requesty's naming, so downstream pricing jsonpaths match it.
		if normalizedBody, changed := modelutils.NormalizeCacheCreationUsage(responseBody); changed {
			responseBody = normalizedBody
			responseBodyChanged = true
		}
		// Only the client copy loses the results; callers bill from resp.Body.
		if logCtx != nil && logCtx.HideWebSearchResults {
			if stripped, ok := stripWebSearchResults(responseBody); ok {
				responseBody = stripped
				responseBodyChanged = true
			}
		}
		// The client's usage.cost (see client_cost.go). Not on System One
		// paths: their callers finish the billed usage after this write.
		if shouldExposeCostToClient(logCtx) && isCostInBodyPath(endpoint) {
			if withCost := p.withClientCost(logCtx, responseBody, usage); !bytes.Equal(withCost, responseBody) {
				responseBody = withCost
				responseBodyChanged = true
			}
		}
	}
	logCtx.captureClientResponseID(responseBody)

	// Determine target encoding based on client's Accept-Encoding
	acceptEncoding := clientReq.Header.Get("Accept-Encoding")
	acceptedEncodings := ParseAcceptEncoding(acceptEncoding)
	targetEncoding := SelectBestEncoding(acceptedEncodings)

	p.logger.DebugContext(clientReq.Context(), "Proxy response encoding decision",
		"accept_encoding_header", acceptEncoding,
		"target_encoding", targetEncoding,
		"body_size", len(responseBody),
	)

	// Compress body if needed (Go's http.Client already decompressed upstream response)
	contentEncoding := ""

	if targetEncoding != "identity" && len(responseBody) > 0 {
		uncompressedSize := len(responseBody)
		compressedBody, usedEncoding, err := CompressBody(responseBody, targetEncoding)
		if err != nil {
			p.logger.WarnContext(clientReq.Context(), "Failed to compress response body",
				"encoding", targetEncoding,
				"error", err,
			)
			// Continue with uncompressed body on error
		} else {
			p.logger.DebugContext(clientReq.Context(), "Response body compressed",
				"encoding", usedEncoding,
				"original_size", uncompressedSize,
				"compressed_size", len(compressedBody),
			)
			responseBody = compressedBody
			contentEncoding = usedEncoding
		}
	}

	p.copyResponseHeaders(w, resp.Headers, cred, responseBodyChanged)
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		p.markAudioUsageContractForClient(w, logCtx, tokenUsageOptions.AudioInputIncludesCachedAudio)
	}

	if responseBodyMasked {
		w.Header().Set("Content-Type", "application/json")
	}

	// Set Content-Encoding if we compressed the response
	if contentEncoding != "identity" {
		w.Header().Set("Content-Encoding", contentEncoding)
	}

	w.Header().Set("Content-Length", itoa(len(responseBody)))
	w.WriteHeader(resp.StatusCode)
	if _, err := w.Write(responseBody); err != nil { //nolint:gosec // G705: proxied upstream body / our own masked JSON error, forwarded verbatim by design; not HTML we render
		if isClientDisconnectError(err) {
			p.logger.DebugContext(clientReq.Context(), "Client disconnected during proxy response write", "error", err)
			p.recordAbortedRequest(credName, endpointFromRequest(clientReq), modelID)
		} else {
			p.logger.ErrorContext(clientReq.Context(), "Failed to write proxy response body", "error", err)
		}
	}
}

// writeProxyStreamingResponseWithTokens streams proxy response and captures token usage from stream chunks.
// Note: For streaming responses, we don't compress the body as it would break the streaming protocol.
// The client's Accept-Encoding preference is respected by not adding Content-Encoding header if compression isn't applied.
func (p *Proxy) writeProxyStreamingResponseWithTokens(
	w http.ResponseWriter,
	resp *ProxyResponse,
	clientReq *http.Request,
	cred *config.CredentialConfig,
	modelID string,
	tokenizerModelID string,
	logCtx *RequestLogContext,
	usageOptions ...converter.TokenUsageExtractionOptions,
) (*converter.TokenUsage, error) {
	if resp == nil || resp.StreamBody == nil {
		return nil, nil
	}

	credName := ""
	if cred != nil {
		credName = cred.Name
	}

	detectProviderStreamError := resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices
	providerStreamError := &proxyStreamErrorCapture{}
	streamBody := io.ReadCloser(resp.StreamBody)
	if detectProviderStreamError && clientReq != nil && clientReq.URL != nil && clientReq.URL.Path == "/v1/messages" {
		// The transformer reads asynchronously. Keep the error observer below
		// this boundary so Observe and Finalize stay on the handler goroutine.
		streamBody = newMessagesSanitizingReadCloser(streamBody, modelID)
	}
	if detectProviderStreamError {
		streamBody = readerReadCloser{
			Reader: io.TeeReader(streamBody, proxyStreamErrorObserver{capture: providerStreamError}),
			Closer: streamBody,
		}
	}
	normalizeUsageStream := false
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		streamBody, normalizeUsageStream = modelutils.NewUsageNormalizingReadCloser(streamBody, modelID)
	}
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		streamBody = promanutils.NewSanitizingSSEReadCloser(streamBody, modelID)
	}
	normalizeResponseModel := resp.StatusCode >= http.StatusOK &&
		resp.StatusCode < http.StatusMultipleChoices && streamRouteReturnsModel(logCtx)
	defer func() {
		if closeErr := streamBody.Close(); closeErr != nil {
			p.logger.WarnContext(clientReq.Context(), "Failed to close proxy streaming response body", "error", closeErr)
		}
	}()

	tokenUsageOptions := converter.TokenUsageExtractionOptions{AudioInputIncludesCachedAudio: true}
	if len(usageOptions) > 0 {
		tokenUsageOptions = usageOptions[0]
	}

	p.copyResponseHeaders(w, resp.Headers, cred, normalizeUsageStream || normalizeResponseModel)
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		p.markAudioUsageContractForClient(w, logCtx, tokenUsageOptions.AudioInputIncludesCachedAudio)
	}
	setSuccessfulSSEHeaders(w.Header(), resp.StatusCode)

	usageExtractor := streamUsageExtractorFor("openai", !tokenUsageOptions.AudioInputIncludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
	lastUsage := &converter.TokenUsage{}
	var lastUsageInfo *StreamUsageInfo
	var lastUsageAnswerProgress int
	var lastDataPayload []byte
	recordUsage := func(usage *converter.TokenUsage, info *StreamUsageInfo, answerProgress int) {
		lastUsage.MergeNonZero(usage)
		if shouldTrackStreamUsage(lastUsageInfo, info) {
			lastUsageInfo = info
			lastUsageAnswerProgress = answerProgress
		}
		if logCtx != nil && usage != nil && usage.Total() > 0 {
			logCtx.UsageSource = "provider"
		}
	}
	completion := p.newCompletionTokenAccumulator(tokenizerModelID, logCtx)
	// The provider's own stream lines, for what ended the answer: this path
	// relays the provider's stream as it is (a proxy-like credential), so no
	// converter reads its finish_reason for the log.
	stops := stopinfo.NewObserver(logCtx.stops())
	var payloadBuf [][]byte
	onLine := func(chunk []byte) {
		if stops != nil {
			_, _ = stops.Write(chunk)
		}
		// Image-bearing usage events can span several HTTP reads.
		payloadBuf = splitSSEPayloads(chunk, payloadBuf)
		// Counted before the usage block so a usage object riding the same line as
		// the answer already counts that answer (see buildFallbackUsage).
		completion.AddPayloads(payloadBuf)
		if chunkMayCarryTokenUsage(chunk) {
			if logCtx != nil && logCtx.IsImageGeneration {
				logCtx.observeImageStreamPayloads(payloadBuf)
			}
			usage := extractTokenUsageFromPayloads(payloadBuf, tokenUsageOptions)
			// The frame's field presence, which the converter's merged values
			// cannot express (an all-zero usage yields no TokenUsage at all) and
			// which can correct an earlier non-zero. A single payload's positive
			// counts already imply both fields, so the extractor is skipped there
			// and the frame is decoded once (see streamUsageFrameInfo).
			info := streamUsageFrameInfo(usageExtractor, usage, len(payloadBuf) == 1, chunk)
			if usage != nil || info != nil {
				recordUsage(usage, info, completion.AnswerProgress())
			}
		}
		// The final data payload, read the way the finalizer reads lastChunk: a
		// provider that closes with an all-zero usage frame is reporting that zero
		// explicitly, even though the converter above turns an all-zero usage into
		// no TokenUsage at all. A payload without usage replaces it, exactly like a
		// usage-less final chunk does there.
		for _, payload := range payloadBuf {
			rememberLastStreamDataChunk(&lastDataPayload, payload)
		}
	}
	var usageLines streamUsageLines
	onChunk := func(chunk []byte) {
		usageLines.Observe(chunk, onLine)
	}

	buildFallbackUsage := func() *converter.TokenUsage {
		var finalPayloadInfo *StreamUsageInfo
		if len(lastDataPayload) > 0 {
			finalPayloadInfo = usageExtractor.ExtractUsage(lastDataPayload)
			// The converter's prompt count includes Anthropic cache tokens.
			if finalPayloadInfo != nil && finalPayloadInfo.PromptTokens > 0 && lastUsage.PromptTokens > 0 {
				finalPayloadInfo.PromptTokens = lastUsage.PromptTokens
			}
		}
		var promptEstimate func() int
		if logCtx != nil {
			promptEstimate = logCtx.promptTokensEstimate
		}
		usage, outcome := resolveStreamUsage(streamUsageResolution{
			usage:           lastUsage,
			tracked:         lastUsageInfo,
			trackedProgress: lastUsageAnswerProgress,
			finalInfo:       finalPayloadInfo,
			answerProgress:  completion.AnswerProgress(),
			answerTokens:    completion.TokenCount(),
			promptEstimate:  promptEstimate,
		})
		if logCtx != nil {
			if outcome.providerUsage {
				logCtx.UsageSource = "provider"
			} else if logCtx.UsageSource == "" && usage.Total() > 0 {
				logCtx.UsageSource = "estimated"
			}
		}
		if !outcome.providerUsage && usage.IsZero() {
			return nil
		}
		return usage
	}
	finalize := func(streamErr error) (*converter.TokenUsage, error) {
		usageLines.Finalize(onLine)
		if detectProviderStreamError {
			streamErr = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, streamErr, providerStreamError)
		}
		updateProxyStreamOutcome(logCtx, streamErr)
		return buildFallbackUsage(), streamErr
	}
	clientReader := normalizeSuccessfulResponseModelStream(
		streamBody,
		resp.StatusCode,
		logCtx,
		modelID,
	)
	if logCtx != nil && logCtx.HideWebSearchResults {
		clientReader = newWebSearchResultsStripReader(clientReader, func(payload []byte) {
			usage := converter.ExtractTokenUsageWithOptions(payload, tokenUsageOptions)
			info := streamUsageFrameInfo(usageExtractor, usage, true, payload)
			if usage != nil || info != nil {
				// This reader is upstream of the accumulator, so the payload's own
				// text is not in the progress yet; that only makes a frame look
				// earlier than it is, i.e. falls back to the estimate instead of
				// billing nothing (see buildFallbackUsage).
				recordUsage(usage, info, completion.AnswerProgress())
			}
		})
	}

	if _, ok := w.(http.Flusher); ok {
		cost := p.newSSECostRewriter(logCtx, w.Header(), func([]byte) *converter.TokenUsage { return lastUsage }, func() { usageLines.Finalize(onLine) })
		err := p.streamToClient(
			clientReq.Context(),
			w,
			clientReader,
			credName,
			modelID,
			endpointFromRequest(clientReq),
			resp.StatusCode,
			onChunk,
			nil,
			cost,
			logCtx,
			providerStreamError,
		)
		if err != nil && p.effectiveDrainUpstreamOnAbort(cred, modelID) {
			// Drain upstream so the usage chunk arrives even though the client left.
			drainCtx, cancel := context.WithTimeout(context.Background(), p.effectiveDrainTimeout(cred, modelID))
			defer cancel()

			p.drainUpstream(
				drainCtx,
				clientReader,
				onChunk,
				credName,
			)
		}
		return finalize(err)
	}

	// Non-flushing fallback: copy without incremental token accounting, so
	// there is no usage to price either; a provider's own usage.cost is still
	// removed. Unlike the streamToClient path above, there's no preflight gate
	// here to delay the header, so the real upstream status is committed
	// immediately.
	finishFilter := p.newChatPostFinishFilter(clientReq.Context(), w.Header(), endpointFromRequest(clientReq), resp.StatusCode, modelID, logCtx)
	cost := p.newSSECostRewriter(logCtx, w.Header(), nil, nil)
	echo := responsesStreamEchoFor(w.Header(), endpointFromRequest(clientReq), resp.StatusCode, logCtx)
	w.WriteHeader(resp.StatusCode)
	var responseIDScanner clientResponseIDScanner
	observedReader := io.TeeReader(newSSECostReader(clientReader, cost), clientResponseIDObserver{scanner: &responseIDScanner, logCtx: logCtx})
	if echo != nil {
		observedReader = &responseModelStreamReader{source: bufio.NewReader(observedReader), echo: echo}
	}
	var dst io.Writer = w
	if finishFilter != nil {
		dst = chatPostFinishWriter{dst: w, filter: finishFilter}
	}
	_, err := io.Copy(dst, observedReader)
	if err == nil {
		if tail := finishFilter.filter(nil, true); len(tail) > 0 {
			_, err = w.Write(tail)
		}
	}
	if err != nil {
		if isClientDisconnectError(err) {
			p.recordAbortedRequest(credName, endpointFromRequest(clientReq), modelID)
		}
		return finalize(err)
	}
	return finalize(nil)
}

func updateProxyStreamOutcome(logCtx *RequestLogContext, err error) {
	if logCtx == nil {
		return
	}
	if err != nil {
		markStreamFailure(logCtx, err)
		return
	}
	if logCtx.StreamOutcome == "" {
		logCtx.StreamOutcome = "completed"
	}
}

func isRepresentationIntegrityHeader(key string) bool {
	switch strings.ToLower(key) {
	case "etag", "content-md5", "digest", "content-digest", "repr-digest":
		return true
	default:
		return false
	}
}

// itoa avoids fmt.Sprintf for a hot path.
func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	neg := v < 0
	if neg {
		v = -v
	}

	var buf [20]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}

// streamErrorPayloadForClassification returns the provider's terminal
// stream-error event for the CLASSIFIER to read.
//
// It prefers StreamErrorPayload -- the untruncated copy that
// markProxyProviderStreamError keeps -- and falls back to ErrorBodyRaw for the callers that never went
// through that function. Reading ErrorBodyRaw alone is what turned a stated
// rate_limit_exceeded into a 502: the field is bounded for the log, and the
// bound cut the JSON mid-string.
func streamErrorPayloadForClassification(logCtx *RequestLogContext) string {
	if logCtx == nil {
		return ""
	}
	if logCtx.StreamErrorPayload != "" {
		return logCtx.StreamErrorPayload
	}
	return logCtx.ErrorBodyRaw
}
