package proxy

// Simulated non-stream responses for the force_stream_for_ttft toggle.
//
// When the toggle is on and a client asks for a non-streaming response, the
// outbound request is sent with "stream": true (see applyForceStream), the
// upstream answers with SSE, and handleSimulatedNonStream consumes that stream,
// measures TTFT from the first real content delta (CompletionStartTime — the
// same detector the live streaming path uses), reassembles the provider's
// Chat-Completions-shaped SSE back into a single non-stream JSON body
// (reassembleChatCompletion), then runs the exact same client-format
// conversions and logging the plain non-stream path would have used
// (ChatToMessages / ChatToResponse / normalization / finalizeStreamingLog).
//
// Scope is deliberately chat-shaped requests only: /v1/chat/completions,
// /v1/messages and converted /v1/responses. Native and passthrough Responses
// API requests (provider-native wire formats without an OpenAI-shaped
// reassembly here) are never force-streamed, so their behavior is unchanged.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	promanutils "github.com/mixaill76/auto_ai_router/internal/converter/proman/utils"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/proxy/modelutils"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

// simulatedNonStreamAttemptResult holds one buffered provider attempt and its client-facing outcome.
type simulatedNonStreamAttemptResult struct {
	finalChatBody       []byte
	captured            *responses.Response
	responsesBody       []byte
	completedEvent      []byte
	completedEventParse *finalChunkParse
	conv                *converter.ProviderConverter
	providerLabel       string
	tokenUsageOptions   converter.TokenUsageExtractionOptions
	logTokens           int
	lastChunk           []byte
	// completionEstimate is the local count of the answer text actually streamed
	// (finalizeStreamingLog's fallbackCompletion). logTokens is the rate limiter's
	// request-shaped total and cannot stand in for it: using it as the fallback
	// billed every empty stream as prompt-sized output.
	completionEstimate int

	streamErr        error
	transportFailure bool

	// clientAborted is true when the failure was the client disconnecting
	// (context canceled mid-stream), not the provider. Such a request is a 499,
	// never a 502: the provider was still answering, and the credential must not
	// be blamed for the caller's own timeout. Kept separate from streamErr
	// because simulatedFailureStatus cannot see the request context.
	clientAborted bool

	// emptyStream is true when the upstream answered 2xx and closed the stream
	// without a single content chunk (EOF, no terminal error event). A live
	// model response always carries at least a finish chunk, so an entirely
	// content-free stream is a provider-side failure, not a legitimate empty
	// answer — the loop replays it on the next credential rather than
	// surfacing a generic 502. The stream committed nothing to the client, so
	// the retry is transparent.
	emptyStream bool

	// The provider error from an HTTP response or a terminal stream event.
	httpStatus int
	httpBody   []byte
}

// attemptSimulatedBufferedNonStream reads a retried attempt's plain JSON
// response: applyForceStream does not stream every credential's request
// (vertex.SkipsForceStreamForTTFT, a provider option forcedStreamBlocker
// names, a proxy-like hop), so a retry may answer with a buffered body
// instead of the SSE attempt 0 produced. It is converted the way the main
// loop reads a non-streaming response, not fed to the SSE reassembler (which
// can only report such a body as an empty stream). Closing resp.Body remains
// the caller's responsibility.
func (p *Proxy) attemptSimulatedBufferedNonStream(
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	provResponses responses.ProviderResponses,
	conv *converter.ProviderConverter,
	modelID string,
	logCtx *RequestLogContext,
) simulatedNonStreamAttemptResult {
	providerLabel := streamingProviderLabel(cred, prepared.convertedMessages)
	if prepared.nativeResponses {
		providerLabel = "native_responses"
	} else if prepared.passthroughResponses {
		providerLabel = "openai"
	}
	realModelID := prepared.realModelID
	if realModelID == "" {
		realModelID = logCtx.RealModelID
	}
	tokenUsageOptions := tokenUsageExtractionOptionsForResponse(modelID, realModelID, cred, resp.Header)
	result := simulatedNonStreamAttemptResult{providerLabel: providerLabel}

	deadline := startStreamReadDeadline(resp.Body, p.requestTimeout)
	rawBody, readErr := p.readLimitedResponseBody(resp.Body)
	readErr = deadline.stop(readErr)
	if readErr != nil {
		markStreamFailure(logCtx, readErr)
		logCtx.markAttemptFailed(cred.Name, readErr)
		result.streamErr = readErr
		// A body over the response size limit is not retried: another
		// credential would hit the same limit.
		result.transportFailure = !errors.Is(readErr, ErrResponseBodyTooLarge)
		return result
	}

	contentEncoding := resp.Header.Get("Content-Encoding")
	body := []byte(decodeResponseBody(rawBody, contentEncoding))
	if contentEncoding != "" {
		// The body is decoded before it is converted; an upstream
		// Content-Encoding would make the client decode it a second time, and
		// the upstream Content-Length no longer describes the payload.
		resp.Header.Del("Content-Encoding")
		resp.Header.Del("Content-Length")
	}
	logCtx.refusedBeforeOutput = isAnthropicResponse(cred, realModelID, "") && messageRefusedBeforeOutput(body)

	failConversion := func(err error) simulatedNonStreamAttemptResult {
		markStreamFailure(logCtx, err)
		logCtx.markAttemptFailed(cred.Name, err)
		result.streamErr = err
		return result
	}

	switch {
	case prepared.nativeResponses:
		if provResponses == nil {
			return failConversion(errors.New("native Responses converter unavailable"))
		}
		nativeResp, convErr := provResponses.ResponseTo(body, modelID)
		if convErr != nil {
			p.logger.ErrorContext(respCtx(resp), "Failed to convert native Responses API response (simulated retry)",
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", convErr, "request_id", logCtx.RequestID)
			return failConversion(fmt.Errorf("simulated native non-stream response: %w", convErr))
		}
		result.captured = nativeResp
		if raw, marshalErr := json.Marshal(nativeResp); marshalErr == nil {
			tokenUsageOptions.AudioInputIncludesCachedAudio = false
			result.logTokens, _ = p.mergeSimulatedBufferedUsage(raw, tokenUsageOptions, logCtx)
		}
		return result
	case prepared.passthroughResponses:
		result.responsesBody = body
		result.logTokens, _ = p.mergeSimulatedBufferedUsage(body, tokenUsageOptions, logCtx)
		return result
	}

	if conv == nil {
		return failConversion(errors.New("chat converter unavailable"))
	}
	chatBody := body
	if !conv.IsPassthrough() {
		converted, convErr := conv.ResponseTo(body)
		if convErr != nil {
			p.logger.ErrorContext(respCtx(resp), "Failed to convert response body (simulated retry)",
				"credential", cred.Name, "provider", string(cred.Type),
				"model", modelID, "error", convErr, "request_id", logCtx.RequestID)
			return failConversion(fmt.Errorf("simulated non-stream response: %w", convErr))
		}
		chatBody = converted
		// ResponseTo converted the provider's body to OpenAI Chat shape: the
		// audio usage contract is the OpenAI one (excludes cached audio).
		tokenUsageOptions.AudioInputIncludesCachedAudio = false
	}
	result.finalChatBody = chatBody
	result.conv = conv
	result.tokenUsageOptions = tokenUsageOptions
	result.logTokens, _ = p.mergeSimulatedBufferedUsage(chatBody, tokenUsageOptions, logCtx)
	return result
}

// mergeSimulatedBufferedUsage records a buffered plain-JSON body's usage on
// logCtx.TokenUsage (the provider's own report, merged as the streaming path
// merges usage chunks) and returns the total token count for the rate limiter.
func (p *Proxy) mergeSimulatedBufferedUsage(body []byte, opts converter.TokenUsageExtractionOptions, logCtx *RequestLogContext) (int, *converter.TokenUsage) {
	tokens, usage := extractOpenAITokensAndUsage(body, opts)
	if usage != nil && logCtx != nil {
		if logCtx.TokenUsage == nil {
			logCtx.TokenUsage = &converter.TokenUsage{}
		}
		logCtx.TokenUsage.MergeNonZero(usage)
	}
	return tokens, usage
}

// attemptSimulatedNonStream drains and reassembles one upstream SSE response
// for the force_stream_for_ttft chat-shaped path, without writing anything to
// the client or finalizing the spend log — the retryable half of what
// handleSimulatedNonStream used to do in a single pass. Closing resp.Body
// remains the caller's responsibility, so a retry can close the dead one
// before opening the next.
func (p *Proxy) attemptSimulatedNonStream(
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	modelID string,
	logCtx *RequestLogContext,
) simulatedNonStreamAttemptResult {
	publicModel := clientVisibleResponseModel(logCtx, modelID)
	converterModelID := modelID
	if logCtx != nil && logCtx.RealModelID != "" {
		converterModelID = logCtx.RealModelID
	}
	conv := converter.New(cred.EffectiveProviderType(), converter.RequestMode{
		ModelID:             converterModelID,
		DisplayModelID:      publicModel,
		IsStreaming:         true,
		AllowDeepSeekNative: deepSeekNativeCapableFor(modelID, converterModelID, cred),
		Stops:               logCtx.stops(),
	})
	providerLabel := streamingProviderLabel(cred, prepared.convertedMessages)
	tokenUsageOptions := tokenUsageExtractionOptionsForResponse(modelID, converterModelID, cred, resp.Header)

	pr, pw := io.Pipe()
	defer func() { _ = pr.Close() }()
	var totalTokens int
	completion := p.newCompletionTokenAccumulator(modelID, logCtx)
	// Capture the last real chunk for usage extraction (same hybrid approach as
	// handleTransformedStreaming).
	var lastChunk []byte
	rawProviderStreamError := &proxyStreamErrorCapture{}
	outputStreamError := &proxyStreamErrorCapture{}
	upstream := io.ReadCloser(resp.Body)
	// Same as handleProviderStreaming's default branch: OpenAI-compatible
	// providers get their usage deltas normalized before conversion.
	if conv.IsPassthrough() {
		upstream, _ = modelutils.NewUsageNormalizingReadCloser(resp.Body, publicModel)
	}
	providerReader := io.Reader(upstream)
	// Loop gate: the client asked for a non-streamed answer, which the gate
	// only observes unless it streams the request itself (force_stream). Its
	// reads run in the transform goroutine, which ends before this returns.
	if loopGate := p.newLoopGateWatcher(respCtx(resp), logCtx, modelID, resp.StatusCode); loopGate != nil {
		defer loopGate.finish()
		providerReader = loopGate.wrap(upstream)
	}
	providerReader = io.TeeReader(providerReader, proxyStreamErrorObserver{capture: rawProviderStreamError})

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		transformer, _ := p.simulatedTransformer(prepared, cred, conv, publicModel)
		err := transformer(providerReader, modelID, &tokenCapturingWriter{
			writer:     pw,
			tokens:     &totalTokens,
			completion: completion,
			logger:     p.logger,
			onChunk: func(chunk []byte, payloads [][]byte, hasUsage bool) {
				outputStreamError.Observe(chunk)
				if logCtx != nil && hasUsage {
					// The same header-derived options the non-streaming path's
					// token extraction uses (Kimi/Moonshot cache-write TTL
					// splits, audio-cached-input flags) — a zero-value options
					// struct would silently drop those from the billing merge.
					if usage := extractTokenUsageFromPayloads(payloads, tokenUsageOptions); usage != nil {
						if logCtx.TokenUsage == nil {
							logCtx.TokenUsage = &converter.TokenUsage{}
						}
						// Merge rather than replace, same as handleTransformedStreaming:
						// a web-search-only chunk's fields must not be clobbered back to
						// zero by a later chunk's usage read that doesn't carry them.
						logCtx.TokenUsage.MergeNonZero(usage)
					}
				}
				rememberLastStreamDataChunk(&lastChunk, chunk)
			},
		})
		if err != nil {
			p.logger.ErrorContext(respCtx(resp), "Simulated non-stream transform goroutine error",
				"provider", providerLabel, "error", err)
			_ = pw.CloseWithError(fmt.Errorf("%s transform: %w", providerLabel, err))
		} else {
			_ = pw.Close()
		}
	}()

	// Consume the normalized Chat SSE, stamping TTFT on the first real content
	// delta with the same incremental scanner the live streaming path uses.
	clientReader := normalizeSuccessfulResponseModelStream(
		promanutils.NewSanitizingSSEReader(pr, publicModel),
		resp.StatusCode,
		logCtx,
		modelID,
	)
	var streamBuf bytes.Buffer
	streamBuf.Grow(64 * 1024)
	// A converter writes the stream's [DONE] itself, a cut stream's too: there
	// only a finish_reason proves the answer whole (forcedStreamComplete).
	_, doneSynthesized := p.simulatedTransformer(prepared, cred, conv, publicModel)
	// request_timeout bounds the read, as it bounds the body read of a
	// non-streamed reply: a hung upstream fails the attempt.
	deadline := startStreamReadDeadline(resp.Body, p.requestTimeout)
	overflow, lastReadErr := p.drainForcedStream(clientReader, logCtx, func(chunk []byte) {
		streamBuf.Write(chunk)
	})
	_ = pr.Close()
	wg.Wait()
	lastReadErr = deadline.stop(lastReadErr)

	logTokens := totalTokens
	if logTokens == 0 {
		logTokens = completion.TokenCount()
	}

	// A genuine mid-stream error (transport drop, converter failure) must be
	// classified as a failure, same as the live streaming path: EOF means the
	// provider finished its stream, anything else means it did not.
	readErrForResolve := lastReadErr
	if errors.Is(readErrForResolve, io.EOF) {
		readErrForResolve = nil
	}

	var streamErr error
	var reassembledBody []byte
	var classifiedStatus int
	var classifiedPayload []byte
	var emptyStream bool
	var truncated bool
	// clientAborted records that this attempt's failure was the client going
	// away (its request context canceled mid-stream), not the provider: the
	// stream error it produces is context.Canceled, which markStreamFailure
	// already recognizes. It must reach finishSimulatedNonStream so the
	// client-facing outcome is a 499 and the credential is not blamed.
	var clientAborted bool
	if streamErr = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, readErrForResolve, rawProviderStreamError, outputStreamError); streamErr != nil {
		markStreamFailure(logCtx, streamErr)
		// Only a *client* cancel counts, not any disconnect-shaped error: the
		// same predicate the main non-streaming path uses (see
		// isClientCanceledTransportError). A provider-side ECONNRESET/reset must
		// stay a retryable transport failure, so it must not match here.
		clientAborted = isClientCanceledTransportError(logCtx.Request, streamErr)
		if payload := streamErrorPayloadForClassification(logCtx); payload != "" {
			if status := statusCodeFromProviderStreamError(payload); status >= http.StatusBadRequest {
				classifiedStatus = status
				classifiedPayload = []byte(payload)
			}
		}
	} else if overflow {
		streamErr = ErrResponseBodyTooLarge
		markStreamFailure(logCtx, streamErr)
	} else {
		// Legacy /v1/completions: the upstream stream is choices[].text, not
		// choices[].delta.content, so it assembles into text_completion JSON.
		var reassembleErr error
		reassembledBody, reassembleErr = reassembleForcedStream(streamBuf.Bytes(), prepared.completionsPath, doneSynthesized)
		if reassembleErr != nil {
			reassembledBody = nil
			streamErr = fmt.Errorf("simulated non-stream response: %w", reassembleErr)
			markStreamFailure(logCtx, streamErr)
			// The stream ended cleanly but before its answer was complete: the
			// same failure as a connection dropped mid-stream, which reads as an
			// error only when the transport notices it.
			truncated = errors.Is(reassembleErr, errForcedStreamTruncated)
			// No transport error and no terminal error event, yet nothing to
			// reassemble: the provider closed a 2xx stream without content.
			emptyStream = !truncated && readErrForResolve == nil
		}
	}

	if !clientAborted {
		logCtx.markAttemptFailed(cred.Name, streamErr)
	}

	return simulatedNonStreamAttemptResult{
		finalChatBody:      reassembledBody,
		conv:               conv,
		providerLabel:      providerLabel,
		tokenUsageOptions:  tokenUsageOptions,
		logTokens:          logTokens,
		lastChunk:          lastChunk,
		completionEstimate: completion.TokenCount(),
		streamErr:          streamErr,
		emptyStream:        emptyStream,
		clientAborted:      clientAborted,
		// A genuine transport break (readErrForResolve != nil, io.EOF excluded):
		// the provider dropped the connection mid-stream. Overflow is the one
		// failure that stays non-retryable (a retry would hit the same size).
		// A stream that ended early without a transport error is the same break.
		transportFailure: readErrForResolve != nil || truncated,
		httpStatus:       classifiedStatus,
		httpBody:         classifiedPayload,
	}
}

// isBufferedSimulatedResponse reports whether an attempt answered with a
// buffered plain-JSON body instead of the SSE this handler usually consumes.
// Only a response with an explicit JSON content type qualifies: without one
// the SSE reassembler stays the default, because the main loop's
// IsStreamingResponse check also lets a content-type-less body reach this
// handler as a stream.
func isBufferedSimulatedResponse(resp *http.Response) bool {
	if resp == nil || resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		return false
	}
	if IsStreamingResponse(resp) {
		return false
	}
	contentType := strings.ToLower(resp.Header.Get("Content-Type"))
	return strings.Contains(contentType, "json")
}

// readSimulatedResponse uses the wire format selected for the current credential.
func (p *Proxy) readSimulatedResponse(
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	provResponses responses.ProviderResponses,
	conv *converter.ProviderConverter,
	modelID string,
	logCtx *RequestLogContext,
) simulatedNonStreamAttemptResult {
	switch {
	case isBufferedSimulatedResponse(resp):
		// A retried credential can answer with a plain JSON body instead of
		// the SSE attempt 0 forced: applyForceStream leaves the request of a
		// model that opts out of the forced stream (Nano Banana 3,
		// vertex.SkipsForceStreamForTTFT), of a credential whose options
		// forceStreamBlocker names, and of a proxy-like hop exactly as the
		// client sent it.
		return p.attemptSimulatedBufferedNonStream(resp, prepared, cred, provResponses, conv, modelID, logCtx)
	case prepared.nativeResponses:
		if provResponses == nil {
			err := errors.New("native Responses converter unavailable")
			markStreamFailure(logCtx, err)
			logCtx.markAttemptFailed(cred.Name, err)
			return simulatedNonStreamAttemptResult{streamErr: err, providerLabel: "native_responses"}
		}
		return p.attemptSimulatedNativeNonStream(resp, prepared, cred, provResponses, modelID, logCtx)
	case prepared.passthroughResponses:
		return p.attemptSimulatedPassthroughNonStream(resp, cred, modelID, logCtx)
	default:
		return p.attemptSimulatedNonStream(resp, prepared, cred, modelID, logCtx)
	}
}

// handleSimulatedNonStream consumes the upstream SSE response produced
// because applyForceStream set "stream": true for a client that asked for a
// non-streaming response, reassembles it into the non-stream JSON the client
// actually wanted, and writes that body to w. It owns the whole client-facing
// outcome: headers, compression, spend logging and the TTFT metric. It closes
// the upstream body after each attempt. The
// caller must return immediately afterwards.
//
// On a genuine transport break mid-stream (connection reset, timeout), on a
// content-free 2xx stream, or on a terminal error event whose status the retry
// policy classifies as retryable (429/5xx/...) it retries on the next
// credential, up to p.maxProviderRetries, using the same balancer/prepare/send
// machinery proxyRequest's own retry loop uses (nextRetryCredential,
// sendToCredential). Overflow stays non-retryable (a retry hits the same size).
// Nothing is ever written to the client before the outcome is fully decided
// (confirmed: the only w.WriteHeader calls below are the final success write
// and writeSimulatedError), so unlike live client-streaming, a retry here is
// fully transparent — the client never sees the failed attempt.
func (p *Proxy) handleSimulatedNonStream(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	provResponses responses.ProviderResponses,
	modelID, realModelID string,
	logCtx *RequestLogContext,
	saveResponseFn func(*responses.Response),
	targetURL string,
	requestBody []byte,
	streaming, isEmbeddings, isImageEdit bool,
	start time.Time,
	triedCreds, attemptedCreds map[string]bool,
	firstAttempt int,
) {
	// imageSlot is the image-generation slot proxyRequest holds for this
	// request (carried on prepared). A retry onto a model that limits
	// concurrent generations waits on it here: the main loop's slot covers
	// only the model it selected, and this loop's own retries would otherwise
	// reach the provider without one. Nil-safe for direct handler tests.
	imageSlot := prepared.imageSlot
	var embedFanOutReplies embedContentFanOutReplies
	// rateLimitExhausted: the credential cascade ran out because every
	// candidate was rate limited, not because there was no candidate --
	// the outcome is a 429 with a Retry-After, not a 502.
	var rateLimitExhausted bool
	var result simulatedNonStreamAttemptResult
	// conv is the converter the current attempt's credential built (chat path
	// only; native/passthrough attempts use provResponses). Attempt 0's
	// response is always the SSE the caller only enters the handler for, whose
	// reassembler builds its own converter; a retry that answers with plain
	// JSON has it converted with this attempt's converter.
	var conv *converter.ProviderConverter
	// lastBudgetDecline is non-nil only right after budgetCoversRetry refused
	// a candidate and the pool was not yet known to be exhausted - see its
	// sibling declaration in proxy.go's retry loops.
	var lastBudgetDecline *budgetRetryDecline
	// attemptNumber is the number of the attempt being read: the one the
	// caller sent the first response on, and the one each retry began. The
	// outcome of the attempt is reported for it, and the 429's kind is put on
	// it by that number.
	attemptNumber := firstAttempt

	for attempt := 0; attempt <= p.maxProviderRetries; attempt++ {
		// A prior attempt on this same logCtx may have called markStreamFailure
		// or markProxyProviderStreamError, which sets Status/StreamOutcome/
		// ErrorMsg/HTTPStatus/ErrorOrigin directly on logCtx. Without clearing
		// them here, a credential that gets retried away still leaves its
		// failure stamped on logCtx even once a later attempt succeeds --
		// finalizeStreamingLog only treats StreamOutcome=="" as "no verdict
		// yet", so a stale "stream_error" from the dead attempt would log a
		// successful response as a failure. CompletionStartTime is reset for
		// the same reason: content read from a dead attempt never reached the
		// client, so it must not be credited as this request's TTFT.
		lastOutcome := resetSimulatedAttemptState(logCtx)

		if attempt > 0 {
			// The commit_deadline bounds the whole cascade, including this
			// simulated non-stream retry loop: once what is left cannot fit
			// another attempt, stop and report the timeout instead of starting
			// a doomed one. Each attempt's own read is already bounded by the
			// absolute deadline sendToCredential puts on a buffered request.
			lastAttempt := attempt >= p.maxProviderRetries
			if exhausted, active := p.commitCascadeExhausted(start, cred, modelID, lastAttempt); active && exhausted {
				budget := p.effectiveCommitDeadline(cred, modelID)
				p.metrics.RecordLatencyDeadlineMiss(cred.Name, modelID, "commit")
				label := streamingProviderLabel(cred, prepared.convertedMessages)
				if prepared.nativeResponses {
					label = "native_responses"
				} else if prepared.passthroughResponses {
					label = "openai"
				}
				p.logger.WarnContext(r.Context(), "Commit deadline exhausted before another simulated non-stream attempt, stopping cascade",
					"credential", cred.Name, "model", modelID,
					"commit_deadline", budget,
					"attempt", attempt+1, "request_id", logCtx.RequestID)
				result = simulatedNonStreamAttemptResult{
					streamErr:        fmt.Errorf("commit_deadline %s exceeded: %w", budget, context.DeadlineExceeded),
					transportFailure: true,
					providerLabel:    label,
				}
				break
			}
			nextCred, nextReq, ready, rateLimited, prepFault := p.nextRetryCredential(
				r, logCtx, modelID, cred, prepared, streaming, attempt, triedCreds, attemptedCreds,
			)
			if prepFault != nil {
				// The request itself is at fault: no other credential can
				// accept it either, so the client gets the classified error
				// instead of the transport failure that triggered the retry.
				writeClientRequestFault(w, logCtx, prepFault)
				return
			}
			if !p.strictBudgetRetryDecline {
				// A Qodo-flagged Confirmed finding: skipping a budget-rejected
				// candidate by `continue`-ing the outer attempt loop consumed
				// one of the limited attempt slots per skip, so a string of
				// budget-rejected candidates could exhaust maxProviderRetries
				// before ever reaching an affordable one deeper in the pool,
				// even though the pool itself was not exhausted. Candidate
				// selection now loops here, within this same retry
				// opportunity, until it finds an affordable candidate or the
				// pool itself runs out - neither consumes an attempt slot.
				for ready {
					budgetOK, decline := p.budgetCoversRetry(r, logCtx, nextCred, modelID, nextReq.realModelID, nextReq.body, nextReq.billingPrice)
					if budgetOK {
						lastBudgetDecline = nil
						break
					}
					// The balancer's own selection already consumed nextCred's
					// RPM/TPM slot atomically - see proxy.go's identical
					// comment on its sibling budget-skip loops.
					p.rateLimiter.ReleaseLease(nextReq.rpmLease)
					// triedCreds only, not attemptedCreds - see proxy.go's
					// identical comment on its sibling budget-skip loops.
					triedCreds[nextCred.Name] = true
					lastBudgetDecline = &decline
					nextCred, nextReq, ready, rateLimited, prepFault = p.nextRetryCredential(
						r, logCtx, modelID, cred, prepared, streaming, attempt, triedCreds, attemptedCreds,
					)
					if prepFault != nil {
						writeClientRequestFault(w, logCtx, prepFault)
						return
					}
				}
			}
			if !ready {
				// Every candidate was rate limited (not "no candidate at
				// all"): remember it so the outcome is a 429 with a
				// Retry-After instead of a 502 that blames the provider.
				if rateLimited {
					rateLimitExhausted = true
				} else {
					// Nothing follows the last attempt: its outcome is the request's.
					logCtx.StreamOutcome = lastOutcome
				}
				// A Qodo-flagged Medium finding: a prior budget decline must
				// not mask a genuine rate-limit exhaustion (the pool's
				// remaining candidates are RPM/TPM-saturated, not
				// unaffordable) with the wrong status - only decline for
				// budget when that is actually why nothing is left.
				if !p.strictBudgetRetryDecline && !rateLimited && lastBudgetDecline != nil {
					p.declineRetryForBudget(w, r, logCtx, *lastBudgetDecline)
					return
				}
				break
			}

			resp = nil

			cred = nextCred
			triedCreds[cred.Name] = true
			logCtx.Credential = cred
			requestBody = nextReq.body
			realModelID = nextReq.realModelID
			r.URL.Path = nextReq.path
			prepared.useCredential(cred, nextReq)
			logCtx.RealModelID = realModelID
			// The retry may stay on a model that limits concurrent
			// generations (or land on one): take its slot before the attempt.
			if !imageSlot.acquire(realModelID) {
				// The busy refusal never reached the provider: return the
				// rate-limit slot the balancer committed for this candidate.
				p.rateLimiter.ReleaseLease(nextReq.rpmLease)
				p.writeSimulatedSlotBusy(w, r, logCtx, cred, modelID, targetURL)
				return
			}
			// Applied only now that this candidate is actually being used -
			// see credentialPreparedRequest's doc comment and proxy.go's
			// identical useRetryCredential closure.
			logCtx.setBillingPrice(nextReq.billingPriceModelID, nextReq.billingPrice, nextReq.billingPriceWindow)
			applyPriceSourceToLogCtx(logCtx, nextReq.billingPriceSource)
			if p.strictBudgetRetryDecline {
				if !p.adjustReservationForRetry(w, r, logCtx, cred, modelID, realModelID, requestBody) {
					return
				}
			}
			retryReason := simulatedRetryReason(result.httpStatus, result.emptyStream)
			httputil.AttemptsFrom(r.Context()).Next(httputil.AttemptRetry, string(retryReason))

			p.logger.InfoContext(r.Context(), "Retrying simulated non-stream with next credential",
				"credential", cred.Name, "model", modelID,
				"attempt", attempt+1, "max_attempts", p.maxProviderRetries+1,
				"retry_reason", retryReason, "prior_error", result.streamErr)

			time.Sleep(time.Duration(rand.IntN(50)) * time.Millisecond)

			sendOutcome, done, isClientGone, shouldRetry, _, sendErr := p.sendToCredential(
				r, w, logCtx, cred, prepared, modelID, realModelID, requestBody, streaming, isEmbeddings, isImageEdit,
				attempt, start, attemptedCreds, &embedFanOutReplies,
			)
			if done {
				// sendToCredential already wrote the client response itself
				// (fatal conversion/validation error, request-build failure,
				// oversized fanned-out reply).
				return
			}
			// Track the URL this credential actually sent to, so any failure on
			// this attempt (mid-stream break, surfaced HTTP error) reports the
			// credential that produced it -- targetURL is captured by value at
			// attempt 0 otherwise. Set before the error classification below,
			// which breaks/continues without reaching the success assignment.
			if sendOutcome.targetURL != "" {
				targetURL = sendOutcome.targetURL
			}
			attemptNumber = sendOutcome.attempt
			providerLabel := streamingProviderLabel(cred, prepared.convertedMessages)
			if prepared.nativeResponses {
				providerLabel = "native_responses"
			} else if prepared.passthroughResponses {
				providerLabel = "openai"
			}
			if isClientGone {
				markStreamFailure(logCtx, sendErr)
				result = simulatedNonStreamAttemptResult{streamErr: sendErr, providerLabel: providerLabel}
				break
			}
			if shouldRetry {
				// sendToCredential couldn't even get a response from this
				// credential (transport failure before any body) -- nothing
				// to reassemble, try the next one up to the same bound.
				markStreamFailure(logCtx, sendErr)
				// A transport failure on THIS attempt does not erase what an
				// earlier attempt said: a request-scoped status the provider
				// already returned (a bad prompt, a content-policy refusal, a
				// model that does not exist) is the truth about why the request
				// could not be served. Keeping it means the client gets that
				// status instead of a generic 502 that blames the provider for
				// being broken.
				//
				// Credential-scoped statuses (401/402/403) are NOT kept: they
				// say something about the one credential that answered, and the
				// next one may serve the same request fine. A 5xx is not kept
				// either -- it is a provider-side failure, and a later attempt
				// may still answer differently.
				keptStatus, keptBody := result.httpStatus, result.httpBody
				result = simulatedNonStreamAttemptResult{streamErr: sendErr, transportFailure: true, providerLabel: providerLabel}
				if isRequestScopedStatus(keptStatus) {
					result.httpStatus, result.httpBody = keptStatus, keptBody
				}
				continue
			}
			// A retried credential can answer with an HTTP error status (429,
			// 5xx, ...) instead of a stream. Unlike attempt 0 (which the caller
			// only enters on a 2xx), this must be classified here exactly as the
			// main retry loop classifies a non-streaming upstream error: retry a
			// retryable status on the next credential, and surface a
			// non-retryable one (with its real status and masked body) rather
			// than feeding an error body into the SSE reassembler, which would
			// misreport it as "no reassemblable content" (502) and stop without
			// using any credentials still left.
			if sendOutcome.resp != nil && sendOutcome.resp.StatusCode >= http.StatusBadRequest {
				httpResp := sendOutcome.resp
				errBody, readErr := p.readLimitedResponseBody(httpResp.Body)
				_ = httpResp.Body.Close()
				// A content-policy refusal behind a 403 is the request's fault:
				// the client is answered 400, as in the main loop. The mapped
				// status is also what the credential and the health worker are
				// judged by, so a refusal is not a ban.
				statusCode := httpResp.StatusCode
				if readErr == nil {
					if mapped, ok := statusCodeFromProviderBodyError(statusCode, errBody); ok {
						statusCode = mapped
					}
				}
				// Mirror the main loop: a failed attempt counts against the
				// credential (ban signal + per-attempt error metric).
				p.recordBanSignal(cred, modelID, statusCode, errBody)
				// The provider's own status goes to the event: reportHealth
				// maps the refusal to the 400 the health worker judges the
				// credential by and keeps the original beside it. The mapped
				// statusCode stays for the client and the retry decision.
				p.reportHealth(r.Context(), sendOutcome.attempt, cred, modelID, httpResp.StatusCode,
					httputil.RetryAfterSeconds(httpResp.Header.Get("Retry-After")), errBody)
				p.metrics.RecordCredentialAttemptError(cred.Name)
				if readErr != nil {
					// Couldn't even read the error body -- treat as a transport
					// failure and let the next credential try.
					p.logger.WarnContext(r.Context(), "Failed to read retried credential's error body, will retry",
						"credential", cred.Name, "model", modelID, "status", httpResp.StatusCode,
						"error", readErr, "attempt", attempt+1)
					markStreamFailure(logCtx, readErr)
					result = simulatedNonStreamAttemptResult{streamErr: readErr, transportFailure: true, providerLabel: providerLabel}
					resp = nil
					continue
				}
				if retry, reason := p.shouldRetry(cred, statusCode, errBody); retry {
					p.logger.WarnContext(r.Context(), "Retried credential returned retryable error, will retry",
						"error_code", statusCode, "credential", cred.Name, "reason", reason,
						"model", modelID, "attempt", attempt+1, "max_attempts", p.maxProviderRetries+1)
					markStreamFailure(logCtx, fmt.Errorf("simulated retry: upstream %d", statusCode))
					// Keep this error as the terminal outcome until (and unless) a
					// later attempt succeeds: if no further credential is available
					// the loop breaks with this result and the client gets the real
					// upstream status, not a generic 502.
					resp = nil
					result = simulatedNonStreamAttemptResult{
						httpStatus:    statusCode,
						httpBody:      errBody,
						providerLabel: providerLabel,
					}
					continue
				}
				// Non-retryable upstream error -- this is the terminal outcome.
				resp = nil
				result = simulatedNonStreamAttemptResult{
					httpStatus:    statusCode,
					httpBody:      errBody,
					providerLabel: providerLabel,
				}
				break
			}
			resp = sendOutcome.resp
			provResponses = sendOutcome.provResponses
			conv = sendOutcome.conv
		}

		logCtx.noteStreamRefusal(resp, cred, realModelID, p.requestTimeout)
		result = p.readSimulatedResponse(resp, prepared, cred, provResponses, conv, modelID, logCtx)
		if closeErr := resp.Body.Close(); closeErr != nil {
			p.logger.WarnContext(respCtx(resp), "Failed to close simulated non-stream response body", "error", closeErr)
		}
		if result.streamErr == nil {
			break
		}
		// The client went away (its request context canceled mid-stream): the
		// provider was still answering, so this is not a credential failure and
		// retrying would only run against a dead context. Stop without blaming
		// the credential, and let finishSimulatedNonStream surface a 499.
		// Checked first: a client cancel is never a provider classification.
		if result.clientAborted {
			break
		}
		if result.httpStatus >= http.StatusBadRequest {
			resp = nil
			result = simulatedNonStreamAttemptResult{
				httpStatus:    result.httpStatus,
				httpBody:      result.httpBody,
				providerLabel: result.providerLabel,
			}
			if retry, _ := ShouldRetryWithFallback(result.httpStatus, result.httpBody); !retry {
				break
			}
			p.recordBanSignal(cred, modelID, result.httpStatus, result.httpBody)
			p.reportHealth(r.Context(), attemptNumber, cred, modelID, result.httpStatus, 0, result.httpBody)
			p.metrics.RecordCredentialAttemptError(cred.Name)
			continue
		}
		if !result.transportFailure && !result.emptyStream {
			break
		}
		// A mid-stream transport break left this credential's response half-read;
		// count the failed attempt against it (ban signal + per-attempt metric), as
		// sendToCredential does for a break before any body arrives, so a credential
		// that keeps dropping streams is demoted and its error rate reflects it.
		// A content-free 2xx stream counts the same way: the credential answered
		// but delivered nothing. No response here, so no Retry-After: the worker
		// falls back to its cooldown.
		p.recordBanSignal(cred, modelID, http.StatusBadGateway, nil)
		p.reportHealth(r.Context(), attemptNumber, cred, modelID, http.StatusBadGateway, 0, nil)
		p.metrics.RecordCredentialAttemptError(cred.Name)
	}

	// The router-run DeepSeek Search/Fetch loop: the model asked for one of
	// the router's tools, so the router runs it and asks the model again.
	//
	// It runs here, on the reassembled body: a non-streaming client goes
	// through this path when the router forces stream:true upstream, and the
	// tool call only becomes visible after the reassembly.
	if result.streamErr == nil && len(result.finalChatBody) > 0 {
		// The two adapters never overlap: each engages only for its own
		// provider's credential, so exactly one of them runs.
		var assembled []byte
		var loopUsage *converter.TokenUsage
		var searches, searchProCalls, fetches int
		var loopErr error
		if p.moonshotToolsEnabled && moonshotToolsEnabledFor(modelID, cred) {
			assembled, loopUsage, searches, searchProCalls, fetches, loopErr = p.moonshotSimulatedLoop(
				r, w, logCtx, prepared, cred, modelID, realModelID, requestBody,
				result.finalChatBody, start, attemptedCreds)
		} else {
			assembled, loopUsage, searches, fetches, loopErr = p.deepSeekSimulatedLoop(
				r, w, logCtx, prepared, cred, modelID, realModelID, requestBody,
				result.finalChatBody, start, attemptedCreds)
		}
		switch {
		case errToolLoopAborted(loopErr):
			// The client went away (or the provider's response was already
			// handled): the loop stops here, and the router must not write
			// anything else to the dead connection.
			return
		case loopErr != nil:
			p.logger.WarnContext(r.Context(), "The router-run search/fetch loop failed",
				"model", modelID, "credential", cred.Name, "error", loopErr,
				"request_id", logCtx.RequestID)
			// A tool that already ran and returned results is billed even
			// though the model that followed it failed, so the loop's usage
			// rides along here too.
			if searches > 0 || searchProCalls > 0 || fetches > 0 {
				logCtx.DeepSeekToolUsage = loopUsage
			}
		case searches > 0 || searchProCalls > 0 || fetches > 0:
			result.finalChatBody = []byte(assembled)
			// The loop's steps are separate upstream requests: their tokens
			// are summed, and the router's own tool counters ride along.
			// The loop's usage is applied to the request's own usage after the
			// streaming log wrote its figures (below): the log read the last
			// chunk's usage, which carries only the last step's.
			logCtx.DeepSeekToolUsage = loopUsage
			p.logger.DebugContext(r.Context(), "The router ran the model's search/fetch tools",
				"model", modelID, "credential", cred.Name,
				"search_calls", searches, "search_pro_calls", searchProCalls, "fetch_calls", fetches)
		}
	}

	if result.streamErr == nil && result.httpStatus == 0 && logCtx.answerRefusalWithError(w) {
		result.httpStatus, result.httpBody = http.StatusBadRequest, []byte(refusalErrorBody)
	}
	p.finishSimulatedNonStream(w, r, resp, prepared, cred, modelID, realModelID, logCtx, saveResponseFn, targetURL, requestBody, result, rateLimitExhausted)
}

// finishSimulatedNonStream writes the client-facing outcome of a (possibly
// retried) simulated non-stream attempt: a masked error for a failed result,
// or the fully converted, reassembled body for a successful one. This is
// exactly what handleSimulatedNonStream used to do inline in a single pass,
// before retry support split it into attemptSimulatedNonStream + this tail.
func (p *Proxy) finishSimulatedNonStream(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	logCtx *RequestLogContext,
	saveResponseFn func(*responses.Response),
	targetURL string,
	requestBody []byte,
	result simulatedNonStreamAttemptResult,
	rateLimitExhausted bool,
) {
	publicModel := clientVisibleResponseModel(logCtx, modelID)
	tokenUsageOptions := result.tokenUsageOptions
	providerLabel := result.providerLabel
	logTokens := result.logTokens
	lastChunk := result.lastChunk
	completionEstimate := result.completionEstimate

	// The credential cascade ran out because every candidate was over its rate
	// limit, and no attempt produced a response to relay: that is a 429 with a
	// Retry-After, not a 502 ("All provider attempts failed") that blames the
	// provider for being broken. The same model answers normally once the
	// limit window rolls over.
	if rateLimitExhausted {
		p.writeSimulatedRateLimited(w, r, logCtx, cred, modelID, providerLabel, targetURL, completionEstimate, lastChunk, !tokenUsageOptions.AudioInputIncludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
		return
	}

	// A retried credential answered with a non-retryable HTTP error (429/5xx
	// with no more credentials left, or a permanently non-retryable status):
	// surface its real status with a masked body, exactly as the main loop
	// surfaces a final upstream error, instead of a generic 502.
	if result.httpStatus >= http.StatusBadRequest {
		p.logger.ErrorContext(respCtx(resp), "Simulated non-stream retry ended on an upstream error",
			"credential", cred.Name, "provider", providerLabel, "model", modelID,
			"error_code", result.httpStatus, "request_id", logCtx.RequestID)
		p.setPromptTokensEstimate(logCtx, requestBody, realModelID)
		// Same classification the main loop applies to a final non-2xx upstream
		// response (see proxy.go's "Process final response" error branch), so the
		// spend-log/analytics row matches what the client actually receives.
		logCtx.ErrorMsg = classifiedErrorMessage(result.httpStatus, result.httpBody)
		logCtx.noteErrorCode(result.httpStatus, result.httpBody)
		logCtx.ErrorBodyRaw = extractErrorBodyRaw(result.httpBody)
		// finalizeStreamingLog writes the spend row synchronously from logCtx
		// (TargetURL -> api_base), so set it (and ClientResponseBody, below)
		// before that write, not after. ClientResponseBody must be recomputed
		// here even though a terminal stream error already stamped it
		// (markProxyProviderStreamError) with the provider's raw payload: that
		// assumption only holds for a client that is genuinely streaming, where
		// those bytes were already relayed live. Here the response is still
		// being buffered for reassembly -- nothing has reached the client yet
		// -- so the logged/published body must be the masked one, not the raw
		// one the stream-error capture assumed was already seen.
		logCtx.TargetURL = targetURL
		clientBody, _, _ := clientResponseBodyForCredential(result.httpStatus, result.httpBody, cred, modelID, logCtx.RequestID)
		logCtx.ClientResponseBody = string(clientBody)
		p.finalizeStreamingLog(logCtx, completionEstimate, lastChunk, providerLabel, result.httpStatus, !tokenUsageOptions.AudioInputIncludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
		// A surfaced 429 must carry a Retry-After header, exactly as the main
		// loop's final-error path does (ensureRetryAfterOn429): a client told to
		// back off with no hint will otherwise hammer the pool immediately.
		p.ensureRetryAfterOn429(w, result.httpStatus, nil, modelID, logCtx.Scope)
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Content-Length", fmt.Sprintf("%d", len(clientBody)))
		applyCredentialResponseHeaders(w, cred)
		p.rememberImagePolicyRefusal(logCtx, result.httpStatus, result.httpBody)
		w.WriteHeader(result.httpStatus)
		_, _ = w.Write(clientBody)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = result.httpStatus
		return
	}

	if result.clientAborted {
		// The client disconnected mid-stream (context canceled). The provider was
		// still answering, so this is not a router/provider failure: surface 499
		// with the same outcome the main non-streaming path records for a client
		// cancel, instead of a 502 that would blame the credential and mislead
		// analytics. logCtx.StreamOutcome is already "client_aborted" (set by
		// markStreamFailure); ErrorOrigin is set so the health/ban accounting
		// downstream treats it as a client cancel too.
		p.logger.DebugContext(respCtx(resp), "Simulated non-stream response aborted: client disconnected",
			"credential", cred.Name, "provider", providerLabel, "model", modelID,
			"error", result.streamErr, "request_id", logCtx.RequestID)
		p.setPromptTokensEstimate(logCtx, requestBody, realModelID)
		logCtx.ErrorMsg = "Client disconnected before a response was received"
		logCtx.ErrorOrigin = ErrorOriginClientCanceled
		logCtx.TargetURL = targetURL
		p.finalizeStreamingLog(logCtx, completionEstimate, lastChunk, providerLabel, StatusClientClosedRequest, !tokenUsageOptions.AudioInputIncludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
		logCtx.Status = "failure"
		logCtx.HTTPStatus = StatusClientClosedRequest
		WriteErrorClientClosed(w, logCtx.ErrorMsg)
		return
	}

	if isClientRequestFault(result.streamErr) {
		writeClientRequestFault(w, logCtx, result.streamErr)
		return
	}
	if result.streamErr != nil {
		p.logger.ErrorContext(respCtx(resp), "Simulated non-stream response failed",
			"credential", cred.Name, "provider", providerLabel, "model", modelID,
			"error", result.streamErr, "request_id", logCtx.RequestID)
		p.setPromptTokensEstimate(logCtx, requestBody, realModelID)
		failureStatus := simulatedFailureStatus(result.streamErr)
		p.finalizeStreamingLog(logCtx, completionEstimate, lastChunk, providerLabel, failureStatus, !tokenUsageOptions.AudioInputIncludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)
		p.writeSimulatedError(w, cred, logCtx, failureStatus, targetURL)
		return
	}

	if logTokens > 0 {
		p.rateLimiter.ConsumeTokens(cred.Name, logTokens)
		if modelID != "" {
			p.rateLimiter.ConsumeModelTokens(cred.Name, modelID, logTokens)
		}
	}

	switch {
	case result.captured != nil:
		p.finishSimulatedNativeNonStream(w, r, resp, prepared, cred, modelID, realModelID, logCtx, saveResponseFn, targetURL, requestBody, result)
		return
	case result.responsesBody != nil:
		p.finishSimulatedPassthroughNonStream(w, r, resp, prepared, cred, modelID, realModelID, logCtx, saveResponseFn, requestBody, result)
		return
	}

	conv := result.conv
	// Client-format conversion chain — mirrors the plain non-stream path
	// (proxy.go "Process final response"): the reassembled body is OpenAI
	// Chat-shaped, so the same converters run on it.
	finalBody := result.finalChatBody
	if conv.IsPassthrough() {
		finalBody = rewriteResponseModelAlias(finalBody, realModelID, modelID)
		finalBody = openai.StripServerToolCalls(finalBody)
	}
	if prepared.convertedMessages {
		messagesBody, convErr := anthropicconv.ChatToMessages(finalBody, prepared.messagesMetadata,
			tokenUsageOptions.CacheWriteTTLHeader5mTokens, tokenUsageOptions.CacheWriteTTLHeader1hTokens)
		if convErr != nil {
			p.logger.ErrorContext(respCtx(resp), "Failed to convert to Messages API format (simulated non-stream)",
				"credential", cred.Name, "model", modelID, "error", convErr,
				"request_id", logCtx.RequestID)
		} else {
			finalBody = messagesBody
			// Same contract reset the plain non-stream path applies after any
			// client-format conversion (proxy.go "Process final response").
			tokenUsageOptions.AudioInputIncludesCachedAudio = false
		}
	} else if prepared.convertedResp {
		responsesBody, convErr := responses.ChatToResponse(
			finalBody,
			responses.WithAudioInputIncludesCachedAudio(tokenUsageOptions.AudioInputIncludesCachedAudio),
		)
		if convErr != nil {
			p.logger.ErrorContext(respCtx(resp), "Failed to convert to Responses API format (simulated non-stream)",
				"credential", cred.Name, "model", modelID, "error", convErr,
				"request_id", logCtx.RequestID)
		} else {
			var respObj responses.Response
			if err := json.Unmarshal(responsesBody, &respObj); err == nil {
				applyConvertedResponsesMetadata(&respObj, prepared.responsesMetadata)
				if enriched, marshalErr := json.Marshal(&respObj); marshalErr == nil {
					responsesBody = enriched
				}
				if saveResponseFn != nil {
					saveResponseFn(&respObj)
				}
			} else if saveResponseFn != nil {
				var r2 responses.Response
				if json.Unmarshal(responsesBody, &r2) == nil {
					saveResponseFn(&r2)
				}
			}
			finalBody = responsesBody
			// Same contract reset as the plain non-stream path.
			tokenUsageOptions.AudioInputIncludesCachedAudio = false
		}
	}

	if normalizedBody := normalizeSuccessfulResponseModel(finalBody, endpointFromLogContext(logCtx), publicModel); !bytes.Equal(normalizedBody, finalBody) {
		finalBody = normalizedBody
		for key := range resp.Header {
			if isRepresentationIntegrityHeader(key) {
				resp.Header.Del(key)
			}
		}
	}
	if normalizedBody, changed := modelutils.NormalizeCompletionUsage(finalBody, publicModel); changed {
		finalBody = normalizedBody
		dropRepresentationIntegrityHeaders(resp.Header)
	}

	// web_search travels in the reassembled body unless the request hides it,
	// mirroring the plain non-stream path (strip only when HideWebSearchResults).
	if logCtx.HideWebSearchResults {
		if stripped, ok := stripWebSearchResults(finalBody); ok {
			finalBody = stripped
			dropRepresentationIntegrityHeaders(resp.Header)
		}
	}
	// Correlate billing/analytics rows with the provider's own completion id,
	// same as the plain non-stream and streaming paths.
	logCtx.captureClientResponseID(finalBody)
	// The reassembled body the client is about to receive, captured for the
	// router-response write-path. This is the force_stream_for_ttft path, so
	// it is where most non-streaming clients' answers are produced -- the
	// plain non-stream path below only serves the requests that did not go
	// through the forced stream.
	//
	// The body is the REASSEMBLED (non-stream) shape, not the SSE the client
	// received: the client asked for JSON and got JSON, so this is what it
	// saw. isStreamingResp stays false here, and the flag on the event
	// records that the client had asked for a stream.
	p.captureRouterResponse(logCtx, finalBody, false)
	// The reassembled answer, read the way a buffered one is: what ended it and
	// how long it is. The stream above also fed the completion accumulator, but
	// this body is what the client received, and it is already in hand.
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		logCtx.stops().ObserveBody(finalBody)
		logCtx.outputChars = outputCharsFromBody(finalBody, endpointFromLogContext(logCtx))
	}
	audioInputAlreadyExcludesCachedAudio := !tokenUsageOptions.AudioInputIncludesCachedAudio

	// Stream-domain logging: usage extraction from the stream, spend log, TTFT
	// metric and kafka event — all keyed off CompletionStartTime / lastChunk.
	p.setPromptTokensEstimate(logCtx, requestBody, realModelID)
	// The router-run tool loop's own usage is applied inside
	// finalizeStreamingLog (it writes the spend row synchronously from the
	// request's usage, and it read the last chunk's figures -- which carry
	// only the last step's, while the loop's steps are separate upstream
	// requests the client was charged for).
	p.finalizeStreamingLog(logCtx, completionEstimate, lastChunk, providerLabel, resp.StatusCode, audioInputAlreadyExcludesCachedAudio, tokenUsageOptions.TrustDeepSeekNativeUsage)

	logCtx.RequestCompleted = true

	// Client-facing headers: copy the provider's, then fix the ones that are
	// meaningless on a reassembled body. The upstream answered SSE, so its
	// Content-Type must not leak to a client that asked for JSON.
	p.copyResponseHeaders(w, resp.Header, cred, false)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Del("X-Accel-Buffering")
	if tokenUsageOptions.AudioInputIncludesCachedAudio {
		p.markAudioUsageIncludesCachedForClient(w, logCtx)
	} else {
		p.markAudioUsageExcludesCachedForClient(w, logCtx)
	}
	p.setCredentialResponseHeader(w, logCtx, cred.Name)
	p.setResponseCostHeader(w, logCtx)

	p.writeSimulatedBody(w, r, resp, cred, modelID, logCtx, finalBody)
}

// attemptSimulatedNativeNonStream captures the terminal Responses object produced by the provider converter.
func (p *Proxy) attemptSimulatedNativeNonStream(
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	provResponses responses.ProviderResponses,
	modelID string,
	logCtx *RequestLogContext,
) simulatedNonStreamAttemptResult {
	publicModel := clientVisibleResponseModel(logCtx, modelID)
	realModelID := modelID
	if logCtx != nil && logCtx.RealModelID != "" {
		realModelID = logCtx.RealModelID
	}
	tokenUsageOptions := tokenUsageExtractionOptionsForResponse(modelID, realModelID, cred, resp.Header)
	providerLabel := "native_responses"

	pr, pw := io.Pipe()
	defer func() { _ = pr.Close() }()
	var totalTokens int
	completion := p.newCompletionTokenAccumulator(modelID, logCtx)
	var lastChunk []byte
	rawProviderStreamError := &proxyStreamErrorCapture{}
	outputStreamError := &proxyStreamErrorCapture{}
	providerReader := io.TeeReader(resp.Body, proxyStreamErrorObserver{capture: rawProviderStreamError})
	// The provider's own stream, for what ended the answer: the native
	// converters (Anthropic, Vertex) do not report a stop reason themselves,
	// and the terminal object below has its status forced to "completed" for
	// the client. As in handleTransformedStreaming's watchStops.
	providerReader = stopinfo.NewObserver(logCtx.stops()).Tee(providerReader)

	// Captured from StreamTo's terminal callback: the fully assembled non-stream
	// Responses object the client asked for. Guarded by the WaitGroup below.
	var captured *responses.Response

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		transformer := func(rr io.Reader, _ string, ww io.Writer) error {
			return provResponses.StreamTo(rr, ww, publicModel, prepared.responsesMetadata, func(final *responses.Response) {
				captured = final
			})
		}
		err := transformer(providerReader, modelID, &tokenCapturingWriter{
			writer:     pw,
			tokens:     &totalTokens,
			completion: completion,
			logger:     p.logger,
			onChunk: func(chunk []byte, payloads [][]byte, hasUsage bool) {
				outputStreamError.Observe(chunk)
				if logCtx != nil && hasUsage {
					if usage := extractTokenUsageFromPayloads(payloads, tokenUsageOptions); usage != nil {
						if logCtx.TokenUsage == nil {
							logCtx.TokenUsage = &converter.TokenUsage{}
						}
						logCtx.TokenUsage.MergeNonZero(usage)
					}
				}
				rememberLastStreamDataChunk(&lastChunk, chunk)
			},
		})
		if err != nil {
			p.logger.ErrorContext(respCtx(resp), "Simulated native non-stream transform goroutine error",
				"provider", providerLabel, "error", err)
			_ = pw.CloseWithError(fmt.Errorf("%s transform: %w", providerLabel, err))
		} else {
			_ = pw.Close()
		}
	}()

	// Drain the converted Responses SSE, stamping TTFT on the first real content
	// delta with the same incremental scanner the live streaming path uses.
	clientReader := normalizeSuccessfulResponseModelStream(
		promanutils.NewSanitizingSSEReader(pr, publicModel),
		resp.StatusCode,
		logCtx,
		modelID,
	)
	deadline := startStreamReadDeadline(resp.Body, p.requestTimeout)
	overflow, lastReadErr := p.drainForcedStream(clientReader, logCtx, nil)
	_ = pr.Close()
	wg.Wait()
	lastReadErr = deadline.stop(lastReadErr)

	logTokens := totalTokens
	if logTokens == 0 {
		logTokens = completion.TokenCount()
	}

	readErrForResolve := lastReadErr
	if errors.Is(readErrForResolve, io.EOF) {
		readErrForResolve = nil
	}

	var streamErr error
	var clientAborted bool
	var classifiedStatus int
	var classifiedPayload []byte
	if streamErr = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, readErrForResolve, rawProviderStreamError, outputStreamError); streamErr != nil {
		markStreamFailure(logCtx, streamErr)
		clientAborted = isClientCanceledTransportError(logCtx.Request, streamErr)
		// The upstream answered 2xx but its stream ended in a terminal error
		// event: the status that event implies (429 for a rate limit, 400 for
		// a content-policy refusal) is the status this attempt really failed
		// with. The chat-shaped sibling (attemptSimulatedNonStream) already
		// classifies it this way; without it the native Responses path
		// reported every provider-side rate limit as a bare 502.
		if payload := streamErrorPayloadForClassification(logCtx); payload != "" {
			if status := statusCodeFromProviderStreamError(payload); status >= http.StatusBadRequest {
				classifiedStatus = status
				classifiedPayload = []byte(payload)
			}
		}
	} else if overflow {
		streamErr = ErrResponseBodyTooLarge
		markStreamFailure(logCtx, streamErr)
	} else if captured == nil {
		streamErr = fmt.Errorf("simulated native non-stream response: converter produced no terminal Responses object")
		markStreamFailure(logCtx, streamErr)
	} else if captured.StreamCut {
		// The provider's stream ended cleanly but before its terminal event:
		// the same failure as a connection dropped mid-stream, as on the
		// chat-shaped path (attemptSimulatedNonStream).
		streamErr = fmt.Errorf("simulated native non-stream response: %w", errForcedStreamTruncated)
		markStreamFailure(logCtx, streamErr)
	}

	if !clientAborted {
		logCtx.markAttemptFailed(cred.Name, streamErr)
	}

	return simulatedNonStreamAttemptResult{
		providerLabel:      "native_responses",
		captured:           captured,
		logTokens:          logTokens,
		lastChunk:          lastChunk,
		completionEstimate: completion.TokenCount(),
		streamErr:          streamErr,
		// The only retryable shape: a genuine transport break, same rule as
		// attemptSimulatedNonStream (see its doc comment). A stream that ended
		// early without a transport error is the same break.
		transportFailure: readErrForResolve != nil || errors.Is(streamErr, errForcedStreamTruncated),
		clientAborted:    clientAborted,
		// A classifiable terminal error event keeps its real status: the
		// client must be able to tell a rate limit (429) from an outage.
		httpStatus: classifiedStatus,
		httpBody:   classifiedPayload,
	}
}

func (p *Proxy) finishSimulatedNativeNonStream(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	logCtx *RequestLogContext,
	saveResponseFn func(*responses.Response),
	targetURL string,
	requestBody []byte,
	result simulatedNonStreamAttemptResult,
) {
	completionEstimate := result.completionEstimate
	lastChunk := result.lastChunk
	const providerLabel = "native_responses"

	captured := result.captured
	publicModel := clientVisibleResponseModel(logCtx, modelID)
	applyResponsesMetadata(captured, prepared.responsesMetadata)
	// What the provider's own terminal object said, before the status is forced
	// for the client below: status "incomplete" with incomplete_details is the
	// end of the answer, and the forced "completed" would otherwise report a
	// sample stopped at its output limit as an ordinary stop.
	if raw, rawErr := json.Marshal(captured); rawErr == nil {
		logCtx.stops().ObserveBody(raw)
	}
	// The client asked for a non-streaming response: it must not carry the
	// streaming artifacts the converter stamps on the live path. Force the
	// terminal status like the plain non-stream path does.
	captured.Status = "completed"
	if saveResponseFn != nil {
		saveResponseFn(captured)
	}
	finalBody, marshalErr := json.Marshal(captured)
	if marshalErr != nil {
		// Fatal: a marshal failure is not a credential problem, retrying
		// elsewhere would not help -- same as overflow/no-content above.
		streamErr := fmt.Errorf("simulated native non-stream response: marshal terminal object: %w", marshalErr)
		p.logger.ErrorContext(respCtx(resp), "Simulated native non-stream response failed",
			"credential", cred.Name, "provider", providerLabel, "model", modelID,
			"error", streamErr, "request_id", logCtx.RequestID)
		markStreamFailure(logCtx, streamErr)
		p.setPromptTokensEstimate(logCtx, requestBody, realModelID)
		failureStatus := simulatedFailureStatus(streamErr)
		p.finalizeStreamingLog(logCtx, completionEstimate, lastChunk, providerLabel, failureStatus, true, deepSeekNativeCapableFor(modelID, realModelID, cred))
		p.writeSimulatedError(w, cred, logCtx, failureStatus, targetURL)
		return
	}

	// Mirror the plain non-stream path's post-conversion normalization so the
	// simulated body is indistinguishable from a native non-stream response.
	if normalizedBody := normalizeSuccessfulResponseModel(finalBody, endpointFromLogContext(logCtx), publicModel); !bytes.Equal(normalizedBody, finalBody) {
		finalBody = normalizedBody
		dropRepresentationIntegrityHeaders(resp.Header)
	}
	if normalizedBody, changed := modelutils.NormalizeCompletionUsage(finalBody, publicModel); changed {
		finalBody = normalizedBody
		dropRepresentationIntegrityHeaders(resp.Header)
	}
	if logCtx.HideWebSearchResults {
		if stripped, ok := stripWebSearchResults(finalBody); ok {
			finalBody = stripped
			dropRepresentationIntegrityHeaders(resp.Header)
		}
	}
	logCtx.captureClientResponseID(finalBody)
	// The answer's length, from the body the client gets. What ended the answer
	// was already observed above, from the provider's own terminal object: the
	// forced "completed" status below would overwrite its incomplete status with
	// "stop" (a sample stopped at the output limit would read as a normal end).
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		logCtx.outputChars = outputCharsFromBody(finalBody, endpointFromLogContext(logCtx))
	}

	p.setPromptTokensEstimate(logCtx, requestBody, realModelID)
	p.finalizeStreamingLog(logCtx, completionEstimate, lastChunk, providerLabel, resp.StatusCode, true, deepSeekNativeCapableFor(modelID, realModelID, cred))

	logCtx.RequestCompleted = true

	p.copyResponseHeaders(w, resp.Header, cred, false)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Del("X-Accel-Buffering")
	p.markAudioUsageExcludesCachedForClient(w, logCtx)
	p.setCredentialResponseHeader(w, logCtx, cred.Name)
	p.setResponseCostHeader(w, logCtx)

	p.writeSimulatedBody(w, r, resp, cred, modelID, logCtx, finalBody)
}

// attemptSimulatedPassthroughNonStream reads the terminal event of a Responses stream.
func (p *Proxy) attemptSimulatedPassthroughNonStream(
	resp *http.Response,
	cred *config.CredentialConfig,
	modelID string,
	logCtx *RequestLogContext,
) simulatedNonStreamAttemptResult {
	realModelID := modelID
	if logCtx != nil && logCtx.RealModelID != "" {
		realModelID = logCtx.RealModelID
	}
	tokenUsageOptions := tokenUsageExtractionOptionsForResponse(modelID, realModelID, cred, resp.Header)

	var totalTokens int
	completion := p.newCompletionTokenAccumulator(modelID, logCtx)
	var lastChunk []byte
	rawProviderStreamError := &proxyStreamErrorCapture{}

	var (
		finalBody      []byte
		sawTerminal    bool
		streamErr      error
		completedEvent []byte
		// What finalizeStreamingLog reads from completedEvent.
		completedEventParse *finalChunkParse
	)

	providerReader := io.TeeReader(resp.Body, proxyStreamErrorObserver{capture: rawProviderStreamError})
	lines := newResponsesStreamLines()
	deadline := startStreamReadDeadline(resp.Body, p.requestTimeout)
	overflow, lastReadErr := p.drainForcedStream(providerReader, logCtx, func(chunk []byte) {
		completion.AddChunk(chunk)
		if tokens := extractTokensFromPayloads(splitSSEPayloads(chunk, nil)); tokens > 0 {
			totalTokens = tokens
		}
		rememberLastStreamDataChunk(&lastChunk, chunk)
		// Walk complete SSE lines for the terminal Responses event.
		lines.Observe(chunk, func(line []byte) {
			// Some Responses-compatible upstreams (e.g. Alibaba DashScope
			// via a proxy) emit "data:{...}" without the space — requiring
			// "data: " made every event invisible and the terminal event
			// never seen.
			jsonData := responsesStreamDataPayload(line)
			if jsonData == nil {
				return
			}
			// As in handlePassthroughResponsesStreaming, the event need
			// not fit responses.Response (e.g. non-string metadata values):
			// its response object is returned as sent, and decoded whole
			// only best-effort, below.
			event, ok := parseResponsesTerminalEvent(jsonData)
			if !ok {
				return
			}
			sawTerminal = true
			completedEvent = bytes.Clone(jsonData) // line is only valid during this call
			completedEventParse = event.finalChunkParse(completedEvent, true, tokenUsageOptions.TrustDeepSeekNativeUsage)
			finalBody = terminalResponseJSON(completedEvent)
			// Read from the whole event: one network read may hold only a part of it,
			// and the early events already report zero built-in tool calls.
			if usage := converter.ExtractTokenUsageWithOptions(completedEvent, tokenUsageOptions); usage != nil && logCtx != nil {
				if logCtx.TokenUsage == nil {
					logCtx.TokenUsage = &converter.TokenUsage{}
				}
				logCtx.TokenUsage.MergeNonZero(usage)
			}
		})
	})
	lastReadErr = deadline.stop(lastReadErr)
	streamErr = lastReadErr

	logTokens := totalTokens
	if logTokens == 0 {
		logTokens = completion.TokenCount()
	}

	var clientAborted bool
	var classifiedStatus int
	var classifiedPayload []byte
	if streamErr = resolveCapturedProviderStreamError(logCtx, resp.StatusCode, streamErr, rawProviderStreamError); streamErr != nil {
		markStreamFailure(logCtx, streamErr)
		clientAborted = isClientCanceledTransportError(logCtx.Request, streamErr)
		// The upstream answered 2xx but its stream ended in a terminal error
		// event: the status that event implies (429 for a rate limit, 400 for
		// a content-policy refusal) is the status this attempt really failed
		// with. The chat-shaped sibling (attemptSimulatedNonStream) already
		// classifies it this way; without it the passthrough Responses path
		// reported every provider-side rate limit as a bare 502.
		if payload := streamErrorPayloadForClassification(logCtx); payload != "" {
			if status := statusCodeFromProviderStreamError(payload); status >= http.StatusBadRequest {
				classifiedStatus = status
				classifiedPayload = []byte(payload)
			}
		}
	} else if overflow {
		streamErr = ErrResponseBodyTooLarge
		markStreamFailure(logCtx, streamErr)
	} else if !sawTerminal || finalBody == nil {
		streamErr = fmt.Errorf("simulated passthrough non-stream response: no terminal Responses event in upstream stream")
		markStreamFailure(logCtx, streamErr)
	}

	if !clientAborted {
		logCtx.markAttemptFailed(cred.Name, streamErr)
	}

	return simulatedNonStreamAttemptResult{
		providerLabel:       "openai",
		responsesBody:       finalBody,
		completedEvent:      completedEvent,
		completedEventParse: completedEventParse,
		logTokens:           logTokens,
		lastChunk:           lastChunk,
		completionEstimate:  completion.TokenCount(),
		streamErr:           streamErr,
		// The only retryable shape: a genuine transport break (lastReadErr is
		// only ever set for a non-EOF read error above), same rule as
		// attemptSimulatedNonStream (see its doc comment).
		transportFailure: lastReadErr != nil,
		clientAborted:    clientAborted,
		// A classifiable terminal error event keeps its real status: the
		// client must be able to tell a rate limit (429) from an outage.
		httpStatus: classifiedStatus,
		httpBody:   classifiedPayload,
	}
}

func (p *Proxy) finishSimulatedPassthroughNonStream(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	logCtx *RequestLogContext,
	saveResponseFn func(*responses.Response),
	requestBody []byte,
	result simulatedNonStreamAttemptResult,
) {
	completionEstimate := result.completionEstimate
	lastChunk := result.lastChunk

	publicModel := clientVisibleResponseModel(logCtx, modelID)
	finalBody := result.responsesBody

	// Enrich with request-echoed metadata and persist, mirroring the plain
	// passthrough non-stream branch.
	var respObj responses.Response
	if err := json.Unmarshal(finalBody, &respObj); err == nil {
		applyResponsesMetadata(&respObj, prepared.responsesMetadata)
		if enriched, mErr := json.Marshal(&respObj); mErr == nil {
			finalBody = enriched
		}
		if saveResponseFn != nil {
			saveResponseFn(&respObj)
		}
	} else {
		p.logger.WarnContext(respCtx(resp), "Simulated passthrough non-stream response does not decode as a Responses object; returned as sent, not stored",
			"credential", cred.Name, "model", modelID, "error", err, "request_id", logCtx.RequestID)
	}

	if normalizedBody := normalizeSuccessfulResponseModel(finalBody, endpointFromLogContext(logCtx), publicModel); !bytes.Equal(normalizedBody, finalBody) {
		finalBody = normalizedBody
		dropRepresentationIntegrityHeaders(resp.Header)
	}
	if normalizedBody, changed := modelutils.NormalizeCompletionUsage(finalBody, publicModel); changed {
		finalBody = normalizedBody
		dropRepresentationIntegrityHeaders(resp.Header)
	}
	if logCtx.HideWebSearchResults {
		if stripped, ok := stripWebSearchResults(finalBody); ok {
			finalBody = stripped
			dropRepresentationIntegrityHeaders(resp.Header)
		}
	}
	logCtx.captureClientResponseID(finalBody)

	finalChunk, finalParse := lastChunk, (*finalChunkParse)(nil)
	if len(result.completedEvent) > 0 {
		finalChunk, finalParse = result.completedEvent, result.completedEventParse
	}
	// What ended the answer and how long it is, from the body the client gets.
	if resp.StatusCode >= http.StatusOK && resp.StatusCode < http.StatusMultipleChoices {
		logCtx.stops().ObserveBody(finalBody)
		logCtx.outputChars = outputCharsFromBody(finalBody, endpointFromLogContext(logCtx))
	}
	p.setPromptTokensEstimate(logCtx, requestBody, realModelID)
	p.finalizeStreamingLogParsed(logCtx, completionEstimate, finalChunk, finalParse, "openai", resp.StatusCode, true, deepSeekNativeCapableFor(modelID, realModelID, cred))

	logCtx.RequestCompleted = true

	p.copyResponseHeaders(w, resp.Header, cred, false)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Del("X-Accel-Buffering")
	p.markAudioUsageExcludesCachedForClient(w, logCtx)
	p.setCredentialResponseHeader(w, logCtx, cred.Name)
	p.setResponseCostHeader(w, logCtx)

	p.writeSimulatedBody(w, r, resp, cred, modelID, logCtx, finalBody)
}

// writeSimulatedBody writes a buffered non-stream body to the client, mirroring
// the plain non-stream write path (compression negotiation, Content-Length,
// deadlines, aborted-request accounting). All three simulated non-stream
// callers (chat-shaped, native Responses, passthrough Responses) have
// finalized the request's usage by now, so -- same as the plain
// non-streaming path in proxy.go -- this is the place to add the client's
// usage.cost to the body (see client_cost.go), independent of
// response_cost_mode.
func (p *Proxy) writeSimulatedBody(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	cred *config.CredentialConfig,
	modelID string,
	logCtx *RequestLogContext,
	body []byte,
) {
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		body = p.withClientCost(logCtx, body, logCtx.TokenUsage)
	}

	acceptEncoding := r.Header.Get("Accept-Encoding")
	acceptedEncodings := ParseAcceptEncoding(acceptEncoding)
	targetEncoding := SelectBestEncoding(acceptedEncodings)

	outputBody := body
	if targetEncoding != "identity" && len(body) > 0 {
		compressedBody, usedEncoding, compErr := CompressBody(body, targetEncoding)
		if compErr != nil {
			p.logger.WarnContext(r.Context(), "Failed to compress response body",
				"credential", cred.Name, "encoding", targetEncoding, "error", compErr)
		} else {
			outputBody = compressedBody
			w.Header().Set("Content-Encoding", usedEncoding)
		}
	}

	w.Header().Set("Content-Length", fmt.Sprintf("%d", len(outputBody)))

	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Now().Add(30 * time.Second))
	w.WriteHeader(resp.StatusCode)

	_ = rc.SetWriteDeadline(time.Now().Add(30 * time.Second))
	if _, err := p.streamResponseBody(w, bytes.NewReader(outputBody)); err != nil {
		if isClientDisconnectError(err) {
			p.logger.DebugContext(r.Context(), "Client disconnected during simulated non-stream response body copy", "error", err)
			p.recordAbortedRequest(cred.Name, r.URL.Path, modelID)
		} else {
			p.logger.ErrorContext(r.Context(), "Failed to copy simulated non-stream response body", "error", err)
		}
	} else if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		p.bindSessionAfterSuccess(logCtx, modelID, cred.Name)
	}
}

// simulatedFailureStatus classifies a failed simulated non-stream attempt for
// both the client response and the spend log -- 504 for a timeout-shaped
// error (mirrors the isTimeoutError convention used elsewhere, e.g. the "all
// attempts exhausted" tail), 502 otherwise. Used in place of resp.StatusCode
// (the *upstream's* original 2xx, meaningless once the attempt has actually
// failed) at every failure call site in this file: finalizeStreamingLog bakes
// its statusCode argument into the spend log synchronously, and does so
// *before* writeSimulatedError ever runs, so passing resp.StatusCode there
// logged a clean 200 for a request the client was about to receive 502/504
// for -- nothing after finalizeStreamingLog can correct that row after the
// fact, Logged is already true.
func simulatedFailureStatus(err error) int {
	if isTimeoutError(err) {
		return http.StatusGatewayTimeout
	}
	return http.StatusBadGateway
}

// simulatedRetryReason is why a simulated non-stream attempt is retried: its
// answer's or its stream error event's status, an empty stream, else a break.
func simulatedRetryReason(status int, emptyStream bool) RetryReason {
	switch {
	case status > 0:
		return retryReasonForStatus(status)
	case emptyStream:
		return RetryReasonEmpty
	}
	return RetryReasonNetErr
}

// resetSimulatedAttemptState clears the outcome fields a failed attempt may
// have set on logCtx via markStreamFailure or markProxyProviderStreamError
// (Status, StreamOutcome, ErrorMsg, ErrorBodyRaw, StreamErrorPayload,
// ClientResponseBody, ErrorOrigin, HTTPStatus) plus CompletionStartTime, so a
// dead attempt on a credential that handleSimulatedNonStream's retry loop
// moves past never leaks into the outcome of a later attempt on the same
// logCtx. It returns the stream outcome it cleared.
func resetSimulatedAttemptState(logCtx *RequestLogContext) (outcome string) {
	if logCtx == nil {
		return ""
	}
	outcome = logCtx.StreamOutcome
	logCtx.Status = ""
	logCtx.StreamOutcome = ""
	logCtx.ErrorMsg = ""
	logCtx.ErrorBodyRaw = ""
	// StreamErrorPayload is the untruncated copy the classifier reads (see its
	// doc comment), so it must be cleared with ErrorBodyRaw and for the same
	// reason: it is the dead attempt's own failure. Left set, the next attempt
	// on another credential would be classified from THIS credential's error
	// even when its own failure carried no payload at all -- a transport reset
	// says nothing, markStreamFailure sets no payload, and the accessor prefers
	// this field over the (correctly emptied) ErrorBodyRaw.
	logCtx.StreamErrorPayload = ""
	logCtx.ClientResponseBody = ""
	logCtx.ErrorOrigin = ""
	logCtx.HTTPStatus = 0
	logCtx.errorCodeHint = ""
	logCtx.CompletionStartTime = time.Time{}
	// The dead attempt's stop data (a refusal, a guardrail block) belongs to
	// it, not to the attempt that succeeds next.
	logCtx.stops().Reset()
	// TokenUsage is accumulated via MergeNonZero (onChunk, below) -- a field
	// a dead attempt's usage chunk reported (e.g. cached/web-search tokens)
	// but the attempt that actually succeeds never does is NOT overwritten
	// back to zero by MergeNonZero, so it would otherwise survive into the
	// billed usage of a response that never had it.
	logCtx.TokenUsage = nil
	// The tracked usage frame describes the attempt that reported it too: keeping
	// it would let a dead attempt's field presence decide whether the successful
	// attempt's zero is final.
	logCtx.lastUsageInfo = nil
	logCtx.lastUsageAnswerProgress = 0
	logCtx.answerProgress = 0
	return outcome
}

// writeSimulatedError writes a masked JSON error for a failed simulated
// non-stream response (stream-level provider error or reassembly failure).
func (p *Proxy) writeSimulatedError(w http.ResponseWriter, cred *config.CredentialConfig, logCtx *RequestLogContext, statusCode int, targetURL string) {
	applyCredentialResponseHeaders(w, cred)
	body := maskedUpstreamErrorBody(statusCode, logCtx.RequestID)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Content-Length", fmt.Sprintf("%d", len(body)))
	w.WriteHeader(statusCode)
	_, _ = w.Write(body)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = statusCode
	logCtx.TargetURL = targetURL
}

// writeSimulatedSlotBusy writes the client-facing outcome of a simulated
// non-stream request whose retry cannot run: the model it resolved to limits
// concurrent image generations and every slot is taken. It is the same answer
// proxyRequest gives before its first attempt -- a 429 with a Retry-After, not
// a 502 -- and nothing was sent to the provider.
func (p *Proxy) writeSimulatedSlotBusy(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	cred *config.CredentialConfig,
	modelID, targetURL string,
) {
	p.logger.WarnContext(r.Context(), "Too many concurrent image generations for the model of a retried simulated non-stream attempt",
		"credential", cred.Name, "model", modelID, "request_id", logCtx.RequestID)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusTooManyRequests
	logCtx.ErrorMsg = "Too many concurrent image generations for this model, retry shortly"
	logCtx.TargetURL = targetURL
	w.Header().Set("Retry-After", "1")
	WriteErrorRateLimit(w, logCtx.ErrorMsg)
}

// writeSimulatedRateLimited writes the client-facing outcome of a simulated
// non-stream request whose credential cascade ran out because every candidate
// was over its rate limit (RPM/TPM saturated) and no attempt produced a
// response to relay.
//
// This is a 429 with a Retry-After, not a 502: the model is momentarily over
// its limit and answers normally once the window rolls over, so reporting it as
// an outage both misstates the cause and leaves the client retrying blindly
// (which is exactly how a rate-limited model turns into a request storm).
// It mirrors the outcome the direct path already produces for the same
// condition (selectCredentialForModel's "Rate limit exceeded" branch).
func (p *Proxy) writeSimulatedRateLimited(
	w http.ResponseWriter,
	r *http.Request,
	logCtx *RequestLogContext,
	cred *config.CredentialConfig,
	modelID, providerLabel, targetURL string,
	completionEstimate int,
	lastChunk []byte,
	audioInputAlreadyExcludesCachedAudio bool,
	trustDeepSeekNativeUsage bool,
) {
	p.logger.WarnContext(r.Context(), "All credentials for this model are rate limited",
		"credential", cred.Name, "provider", providerLabel, "model", modelID,
		"request_id", logCtx.RequestID)
	logCtx.ErrorMsg = "All credentials for this model are currently rate limited"
	logCtx.ErrorOrigin = ErrorOriginAllCredentialsRateLimited
	logCtx.TargetURL = targetURL
	p.finalizeStreamingLog(logCtx, completionEstimate, lastChunk, providerLabel, http.StatusTooManyRequests, audioInputAlreadyExcludesCachedAudio, trustDeepSeekNativeUsage)
	logCtx.Status = "failure"
	logCtx.HTTPStatus = http.StatusTooManyRequests
	// Always tell the client when to come back: without a Retry-After it has
	// nothing to pace its own retries with.
	p.setRetryAfterFromBan(w, modelID, nil, logCtx.Scope)
	WriteErrorRateLimit(w, logCtx.ErrorMsg)
}

// streamingProviderLabel names the provider for finalizeStreamingLog's usage
// extractor selection — the same labels the live streaming handlers pass.
func streamingProviderLabel(cred *config.CredentialConfig, convertedMessages bool) string {
	if convertedMessages {
		return "messages"
	}
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini:
		return "Vertex AI"
	case config.ProviderTypeAnthropic:
		return "Anthropic"
	case config.ProviderTypeCometAPI:
		return "Comet API"
	case config.ProviderTypeProMan:
		return "ProMan"
	case config.ProviderTypeBedrock:
		return "Bedrock"
	default:
		return "openai"
	}
}

// simulatedTransformer returns the provider-SSE → Chat-Completions-SSE
// transformer for the simulated path. It mirrors the per-provider streaming
// handlers: Anthropic-family providers sanitize input before conversion (their
// converters can fold a raw error message into delta.content, which the
// output-side sanitizer never sees), OpenAI-compatible providers are passed
// through unchanged, everything else goes through the provider converter.
// converted is true for a stream a converter rewrites: its [DONE] is then the
// converter's own, not the provider's (see forcedStreamComplete).
func (p *Proxy) simulatedTransformer(
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	conv *converter.ProviderConverter,
	publicModel string,
) (transform func(io.Reader, string, io.Writer) error, converted bool) {
	identity := func(r io.Reader, _ string, w io.Writer) error {
		_, err := io.Copy(w, r)
		return err
	}
	streamTo := func(r io.Reader, _ string, w io.Writer) error {
		return conv.StreamTo(r, w)
	}
	anthropicStreamTo := func(r io.Reader, _ string, w io.Writer) error {
		r = promanutils.NewSanitizingSSEReader(r, publicModel)
		return conv.StreamTo(r, w)
	}

	if prepared.convertedMessages && conv.IsPassthrough() {
		return identity, false
	}
	// convertedToResponses (responses_only): the client called /v1/chat/completions,
	// the outbound body was converted to Responses shape and the upstream answers
	// with Responses-SSE — the streaming mirror of what the non-stream path does
	// with responses.ResponseToChat. Transform it to Chat-SSE first, so
	// reassembleChatCompletion (which folds Chat-SSE) applies unchanged.
	if prepared.convertedToResponses {
		return func(r io.Reader, _ string, w io.Writer) error {
			return responses.TransformResponsesStreamToChat(r, publicModel, w)
		}, true
	}
	switch cred.EffectiveProviderType() {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini, config.ProviderTypeBedrock:
		return streamTo, true
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		return anthropicStreamTo, true
	default:
		return identity, false
	}
}
