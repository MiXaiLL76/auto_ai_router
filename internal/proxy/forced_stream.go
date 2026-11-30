package proxy

// What the router's two "send a non-streamed request upstream as a stream"
// mechanisms share: the server's force_stream_for_ttft (stream_simulated.go)
// and the loop gate's force_stream (loop_gate_collect.go).
//
//   - forcedStreamBlocker: the request options a provider refuses, or answers
//     differently, with stream:true. Such a request is sent as the client
//     sent it.
//   - forcedStreamRequestBody: the one rewrite of the request body.
//   - streamReadDeadline: request_timeout on the read of the forced stream,
//     as the body read of a non-streamed reply is bounded.
//   - drainForcedStream: the read loop (size limit, TTFT).
//   - reassembleForcedStream: the rebuild of the non-streamed body, which
//     refuses a stream that ended before its answer was complete.

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	json "github.com/goccy/go-json"

	"github.com/mixaill76/auto_ai_router/internal/sse"
)

// errForcedStreamTruncated is a forced stream that ended cleanly (EOF, no
// transport error) before the answer was complete: no "data: [DONE]" and a
// choice without a finish_reason. A proxy in front of the model, or the
// model server going away, closes a stream like that. The client asked for a
// non-streamed answer and must not get the cut one as a 200: the attempt
// failed, as a body read that ended early fails a non-streamed reply.
var errForcedStreamTruncated = fmt.Errorf("forced stream: upstream stream ended before the answer was complete (no [DONE], no finish_reason): %w", io.ErrUnexpectedEOF)

// errForcedStreamEmpty is a forced stream with nothing to rebuild an answer
// from.
var errForcedStreamEmpty = errors.New("forced stream: no reassemblable content in upstream stream")

var (
	forcedStreamBestOfKey     = []byte(`"best_of"`)
	forcedStreamBeamSearchKey = []byte(`"use_beam_search"`)
)

// forcedStreamBlocker names the option of a non-streamed chat completion or
// completion request that rules out sending it upstream as a stream, "" when
// there is none:
//
//   - best_of above 1: OpenAI's /v1/completions refuses it with stream:true,
//     vLLM refuses it or silently does not stream;
//   - use_beam_search (vLLM): refused with stream:true.
//
// The request worked non-streamed, so it stays non-streamed: it only misses
// the TTFT (force_stream_for_ttft) or is observed instead of gated (the loop
// gate's force_stream).
func forcedStreamBlocker(body []byte) string {
	// Neither key in the bytes: most requests skip the decode.
	if !forcedStreamHasKeys(body) {
		return ""
	}
	var req struct {
		BestOf        json.RawMessage `json:"best_of"`
		UseBeamSearch json.RawMessage `json:"use_beam_search"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		return ""
	}
	// A loosely typed client sends the value as a string ("3", "true"), which
	// the provider coerces: it counts as the number or the boolean it spells.
	if bestOf, err := strconv.ParseFloat(forcedStreamScalar(req.BestOf), 64); err == nil && bestOf > 1 {
		return "best_of"
	}
	if beam, err := strconv.ParseBool(forcedStreamScalar(req.UseBeamSearch)); err == nil && beam {
		return "use_beam_search"
	}
	return ""
}

// forcedStreamKeysContextKey carries, for one client request, whether its body
// holds either option key of forcedStreamBlocker at all.
type forcedStreamKeysContextKey struct{}

// forcedStreamHasKeys reports whether body holds either option key anywhere
// in its bytes: the scan forcedStreamBlocker starts with.
func forcedStreamHasKeys(body []byte) bool {
	return bytes.Contains(body, forcedStreamBestOfKey) || bytes.Contains(body, forcedStreamBeamSearchKey)
}

// withForcedStreamKeyScan scans the request's base body for the option keys
// once and keeps the answer on the request: every attempt of the request
// (first credential, retries, fallbacks) prepares its body from that base
// body, and the scan of a long chat history is the cost of the check.
func withForcedStreamKeyScan(r *http.Request, baseBody []byte) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), forcedStreamKeysContextKey{}, forcedStreamHasKeys(baseBody)))
}

// forcedStreamBlockerForAttempt is forcedStreamBlocker for the body one
// attempt sends, without the scan when the request's base body is known to
// hold neither key (withForcedStreamKeyScan). The router does not write these
// keys into a body itself, except from the credential's default params, which
// the caller passes when they were applied to body (added; nil otherwise): a
// default that sets one of the keys is checked on body as before. Without the
// request's scan the body is checked as before too.
func forcedStreamBlockerForAttempt(ctx context.Context, body []byte, added map[string]any) string {
	if has, known := ctx.Value(forcedStreamKeysContextKey{}).(bool); known && !has {
		_, bestOf := added["best_of"]
		_, beam := added["use_beam_search"]
		if !bestOf && !beam {
			return ""
		}
	}
	return forcedStreamBlocker(body)
}

// forcedStreamScalar returns the text of a JSON number, boolean or string
// value: the string's content for a string, raw as it is otherwise.
func forcedStreamScalar(raw json.RawMessage) string {
	var s string
	if len(raw) > 0 && raw[0] == '"' && json.Unmarshal(raw, &s) == nil {
		return strings.TrimSpace(s)
	}
	return string(bytes.TrimSpace(raw))
}

// forcedStreamOptions is how a non-streamed request is rewritten into a
// streamed one.
type forcedStreamOptions struct {
	// includeUsage asks for the usage chunk (stream_options.include_usage):
	// without it an OpenAI-wire stream carries no usage, and neither does the
	// rebuilt answer.
	includeUsage bool
	// continuousUsage asks vLLM for the running usage on every chunk.
	continuousUsage bool
	// replaceOptions drops the stream_options the client sent first.
	replaceOptions bool
}

// forcedStreamRequestBody returns body with "stream": true and the
// stream_options opts asks for. stream and stream_options are replaced, never
// added twice. ok is false, and body is returned as is, when body is not a
// JSON object.
func forcedStreamRequestBody(body []byte, opts forcedStreamOptions) (out []byte, ok bool) {
	return editStreamRequest(body, streamRequestEdit{
		forceStream:     true,
		includeUsage:    opts.includeUsage,
		continuousUsage: opts.continuousUsage,
		replaceOptions:  opts.replaceOptions,
	})
}

// streamReadDeadline bounds the read of an upstream body by request_timeout:
// when it passes, the body is closed, which ends the read. The client waits
// for the whole answer, so a hung upstream must fail the attempt (and let the
// next credential try) instead of holding the request until the client
// leaves. It is the one implementation of that bound: the forced streams end
// it with stop, the non-streamed body read and the stream-start peek
// (proxy.go) with disarm.
type streamReadDeadline struct {
	timer   *time.Timer
	timeout time.Duration
	fired   atomic.Bool
}

// startStreamReadDeadline arms the deadline on body; timeout <= 0 means none.
func startStreamReadDeadline(body io.Closer, timeout time.Duration) *streamReadDeadline {
	d := &streamReadDeadline{timeout: timeout}
	if timeout <= 0 || body == nil {
		return d
	}
	d.timer = time.AfterFunc(timeout, func() {
		d.fired.Store(true)
		_ = body.Close()
	})
	return d
}

// stop disarms the deadline and returns the read's error: readErr, or the
// deadline's own when it fired. A body closed mid-read may read as a clean
// EOF, so the flag, not the read error, tells a timed-out read.
func (d *streamReadDeadline) stop(readErr error) error {
	d.disarm()
	if d.fired.Load() {
		return fmt.Errorf("forced stream: upstream stream exceeded request_timeout %s: %w", d.timeout, context.DeadlineExceeded)
	}
	return readErr
}

// disarm ends the deadline and leaves the read's own error to the caller.
func (d *streamReadDeadline) disarm() {
	if d.timer != nil {
		d.timer.Stop()
	}
}

// closerFunc is a close function as an io.Closer.
type closerFunc func()

func (f closerFunc) Close() error {
	f()
	return nil
}

// drainStream is the one read loop of a forced stream: it reads r to its end
// and hands every chunk to onChunk (the chunk is only valid during the call),
// which stops the read by returning false. overflow is true when more than
// limit bytes were read (limit <= 0 = no limit): the chunk that crossed the
// limit is not handed over and the read stops. err is the read error, nil for
// a stream that ended (EOF) or that onChunk stopped.
func drainStream(r io.Reader, limit int64, onChunk func(chunk []byte) bool) (overflow bool, err error) {
	readBuf := make([]byte, 32*1024)
	var size int64
	for {
		n, readErr := r.Read(readBuf)
		if n > 0 {
			size += int64(n)
			if limit > 0 && size > limit {
				return true, nil
			}
			if onChunk != nil && !onChunk(readBuf[:n]) {
				return false, nil
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return false, nil
			}
			return false, readErr
		}
	}
}

// drainForcedStream reads r to its end (drainStream, within
// max_response_body_size) and hands every chunk to onChunk. It stamps the
// request's TTFT on the first real content delta, with the scanner the live
// streaming path uses.
func (p *Proxy) drainForcedStream(r io.Reader, logCtx *RequestLogContext, onChunk func(chunk []byte)) (overflow bool, err error) {
	var ttftScan ttftScanState
	ttftPending := logCtx != nil && logCtx.CompletionStartTime.IsZero()
	return drainStream(r, p.maxResponseBodySize, func(chunk []byte) bool {
		if onChunk != nil {
			onChunk(chunk)
		}
		if ttftPending && ttftScan.observe(chunk) {
			logCtx.markFirstToken()
			ttftPending = false
		}
		return true
	})
}

// forcedStreamComplete reports whether a forced stream carried the whole
// answer: a finish_reason for every choice, or its [DONE]. A stream that
// ended without either was cut short on its way (errForcedStreamTruncated).
//
// doneSynthesized says the [DONE] is not the provider's: a provider converter
// (Vertex / Gemini, Anthropic, Bedrock, Responses to chat) writes it itself
// when the provider's stream ends, a cut one included, so there only the
// finish_reason, which the converter takes from the provider's terminal
// event, proves the answer is whole.
func forcedStreamComplete[C any](choices map[int]*C, finished func(*C) bool, sawDone, doneSynthesized bool) bool {
	if sawDone && !doneSynthesized {
		return true
	}
	for _, c := range choices {
		if !finished(c) {
			return false
		}
	}
	return len(choices) > 0
}

// reassembleForcedStream rebuilds the non-streamed body of a forced stream:
// a chat.completion from chat.completion.chunk events, or, for the legacy
// /v1/completions (completions), a text_completion. It returns
// errForcedStreamEmpty when there is nothing to rebuild (or the stream
// carried an error event), and errForcedStreamTruncated when the stream
// ended before the answer was complete. doneSynthesized: the stream went
// through a provider converter, whose [DONE] proves nothing (see
// forcedStreamComplete).
func reassembleForcedStream(stream []byte, completions, doneSynthesized bool) ([]byte, error) {
	if completions {
		agg := newCompletionsStreamAggregator()
		agg.consume(stream)
		if len(agg.choices) == 0 {
			return nil, errForcedStreamEmpty
		}
		if !agg.complete(doneSynthesized) {
			return nil, errForcedStreamTruncated
		}
		if agg.id == "" {
			agg.id = "cmpl-simulated"
		}
		return agg.completion()
	}
	agg := newChatStreamAggregator()
	if err := agg.consume(bytes.NewReader(stream), 0); err != nil || agg.errStatus != 0 || len(agg.choices) == 0 {
		return nil, errForcedStreamEmpty
	}
	if !agg.complete(doneSynthesized) {
		return nil, errForcedStreamTruncated
	}
	if agg.id == "" {
		agg.id = "chatcmpl-simulated"
	}
	return agg.completion()
}

// reassembleChatCompletion folds an OpenAI Chat-Completions SSE body, as an
// OpenAI-wire provider sent it, into a single Chat-Completions non-stream
// JSON body. Returns nil when nothing reassemblable was found, the stream
// carried an error event, or it ended before the answer was complete.
func reassembleChatCompletion(stream []byte) []byte {
	b, err := reassembleForcedStream(stream, false, false)
	if err != nil {
		return nil
	}
	return b
}

// reassembleCompletions is reassembleChatCompletion for a legacy OpenAI
// Completions SSE body (choices[].text, object "text_completion").
func reassembleCompletions(stream []byte) []byte {
	b, err := reassembleForcedStream(stream, true, false)
	if err != nil {
		return nil
	}
	return b
}

// completionsStreamAggregator rebuilds the text_completion a non-streamed
// /v1/completions request would have received from the events of a stream
// sent upstream instead. The legacy shape has no message, delta or
// tool_calls: per choice the text is concatenated, the logprobs arrays
// (tokens, token_logprobs, top_logprobs, text_offset) are appended, and
// finish_reason and vLLM's stop_reason come from the chunk that carried them.
// usage comes from the last chunk carrying it.
type completionsStreamAggregator struct {
	id                string
	model             string
	created           int64
	systemFingerprint string
	usage             json.RawMessage
	choices           map[int]*aggCompletionsChoice
	sawDone           bool
}

type aggCompletionsChoice struct {
	index        int
	text         strings.Builder
	finishReason *string
	stopReason   json.RawMessage
	logprobs     aggCompletionsLogprobs
	logprobsSeen bool
}

// aggCompletionsLogprobs is the logprobs object of a legacy completion
// choice. Its elements are kept as the provider sent them.
type aggCompletionsLogprobs struct {
	Tokens        []json.RawMessage `json:"tokens"`
	TokenLogprobs []json.RawMessage `json:"token_logprobs"`
	TopLogprobs   []json.RawMessage `json:"top_logprobs"`
	TextOffset    []json.RawMessage `json:"text_offset"`
}

func newCompletionsStreamAggregator() *completionsStreamAggregator {
	return &completionsStreamAggregator{choices: make(map[int]*aggCompletionsChoice)}
}

// consume aggregates every event of the buffered stream.
func (a *completionsStreamAggregator) consume(stream []byte) {
	for len(stream) > 0 {
		var line []byte
		if i := bytes.IndexByte(stream, '\n'); i >= 0 {
			line, stream = stream[:i], stream[i+1:]
		} else {
			line, stream = stream, nil
		}
		if payload, done := sse.LineData(line); done {
			a.sawDone = true
		} else if payload != nil {
			a.add(payload)
		}
	}
}

func (a *completionsStreamAggregator) add(payload []byte) {
	var chunk struct {
		ID                string `json:"id"`
		Model             string `json:"model"`
		Created           int64  `json:"created"`
		SystemFingerprint string `json:"system_fingerprint"`
		Choices           []struct {
			Index        int                     `json:"index"`
			Text         string                  `json:"text"`
			FinishReason *string                 `json:"finish_reason"`
			StopReason   json.RawMessage         `json:"stop_reason"`
			Logprobs     *aggCompletionsLogprobs `json:"logprobs"`
		} `json:"choices"`
		Usage json.RawMessage `json:"usage"`
	}
	if err := json.Unmarshal(payload, &chunk); err != nil {
		return
	}
	if chunk.ID != "" {
		a.id = chunk.ID
	}
	if chunk.Model != "" {
		a.model = chunk.Model
	}
	if chunk.Created != 0 {
		a.created = chunk.Created
	}
	if chunk.SystemFingerprint != "" {
		a.systemFingerprint = chunk.SystemFingerprint
	}
	if !isJSONNull(chunk.Usage) {
		a.usage = append(json.RawMessage(nil), chunk.Usage...)
	}
	for i := range chunk.Choices {
		in := &chunk.Choices[i]
		c := a.choices[in.Index]
		if c == nil {
			c = &aggCompletionsChoice{index: in.Index}
			a.choices[in.Index] = c
		}
		c.text.WriteString(in.Text)
		if in.FinishReason != nil && *in.FinishReason != "" {
			fr := *in.FinishReason
			c.finishReason = &fr
		}
		if !isJSONNull(in.StopReason) {
			c.stopReason = append(json.RawMessage(nil), in.StopReason...)
		}
		if in.Logprobs != nil {
			c.logprobsSeen = true
			c.logprobs.Tokens = append(c.logprobs.Tokens, in.Logprobs.Tokens...)
			c.logprobs.TokenLogprobs = append(c.logprobs.TokenLogprobs, in.Logprobs.TokenLogprobs...)
			c.logprobs.TopLogprobs = append(c.logprobs.TopLogprobs, in.Logprobs.TopLogprobs...)
			c.logprobs.TextOffset = append(c.logprobs.TextOffset, in.Logprobs.TextOffset...)
		}
	}
}

// complete reports whether the stream carried the whole answer (see
// forcedStreamComplete).
func (a *completionsStreamAggregator) complete(doneSynthesized bool) bool {
	return forcedStreamComplete(a.choices, func(c *aggCompletionsChoice) bool { return c.finishReason != nil }, a.sawDone, doneSynthesized)
}

// completion returns the rebuilt text_completion body.
func (a *completionsStreamAggregator) completion() ([]byte, error) {
	type choiceOut struct {
		Index        int                     `json:"index"`
		Text         string                  `json:"text"`
		Logprobs     *aggCompletionsLogprobs `json:"logprobs"`
		FinishReason *string                 `json:"finish_reason,omitempty"`
		StopReason   json.RawMessage         `json:"stop_reason,omitempty"`
	}
	out := struct {
		ID                string          `json:"id"`
		Object            string          `json:"object"`
		Created           int64           `json:"created"`
		Model             string          `json:"model"`
		SystemFingerprint string          `json:"system_fingerprint,omitempty"`
		Choices           []choiceOut     `json:"choices"`
		Usage             json.RawMessage `json:"usage,omitempty"`
	}{
		ID:                a.id,
		Object:            "text_completion",
		Created:           a.created,
		Model:             a.model,
		SystemFingerprint: a.systemFingerprint,
		Usage:             a.usage,
	}
	indexes := make([]int, 0, len(a.choices))
	for i := range a.choices {
		indexes = append(indexes, i)
	}
	slices.Sort(indexes)
	out.Choices = make([]choiceOut, 0, len(indexes))
	for _, i := range indexes {
		c := a.choices[i]
		choice := choiceOut{Index: c.index, Text: c.text.String(), FinishReason: c.finishReason, StopReason: c.stopReason}
		if c.logprobsSeen {
			choice.Logprobs = &c.logprobs
		}
		out.Choices = append(out.Choices, choice)
	}
	return json.Marshal(out)
}
