package proxy

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	json "github.com/goccy/go-json"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/loopgate"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// loopGateForcedStream is a non-streamed chat completion the loop gate sends
// upstream as a stream (enforce mode with force_stream): the stream is read
// through the gate, restarted on a loop, and rebuilt into the one
// chat.completion the client asked for.
type loopGateForcedStream struct {
	settings config.LoopGateSettings
	modelID  string
	respawn  loopGateRespawn
}

// loopGateUpstreamBody returns the body to send upstream instead of body for
// an attempt the gate enforces on as a chat completion, and the plan of a
// forced stream (nil when the request is not one):
//
//   - a streamed request to vLLM asks for continuous_usage_stats, so a cut or
//     restarted attempt has the engine's exact usage; logCtx.loopGateStripUsage
//     tells the stream handler to drop the running usage from the chunks the
//     client gets (unless the client asked for it itself);
//   - a non-streamed request with force_stream goes upstream as a stream.
//
// Any other request, or a body that is not a JSON object, is sent unchanged.
func (p *Proxy) loopGateUpstreamBody(ctx context.Context, logCtx *RequestLogContext, cred *config.CredentialConfig, modelID string, streaming bool, body *reqbody.Body) (*reqbody.Body, *loopGateForcedStream) {
	logCtx.loopGateStripUsage = false
	settings := logCtx.loopGateSettings
	if logCtx.loopGateFormat != loopgate.FormatChat || settings.Mode != config.LoopGateEnforce {
		return body, nil
	}
	vllm := cred.Type == config.ProviderTypeVLLM
	if streaming {
		if !vllm {
			return body, nil
		}
		usageBody, clientAsked, err := loopGateRunningUsageBody(body)
		if err != nil {
			p.logger.DebugContext(ctx, "Loop gate: running usage not requested", "error", err)
			return body, nil
		}
		logCtx.loopGateStripUsage = !clientAsked
		return usageBody, nil
	}
	if !settings.ForceStreamEnabled() {
		return body, nil
	}
	// body carries the credential's default params (vLLM), which may set one
	// of the options themselves.
	var defaults map[string]any
	if vllm && p.modelManager != nil {
		defaults = p.modelManager.GetDefaultParamsForCredential(modelID, cred.Name)
	}
	if blocker := forcedStreamBlockerForAttempt(ctx, body, defaults); blocker != "" {
		// The provider refuses this option with stream:true: the request goes
		// as the client sent it and is only observed.
		p.logger.DebugContext(ctx, "Loop gate: request not streamed upstream", "option", blocker)
		return body, nil
	}
	streamBody, err := loopGateStreamBody(body, vllm)
	if err != nil {
		p.logger.DebugContext(ctx, "Loop gate: request not streamed upstream", "error", err)
		return body, nil
	}
	return streamBody, &loopGateForcedStream{settings: settings, modelID: modelID}
}

// loopGateStreamBody turns a non-streamed chat completion request into a
// streamed one with usage. stream and stream_options are replaced, never
// added twice (a duplicate key is a 400 for some routers in front of vLLM);
// a non-streamed request's stream_options is not the client's to keep.
// continuousUsage asks vLLM for the running usage on every chunk, so an
// attempt cut short still reports what the engine generated.
func loopGateStreamBody(body *reqbody.Body, continuousUsage bool) (*reqbody.Body, error) {
	if body.Top() == nil {
		return nil, errNotJSONObject
	}
	return editStreamRequest(body, streamRequestEdit{
		forceStream:     true,
		includeUsage:    true,
		continuousUsage: continuousUsage,
		replaceOptions:  true,
	}), nil
}

// loopGateRunningUsageBody adds continuous_usage_stats to a streamed vLLM chat
// completion request; clientAsked reports that the client had already asked
// for it (body is then returned unchanged).
func loopGateRunningUsageBody(body *reqbody.Body) (out *reqbody.Body, clientAsked bool, err error) {
	if body.Top() == nil {
		return nil, false, errNotJSONObject
	}
	options, _ := jsonscan.ScanTop(body.Raw("stream_options"))
	if raw, _ := options.Raw("continuous_usage_stats"); bytes.Equal(raw, rawJSONTrue) {
		return body, true, nil
	}
	return editStreamRequest(body, streamRequestEdit{includeUsage: true, continuousUsage: true}), false, nil
}

type loopGateAttempt struct {
	agg *chatStreamAggregator
	obs *loopGateObserver
	cut *loopGateCut
}

// errorBodyReader fails every read with err, so the regular response body
// read reports a transport error or an oversized body as it would for a
// non-streamed reply.
type errorBodyReader struct{ err error }

func (r errorBodyReader) Read([]byte) (int, error) { return 0, r.err }

// failedAggregatedResponse returns resp as a 200 whose body read fails with
// err, so the caller's body read takes its transport-error path.
func failedAggregatedResponse(resp *http.Response, err error) *http.Response {
	failed := aggregatedResponse(resp, http.StatusOK, nil)
	failed.Body = io.NopCloser(errorBodyReader{err: err})
	failed.ContentLength = -1
	return failed
}

// collectLoopGateStream reads the forced stream of resp through the loop gate
// and returns resp rebuilt as the non-streamed chat.completion (or the error
// the stream carried). A looping attempt is aborted and restarted while
// max_attempts and retry_deadline allow; when they run out, the best attempt
// is returned with its looped tail trimmed and finish_reason "length".
func (p *Proxy) collectLoopGateStream(ctx context.Context, logCtx *RequestLogContext, resp *http.Response, plan *loopGateForcedStream) *http.Response {
	if resp.StatusCode != http.StatusOK || !IsStreamingResponse(resp) {
		return resp
	}
	start := time.Now()
	var attempts []loopGateAttempt
	var last *loopGateObserver
	total := 0  // attempts sent upstream, failed ones included
	failed := 0 // tokens of a restart that failed midway
	body := resp.Body
	for n := 1; ; n++ {
		total = n
		o := p.newLoopGateObserverWith(ctx, logCtx, plan.modelID, plan.settings, loopgate.FormatChat)
		o.start = start
		o.restarts = n - 1
		if n == 1 {
			p.metrics.RecordLoopGateStream(o.credential, o.model, string(plan.settings.Mode))
		}
		agg := newChatStreamAggregator()
		o.agg = agg
		err := p.consumeLoopGateAttempt(agg, o, body)
		_ = body.Close()
		last = o
		if err == nil && agg.errStatus == 0 && !agg.sawChunk {
			// A 200 event stream that ended without a chunk (or was not SSE at
			// all) is a failed attempt, not an empty answer.
			err = fmt.Errorf("loop gate: upstream stream carried no chat completion chunk: %w", io.ErrUnexpectedEOF)
		}
		if err == nil && agg.errStatus == 0 && o.cut == nil && !agg.complete(false) {
			// The stream ended on its own (the gate did not cut it) before the
			// answer was complete: a failed attempt, not a short answer.
			err = errForcedStreamTruncated
		}

		if err != nil || agg.errStatus != 0 {
			o.finishAttempt("")
			if len(attempts) == 0 {
				if err != nil {
					return failedAggregatedResponse(resp, err)
				}
				return aggregatedResponse(resp, agg.errStatus, agg.errBody)
			}
			// A restart failed midway: answer with what the earlier attempts
			// got. Every earlier attempt was cut, so the request ends cut.
			p.logger.WarnContext(ctx, "Loop gate: restarted attempt failed, answering with an earlier one",
				"credential", o.credential, "model", o.model, "attempt", n,
				"error", err, "status", agg.errStatus, "request_id", o.requestID)
			attempts[len(attempts)-1].obs.reportCut(n)
			// The engine worked on the failed restart (prompt and what it
			// streamed) as on any other attempt that is not returned.
			failed = o.cutUsage().TotalTokens
			break
		}

		if o.cut != nil {
			// The usage of a cut attempt: the running usage at the cut, or the
			// estimate (the cut tail's usage chunk, which the aggregator does
			// not see).
			if usage, err := json.Marshal(o.cutUsage()); err == nil {
				agg.usage = usage
			}
		}
		attempts = append(attempts, loopGateAttempt{agg: agg, obs: o, cut: o.cut})
		if o.cut == nil {
			o.finishAttempt("")
			if n > 1 {
				o.reportRecovered(n, time.Since(start))
			}
			break
		}

		var next io.ReadCloser
		if o.restartAllowed(plan.respawn) {
			restart, penalty := o.nextRestart()
			var rerr error
			if next, rerr = plan.respawn(restart, penalty); rerr == nil {
				o.reportRestart(o.cut, restart+1, penalty, false)
				o.finishAttempt("loop_gate_restart")
				body = next
				continue
			}
			o.warnRestartFailed(rerr, "answering with the trimmed attempt")
		}
		o.finishAttempt("loop_gate_cut")
		o.reportCut(n)
		break
	}

	chosen := len(attempts) - 1
	if attempts[chosen].cut != nil {
		chosen = loopGateBestAttempt(attempts, plan.settings)
		a := attempts[chosen]
		marker := a.cut.marker(total)
		a.agg.loopGate = &marker
	}
	// The response's usage covers the returned attempt only (for a cut vLLM
	// attempt: the running usage at the cut): every other attempt counts
	// against the credential's TPM, prompt included, not the client's bill.
	other := failed
	for i, a := range attempts {
		if i != chosen {
			other += a.obs.cutUsage().TotalTokens
		}
	}
	last.consumeTokens(other)

	out, err := attempts[chosen].agg.completion()
	if err != nil {
		return failedAggregatedResponse(resp, err)
	}
	return aggregatedResponse(resp, http.StatusOK, out)
}

// consumeLoopGateAttempt reads one forced-stream attempt through o, which
// aggregates its chunks into agg, within request_timeout, as the regular
// non-streamed body read is bounded: a hung upstream fails the attempt with a
// read error (retried on another credential for the first attempt) instead
// of holding the request until the client leaves.
func (p *Proxy) consumeLoopGateAttempt(agg *chatStreamAggregator, o *loopGateObserver, body io.ReadCloser) error {
	deadline := startStreamReadDeadline(body, p.requestTimeout)
	return deadline.stop(drainLoopGateAttempt(agg, o.wrap(body), p.maxResponseBodySize))
}

// drainLoopGateAttempt reads r (drainStream) to the end, or to the error
// event agg kept. A read error is returned as is, and ErrResponseBodyTooLarge
// once more than limit bytes were read (limit <= 0 = no limit).
func drainLoopGateAttempt(agg *chatStreamAggregator, r io.Reader, limit int64) error {
	overflow, err := drainStream(r, limit, func([]byte) bool { return agg.errStatus == 0 })
	if overflow {
		return ErrResponseBodyTooLarge
	}
	return err
}

// loopGateBestAttempt trims the looped tail off every cut attempt (one round
// of the loop is kept) and returns the index of the one with the longest
// remaining answer, then the longest remaining reasoning. Its finish_reason
// becomes "length".
func loopGateBestAttempt(attempts []loopGateAttempt, s config.LoopGateSettings) int {
	best, bestContent, bestReasoning := len(attempts)-1, -1, -1
	for i, a := range attempts {
		c := a.agg.choice0()
		if c == nil || a.cut == nil {
			continue
		}
		content := loopgate.Trim(c.content.String(), s.NGram, s.MinRepeat)
		reasoning := loopgate.Trim(c.reasoning.String(), s.NGram, s.MinRepeat)
		c.content.Reset()
		c.content.WriteString(content)
		c.reasoning.Reset()
		c.reasoning.WriteString(reasoning)
		length := "length"
		c.finishReason = &length
		if len(content) > bestContent || (len(content) == bestContent && len(reasoning) > bestReasoning) {
			best, bestContent, bestReasoning = i, len(content), len(reasoning)
		}
	}
	return best
}

// observeLoopGateBody runs the detector over a non-streamed answer the gate
// did not stream (observe mode, force_stream off, or a Responses / Messages
// passthrough): it only logs and counts, the response is not changed.
func (p *Proxy) observeLoopGateBody(ctx context.Context, logCtx *RequestLogContext, modelID string, body []byte) {
	format, settings := logCtx.loopGateFormat, logCtx.loopGateSettings
	if format == loopgate.FormatNone {
		return
	}
	p.metrics.RecordLoopGateStream(logCtx.Credential.Name, metricModelID(modelID, logCtx), string(settings.Mode))
	// A word is at least one byte plus a separator (a Han / kana character:
	// three bytes), so a body shorter than that for arm_words words cannot
	// fire: most answers skip the parse.
	if len(body) < 2*settings.ArmWords-1 {
		return
	}
	content, reasoning, finish, ok := loopGateAnswerText(format, body)
	if !ok {
		return
	}
	o := p.newLoopGateObserverWith(ctx, logCtx, modelID, settings, format)
	o.record(o.detector.ObserveText(content, reasoning, finish, o.now()))
	o.reportAttempt(o.detector.FinishReason())
}

// loopGateAnswerText extracts the answer and reasoning text of a
// non-streamed response body: choice 0 of a chat completion, the message and
// reasoning items of a Responses API response, the text and thinking blocks
// of a Messages API message.
func loopGateAnswerText(format loopgate.Format, body []byte) (content, reasoning, finish string, ok bool) {
	var b strings.Builder
	var rb strings.Builder
	switch format {
	case loopgate.FormatChat:
		var completion struct {
			Choices []struct {
				Index   int `json:"index"`
				Message struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
				} `json:"message"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
		}
		if json.Unmarshal(body, &completion) != nil {
			return "", "", "", false
		}
		for _, c := range completion.Choices {
			if c.Index != 0 {
				continue
			}
			r := c.Message.ReasoningContent
			if r == "" {
				r = c.Message.Reasoning
			}
			return c.Message.Content, r, c.FinishReason, true
		}
		return "", "", "", false
	case loopgate.FormatResponses:
		var response struct {
			Status            string `json:"status"`
			IncompleteDetails *struct {
				Reason string `json:"reason"`
			} `json:"incomplete_details"`
			Output []struct {
				Type    string `json:"type"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
				Summary []struct {
					Text string `json:"text"`
				} `json:"summary"`
			} `json:"output"`
		}
		if json.Unmarshal(body, &response) != nil {
			return "", "", "", false
		}
		for _, item := range response.Output {
			switch item.Type {
			case "message":
				for _, part := range item.Content {
					b.WriteString(part.Text)
				}
			case "reasoning":
				for _, part := range item.Content {
					rb.WriteString(part.Text)
				}
				for _, part := range item.Summary {
					rb.WriteString(part.Text)
				}
			}
		}
		finish = response.Status
		if response.IncompleteDetails != nil && response.IncompleteDetails.Reason != "" {
			finish = response.IncompleteDetails.Reason
		}
		return b.String(), rb.String(), finish, true
	case loopgate.FormatMessages:
		var message struct {
			Content []struct {
				Type     string `json:"type"`
				Text     string `json:"text"`
				Thinking string `json:"thinking"`
			} `json:"content"`
			StopReason string `json:"stop_reason"`
		}
		if json.Unmarshal(body, &message) != nil {
			return "", "", "", false
		}
		for _, block := range message.Content {
			switch block.Type {
			case "text":
				b.WriteString(block.Text)
			case "thinking":
				rb.WriteString(block.Thinking)
			}
		}
		return b.String(), rb.String(), message.StopReason, true
	}
	return "", "", "", false
}
