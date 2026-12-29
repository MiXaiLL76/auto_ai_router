package proxy

import (
	"errors"
	"net/http"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/mixaill76/auto_ai_router/internal/toolloop"
)

// deepSeekSimulatedLoop runs the router-run tool loop over the simulated
// (force_stream_for_ttft) non-streaming path.
//
// That path is the one a non-streaming client actually takes when the router
// forces stream:true upstream: the provider's SSE is consumed and reassembled
// into the Chat JSON the client asked for. A tool call the model made in that
// stream is therefore only visible after the reassembly -- and the client
// cannot be shown it (it declared a web_search, not the router's function),
// so the router runs the tool and asks the model again.
//
// It returns the reassembled body of the final step, the summed usage of
// every step, and the tool counters.
func (p *Proxy) deepSeekSimulatedLoop(
	r *http.Request,
	w http.ResponseWriter,
	logCtx *RequestLogContext,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	requestBody *reqbody.Body,
	assembled []byte,
	start time.Time,
	attemptedCreds map[string]bool,
) ([]byte, *converter.TokenUsage, int, int, error) {
	if !deepSeekToolsEnabledFor(modelID, realModelID, cred) || deepSeekNativeMode(modelID, realModelID, cred, requestBody) {
		return assembled, nil, 0, 0, nil
	}
	runner := p.newDeepSeekToolRunner(cred)
	calls := toolloop.CallsFromResponse(assembled, runner)
	if len(calls) == 0 {
		return assembled, nil, 0, 0, nil
	}
	if runner.client == nil {
		// No key: the tool cannot be run, so the client's answer is the
		// tool call it already got.
		return assembled, nil, 0, 0, nil
	}

	cycle, err := toolloop.NewCycle(requestBody, runner)
	if err != nil {
		return assembled, nil, 0, 0, err
	}
	total := toolloop.UsageFromResponse(assembled)
	current := assembled

	for step := 1; step < p.deepSeekToolsMaxSteps; step++ {
		// The last step of the budget asks the model to answer with what it
		// has found, with the tools taken away: a tool call for the
		// router's own function must never reach the client, which never
		// declared it.
		last := step == p.deepSeekToolsMaxSteps-1
		var next *reqbody.Body
		var err error
		if last {
			next, err = cycle.FinalBody(r.Context(), current)
		} else {
			next, err = cycle.NextBody(r.Context(), current)
		}
		if errors.Is(err, toolloop.ErrNothingToRun) {
			// The step's calls are none of the router's own, so there is
			// nothing to run and nothing to add to the conversation: the
			// loop ends here and the client gets the answer as it is.
			//
			// Sending the request again would be sending the very same
			// request -- the provider would answer the same way, and the
			// client would be billed for both sends.
			break
		}
		if err != nil {
			return deepSeekSimulatedResult(current, total, runner, err)
		}
		body, usage, err := p.deepSeekSimulatedStep(r, w, logCtx, prepared, cred, modelID, realModelID, next, start, attemptedCreds)
		if err != nil {
			return deepSeekSimulatedResult(current, total, runner, err)
		}
		total.Add(usage)
		current = body
		if len(toolloop.CallsFromResponse(body, runner)) == 0 {
			break
		}
	}
	return deepSeekSimulatedResult(current, total, runner, nil)
}

// deepSeekSimulatedResult is the loop's outcome: the reassembled body, the
// summed usage, and the tool counters.
//
// The counters are read from the runner, not from the accumulated usage, so
// a step that fails leaves the loop early and the search that already ran
// and returned results is still billed -- "a successful tool counts even when
// the model that follows it fails".
func deepSeekSimulatedResult(body []byte, total *toolloop.Usage, runner *deepSeekToolRunner, err error) ([]byte, *converter.TokenUsage, int, int, error) {
	usage := deepSeekUsageOf(total, runner.Billable())
	return body, usage, usage.WebSearchRequests, usage.WebFetchRequests, err
}

// deepSeekSimulatedStep sends one upstream request of the simulated loop and
// returns the reassembled body and its usage.
//
// The request goes out the same way the first attempt did -- streamed, so
// that the provider's answer is reassembled the same way -- and the stream is
// read and reassembled here.
func (p *Proxy) deepSeekSimulatedStep(
	r *http.Request,
	w http.ResponseWriter,
	logCtx *RequestLogContext,
	prepared *orchestratedRequest,
	cred *config.CredentialConfig,
	modelID, realModelID string,
	body *reqbody.Body,
	start time.Time,
	attemptedCreds map[string]bool,
) ([]byte, *toolloop.Usage, error) {
	embedFanOutReplies := embedContentFanOutReplies{}
	outcome, done, isClientGone, shouldRetry, _, transportErr := p.sendToCredential(
		r, w, logCtx, cred, prepared, modelID, realModelID, body,
		true, false, false, 0, start, attemptedCreds, &embedFanOutReplies,
	)
	if done || isClientGone {
		return nil, nil, errDeepSeekToolCycleAborted
	}
	if shouldRetry {
		return nil, nil, transportErr
	}
	if outcome.resp == nil {
		return nil, nil, errDeepSeekToolCycleAborted
	}
	if outcome.resp.StatusCode < 200 || outcome.resp.StatusCode >= 300 {
		responseBody, err := readAndCloseResponseBody(outcome.resp)
		if err != nil {
			return nil, nil, err
		}
		return nil, nil, &upstreamStatusError{status: outcome.resp.StatusCode, body: responseBody}
	}

	// The provider answered with a stream: read it and reassemble it into
	// the Chat JSON, exactly as the simulated path does for the first
	// attempt.
	raw, err := readAndCloseResponseBody(outcome.resp)
	if err != nil {
		return nil, nil, err
	}
	assembled := reassembleChatCompletion(raw)
	if len(assembled) == 0 {
		return nil, nil, errDeepSeekToolCycleAborted
	}
	return assembled, toolloop.UsageFromResponse(assembled), nil
}
