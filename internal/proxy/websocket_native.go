package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	promanutils "github.com/mixaill76/auto_ai_router/internal/converter/proman/utils"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
	"github.com/mixaill76/auto_ai_router/internal/stopinfo"
)

const nativeWSMaxResponses = 128
const nativeWSWriteTimeout = 10 * time.Second

type nativeWSRoutingKey struct{}
type nativeWSRouting struct {
	credential    string
	historyTokens int
}

func nativeWSRoutingFromContext(ctx context.Context) *nativeWSRouting {
	routing, _ := ctx.Value(nativeWSRoutingKey{}).(*nativeWSRouting)
	return routing
}

type nativeWSMessage struct {
	body []byte
	err  error
}

// drainOnAbort resolves drain_upstream_on_abort for the turn currently in
// flight: a WebSocket session serves one credential and one model per turn, so
// the per-model/per-credential override applies exactly as on the HTTP paths.
func (s *nativeWSSession) drainOnAbort() bool {
	turn := s.active
	if turn == nil {
		turn = s.pending
	}
	if turn == nil || turn.log == nil {
		return false
	}
	return s.proxy.effectiveDrainUpstreamOnAbort(turn.log.Credential, turn.log.ModelID)
}

// drainTimeout resolves the drain budget for the turn currently in flight, by
// the same model -> credential -> server chain as drainOnAbort.
//
// Known limitation: it consults only the active and pending turns. A retiring
// turn (s.retiring) can be on a different model or credential, but it is
// already finished from the client's point of view and never starts a new
// drain, so the session-level timer it shares uses this turn's budget.
func (s *nativeWSSession) drainTimeout() time.Duration {
	turn := s.active
	if turn == nil {
		turn = s.pending
	}
	if turn == nil || turn.log == nil {
		return s.proxy.effectiveDrainTimeout(nil, "")
	}
	return s.proxy.effectiveDrainTimeout(turn.log.Credential, turn.log.ModelID)
}

type nativeWSTurn struct {
	log            *RequestLogContext
	id             string
	body           []byte
	moderationNode *nativeWSModerationNode
	accumulator    *completionTokenAccumulator
	finishKey      func(status int)
	steerReply     []byte
}

type nativeWSModerationNode struct {
	previous *nativeWSModerationNode
	input    []json.RawMessage
	// bytes is the marshaled size of input, so the cumulative size of a chain
	// is O(1) to read instead of re-marshaling the whole history every turn.
	bytes int
}

// nativeWSModerationHistoryLimit bounds the input history resent to moderation.
// Every turn of a WebSocket session used to concatenate and marshal the whole
// conversation, which grows quadratically over up to 128 responses and could
// push a Decisions call past its own size limit or timeout -- after which the
// check fails open and the turn goes unscreened. Past the limit the older turns
// are dropped: their verdicts were already taken, and the current turn is what
// a new check is about.
const nativeWSModerationHistoryLimit = 1 << 20

type nativeWSSession struct {
	proxy                *Proxy
	client, upstream     *websocket.Conn
	request              *http.Request
	credential           *config.CredentialConfig
	model                string
	targetURL            string
	actualCredential     string
	denylist             []string
	realModel            string
	active, pending      *nativeWSTurn
	retiring             map[string]*nativeWSTurn
	waitingForTools      bool
	clientAborted        bool
	template             map[string]json.RawMessage
	completed            map[string]int
	turns                int
	moderationByResponse map[string]*nativeWSModerationNode
}

func readNativeWS(ctx context.Context, conn *websocket.Conn, messages chan<- nativeWSMessage) {
	for {
		kind, body, err := conn.ReadMessage()
		if err == nil && kind != websocket.TextMessage {
			err = errors.New("expected a text frame")
		}
		select {
		case messages <- nativeWSMessage{body, err}:
		case <-ctx.Done():
			return
		}
		if err != nil {
			return
		}
	}
}

func writeNativeWS(conn *websocket.Conn, body []byte) error {
	if err := conn.SetWriteDeadline(time.Now().Add(nativeWSWriteTimeout)); err != nil {
		return err
	}
	return conn.WriteMessage(websocket.TextMessage, body)
}

func (p *Proxy) handleNativeResponsesWebSocket(client *websocket.Conn, r *http.Request, first []byte) {
	ctx, cancel := context.WithTimeout(r.Context(), time.Hour)
	defer cancel()
	s := &nativeWSSession{proxy: p, client: client, request: r.WithContext(ctx), completed: make(map[string]int)}
	defer s.close()
	if !s.clientEvent(first) {
		return
	}
	if s.upstream == nil {
		return
	}
	clientMessages := make(chan nativeWSMessage, 1)
	upstreamMessages := make(chan nativeWSMessage, 1)
	go readNativeWS(ctx, client, clientMessages)
	go readNativeWS(ctx, s.upstream, upstreamMessages)
	var drainTimer *time.Timer
	var drainDone <-chan time.Time
	defer func() {
		if drainTimer != nil {
			drainTimer.Stop()
		}
	}()
	startDrain := func() {
		s.clientAborted = true
		clientMessages = nil
		if drainTimer == nil {
			drainTimer = time.NewTimer(s.drainTimeout())
			drainDone = drainTimer.C
		}
	}
	for {
		select {
		case <-ctx.Done():
			return
		case <-drainDone:
			return
		case msg := <-clientMessages:
			if msg.err != nil {
				s.clientAborted = true
				if s.drainOnAbort() && (s.active != nil || s.pending != nil || len(s.retiring) != 0) {
					startDrain()
					continue
				}
				return
			}
			if !s.clientEvent(msg.body) {
				return
			}
		case msg := <-upstreamMessages:
			if msg.err != nil {
				s.sendError("upstream_disconnected", "Upstream connection closed; reconnect with full input history")
				return
			}
			if !s.upstreamEvent(msg.body) {
				return
			}
			if s.clientAborted {
				if !s.drainOnAbort() || (s.active == nil && s.pending == nil && len(s.retiring) == 0) {
					return
				}
				startDrain()
			}
		}
	}
}

func (s *nativeWSSession) sendError(code, message string) {
	_ = s.client.SetWriteDeadline(time.Now().Add(nativeWSWriteTimeout))
	sendWSError(s.client, code, message)
}

func (s *nativeWSSession) sendHTTPError(recorder *captureResponseWriter) {
	_ = s.client.SetWriteDeadline(time.Now().Add(nativeWSWriteTimeout))
	sendWSHTTPError(s.client, recorder.body.Bytes(), recorder.statusCode)
}

func (s *nativeWSSession) close() {
	if s.upstream != nil {
		_ = s.upstream.Close()
	}
	_ = s.client.Close()
	outcome := "stream_error"
	if s.clientAborted {
		outcome = "client_aborted"
	}
	if s.active != nil {
		s.finish(s.active, nil, nil, outcome)
		s.active = nil
	}
	for id, turn := range s.retiring {
		s.finish(turn, nil, nil, outcome)
		delete(s.retiring, id)
	}
	status := http.StatusBadGateway
	if s.clientAborted {
		status = StatusClientClosedRequest
	}
	s.releasePending(status)
}

// releasePending drops a queued steer that never became its own response and
// counts it for per-key metrics with status (it was sent upstream, so it is a
// client request like any other).
func (s *nativeWSSession) releasePending(status int) {
	if s.pending != nil {
		var event []byte
		if status == http.StatusOK || status == http.StatusConflict {
			event = s.pending.steerReply
		}
		s.publishModerationTurn(s.pending.log, status, event)
		s.proxy.reconcileBudgetAndRateLimits(s.pending.log, 0)
		s.pending.finishKey(status)
		s.pending = nil
	}
	s.waitingForTools = false
}

func (s *nativeWSSession) clientEvent(body []byte) bool {
	var event map[string]json.RawMessage
	if json.Unmarshal(body, &event) != nil || event == nil {
		s.sendError("invalid_request", "Invalid JSON object")
		return true
	}
	var eventType string
	_ = json.Unmarshal(event["type"], &eventType)
	switch eventType {
	case "response.create":
		return s.create(event)
	case "response.steer":
		return s.steer(event)
	default:
		s.sendError("invalid_request", "Unsupported WebSocket event")
		return true
	}
}

func (s *nativeWSSession) create(event map[string]json.RawMessage) bool {
	if s.active != nil || (s.pending != nil && !s.waitingForTools) {
		s.sendError("response_in_progress", "Wait for the current response or send response.steer")
		return true
	}
	var model, previous string
	_ = json.Unmarshal(event["model"], &model)
	_ = json.Unmarshal(event["previous_response_id"], &previous)
	if model == "" && s.model != "" {
		model = s.model
		event["model"], _ = json.Marshal(model)
	}
	if s.model != "" && model != s.model {
		s.sendError("invalid_request", "Reconnect to change models")
		return true
	}
	if previous != "" && !s.hasCompleted(previous) {
		s.sendError("previous_response_not_found", "Send full input history on a new connection")
		return true
	}
	historyTokens := s.completed[previous]
	resuming := s.pending != nil
	if resuming {
		if previous != s.pending.id {
			s.sendError("invalid_request", "Return tool results for the steered response")
			return true
		}
		historyTokens = max(historyTokens, s.pending.log.promptTokensEstimate())
		s.proxy.reconcileBudgetAndRateLimits(s.pending.log, 0)
	}
	history := s.moderationByResponse[previous]
	if resuming {
		history = s.pending.moderationNode
	}
	turn, wire, ok := s.prepare(event, historyTokens, history)
	if !ok {
		return s.upstream != nil
	}
	if resuming {
		// The steer was accepted upstream and is continued by this turn.
		s.releasePending(http.StatusOK)
	}
	if s.upstream == nil {
		if err := s.connect(turn.log); err != nil {
			turn.log.ErrorMsg = "Upstream WebSocket handshake failed"
			turn.log.promptTokensEstimateFn = nil
			s.finish(turn, nil, nil, "stream_error")
			s.sendError("upstream_websocket_unavailable", "Upstream WebSocket handshake failed")
			return false
		}
	}
	s.model = model
	s.realModel = turn.log.RealModelID
	s.template = event
	s.active = turn
	wire["type"] = json.RawMessage(`"response.create"`)
	encoded, err := json.Marshal(wire)
	if err != nil {
		return false
	}
	s.proxy.stampFirstUpstreamSend(turn.log)
	if err := writeNativeWS(s.upstream, encoded); err != nil {
		return false
	}
	return true
}

func (s *nativeWSSession) steer(event map[string]json.RawMessage) bool {
	if s.active == nil || s.active.id == "" || s.pending != nil {
		s.sendError("invalid_request", "Steering requires an active response and no queued steer")
		return true
	}
	var previous string
	_ = json.Unmarshal(event["previous_response_id"], &previous)
	if previous != s.active.id {
		s.sendError("invalid_request", "previous_response_id must identify the active response")
		return true
	}
	for key := range event {
		if key != "type" && key != "previous_response_id" && key != "input" {
			s.sendError("invalid_request", "Steering accepts only type, previous_response_id, and input")
			return true
		}
	}
	if len(event["input"]) == 0 {
		s.sendError("invalid_request", "Steering input is required")
		return true
	}
	request := make(map[string]json.RawMessage, len(s.template))
	for key, value := range s.template {
		request[key] = value
	}
	request["input"] = event["input"]
	delete(request, "previous_response_id")
	historyTokens := s.active.log.promptTokensEstimate() + s.proxy.estimateCompletionTokens(s.active.body)
	pending, _, ok := s.prepare(request, historyTokens, s.active.moderationNode)
	if !ok {
		return true
	}
	pending.id = previous
	s.pending = pending
	wire, err := json.Marshal(event)
	if err != nil {
		return false
	}
	s.proxy.stampFirstUpstreamSend(pending.log)
	if err := writeNativeWS(s.upstream, wire); err != nil {
		return false
	}
	return true
}

func (s *nativeWSSession) prepare(event map[string]json.RawMessage, historyTokens int, history *nativeWSModerationNode) (*nativeWSTurn, map[string]json.RawMessage, bool) {
	if s.turns >= nativeWSMaxResponses {
		s.sendError("websocket_limit", "Reconnect after 128 responses")
		return nil, nil, false
	}
	requestBody := make(map[string]json.RawMessage, len(event))
	for key, value := range event {
		requestBody[key] = value
	}
	delete(requestBody, "type")
	requestBody["stream"] = json.RawMessage(`true`)
	body, err := json.Marshal(requestBody)
	if err != nil {
		return nil, nil, false
	}
	routing := &nativeWSRouting{historyTokens: historyTokens}
	if s.credential != nil {
		routing.credential = s.credential.Name
	}
	ctx, finishKey := s.proxy.withKeyTurn(context.WithValue(s.request.Context(), nativeWSRoutingKey{}, routing))
	// The moderation history exists only for a connection that moderates.
	// Building it for every session made each turn re-serialize a growing
	// conversation even with moderation off.
	var moderationNode *nativeWSModerationNode
	if s.proxy.moderation != nil {
		moderationNode = &nativeWSModerationNode{
			previous: history,
			input:    appendModerationInput(nil, event["input"]),
		}
		moderationNode.bytes = moderationInputBytes(moderationNode.input)
		// The current turn is screened whole. Trimming it would drop entries
		// that are still forwarded upstream, so a client could put a
		// policy-violating message before a large benign one in the same turn
		// and have only the benign one screened.
		//
		// A turn too large to screen is NOT refused here: whether that matters
		// depends on the organization's settings and on the mode, and neither is
		// known until the request reaches the moderation hook. The size is
		// handed along and decided there (see rejectModeratedRequest), so a
		// moderator configured for one organization cannot narrow anybody
		// else's WebSocket turns.
		oversized := moderationNode.bytes > nativeWSModerationHistoryLimit
		if oversized {
			ctx = context.WithValue(ctx, moderationInputKey{}, moderationInput{oversized: true, size: moderationNode.bytes})
			moderationNode = nil
		} else if history != nil || moderationNode.bytes > 0 {
			moderationBody, err := json.Marshal(struct {
				Input []json.RawMessage `json:"input"`
			}{Input: moderationInputHistory(moderationNode)})
			if err != nil {
				return nil, nil, false
			}
			ctx = context.WithValue(ctx, moderationInputKey{}, moderationInput{body: moderationBody})
		}
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "/v1/responses", bytes.NewReader(body))
	if err != nil {
		return nil, nil, false
	}
	req.Header = s.request.Header.Clone()
	for _, value := range req.Header.Values("Connection") {
		for _, key := range strings.Split(value, ",") {
			req.Header.Del(strings.TrimSpace(key))
		}
	}
	for key := range req.Header {
		if strings.HasPrefix(strings.ToLower(key), "sec-websocket-") {
			req.Header.Del(key)
		}
	}
	for _, key := range []string{"Connection", "Upgrade", "Keep-Alive", "Proxy-Connection", "Transfer-Encoding", "TE", "Trailer"} {
		req.Header.Del(key)
	}
	req.Header.Set("Content-Type", "application/json")
	req.RemoteAddr = s.request.RemoteAddr
	marker := req.Header.Get(HeaderAIRProxyClient) == "1" || req.Header.Get(HeaderLegacyAIRProxyClient) == "1"
	req.Header.Del(HeaderAIRProxyClient)
	req.Header.Del(HeaderLegacyAIRProxyClient)
	req = captureCredentialDenylist(req, marker)
	logCtx := &RequestLogContext{RequestID: requestid.New(), EventID: requestid.New(), StartTime: time.Now(), Request: req, Status: "unknown", IsResponsesAPI: true, stopSink: stopinfo.New()}
	recorder := newCaptureResponseWriter()
	prepared, ok := s.proxy.orchestrateRequest(recorder, req, logCtx)
	if prepared != nil && prepared.imageSlot != nil {
		// The native WebSocket path does not go through proxyRequest, which is
		// what normally owns (and defers the release of) the request's image
		// slot. Release it here rather than leaking a slot for the lifetime of
		// the connection.
		prepared.imageSlot.release()
	}
	if ok {
		logCtx.Request = prepared.request
		logCtx.RealModelID = prepared.realModelID
		if !prepared.passthroughResponses || (prepared.cred.Type != config.ProviderTypeOpenAI && !prepared.cred.IsProxyLike()) {
			WriteErrorBadRequest(recorder, "Native WebSocket requires an OpenAI-compatible Responses provider")
			ok = false
		} else if s.credential != nil && (prepared.cred.Name != s.credential.Name || prepared.cred.APIKey != s.credential.APIKey || prepared.cred.BaseURL != s.credential.BaseURL || prepared.cred.Type != s.credential.Type || prepared.realModelID != s.realModel || !slices.Equal(effectiveCredentialDenylist(prepared.request.Context()), s.denylist)) {
			WriteErrorBadRequest(recorder, "Routing policy changed; reconnect")
			ok = false
		} else {
			ok = s.proxy.enforceBudgetAndRateLimits(recorder, prepared.request, logCtx, prepared.modelID, prepared.realModelID, prepared.body)
		}
	}
	if !ok {
		s.proxy.reconcileBudgetAndRateLimits(logCtx, 0)
		finishKey(recorder.statusCode)
		s.sendHTTPError(recorder)
		s.proxy.finishModerationResponse(logCtx, recorder.statusCode, recorder.body.Bytes(), false)
		return nil, nil, false
	}
	wireBody := prepared.body
	if prepared.cred.IsProxyLike() {
		wireBody = prepared.proxyBody
	}
	wire, ok := s.prepareWireBody(logCtx, wireBody)
	if !ok {
		s.proxy.finishModerationResponse(logCtx, http.StatusInternalServerError, nil, true)
		return nil, nil, false
	}
	logCtx.TargetURL = s.targetURL
	logCtx.WebSearchRequested, logCtx.WebSearchContextSize = extractWebSearchRequestUsage(prepared.body, "application/json")
	s.proxy.setPromptTokensEstimate(logCtx, prepared.body, prepared.realModelID)
	logCtx.ActualCredentialName = s.actualCredential
	return &nativeWSTurn{log: logCtx, body: prepared.body, moderationNode: moderationNode, accumulator: s.proxy.newCompletionTokenAccumulator(prepared.realModelID, logCtx), finishKey: finishKey}, wire, true
}

// moderationInputHistory walks the chain newest-first and stops once the
// cumulative size reaches the limit: the newest turns stay, the oldest fall off.
//
// Only whole earlier turns are dropped -- the current turn (node) is kept in
// full, since every entry of it goes upstream and screening must see them all.
// The caller refuses a current turn that cannot fit by itself.
func moderationInputHistory(node *nativeWSModerationNode) []json.RawMessage {
	var newestFirst [][]json.RawMessage
	total := 0
	for current := node; current != nil; current = current.previous {
		// The current turn is never trimmed: include it whole even when it is
		// the one that reaches the limit.
		if len(newestFirst) > 0 && total+current.bytes > nativeWSModerationHistoryLimit {
			break
		}
		newestFirst = append(newestFirst, current.input)
		total += current.bytes
		if total >= nativeWSModerationHistoryLimit {
			break
		}
	}
	var input []json.RawMessage
	for index := len(newestFirst) - 1; index >= 0; index-- {
		input = append(input, newestFirst[index]...)
	}
	return input
}

// moderationInputBytes is the marshaled size of input, the measure the Decisions
// request is bounded by.
func moderationInputBytes(input []json.RawMessage) int {
	total := 0
	for _, item := range input {
		total += len(item) + 1
	}
	return total
}

func appendModerationInput(history []json.RawMessage, raw json.RawMessage) []json.RawMessage {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		message, _ := json.Marshal(struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}{Role: "user", Content: text})
		return append(history, message)
	}
	var items []json.RawMessage
	if json.Unmarshal(raw, &items) == nil {
		for _, item := range items {
			history = appendModerationInput(history, item)
		}
		return history
	}
	if len(raw) > 0 {
		history = append(history, bytes.Clone(raw))
	}
	return history
}

func nativeWebSocketURL(baseURL string) (string, error) {
	target, err := url.Parse(baseURL)
	if err != nil {
		return "", err
	}
	switch target.Scheme {
	case "https":
		target.Scheme = "wss"
	case "http":
		target.Scheme = "ws"
	default:
		return "", errors.New("expected http or https upstream URL")
	}
	if target.Host == "" || target.User != nil {
		return "", errors.New("invalid upstream URL")
	}
	basePath := strings.TrimRight(target.Path, "/")
	if extractVersionSuffix(basePath) != "" {
		target.Path = basePath + "/responses"
	} else {
		target.Path = basePath + "/v1/responses"
	}
	return target.String(), nil
}

func (s *nativeWSSession) connect(logCtx *RequestLogContext) error {
	cred := logCtx.Credential
	target, err := nativeWebSocketURL(cred.BaseURL)
	if err != nil {
		return err
	}
	headers := make(http.Header)
	// Handshake headers are rebuilt: client authentication and WebSocket keys never reach the provider.
	for _, key := range []string{"OpenAI-Beta", "OpenAI-Organization", "OpenAI-Project"} {
		if value := s.request.Header.Get(key); value != "" {
			headers.Set(key, value)
		}
	}
	headers.Set("Authorization", "Bearer "+cred.APIKey)
	if cred.IsProxyLike() {
		headers.Set(HeaderAIRProxyClient, "1")
		headers.Set(HeaderLegacyAIRProxyClient, "1")
		setForwardedSessionHeader(headers, cred, logCtx)
		if carriesCredentialDenylist(cred) {
			if err := setCredentialDenylistHeader(headers, effectiveCredentialDenylist(logCtx.Request.Context())); err != nil {
				return err
			}
		}
	}
	httputil.ApplyCredentialRequestHeaders(headers, cred)
	dialer := websocket.Dialer{HandshakeTimeout: 30 * time.Second, Proxy: http.ProxyFromEnvironment}
	conn, response, err := dialer.DialContext(s.request.Context(), target, headers)
	if response != nil && response.Body != nil {
		_ = response.Body.Close()
	}
	if err != nil {
		if observation := logCtx.moderationObservation; observation != nil {
			if response != nil {
				observation.ProviderHTTPStatus = response.StatusCode
			} else if isTimeoutError(err) {
				observation.ProviderOutcome = "timeout"
			} else {
				observation.ProviderOutcome = "error"
			}
		}
		return err
	}
	conn.SetReadLimit(s.proxy.websocketReadLimit())
	s.upstream = conn
	snapshot := *cred
	s.credential = &snapshot
	s.denylist = slices.Clone(effectiveCredentialDenylist(logCtx.Request.Context()))
	if cred.IsProxyLike() && response != nil {
		s.actualCredential = response.Header.Get("X-Credential-Name")
		logCtx.ActualCredentialName = s.actualCredential
	}
	s.targetURL = target
	return nil
}

func (s *nativeWSSession) upstreamEvent(body []byte) bool {
	var event struct {
		Type       string `json:"type"`
		ResponseID string `json:"response_id"`
		Response   struct {
			ID     string          `json:"id"`
			Model  string          `json:"model"`
			Output json.RawMessage `json:"output"`
		} `json:"response"`
	}
	if json.Unmarshal(body, &event) != nil {
		s.sendError("upstream_protocol_error", "Invalid upstream event")
		return false
	}
	id := event.Response.ID
	if id == "" {
		id = event.ResponseID
	}
	if id != "" && s.hasCompleted(id) {
		return true
	}
	if event.Type == "response.created" {
		if s.retiring[id] != nil {
			s.sendError("upstream_protocol_error", "Unexpected response.created")
			return false
		}
		if s.pending != nil && id != "" && (s.active == nil || (s.active.id != "" && s.active.id != id)) {
			if s.active != nil {
				if s.retiring == nil {
					s.retiring = make(map[string]*nativeWSTurn)
				}
				s.retiring[s.active.id] = s.active
			}
			s.active = s.pending
			s.active.id = ""
			s.pending = nil
			s.waitingForTools = false
		}
		if s.active == nil || s.active.id != "" || id == "" {
			s.sendError("upstream_protocol_error", "Unexpected response.created")
			return false
		}
		s.turns++
		s.active.id = id
		s.active.log.ClientResponseID = id
		if s.moderationByResponse == nil {
			s.moderationByResponse = make(map[string]*nativeWSModerationNode)
		}
		s.moderationByResponse[id] = s.active.moderationNode
	}
	if event.Type == "response.steer.pending" {
		s.waitingForTools = true
	}
	turn := s.active
	if retiring := s.retiring[id]; retiring != nil {
		turn = retiring
	}
	if turn != nil {
		if id != "" && turn.id != "" && id != turn.id {
			s.sendError("upstream_protocol_error", "Unexpected response ID")
			return false
		}
		chunk := sseDataFrame(body)
		turn.accumulator.AddChunk(chunk)
		if strings.HasSuffix(event.Type, ".delta") && turn.log.CompletionStartTime.IsZero() {
			turn.log.CompletionStartTime = time.Now()
		}
		if event.Response.Model != "" {
			body = openai.ReplaceModelInBody(body, event.Response.Model, turn.log.PublicModelID)
		}
	}
	original := body
	if turn != nil && turn.log.responsesStreamEcho != nil {
		// Native turns use store:false and let the provider manage continuation.
		echo := responses.ResponsesMetadata{Metadata: turn.log.responsesStreamEcho.Metadata}
		if updated := rewriteResponseStreamEvent(body, "", true, &echo); updated != nil {
			body = updated
		}
	}
	body, _ = promanutils.SanitizeUpstreamJSONBody(body, s.model)
	delivered := !s.clientAborted && writeNativeWS(s.client, body) == nil
	if !delivered {
		s.clientAborted = true
	}
	switch event.Type {
	case "response.steer.pending", "response.steer.failed":
		if s.pending != nil && s.pending.log.tracksModerationResponse() {
			s.pending.steerReply = bytes.Clone(body[:min(len(body), maxRouterResponseBodyBytes)])
		}
		if event.Type == "response.steer.failed" {
			s.releasePending(http.StatusConflict)
		}
	case "response.completed", "response.done", "response.incomplete", "response.failed":
		if turn == nil || id == "" {
			return false
		}
		turn.log.RequestCompleted = delivered
		s.finish(turn, original, body, "completed")
		s.completed[id] = turn.log.TokenUsage.PromptTokens + turn.log.TokenUsage.CompletionTokens
		if s.pending != nil && turn == s.active {
			var output []struct {
				Type  string `json:"type"`
				Async bool   `json:"async"`
			}
			_ = json.Unmarshal(event.Response.Output, &output)
			for _, item := range output {
				if !item.Async && (item.Type == "function_call" || item.Type == "custom_tool_call" || item.Type == "mcp_approval_request") {
					s.waitingForTools = true
				}
			}
		}
		if turn == s.active {
			s.active = nil
		}
		delete(s.retiring, id)
	case "error", "response.error":
		if turn != nil {
			s.finish(turn, original, body, "stream_error")
			if turn == s.active {
				s.active = nil
			}
			delete(s.retiring, id)
		}
		return false
	}
	return delivered || (s.clientAborted && s.proxy.drainUpstreamOnAbort)
}

func (s *nativeWSSession) finish(turn *nativeWSTurn, event, clientEvent []byte, outcome string) {
	if turn.log.Logged {
		return
	}
	if s.clientAborted && outcome == "completed" {
		outcome = "client_aborted"
	}
	turn.log.StreamOutcome = outcome
	turn.log.TargetURL = s.targetURL
	status := http.StatusOK
	if outcome == "stream_error" {
		status = http.StatusBadGateway
		turn.log.ErrorOrigin = ErrorOriginWebSocketStreamError
	}
	chunk := sseDataFrame(event)
	// Each turn is relayed as the provider sent it, so its terminal event is
	// what says how the answer ended.
	turn.log.stops().ObservePayload(event)
	turn.log.observeImageToolTokens(event)
	// A Qodo-flagged Medium finding: this path requires an OpenAI-compatible
	// Responses credential (see prepare's passthroughResponses/ProviderType
	// check), which a DeepSeek-native-capable credential satisfies too -
	// hard-coding false here (as an earlier pass on this fix did, on the
	// mistaken assumption that this path is never DeepSeek) would count a
	// genuine native WebSocket turn's free server-side search as paid.
	trustDeepSeekNativeUsage := deepSeekNativeCapableFor(turn.log.ModelID, turn.log.RealModelID, turn.log.Credential)
	s.proxy.finalizeStreamingLog(turn.log, turn.accumulator.TokenCount(), chunk, "openai", status, false, trustDeepSeekNativeUsage)
	keyStatus := status
	if outcome == "client_aborted" {
		keyStatus = StatusClientClosedRequest
	}
	s.publishModerationTurn(turn.log, keyStatus, clientEvent)
	turn.finishKey(keyStatus)
	if turn.log.Credential != nil && turn.log.TokenUsage != nil {
		tokens := turn.log.TokenUsage.PromptTokens + turn.log.TokenUsage.CompletionTokens
		s.proxy.rateLimiter.ConsumeTokens(turn.log.Credential.Name, tokens)
		s.proxy.rateLimiter.ConsumeModelTokens(turn.log.Credential.Name, turn.log.ModelID, tokens)
	}
	s.proxy.reconcileBudgetAndRateLimits(turn.log, 0)
}

func (s *nativeWSSession) publishModerationTurn(logCtx *RequestLogContext, status int, event []byte) {
	if !logCtx.tracksModerationResponse() {
		return
	}
	if len(event) != 0 {
		event = sseDataFrame(event)
	}
	s.proxy.finishModerationResponse(logCtx, status, event, true)
}

func (s *nativeWSSession) hasCompleted(id string) bool {
	_, ok := s.completed[id]
	return ok
}

func sseDataFrame(body []byte) []byte {
	return append(append([]byte("data: "), body...), '\n', '\n')
}

func addNativeWSHistoryTokens(ctx context.Context, tokens int) int {
	if routing := nativeWSRoutingFromContext(ctx); routing != nil {
		tokens += routing.historyTokens
	}
	return tokens
}

func (s *nativeWSSession) prepareWireBody(logCtx *RequestLogContext, wireBody []byte) (map[string]json.RawMessage, bool) {
	var wire map[string]json.RawMessage
	if json.Unmarshal(wireBody, &wire) != nil || wire == nil {
		s.proxy.reconcileBudgetAndRateLimits(logCtx, 0)
		s.sendError("internal_error", "Failed to prepare upstream request")
		return nil, false
	}
	delete(wire, "stream")
	delete(wire, "background")
	wire["store"] = json.RawMessage(`false`)
	return wire, true
}
