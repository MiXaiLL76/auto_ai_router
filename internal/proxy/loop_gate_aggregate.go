package proxy

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"

	json "github.com/goccy/go-json"

	"github.com/mixaill76/auto_ai_router/internal/loopgate"
	"github.com/mixaill76/auto_ai_router/internal/sse"
)

// chatStreamAggregator rebuilds the chat.completion a non-streamed request
// would have received from the chat.completion.chunk events of a stream sent
// upstream instead (the loop gate's force_stream, force_stream_for_ttft):
//
//   - text deltas (content, reasoning_content / reasoning, refusal) are
//     concatenated per choice; the reasoning field keeps the name the deltas
//     used; empty reasoning and refusal are left out;
//   - images deltas (Gemini image generation) are appended per choice;
//   - annotations (url_citation and the like), streamed on delta.annotations
//     or the non-standard message.annotations carrier (Requesty), are
//     appended per choice;
//   - tool_calls are assembled by index, arguments concatenated;
//   - content is null when a choice made tool calls and its text is only
//     whitespace (the streaming tool parser emits blanks before a call), as
//     non-streamed vLLM returns;
//   - usage comes from the final chunk, web_search (search citations, in a
//     chunk of its own), tool_usage (a Responses upstream's hosted tool usage)
//     and service_tier from the last chunk carrying them;
//   - finish_reason is left out of a choice whose stream never carried one
//     (a stream that ended without its [DONE] too is not complete);
//   - an error event inside the stream becomes the response: its status and
//     body, not a 200. Nothing after it is aggregated.
type chatStreamAggregator struct {
	id                string
	created           int64
	model             string
	systemFingerprint json.RawMessage
	serviceTier       string
	webSearch         json.RawMessage
	toolUsage         json.RawMessage
	usage             json.RawMessage
	loopGate          *loopGateMarker
	choices           map[int]*aggChoice

	errStatus int
	errBody   []byte
	sawChunk  bool // a chunk (not an error event) was aggregated
	sawDone   bool // the stream carried its "data: [DONE]"
}

type aggChoice struct {
	index           int
	role            string
	content         strings.Builder
	contentSeen     bool
	reasoning       strings.Builder
	reasoningField  string
	refusal         strings.Builder
	images          []json.RawMessage
	annotations     []json.RawMessage
	serverToolCalls json.RawMessage
	toolCalls       map[int]*aggToolCall
	callByIndex     map[int]int
	finishReason    *string
	stopReason      json.RawMessage
	logprobs        []json.RawMessage
	logprobsRefusal json.RawMessage
	logprobsSeen    bool
}

type aggToolCall struct {
	index     int
	id        string
	typ       string
	name      strings.Builder
	arguments strings.Builder
}

type aggStreamChunk struct {
	ID                string          `json:"id"`
	Object            string          `json:"object"`
	Created           int64           `json:"created"`
	Model             string          `json:"model"`
	SystemFingerprint json.RawMessage `json:"system_fingerprint"`
	ServiceTier       string          `json:"service_tier"`
	WebSearch         json.RawMessage `json:"web_search"`
	ToolUsage         json.RawMessage `json:"tool_usage"`
	Usage             json.RawMessage `json:"usage"`
	Error             json.RawMessage `json:"error"`
	LoopGate          *loopGateMarker `json:"air_loop_gate"`
	Choices           []struct {
		Index int `json:"index"`
		Delta struct {
			Role             *string           `json:"role"`
			Content          *string           `json:"content"`
			ReasoningContent *string           `json:"reasoning_content"`
			Reasoning        *string           `json:"reasoning"`
			Refusal          *string           `json:"refusal"`
			Images           []json.RawMessage `json:"images"`
			Annotations      []json.RawMessage `json:"annotations"`
			ServerToolCalls  json.RawMessage   `json:"server_tool_calls"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      *string `json:"name"`
					Arguments *string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		Message *struct {
			Annotations     []json.RawMessage `json:"annotations"`
			ServerToolCalls json.RawMessage   `json:"server_tool_calls"`
		} `json:"message"`
		FinishReason *string         `json:"finish_reason"`
		StopReason   json.RawMessage `json:"stop_reason"`
		Logprobs     *struct {
			Content []json.RawMessage `json:"content"`
			Refusal json.RawMessage   `json:"refusal"`
		} `json:"logprobs"`
	} `json:"choices"`
}

// mergeJSONArrayByIndex merges two JSON arrays whose elements carry an
// "index" field (DeepSeek's server_tool_calls steps): an element with an index
// already seen replaces the earlier one (the latest report of that step wins),
// a new index is appended in order. Elements without an "index" are appended
// distinct from every indexed element and from each other. An unparsable side
// wins whole, so nothing is silently dropped.
func mergeJSONArrayByIndex(existing, incoming json.RawMessage) json.RawMessage {
	if len(existing) == 0 || isJSONNull(existing) {
		return append(json.RawMessage(nil), incoming...)
	}
	var oldItems, newItems []json.RawMessage
	if json.Unmarshal(existing, &oldItems) != nil || json.Unmarshal(incoming, &newItems) != nil {
		return append(json.RawMessage(nil), incoming...)
	}
	type aggIndexKey struct {
		value     int
		synthetic bool
	}
	indexed := make(map[aggIndexKey]json.RawMessage, len(oldItems)+len(newItems))
	order := make([]aggIndexKey, 0, len(oldItems)+len(newItems))
	nextSynthetic := 0
	add := func(raw json.RawMessage) {
		var head struct {
			Index *int `json:"index"`
		}
		_ = json.Unmarshal(raw, &head)
		var key aggIndexKey
		if head.Index == nil {
			key = aggIndexKey{value: nextSynthetic, synthetic: true}
			nextSynthetic++
		} else {
			key = aggIndexKey{value: *head.Index}
		}
		if _, seen := indexed[key]; !seen {
			order = append(order, key)
		}
		indexed[key] = raw
	}
	for _, raw := range oldItems {
		add(raw)
	}
	for _, raw := range newItems {
		add(raw)
	}
	merged := make([]json.RawMessage, 0, len(order))
	for _, key := range order {
		merged = append(merged, indexed[key])
	}
	if merged == nil {
		merged = []json.RawMessage{}
	}
	return append(json.RawMessage(nil), mustMarshalRaw(merged)...)
}

func mustMarshalRaw(items []json.RawMessage) []byte {
	encoded, err := json.Marshal(items)
	if err != nil {
		return []byte("[]")
	}
	return encoded
}

func newChatStreamAggregator() *chatStreamAggregator {
	return &chatStreamAggregator{choices: make(map[int]*aggChoice)}
}

// consume reads the whole SSE stream. A read error is returned as is, and
// ErrResponseBodyTooLarge once more than limit bytes were read (limit <= 0 =
// no limit); an error event ends consumption and is kept for the response.
func (a *chatStreamAggregator) consume(r io.Reader, limit int64) error {
	br := bufio.NewReaderSize(r, 64*1024)
	var read int64
	for {
		line, err := br.ReadBytes('\n')
		read += int64(len(line))
		if limit > 0 && read > limit {
			return ErrResponseBodyTooLarge
		}
		if payload, done := sse.LineData(line); done {
			a.sawDone = true
		} else if payload != nil {
			a.add(payload)
			if a.errStatus != 0 {
				return nil
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// parseAggStreamChunk decodes one chat completion chunk payload.
func parseAggStreamChunk(payload []byte) (*aggStreamChunk, bool) {
	var chunk aggStreamChunk
	if err := json.Unmarshal(payload, &chunk); err != nil {
		return nil, false
	}
	return &chunk, true
}

// meta returns the ids the loop gate detector keeps of the chunk.
func (c *aggStreamChunk) meta() loopgate.ChunkMeta {
	return loopgate.ChunkMeta{ID: c.ID, Created: c.Created, Model: c.Model}
}

// delta0 returns what the loop gate detector reads of choice 0.
func (c *aggStreamChunk) delta0() loopgate.ChatDelta {
	var out loopgate.ChatDelta
	for i := range c.Choices {
		in := &c.Choices[i]
		if in.Index != 0 {
			continue
		}
		out.Content = in.Delta.Content
		out.Reasoning = in.Delta.ReasoningContent
		if out.Reasoning == nil {
			out.Reasoning = in.Delta.Reasoning
		}
		out.ToolCalls = len(in.Delta.ToolCalls) > 0
		if in.FinishReason != nil {
			out.FinishReason = *in.FinishReason
		}
		break
	}
	return out
}

func (a *chatStreamAggregator) add(payload []byte) {
	if chunk, ok := parseAggStreamChunk(payload); ok {
		a.addChunk(chunk, payload)
	}
}

// addChunk aggregates chunk, decoded from payload.
func (a *chatStreamAggregator) addChunk(chunk *aggStreamChunk, payload []byte) {
	if a.errStatus != 0 {
		return
	}
	if status, ok := chatStreamErrorStatus(chunk, payload); ok {
		a.errStatus = status
		a.errBody = append([]byte(nil), payload...)
		return
	}
	a.sawChunk = true
	if chunk.ID != "" {
		a.id = chunk.ID
	}
	if chunk.Created != 0 {
		a.created = chunk.Created
	}
	if chunk.Model != "" {
		a.model = chunk.Model
	}
	if !isJSONNull(chunk.SystemFingerprint) {
		a.systemFingerprint = append(json.RawMessage(nil), chunk.SystemFingerprint...)
	}
	if chunk.ServiceTier != "" {
		a.serviceTier = chunk.ServiceTier
	}
	if !isJSONNull(chunk.WebSearch) {
		a.webSearch = append(json.RawMessage(nil), chunk.WebSearch...)
	}
	if !isJSONNull(chunk.ToolUsage) {
		a.toolUsage = append(json.RawMessage(nil), chunk.ToolUsage...)
	}
	if !isJSONNull(chunk.Usage) {
		a.usage = append(json.RawMessage(nil), chunk.Usage...)
	}
	if chunk.LoopGate != nil {
		a.loopGate = chunk.LoopGate
	}
	for i := range chunk.Choices {
		in := &chunk.Choices[i]
		c := a.choices[in.Index]
		if c == nil {
			c = &aggChoice{index: in.Index, role: "assistant", toolCalls: make(map[int]*aggToolCall), callByIndex: make(map[int]int)}
			a.choices[in.Index] = c
		}
		d := &in.Delta
		if d.Role != nil && *d.Role != "" {
			c.role = *d.Role
		}
		if d.Content != nil {
			c.content.WriteString(*d.Content)
			c.contentSeen = true
		}
		switch {
		case d.ReasoningContent != nil:
			c.reasoning.WriteString(*d.ReasoningContent)
			if c.reasoningField == "" {
				c.reasoningField = "reasoning_content"
			}
		case d.Reasoning != nil:
			c.reasoning.WriteString(*d.Reasoning)
			if c.reasoningField == "" {
				c.reasoningField = "reasoning"
			}
		}
		if d.Refusal != nil {
			c.refusal.WriteString(*d.Refusal)
		}
		for _, img := range d.Images {
			c.images = append(c.images, append(json.RawMessage(nil), img...))
		}
		for _, ann := range d.Annotations {
			c.annotations = append(c.annotations, append(json.RawMessage(nil), ann...))
		}
		if !isJSONNull(d.ServerToolCalls) {
			// Steps are keyed by their index: merge across chunks so a stream
			// that sends incremental or repeated steps never drops earlier ones.
			c.serverToolCalls = mergeJSONArrayByIndex(c.serverToolCalls, d.ServerToolCalls)
		}
		if in.Message != nil {
			for _, ann := range in.Message.Annotations {
				c.annotations = append(c.annotations, append(json.RawMessage(nil), ann...))
			}
			if !isJSONNull(in.Message.ServerToolCalls) {
				c.serverToolCalls = mergeJSONArrayByIndex(c.serverToolCalls, in.Message.ServerToolCalls)
			}
		}
		for _, tc := range d.ToolCalls {
			slot, ok := c.callByIndex[tc.Index]
			if !ok {
				slot = tc.Index
				c.callByIndex[tc.Index] = slot
			}
			call := c.toolCalls[slot]
			if call != nil && tc.ID != "" && call.id != "" && call.id != tc.ID {
				slot = tc.Index
				for c.toolCalls[slot] != nil {
					slot++
				}
				c.callByIndex[tc.Index] = slot
				call = nil
			}
			if call == nil {
				call = &aggToolCall{index: slot, typ: "function"}
				c.toolCalls[slot] = call
			}
			if tc.ID != "" {
				call.id = tc.ID
			}
			if tc.Type != "" {
				call.typ = tc.Type
			}
			if tc.Function.Name != nil {
				call.name.WriteString(*tc.Function.Name)
			}
			if tc.Function.Arguments != nil {
				call.arguments.WriteString(*tc.Function.Arguments)
			}
		}
		if in.FinishReason != nil && *in.FinishReason != "" {
			fr := *in.FinishReason
			c.finishReason = &fr
		}
		if !isJSONNull(in.StopReason) {
			c.stopReason = append(json.RawMessage(nil), in.StopReason...)
		}
		if in.Logprobs != nil {
			c.logprobsSeen = true
			c.logprobs = append(c.logprobs, in.Logprobs.Content...)
			if !isJSONNull(in.Logprobs.Refusal) {
				c.logprobsRefusal = append(json.RawMessage(nil), in.Logprobs.Refusal...)
			}
		}
	}
}

// chatStreamErrorStatus recognizes an error event: vLLM sends
// {"error": {"message", "type", "code"}} (older: {"object": "error", ...}).
func chatStreamErrorStatus(chunk *aggStreamChunk, payload []byte) (int, bool) {
	isErr := chunk.Object == "error" || !isJSONNull(chunk.Error)
	if !isErr {
		return 0, false
	}
	var codes struct {
		Code  json.RawMessage `json:"code"`
		Error struct {
			Code json.RawMessage `json:"code"`
		} `json:"error"`
	}
	_ = json.Unmarshal(payload, &codes)
	for _, raw := range []json.RawMessage{codes.Error.Code, codes.Code} {
		var code int
		if json.Unmarshal(raw, &code) == nil && code >= 400 && code <= 599 {
			return code, true
		}
	}
	return statusCodeFromProviderStreamError(string(payload)), true
}

// complete reports whether the stream carried the whole answer (see
// forcedStreamComplete).
func (a *chatStreamAggregator) complete(doneSynthesized bool) bool {
	return forcedStreamComplete(a.choices, func(c *aggChoice) bool { return c.finishReason != nil }, a.sawDone, doneSynthesized)
}

// choice0 returns choice 0, the one the loop gate watches; nil when the
// stream had none.
func (a *chatStreamAggregator) choice0() *aggChoice {
	return a.choices[0]
}

type aggCompletion struct {
	ID                string          `json:"id"`
	Object            string          `json:"object"`
	Created           int64           `json:"created"`
	Model             string          `json:"model"`
	SystemFingerprint json.RawMessage `json:"system_fingerprint,omitempty"`
	ServiceTier       string          `json:"service_tier,omitempty"`
	WebSearch         json.RawMessage `json:"web_search,omitempty"`
	Choices           []aggChoiceOut  `json:"choices"`
	Usage             json.RawMessage `json:"usage,omitempty"`
	ToolUsage         json.RawMessage `json:"tool_usage,omitempty"`
	LoopGate          *loopGateMarker `json:"air_loop_gate,omitempty"`
}

type aggChoiceOut struct {
	Index        int             `json:"index"`
	Message      aggMessage      `json:"message"`
	Logprobs     json.RawMessage `json:"logprobs"`
	FinishReason *string         `json:"finish_reason,omitempty"`
	StopReason   json.RawMessage `json:"stop_reason,omitempty"`
}

type aggMessage struct {
	Role             string            `json:"role"`
	Content          *string           `json:"content"`
	ReasoningContent *string           `json:"reasoning_content,omitempty"`
	Reasoning        *string           `json:"reasoning,omitempty"`
	Refusal          *string           `json:"refusal,omitempty"`
	Images           []json.RawMessage `json:"images,omitempty"`
	ToolCalls        []aggToolCallOut  `json:"tool_calls,omitempty"`
	Annotations      []json.RawMessage `json:"annotations,omitempty"`
	ServerToolCalls  json.RawMessage   `json:"server_tool_calls,omitempty"`
}

type aggToolCallOut struct {
	ID       string `json:"id,omitempty"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

var aggLogprobsNull = json.RawMessage("null")

// completion returns the rebuilt chat.completion body.
func (a *chatStreamAggregator) completion() ([]byte, error) {
	out := aggCompletion{
		ID:                a.id,
		Object:            "chat.completion",
		Created:           a.created,
		Model:             a.model,
		SystemFingerprint: a.systemFingerprint,
		ServiceTier:       a.serviceTier,
		WebSearch:         a.webSearch,
		Usage:             a.usage,
		ToolUsage:         a.toolUsage,
		LoopGate:          a.loopGate,
	}
	indexes := make([]int, 0, len(a.choices))
	for i := range a.choices {
		indexes = append(indexes, i)
	}
	slices.Sort(indexes)
	out.Choices = make([]aggChoiceOut, 0, len(indexes))
	for _, i := range indexes {
		out.Choices = append(out.Choices, a.choices[i].out())
	}
	return json.Marshal(out)
}

func (c *aggChoice) out() aggChoiceOut {
	msg := aggMessage{Role: c.role}
	content := c.content.String()
	switch {
	case len(c.toolCalls) > 0 && strings.TrimSpace(content) == "":
		// content stays null
	case c.contentSeen || len(c.toolCalls) == 0:
		msg.Content = &content
	}
	if reasoning := c.reasoning.String(); reasoning != "" {
		if c.reasoningField == "reasoning" {
			msg.Reasoning = &reasoning
		} else {
			msg.ReasoningContent = &reasoning
		}
	}
	if refusal := c.refusal.String(); refusal != "" {
		msg.Refusal = &refusal
	}
	msg.Images = c.images
	msg.Annotations = c.annotations
	msg.ServerToolCalls = c.serverToolCalls
	if len(c.toolCalls) > 0 {
		indexes := make([]int, 0, len(c.toolCalls))
		for i := range c.toolCalls {
			indexes = append(indexes, i)
		}
		slices.Sort(indexes)
		for _, i := range indexes {
			tc := c.toolCalls[i]
			call := aggToolCallOut{ID: tc.id, Type: tc.typ}
			call.Function.Name = tc.name.String()
			call.Function.Arguments = tc.arguments.String()
			msg.ToolCalls = append(msg.ToolCalls, call)
		}
	}
	choice := aggChoiceOut{Index: c.index, Message: msg, Logprobs: aggLogprobsNull, FinishReason: c.finishReason, StopReason: c.stopReason}
	if c.logprobsSeen {
		lp, err := json.Marshal(struct {
			Content []json.RawMessage `json:"content"`
			Refusal json.RawMessage   `json:"refusal,omitempty"`
		}{Content: c.logprobs, Refusal: c.logprobsRefusal})
		if err == nil {
			choice.Logprobs = lp
		}
	}
	return choice
}

// aggregatedResponse returns resp with its body replaced by body as a
// non-streamed JSON response with the given status.
func aggregatedResponse(resp *http.Response, status int, body []byte) *http.Response {
	header := resp.Header.Clone()
	header.Set("Content-Type", "application/json")
	header.Del("Content-Length")
	header.Del("Content-Encoding")
	header.Del("Transfer-Encoding")
	return &http.Response{
		Status:        fmt.Sprintf("%d %s", status, http.StatusText(status)),
		StatusCode:    status,
		Proto:         resp.Proto,
		ProtoMajor:    resp.ProtoMajor,
		ProtoMinor:    resp.ProtoMinor,
		Header:        header,
		Body:          io.NopCloser(bytes.NewReader(body)),
		ContentLength: int64(len(body)),
		Request:       resp.Request,
	}
}
