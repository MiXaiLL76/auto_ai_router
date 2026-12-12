package proxy

import (
	"bytes"
	"encoding/json/jsontext"
	"strconv"
	"strings"

	"github.com/tiktoken-go/tokenizer"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// promptWalkFields are the top-level members the prompt estimate reads.
var promptWalkFields = []string{"messages", "tools", "functions", "response_format", "state", "questions",
	"input", "instructions", "prompt", "system"}

// promptEstimate is the prompt-token estimate of one body view; Freeze drops the view.
type promptEstimate struct {
	b      *reqbody.Body
	model  string
	walk   *promptWalk
	frozen bool
}

// promptWalk is what the estimate takes from a body: framing tokens, the body's model and the sample windows.
type promptWalk struct {
	ok      bool
	model   string
	framing int
	win     promptWindows
}

// newPromptEstimate returns the estimate of b for model.
func newPromptEstimate(b *reqbody.Body, model string) *promptEstimate {
	return &promptEstimate{b: b, model: model}
}

// reuseWalk takes prev's walk when b reads the same values of the walked members as prev's view.
func (e *promptEstimate) reuseWalk(prev *promptEstimate) {
	if e == nil || prev == nil || prev.walk == nil || prev.frozen || prev.b == nil || e.b == nil ||
		!sameMembers(prev.b, e.b, promptWalkFields) {
		return
	}
	walk := *prev.walk
	walk.model, _ = e.b.String("model")
	e.walk = &walk
}

// Reservation is the sampled prompt-token estimate tokenized with enc.
func (e *promptEstimate) Reservation(enc tokenizer.Codec) int {
	w := e.walked()
	if w == nil || !w.ok {
		return 0
	}
	return w.framing + w.win.count(enc)
}

// tokenizerModel is model, or the body's model when model is empty.
func (e *promptEstimate) tokenizerModel(model string) string {
	if model != "" {
		return model
	}
	if w := e.walked(); w != nil {
		return w.model
	}
	return ""
}

// Freeze keeps what Tokens needs and drops the body view.
func (e *promptEstimate) Freeze() {
	if e == nil || e.frozen {
		return
	}
	if e.walked() == nil {
		e.walk = &promptWalk{}
	}
	e.frozen = true
	e.b = nil
}

// Tokens is the prompt-token fallback estimate for model.
func (e *promptEstimate) Tokens(model string) int {
	if e == nil {
		return 0
	}
	w := e.walked()
	if w == nil || !w.ok {
		return 0
	}
	return w.framing + w.win.count(tokenizerForModel(e.tokenizerModel(model)))
}

func (e *promptEstimate) walked() *promptWalk {
	if e.walk == nil && e.b != nil {
		e.walk = walkPrompt(e.b)
	}
	return e.walk
}

// sameMembers reports whether a and b read the same bytes for every member of names.
func sameMembers(a, b *reqbody.Body, names []string) bool {
	for _, name := range names {
		va, okA := a.Field(name)
		vb, okB := b.Field(name)
		if okA != okB || len(va) != len(vb) || len(va) > 0 && &va[0] != &vb[0] {
			return false
		}
	}
	return true
}

// promptTexts collects the prompt texts of one walk in one arena.
type promptTexts struct {
	arena   strings.Builder
	spans   [][2]int
	scratch []byte
}

func (t *promptTexts) add(text []byte) {
	if len(text) == 0 {
		return
	}
	start := t.arena.Len()
	t.arena.Write(text)
	t.spans = append(t.spans, [2]int{start, t.arena.Len()})
}

// addString adds the unquoted JSON string v.
func (t *promptTexts) addString(v jsontext.Value) {
	unquoted, err := jsontext.AppendUnquote(t.scratch[:0], v)
	if err != nil {
		return
	}
	t.scratch = unquoted
	t.add(unquoted)
}

// addCompact adds v as compact JSON.
func (t *promptTexts) addCompact(v jsontext.Value) {
	compact := jsontext.Value(append(t.scratch[:0], v...))
	if compact.Compact() != nil {
		return
	}
	t.scratch = compact
	t.add(compact)
}

// walkPrompt walks b and keeps its sample windows.
func walkPrompt(b *reqbody.Body) *promptWalk {
	var codec promptSampleCodec
	w := collectPrompt(b, &codec)
	w.win = codec.windows().clone()
	return &w
}

// collectPrompt walks b in the stages of estimatePromptTokensWithCodec and feeds the prompt texts to codec.
func collectPrompt(b *reqbody.Body, codec *promptSampleCodec) promptWalk {
	var w promptWalk
	if !b.Valid() {
		if b.Len() <= 16 && string(bytes.TrimSpace(b.Bytes())) == "null" {
			w.ok, w.framing = true, 1
		}
		return w
	}
	w.ok = true
	w.model, _ = b.String("model")
	var texts promptTexts
	size := 0
	for _, name := range promptWalkFields {
		if v, ok := b.Field(name); ok {
			size += len(v)
		}
	}
	texts.arena.Grow(size)
	switch {
	case walkChatPrompt(b, &w, &texts):
	case walkSystemOnePrompt(b, &texts):
	default:
		walkTextPrompt(b, &texts)
		if len(texts.spans) == 0 {
			w.framing = 1
		}
	}
	arena := texts.arena.String()
	for _, span := range texts.spans {
		_, _ = codec.Count(arena[span[0]:span[1]])
	}
	return w
}

// walkChatPrompt is countOpenAIChatPromptTokensFromRaw; false when messages is not an array.
func walkChatPrompt(b *reqbody.Body, w *promptWalk, texts *promptTexts) bool {
	messages, ok := b.Field("messages")
	if !ok || messages.Kind() != '[' {
		return false
	}
	w.framing = openAIChatReplyPrimer
	dec := newPromptDecoder(messages)
	if _, err := dec.ReadToken(); err != nil {
		return true
	}
	for more(dec, ']') {
		if dec.PeekKind() != '{' {
			if dec.SkipValue() != nil {
				break
			}
			continue
		}
		w.framing += openAIChatTokensPerMessage
		if walkChatMessage(dec, messages, w, texts) != nil {
			break
		}
	}
	addInjectedPromptFields(b, texts)
	return true
}

func walkChatMessage(dec *jsontext.Decoder, src jsontext.Value, w *promptWalk, texts *promptTexts) error {
	if _, err := dec.ReadToken(); err != nil {
		return err
	}
	for more(dec, '}') {
		tok, err := dec.ReadToken()
		if err != nil {
			return err
		}
		name := tok.String()
		value, err := readRawValue(dec, src)
		if err != nil {
			return err
		}
		switch name {
		case "name":
			if value.Kind() == '"' {
				texts.addString(value)
				w.framing += openAIChatTokensPerName
			}
		case "role", "tool_call_id", "refusal", "reasoning_content":
			if value.Kind() == '"' {
				texts.addString(value)
			}
		case "content":
			walkMessageContent(value, texts)
		case "tool_calls", "function_call":
			texts.addCompact(value)
		}
	}
	_, err := dec.ReadToken()
	return err
}

// walkMessageContent is countMessageContentTokens.
func walkMessageContent(content jsontext.Value, texts *promptTexts) {
	switch content.Kind() {
	case '"':
		texts.addString(content)
	case '[':
		dec := newPromptDecoder(content)
		if _, err := dec.ReadToken(); err != nil {
			return
		}
		for more(dec, ']') {
			if dec.PeekKind() != '{' {
				if dec.SkipValue() != nil {
					return
				}
				continue
			}
			members, err := readPromptMembers(dec, content, "type", "text", "content")
			if err != nil {
				return
			}
			kind := ""
			if members[0].Kind() == '"' {
				kind = unquoteString(members[0])
			}
			switch kind {
			case "tool_result":
				walkMessageContent(members[2], texts)
			default:
				if members[1].Kind() == '"' {
					texts.addString(members[1])
				}
			}
		}
	}
}

// walkSystemOnePrompt is countSystemOnePromptTokens; false when it counts nothing.
func walkSystemOnePrompt(b *reqbody.Body, texts *promptTexts) bool {
	state, hasState := b.Field("state")
	questions, hasQuestions := b.Field("questions")
	if !hasState && !hasQuestions {
		return false
	}
	before := len(texts.spans)
	switch state.Kind() {
	case 0, 'n':
	case '"':
		texts.addString(state)
	default:
		texts.addCompact(state)
	}
	if hasQuestions && questions.Kind() != 'n' {
		texts.addCompact(questions)
	}
	return len(texts.spans) > before
}

// walkTextPrompt is countPromptTextTokens.
func walkTextPrompt(b *reqbody.Body, texts *promptTexts) {
	for _, name := range [...]string{"input", "instructions", "prompt", "system"} {
		if v, ok := b.Field(name); ok {
			walkPromptValue(v, texts)
		}
	}
	addInjectedPromptFields(b, texts)
}

// walkPromptValue is countPromptValueTokens.
func walkPromptValue(v jsontext.Value, texts *promptTexts) {
	switch v.Kind() {
	case '"':
		texts.addString(v)
	case '[':
		dec := newPromptDecoder(v)
		if _, err := dec.ReadToken(); err != nil {
			return
		}
		for more(dec, ']') {
			item, err := readRawValue(dec, v)
			if err != nil {
				return
			}
			walkPromptValue(item, texts)
		}
	case '{':
		dec := newPromptDecoder(v)
		members, err := readPromptMembers(dec, v, "content", "input", "text")
		if err != nil {
			return
		}
		if members[0] != nil {
			walkPromptValue(members[0], texts)
		}
		if members[1] != nil {
			walkPromptValue(members[1], texts)
		}
		if members[2].Kind() == '"' {
			texts.addString(members[2])
		}
	}
}

func addInjectedPromptFields(b *reqbody.Body, texts *promptTexts) {
	for _, name := range openAIInjectedPromptFields {
		if v, ok := b.Field(name); ok {
			texts.addCompact(v)
		}
	}
}

// more reports whether dec has another member or element before end.
func more(dec *jsontext.Decoder, end jsontext.Kind) bool {
	k := dec.PeekKind()
	return k != end && k != 0
}

func newPromptDecoder(v jsontext.Value) *jsontext.Decoder {
	return jsontext.NewDecoder(bytes.NewBuffer(v), jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true))
}

// readRawValue reads the next value of dec and returns it as a slice of src, the bytes dec reads.
func readRawValue(dec *jsontext.Decoder, src jsontext.Value) (jsontext.Value, error) {
	start := dec.InputOffset()
	if _, err := dec.ReadValue(); err != nil {
		return nil, err
	}
	end := dec.InputOffset()
	return jsontext.Value(bytes.TrimLeft(src[start:end], " \t\r\n:,")), nil
}

// readPromptMembers reads the object at dec and returns the last values of names as slices of src, nil when absent.
func readPromptMembers(dec *jsontext.Decoder, src jsontext.Value, names ...string) ([]jsontext.Value, error) {
	out := make([]jsontext.Value, len(names))
	if _, err := dec.ReadToken(); err != nil {
		return nil, err
	}
	for more(dec, '}') {
		tok, err := dec.ReadToken()
		if err != nil {
			return nil, err
		}
		name := tok.String()
		value, err := readRawValue(dec, src)
		if err != nil {
			return nil, err
		}
		for i, want := range names {
			if name == want {
				out[i] = value
			}
		}
	}
	_, err := dec.ReadToken()
	return out, err
}

func unquoteString(v jsontext.Value) string {
	s, err := jsontext.AppendUnquote(nil, v)
	if err != nil {
		return ""
	}
	return string(s)
}

// completionLimitsBody is the completion token limits estimateCompletionTokensFromRaw reads, from b's members.
func completionLimitsBody(b *reqbody.Body) completionTokenLimits {
	var limits completionTokenLimits
	for i, name := range completionTokenLimitFields {
		v, ok := b.Field(name)
		if !ok || v.Kind() != '0' {
			continue
		}
		f, err := strconv.ParseFloat(string(v), 64)
		if err != nil {
			return completionTokenLimits{}
		}
		limits[i] = f
	}
	return limits
}

// estimateRequestCostBody is estimateRequestCost of b; with tiktoken on it keeps its prompt estimate on logCtx.
func (p *Proxy) estimateRequestCostBody(logCtx *RequestLogContext, publicModelID, modelID, realModelID string, b *reqbody.Body) (float64, bool) {
	if p.priceRegistry == nil {
		return 0, false
	}
	_, modelPrice := p.resolveBillingPrice(logCtx, publicModelID, modelID, realModelID)
	if modelPrice == nil {
		return 0, false
	}
	var promptTokens, completionTokens int
	if p.tiktokenEnabled {
		estimate := newPromptEstimate(b, realModelID)
		promptTokens = estimate.Reservation(tokenizerForModel(estimate.tokenizerModel(realModelID)))
		promptTokens = addNativeWSHistoryTokens(logCtx.Context(), promptTokens)
		completionTokens = p.completionTokensForLimits(completionLimitsBody(b))
		if logCtx != nil {
			logCtx.promptEstimate = estimate
		}
	} else {
		completionTokens = p.estimateCompletionTokens(b.Bytes())
	}
	return p.costForTokens(logCtx, modelPrice, promptTokens, completionTokens)
}
