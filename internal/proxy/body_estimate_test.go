package proxy

import (
	"bytes"
	"encoding/json"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"weak"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

var estimateBodies = []string{
	`{"model":"gpt-4o","messages":[{"role":"system","content":"be brief"},{"name":"ann","role":"user","content":"hi there"},{"role":"assistant","content":null,"tool_calls":[{"function":{"arguments":"{}","name":"f"},"id":"c1","type":"function"}]},{"role":"tool","tool_call_id":"c1","content":"ok"},{"role":"assistant","refusal":"no","reasoning_content":"why"}],"tools":[{"function":{"name":"f","parameters":{"type":"object"}},"type":"function"}],"response_format":{"type":"json_object"}}`,
	`{"model":"claude-sonnet-4-5","messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"input_text","text":"b"},{"type":"tool_result","text":"skip","content":[{"type":"text","text":"c"},{"type":"tool_result","content":"d"}]},{"type":"image","text":"e"},{"type":"image_url"},"x",3]},{"role":"user","name":"","content":""},"bad",{"role":"assistant","function_call":{"arguments":"{\"a\":1}","name":"g"}}],"functions":[{"name":"g"}]}`,
	`{"model":"gpt-4o","input":[{"role":"user","content":[{"type":"input_text","text":"x"}]},{"type":"function_call_output","output":"y"},"plain",{"input":"nested","text":"t"}],"instructions":"sys","prompt":"p","system":[{"text":"s1"},{"content":"s2"}]}`,
	`{"model":"gpt-4o","input":"just text","tools":[{"type":"web_search"}]}`,
	`{"model":"gpt-4o","state":"the state","questions":[{"instructions":"i","q":"what"}]}`,
	`{"model":"gpt-4o","state":{"k":"v"},"questions":null}`,
	`{"model":"gpt-4o","state":"","questions":null,"input":"fallback"}`,
	`{"model":"gpt-4o","messages":null,"input":"after null messages"}`,
	`{"model":"gpt-4o","messages":{"role":"user"},"prompt":["a",["b"],{"content":"c"}]}`,
	`{"model":"gpt-4o"}`,
	`{"model":"gpt-4o","messages":[]}`,
	`{"messages":[{"role":"user","content":"no model"}]}`,
	`{"model":"gpt-4o","messages":[{"role":"user","content":"tab\tnewline\n quote\" unicode é 😀"}]}`,
	`{"model":"gpt-4o","messages":[{"role":"user","content":"x"}],"tools":null}`,
}

// bytePromptTexts runs the []byte estimator with the sample codec and returns its framing and texts.
func bytePromptTexts(t *testing.T, body []byte) (int, []string, bool) {
	t.Helper()
	raw, ok := decodeRequestBody(body)
	if !ok {
		return 0, nil, false
	}
	sample := &promptSampleCodec{}
	total := estimatePromptTokensWithCodec(raw, sample)
	return total - sample.sizeTokens, sample.texts, true
}

func TestPromptWalkMatchesByteEstimator(t *testing.T) {
	for _, tc := range estimateCases(t) {
		t.Run(tc.name, func(t *testing.T) {
			b := reqbody.FromBytes(bytes.Clone(tc.body), nil)
			wantFraming, wantTexts, ok := bytePromptTexts(t, b.Bytes())
			var codec promptSampleCodec
			w := collectPrompt(b, &codec)
			if w.ok != ok {
				t.Fatalf("ok = %v, want %v", w.ok, ok)
			}
			if !ok {
				return
			}
			if w.framing != wantFraming {
				t.Fatalf("framing = %d, want %d", w.framing, wantFraming)
			}
			if !sameTextMultiset(codec.texts, wantTexts) {
				t.Fatalf("texts = %q\nwant %q", codec.texts, wantTexts)
			}
		})
	}
}

func TestPromptEstimateMatchesByteEstimator(t *testing.T) {
	for _, body := range estimateBodies {
		raw, ok := decodeRequestBody([]byte(body))
		if !ok {
			t.Fatalf("fixture %s does not decode", body)
		}
		for _, model := range []string{"", "gpt-4o", "claude-sonnet-4-5"} {
			e := newPromptEstimate(reqbody.FromBytes([]byte(body), nil), model)
			if got, want := e.Reservation(tokenizerForModel(e.tokenizerModel(model))), estimatePromptTokensBySample(raw, model); got != want {
				t.Fatalf("Reservation(%s, %q) = %d, want %d", body, model, got, want)
			}
			if got, want := e.Tokens(model), estimatePromptTokensFromRaw(raw, model); got != want {
				t.Fatalf("Tokens(%s, %q) = %d, want %d", body, model, got, want)
			}
			e.Freeze()
			if got, want := e.Tokens(model), estimatePromptTokensFromRaw(raw, model); got != want {
				t.Fatalf("frozen Tokens(%s, %q) = %d, want %d", body, model, got, want)
			}
		}
	}
}

func TestPromptEstimateFrozenMatchesSampledLargeBody(t *testing.T) {
	var messages []string
	for i := range 400 {
		messages = append(messages, `{"role":"user","content":"`+strings.Repeat("word"+string(rune('a'+i%26))+" ", 40)+`"}`)
	}
	body := []byte(`{"model":"gpt-4o","messages":[` + strings.Join(messages, ",") + `]}`)
	raw, ok := decodeRequestBody(body)
	if !ok {
		t.Fatal("fixture does not decode")
	}
	e := newPromptEstimate(reqbody.FromBytes(bytes.Clone(body), nil), "gpt-4o")
	reservation := e.Reservation(tokenizerForModel("gpt-4o"))
	if got := e.Tokens("gpt-4o"); got != reservation {
		t.Fatalf("Tokens = %d, want the reservation %d", got, reservation)
	}
	e.Freeze()
	if got := e.Tokens("gpt-4o"); got != reservation {
		t.Fatalf("frozen Tokens = %d, want the reservation %d", got, reservation)
	}
	full := estimatePromptTokensFromRaw(raw, "gpt-4o")
	if diff := float64(reservation-full) / float64(full); diff < -0.1 || diff > 0.1 {
		t.Fatalf("sampled estimate %d is %.1f%% off the full count %d", reservation, diff*100, full)
	}
}

func TestPromptEstimateFreezeDropsBody(t *testing.T) {
	buf := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"` + strings.Repeat("x ", 20000) + `"}]}`)
	pointer := weak.Make(&buf[0])
	e := newPromptEstimate(reqbody.FromBytes(buf, nil), "gpt-4o")
	buf = nil
	before := e.Reservation(tokenizerForModel("gpt-4o"))
	e.Freeze()
	for range 3 {
		runtime.GC()
	}
	if pointer.Value() != nil {
		t.Fatal("the frozen estimate still holds the body")
	}
	if got := e.Tokens("gpt-4o"); got != before {
		t.Fatalf("frozen Tokens = %d, want %d", got, before)
	}
	runtime.KeepAlive(e)
}

func TestPromptEstimateReusesWalkOfSameMembers(t *testing.T) {
	b := reqbody.FromBytes([]byte(estimateBodies[0]), nil)
	first := newPromptEstimate(b, "gpt-4o")
	_ = first.Reservation(tokenizerForModel("gpt-4o"))
	proxyView := b.Clone()
	setModel(proxyView, "model-alias")
	second := newPromptEstimate(proxyView, "gpt-4o")
	second.reuseWalk(first)
	if second.walk == nil || second.walk.model != "model-alias" {
		t.Fatalf("walk not reused: %+v", second.walk)
	}
	edited := b.Clone()
	if err := edited.Set("tools", []byte(`[]`)); err != nil {
		t.Fatal(err)
	}
	third := newPromptEstimate(edited, "gpt-4o")
	third.reuseWalk(first)
	if third.walk != nil {
		t.Fatal("walk reused across a changed member")
	}
}

func FuzzPromptWalk(f *testing.F) {
	for _, body := range estimateBodies {
		f.Add([]byte(body))
	}
	f.Add([]byte(`{"messages":[{"role":"user","tool_calls":[{"n":1.0,"m":1e2,"s":"<a&b>"}]}]}`))
	f.Add([]byte(`{"input":[{"content":[{"text":"a"}],"input":{"text":"b"}}],"prompt":7}`))
	f.Fuzz(func(t *testing.T, body []byte) {
		b := reqbody.FromBytes(bytes.Clone(body), nil)
		wantFraming, wantTexts, ok := bytePromptTexts(t, b.Bytes())
		if !ok {
			return
		}
		var codec promptSampleCodec
		w := collectPrompt(b, &codec)
		if !w.ok {
			t.Fatalf("walk failed on a body decodeRequestBody accepts: %s", body)
		}
		if w.framing != wantFraming {
			t.Fatalf("framing = %d, want %d for %s", w.framing, wantFraming, body)
		}
		if !sameTextMultiset(codec.texts, wantTexts) {
			t.Fatalf("texts = %q\nwant %q for %s", codec.texts, wantTexts, body)
		}
	})
}

type estimateCase struct {
	name string
	body []byte
}

func estimateCases(t *testing.T) []estimateCase {
	t.Helper()
	var cases []estimateCase
	for i, body := range estimateBodies {
		cases = append(cases, estimateCase{"fixture" + string(rune('a'+i)), []byte(body)})
	}
	for _, tc := range readCases(t) {
		cases = append(cases, estimateCase{tc.name, tc.body})
	}
	return cases
}

// sameTextMultiset reports whether got and want hold the same texts, JSON texts compared as JSON.
func sameTextMultiset(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	g, w := slices.Clone(got), slices.Clone(want)
	slices.Sort(g)
	slices.Sort(w)
	var restG, restW []string
	for _, s := range g {
		if i, found := slices.BinarySearch(w, s); found {
			w = slices.Delete(w, i, i+1)
			continue
		}
		restG = append(restG, s)
	}
	restW = w
	for _, s := range restG {
		i := slices.IndexFunc(restW, func(x string) bool { return sameJSONText(s, x) })
		if i < 0 {
			return false
		}
		restW = slices.Delete(restW, i, i+1)
	}
	return len(restW) == 0
}

// sameJSONText reports whether a and b are equal JSON, numbers compared exactly or as float64.
func sameJSONText(a, b string) bool {
	for _, useNumber := range []bool{true, false} {
		decode := func(s string) (any, bool) {
			dec := json.NewDecoder(strings.NewReader(s))
			if useNumber {
				dec.UseNumber()
			}
			var v any
			if dec.Decode(&v) != nil {
				return nil, false
			}
			return v, true
		}
		va, okA := decode(a)
		vb, okB := decode(b)
		if okA && okB && reflect.DeepEqual(va, vb) {
			return true
		}
	}
	return false
}
