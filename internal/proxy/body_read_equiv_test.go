package proxy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"mime/multipart"
	"reflect"
	"slices"
	"strings"
	"testing"

	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

type readCase struct {
	name string
	path string
	body []byte
}

var readBases = []struct {
	name, path, body string
}{
	{"chat", "/v1/chat/completions", `{"model":"gpt-4o","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"max_tokens":64}`},
	{"messages", "/v1/messages", `{"model":"claude-sonnet-4-5","max_tokens":64,"system":[{"type":"text","text":"s"}],"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}`},
	{"responses", "/v1/responses", `{"model":"gpt-4o","instructions":"be brief","input":[{"role":"user","content":[{"type":"input_text","text":"hi"}]}]}`},
	{"gemini", "/v1/chat/completions", `{"model":"gemini-2.5-flash","messages":[{"role":"user","content":"hi"}],"temperature":0.2}`},
}

var readVariants = map[string]map[string]any{
	"base":            {},
	"stream":          {"stream": true},
	"nostream":        {"stream": false},
	"usageopts":       {"stream": true, "stream_options": map[string]any{"include_usage": true}},
	"nousageopts":     {"stream": true, "stream_options": map[string]any{"include_usage": false, "continuous_usage_stats": true}},
	"nulloptions":     {"stream": true, "stream_options": nil},
	"stringoptions":   {"stream": true, "stream_options": "x"},
	"streamstring":    {"stream": "true"},
	"billing":         {"service_tier": "priority", "deferred": true, "search_parameters": map[string]any{"mode": "on"}, "background": true, "speed": "fast"},
	"billingkept":     {"background": "transparent", "speed": "standard"},
	"extrabilling":    {"extra_body": map[string]any{"service_tier": "flex", "litellm_session_id": "s-extra", "speed": "fast", "keep": 1}},
	"extrastring":     {"extra_body": "x", "service_tier": 1},
	"session":         {"litellm_session_id": "s-1", "session_id": "s-2", "prompt_cache_key": "p", "metadata": map[string]any{"session_id": "m"}, "safety_identifier": "c-1", "user": "u-1", "inference_geo": "eu", "trace": map[string]any{"id": 1}},
	"sessionextra":    {"extra_body": map[string]any{"chat_id": "chat-1"}, "user": "u-2", "stream": true},
	"promptkey":       {"prompt_cache_key": "pk", "metadata": map[string]any{"session_id": 1}},
	"nomodel":         {"model": nil},
	"numbermodel":     {"model": 7},
	"reasoning":       {"reasoning_effort": "high"},
	"reasoningobj":    {"reasoning": map[string]any{"effort": "none"}, "thinking": map[string]any{"type": "adaptive"}},
	"thinking":        {"thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}},
	"thinkingbudget":  {"thinking_budget": 0, "thinkingLevel": "low"},
	"thinkingconfig":  {"thinking_config": map[string]any{"thinking_budget": 16}},
	"extrareasoning":  {"extra_body": map[string]any{"reasoning_effort": "low", "thinking": "disabled", "generation_config": map[string]any{"thinking_config": map[string]any{"thinkingBudget": 5}}}},
	"websearch":       {"web_search_options": map[string]any{"search_context_size": "high"}},
	"websearchtool":   {"tools": []any{map[string]any{"type": "web_search", "web_search": map[string]any{"enable": true, "search_result": false}}}},
	"websearchshown":  {"tools": []any{map[string]any{"type": "web_search", "web_search": map[string]any{"enable": true, "search_result": true}}}},
	"websearchprev":   {"tools": []any{map[string]any{"type": "web_search_preview", "search_context_size": "low"}}},
	"plugins":         {"plugins": []any{map[string]any{"id": "web", "max_results": 3}}},
	"toolsobject":     {"tools": map[string]any{"type": "web_search"}},
	"forcedkeys":      {"best_of": 2, "use_beam_search": true},
	"toolmarker":      {"tools": []any{map[string]any{"type": "function", "function": map[string]any{"name": "f"}, "cache_control": map[string]any{"type": "ephemeral", "ttl": "1h"}}}},
	"store":           {"store": true, "previous_response_id": "resp_1", "ttl": 60, "metadata": map[string]any{"k": "v"}, "text": map[string]any{"format": map[string]any{"type": "json_object"}}},
	"inputmessages":   {"input": "x", "messages": []any{map[string]any{"role": "user", "content": "y"}}},
	"stringinput":     {"input": "plain text"},
	"withmessagesnil": {"messages": nil},
	"bignumber":       {"seed": json.Number("9007199254740993")},
	"htmltext":        {"metadata": map[string]any{"note": "<a&b>"}},
}

var readRawBodies = []readCase{
	{"rare_escaped_key", "/v1/chat/completions", []byte(`{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"hi"}]}`)},
	{"rare_escaped_nested", "/v1/chat/completions", []byte(`{"model":"gpt-4o","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"hi"}]}`)},
	{"rare_dup", "/v1/chat/completions", []byte(`{"model":"gpt-4o","model":"claude-sonnet-4-5","stream":true,"service_tier":"a","messages":[]}`)},
	{"rare_bad_utf8", "/v1/chat/completions", []byte("{\"model\":\"gpt-4o\",\"messages\":[{\"role\":\"user\",\"content\":\"\xff\"}],\"stream\":true}")},
	{"rare_go_html", "/v1/chat/completions", []byte(`{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"<b>&amp;</b>"}],"user":"<u>"}`)},
	{"layout", "/v1/chat/completions", []byte("{ \"stream\" : true ,\n \"model\":\"gpt-4o\", \"stream_options\" : { \"include_usage\" : true } , \"messages\":[] }")},
	{"invalid_json", "/v1/chat/completions", []byte(`{"model":"gpt-4o",`)},
	{"not_object", "/v1/chat/completions", []byte(`["gpt-4o"]`)},
	{"null", "/v1/chat/completions", []byte(`null`)},
	{"empty", "/v1/chat/completions", nil},
	{"trailing", "/v1/chat/completions", []byte(`{"model":"gpt-4o"} x`)},
}

var readSeeds = []string{
	``, `null`, `[]`, `"x"`, `{`, `{"tools":[}`, `{} trailing`, `{}`,
	`{"model":"m","messages":[{"role":"user","content":"line\nbreak, reasoning and thinking as words"}]}`,
	`{"reasoning_effort":"high"}`, `{"reasoning_effort":"none"}`, `{"reasoning_effort":" Off "}`, `{"reasoning_effort":null}`,
	`{"reasoning":{"effort":"medium"}}`, `{"reasoning":{"effort":null,"type":"enabled"}}`, `{"reasoning":{}}`, `{"reasoning":{"summary":"auto"}}`,
	`{"reasoning":true}`, `{"reasoning":0}`, `{"reasoning":1.5}`, `{"reasoning":[1]}`,
	`{"thinking":{"type":"enabled","budget_tokens":1024}}`, `{"thinking":{"type":"disabled"}}`, `{"thinking":{"type":"adaptive"}}`,
	`{"thinking":{"type":"between_tools"}}`, `{"thinking":{"budget_tokens":0}}`, `{"thinking":{"budget_tokens":"2048"}}`,
	`{"thinking":"enabled"}`, `{"thinking":7}`, `{"thinking":{}}`, `{"thinking":{"type":5}}`,
	`{"thinking_budget":0}`, `{"thinking_budget":"12"}`, `{"thinkingBudget":512}`, `{"thinking_level":"low"}`, `{"thinkingLevel":"none"}`,
	`{"thinking_config":{"thinking_budget":100}}`, `{"thinkingConfig":{"thinkingLevel":"high"}}`, `{"thinking_config":"x"}`,
	`{"extra_body":{"reasoning_effort":"low"}}`, `{"extra_body":{"thinking":{"type":"enabled"}}}`,
	`{"extra_body":{"extra_body":{"thinking":{"type":"disabled"}}}}`,
	`{"extra_body":{"generation_config":{"thinking_config":{"thinking_budget":1}}}}`,
	`{"extra_body":{"generation_config":{"thinkingConfig":{"thinking_level":"off"}}}}`,
	`{"extra_body":"x"}`, `{"extra_body":null,"reasoning_effort":"high"}`,
	`{"reasoning_effort":"none","reasoning":{"effort":"high"},"thinking":{"type":"disabled"}}`,
	`{"reasoning_effort":"low","reasoning_effort":"none"}`,
	`{"reasoning_effort":"high"}`, `{"thinking":{"type":"enabled"}}`, `{"reasoning_effort":"high"}`,
	`{"messages":[{"reasoning_effort":"high","thinking":{"type":"enabled"}}]}`,
	`{"metadata":{"thinking":"enabled"},"reasoning_effort":"none"}`,
	`{"web_search_options":{}}`, `{"web_search_options":{"search_context_size":"high"}}`, `{"web_search_options":null}`,
	`{"web_search_options":"x"}`, `{"web_search_options":{"search_context_size":3}}`,
	`{"tools":[{"type":"web_search"}]}`, `{"tools":[{"type":"web_search_preview","search_context_size":"low"}]}`,
	`{"tools":[{"type":"function","function":{"name":"web_search"}},{"type":"google_search"}]}`,
	`{"tools":[{"type":"function"}]}`, `{"tools":[]}`, `{"tools":null}`, `{"tools":"x"}`, `{"tools":[1]}`, `{"tools":[null]}`,
	`{"tools":[{"type":5}]}`,
	`{"plugins":[{"id":"web"}]}`, `{"plugins":[{"id":"web","search_context_size":"medium"}]}`, `{"plugins":[{"id":"other"}]}`, `{"plugins":{}}`,
	`{"web_search_options":{"search_context_size":"low"},"tools":[{"type":"web_search","search_context_size":"high"}]}`,
	`{"tools":[{"type":"web_search"}],"plugins":"broken"}`,
	`{"Tools":[{"type":"web_search"}]}`, `{"TOOLS":[{"type":"function"}],"tools":[{"type":"web_search"}]}`,
	`{"tools":[{"type":"web_search"}],"Tools":[{"type":"function"}]}`,
	`{"tools":[{"type":"web_search","search_context_size":"high"}],"Tools":[{"search_context_size":"low"}]}`,
	`{"web_search_options":{"search_context_size":"high"},"WEB_SEARCH_OPTIONS":{"x":1}}`,
	`{"Web_Search_Options":{},"web_search_options":null}`,
	`{"tools":[{"type":"web_search"}]}`,
	`{"messages":[{"tools":[{"type":"web_search"}]}]}`,
	`{"tools":[{"type":"web_search"}],"temperature":1e999}`,
	"{\"tools\":[{\"type\":\"web_search\"}],\"x\":\"\xff\"}",
}

var sanitizeSeeds = []string{
	``, `null`, `[]`, `{`, `{"model":"m"`, `{"model":"m"} x`, `{}`,
	`{"model":"m"}`, `{"model":7,"stream":true}`, `{"model":null,"service_tier":"priority"}`, `{"stream":true}`,
	`{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
	`{"model":"m","messages":[],"stream":true}`,
	`{"model":"m","messages":[],"stream":"true"}`, `{"model":"m","messages":[],"stream":false}`, `{"model":"m","messages":[],"stream":null}`,
	`{"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":true}}`,
	`{"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":false}}`,
	`{"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true}}`,
	`{"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":false,"include_usage":true}}`,
	`{"model":"m","messages":[],"stream":true,"stream_options":{ "include_usage" : true }}`,
	`{"model":"m","messages":[],"stream":true,"stream_options":null}`, `{"model":"m","messages":[],"stream":true,"stream_options":"x"}`,
	`{"model":"m","messages":[],"stream":true,"stream_options":[1]}`, `{"model":"m","messages":[],"stream":true,"stream_options":{}}`,
	`{"model":"m","input":"hi","stream":true}`, `{"model":"m","input":[],"messages":[],"stream":true}`,
	`{"model":"m","input":"hi","stream":true,"background":true}`, `{"model":"m","input":"hi","background":false}`,
	`{"model":"m","prompt":"p","background":"transparent"}`,
	`{"model":"m","messages":[],"service_tier":"priority"}`, `{"model":"m","messages":[],"service_tier":""}`, `{"model":"m","messages":[],"service_tier":5}`,
	`{"model":"m","messages":[],"deferred":true,"search_parameters":{"mode":"on"}}`,
	`{"model":"m","messages":[],"extra_body":{"service_tier":"flex","keep":1}}`,
	`{"model":"m","messages":[],"extra_body":{"service_tier":"flex"},"service_tier":"priority","stream":true}`,
	`{"model":"m","messages":[],"extra_body":{"keep":1}}`, `{"model":"m","messages":[],"extra_body":"x"}`, `{"model":"m","messages":[],"extra_body":null}`,
	`{"model":"m","messages":[],"extra_body":{"background":true,"deferred":false}}`,
	`{"model":"m","messages":[],"extra_body":{"litellm_session_id":"e1","chat_id":"c1","session_id":"e2"}}`,
	`{"model":"m","messages":[],"extra_body":{"chat_id":"c1"}}`, `{"model":"m","messages":[],"extra_body":{"session_id":""}}`,
	`{"model":"m","messages":[],"litellm_session_id":"l1","session_id":"s1","prompt_cache_key":"p1"}`,
	`{"model":"m","messages":[],"session_id":"s1"}`, `{"model":"m","messages":[],"session_id":7}`, `{"model":"m","messages":[],"prompt_cache_key":"p1"}`,
	`{"model":"m","messages":[],"metadata":{"session_id":"m1"}}`, `{"model":"m","messages":[],"metadata":"x"}`,
	`{"model":"m","messages":[],"safety_identifier":"sid","user":"u"}`, `{"model":"m","messages":[],"user":"u"}`, `{"model":"m","messages":[],"user":{"id":1}}`,
	`{"model":"m","messages":[],"inference_geo":"eu","trace":{"a":1}}`,
	`{"model":"m","messages":[],"session_id":"a","session_id":"b","stream":true}`,
	`{"model":"first","model":"second","messages":[]}`, `{"model":"first","model":"second","messages":[],"stream":true}`,
	`{"model":"m","messages":[{"content":"a"}],"messages":[{"content":"b"}],"trace":1}`,
	`{"mo\u0064el":"m","messages":[],"str\u0065am":true}`, `{"model":"\u043c\u043e\u0434\u0435\u043b\u044c","messages":[],"session_id":"s"}`,
	"{\n  \"model\": \"m\",\n  \"messages\": [ { \"role\": \"user\", \"content\": \"<b>a & b</b> \\u2028\" } ],\n  \"stream\": true,\n  \"seed\": 12345678901234567890,\n  \"temperature\": 1.0\n}",
	`{"model":"m","messages":[],"stream":true,"big":1e999}`,
	"{\"model\":\"m\",\"messages\":[{\"content\":\"\xff\xfe\"}],\"stream\":true}",
	`{"model":"m","messages":[{"role":"user","content":"service_tier session_id stream_options in text"}],"tools":[{"function":{"parameters":{"properties":{"service_tier":{},"session_id":{}}}}}],"stream":true}`,
}

// readCases returns every base body under every variant and the raw rows.
func readCases(t *testing.T) []readCase {
	t.Helper()
	var cases []readCase
	for _, base := range readBases {
		names := slices.Sorted(maps.Keys(readVariants))
		for _, name := range names {
			var doc map[string]any
			dec := json.NewDecoder(strings.NewReader(base.body))
			dec.UseNumber()
			if err := dec.Decode(&doc); err != nil {
				t.Fatal(err)
			}
			for k, v := range readVariants[name] {
				if k == "model" && v == nil {
					delete(doc, k)
					continue
				}
				doc[k] = v
			}
			body, err := json.Marshal(doc)
			if err != nil {
				t.Fatal(err)
			}
			cases = append(cases, readCase{base.name + "/" + name, base.path, body})
		}
		cases = append(cases, readCase{base.name + "/raw", base.path, []byte(base.body)})
	}
	return append(cases, readRawBodies...)
}

func TestSanitizeBodyMatchesSanitizeAndExtract(t *testing.T) {
	for _, tc := range readCases(t) {
		t.Run(tc.name, func(t *testing.T) {
			checkSanitizeBody(t, tc.path, "application/json", tc.body)
		})
	}
}

func TestSanitizeBodyMatchesOnSeeds(t *testing.T) {
	for _, body := range append(slices.Clone(readSeeds), sanitizeSeeds...) {
		for _, path := range []string{"/v1/chat/completions", "/v1/messages", "/v1/responses"} {
			checkSanitizeBody(t, path, "application/json", []byte(body))
		}
	}
}

func TestWebSearchUsageBodyFoldsNamesAcrossChunks(t *testing.T) {
	keys := []string{`"Tools"`, `"tool\u017f"`, `"TOOLS"`, `"Web_Search_Options"`, `"PLUGINS"`, `"tools"`}
	values := map[string]string{
		`"Web_Search_Options"`: `{"search_context_size":"high"}`,
		`"PLUGINS"`:            `[{"id":"web","search_context_size":"low"}]`,
	}
	for _, key := range keys {
		value, ok := values[key]
		if !ok {
			value = `[{"type":"web_search","search_context_size":"medium"}]`
		}
		for pad := foldScanChunk - 160; pad < foldScanChunk+16; pad++ {
			body := []byte(`{"model":"gpt-4o","x":"` + strings.Repeat("a", pad) + `",` + key + `:` + value + `}`)
			b := reqbody.FromBytes(body, nil)
			if pad%2 == 1 {
				if err := b.Set("stream_options", []byte(`{"include_usage":true}`)); err != nil {
					t.Fatal(err)
				}
			}
			gotOK, gotSize := webSearchUsageBody(b, "application/json")
			wantOK, wantSize := extractWebSearchRequestUsage(b.Bytes(), "application/json")
			if gotOK != wantOK || gotSize != wantSize {
				t.Fatalf("key %s pad %d: webSearchUsageBody = (%v, %q), want (%v, %q)", key, pad, gotOK, gotSize, wantOK, wantSize)
			}
			if !wantOK {
				t.Fatalf("key %s pad %d: fixture finds no web search", key, pad)
			}
		}
	}
}

func TestFoldsToMatchesEqualFold(t *testing.T) {
	for _, want := range append(slices.Clone(webSearchRequestFields), "kk") {
		inputs := []string{want, strings.ToUpper(want), "", want + "s", want[1:], "x" + want[1:], strings.ReplaceAll(want, "_", "-")}
		for i := range want {
			inputs = append(inputs, want[:i]+strings.ToUpper(want[i:i+1])+want[i+1:])
		}
		inputs = append(inputs, strings.ReplaceAll(want, "s", "\u017f"), strings.ReplaceAll(want, "k", "\u212a"),
			strings.ReplaceAll(want, "s", "\u00df"), strings.ReplaceAll(want, "i", "\u0131"), strings.ReplaceAll(want, "i", "\u0130"))
		for _, in := range inputs {
			if got, exp := foldsTo([]byte(in), want), strings.EqualFold(in, want); got != exp {
				t.Fatalf("foldsTo(%q, %q) = %v, want %v", in, want, got, exp)
			}
		}
	}
}

func TestSanitizeBodyMultipart(t *testing.T) {
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	for _, field := range [][2]string{{"model", "gpt-4o"}, {"service_tier", "priority"}, {"extra_body", `{"deferred":true,"x":1}`}, {"session_id", "s"}, {"user", "u"}} {
		if err := w.WriteField(field[0], field[1]); err != nil {
			t.Fatal(err)
		}
	}
	part, err := w.CreateFormFile("file", "a.wav")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = part.Write([]byte("RIFF"))
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	checkSanitizeBody(t, "/v1/audio/transcriptions", w.FormDataContentType(), buf.Bytes())
	checkSanitizeBody(t, "/v1/audio/transcriptions", "multipart/form-data", buf.Bytes())
	checkSanitizeBody(t, "/v1/audio/transcriptions", "multipart/form-data; boundary=", buf.Bytes())
}

// checkSanitizeBody compares sanitizeBody and the Body readers that follow it with their []byte counterparts on the bytes a view holds.
func checkSanitizeBody(t *testing.T, path, contentType string, body []byte) {
	t.Helper()
	isMessages := path == "/v1/messages"
	b := reqbody.FromBytes(bytes.Clone(body), nil)
	in := bytes.Clone(b.Bytes())
	want, wantErr := sanitizeAndExtractRequestBody(bytes.Clone(in), contentType, isMessages)
	got, gotErr := sanitizeBody(b, contentType, isMessages)
	if (wantErr != nil) != (gotErr != nil) {
		t.Fatalf("error = %v, want %v", gotErr, wantErr)
	}
	if wantErr != nil {
		return
	}
	out := b.Bytes()
	if !sameJSON(want.Body, out) {
		t.Fatalf("body = %s\nwant %s", out, want.Body)
	}
	if got.Changed != want.Changed {
		unchanged := !got.Changed && bytes.Equal(out, in) && !got.Streaming
		canonical := got.Changed && b.Anomaly() != 0 && !want.Changed
		if !unchanged && !canonical {
			t.Fatalf("Changed = %v, want %v", got.Changed, want.Changed)
		}
	}
	got.Body, want.Body, got.Changed, want.Changed = nil, nil, false, false
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("result = %+v\nwant %+v", got, want)
	}
	checkBodyReaders(t, path, contentType, b)
}

// checkBodyReaders compares the Body readers on b with their []byte counterparts on b's bytes.
func checkBodyReaders(t *testing.T, path, contentType string, b *reqbody.Body) {
	t.Helper()
	data := b.Bytes()
	if strings.HasPrefix(contentType, "multipart/") {
		return
	}
	var probe any
	if b.Valid() && json.Unmarshal(data, &probe) != nil {
		return
	}
	check := func(name string, got, want any) {
		t.Helper()
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s = %#v, want %#v", name, got, want)
		}
	}
	r1, r2, r3 := requestReasoningDetailsBody(b)
	w1, w2, w3 := requestReasoningDetails(data)
	check("requestReasoningDetailsBody", []any{r1, r2, r3}, []any{w1, w2, w3})
	check("isResponsesBody", isResponsesBody(path, b), strings.Contains(path, "/responses") && responses.IsResponsesAPI(data))
	s1, s2 := webSearchUsageBody(b, contentType)
	e1, e2 := extractWebSearchRequestUsage(data, contentType)
	check("webSearchUsageBody", []any{s1, s2}, []any{e1, e2})
	check("webSearchHiddenBody", webSearchHiddenBody(b), openai.WebSearchResultsHidden(data))
	check("forcedStreamKeysBody", forcedStreamKeysBody(b), forcedStreamHasKeys(data))
	check("streamUsageRequestedBody", streamUsageRequestedBody(b), clientRequestedStreamUsage(data))
	check("CountCacheMarkersBody", anthropicconv.CountCacheMarkersBody(b), anthropicconv.CountCacheMarkers(data))
	_, outcome := anthropicconv.InjectCacheControlOutcome(data)
	check("ClientSuppliedCacheControlBody", anthropicconv.ClientSuppliedCacheControlBody(b), outcome == anthropicconv.CacheControlClientSupplied)
	check("ExtractResponsesMetadataBody", responses.ExtractResponsesMetadataBody(b), responses.ExtractResponsesMetadata(data))
	check("InputArrayBody", string(responses.InputArrayBody(b)), string(responses.ExtractInputArray(data)))
}

// sameJSON reports whether a and b are the same bytes or decode to the same value with UseNumber.
func sameJSON(a, b []byte) bool {
	if bytes.Equal(a, b) {
		return true
	}
	decode := func(data []byte) (any, error) {
		dec := json.NewDecoder(bytes.NewReader(data))
		dec.UseNumber()
		var v any
		err := dec.Decode(&v)
		return v, err
	}
	va, errA := decode(a)
	vb, errB := decode(b)
	return errA == nil && errB == nil && reflect.DeepEqual(va, vb)
}

func FuzzSanitizeBody(f *testing.F) {
	for _, tc := range readRawBodies {
		f.Add(tc.body, false)
	}
	for _, body := range append(slices.Clone(readSeeds), sanitizeSeeds...) {
		f.Add([]byte(body), false)
		f.Add([]byte(body), true)
	}
	for _, base := range readBases {
		f.Add([]byte(base.body), base.path == "/v1/messages")
	}
	f.Fuzz(func(t *testing.T, body []byte, isMessages bool) {
		path := "/v1/chat/completions"
		if isMessages {
			path = "/v1/messages"
		}
		checkSanitizeBody(t, path, "application/json", body)
	})
}

// TestBodyReaderNeedlesSeeEscapedNames checks that every Contains guard of the Body readers finds its needle in a canonicalized body.
func TestBodyReaderNeedlesSeeEscapedNames(t *testing.T) {
	for _, needle := range []string{`"cache_control"`, `"web_search"`, string(forcedStreamBestOfKey), string(forcedStreamBeamSearchKey), `"developer"`, `"thought_signature"`} {
		name := strings.Trim(needle, `"`)
		escaped := fmt.Sprintf(`\u%04x`, name[0]) + name[1:]
		for _, body := range []string{
			`{"model":"gpt-4o","` + escaped + `":1}`,
			`{"model":"gpt-4o","messages":[{"role":"user","content":[{"` + escaped + `":{"type":"ephemeral"}}]}]}`,
			`{"model":"gpt-4o","tools":[{"type":"` + escaped + `"}]}`,
		} {
			b := reqbody.FromBytes([]byte(body), nil)
			if !b.Contains(needle) {
				t.Fatalf("Contains(%s) is false for %s", needle, body)
			}
		}
	}
}
