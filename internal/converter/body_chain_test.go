package converter

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"reflect"
	"regexp"
	"testing"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

var chainSeeds = []string{
	``, `null`, `[]`, `{`, `{"tools":[}`, `{} x`, `{}`,
	`{"model":"test-gpt","messages":[{"role":"user","content":"hi"}]}`,
	"{\n \"model\" : \"test-gpt\",\n \"messages\" : [ { \"role\" : \"developer\", \"content\" : \"<be> & brief\" }, { \"role\": \"user\", \"content\": \"a developer asks\" } ],\n \"seed\": 12345678901234567890, \"temperature\": 1.0 }",
	`{"model":"test-gpt","messages":[],"cache_salt":"s","litellm_provider":"x","stream_options":{"include_usage":true,"continuous_usage_stats":true},"plugins":[{"id":"web"}],"provider":{"order":["a"]},"chat_template_kwargs":{"enable_thinking":false},"repetition_penalty":1.1,"length_penalty":0.5,"response_format":{"type":"json_object"}}`,
	`{"model":"test-gpt","messages":[],"stream_options":{"include_usage":true}}`, `{"model":"test-gpt","messages":[],"stream_options": { "include_usage" : true } }`,
	`{"model":"test-gpt","messages":[],"stream_options":null}`, `{"model":"test-gpt","messages":[],"stream_options":"x","stream_options":{"a":1}}`,
	`{"model":"test-gpt","messages":[{"content":"\"stream_options\" \"cache_salt\" \"tools\" \"plugins\" \"web_search\" \"document\" in text"}]}`,
	`{"model":"test-gpt","messages":[],"tools":[]}`, `{"model":"test-gpt","messages":[],"tools":[],"tool_choice":"auto","parallel_tool_calls":true}`,
	`{"model":"test-gpt","messages":[],"tools":null,"tool_choice":"auto"}`, `{"model":"test-gpt","messages":[],"tools":"x"}`, `{"model":"test-gpt","messages":[],"tools":{}}`,
	`{"model":"test-gpt","messages":[],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"auto"}`,
	`{"model":"test-gpt","messages":[],"tools":[{"type":"function","function":{"name":"f"}},{"type":"web_search"},{"type":"web_search_preview","search_context_size":"high","user_location":{"type":"approximate"}},{"type":"computer_use"},"str",{"notype":1}]}`,
	`{"model":"openai/gpt-4o-search-preview","messages":[],"tools":[{"type":"function","function":{"name":"f"}},{"type":"web_search","search_context_size":"low"},{"type":"web_search_preview","search_context_size":"high","user_location":{"type":"approximate"}},{"type":"code_execution"}],"tool_choice":{"type":"web_search"}}`,
	`{"model":"openai/gpt-4o-search-preview","messages":[],"tools":[{"type":"web_search","search_context_size":"low"}],"web_search_options":{"user_location":{"x":1}},"tool_choice":{"type":"function","function":{"name":"f"}}}`,
	`{"model":"openai/gpt-4o-search-preview","messages":[],"tools":[{"type":"web_search"}],"web_search_options":"notobj"}`,
	`{"model":"test-model","messages":[],"tools":[{"type":"web_search"},{"type":"bash"}],"tool_choice":{"type":"web_search_preview"}}`,
	`{"model":"test-model","messages":[],"tools":[{"type":"text_editor"}],"tool_choice":{"type":"text_editor"}}`,
	`{"model":"test-gpt","messages":[],"tool_choice":{"type":"computer_use"}}`, `{"model":"test-gpt","messages":[],"tool_choice":{"type":"function"}}`, `{"model":"test-gpt","messages":[],"tool_choice":"required"}`,
	`{"model":7,"messages":[],"tools":[{"type":"web_search"}]}`, `{"messages":[],"tools":[{"type":"mcp"}],"tool_choice":{"type":"mcp"}}`,
	`{"model":"test-gpt","messages":[],"tools":[{"type":"function"}],"tools":[{"type":"computer_use"}],"cache_salt":1,"cache_salt":2}`,
	"{\"model\":\"test-gpt\",\"messages\":[{\"role\":\"developer\",\"content\":\"\xff\xfe\"}],\"tools\":[{\"type\":\"bash\"}],\"cache_salt\":\"x\"}",
	`{"model":"test-model","messages":[],"tools":[{"type":"web_search","web_search":{"enable":true}},{"type":"web_search","web_search":{"search_result":true}},{"type":"web_search","web_search":{"search_result":"TRUE"}},{"type":"web_search","web_search":null},{"type":"function","function":{"name":"web_search"}}]}`,
	`{"model":"test-model","messages":[{"role":"user","content":"\"web_search\""}],"tools":[{"type":"function","function":{"name":"f"}}]}`,
	`{"model":"test-gpt","messages":[{"role":"user","content":[{"type":"text","text":"read"},{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0x"},"cache_control":{"type":"ephemeral"}}]},{"role":"user","content":"plain"}]}`,
	`{"model":"test-gpt","messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"!!"}}]}]}`,
	`{"model":"test-gpt","messages":[{"role":"tool","content":[{"type":"document","source":{}}]},{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0x"}}]}]}`,
	`{"model":"test-gpt","messages":[{"role":"user","content":"a \"document\" mention"}],"note":"document"}`,
	`{"model":"test-claude-sonnet-5-5","messages":[],"reasoning_effort":"none"}`, `{"model":"test-model","messages":[],"reasoning":{"effort":"none"},"reasoning_effort":"high"}`,
	`{"messages":[],"reasoning_effort":"none","thinking":{"type":"enabled"}}`, `{"messages":[],"reasoning":{"effort":"off"}}`, `{"messages":[],"reasoning":"none"}`,
	`{"messages":[],"reasoning_effort":"low"}`, `{"messages":[],"reasoning":{"effort":""},"reasoning_effort":"disabled"}`,
	`{"model":"test-claude","max_tokens":10,"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"cache_salt":"s","plugins":[1],"provider":"p","anthropic_beta":["x"]}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[{"type":"web_search"},{"type":"code_interpreter"}],"stream_options":{"include_usage":true,"x":1},"cache_salt":"s","reasoning":{"effort":"none"}}`,
}

var chainConfigs = []struct {
	name   string
	pt     config.ProviderType
	mode   RequestMode
	bridge bool
}{
	{"openai-chat-stream", config.ProviderTypeOpenAI, RequestMode{IsStreaming: true, ModelID: "test-gpt"}, false},
	{"openai-chat", config.ProviderTypeOpenAI, RequestMode{ModelID: "test-gpt"}, false},
	{"openai-chat-thinks", config.ProviderTypeOpenAI, RequestMode{IsStreaming: true, ModelID: "test-claude-sonnet-5-5"}, false},
	{"vllm-chat-stream", config.ProviderTypeOpenAI, RequestMode{IsStreaming: true, ModelID: "test-gpt", IsVLLM: true}, false},
	{"air-chat-stream", config.ProviderTypeAIR, RequestMode{IsStreaming: true, ModelID: "test-gpt"}, false},
	{"proxy-chat-thinks", config.ProviderTypeProxy, RequestMode{ModelID: "test-claude-haiku-5-5"}, false},
	{"openai-responses", config.ProviderTypeOpenAI, RequestMode{IsResponsesAPI: true, IsStreaming: true, ModelID: "openai/gpt-5"}, false},
	{"air-responses", config.ProviderTypeAIR, RequestMode{IsResponsesAPI: true, ModelID: "test-gpt"}, false},
	{"anthropic-messages", config.ProviderTypeAnthropic, RequestMode{MessagesPassthrough: true, IsStreaming: true, ModelID: "test-claude-sonnet-5-5"}, false},
	{"cometapi-messages", config.ProviderTypeCometAPI, RequestMode{MessagesPassthrough: true, ModelID: "test-claude"}, false},
	{"anthropic-convert", config.ProviderTypeAnthropic, RequestMode{ModelID: "test-claude-sonnet-4-5"}, true},
	{"anthropic-image", config.ProviderTypeAnthropic, RequestMode{IsImageGeneration: true, MessagesPassthrough: true}, true},
	{"gemini-convert", config.ProviderTypeGemini, RequestMode{IsStreaming: true, ModelID: "test-gemini"}, true},
	{"bedrock-chat", config.ProviderTypeBedrock, RequestMode{IsStreaming: true, ModelID: "test-model"}, true},
	{"openai-embeddings", config.ProviderTypeOpenAI, RequestMode{IsEmbeddings: true, ModelID: "test-embed"}, true},
	{"systemone-openai", config.ProviderTypeOpenAI, RequestMode{IsSystemOne: true}, false},
	{"systemone-anthropic", config.ProviderTypeAnthropic, RequestMode{IsSystemOne: true}, false},
}

var allBodyRules = map[string]bodyRule{
	"ConvertWebSearchTools":                convertWebSearchToolsRule,
	"ForceWebSearchResults":                forceWebSearchResultsRule,
	"ConvertDocumentParts":                 convertDocumentPartsRule,
	"StripCacheSalt":                       stripCacheSaltRule,
	"RebuildStreamOptionsIncludeUsageOnly": rebuildStreamOptionsRule,
	"StripOpenRouterOnlyFields":            stripOpenRouterOnlyFieldsRule,
	"StripVLLMOnlySamplingParams":          stripVLLMOnlySamplingParamsRule,
	"SetThinkingDisabled":                  setThinkingDisabledRule,
	"StripStreamOptions":                   stripStreamOptionsRule,
}

func TestRequestFromBodyMatchesRequestFrom(t *testing.T) {
	for _, cfg := range chainConfigs {
		for _, seed := range chainSeeds {
			in := bytes.Clone(reqbody.FromBytes([]byte(seed), nil).Bytes())
			b := reqbody.FromBytes(bytes.Clone(in), nil)
			assertChainMatches(t, cfg.name, cfg.pt, cfg.mode, b, in, false)
			if edited := reqbody.FromBytes(bytes.Clone(in), nil); edited.Valid() && edited.SetString("model", "test-edited") == nil {
				ref := bytes.Clone(edited.Clone().Bytes())
				assertChainMatches(t, cfg.name+"/edited", cfg.pt, cfg.mode, edited, ref, !cfg.bridge)
			}
		}
	}
}

func assertChainMatches(t *testing.T, name string, pt config.ProviderType, mode RequestMode, b *reqbody.Body, in []byte, noFlatten bool) {
	t.Helper()
	want, wantErr := New(pt, mode).RequestFrom(bytes.Clone(in))
	before := reqbody.Flattens()
	view, gotErr := New(pt, mode).RequestFromBody(b)
	if noFlatten {
		if n := reqbody.Flattens() - before; n != 0 {
			t.Fatalf("%s: RequestFromBody flattened %d times\n for %.400q", name, n, in)
		}
	}
	if chainErrText(gotErr) != chainErrText(wantErr) {
		t.Fatalf("%s: error %v, RequestFrom %v\n for %.400q", name, gotErr, wantErr, in)
	}
	if wantErr != nil {
		return
	}
	got := view.Bytes()
	if chainJSONClass(want, got) == 'X' {
		t.Fatalf("%s\n got %.600q\nwant %.600q\n for %.400q", name, got, want, in)
	}
	if !bytes.Equal(b.Bytes(), in) {
		t.Fatalf("%s: RequestFromBody changed its input view\n now %.400q\n was %.400q", name, b.Bytes(), in)
	}
	if view == b && chainJSONClass(in, want) == 'X' {
		t.Fatalf("%s: RequestFromBody kept the body RequestFrom changes\nwant %.600q\n for %.400q", name, want, in)
	}
}

func FuzzRequestFromBody(f *testing.F) {
	for _, seed := range chainSeeds {
		f.Add([]byte(seed))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		var raw map[string]json.RawMessage
		var full map[string]any
		if json.Unmarshal(body, &raw) == nil && json.Unmarshal(body, &full) != nil {
			t.Skip()
		}
		in := bytes.Clone(reqbody.FromBytes(bytes.Clone(body), nil).Bytes())
		for _, cfg := range chainConfigs {
			if cfg.bridge {
				continue
			}
			assertChainMatches(t, cfg.name, cfg.pt, cfg.mode, reqbody.FromBytes(bytes.Clone(in), nil), in, false)
			if edited := reqbody.FromBytes(bytes.Clone(in), nil); edited.Valid() && edited.SetString("model", "test-edited") == nil {
				ref := bytes.Clone(edited.Clone().Bytes())
				assertChainMatches(t, cfg.name+"/edited", cfg.pt, cfg.mode, edited, ref, true)
			}
		}
	})
}

// A rule whose guard is false leaves its fields as they are.
func TestBodyRuleGuards(t *testing.T) {
	for name, rule := range allBodyRules {
		for _, seed := range chainSeeds {
			in := bytes.Clone(reqbody.FromBytes([]byte(seed), nil).Bytes())
			b := reqbody.FromBytes(bytes.Clone(in), nil)
			if !b.Valid() || rule.when(b) {
				continue
			}
			out, err := rule.apply(bytes.Clone(in))
			if err != nil {
				t.Fatalf("%s with a false guard: %v\n for %.400q", name, err, in)
			}
			if chainJSONClass(in, out) == 'X' {
				t.Fatalf("%s with a false guard changed the body\n out %.600q\n for %.400q", name, out, in)
			}
		}
	}
}

func TestBodyChainGuardNeedles(t *testing.T) {
	ident := regexp.MustCompile(`^"?[0-9A-Za-z_]+"?$`)
	for _, needle := range []string{webSearchNeedle, documentNeedle} {
		if !ident.MatchString(needle) {
			t.Errorf("guard needle %q is not an identifier", needle)
		}
	}
}

func TestRequestFromBodyKeepsUnchangedBody(t *testing.T) {
	b := reqbody.FromBytes([]byte(`{"model":"test-gpt","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"tools":[{"type":"function","function":{"name":"f"}}]}`), nil)
	if err := b.SetString("model", "test-real"); err != nil {
		t.Fatal(err)
	}
	before := reqbody.Flattens()
	view, err := New(config.ProviderTypeOpenAI, RequestMode{IsStreaming: true, ModelID: "test-real"}).RequestFromBody(b)
	if err != nil {
		t.Fatal(err)
	}
	if view != b {
		t.Fatal("RequestFromBody returned a new view for a body it does not change")
	}
	if n := reqbody.Flattens() - before; n != 0 {
		t.Fatalf("RequestFromBody flattened %d times", n)
	}
}

func chainErrText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// chainJSONClass is S for equal bytes, L for equal JSON, N for JSON equal up to float64 rounding, X otherwise.
func chainJSONClass(want, got []byte) byte {
	switch {
	case bytes.Equal(want, got):
		return 'S'
	case utf8.Valid(want) != utf8.Valid(got):
		return 'X'
	case chainSameJSON(want, got, true):
		return 'L'
	case chainSameJSON(want, got, false):
		return 'N'
	}
	return 'X'
}

func chainSameJSON(a, b []byte, useNumber bool) bool {
	av, aerr := chainDecode(a, useNumber)
	bv, berr := chainDecode(b, useNumber)
	return aerr == nil && berr == nil && reflect.DeepEqual(av, bv)
}

func chainDecode(data []byte, useNumber bool) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	if useNumber {
		dec.UseNumber()
	}
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("trailing data")
	}
	return v, nil
}
