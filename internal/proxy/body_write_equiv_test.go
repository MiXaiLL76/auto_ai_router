package proxy

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

type writeBody struct {
	name string
	kind string // chat | messages | responses
	body []byte
}

// writeRow pairs a Body editor with its []byte counterpart.
type writeRow struct {
	name      string
	kinds     []string
	allowN    bool
	noFlatten bool
	bytesFn   func(body []byte) ([]byte, string)
	bodyFn    func(b *reqbody.Body) (*reqbody.Body, string)
}

var writeChatSeeds = []string{
	``, `null`, `[]`, `{`, `{} x`, `{}`,
	`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}]}`,
	`{"model":"gpt-4o","messages":[],"tools":[]}`, `{"model":"gpt-4o","messages":[],"tools":[ ],"tool_choice":"auto","parallel_tool_calls":true}`,
	`{"model":"gpt-4o","messages":[],"tools":"x","tool_choice":"auto"}`, `{"model":"gpt-4o","messages":[],"tools":null,"parallel_tool_calls":false}`,
	`{"model":"gpt-4o","messages":[],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"auto"}`,
	`{"model":"gpt-4o","messages":[],"max_tokens":100,"temperature":0.5,"top_p":1,"logprobs":true,"top_logprobs":3,"presence_penalty":0,"frequency_penalty":0}`,
	`{"model":"gpt-4o","messages":[],"max_tokens":100,"max_completion_tokens":200,"reasoning_effort":"none"}`,
	`{"model":"gpt-4o","messages":[],"max_tokens":100,"temperature":0.5,"reasoning_effort":"low"}`,
	`{"model":"gpt-4o","messages":[],"temperature":0.5,"reasoning":{"effort":"high"}}`, `{"model":"gpt-4o","messages":[],"temperature":0.5,"reasoning":"x","reasoning_effort":null}`,
	`{"model":"gpt-4o","messages":[],"reasoning_effort":"none","chat_template_kwargs":{"reasoning_effort":"low","x":1},"reasoning":{"effort":"none","summary":"auto"}}`,
	`{"model":"gpt-4o","messages":[],"reasoning_effort":"High","chat_template_kwargs":"x","reasoning":{"effort":7}}`,
	`{"model":"gpt-4o","messages":[{"role":"user","content":"effort"}],"max_output_tokens":5}`,
	`{"model":"gpt-4o","messages":[],"stream":true}`, `{"model":"gpt-4o","messages":[],"stream":false,"stream_options":{"include_usage":false,"continuous_usage_stats":false,"x":"<y>"}}`,
	`{"model":"gpt-4o","messages":[],"stream":"yes","stream_options":null}`, `{"model":"gpt-4o","messages":[],"stream_options":"x"}`,
	`{"model":"gpt-4o","messages":[],"stream":true,"stream_options":{"include_usage":true}}`,
	`{"model":"gpt-4o","messages":[],"temperature":0.1,"chat_template_kwargs":{"enable_thinking":true},"top_k":null,"service_tier":"auto"}`,
	"{\n \"model\" : \"gpt-4o\" , \"messages\" : [ { \"role\" : \"user\" , \"content\" : \"<a> & b\" } ] ,\n \"seed\" : 12345678901234567890 , \"temperature\" : 1.0 , \"max_tokens\" : 10 , \"stream_options\" : { \"include_usage\" : true } }",
	`{"model":"gpt-4o","messages":[],"tools":[],"tools":[{"type":"function"}],"temperature":1,"temperature":2}`,
	"{\"model\":\"gpt-4o\",\"messages\":[{\"role\":\"user\",\"content\":\"\xff\xfe\"}],\"tools\":[],\"temperature\":0.3}",
	`{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"text","text":"read"},{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0x"}}]}],"cache_salt":"s","plugins":[1],"provider":"p","repetition_penalty":1.1}`,
	`{"model":"gpt-4o","messages":[],"tools":[{"type":"function","function":{"name":"f"}},{"type":"web_search"},{"type":"computer_use"}],"tool_choice":{"type":"computer_use"}}`,
}

var writeMessagesSeeds = []string{
	``, `null`, `{}`, `{"model":"m"}`,
	`{"messages":[]}`, `{"messages":null}`, `{"messages":"x"}`, `{"messages":[],"system":null}`, `{"messages":[],"system":""}`,
	`{"messages":[],"system":"You are helpful."}`, `{"messages":[],"system":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}`,
	`{"system":"s","messages":[{"role":"user","content":"u1"},{"role":"assistant","content":"a1"},{"role":"user","content":"u2"}]}`,
	`{"messages":[{"role":"system","content":"sys"},{"role":"developer","content":[{"type":"text","text":"dev"}]},{"role":"user","content":"u1"},{"role":"assistant","content":"a"},{"role":"user","content":"u3"}]}`,
	`{"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"ephemeral"}}]},{"role":"user","content":"b"},{"role":"user","content":"c"}]}`,
	`{"messages":[{"role":"tool","tool_call_id":"t","content":"r","cache_control":{"type":"ephemeral","ttl":"1h"}},{"role":"user","content":"b"},{"role":"user","content":"c"}]}`,
	`{"system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"b"},{"role":"user","content":"c"}]}`,
	`{"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":"other"}},{"cache_control":null},{"cache_control":"ephemeral"},{"cache_control":{}}]},{"role":"user","content":"b"},{"role":"user","content":"c"}]}`,
	`{"tools":[{"name":"t","cache_control":{"type":"ephemeral"}}],"system":"s","messages":[{"role":"user","content":"the text cache_control"},{"role":"user","content":"c"}]}`,
	"{\n \"system\" : [ { \"type\" : \"text\" , \"text\" : \"<s> & s\" } ] ,\n \"messages\" : [ { \"role\" : \"user\" , \"content\" : \"u1\" } , { \"role\" : \"user\" , \"content\" : \"u2\" } ] ,\n \"max_tokens\" : 1024 , \"seed\" : 12345678901234567890 }",
	`{"model":"m","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":2000},"temperature":0.3,"top_p":0.9,"top_k":40,"anthropic_beta":["a","b"],"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"cache_salt":"s"}`,
	`{"model":"m","max_tokens":64000,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"anthropic_beta":"single","messages":[]}`,
	`{"model":"m","max_tokens":1024,"thinking":{"type":"disabled"},"tools":[{"name":"t"}],"tool_choice":{"type":"any"},"messages":[]}`,
}

var writeResponsesSeeds = []string{
	`{"model":"openai/gpt-5","input":"hi","temperature":0.2,"top_p":0.5,"top_logprobs":2,"include":["message.output_text.logprobs","reasoning.encrypted_content"]}`,
	`{"model":"openai/gpt-5","input":"hi","reasoning":{"effort":"none"},"temperature":0.2,"include":["message.output_text.logprobs"]}`,
	`{"model":"openai/gpt-5","input":"hi","tools":[],"tool_choice":"auto","reasoning":{"effort":"low"},"store":true,"metadata":{"a":"b"}}`,
	`{"model":"openai/gpt-5","input":[{"type":"reasoning","encrypted_content":"e"},{"type":"compaction","encrypted_content":"c"}],"max_output_tokens":10,"previous_response_id":"resp_1"}`,
	`{"model":"openai/gpt-5","input":"hi","include":"x","stream":true}`,
}

func writeSeedBodies() []writeBody {
	var out []writeBody
	for kind, seeds := range map[string][]string{"chat": writeChatSeeds, "messages": writeMessagesSeeds, "responses": writeResponsesSeeds} {
		for i, s := range seeds {
			out = append(out, writeBody{name: fmt.Sprintf("seed-%s-%d", kind, i), kind: kind, body: []byte(s)})
		}
	}
	return out
}

// writeCorpus returns the request body kept in the repo plus the bodies under $AIR_BODY_CORPUS.
func writeCorpus(tb testing.TB) []writeBody {
	var out []writeBody
	if f, err := os.Open(filepath.Join("..", "reqbody", "testdata", "agent300k-openai.json.gz")); err == nil {
		zr, err := gzip.NewReader(f)
		if err != nil {
			tb.Fatal(err)
		}
		body, err := io.ReadAll(zr)
		_ = f.Close()
		if err != nil {
			tb.Fatal(err)
		}
		out = append(out, writeBody{name: "testdata-agent300k-openai", kind: "chat", body: body})
	}
	dir := os.Getenv("AIR_BODY_CORPUS")
	if dir == "" {
		return out
	}
	files, err := filepath.Glob(filepath.Join(dir, "*.json"))
	if err != nil {
		tb.Fatal(err)
	}
	for _, file := range files {
		body, err := os.ReadFile(file)
		if err != nil {
			tb.Fatal(err)
		}
		name := strings.TrimSuffix(filepath.Base(file), ".json")
		kind := "chat"
		switch {
		case strings.Contains(name, "messages"):
			kind = "messages"
		case strings.Contains(name, "responses"):
			kind = "responses"
		}
		out = append(out, writeBody{name: name, kind: kind, body: body})
	}
	return out
}

// writeVariants derives bodies that reach the optional branches of the Body editors; the first is the body itself.
func writeVariants(tb testing.TB, c writeBody) []writeBody {
	out := []writeBody{c}
	edit := func(suffix string, fn func(m map[string]any)) {
		var m map[string]any
		if err := json.Unmarshal(c.body, &m); err != nil {
			tb.Fatal(err)
		}
		fn(m)
		b, err := json.Marshal(m)
		if err != nil {
			tb.Fatal(err)
		}
		out = append(out, writeBody{name: c.name + "+" + suffix, kind: c.kind, body: b})
	}
	edit("nostream", func(m map[string]any) { delete(m, "stream"); delete(m, "stream_options") })
	edit("notools", func(m map[string]any) {
		m["tools"] = []any{}
		m["tool_choice"] = "auto"
		m["parallel_tool_calls"] = true
	})
	switch c.kind {
	case "chat":
		edit("usageopts", func(m map[string]any) {
			m["stream"] = true
			m["stream_options"] = map[string]any{"include_usage": false, "continuous_usage_stats": true}
		})
		edit("websearch", func(m map[string]any) {
			m["web_search_options"] = map[string]any{"search_context_size": "high"}
			tools, _ := m["tools"].([]any)
			m["tools"] = append(tools, map[string]any{"type": "web_search_preview"}, map[string]any{"type": "computer_use"},
				map[string]any{"type": "web_search", "web_search": map[string]any{"enable": true}})
		})
		edit("params", func(m map[string]any) {
			m["max_tokens"], m["temperature"], m["top_p"], m["logprobs"], m["top_logprobs"] = 123, 0.2, 0.5, true, 2
			m["reasoning_effort"] = "none"
			m["chat_template_kwargs"] = map[string]any{"reasoning_effort": "low"}
			m["seed"] = 12345678901234567890.0
		})
		edit("extras", func(m map[string]any) {
			m["cache_salt"], m["litellm_provider"], m["plugins"], m["provider"] = "s", "p", []any{map[string]any{"id": "web"}}, map[string]any{"order": []any{"a"}}
			m["repetition_penalty"], m["length_penalty"] = 1.1, 0.5
			m["reasoning"] = map[string]any{"effort": "off"}
		})
		edit("document", func(m map[string]any) {
			msgs, _ := m["messages"].([]any)
			m["messages"] = append(msgs, map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "see the file"},
				map[string]any{"type": "document", "source": map[string]any{"type": "base64", "media_type": "application/pdf", "data": "JVBERi0x"}},
			}})
		})
	case "messages":
		edit("nomarkers", func(m map[string]any) {
			b, _ := json.Marshal(m)
			b = bytes.ReplaceAll(b, []byte(`"cache_control"`), []byte(`"cache_note"`))
			clear(m)
			_ = json.Unmarshal(b, &m)
		})
		edit("thinking", func(m map[string]any) {
			m["system"] = "You are helpful."
			m["thinking"] = map[string]any{"type": "enabled", "budget_tokens": 8000}
			m["temperature"], m["top_p"], m["top_k"], m["max_tokens"] = 0.4, 0.9, 40, 16000
			m["output_config"] = map[string]any{"format": map[string]any{"type": "text"}}
			m["anthropic_beta"] = []any{"x-beta", " x-beta ", ""}
			m["cache_salt"], m["stream_options"] = "s", map[string]any{"include_usage": true}
		})
	case "responses":
		edit("store", func(m map[string]any) {
			m["store"], m["metadata"], m["ttl"], m["previous_response_id"] = true, map[string]any{"k": "v"}, 60, "resp_1"
			m["temperature"], m["top_p"], m["top_logprobs"] = 0.2, 0.5, 2
			m["include"] = []any{"message.output_text.logprobs"}
		})
		edit("shapes", func(m map[string]any) {
			in, _ := m["input"].([]any)
			m["input"] = append(in,
				map[string]any{"type": "compaction", "id": "cmp_1", "encrypted_content": "summary text"},
				map[string]any{"type": "reasoning", "id": "rs_x", "content": []any{map[string]any{"type": "reasoning_text", "text": "thought"}}},
				map[string]any{"type": "reasoning", "id": "rs_y", "encrypted_content": "enc"},
			)
			m["instructions"] = []any{map[string]any{"role": "system", "content": "be brief"}, map[string]any{"role": "developer", "content": "really"}}
			m["reasoning"] = map[string]any{"effort": "none"}
			m["tools"] = []any{map[string]any{"type": "function", "function": map[string]any{"name": "nested", "parameters": map[string]any{"type": "object"}}}, map[string]any{"type": "web_search"}}
		})
		edit("stringinput", func(m map[string]any) { m["input"] = "just a question" })
		edit("objectinput", func(m map[string]any) { m["input"] = map[string]any{"role": "user", "content": "single"} })
	}
	return out
}

func newWriteProxy() *Proxy {
	cred := config.CredentialConfig{Name: "test-cred", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "https://upstream.example", RPM: 100}
	prx := NewTestProxyBuilder().WithCredentials(cred).Build()
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "openai/gpt-5.2", Credential: cred.Name, RPM: -1, TPM: -1,
			ReasoningEffortMap: &config.ReasoningEffortMap{Mapping: map[string]string{"none": "medium", "low": "none"}}},
		{Name: "gpt-4o", Credential: cred.Name, RPM: -1, TPM: -1,
			ReasoningEffortMap: &config.ReasoningEffortMap{Mapping: map[string]string{"high": "medium"}, Default: "low"}},
		{Name: "openai/gpt-5", Credential: cred.Name, RPM: -1, TPM: -1},
	})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})
	return prx
}

func writeRows() []writeRow {
	prx := newWriteProxy()
	var rows []writeRow

	sanitize := func(name string, kinds []string, credType config.ProviderType, model string, req credentialPreparedRequest) {
		cred := &config.CredentialConfig{Name: "test-cred", Type: credType}
		req.realModelID = model
		r := httptest.NewRequest("POST", req.path, nil)
		rows = append(rows, writeRow{
			name: "sanitize/" + name, kinds: kinds, noFlatten: true,
			bytesFn: func(body []byte) ([]byte, string) { return prx.sanitizeClientParams(r, model, cred, req, body), "" },
			bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) {
				prx.sanitizeClientParamsBody(r, model, cred, req, b)
				return b, ""
			},
		})
	}
	chat := credentialPreparedRequest{path: "/v1/chat/completions"}
	sanitize("chat/reasoning-map", []string{"chat"}, config.ProviderTypeOpenAI, "openai/gpt-5.2", chat)
	sanitize("chat/map", []string{"chat"}, config.ProviderTypeOpenAI, "gpt-4o", chat)
	sanitize("chat/reasoning", []string{"chat"}, config.ProviderTypeOpenAI, "openai/gpt-5", chat)
	sanitize("chat/air", []string{"chat"}, config.ProviderTypeAIR, "openai/gpt-5", chat)
	sanitize("responses/reasoning-map", []string{"responses"}, config.ProviderTypeOpenAI, "openai/gpt-5.2",
		credentialPreparedRequest{path: "/v1/responses", passthroughResponses: true})
	sanitize("responses/reasoning", []string{"responses"}, config.ProviderTypeOpenAI, "openai/gpt-5",
		credentialPreparedRequest{path: "/v1/responses", nativeResponses: true})
	sanitize("messages/skipped", []string{"messages"}, config.ProviderTypeOpenAI, "openai/gpt-5",
		credentialPreparedRequest{path: "/v1/messages"})

	defaults := func(name string, kinds []string, d map[string]any) {
		rows = append(rows, writeRow{
			name: "defaults/" + name, kinds: kinds, noFlatten: true,
			bytesFn: func(body []byte) ([]byte, string) { return openai.ApplyDefaultParams(body, d), "" },
			bodyFn:  func(b *reqbody.Body) (*reqbody.Body, string) { defaultParamsBody(b, d); return b, "" },
		})
	}
	vllm := map[string]any{"temperature": 0.6, "max_tokens": 2048, "chat_template_kwargs": map[string]any{"enable_thinking": false}, "top_k": 20}
	defaults("chat", []string{"chat"}, vllm)
	defaults("responses", []string{"responses"}, openai.ResponsesDefaultParams(vllm))
	defaults("service_tier", []string{"chat", "responses"}, map[string]any{"service_tier": "flex"})
	defaults("empty", []string{"chat"}, nil)

	forceStream := func(name string, kinds []string, opts forcedStreamOptions) {
		rows = append(rows, writeRow{
			name: "forcestream/" + name, kinds: kinds, noFlatten: true,
			bytesFn: func(body []byte) ([]byte, string) {
				out, ok := forcedStreamRequestBody(body, opts)
				return out, fmt.Sprint(ok)
			},
			bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) { return b, fmt.Sprint(forceStreamBody(b, opts)) },
		})
	}
	forceStream("stream", []string{"chat", "messages", "responses"}, forcedStreamOptions{})
	forceStream("usage", []string{"chat"}, forcedStreamOptions{includeUsage: true})
	forceStream("replace", []string{"chat"}, forcedStreamOptions{includeUsage: true, continuousUsage: true, replaceOptions: true})

	rows = append(rows, writeRow{
		name: "cachecontrol", kinds: []string{"messages", "chat"}, allowN: true,
		bytesFn: func(body []byte) ([]byte, string) {
			out, outcome := anthropicconv.InjectCacheControlOutcome(body)
			return out, string(outcome)
		},
		bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) { return b, string(cacheControlOutcomeBody(b)) },
	})

	for _, m := range []struct {
		model string
		real  bool
	}{{"claude-sonnet-5-5", true}, {"claude-opus-4-7", true}, {"claude-haiku-5-5", false}} {
		rows = append(rows, writeRow{
			name: "normalize/" + m.model, kinds: []string{"messages"}, allowN: true, noFlatten: true,
			bytesFn: func(body []byte) ([]byte, string) {
				out, err := anthropicconv.NormalizeMessagesForPassthrough(body, m.model, m.real)
				if err != nil {
					return nil, err.Error()
				}
				return out, ""
			},
			bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) {
				if err := anthropicconv.NormalizeMessagesForPassthroughBody(b, m.model, m.real); err != nil {
					return nil, err.Error()
				}
				return b, ""
			},
		})
	}
	rows = append(rows, writeRow{
		name: "extractbeta", kinds: []string{"messages", "chat"}, noFlatten: true,
		bytesFn: func(body []byte) ([]byte, string) {
			out, betas := anthropicconv.ExtractBetaHeader(body)
			return out, fmt.Sprintf("%q", betas)
		},
		bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) {
			return b, fmt.Sprintf("%q", anthropicconv.ExtractBetaHeaderBody(b))
		},
	})
	for kind, api := range map[string]anthropicconv.RequestAPI{"chat": anthropicconv.ChatAPI, "messages": anthropicconv.MessagesAPI, "responses": anthropicconv.ResponsesAPI} {
		for _, model := range []string{"claude-sonnet-5-5", "minimax-m4"} {
			rows = append(rows, writeRow{
				name: "validate/" + kind + "/" + model, kinds: []string{kind}, noFlatten: true,
				bytesFn: func(body []byte) ([]byte, string) {
					return body, errString(anthropicconv.ValidateToolChoice(body, model, api)) + "|" +
						errString(anthropicconv.ValidateThinkingControls(body, model, api))
				},
				bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) {
					return b, errString(anthropicconv.ValidateToolChoiceBody(b, model, api)) + "|" +
						errString(anthropicconv.ValidateThinkingControlsBody(b, model, api))
				},
			})
		}
	}
	for _, prev := range []bool{false, true} {
		rows = append(rows, writeRow{
			name: fmt.Sprintf("codex/prev=%v", prev), kinds: []string{"responses"}, allowN: true, noFlatten: true,
			bytesFn: func(body []byte) ([]byte, string) { return responses.PrepareCodexPassthrough(body, prev), "" },
			bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) {
				if err := responses.PrepareCodexPassthroughBody(b, prev); err != nil {
					return nil, err.Error()
				}
				return b, ""
			},
		})
	}

	chain := func(name string, kinds []string, bridge bool, pt config.ProviderType, mode converter.RequestMode) {
		rows = append(rows, writeRow{
			name: "chain/" + name, kinds: kinds, allowN: true, noFlatten: !bridge,
			bytesFn: func(body []byte) ([]byte, string) {
				out, err := converter.New(pt, mode).RequestFrom(body)
				if err != nil {
					return nil, err.Error()
				}
				return out, ""
			},
			bodyFn: func(b *reqbody.Body) (*reqbody.Body, string) {
				view, err := converter.New(pt, mode).RequestFromBody(b)
				if err != nil {
					return nil, err.Error()
				}
				return view, ""
			},
		})
	}
	chain("openai-chat-stream", []string{"chat"}, false, config.ProviderTypeOpenAI, converter.RequestMode{IsStreaming: true, ModelID: "gpt-4o"})
	chain("openai-chat-thinks", []string{"chat"}, false, config.ProviderTypeOpenAI, converter.RequestMode{ModelID: "claude-sonnet-5-5"})
	chain("vllm-chat-stream", []string{"chat"}, false, config.ProviderTypeOpenAI, converter.RequestMode{IsStreaming: true, ModelID: "gpt-4o", IsVLLM: true})
	chain("air-chat-stream", []string{"chat"}, false, config.ProviderTypeAIR, converter.RequestMode{IsStreaming: true, ModelID: "gpt-4o"})
	chain("openai-responses", []string{"responses"}, false, config.ProviderTypeOpenAI, converter.RequestMode{IsResponsesAPI: true, IsStreaming: true, ModelID: "openai/gpt-5"})
	chain("air-responses", []string{"responses"}, false, config.ProviderTypeAIR, converter.RequestMode{IsResponsesAPI: true, ModelID: "gpt-4o"})
	chain("anthropic-messages", []string{"messages"}, false, config.ProviderTypeAnthropic, converter.RequestMode{MessagesPassthrough: true, IsStreaming: true, ModelID: "claude-sonnet-5-5"})
	chain("anthropic-convert", []string{"chat"}, true, config.ProviderTypeAnthropic, converter.RequestMode{IsStreaming: true, ModelID: "claude-sonnet-4-5"})
	chain("gemini-convert", []string{"chat"}, true, config.ProviderTypeGemini, converter.RequestMode{IsStreaming: true, ModelID: "gemini-2.5-flash"})
	return rows
}

func TestBodyEditorsOnSeeds(t *testing.T) {
	rows := writeRows()
	for _, body := range writeSeedBodies() {
		for _, row := range rows {
			if !slices.Contains(row.kinds, body.kind) {
				continue
			}
			checkWriteRow(t, row, body, false)
			checkWriteRow(t, row, body, true)
		}
	}
}

func TestBodyEditorsOnCorpus(t *testing.T) {
	rows := writeRows()
	for _, base := range writeCorpus(t) {
		for i, body := range writeVariants(t, base) {
			for _, row := range rows {
				if !slices.Contains(row.kinds, body.kind) {
					continue
				}
				checkWriteRow(t, row, body, false)
				if i == 0 {
					checkWriteRow(t, row, body, true)
				}
			}
		}
	}
}

// checkWriteRow runs row on the body as Read hands it out, or on a view of it with a model edit, and compares the Body editor with its []byte counterpart.
func checkWriteRow(t *testing.T, row writeRow, body writeBody, edited bool) {
	t.Helper()
	in := bytes.Clone(reqbody.FromBytes(bytes.Clone(body.body), nil).Bytes())
	b := reqbody.FromBytes(bytes.Clone(in), nil)
	ref := in
	label := row.name + " on " + body.name
	if edited {
		if !b.Valid() || b.SetString("model", "edited-model") != nil {
			return
		}
		ref = bytes.Clone(b.Clone().Bytes())
		label += " (edited view)"
	}
	want, wantAux := recoverWrite(func() ([]byte, string) { return row.bytesFn(bytes.Clone(ref)) })
	before := reqbody.Flattens()
	var view *reqbody.Body
	_, gotAux := recoverWrite(func() ([]byte, string) {
		var aux string
		view, aux = row.bodyFn(b)
		return nil, aux
	})
	if edited && row.noFlatten {
		if n := reqbody.Flattens() - before; n != 0 {
			t.Errorf("%s: %d flattens", label, n)
		}
	}
	if gotAux != wantAux {
		t.Errorf("%s: got %q, []byte %q", label, gotAux, wantAux)
		return
	}
	var got []byte
	if view != nil {
		got = view.Bytes()
	}
	class := writeJSONClass(want, got)
	if class == 'X' || class == 'N' && !row.allowN {
		t.Errorf("%s: class %c\n got %.600q\nwant %.600q", label, class, got, want)
	}
}

// recoverWrite runs fn and turns a panic into the aux "panic".
func recoverWrite(fn func() ([]byte, string)) (out []byte, aux string) {
	defer func() {
		if recover() != nil {
			out, aux = nil, "panic"
		}
	}()
	return fn()
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// writeJSONClass is S for equal bytes, L for equal JSON, N for JSON equal up to float64 rounding, X otherwise.
func writeJSONClass(want, got []byte) byte {
	switch {
	case bytes.Equal(want, got):
		return 'S'
	case utf8.Valid(want) != utf8.Valid(got):
		return 'X'
	case writeSameJSON(want, got, true):
		return 'L'
	case writeSameJSON(want, got, false):
		return 'N'
	}
	return 'X'
}

func writeSameJSON(a, b []byte, useNumber bool) bool {
	av, aerr := writeDecode(a, useNumber)
	bv, berr := writeDecode(b, useNumber)
	return aerr == nil && berr == nil && reflect.DeepEqual(av, bv)
}

func writeDecode(data []byte, useNumber bool) (any, error) {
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
