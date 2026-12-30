package moderation

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestChatModeration(t *testing.T) {
	t.Setenv("MOD_KEY", "test-key")
	for _, tc := range []struct{ answer, finish, outcome string }{
		{`{"spam":0.58}`, "stop", "block"},
		{`{"spam":0.1}`, "stop", "allow"},
		{`{"spam":0.95,"notes":"review","extra":{"foo":true}}`, "stop", "block"},
		{`{"spam":"0.95"}`, "stop", "error"},
		{`Scores in [0,1]: {"spam":0.95}`, "stop", "block"},
		{`{"spam":0.1} [done]`, "stop", "allow"},
		{`Result: [1, {"spam":0.1}]`, "stop", "error"},
		{`[{"spam":0.1}]`, "stop", "error"},
		{`{"spam":0.1} or {"spam":0.99}`, "stop", "error"},
		{`{"spam":null}`, "stop", "error"},
		{`{"spam":1.1}`, "stop", "error"},
		{`{"other":1}`, "stop", "error"},
		{`{"spam":1}`, "length", "error"},
		{"no verdict", "stop", "error"},
		// A chat model routinely fences the object or writes a sentence around
		// it. Both used to fail the unmarshal, and a classifier failure fails
		// open -- the verdict is taken from the object either way now.
		{"```json\n{\"spam\":0.58}\n```", "stop", "block"},
		{"```\n{\"spam\":0.1}\n```", "stop", "allow"},
		{"Here is the result: {\"spam\":0.58}", "stop", "block"},
		// A key the classifier invented on top of the policy's own is ignored:
		// the verdict reads the questions by name.
		{`{"spam":0.1,"notes":0.9}`, "stop", "allow"},
	} {
		t.Run(tc.answer+tc.finish, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Equal(t, "/v1/chat/completions", r.URL.Path)
				assert.Equal(t, "Bearer test-key", r.Header.Get("Authorization"))
				var body struct {
					Model    string
					Messages []chatMessage
				}
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
				assert.Equal(t, "my-instruct", body.Model)
				if assert.Len(t, body.Messages, 2) {
					assert.Contains(t, body.Messages[0].Content, "Is this spam?")
					parts, ok := body.Messages[1].Content.([]any)
					if assert.True(t, ok, "image attachments turn content into a parts array") && assert.Len(t, parts, 2) {
						assert.Equal(t, map[string]any{"type": "text", "text": "hello"}, parts[0])
						assert.Equal(t, map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,SGk="}}, parts[1])
					}
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": tc.finish, "message": chatMessage{"assistant", tc.answer}}}})
			}))
			defer srv.Close()
			path := filepath.Join(t.TempDir(), "questions.json")
			require.NoError(t, os.WriteFile(path, []byte(`{"spam":{"instructions":"Is this spam?"}}`), 0600))
			cfg := config.ModerationConfig{Enabled: true, Provider: config.ModerationChat, Endpoint: srv.URL + "/v1/", Model: "my-instruct", APIKey: "os.environ/MOD_KEY", QuestionsFile: path, ConfidenceThreshold: 58}
			require.NoError(t, cfg.Validate())
			m, err := New(t.Context(), cfg)
			require.NoError(t, err)
			result := m.Check(t.Context(), "/v1/messages", []byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"SGk="}}]}]}`))
			require.Equal(t, tc.outcome, result.Outcome)
			require.Empty(t, result.SkippedAttachments, "an image attachment is now readable by chat moderation")
			if tc.outcome == "error" {
				require.Nil(t, result.Score)
			}
		})
	}
}

// newChatModerator starts an openai_compatible moderator against handler and
// returns it; the server is closed when the test ends.
func newChatModerator(t *testing.T, handler http.HandlerFunc) *Moderator {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	path := filepath.Join(t.TempDir(), "questions.json")
	require.NoError(t, os.WriteFile(path, []byte(`{"spam":{"instructions":"Is this spam?"}}`), 0600))
	cfg := config.ModerationConfig{Enabled: true, Provider: config.ModerationChat, Endpoint: srv.URL + "/v1/", Model: "my-instruct", QuestionsFile: path, ConfidenceThreshold: 58}
	require.NoError(t, cfg.Validate())
	m, err := New(t.Context(), cfg)
	require.NoError(t, err)
	return m
}

func allowReply(w http.ResponseWriter) {
	_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": chatMessage{"assistant", `{"spam":0.1}`}}}})
}

// An image MIME type the chat completions API doesn't accept (SVG, here)
// must not reach the classifier: it would make the whole call fail and lose
// the verdict on the accompanying text too.
func TestChatModerationUnsupportedImageTypeKeepsTextVerdict(t *testing.T) {
	var content any
	m := newChatModerator(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Messages []chatMessage }
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		content = body.Messages[1].Content
		allowReply(w)
	})
	result := m.Check(t.Context(), "/v1/messages", []byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"image","source":{"type":"base64","media_type":"image/svg+xml","data":"SGk="}}]}]}`))
	require.Equal(t, "allow", result.Outcome)
	require.Len(t, result.SkippedAttachments, 1)
	require.Contains(t, result.SkippedAttachments[0], "image/svg+xml")
	require.Equal(t, "hello", content, "the unsupported image must not turn content into a parts array")
}

// A media-only message needs a non-empty text part, or a Gemini-compatible
// classifier rejects the request outright instead of returning a verdict.
func TestChatModerationImageOnlyGetsTextAnchor(t *testing.T) {
	var content any
	m := newChatModerator(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Messages []chatMessage }
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		content = body.Messages[1].Content
		allowReply(w)
	})
	result := m.Check(t.Context(), "/v1/messages", []byte(`{"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"SGk="}}]}]}`))
	require.Equal(t, "allow", result.Outcome)
	require.Empty(t, result.SkippedAttachments)
	parts, ok := content.([]any)
	require.True(t, ok)
	if assert.Len(t, parts, 2) {
		assert.Equal(t, map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,SGk="}}, parts[0])
		assert.Equal(t, map[string]any{"type": "text", "text": " "}, parts[1])
	}
}

// An attachment that only carries a remote URL must never be forwarded to
// the moderation backend: that backend may run on a more privileged network
// than the caller, and fetching an attacker-chosen URL on the caller's
// behalf is an SSRF. Only image data already inlined in the request is
// screened.
func TestChatModerationRemoteImageURLNeverForwarded(t *testing.T) {
	var rawRequest string
	m := newChatModerator(t, func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		rawRequest = string(b)
		allowReply(w)
	})
	result := m.Check(t.Context(), "/v1/chat/completions", []byte(`{"messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"image_url","image_url":{"url":"https://example.invalid/a.png"}}]}]}`))
	require.Equal(t, "allow", result.Outcome)
	require.Len(t, result.SkippedAttachments, 1)
	require.Contains(t, result.SkippedAttachments[0], "remote image")
	require.NotContains(t, rawRequest, "example.invalid", "a caller-supplied URL must never reach the moderation backend")
}

// Text and images keep their original relative order instead of every image
// being moved after all the text, which would detach text that qualifies a
// specific image from that image.
func TestChatModerationInterleavedOrderPreserved(t *testing.T) {
	var content any
	m := newChatModerator(t, func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Messages []chatMessage }
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		content = body.Messages[1].Content
		allowReply(w)
	})
	result := m.Check(t.Context(), "/v1/messages", []byte(`{"messages":[{"role":"user","content":[`+
		`{"type":"text","text":"A"},`+
		`{"type":"image","source":{"type":"base64","media_type":"image/png","data":"SGk="}},`+
		`{"type":"text","text":"B"}]}]}`))
	require.Equal(t, "allow", result.Outcome)
	require.Empty(t, result.SkippedAttachments)
	parts, ok := content.([]any)
	require.True(t, ok)
	if assert.Len(t, parts, 3) {
		assert.Equal(t, map[string]any{"type": "text", "text": "A"}, parts[0])
		assert.Equal(t, map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,SGk="}}, parts[1])
		assert.Equal(t, map[string]any{"type": "text", "text": "B"}, parts[2])
	}
}

func TestQwenGuardLabels(t *testing.T) {
	for _, tc := range []struct {
		label   string
		strict  bool
		outcome string
	}{
		{"Safe", false, "allow"}, {"Unsafe", false, "block"}, {"Controversial", false, "allow"}, {"Controversial", true, "block"}, {"Unknown", true, "error"},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			assert.Empty(t, r.Header.Get("Authorization"))
			assert.Equal(t, "/custom/chat/completions", r.URL.Path)
			var body struct{ Messages []chatMessage }
			assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
			assert.Equal(t, []chatMessage{{"user", "hello"}}, body.Messages)
			_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"finish_reason": "stop", "message": chatMessage{"assistant", "Safety: " + tc.label + "\nCategories: None"}}}})
		}))
		m, err := New(t.Context(), config.ModerationConfig{Enabled: true, Provider: config.ModerationGuard, Endpoint: srv.URL + "/custom/chat/completions", Model: "my-guard", BlockControversial: tc.strict})
		require.NoError(t, err)
		res := m.Check(t.Context(), "/v1/responses", []byte(`{"input":"hello"}`))
		srv.Close()
		require.Equal(t, tc.outcome, res.Outcome)
		require.Nil(t, res.Score)
	}
}

func TestModerationChatExamples(t *testing.T) {
	for _, name := range []string{"chat", "qwen-guard"} {
		t.Run(name, func(t *testing.T) {
			dir := "../../examples/moderation"
			raw, err := os.ReadFile(filepath.Join(dir, name+".yaml"))
			require.NoError(t, err)
			var cfg config.Config
			require.NoError(t, yaml.Unmarshal(raw, &cfg))
			if name == "chat" {
				require.Equal(t, config.ModerationChat, cfg.Moderation.Provider)
				cfg.Moderation.QuestionsFile = filepath.Join(dir, filepath.Base(cfg.Moderation.QuestionsFile))
			} else {
				require.Equal(t, config.ModerationGuard, cfg.Moderation.Provider)
			}
			m, err := New(t.Context(), cfg.Moderation)
			require.NoError(t, err)
			require.NotNil(t, m)
			// An audio attachment stays unsupported by chat moderation (only
			// images are), so this still exercises the no_input path without
			// a reachable endpoint.
			result := m.Check(t.Context(), "/v1/messages", []byte(`{"messages":[{"role":"user","content":[{"type":"audio","source":{"type":"base64","media_type":"audio/wav","data":"SGk="}}]}]}`))
			require.Equal(t, "no_input", result.Outcome)
			require.Len(t, result.SkippedAttachments, 1)
		})
	}
}

// A classifier reply is only useful if its object survives whatever the model
// wrapped it in: a fenced block, a sentence, or nothing at all. What is not a
// single balanced object must stay as it is, so a malformed reply still fails.
func TestJSONObjectExtraction(t *testing.T) {
	for _, tc := range []struct{ name, content, want string }{
		{"bare", `{"spam":0.1}`, `{"spam":0.1}`},
		{"padded", "  {\"spam\":0.1}\n", `{"spam":0.1}`},
		{"fenced json", "```json\n{\"spam\":0.1}\n```", `{"spam":0.1}`},
		{"fenced plain", "```\n{\"spam\":0.1}\n```", `{"spam":0.1}`},
		{"prose before", `Sure. {"spam":0.1}`, `{"spam":0.1}`},
		{"prose both sides", `Result: {"spam":0.1} -- done`, `{"spam":0.1}`},
		{"nested object", `{"a":{"b":0.1}}`, `{"a":{"b":0.1}}`},
		{"no object", "no verdict", "no verdict"},
		{"only opening brace", "{ oops", "{ oops"},
		{"empty", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, jsonObject(tc.content))
		})
	}
}

func TestGeminiScoreSchema(t *testing.T) {
	path := filepath.Join(t.TempDir(), "questions.json")
	require.NoError(t, os.WriteFile(path, []byte(`{"spam":{"instructions":"Spam?"},"ads":{"instructions":"Ads?"}}`), 0600))
	const google = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
	for _, tc := range []struct {
		endpoint, provider string
		schema             bool
	}{
		{google, config.ModerationChat, true},
		{google, config.ModerationGuard, false},
		{"https://example.org/v1/chat/completions", config.ModerationChat, false},
	} {
		m, err := newBackend(config.ModerationConfig{Provider: tc.provider, Endpoint: tc.endpoint, QuestionsFile: path})
		require.NoError(t, err)
		payload, _, err := m.adapter.Encode("gemini-3.1-flash-lite", []InputBlock{{Text: "hello"}}, m.questions)
		require.NoError(t, err)
		var body map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(payload, &body))
		if !tc.schema {
			require.NotContains(t, body, "response_format")
			continue
		}
		require.JSONEq(t, `{"type":"json_schema","json_schema":{"name":"moderation_scores","schema":{
 "type":"object","required":["ads","spam"],"additionalProperties":false,
 "properties":{"ads":{"type":"number","minimum":0,"maximum":1},"spam":{"type":"number","minimum":0,"maximum":1}}
 }}}`, string(body["response_format"]))
	}
}

func TestGeminiSchemaRetry(t *testing.T) {
	for _, status := range []int{400, 422, 429, 503} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			var requests []map[string]json.RawMessage
			m := newChatModerator(t, func(w http.ResponseWriter, r *http.Request) {
				var body map[string]json.RawMessage
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
				requests = append(requests, body)
				if len(requests) == 1 {
					w.WriteHeader(status)
					return
				}
				allowReply(w)
			})
			chat := m.adapter.(chatAdapter)
			schema, err := json.Marshal(scoreResponseFormat(m.questions))
			require.NoError(t, err)
			chat.responseFormat = schema
			m.adapter = chat
			result := m.Check(t.Context(), "/v1/chat/completions", []byte(`{"messages":[{"role":"user","content":"hello"}]}`))
			if status == 429 || status == 503 {
				require.Len(t, requests, 1)
				require.Equal(t, "error", result.Outcome)
				return
			}
			require.Equal(t, "allow", result.Outcome)
			require.Len(t, requests, 2)
			require.Contains(t, requests[0], "response_format")
			delete(requests[0], "response_format")
			require.Equal(t, requests[0], requests[1])
			require.NotEmpty(t, m.adapter.(chatAdapter).responseFormat)
		})
	}
}
