package moderation

import (
	"encoding/json"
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
		{`{"spam":null}`, "stop", "error"},
		{`{"spam":1.1}`, "stop", "error"},
		{`{"other":1}`, "stop", "error"},
		{`{"spam":1}`, "length", "error"},
		{"no verdict", "stop", "error"},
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
