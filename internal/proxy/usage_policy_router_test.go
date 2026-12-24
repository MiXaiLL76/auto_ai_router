package proxy

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/require"
)

func TestUsagePolicyRouter(t *testing.T) {
	const (
		refusal    = `{"message":"Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again with a different prompt.","type":"invalid_request_error","code":"invalid_prompt"}`
		badRequest = `{"error":` + refusal + `}`
		nested     = `data: {"type":"error","error":` + refusal + `}` + "\n\n"
		flat       = `data: {"type":"error","code":"invalid_prompt","message":"Invalid prompt: your prompt was flagged as potentially violating our usage policy.","sequence_number":1}` + "\n\n"
		failed     = `data: {"type":"response.failed","response":{"status":"failed","error":` + refusal + `}}` + "\n\n"
		delta      = `data: {"type":"response.output_text.delta","delta":"hello","sequence_number":0}` + "\n\n"
		responses  = "/v1/responses"
		chat       = "/v1/chat/completions"
	)
	// A separate policy refusal must survive a simultaneous image limit
	// signal, whichever field the provider used for the refusal.
	const (
		policyWithImage = `data: {"type":"error","message":"Your prompt was flagged as potentially violating our usage policy.","error":null,"response":{"error":` + imageLimitProblem + `}}` + "\n\n"
		imageWithPolicy = `data: {"type":"error","code":"invalid_value","message":"Image patches exceed the limit of 30000. Please resize the image.","error":` + refusal + `}` + "\n\n"
	)
	for _, tc := range []struct {
		name, path, reply           string
		stream, after429, committed bool
	}{
		{"http", responses, badRequest, false, false, false},
		{"http-stream", responses, badRequest, true, false, false},
		{"429-http", responses, badRequest, true, true, false},
		{"nested", responses, nested, false, false, false},
		{"nested-stream", responses, nested, true, false, false},
		{"flat", responses, flat, false, false, false},
		{"flat-stream", responses, flat, true, false, false},
		{"policy-with-image", responses, policyWithImage, false, false, false},
		{"policy-with-image-stream", responses, policyWithImage, true, false, false},
		{"image-with-policy", responses, imageWithPolicy, false, false, false},
		{"image-with-policy-stream", responses, imageWithPolicy, true, false, false},
		{"failed", responses, failed, false, false, false},
		{"failed-stream", responses, failed, true, false, false},
		{"429-nested", responses, nested, true, true, false},
		{"429-flat", responses, flat, true, true, false},
		{"late-nested", responses, delta + nested, true, false, true},
		{"late-flat", responses, delta + flat, true, false, true},
		{"chat", chat, nested, false, false, false},
		{"chat-stream", chat, nested, true, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var hits atomic.Int32
			server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				n := hits.Add(1)
				w.Header().Set("Content-Type", "application/json")
				if tc.after429 && n == 1 {
					w.WriteHeader(http.StatusTooManyRequests)
					_, _ = io.WriteString(w, `{"error":{"code":"rate_limit_exceeded","message":"Too many requests"}}`)
					return
				}
				if tc.reply == badRequest {
					w.WriteHeader(http.StatusBadRequest)
				} else {
					w.Header().Set("Content-Type", "text/event-stream")
				}
				_, _ = io.WriteString(w, tc.reply)
			}))
			defer server.Close()
			// Keep a spare credential even after a rate limit and a refusal.
			var creds []config.CredentialConfig
			for i := range 3 {
				name := fmt.Sprintf("provider-%d", i)
				creds = append(creds, config.CredentialConfig{Name: name, Priority: i, Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: name, RPM: 100, TPM: 100000})
			}
			p := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(3).Build()
			input := `"input":"hi"`
			if tc.path == chat {
				input = `"messages":[{"role":"user","content":"hi"}]`
			}
			body := fmt.Sprintf(`{"model":"gpt-4","stream":%t,%s}`, tc.stream, input)
			w := httptest.NewRecorder()
			p.ProxyRequest(w, newRequestHeadersClientRequest(tc.path, body))
			want := 1
			if tc.after429 {
				want++
			}
			require.EqualValues(t, want, hits.Load(), w.Body.String())
			require.NotContains(t, w.Body.String(), "flagged")
			if tc.committed {
				require.Equal(t, 200, w.Code)
				require.Contains(t, w.Body.String(), "hello")
				require.Contains(t, w.Body.String(), "Request failed")
				require.Contains(t, w.Body.String(), "invalid_prompt")
				return
			}
			require.Equal(t, 400, w.Code, w.Body.String())
			var reply struct {
				Error struct{ Code, Message string }
			}
			require.NoError(t, json.Unmarshal(w.Body.Bytes(), &reply))
			require.Equal(t, "content_policy_violation", reply.Error.Code)
			require.Equal(t, "The prompt was blocked by the provider's content policy", reply.Error.Message)
		})
	}
}
