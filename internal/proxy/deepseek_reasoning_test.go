package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDeepSeekToolLoopGetsReasoningContent(t *testing.T) {
	upstream := &recordingUpstream{answer: func(_ string, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","model":"deepseek-chat","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`)
	}}
	server := upstream.server(t)
	defer server.Close()

	prx := tieredProxy(server.URL, server.URL)
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", `{"model":"deepseek-chat","messages":[`+
		`{"role":"user","content":"hi"},`+
		`{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},`+
		`{"role":"tool","tool_call_id":"call_1","content":"ok"}]}`))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	bodies := upstream.received()
	require.Len(t, bodies, 1)
	assert.Contains(t, bodies[0], `"reasoning_content":""`)
}
