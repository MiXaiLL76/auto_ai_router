package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProxyRequestVertexNumericEnum(t *testing.T) {
	const schema = `{"type":"object","properties":{"grade":{"type":"integer","enum":[0,2]}},"required":["grade"],"additionalProperties":false}`
	const format = `{"name":"result","strict":true,"schema":` + schema + `}`
	for _, tc := range []struct{ path, body string }{
		{"/v1/chat/completions", `{"model":"gemini-3-flash-preview","messages":[{"role":"user","content":"Grade"}],"response_format":{"type":"json_schema","json_schema":` + format + `}}`},
		{"/v1/responses", `{"model":"gemini-3-flash-preview","input":"Grade","text":{"format":{"type":"json_schema","name":"result","strict":true,"schema":` + schema + `}}}`},
	} {
		t.Run(tc.path, func(t *testing.T) {
			upstream := newLongDecodeUpstream(t, func(_ int, _ map[string]any, w http.ResponseWriter) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":"{\"grade\":2}"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},"modelVersion":"gemini-3-flash-preview"}`)
			})
			prx, _ := upstream.proxy()
			setTestModelPrice(prx, "gemini-3-flash-preview", argonTestPrice())
			w := postJSON(prx, tc.path, tc.body)
			require.Equal(t, http.StatusOK, w.Code)
			upstream.mu.Lock()
			defer upstream.mu.Unlock()
			require.Len(t, upstream.requests, 1)
			cfg := upstream.requests[0]["generationConfig"].(map[string]any)
			require.Equal(t, "application/json", cfg["responseMimeType"])
			require.NotContains(t, cfg, "responseSchema")
			raw, err := json.Marshal(cfg["responseJsonSchema"])
			require.NoError(t, err)
			assert.JSONEq(t, schema, string(raw))
			assert.Contains(t, w.Body.String(), `{\"grade\":2}`)
		})
	}
}
