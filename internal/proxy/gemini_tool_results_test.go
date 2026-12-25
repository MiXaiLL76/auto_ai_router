package proxy

import (
	"io"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Results of parallel calls a Messages client sends in another order reach Gemini in
// the order of the calls.
func TestProxyRequestMessagesToolResultsToGeminiInCallOrder(t *testing.T) {
	upstream := newLongDecodeUpstream(t, func(_ int, _ map[string]any, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, geminiReply)
	})
	prx, _ := upstream.proxy()
	setTestModelPrice(prx, "gemini-3.8-flash", argonTestPrice())
	w := postJSON(prx, "/v1/messages", `{"model":"gemini-3.8-flash","max_tokens":64,
		"tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],
		"messages":[
			{"role":"user","content":"Weather in Paris, Rome and Oslo?"},
			{"role":"assistant","content":[
				{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}},
				{"type":"tool_use","id":"toolu_2","name":"get_weather","input":{"city":"Rome"}},
				{"type":"tool_use","id":"toolu_3","name":"get_weather","input":{"city":"Oslo"}}]},
			{"role":"user","content":[
				{"type":"tool_result","tool_use_id":"toolu_3","content":"Oslo 2"},
				{"type":"tool_result","tool_use_id":"toolu_1","content":"Paris 11"},
				{"type":"tool_result","tool_use_id":"toolu_2","content":"Rome 15"}]}]}`)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	upstream.mu.Lock()
	defer upstream.mu.Unlock()
	require.Len(t, upstream.requests, 1)
	contents := upstream.requests[0]["contents"].([]any)
	require.Len(t, contents, 3)
	var got []any
	for _, part := range contents[2].(map[string]any)["parts"].([]any) {
		response := part.(map[string]any)["functionResponse"].(map[string]any)
		got = append(got, response["response"].(map[string]any)["output"])
	}
	assert.Equal(t, []any{"Paris 11", "Rome 15", "Oslo 2"}, got)
}
