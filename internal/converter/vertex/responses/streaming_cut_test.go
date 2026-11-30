package vertexresponses

import (
	"bytes"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
)

// A stream that ends (clean EOF) before a finishReason is handed over marked
// StreamCut: it holds only the part that arrived.
func TestTransformVertexStreamToResponses_StreamCut(t *testing.T) {
	text := func(s string, finish string) map[string]interface{} {
		candidate := map[string]interface{}{
			"content": map[string]interface{}{"role": "model", "parts": []map[string]interface{}{{"text": s}}},
		}
		if finish != "" {
			candidate["finishReason"] = finish
		}
		return map[string]interface{}{"candidates": []map[string]interface{}{candidate}}
	}
	blocked := map[string]interface{}{"promptFeedback": map[string]interface{}{"blockReason": "SAFETY"}}

	cases := map[string]struct {
		stream string
		cut    bool
	}{
		"cut mid-text":      {buildVertexSSEStream([]map[string]interface{}{text("Half of the ans", "")}), true},
		"finished":          {buildVertexSSEStream([]map[string]interface{}{text("Half of", ""), text(" it", "STOP")}), false},
		"max tokens":        {buildVertexSSEStream([]map[string]interface{}{text("Half of", "MAX_TOKENS")}), false},
		"prompt refused":    {buildVertexSSEStream([]map[string]interface{}{blocked}), false},
		"[DONE] of a relay": {buildVertexSSEStream([]map[string]interface{}{text("Half", "")}) + "data: [DONE]\n\n", false},
		"nothing at all":    {"", true},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var out bytes.Buffer
			var final *responses.Response
			err := TransformVertexStreamToResponses(strings.NewReader(tc.stream), &out, "gemini-test", "", nil,
				func(r *responses.Response) { final = r })
			require.NoError(t, err)
			require.NotNil(t, final)
			require.Equal(t, tc.cut, final.StreamCut)
		})
	}
}
