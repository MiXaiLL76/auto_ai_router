package anthropicresponses

import (
	"bytes"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
)

// A stream that ends (clean EOF) before the provider's terminal event is
// handed over marked StreamCut: it holds only the part that arrived.
func TestTransformAnthropicStreamToResponses_StreamCut(t *testing.T) {
	head := []map[string]interface{}{
		{"type": "message_start", "message": map[string]interface{}{"usage": map[string]interface{}{"input_tokens": 10}}},
		{"type": "content_block_start", "content_block": map[string]interface{}{"type": "text"}},
		{"type": "content_block_delta", "delta": map[string]interface{}{"type": "text_delta", "text": "Half of the ans"}},
	}
	stopReason := map[string]interface{}{"type": "message_delta", "delta": map[string]interface{}{"stop_reason": "end_turn"}, "usage": map[string]interface{}{"output_tokens": 5}}
	blockStop := map[string]interface{}{"type": "content_block_stop"}
	messageStop := map[string]interface{}{"type": "message_stop"}

	cases := map[string]struct {
		stream string
		cut    bool
	}{
		"cut mid-text":         {buildAnthropicSSEStream(head), true},
		"cut after block stop": {buildAnthropicSSEStream(append(append([]map[string]interface{}{}, head...), blockStop)), true},
		"stop_reason":          {buildAnthropicSSEStream(append(append([]map[string]interface{}{}, head...), blockStop, stopReason)), false},
		"message_stop only":    {buildAnthropicSSEStream(append(append([]map[string]interface{}{}, head...), blockStop, messageStop)), false},
		"whole stream":         {buildAnthropicSSEStream(append(append([]map[string]interface{}{}, head...), blockStop, stopReason, messageStop)), false},
		"[DONE] of a relay":    {buildAnthropicSSEStream(head) + "data: [DONE]\n\n", false},
		"nothing at all":       {"", true},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var out bytes.Buffer
			var final *responses.Response
			err := TransformAnthropicStreamToResponses(strings.NewReader(tc.stream), &out, "claude-test", "", nil,
				func(r *responses.Response) { final = r })
			require.NoError(t, err)
			require.NotNil(t, final)
			require.Equal(t, tc.cut, final.StreamCut)
		})
	}
}
