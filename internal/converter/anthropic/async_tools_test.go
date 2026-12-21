package anthropic

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/stretchr/testify/require"
)

func TestInspectMessagesTools(t *testing.T) {
	async := MessagesToolFields{Async: true}
	for _, tc := range []struct {
		name string
		body string
		want MessagesToolFields
	}{
		{"wait", `{"tools":[{"name":"tests"},{"type":"wait_20261101","name":"wait"}]}`, async},
		{"escaped wait", `{"tools":[{"t\u0079pe":"wa\u0069t_20261101"}]}`, async},
		{"running", `{"messages":[{"content":[{"type":"tool_result","status":"running"}]}]}`, async},
		{"completed", `{"messages":[{"content":"hi"},{"content":[{"type":"text"},{"status":"completed","type":"tool_result"}]}]}`, async},
		{"failed", `{"messages":[{"content":[{"type":"tool_res\u0075lt","st\u0061tus":"failed"}]}]}`, async},
		{"sync error", `{"messages":[{"content":[{"type":"tool_result","is_error":false}]}]}`, MessagesToolFields{HasErrorFlag: true}},
		{"ordinary tools", `{"tools":[{"name":"wait","input_schema":{"type":"object","properties":{"status":{"type":"wait_20261101"}}}}],"messages":[{"content":[{"type":"tool_use","input":{"type":"tool_result","status":"running"}},{"type":"tool_result","content":"status"}]}]}`, MessagesToolFields{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			top, ok := jsonscan.ScanTop([]byte(tc.body))
			require.True(t, ok)
			got, err := InspectMessagesTools(top)
			require.NoError(t, err)
			require.Equal(t, tc.want, got)
		})
	}
}

func TestInspectMessagesToolsRejectsInvalidStatus(t *testing.T) {
	for _, fields := range []string{`"status":"done"`, `"status":null`, `"status":true`, `"status":"failed","is_error":false`} {
		top, ok := jsonscan.ScanTop([]byte(`{"tools":[{"type":"wait_20261101"}],"messages":[{"content":[{"type":"tool_result",` + fields + `}]}]}`))
		require.True(t, ok)
		_, err := InspectMessagesTools(top)
		require.ErrorContains(t, err, "status")
	}
}
