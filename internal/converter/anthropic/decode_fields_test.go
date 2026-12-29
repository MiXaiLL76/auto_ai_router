package anthropic

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestDecodeFieldsMergesSpellingsLikeADecode(t *testing.T) {
	var extra struct {
		ToolChoice any `json:"tool_choice"`
	}
	body := reqbody.Parse([]byte(`{"extra_body":{"tool_choice":{"type":"any"}},"EXTRA_BODY":{"top_k":5}}`))
	require.True(t, decodeFields(body, map[string]any{"extra_body": &extra}))
	require.Equal(t, map[string]any{"type": "any"}, extra.ToolChoice)
}
