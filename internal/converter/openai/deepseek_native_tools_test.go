package openai

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConvertWebSearchToolsForModel_DeepSeekNativeToolsKeptOnlyWhenAllowed(t *testing.T) {
	body := []byte(`{
		"model":"deepseek-flash-1214",
		"tools":[
			{"type":"deepseek_web_search"},
			{"type":"deepseek_read_url"},
			{"type":"web_search"},
			{"type":"web_search_preview"},
			{"type":"web_fetch"},
			{"type":"function","function":{"name":"f"}}
		],
		"web_search_options":{"search_context_size":"high"},
		"tool_choice":{"type":"deepseek_web_search"}
	}`)

	allowed := ConvertWebSearchToolsForModel(body, true)
	var parsed map[string]any
	require.NoError(t, json.Unmarshal(allowed, &parsed))
	tools := parsed["tools"].([]any)
	require.Len(t, tools, 3, string(allowed))
	assert.Equal(t, "deepseek_web_search", tools[0].(map[string]any)["type"])
	assert.Equal(t, "deepseek_read_url", tools[1].(map[string]any)["type"])
	assert.Equal(t, "function", tools[2].(map[string]any)["type"])
	_, hasOptions := parsed["web_search_options"]
	assert.False(t, hasOptions, "web_search_options must go beside the native tools")
	_, hasChoice := parsed["tool_choice"]
	assert.False(t, hasChoice)

	denied := ConvertWebSearchToolsForModel(body, false)
	var parsedDenied map[string]any
	require.NoError(t, json.Unmarshal(denied, &parsedDenied))
	toolsDenied := parsedDenied["tools"].([]any)
	assert.Equal(t, "web_search", toolsDenied[0].(map[string]any)["type"])
	assert.Equal(t, "web_search_preview", toolsDenied[1].(map[string]any)["type"])
	assert.Equal(t, "function", toolsDenied[2].(map[string]any)["type"])
}

func TestConvertWebSearchToolsForModel_NoNativeToolsUnaffected(t *testing.T) {
	body := []byte(`{"model":"deepseek-flash","tools":[{"type":"function","function":{"name":"f"}}]}`)
	out := ConvertWebSearchToolsForModel(body, true)
	assert.Equal(t, string(body), string(out))
}
