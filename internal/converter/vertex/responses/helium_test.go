package vertexresponses

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/require"
)

const helium = "gemini-helium"

// Helium takes the native MINIMAL level the other Gemini 4 models refuse; a thinking
// budget in any spelling and a second candidate are refused as on them.
func TestHeliumNativeOptions(t *testing.T) {
	for _, api := range []string{"chat", "responses"} {
		for _, test := range []struct {
			key         string
			value       any
			param, code string // of the 400; empty: MINIMAL is sent
		}{
			{"thinking_level", "minimal", "", ""},
			{"thinkingConfig", map[string]any{"thinkingLevel": "MINIMAL"}, "", ""},
			{"extra_body", map[string]any{"thinking_level": "minimal"}, "", ""},
			{"thinking_budget", 1024, "thinking_budget", "unsupported_parameter"},
			{"thinkingBudget", 1024, "thinking_budget", "unsupported_parameter"},
			{"thinking_config", map[string]any{"thinking_budget": 0}, "thinking_budget", "unsupported_parameter"},
			{"extra_body", map[string]any{"thinkingBudget": 1024}, "thinking_budget", "unsupported_parameter"},
			{"n", 2, "n", "unsupported_value"},
		} {
			wire, err := geminiWire(t, api, helium, map[string]any{
				"input": "hi", "messages": []any{map[string]string{"role": "user", "content": "hi"}}, test.key: test.value})
			if test.param != "" {
				testhelpers.RequireValidationError(t, err, test.param, test.code)
				continue
			}
			require.NoError(t, err)
			require.Contains(t, string(wire), `"thinkingLevel":"MINIMAL"`, "%s %s", api, test.key)
		}
	}
}
