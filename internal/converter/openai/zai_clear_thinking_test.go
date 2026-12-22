package openai

import "testing"

func TestZAIEquivalentClearThinkingKeys(t *testing.T) {
	for _, model := range []string{"glm-4.7", "glm-5.4"} {
		for _, v := range []string{"true", "false"} {
			b := []byte(`{"thinking":{"clear\u005fthinking":` + v + `}}`)
			if got := ZAIPreservesHistoryReasoning("https://api.z.ai/api/paas/v4/", model, b); got != (v == "false") {
				t.Errorf("%s %s preserve=%v", model, b, got)
			}
		}
	}
}
