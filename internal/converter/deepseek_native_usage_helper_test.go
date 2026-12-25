package converter

import "github.com/mixaill76/auto_ai_router/internal/converter/openai"

func supportsDeepSeekPath() bool {
	return openai.SupportsReasoningEffortNone("deepseek/deepseek-v4.1-flash-1214") &&
		!openai.SupportsReasoningEffortNone("gpt-4o")
}
