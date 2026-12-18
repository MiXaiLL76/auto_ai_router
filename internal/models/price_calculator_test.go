package models

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCalculateTokenCosts_IndependentInputAndOutputTiers(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:      256_001,
		CompletionTokens:  250_000,
		AudioOutputTokens: 50_000,
	}
	price := &ModelPrice{
		InputCostPerToken:           1e-6,
		InputCostPerTokenAbove256k:  4e-6,
		OutputCostPerToken:          2e-6,
		OutputCostPerTokenAbove200k: 3e-6,
	}
	costs := CalculateTokenCosts(usage, price)
	assert.InDelta(t, 256_001*4e-6, costs.InputCost, 1e-12)
	// The input tier has no output rate. Split the regular output using the
	// full completion count, while audio falls back to the base output rate.
	assert.InDelta(t, 160_000*2e-6+40_000*3e-6, costs.OutputCost, 1e-12)
	assert.InDelta(t, 50_000*2e-6, costs.AudioOutputCost, 1e-12)
}

func TestCalculateTokenCosts_RegularTokensOnly(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:     100,
		CompletionTokens: 50,
	}

	price := &ModelPrice{
		InputCostPerToken:  0.01,
		OutputCostPerToken: 0.02,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	assert.Equal(t, 1.0, costs.InputCost)  // 100 * 0.01
	assert.Equal(t, 1.0, costs.OutputCost) // 50 * 0.02
	assert.Equal(t, 2.0, costs.TotalCost)  // 1.0 + 1.0
}

func TestCalculateTokenCosts_GeneratedImageTokensUseImageRate(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:      22,
		CompletionTokens:  1120,
		OutputImageTokens: 1120,
	}
	price := &ModelPrice{
		InputCostPerToken:       0.00000045,
		OutputCostPerToken:      0.0000027,
		OutputCostPerImageToken: 0.000054,
	}

	costs := CalculateTokenCosts(usage, price)
	require.NotNil(t, costs)
	assert.InDelta(t, 0.0000099, costs.InputCost, 1e-12)
	assert.Zero(t, costs.OutputCost, "image tokens must not also be charged as text")
	assert.InDelta(t, 0.06048, costs.ImageCost, 1e-12)
	assert.InDelta(t, 0.0604899, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_ImagenUsesPerImageRate(t *testing.T) {
	usage := &converter.TokenUsage{ImageCount: 2}
	price := &ModelPrice{OutputCostPerImage: 0.018}

	costs := CalculateTokenCosts(usage, price)
	require.NotNil(t, costs)
	assert.InDelta(t, 0.036, costs.ImageCost, 1e-12)
	assert.InDelta(t, 0.036, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_Vertex_WithAudioAndCached(t *testing.T) {
	// Vertex semantic: audio and cached are INCLUDED in totals
	// promptTokenCount=100 includes AudioInputTokens=5 and CachedInputTokens=20
	usage := &converter.TokenUsage{
		PromptTokens:      100, // includes 5 audio + 20 cached
		CompletionTokens:  50,  // includes 2 audio
		AudioInputTokens:  5,
		AudioOutputTokens: 2,
		CachedInputTokens: 20,
	}

	price := &ModelPrice{
		InputCostPerToken:       0.01,   // $0.01 per regular token
		OutputCostPerToken:      0.02,   // $0.02 per regular token
		InputCostPerAudioToken:  0.001,  // $0.001 per audio token (10x cheaper)
		OutputCostPerAudioToken: 0.002,  // $0.002 per audio token
		InputCostPerCachedToken: 0.0001, // $0.0001 per cached token (100x cheaper)
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// Regular input: 100 - 5 - 20 = 75 tokens at $0.01
	assert.Equal(t, 0.75, costs.InputCost)

	// Regular output: 50 - 2 = 48 tokens at $0.02
	assert.Equal(t, 0.96, costs.OutputCost)

	// Audio input: 5 tokens at $0.001
	assert.Equal(t, 0.005, costs.AudioInputCost)

	// Audio output: 2 tokens at $0.002
	assert.Equal(t, 0.004, costs.AudioOutputCost)

	// Cached input: 20 tokens at $0.0001
	assert.Equal(t, 0.002, costs.CachedInputCost)

	// Total: 0.75 + 0.96 + 0.005 + 0.004 + 0.002 = 1.721
	assert.InDelta(t, 1.721, costs.TotalCost, 0.0001)

	// VERIFY: Original bug would calculate 1.007 (double counting audio and cached)
	// New implementation correctly calculates 1.721
}

func TestCalculateTokenCosts_WithReasoning(t *testing.T) {
	// OpenAI semantic: reasoning tokens are INCLUDED in completion tokens
	// completionTokens=100 includes ReasoningTokens=30
	usage := &converter.TokenUsage{
		PromptTokens:     50,
		CompletionTokens: 100, // includes 30 reasoning tokens
		ReasoningTokens:  30,
	}

	price := &ModelPrice{
		InputCostPerToken:           0.01,
		OutputCostPerToken:          0.02,
		OutputCostPerReasoningToken: 0.1, // reasoning is more expensive
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// Regular input: 50 tokens at $0.01
	assert.Equal(t, 0.5, costs.InputCost)

	// Regular output: 100 - 30 = 70 tokens at $0.02
	assert.InDelta(t, 1.4, costs.OutputCost, 0.0001)

	// Reasoning: 30 tokens at $0.1
	assert.Equal(t, 3.0, costs.ReasoningCost)

	// Total: 0.5 + 1.4 + 3.0 = 4.9
	assert.InDelta(t, 4.9, costs.TotalCost, 0.0001)
}

func TestCalculateTokenCosts_ReasoningTokensAdditive_DefaultFalseUnchanged(t *testing.T) {
	// ReasoningTokensAdditive defaults to the zero value (false), so a price
	// entry that never sets it must price identically to the included-semantic
	// case above: this is the regression guard for that default.
	usage := &converter.TokenUsage{
		PromptTokens:     50,
		CompletionTokens: 100, // includes 30 reasoning tokens
		ReasoningTokens:  30,
	}

	price := &ModelPrice{
		InputCostPerToken:           0.01,
		OutputCostPerToken:          0.02,
		OutputCostPerReasoningToken: 0.1,
		// ReasoningTokensAdditive intentionally left unset (false).
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 1.4, costs.OutputCost, 0.0001) // 100 - 30 = 70 tokens at $0.02
	assert.Equal(t, 3.0, costs.ReasoningCost)        // 30 tokens at $0.1
	assert.InDelta(t, 4.9, costs.TotalCost, 0.0001)
}

func TestCalculateTokenCosts_ReasoningTokensAdditive_NotSubtractedFromCompletion(t *testing.T) {
	// Grok-style semantic: reasoning tokens are reported ON TOP OF completion
	// tokens, not included in them. completionTokens=70 is the visible answer;
	// reasoningTokens=30 is separate and must not shrink regularOutputTokens.
	usage := &converter.TokenUsage{
		PromptTokens:     50,
		CompletionTokens: 70, // does NOT include the 30 reasoning tokens
		ReasoningTokens:  30,
	}

	price := &ModelPrice{
		InputCostPerToken:           0.01,
		OutputCostPerToken:          0.02,
		OutputCostPerReasoningToken: 0.1,
		ReasoningTokensAdditive:     true,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Regular output: all 70 completion tokens at $0.02, reasoning tokens are
	// not subtracted because they were never part of completionTokens.
	assert.InDelta(t, 1.4, costs.OutputCost, 0.0001)
	// Reasoning: 30 tokens at $0.1, billed on top instead of replacing output cost.
	assert.Equal(t, 3.0, costs.ReasoningCost)
	// Total: 0.5 (input) + 1.4 (output) + 3.0 (reasoning) = 4.9 — same shape as the
	// included case, but here it reflects 100 real generated tokens (70+30), not 70.
	assert.InDelta(t, 4.9, costs.TotalCost, 0.0001)
}

func TestCalculateTokenCosts_WithExplicitOutputTextTokens(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:     16,
		CompletionTokens: 219,
		OutputTextTokens: 219,
		ReasoningTokens:  212,
	}
	price := &ModelPrice{
		InputCostPerToken:  0.00000005,
		OutputCostPerToken: 0.00000052,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	assert.InDelta(t, 0.0000008, costs.InputCost, 1e-12)
	assert.InDelta(t, 0.00011388, costs.OutputCost+costs.ReasoningCost, 1e-12)
	assert.InDelta(t, 0.00011468, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_ClampsToExplicitOutputTextTokens(t *testing.T) {
	// Derived regular tokens (300-50=250) overstate billable text tokens here;
	// the smaller explicit OutputTextTokens must win.
	usage := &converter.TokenUsage{
		PromptTokens:     10,
		CompletionTokens: 300,
		OutputTextTokens: 100,
		ReasoningTokens:  50,
	}
	price := &ModelPrice{
		InputCostPerToken:  0.002,
		OutputCostPerToken: 0.001,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	assert.InDelta(t, 0.1, costs.OutputCost, 1e-12)
	assert.InDelta(t, 0.05, costs.ReasoningCost, 1e-12)
	assert.InDelta(t, 0.02, costs.InputCost, 1e-12)
	assert.InDelta(t, 0.17, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_WithPrediction(t *testing.T) {
	// Prediction tokens (accepted and rejected) are included in completion tokens
	usage := &converter.TokenUsage{
		PromptTokens:             100,
		CompletionTokens:         100, // includes 20 accepted + 5 rejected prediction
		AcceptedPredictionTokens: 20,
		RejectedPredictionTokens: 5,
	}

	price := &ModelPrice{
		InputCostPerToken:            0.01,
		OutputCostPerToken:           0.02,
		OutputCostPerPredictionToken: 0.03, // prediction tokens cost more
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// Regular input: 100 tokens at $0.01
	assert.Equal(t, 1.0, costs.InputCost)

	// Regular output: 100 - 20 - 5 = 75 tokens at $0.02
	assert.Equal(t, 1.5, costs.OutputCost)

	// Accepted prediction: 20 tokens at $0.03 = 0.6
	// Rejected prediction: 5 tokens at $0.02 (fallback) = 0.1
	// Total prediction: 0.6 + 0.1 = 0.7
	assert.InDelta(t, 0.7, costs.PredictionCost, 0.0001)

	// Total: 1.0 + 1.5 + 0.7 = 3.2
	assert.InDelta(t, 3.2, costs.TotalCost, 0.0001)
}

func TestCalculateTokenCosts_PredictionWithoutOwnPrice(t *testing.T) {
	price := &ModelPrice{OutputCostPerToken: 1}
	tests := []struct{ completion, reasoning, accepted, rejected int }{
		{8, 7, 4, 11},      // Baseten: counters exceed completion_tokens
		{5, 5, 2, 8},       // Baseten: reasoning only
		{455, 13, 368, 62}, // Baseten: counters fit, the total stays the same
		{100, 0, 20, 5},    // OpenAI predicted outputs
	}
	for _, tt := range tests {
		costs := CalculateTokenCosts(&converter.TokenUsage{
			CompletionTokens:         tt.completion,
			ReasoningTokens:          tt.reasoning,
			AcceptedPredictionTokens: tt.accepted,
			RejectedPredictionTokens: tt.rejected,
		}, price)
		assert.NotNil(t, costs)
		assert.Zero(t, costs.PredictionCost)
		assert.InDelta(t, float64(tt.completion), costs.TotalCost, 1e-9)
	}
}

func TestCalculateTokenCosts_AudioFallbackToRegularPrice(t *testing.T) {
	// When audio price not set, should fall back to regular price
	usage := &converter.TokenUsage{
		PromptTokens:     100,
		AudioInputTokens: 10,
	}

	price := &ModelPrice{
		InputCostPerToken: 0.01,
		// AudioCostPerToken not set (0)
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// Regular: (100 - 10) * 0.01 = 0.9
	assert.Equal(t, 0.9, costs.InputCost)

	// Audio fallback: 10 * 0.01 = 0.1
	assert.Equal(t, 0.1, costs.AudioInputCost)

	// Total: 1.0
	assert.Equal(t, 1.0, costs.TotalCost)
}

func TestCalculateTokenCosts_CachedFallbackToRegularPrice(t *testing.T) {
	// When cached price not set, should fall back to regular price
	usage := &converter.TokenUsage{
		PromptTokens:      100,
		CachedInputTokens: 20,
	}

	price := &ModelPrice{
		InputCostPerToken: 0.01,
		// CachedCostPerToken not set (0)
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// Regular: (100 - 20) * 0.01 = 0.8
	assert.Equal(t, 0.8, costs.InputCost)

	// Cached fallback: 20 * 0.01 = 0.2
	assert.Equal(t, 0.2, costs.CachedInputCost)

	// Total: 1.0
	assert.Equal(t, 1.0, costs.TotalCost)
}

func TestCalculateTokenCosts_SafetyNegativeTokens(t *testing.T) {
	// Edge case: more audio tokens reported than total (shouldn't happen, but be safe)
	usage := &converter.TokenUsage{
		PromptTokens:      50,
		AudioInputTokens:  60, // more than total!
		CachedInputTokens: 10,
	}

	price := &ModelPrice{
		InputCostPerToken: 0.01,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// Should use 0 for regular tokens (safety clamp)
	assert.Equal(t, 0.0, costs.InputCost)

	// Audio and cached should still be calculated
	assert.Equal(t, 0.6, costs.AudioInputCost)  // 60 * 0.01
	assert.Equal(t, 0.1, costs.CachedInputCost) // 10 * 0.01

	assert.Equal(t, 0.7, costs.TotalCost)
}

func TestCalculateTokenCosts_NegativeBreakdownFieldsAreIgnored(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:             10,
		CompletionTokens:         20,
		AudioInputTokens:         -10,
		AudioOutputTokens:        -20,
		CachedInputTokens:        -30,
		CachedAudioInputTokens:   -40,
		CacheCreationTokens:      -50,
		CacheCreation5mTokens:    -60,
		CacheCreation1hTokens:    -70,
		CachedOutputTokens:       -80,
		ReasoningTokens:          -90,
		AcceptedPredictionTokens: -100,
		RejectedPredictionTokens: -110,
		ImageCount:               -1,
		ImageTokens:              -120,
		OutputImageTokens:        -130,
	}
	price := &ModelPrice{
		InputCostPerToken:            1,
		OutputCostPerToken:           2,
		InputCostPerAudioToken:       3,
		OutputCostPerAudioToken:      4,
		InputCostPerCachedToken:      5,
		CacheReadInputAudioTokenCost: 6,
		CacheCreationInputTokenCost:  7,
		OutputCostPerCachedToken:     8,
		OutputCostPerReasoningToken:  9,
		OutputCostPerPredictionToken: 10,
		InputCostPerImageToken:       11,
		OutputCostPerImageToken:      12,
		OutputCostPerImage:           13,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.Equal(t, 10.0, costs.InputCost)
	assert.Equal(t, 40.0, costs.OutputCost)
	assert.Zero(t, costs.AudioInputCost)
	assert.Zero(t, costs.AudioOutputCost)
	assert.Zero(t, costs.CachedInputCost)
	assert.Zero(t, costs.CacheCreationCost)
	assert.Zero(t, costs.CachedOutputCost)
	assert.Zero(t, costs.ReasoningCost)
	assert.Zero(t, costs.PredictionCost)
	assert.Zero(t, costs.ImageCost)
	assert.Equal(t, 50.0, costs.TotalCost)
}

func TestCalculateTokenCosts_NilUsage(t *testing.T) {
	price := &ModelPrice{
		InputCostPerToken: 0.01,
	}

	costs := CalculateTokenCosts(nil, price)
	assert.Nil(t, costs)
}

func TestCalculateTokenCosts_NilPrice(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:     100,
		CompletionTokens: 50,
	}

	costs := CalculateTokenCosts(usage, nil)
	assert.Nil(t, costs)
}

func TestModelPrice_CalculateCost(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:     100,
		CompletionTokens: 50,
	}

	price := &ModelPrice{
		InputCostPerToken:  0.01,
		OutputCostPerToken: 0.02,
	}

	totalCost := price.CalculateCost(usage)
	assert.Equal(t, 2.0, totalCost) // (100 * 0.01) + (50 * 0.02)
}

func TestModelPrice_CalculateCost_NilUsage(t *testing.T) {
	price := &ModelPrice{
		InputCostPerToken: 0.01,
	}

	totalCost := price.CalculateCost(nil)
	assert.Equal(t, 0.0, totalCost)
}

func TestCalculateTokenCosts_Above200k_Input(t *testing.T) {
	// Test 300k input tokens with no specialized tokens
	// below200k = 200k, above200k = 100k
	// regularAbove = 100k, regularBelow = 200k
	usage := &converter.TokenUsage{
		PromptTokens:     300_000,
		CompletionTokens: 50,
	}

	price := &ModelPrice{
		InputCostPerToken:          0.001,
		OutputCostPerToken:         0.002,
		InputCostPerTokenAbove200k: 0.0005, // cheaper for tokens above 200k
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// below200k cost: 200_000 * 0.001 = 200.0
	// above200k cost: 100_000 * 0.0005 = 50.0
	// Total input: 250.0
	assert.InDelta(t, 250.0, costs.InputCost, 0.0001)

	// output cost: 50 * 0.002 = 0.1
	assert.InDelta(t, 0.1, costs.OutputCost, 0.0001)

	// Total: 250.1
	assert.InDelta(t, 250.1, costs.TotalCost, 0.0001)
}

func TestCalculateTokenCosts_Above200k_WithAudio(t *testing.T) {
	// Test 300k input tokens with 30k audio tokens
	// regularInputTokens = 300k - 30k = 270k
	// proportion above = (300k - 200k) / 300k = 100k / 300k = 1/3
	// regularAbove = 270k * 1/3 = 90k, regularBelow = 180k
	usage := &converter.TokenUsage{
		PromptTokens:     300_000,
		AudioInputTokens: 30_000,
		CompletionTokens: 50,
	}

	price := &ModelPrice{
		InputCostPerToken:          0.001,
		OutputCostPerToken:         0.002,
		InputCostPerTokenAbove200k: 0.0005,
		InputCostPerAudioToken:     0.0001,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// regularBelow cost: 180_000 * 0.001 = 180.0
	// regularAbove cost: 90_000 * 0.0005 = 45.0
	// Total regular input: 225.0
	assert.InDelta(t, 225.0, costs.InputCost, 0.0001)

	// audio input: 30_000 * 0.0001 = 3.0
	assert.InDelta(t, 3.0, costs.AudioInputCost, 0.0001)

	// output cost: 50 * 0.002 = 0.1
	assert.InDelta(t, 0.1, costs.OutputCost, 0.0001)

	// Total: 225.0 + 3.0 + 0.1 = 228.1
	assert.InDelta(t, 228.1, costs.TotalCost, 0.0001)
}

func TestCalculateTokenCosts_Above200k_Output(t *testing.T) {
	// Test 250k output tokens with no specialized tokens
	// below200k = 200k, above200k = 50k
	usage := &converter.TokenUsage{
		PromptTokens:     100,
		CompletionTokens: 250_000,
	}

	price := &ModelPrice{
		InputCostPerToken:           0.001,
		OutputCostPerToken:          0.002,
		OutputCostPerTokenAbove200k: 0.001, // cheaper for tokens above 200k
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// input cost: 100 * 0.001 = 0.1
	assert.InDelta(t, 0.1, costs.InputCost, 0.0001)

	// below200k cost: 200_000 * 0.002 = 400.0
	// above200k cost: 50_000 * 0.001 = 50.0
	// Total output: 450.0
	assert.InDelta(t, 450.0, costs.OutputCost, 0.0001)

	// Total: 0.1 + 450.0 = 450.1
	assert.InDelta(t, 450.1, costs.TotalCost, 0.0001)
}

func TestCalculateTokenCosts_Below200k_NoTiering(t *testing.T) {
	// Test that tiering is NOT applied when tokens are below 200k
	// Even if InputCostPerTokenAbove200k is set
	usage := &converter.TokenUsage{
		PromptTokens:     150_000,
		CompletionTokens: 50_000,
	}

	price := &ModelPrice{
		InputCostPerToken:           0.001,
		OutputCostPerToken:          0.002,
		InputCostPerTokenAbove200k:  0.0005,
		OutputCostPerTokenAbove200k: 0.001,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)

	// Tiering should NOT apply since 150k < 200k
	// input cost: 150_000 * 0.001 = 150.0 (only base price, not tiered)
	assert.InDelta(t, 150.0, costs.InputCost, 0.0001)

	// output cost: 50_000 * 0.002 = 100.0 (only base price, not tiered)
	assert.InDelta(t, 100.0, costs.OutputCost, 0.0001)

	// Total: 250.0
	assert.InDelta(t, 250.0, costs.TotalCost, 0.0001)
}

// TestCalculateTokenCosts_CacheReadInputTokenCostAlias verifies that
// cache_read_input_token_cost (LiteLLM JSON alias) is used when
// input_cost_per_cached_token is not set. This was the root cause of the
// gpt-5.1 overbilling bug.
func TestCalculateTokenCosts_CacheReadInputTokenCostAlias(t *testing.T) {
	// gpt-5.1 example: 4736 prompt, 4608 cached, 285 completion
	usage := &converter.TokenUsage{
		PromptTokens:      4736,
		CompletionTokens:  285,
		CachedInputTokens: 4608,
	}

	price := &ModelPrice{
		InputCostPerToken:       0.000001125,  // $1.125/1M
		OutputCostPerToken:      0.000009,     // $9/1M
		CacheReadInputTokenCost: 0.0000001125, // $0.1125/1M — LiteLLM alias, no InputCostPerCachedToken set
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	// Regular input: 4736 - 4608 = 128 tokens × $0.000001125 = $0.000144
	assert.InDelta(t, 0.000144, costs.InputCost, 1e-9)
	// Cached input via alias: 4608 × $0.0000001125 = $0.0005184
	assert.InDelta(t, 0.0005184, costs.CachedInputCost, 1e-9)
	// Output: 285 × $0.000009 = $0.002565
	assert.InDelta(t, 0.002565, costs.OutputCost, 1e-9)
	// Total ≈ $0.003227 (not $0.007893 from the bug)
	assert.InDelta(t, 0.0032274, costs.TotalCost, 1e-9)
}

func TestCalculateTokenCosts_CacheCreationTokens(t *testing.T) {
	// Anthropic: cache creation tokens are included in PromptTokens and billed separately
	usage := &converter.TokenUsage{
		PromptTokens:        1000, // input(500) + cache_read(300) + cache_creation(200)
		CompletionTokens:    100,
		CachedInputTokens:   300, // cache_read
		CacheCreationTokens: 200, // cache_creation (Anthropic prompt caching write)
	}

	price := &ModelPrice{
		InputCostPerToken:           0.000003,   // $3/1M
		OutputCostPerToken:          0.000015,   // $15/1M
		CacheReadInputTokenCost:     0.0000003,  // $0.3/1M
		CacheCreationInputTokenCost: 0.00000375, // $3.75/1M (more expensive for write)
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	// Regular: 1000 - 300 - 200 = 500 tokens × $0.000003 = $0.0015
	assert.InDelta(t, 0.0015, costs.InputCost, 1e-9)
	// Cache read: 300 × $0.0000003 = $0.00009
	assert.InDelta(t, 0.00009, costs.CachedInputCost, 1e-9)
	// Cache creation: 200 × $0.00000375 = $0.00075
	assert.InDelta(t, 0.00075, costs.CacheCreationCost, 1e-9)
	// Output: 100 × $0.000015 = $0.0015
	assert.InDelta(t, 0.0015, costs.OutputCost, 1e-9)
	// Total: 0.0015 + 0.00009 + 0.00075 + 0.0015 = $0.00384
	assert.InDelta(t, 0.00384, costs.TotalCost, 1e-9)
}

func TestCalculateTokenCosts_GPT56CacheWrite(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:        1000,
		CompletionTokens:    100,
		CachedInputTokens:   300,
		CacheCreationTokens: 600,
	}

	price := &ModelPrice{
		InputCostPerToken:           0.000005,
		OutputCostPerToken:          0.00003,
		CacheReadInputTokenCost:     0.0000005,
		CacheCreationInputTokenCost: 0.00000625,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	assert.InDelta(t, 0.0005, costs.InputCost, 1e-9)
	assert.InDelta(t, 0.00015, costs.CachedInputCost, 1e-9)
	assert.InDelta(t, 0.00375, costs.CacheCreationCost, 1e-9)
	assert.InDelta(t, 0.003, costs.OutputCost, 1e-9)
	assert.InDelta(t, 0.0074, costs.TotalCost, 1e-9)
}

func TestCalculateTokenCosts_GPT56LongContext(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:        300_000,
		CompletionTokens:    10_000,
		CachedInputTokens:   60_000,
		CacheCreationTokens: 90_000,
	}

	price := &ModelPrice{
		InputCostPerToken:                    0.0000065,
		OutputCostPerToken:                   0.000039,
		CacheReadInputTokenCost:              0.00000065,
		CacheCreationInputTokenCost:          0.000008125,
		InputCostPerTokenAbove272k:           0.000013,
		OutputCostPerTokenAbove272k:          0.0000585,
		CacheReadInputTokenCostAbove272k:     0.0000013,
		CacheCreationInputTokenCostAbove272k: 0.00001625,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	assert.InDelta(t, 1.95, costs.InputCost, 1e-9)
	assert.InDelta(t, 0.078, costs.CachedInputCost, 1e-9)
	assert.InDelta(t, 1.4625, costs.CacheCreationCost, 1e-9)
	assert.InDelta(t, 0.585, costs.OutputCost, 1e-9)
	assert.InDelta(t, 4.0755, costs.TotalCost, 1e-9)
}

func TestCalculateTokenCosts_GPT56ThresholdIsExclusive(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:     tokenTiering272kThreshold,
		CompletionTokens: 1,
	}
	price := &ModelPrice{
		InputCostPerToken:           0.0000065,
		OutputCostPerToken:          0.000039,
		InputCostPerTokenAbove272k:  0.000013,
		OutputCostPerTokenAbove272k: 0.0000585,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.NotNil(t, costs)
	assert.InDelta(t, 1.768, costs.InputCost, 1e-9)
	assert.InDelta(t, 0.000039, costs.OutputCost, 1e-12)
}

func TestCalculateTokenCosts_CacheLongContextAbove200kAndTTL(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:          210_000,
		CachedInputTokens:     100,
		CacheCreationTokens:   60,
		CacheCreation5mTokens: 20,
		CacheCreation1hTokens: 40,
	}
	price := &ModelPrice{
		InputCostPerToken:                            0.01,
		CacheReadInputTokenCost:                      1,
		CacheReadInputTokenCostAbove200k:             2,
		CacheCreationInputTokenCost:                  3,
		CacheCreationInputTokenCostAbove200k:         4,
		CacheCreationInputTokenCostAbove1hr:          5,
		CacheCreationInputTokenCostAbove1hrAbove200k: 6,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 200, costs.CachedInputCost, 1e-9)
	assert.InDelta(t, 320, costs.CacheCreationCost, 1e-9) // 20*4 (5m) + 40*6 (1h)
}

func TestCalculateTokenCosts_CacheAbove272kTakesPrecedence(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:        300_000,
		CachedInputTokens:   100,
		CacheCreationTokens: 50,
	}
	price := &ModelPrice{
		InputCostPerToken:                    0.01,
		CacheReadInputTokenCost:              1,
		CacheReadInputTokenCostAbove200k:     2,
		CacheReadInputTokenCostAbove272k:     3,
		CacheCreationInputTokenCost:          4,
		CacheCreationInputTokenCostAbove200k: 5,
		CacheCreationInputTokenCostAbove272k: 6,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 300, costs.CachedInputCost, 1e-9)
	assert.InDelta(t, 300, costs.CacheCreationCost, 1e-9)
}

func TestCalculateTokenCosts_CacheCreationAbove272kOverrides1hTTLRate(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:          300_000,
		CacheCreationTokens:   50,
		CacheCreation5mTokens: 20,
		CacheCreation1hTokens: 30,
	}
	price := &ModelPrice{
		InputCostPerToken:                            0.01,
		CacheCreationInputTokenCost:                  4,
		CacheCreationInputTokenCostAbove200k:         5,
		CacheCreationInputTokenCostAbove272k:         6,
		CacheCreationInputTokenCostAbove1hr:          7,
		CacheCreationInputTokenCostAbove1hrAbove200k: 8,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 300, costs.CacheCreationCost, 1e-9) // 50*6, including 1h tokens
}

func TestCalculateTokenCosts_CacheThresholdIsExclusive(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:        tokenTiering200kThreshold,
		CachedInputTokens:   10,
		CacheCreationTokens: 10,
	}
	price := &ModelPrice{
		InputCostPerToken:                    0.01,
		CacheReadInputTokenCost:              1,
		CacheReadInputTokenCostAbove200k:     2,
		CacheCreationInputTokenCost:          3,
		CacheCreationInputTokenCostAbove200k: 4,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 10, costs.CachedInputCost, 1e-9)
	assert.InDelta(t, 30, costs.CacheCreationCost, 1e-9)
}

func TestCalculateTokenCosts_CacheCreationTTLBreakdownIsCappedAtAggregate(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:          100,
		CacheCreationTokens:   10,
		CacheCreation5mTokens: 8,
		CacheCreation1hTokens: 8,
	}
	price := &ModelPrice{
		InputCostPerToken:                   0.01,
		CacheCreationInputTokenCost:         2,
		CacheCreationInputTokenCostAbove1hr: 5,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 26, costs.CacheCreationCost, 1e-9) // 8*2 + capped 2*5
}

func TestCalculateTokenCosts_CacheCreationTTLBreakdownProvidesMissingAggregate(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:          100,
		CacheCreation5mTokens: 8,
		CacheCreation1hTokens: 2,
	}
	price := &ModelPrice{
		InputCostPerToken:                   0.01,
		CacheCreationInputTokenCost:         2,
		CacheCreationInputTokenCostAbove1hr: 5,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.Zero(t, usage.CacheCreationTokens, "CalculateTokenCosts must not mutate caller-owned usage")
	assert.InDelta(t, 26, costs.CacheCreationCost, 1e-9) // 8*2 + 2*5
}

func TestCalculateTokenCosts_CacheCreation1hCostsMoreThan5mForSameVolume(t *testing.T) {
	price := &ModelPrice{
		InputCostPerToken:                   0.000003,
		CacheCreationInputTokenCost:         0.00000375,
		CacheCreationInputTokenCostAbove1hr: 0.000006,
	}
	fiveMinutes := &converter.TokenUsage{
		PromptTokens:          1_000,
		CacheCreationTokens:   1_000,
		CacheCreation5mTokens: 1_000,
	}
	oneHour := &converter.TokenUsage{
		PromptTokens:          1_000,
		CacheCreationTokens:   1_000,
		CacheCreation1hTokens: 1_000,
	}

	fiveMinuteCosts := CalculateTokenCosts(fiveMinutes, price)
	oneHourCosts := CalculateTokenCosts(oneHour, price)

	assert.InDelta(t, 0.00375, fiveMinuteCosts.TotalCost, 1e-12)
	assert.InDelta(t, 0.006, oneHourCosts.TotalCost, 1e-12)
}

// TestCalculateTokenCosts_KimiK3CacheWriteTTL guards the kimi-k3 pricing
// configured in model_prices.json against regressions: Kimi's 1h cache
// write ($6/M at rate 1.3 => $7.80/M) must bill at exactly double its 5m
// cache write ($3/M at rate 1.3 => $3.90/M, same as plain input), per the
// Kimi Cache Write TTL billing spec.
func TestCalculateTokenCosts_KimiK3CacheWriteTTL(t *testing.T) {
	price := &ModelPrice{
		InputCostPerToken:                   0.0000039,
		OutputCostPerToken:                  0.0000195,
		CacheReadInputTokenCost:             0.00000039,
		CacheCreationInputTokenCost:         0.0000039,
		CacheCreationInputTokenCostAbove1hr: 0.0000078,
	}

	t.Run("default TTL (5m) bills at the input rate", func(t *testing.T) {
		usage := &converter.TokenUsage{
			PromptTokens:          1_000_000,
			CacheCreationTokens:   1_000_000,
			CacheCreation5mTokens: 1_000_000,
		}
		costs := CalculateTokenCosts(usage, price)
		assert.InDelta(t, 3.9, costs.CacheCreationCost, 1e-9)
	})

	t.Run("explicit 1h TTL bills at double the 5m rate", func(t *testing.T) {
		usage := &converter.TokenUsage{
			PromptTokens:          1_000_000,
			CacheCreationTokens:   1_000_000,
			CacheCreation1hTokens: 1_000_000,
		}
		costs := CalculateTokenCosts(usage, price)
		assert.InDelta(t, 7.8, costs.CacheCreationCost, 1e-9)
	})

	t.Run("mixed 5m and 1h writes bill each bucket at its own rate", func(t *testing.T) {
		usage := &converter.TokenUsage{
			PromptTokens:          1_000_000,
			CacheCreationTokens:   1_000_000,
			CacheCreation5mTokens: 400_000,
			CacheCreation1hTokens: 600_000,
		}
		costs := CalculateTokenCosts(usage, price)
		assert.InDelta(t, 400_000*0.0000039+600_000*0.0000078, costs.CacheCreationCost, 1e-9)
	})
}

func TestCalculateTokenCosts_CachedAudioUsesDedicatedRate(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:           100,
		CachedInputTokens:      80,
		CachedAudioInputTokens: 30,
	}
	price := &ModelPrice{
		InputCostPerToken:            1,
		CacheReadInputTokenCost:      0.1,
		CacheReadInputAudioTokenCost: 0.3,
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 14, costs.CachedInputCost, 1e-9) // 50*0.1 + 30*0.3
	assert.InDelta(t, 20, costs.InputCost, 1e-9)
}

func TestCalculateTokenCosts_WebSearchUsesContextPricing(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:         10,
		CompletionTokens:     5,
		WebSearchRequests:    2,
		WebSearchContextSize: "high",
	}
	price := &ModelPrice{
		InputCostPerToken:  1,
		OutputCostPerToken: 2,
		SearchContextCostPerQuery: map[string]float64{
			"search_context_size_low":    0.10,
			"search_context_size_medium": 0.20,
			"search_context_size_high":   0.30,
		},
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 10, costs.InputCost, 1e-9)
	assert.InDelta(t, 10, costs.OutputCost, 1e-9)
	assert.InDelta(t, 0.60, costs.WebSearchCost, 1e-9)
	assert.InDelta(t, 20.60, costs.TotalCost, 1e-9)
	assert.Equal(t, 15, usage.Total())
}

func TestCalculateTokenCosts_WebSearchBillingUnit(t *testing.T) {
	tests := []struct {
		name       string
		price      ModelPrice
		wantSearch float64
	}{
		{
			name: "per query",
			price: ModelPrice{
				WebSearchBillingUnit: "per_query",
			},
			wantSearch: 0.60,
		},
		{
			name: "per prompt",
			price: ModelPrice{
				WebSearchBillingUnit: "per_prompt",
			},
			wantSearch: 0.20,
		},
		{
			name: "Gemini 2 pricing defaults to per prompt like LiteLLM",
			price: ModelPrice{
				LiteLLMProvider: "gemini",
			},
			wantSearch: 0.20,
		},
		{
			name: "non Gemini pricing keeps per query default",
			price: ModelPrice{
				LiteLLMProvider: "anthropic",
			},
			wantSearch: 0.60,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tt.price.SearchContextCostPerQuery = map[string]float64{
				"search_context_size_medium": 0.20,
			}
			costs := CalculateTokenCosts(&converter.TokenUsage{
				WebSearchRequests: 3,
			}, &tt.price)

			assert.InDelta(t, tt.wantSearch, costs.WebSearchCost, 1e-9)
			assert.InDelta(t, tt.wantSearch, costs.TotalCost, 1e-9)
		})
	}
}

func TestCalculateTokenCosts_WebSearchDefaultsToMedium(t *testing.T) {
	usage := &converter.TokenUsage{
		WebSearchRequests: 1,
	}
	price := &ModelPrice{
		SearchContextCostPerQuery: map[string]float64{
			"search_context_size_low":    0.10,
			"search_context_size_medium": 0.20,
			"search_context_size_high":   0.30,
		},
	}

	costs := CalculateTokenCosts(usage, price)

	assert.InDelta(t, 0.20, costs.WebSearchCost, 1e-9)
	assert.InDelta(t, 0.20, costs.TotalCost, 1e-9)
}

// --- Alibaba Cloud style full-session tiers: 32k / 128k / 256k ---

func TestCalculateTokenCosts_Above32kFullSession(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:     40_000,
		CompletionTokens: 1_000,
	}
	price := &ModelPrice{
		InputCostPerToken:          0.01,
		OutputCostPerToken:         0.02,
		InputCostPerTokenAbove32k:  0.005,
		OutputCostPerTokenAbove32k: 0.01,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Full session: the WHOLE prompt/completion is billed at the above-32k
	// rate, not just the tokens beyond 32k.
	assert.InDelta(t, 200.0, costs.InputCost, 1e-9) // 40_000 * 0.005
	assert.InDelta(t, 10.0, costs.OutputCost, 1e-9) // 1_000 * 0.01
	assert.InDelta(t, 210.0, costs.TotalCost, 1e-9)
}

func TestCalculateTokenCosts_32kThresholdIsExclusive(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens: tokenTiering32kThreshold,
	}
	price := &ModelPrice{
		InputCostPerToken:         0.01,
		InputCostPerTokenAbove32k: 0.005,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Exactly at the threshold: still base rate, tier only applies strictly above it.
	assert.InDelta(t, 320.0, costs.InputCost, 1e-9) // 32_000 * 0.01
}

func TestCalculateTokenCosts_Above128kFullSession(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 150_000}
	price := &ModelPrice{
		InputCostPerToken:          0.001,
		InputCostPerTokenAbove128k: 0.0006,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 90.0, costs.InputCost, 1e-9) // 150_000 * 0.0006
}

func TestCalculateTokenCosts_Above256kFullSession(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 300_000}
	price := &ModelPrice{
		InputCostPerToken:          0.001,
		InputCostPerTokenAbove256k: 0.0004,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 120.0, costs.InputCost, 1e-9) // 300_000 * 0.0004
}

func TestCalculateTokenCosts_MultiTierLadder_128kAnd256k(t *testing.T) {
	// Mirrors qwen3.5-plus: two brackets configured, base rate below both.
	price := &ModelPrice{
		InputCostPerToken:          0.002,
		InputCostPerTokenAbove128k: 0.0015,
		InputCostPerTokenAbove256k: 0.001,
	}

	tests := []struct {
		name         string
		promptTokens int
		wantInput    float64
	}{
		{"below_128k_uses_base_rate", 100_000, 200.0},            // 100_000 * 0.002
		{"between_128k_and_256k_uses_128k_rate", 150_000, 225.0}, // 150_000 * 0.0015
		{"above_256k_uses_256k_rate", 300_000, 300.0},            // 300_000 * 0.001
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			costs := CalculateTokenCosts(&converter.TokenUsage{PromptTokens: tt.promptTokens}, price)
			require.NotNil(t, costs)
			assert.InDelta(t, tt.wantInput, costs.InputCost, 1e-9)
		})
	}
}

func TestCalculateTokenCosts_LadderSkipsUnconfiguredTier(t *testing.T) {
	// Mirrors qwen3.7-flash: 32k and 256k configured, 128k intentionally left
	// unset. A prompt between the two configured thresholds must still fall
	// through to the 32k rate rather than the base rate.
	price := &ModelPrice{
		InputCostPerToken:          0.003,
		InputCostPerTokenAbove32k:  0.0025,
		InputCostPerTokenAbove256k: 0.001,
	}

	tests := []struct {
		name         string
		promptTokens int
		wantInput    float64
	}{
		{"between_32k_and_256k_uses_32k_rate", 150_000, 375.0}, // 150_000 * 0.0025
		{"above_256k_uses_256k_rate", 300_000, 300.0},          // 300_000 * 0.001
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			costs := CalculateTokenCosts(&converter.TokenUsage{PromptTokens: tt.promptTokens}, price)
			require.NotNil(t, costs)
			assert.InDelta(t, tt.wantInput, costs.InputCost, 1e-9)
		})
	}
}

func TestCalculateTokenCosts_272kTakesPrecedenceOver256k(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 280_000} // above both 256k and 272k
	price := &ModelPrice{
		InputCostPerToken:          0.01,
		InputCostPerTokenAbove256k: 0.001,
		InputCostPerTokenAbove272k: 0.0009,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 252.0, costs.InputCost, 1e-9) // 280_000 * 0.0009, not the 256k rate
}

func TestCalculateTokenCosts_512kTakesPrecedenceOver272k(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 600_000} // above both 272k and 512k
	price := &ModelPrice{
		InputCostPerToken:          0.01,
		InputCostPerTokenAbove272k: 0.001,
		InputCostPerTokenAbove512k: 0.0005,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 300.0, costs.InputCost, 1e-9) // 600_000 * 0.0005, not the 272k rate
}

func TestCalculateTokenCosts_512kOnly(t *testing.T) {
	// MiniMax-M3 style: only 512k tier configured, no 272k/256k/128k/32k
	price := &ModelPrice{
		InputCostPerToken:          0.002,
		InputCostPerTokenAbove512k: 0.001,
	}

	tests := []struct {
		name         string
		promptTokens int
		wantInput    float64
	}{
		{"below_512k_uses_base_rate", 400_000, 800.0},    // 400_000 * 0.002
		{"above_512k_uses_512k_rate", 600_000, 600.0},    // 600_000 * 0.001
		{"exactly_512k_uses_base_rate", 512_000, 1024.0}, // 512_000 * 0.002 (threshold is exclusive)
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			costs := CalculateTokenCosts(&converter.TokenUsage{PromptTokens: tt.promptTokens}, price)
			require.NotNil(t, costs)
			assert.InDelta(t, tt.wantInput, costs.InputCost, 1e-9)
		})
	}
}

func TestCalculateTokenCosts_CacheTierOverridesBaseCacheRate(t *testing.T) {
	// Mirrors qwen3-vl-flash: a non-zero BASE cache_read rate is configured
	// alongside a tiered one. The base rate must not "win" once the prompt
	// crosses the threshold — the fallback-to-base-rate path only applies
	// when no explicit cache rate is configured at all.
	usage := &converter.TokenUsage{
		PromptTokens:      40_000,
		CachedInputTokens: 1_000,
	}
	price := &ModelPrice{
		InputCostPerToken:               0.01,
		CacheReadInputTokenCost:         0.0001, // base cache rate (non-zero)
		CacheReadInputTokenCostAbove32k: 0.00005,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 0.05, costs.CachedInputCost, 1e-9) // 1_000 * 0.00005, NOT 1_000 * 0.0001
}

func TestCalculateTokenCosts_CacheAbove32kFullSession(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:        50_000,
		CachedInputTokens:   1_000,
		CacheCreationTokens: 500,
	}
	price := &ModelPrice{
		InputCostPerToken:                   0.01,
		CacheReadInputTokenCost:             0.001,
		CacheReadInputTokenCostAbove32k:     0.0005,
		CacheCreationInputTokenCost:         0.002,
		CacheCreationInputTokenCostAbove32k: 0.0015,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 0.5, costs.CachedInputCost, 1e-9)    // 1_000 * 0.0005
	assert.InDelta(t, 0.75, costs.CacheCreationCost, 1e-9) // 500 * 0.0015
}

// --- Provider-specific 200k semantics: Gemini full-session vs Anthropic proportional ---

func TestCalculateTokenCosts_Gemini200k_FullSession(t *testing.T) {
	// Google's documented Gemini rule: once input context exceeds 200k tokens,
	// the ENTIRE request (input, output, cache) bills at the long-context rate.
	usage := &converter.TokenUsage{
		PromptTokens:        300_000,
		CompletionTokens:    1_000,
		CachedInputTokens:   50_000,
		CacheCreationTokens: 10_000,
	}
	price := &ModelPrice{
		LiteLLMProvider:                      "gemini",
		InputCostPerToken:                    0.000001625,
		InputCostPerTokenAbove200k:           0.00000325,
		OutputCostPerToken:                   0.000013,
		OutputCostPerTokenAbove200k:          0.0000195,
		CacheReadInputTokenCost:              0.000000125,
		CacheReadInputTokenCostAbove200k:     0.00000025,
		CacheCreationInputTokenCost:          0.0000015625,
		CacheCreationInputTokenCostAbove200k: 0.00000025,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// regular input = 300_000 - 50_000 (cached) - 10_000 (cache creation) = 240_000
	assert.InDelta(t, 240_000*0.00000325, costs.InputCost, 1e-9, "ALL regular input tokens at the long-context rate, not just the excess")
	assert.InDelta(t, 1_000*0.0000195, costs.OutputCost, 1e-9, "output also billed fully at the long-context rate")
	assert.InDelta(t, 50_000*0.00000025, costs.CachedInputCost, 1e-9, "cache read also billed fully at the long-context rate")
	assert.InDelta(t, 10_000*0.00000025, costs.CacheCreationCost, 1e-9, "cache creation also billed fully at the long-context rate")
}

func TestCalculateTokenCosts_Anthropic200k_StaysProportional(t *testing.T) {
	// This is the generic (non-Gemini) proportional-200k tier shape, not an
	// observed real Claude Sonnet billing rule: Sonnet 4.5 doesn't support
	// >200k context via the standard Anthropic API at all, and Sonnet 4.6
	// (which supports up to 1M context) bills it at the regular rate with no
	// above-200k surcharge -- no real Anthropic model exercises this branch
	// today. The scenario below is synthetic, only to confirm an
	// Anthropic-tagged price doesn't accidentally flip to Gemini's
	// full-session behavior just because *_above_200k_tokens is configured.
	usage := &converter.TokenUsage{
		PromptTokens:     300_000,
		CompletionTokens: 50,
	}
	price := &ModelPrice{
		LiteLLMProvider:            "anthropic",
		InputCostPerToken:          0.001,
		InputCostPerTokenAbove200k: 0.0005,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Unchanged from TestCalculateTokenCosts_Above200k_Input: 200_000*0.001 + 100_000*0.0005
	assert.InDelta(t, 250.0, costs.InputCost, 1e-9, "Anthropic must keep proportional billing at 200k")
}

func TestCalculateTokenCosts_UnknownProvider200k_StaysProportional(t *testing.T) {
	// No provider set at all (or a provider that isn't Gemini/Vertex): default
	// to the existing proportional behavior, same as before this change.
	usage := &converter.TokenUsage{
		PromptTokens:     300_000,
		CompletionTokens: 50,
	}
	price := &ModelPrice{
		InputCostPerToken:          0.001,
		InputCostPerTokenAbove200k: 0.0005,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 250.0, costs.InputCost, 1e-9)
}

func TestCalculateTokenCosts_VertexProvider200k_FullSession(t *testing.T) {
	// "vertex_ai" (Gemini served via Vertex) must also get full-session 200k.
	usage := &converter.TokenUsage{PromptTokens: 250_000}
	price := &ModelPrice{
		LiteLLMProvider:            "vertex_ai",
		InputCostPerToken:          0.000001625,
		InputCostPerTokenAbove200k: 0.00000325,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 250_000*0.00000325, costs.InputCost, 1e-9)
}

func TestCalculateTokenCosts_Gemini200kBelowThreshold_UsesBaseRate(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 150_000}
	price := &ModelPrice{
		LiteLLMProvider:            "gemini",
		InputCostPerToken:          0.000001625,
		InputCostPerTokenAbove200k: 0.00000325,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 150_000*0.000001625, costs.InputCost, 1e-9)
}

func TestCalculateTokenCosts_Gemini256kTakesPrecedenceOver200k(t *testing.T) {
	// If a Gemini-family model ever also configures a 256k full-session tier,
	// the higher (256k) threshold must still win over the provider-triggered
	// 200k tier, matching the existing descending-priority ladder.
	usage := &converter.TokenUsage{PromptTokens: 260_000}
	price := &ModelPrice{
		LiteLLMProvider:            "gemini",
		InputCostPerToken:          0.000001625,
		InputCostPerTokenAbove200k: 0.00000325,
		InputCostPerTokenAbove256k: 0.000004,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 260_000*0.000004, costs.InputCost, 1e-9)
}

func TestCalculateTokenCosts_GoogleProviderAlias200k_FullSession(t *testing.T) {
	// LiteLLM DB config routes both "google" and "google_ai_studio" custom_llm_provider
	// values to the Gemini provider type (see mapProviderType), so billing must
	// recognize them too -- not just the literal "gemini"/"vertex" strings.
	for _, provider := range []string{"google", "google_ai_studio", "GoogleAI"} {
		t.Run(provider, func(t *testing.T) {
			usage := &converter.TokenUsage{PromptTokens: 300_000}
			price := &ModelPrice{
				LiteLLMProvider:            provider,
				InputCostPerToken:          0.000001625,
				InputCostPerTokenAbove200k: 0.00000325,
			}

			costs := CalculateTokenCosts(usage, price)

			require.NotNil(t, costs)
			assert.InDelta(t, 300_000*0.00000325, costs.InputCost, 1e-9, "provider %q must bill full-session at 200k", provider)
		})
	}
}

func TestCalculateTokenCosts_CachedImageTokensAreNotBilledTwice(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:      340,
		CompletionTokens:  80,
		ImageTokens:       81,
		CachedInputTokens: 320,
	}
	price := &ModelPrice{
		InputCostPerToken:       0.000000182,
		OutputCostPerToken:      0.000000364,
		CacheReadInputTokenCost: 0.00000000364,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	wantInputSide := float64(340-320)*price.InputCostPerToken +
		float64(320)*price.CacheReadInputTokenCost
	gotInputSide := costs.InputCost + costs.CachedInputCost + costs.ImageCost
	assert.InDelta(t, wantInputSide, gotInputSide, 1e-18)
	assert.Equal(t, 0.0, costs.InputCost)
	assert.InDelta(t, float64(20)*price.InputCostPerToken, costs.ImageCost, 1e-18)
	assert.InDelta(t, wantInputSide+float64(80)*price.OutputCostPerToken, costs.TotalCost, 1e-18)
}

func TestCalculateTokenCosts_UncachedImageTokensBilledInFull(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:      375,
		CompletionTokens:  80,
		ImageTokens:       81,
		CachedInputTokens: 192,
	}
	price := &ModelPrice{
		InputCostPerToken:       0.000000182,
		OutputCostPerToken:      0.000000364,
		CacheReadInputTokenCost: 0.00000000364,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, float64(375-192-81)*price.InputCostPerToken, costs.InputCost, 1e-18)
	assert.InDelta(t, float64(81)*price.InputCostPerToken, costs.ImageCost, 1e-18)
	wantInputSide := float64(375-192)*price.InputCostPerToken +
		float64(192)*price.CacheReadInputTokenCost
	assert.InDelta(t, wantInputSide, costs.InputCost+costs.CachedInputCost+costs.ImageCost, 1e-18)
}

func TestCalculateTokenCosts_ExplicitFreeCacheSuppressesFallbacks(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 40_000, CachedInputTokens: 10_000}
	price := &ModelPrice{
		InputCostPerToken:               0.001,
		InputCostPerTokenAbove32k:       0.002,
		InputCostPerCachedToken:         0.0005,
		CacheReadInputTokenCost:         0.0004,
		CacheReadInputTokenCostAbove32k: 0.0002,
		CacheReadInputTokensFree:        true,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 30_000*0.002, costs.InputCost, 1e-12)
	assert.Zero(t, costs.CachedInputCost)
}

func TestCalculateTokenCosts_MissingFreeFlagKeepsCacheFallback(t *testing.T) {
	usage := &converter.TokenUsage{PromptTokens: 100, CachedInputTokens: 80}
	price := &ModelPrice{InputCostPerToken: 0.001}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 20*0.001, costs.InputCost, 1e-12)
	assert.InDelta(t, 80*0.001, costs.CachedInputCost, 1e-12)
}

func TestCalculateTokenCosts_CachedImageOverlapKeepsDedicatedImageRate(t *testing.T) {
	usage := &converter.TokenUsage{
		PromptTokens:      100,
		CompletionTokens:  0,
		ImageTokens:       50,
		CachedInputTokens: 80,
	}
	price := &ModelPrice{
		InputCostPerToken:       0.001,
		OutputCostPerToken:      0.002,
		CacheReadInputTokenCost: 0.0001,
		InputCostPerImageToken:  0.005,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.Equal(t, 0.0, costs.InputCost)
	assert.InDelta(t, float64(20)*price.InputCostPerImageToken, costs.ImageCost, 1e-12)
	assert.InDelta(t, float64(80)*price.CacheReadInputTokenCost, costs.CachedInputCost, 1e-12)
}

// --- Alibaba/Qwen Explicit Cache (cache_type="ephemeral") ---

func TestCalculateTokenCosts_ExplicitCacheReadUsesDedicatedTariff(t *testing.T) {
	// Explicit Cache Read: prompt includes cached tokens, cache_type = "ephemeral",
	// cached_tokens > 0 -> billed at explicit_cache_read_input_token_cost.
	usage := &converter.TokenUsage{
		PromptTokens:      1507,
		CompletionTokens:  267,
		CachedInputTokens: 1486,
		CacheType:         "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:               0.000003,  // $3/1M
		OutputCostPerToken:              0.000015,  // $15/1M
		CacheReadInputTokenCost:         0.0000003, // $0.3/1M (implicit — must NOT be used)
		ExplicitCacheReadInputTokenCost: 0.0000006, // $0.6/1M (explicit — must be used)
		CacheCreationInputTokenCost:     0.00000375,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Regular input: 1507 - 1486 = 21 tokens × $3/1M
	assert.InDelta(t, 21*0.000003, costs.InputCost, 1e-12)
	// Explicit cache read: 1486 × $0.6/1M — separate field, not CachedInputCost
	assert.InDelta(t, 1486*0.0000006, costs.ExplicitCachedInputCost, 1e-12)
	assert.Zero(t, costs.CachedInputCost, "explicit cache read must not bill implicit cache read tariff")
	assert.InDelta(t, 267*0.000015, costs.OutputCost, 1e-12)
	assert.InDelta(t, 21*0.000003+1486*0.0000006+267*0.000015, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_ImplicitCacheReadStillUsesImplicitTariff(t *testing.T) {
	// Same token counts but no cache_type: implicit cache read — the existing
	// cache_read_input_token_cost tariff keeps applying, explicit tariff unused.
	usage := &converter.TokenUsage{
		PromptTokens:      1507,
		CompletionTokens:  267,
		CachedInputTokens: 1486,
	}

	price := &ModelPrice{
		InputCostPerToken:               0.000003,
		OutputCostPerToken:              0.000015,
		CacheReadInputTokenCost:         0.0000003,
		ExplicitCacheReadInputTokenCost: 0.0000006,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 21*0.000003, costs.InputCost, 1e-12)
	assert.InDelta(t, 1486*0.0000003, costs.CachedInputCost, 1e-12)
	assert.Zero(t, costs.ExplicitCachedInputCost)
	assert.InDelta(t, 21*0.000003+1486*0.0000003+267*0.000015, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_ExplicitCacheCreationUsesCreationTariff(t *testing.T) {
	// Explicit Cache Creation: cache_creation_input_tokens > 0 is always billed
	// at cache_creation tariff; cache_type only decides the cached READ tariff.
	// cache_type="ephemeral", cached_tokens=0, creation>0.
	usage := &converter.TokenUsage{
		PromptTokens:          1507,
		CompletionTokens:      20,
		CacheCreationTokens:   1486,
		CacheCreation5mTokens: 1486,
		CacheType:             "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:               0.000003,
		OutputCostPerToken:              0.000015,
		CacheReadInputTokenCost:         0.0000003,
		ExplicitCacheReadInputTokenCost: 0.0000006,
		CacheCreationInputTokenCost:     0.00000375,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Regular input: 1507 - 1486 = 21
	assert.InDelta(t, 21*0.000003, costs.InputCost, 1e-12)
	// Creation billed at creation tariff (5m tokens use the base creation rate)
	assert.InDelta(t, 1486*0.00000375, costs.CacheCreationCost, 1e-12)
	assert.Zero(t, costs.ExplicitCachedInputCost, "creation is not a cache read")
	assert.Zero(t, costs.CachedInputCost)
}

func TestCalculateTokenCosts_ExplicitCacheReadAndCreationTogether(t *testing.T) {
	// Alibaba explicit cache request can both read an existing prefix and
	// create/extend the cache block: cached_tokens>0 AND cache_creation>0.
	// Each part is billed separately, remaining prompt tokens as regular input.
	usage := &converter.TokenUsage{
		PromptTokens:        1827,
		CompletionTokens:    511,
		CachedInputTokens:   1486,
		CacheCreationTokens: 335,
		CacheType:           "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:               0.000003,
		OutputCostPerToken:              0.000015,
		CacheReadInputTokenCost:         0.0000003,
		ExplicitCacheReadInputTokenCost: 0.0000006,
		CacheCreationInputTokenCost:     0.00000375,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Regular input: 1827 - 1486 - 335 = 6 tokens
	assert.InDelta(t, 6*0.000003, costs.InputCost, 1e-12)
	assert.InDelta(t, 1486*0.0000006, costs.ExplicitCachedInputCost, 1e-12)
	assert.InDelta(t, 335*0.00000375, costs.CacheCreationCost, 1e-12)
	assert.Zero(t, costs.CachedInputCost)
	assert.InDelta(t, 511*0.000015, costs.OutputCost, 1e-12)
	assert.InDelta(t, 6*0.000003+1486*0.0000006+335*0.00000375+511*0.000015, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_ExplicitCacheReadFullSessionTier(t *testing.T) {
	// Alibaba full-session tier: the whole prompt determines the tariff for the
	// explicit cache read as well. Prompt crosses 32k -> explicit above-32k rate.
	usage := &converter.TokenUsage{
		PromptTokens:      40_000,
		CompletionTokens:  1_000,
		CachedInputTokens: 38_000,
		CacheType:         "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:                       0.001,
		OutputCostPerToken:                      0.002,
		CacheReadInputTokenCost:                 0.0003,
		ExplicitCacheReadInputTokenCost:         0.0006,
		ExplicitCacheReadInputTokenCostAbove32k: 0.0005,
		CacheCreationInputTokenCost:             0.001,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// Full session: regular input (2k) AND explicit cache read (38k) both use the
	// above-32k tier rate, applied to the whole request.
	assert.InDelta(t, 2000*0.001, costs.InputCost, 1e-9) // base input rate (no above-32k input tier configured)
	assert.InDelta(t, 38000*0.0005, costs.ExplicitCachedInputCost, 1e-9)
	assert.Zero(t, costs.CachedInputCost)
	assert.InDelta(t, 1000*0.002, costs.OutputCost, 1e-9)
}

func TestCalculateTokenCosts_ExplicitCacheReadFallsBackToImplicitRate(t *testing.T) {
	// Model without an explicit cache read tariff: explicit-mode cached reads
	// fall back to the implicit cache read rate (never to regular input rate).
	usage := &converter.TokenUsage{
		PromptTokens:      1507,
		CompletionTokens:  100,
		CachedInputTokens: 1486,
		CacheType:         "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:       0.000003,
		OutputCostPerToken:      0.000015,
		CacheReadInputTokenCost: 0.0000003,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 21*0.000003, costs.InputCost, 1e-12)
	assert.InDelta(t, 1486*0.0000003, costs.ExplicitCachedInputCost, 1e-12)
	assert.Zero(t, costs.CachedInputCost)
}

func TestCalculateTokenCosts_ExplicitCacheReadFallsBackToRegularRate(t *testing.T) {
	// No cache tariff at all: explicit-mode cached read falls back to regular
	// input rate, same as the implicit path did before.
	usage := &converter.TokenUsage{
		PromptTokens:      110,
		CompletionTokens:  10,
		CachedInputTokens: 10,
		CacheType:         "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:  0.001,
		OutputCostPerToken: 0.002,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 100*0.001, costs.InputCost, 1e-12)
	assert.InDelta(t, 10*0.001, costs.ExplicitCachedInputCost, 1e-12)
	assert.InDelta(t, 110*0.001+10*0.002, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_CacheReadTokensFreeIgnoresExplicitFallback(t *testing.T) {
	// cache_read_input_tokens_free + explicit mode without explicit tariff:
	// cached reads stay free (explicit fallback inherits the free flag).
	usage := &converter.TokenUsage{
		PromptTokens:      100,
		CompletionTokens:  10,
		CachedInputTokens: 60,
		CacheType:         "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:        0.001,
		OutputCostPerToken:       0.002,
		CacheReadInputTokensFree: true,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 40*0.001, costs.InputCost, 1e-12)
	assert.Zero(t, costs.ExplicitCachedInputCost)
	assert.Zero(t, costs.CachedInputCost)
	assert.InDelta(t, 40*0.001+10*0.002, costs.TotalCost, 1e-12)
}

func TestCalculateTokenCosts_AlibabaExplicitCacheEndToEnd(t *testing.T) {
	// Real Alibaba DashScope response shape (verified 2026-09-30 against
	// ali-dashscope-sg via OpenAI-compatible Chat Completions): explicit cache
	// read + creation in one request. usage.prompt_tokens_details carries
	// cache_type, cached_tokens, cache_creation_input_tokens and the
	// cache_creation.ephemeral_5m_input_tokens detail.
	body := []byte(`{"id":"chatcmpl-x","object":"chat.completion","model":"qwen3.7-flash","choices":[],"usage":{"prompt_tokens":1827,"completion_tokens":511,"total_tokens":2338,"prompt_tokens_details":{"cached_tokens":1486,"cache_type":"ephemeral","cache_creation_input_tokens":335,"cache_write_tokens":335,"cache_creation":{"ephemeral_5m_input_tokens":335},"text_tokens":1827},"completion_tokens_details":{"reasoning_tokens":486,"text_tokens":511}}}`)

	usage := converter.ExtractTokenUsage(body)
	require.NotNil(t, usage)
	require.Equal(t, "ephemeral", usage.CacheType)
	require.Equal(t, 1486, usage.CachedInputTokens)
	require.Equal(t, 335, usage.CacheCreationTokens)
	require.Equal(t, 335, usage.CacheCreation5mTokens)

	price := &ModelPrice{
		// qwen3.7-flash style tariff, per-1M values converted to per-token
		InputCostPerToken:               0.0000003,
		OutputCostPerToken:              0.0000012,
		CacheReadInputTokenCost:         0.00000015,
		ExplicitCacheReadInputTokenCost: 0.000000075,
		CacheCreationInputTokenCost:     0.0000009,
	}

	costs := CalculateTokenCosts(usage, price)
	require.NotNil(t, costs)

	// regular input: 1827 - 1486 - 335 = 6
	assert.InDelta(t, 6*0.0000003, costs.InputCost, 1e-15)
	// explicit cache read: 1486 * $0.075/1M
	assert.InDelta(t, 1486*0.000000075, costs.ExplicitCachedInputCost, 1e-15)
	assert.Zero(t, costs.CachedInputCost)
	// creation: 335 * $0.9/1M (5m tokens use the base creation rate)
	assert.InDelta(t, 335*0.0000009, costs.CacheCreationCost, 1e-15)
	// output: reasoning tokens (486) are split out of completion_tokens (511)
	// and billed at the reasoning rate, which falls back to the output rate;
	// remaining 25 text tokens billed as regular output.
	assert.InDelta(t, 25*0.0000012, costs.OutputCost, 1e-15)
	assert.InDelta(t, 486*0.0000012, costs.ReasoningCost, 1e-15)
	assert.InDelta(t, 6*0.0000003+1486*0.000000075+335*0.0000009+511*0.0000012, costs.TotalCost, 1e-15)
}

func TestCalculateTokenCosts_AlibabaExplicitCacheReadEndToEnd(t *testing.T) {
	// Pure explicit cache read (no creation): real Alibaba response shape.
	body := []byte(`{"id":"chatcmpl-y","object":"chat.completion","model":"qwen3.7-flash","choices":[],"usage":{"prompt_tokens":1507,"completion_tokens":267,"total_tokens":1774,"prompt_tokens_details":{"cached_tokens":1486,"cache_type":"ephemeral","cache_creation_input_tokens":0,"cache_write_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0},"text_tokens":1507},"completion_tokens_details":{"reasoning_tokens":255,"text_tokens":267}}}`)

	usage := converter.ExtractTokenUsage(body)
	require.NotNil(t, usage)
	require.Equal(t, "ephemeral", usage.CacheType)
	require.Equal(t, 1486, usage.CachedInputTokens)
	require.Zero(t, usage.CacheCreationTokens)

	price := &ModelPrice{
		InputCostPerToken:               0.0000003,
		OutputCostPerToken:              0.0000012,
		CacheReadInputTokenCost:         0.00000015, // must NOT be used
		ExplicitCacheReadInputTokenCost: 0.000000075,
		CacheCreationInputTokenCost:     0.0000009,
	}

	costs := CalculateTokenCosts(usage, price)
	require.NotNil(t, costs)

	assert.InDelta(t, 21*0.0000003, costs.InputCost, 1e-15)
	assert.InDelta(t, 1486*0.000000075, costs.ExplicitCachedInputCost, 1e-15)
	assert.Zero(t, costs.CachedInputCost)
	assert.Zero(t, costs.CacheCreationCost)
}

func TestCalculateTokenCosts_ExplicitCacheReadAudioTokensUseExplicitRate(t *testing.T) {
	// Cached AUDIO tokens in explicit-cache mode must bill at the explicit
	// tariff, not silently fall back to the implicit cache-read rate just
	// because no dedicated explicit-audio rate is configured.
	usage := &converter.TokenUsage{
		PromptTokens:           1507,
		CompletionTokens:       267,
		CachedInputTokens:      100,
		CachedAudioInputTokens: 40,
		CacheType:              "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:               0.000003,
		OutputCostPerToken:              0.000015,
		CacheReadInputTokenCost:         0.0000003, // implicit — must NOT be used for any of the 100 cached tokens
		ExplicitCacheReadInputTokenCost: 0.0000006, // explicit — must be used for ALL 100 cached tokens, audio included
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	// 60 regular + 40 audio cached tokens, all at the explicit rate (no
	// dedicated CacheReadInputAudioTokenCost configured, so audio falls back
	// to the explicit rate too, not the implicit one).
	assert.InDelta(t, 100*0.0000006, costs.ExplicitCachedInputCost, 1e-12)
	assert.Zero(t, costs.CachedInputCost)
}

func TestCalculateTokenCosts_ExplicitCacheReadRespectsCacheReadInputTokensFree(t *testing.T) {
	// CacheReadInputTokensFree must suppress explicit-cache billing exactly
	// like it suppresses implicit-cache billing, even when an explicit
	// tariff is configured on the model.
	usage := &converter.TokenUsage{
		PromptTokens:      100,
		CompletionTokens:  10,
		CachedInputTokens: 60,
		CacheType:         "ephemeral",
	}

	price := &ModelPrice{
		InputCostPerToken:               0.001,
		OutputCostPerToken:              0.002,
		ExplicitCacheReadInputTokenCost: 0.0006, // configured, but must be ignored — reads are free
		CacheReadInputTokensFree:        true,
	}

	costs := CalculateTokenCosts(usage, price)

	require.NotNil(t, costs)
	assert.InDelta(t, 40*0.001, costs.InputCost, 1e-12)
	assert.Zero(t, costs.ExplicitCachedInputCost, "free cache reads must stay free even in explicit mode")
	assert.Zero(t, costs.CachedInputCost)
}

func TestCalculateTokenCosts_CacheReadInputTokensFreeAlsoFreesAudioTokens(t *testing.T) {
	// Regression test: CacheReadInputTokensFree must zero out cached AUDIO
	// tokens too, not just regular cached tokens. The audio rate
	// (CacheReadInputAudioTokenCost) used to be read unconditionally,
	// ignoring the free flag, in both implicit and explicit cache mode.
	for _, tt := range []struct {
		name      string
		cacheType string
	}{
		{"implicit cache", ""},
		{"explicit cache", "ephemeral"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			usage := &converter.TokenUsage{
				PromptTokens:           100,
				CompletionTokens:       10,
				CachedInputTokens:      20,
				CachedAudioInputTokens: 20,
				CacheType:              tt.cacheType,
			}

			price := &ModelPrice{
				InputCostPerToken:               0.001,
				OutputCostPerToken:              0.002,
				CacheReadInputAudioTokenCost:    0.002, // configured, but must be ignored — reads are free
				ExplicitCacheReadInputTokenCost: 0.0006,
				CacheReadInputTokensFree:        true,
			}

			costs := CalculateTokenCosts(usage, price)

			require.NotNil(t, costs)
			assert.Zero(t, costs.CachedInputCost)
			assert.Zero(t, costs.ExplicitCachedInputCost, "free cache reads must stay free in explicit mode too")
		})
	}
}
