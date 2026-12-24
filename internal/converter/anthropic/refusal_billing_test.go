package anthropic

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestUnbilledRefusal(t *testing.T) {
	for _, tc := range []struct {
		reason, category string
		output, unbilled bool
	}{
		{"refusal", "cyber", false, true},
		{"refusal", "cryptanalysis", false, true},
		{"refusal", "general_harms", false, true},
		{"refusal", "", false, true}, // null category
		{"refusal", "bio", false, false},
		{"refusal", "frontier_llm", false, false},
		{"refusal", "reasoning_extraction", false, false},
		{"refusal", "cyber", true, false}, // mid-stream: billed
		{"end_turn", "", false, false},
		{"", "", false, false},
	} {
		assert.Equal(t, tc.unbilled, UnbilledRefusal(tc.reason, tc.category, tc.output), "%+v", tc)
	}
}
