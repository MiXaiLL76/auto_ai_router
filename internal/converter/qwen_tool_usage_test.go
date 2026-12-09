package converter

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestExtractTokenUsage_ResponsesToolUsage(t *testing.T) {
	for _, tt := range []struct {
		name, toolUsage string
		want            int
	}{
		{"multiple requests", `{"web_search":{"num_requests":3}}`, 3},
		{"authoritative zero", `{"web_search":{"num_requests":0}}`, 0},
		{"missing count", `{"web_search":{}}`, 1},
		{"null count", `{"web_search":{"num_requests":null}}`, 1},
		{"negative count", `{"web_search":{"num_requests":-1}}`, 1},
		{"malformed count", `{"web_search":{"num_requests":"bad"}}`, 1},
		{"malformed object", `[]`, 1},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tt.name, stream), func(t *testing.T) {
				body := `{"usage":{"input_tokens":10,"output_tokens":2},"output":[{"type":"web_search_call","status":"completed"}],"tool_usage":` + tt.toolUsage + `}`
				if stream {
					body = `{"type":"response.completed","response":` + body + `}`
				}
				usage := ExtractTokenUsage([]byte(body))
				require.NotNil(t, usage)
				assert.Equal(t, 10, usage.PromptTokens)
				assert.Equal(t, tt.want, usage.WebSearchRequests)
				if stream {
					merged := &TokenUsage{WebSearchRequests: 1, ImageToolGenerations: 2}
					merged.MergeNonZero(usage)
					merged.MergeNonZero(usage) // repeated cumulative usage must not double bill
					assert.Equal(t, tt.want, merged.WebSearchRequests)
					assert.Equal(t, 2, merged.ImageToolGenerations, "search count must not reset other tools")
					if tt.want != 1 {
						merged.MergeNonZero(&TokenUsage{WebSearchRequests: 1})
						assert.Equal(t, tt.want, merged.WebSearchRequests, "later derived counts cannot override reported usage")
					}
				}
			})
		}
	}
}

func TestExtractTokenUsage_ResponsesToolUsageZeroWithoutTokens(t *testing.T) {
	usage := ExtractTokenUsage([]byte(`{"type":"response.completed","response":{"tool_usage":{"web_search":{"num_requests":0}}}}`))
	require.NotNil(t, usage)
	assert.True(t, usage.IsZero())
	merged := &TokenUsage{WebSearchRequests: 1}
	merged.MergeNonZero(usage)
	assert.Zero(t, merged.WebSearchRequests)
}
