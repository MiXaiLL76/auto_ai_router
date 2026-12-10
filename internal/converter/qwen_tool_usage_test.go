package converter

import (
	"fmt"
	"math"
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
		{"decimal count", `{"web_search":{"num_requests":3.0}}`, 3},
		{"decimal zero", `{"web_search":{"num_requests":0.0}}`, 0},
		{"exponent count", `{"web_search":{"num_requests":3e0}}`, 3},
		{"negative exponent integer", `{"web_search":{"num_requests":30e-1}}`, 3},
		{"exponent zero", `{"web_search":{"num_requests":0e0}}`, 0},
		{"fractional count", `{"web_search":{"num_requests":1.5}}`, 1},
		{"negative decimal", `{"web_search":{"num_requests":-1.0}}`, 1},
		{"numeric string", `{"web_search":{"num_requests":"3"}}`, 1},
		{"boolean count", `{"web_search":{"num_requests":true}}`, 1},
		{"overflow count", `{"web_search":{"num_requests":9223372036854775808.0}}`, 1},
		{"huge exponent", `{"web_search":{"num_requests":1e1000}}`, 1},
		{"rounded fraction", `{"web_search":{"num_requests":3.0000000000000001}}`, 1},
		{"tiny positive fraction", `{"web_search":{"num_requests":1e-1000}}`, 1},
		{"underflow", `{"web_search":{"num_requests":1e-1000000000}}`, 1},
		{"zero with extreme exponent", `{"web_search":{"num_requests":0.0e-1000000000}}`, 0},
		{"tiny negative fraction", `{"web_search":{"num_requests":-1e-1000}}`, 1},
		{"negative zero", `{"web_search":{"num_requests":-0.0}}`, 0},
		{"spaced number", `{"web_search":{"num_requests": 3.0 }}`, 3},
		{"large exponent", `{"web_search":{"num_requests":3e8}}`, 300000000},
		{"maximum integer", fmt.Sprintf(`{"web_search":{"num_requests":%d}}`, math.MaxInt), math.MaxInt},
		{"maximum decimal", fmt.Sprintf(`{"web_search":{"num_requests":%d.0}}`, math.MaxInt), math.MaxInt},
		{"maximum plus fraction", fmt.Sprintf(`{"web_search":{"num_requests":%d.1}}`, math.MaxInt), 1},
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
