package proxy

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/stretchr/testify/assert"
)

// A request the provider never started answering carries only a local
// tokenizer estimate of the prompt, with no cache split, so billing it charges
// the whole estimate at the uncached rate. Only that exact shape is exempted.
func TestIsUnstartedClientAbort(t *testing.T) {
	estimated := func(prompt, completion int) *converter.TokenUsage {
		return &converter.TokenUsage{PromptTokens: prompt, CompletionTokens: completion}
	}

	for _, tc := range []struct {
		name string
		ctx  *RequestLogContext
		want bool
	}{
		{
			name: "499 with only an estimated prompt",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: estimated(956080, 0),
			},
			want: true,
		},
		{
			name: "499 after the provider answered",
			ctx: &RequestLogContext{
				HTTPStatus:  StatusClientClosedRequest,
				UsageSource: "provider",
				TokenUsage:  estimated(1000, 40),
			},
			want: false,
		},
		{
			name: "499 that produced audio but no usage object",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: &converter.TokenUsage{PromptTokens: 1000, AudioOutputTokens: 120},
			},
			want: false,
		},
		{
			name: "499 that produced an image but no usage object",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: &converter.TokenUsage{PromptTokens: 1000, OutputImageTokens: 400},
			},
			want: false,
		},
		{
			name: "499 on an image-generation request that reached the provider",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: &converter.TokenUsage{PromptTokens: 1000, ImageCount: 2},
			},
			want: false,
		},
		{
			name: "499 that spent reasoning tokens",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: &converter.TokenUsage{PromptTokens: 1000, ReasoningTokens: 64},
			},
			want: false,
		},
		{
			name: "499 that issued billed web-search calls",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: &converter.TokenUsage{PromptTokens: 1000, WebSearchRequests: 1},
			},
			want: false,
		},
		{
			name: "499 whose built-in image tool reported tokens",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: &converter.TokenUsage{PromptTokens: 1000, ImageToolTokens: converter.ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true}},
			},
			want: false,
		},
		{
			name: "499 that streamed output but got no usage object",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: estimated(1000, 250),
			},
			want: false,
		},
		{
			name: "completed request",
			ctx: &RequestLogContext{
				HTTPStatus: 200,
				TokenUsage: estimated(1000, 250),
			},
			want: false,
		},
		{
			name: "499 with nothing recorded at all",
			ctx: &RequestLogContext{
				HTTPStatus: StatusClientClosedRequest,
				TokenUsage: estimated(0, 0),
			},
			want: false,
		},
		{
			name: "nil usage",
			ctx:  &RequestLogContext{HTTPStatus: StatusClientClosedRequest},
			want: false,
		},
		{name: "nil context", ctx: nil, want: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, isUnstartedClientAbort(tc.ctx))
		})
	}
}
