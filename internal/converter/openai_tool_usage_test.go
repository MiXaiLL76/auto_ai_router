package converter

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestExtractTokenUsage_ImageGenerationToolTokens(t *testing.T) {
	for _, tt := range []struct {
		name, toolUsage string
		want            ImageToolTokens
	}{
		{
			"text prompt, image output",
			`{"image_gen":{"input_tokens":33,"input_tokens_details":{"image_tokens":0,"text_tokens":33},"output_tokens":824,"output_tokens_details":{"image_tokens":824,"text_tokens":0},"total_tokens":857}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"image input and text output",
			`{"image_gen":{"input_tokens":100,"input_tokens_details":{"image_tokens":60,"text_tokens":40},"output_tokens":10,"output_tokens_details":{"image_tokens":8,"text_tokens":2}}}`,
			ImageToolTokens{InputText: 40, InputImage: 60, OutputImage: 8, OutputText: 2, Reported: true},
		},
		{
			"no breakdown",
			`{"image_gen":{"input_tokens":33,"output_tokens":824}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"breakdown not adding up",
			`{"image_gen":{"input_tokens":33,"input_tokens_details":{"image_tokens":5,"text_tokens":5},"output_tokens":824}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"breakdown leaving out a zero",
			`{"image_gen":{"input_tokens":33,"input_tokens_details":{"text_tokens":33},"output_tokens":824,"output_tokens_details":{"image_tokens":824}}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"empty breakdown",
			`{"image_gen":{"input_tokens":33,"input_tokens_details":{},"output_tokens":824,"output_tokens_details":{"image_tokens":null}}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"breakdown adding up without its invalid part",
			`{"image_gen":{"input_tokens":33,"output_tokens":824,"output_tokens_details":{"text_tokens":824,"image_tokens":"824"}}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"breakdown of another shape",
			`{"image_gen":{"input_tokens":33,"input_tokens_details":null,"output_tokens":824,"output_tokens_details":[]}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"breakdown leaving out a part",
			`{"image_gen":{"input_tokens":33,"input_tokens_details":{"text_tokens":30},"output_tokens":824}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{
			"breakdown with a part that is not a count",
			`{"image_gen":{"input_tokens":33,"input_tokens_details":{"text_tokens":33,"image_tokens":"0"},"output_tokens":824}}`,
			ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true},
		},
		{"authoritative zero", `{"image_gen":{"input_tokens":0,"output_tokens":0}}`, ImageToolTokens{Reported: true}},
		{"fractional total", `{"image_gen":{"input_tokens":33,"output_tokens":1.5}}`, ImageToolTokens{}},
		{"underflow total", `{"image_gen":{"input_tokens":0,"output_tokens":1e-1000}}`, ImageToolTokens{}},
		{"missing total", `{"image_gen":{"input_tokens":33}}`, ImageToolTokens{}},
		{"web search only", `{"web_search":{"num_requests":1}}`, ImageToolTokens{}},
		{"malformed", `{"image_gen":[]}`, ImageToolTokens{}},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tt.name, stream), func(t *testing.T) {
				body := `{"usage":{"input_tokens":10,"output_tokens":2},"tool_usage":` + tt.toolUsage + `}`
				if stream {
					body = `{"type":"response.completed","response":` + body + `}`
				}
				usage := ExtractTokenUsage([]byte(body))
				require.NotNil(t, usage)
				assert.Equal(t, 10, usage.PromptTokens)
				assert.Equal(t, 2, usage.CompletionTokens)
				assert.Equal(t, tt.want, usage.ImageToolTokens)
			})
		}
	}
}

// The answer names the image model in its tools, wherever they are; a Chat
// answer converted from it names the model in the report instead.
func TestExtractTokenUsage_ImageGenerationToolModel(t *testing.T) {
	const (
		report = `"tool_usage":{"image_gen":{"input_tokens":33,"output_tokens":824}}`
		tools  = `"tools":[{"type":"function","name":"f","parameters":{}},{"type":"image_generation","model":"image-a"}]`
	)
	for _, tt := range []struct {
		name, body, want string
	}{
		{"response", `{` + tools + `,` + report + `}`, "image-a"},
		{"terminal event", `{"type":"response.completed","response":{` + tools + `,` + report + `}}`, "image-a"},
		{"chat answer", `{"choices":[],"tool_usage":{"image_gen":{"model":"image-b","input_tokens":33,"output_tokens":824}}}`, "image-b"},
		{"report over tools", `{` + tools + `,"tool_usage":{"image_gen":{"model":"image-b","input_tokens":33,"output_tokens":824}}}`, "image-b"},
		{"unnamed", `{"tools":[{"type":"image_generation"}],` + report + `}`, ""},
		{"malformed tools", `{"tools":["image_generation"],` + report + `}`, ""},
		{"tools of another type", `{"tools":{},` + report + `}`, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			usage := ExtractTokenUsage([]byte(tt.body))
			require.NotNil(t, usage)
			assert.Equal(t, ImageToolTokens{InputText: 33, OutputImage: 824, Model: tt.want, Reported: true}, usage.ImageToolTokens)
		})
	}

	unused := ExtractTokenUsage([]byte(`{` + tools + `,"tool_usage":{"image_gen":{"input_tokens":0,"output_tokens":0}}}`))
	require.NotNil(t, unused)
	assert.True(t, unused.IsZero(), "a named model that drew nothing is not consumption")
}

// The report stands on its own: a frame carrying only tool_usage (no usage
// object) is still usage, and a repeated cumulative report replaces the
// earlier one instead of adding to it.
func TestExtractTokenUsage_ImageGenerationToolTokensWithoutUsage(t *testing.T) {
	const frame = `{"type":"response.completed","response":{"usage":null,"tool_usage":{"image_gen":{"input_tokens":33,"output_tokens":824}}}}`
	usage := ExtractTokenUsage([]byte(frame))
	require.NotNil(t, usage)
	want := ImageToolTokens{InputText: 33, OutputImage: 824, Reported: true}
	assert.Equal(t, want, usage.ImageToolTokens)
	assert.False(t, usage.IsZero())

	merged := &TokenUsage{}
	merged.MergeNonZero(usage)
	merged.MergeNonZero(usage)
	assert.Equal(t, want, merged.ImageToolTokens)

	zero := ExtractTokenUsage([]byte(`{"tool_usage":{"image_gen":{"input_tokens":0,"output_tokens":0}}}`))
	require.NotNil(t, zero)
	assert.True(t, zero.IsZero(), "a report of zero tokens is not consumption")
	merged.MergeNonZero(zero)
	assert.Equal(t, ImageToolTokens{Reported: true}, merged.ImageToolTokens, "the latest report wins, zeros included")
}
