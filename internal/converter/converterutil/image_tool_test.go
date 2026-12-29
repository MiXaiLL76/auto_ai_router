package converterutil

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestImageToolModel(t *testing.T) {
	image := func(model any) HostedTool { return HostedTool{Type: "image_generation", Model: model} }
	for _, tt := range []struct {
		name  string
		tools []HostedTool
		want  string
	}{
		{"named", []HostedTool{image("image-a")}, "image-a"},
		{"spaces", []HostedTool{image(" image-a ")}, "image-a"},
		{"another tool's model is not it", []HostedTool{{Type: "advisor", Model: "chat"}, image("image-a")}, "image-a"},
		{"the same model twice", []HostedTool{image("image-a"), image("image-a")}, "image-a"},
		{"two models", []HostedTool{image("image-a"), image("image-b")}, ""},
		{"one of two unnamed", []HostedTool{image("image-a"), image(nil)}, ""},
		{"not a string", []HostedTool{image(5.0)}, ""},
		{"no image tool", []HostedTool{{Type: "web_search"}}, ""},
		{"no tools", nil, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, ImageToolModel(tt.tools))
		})
	}
}

func TestWithImageToolModel(t *testing.T) {
	for _, tt := range []struct {
		name, usage, model, want string
	}{
		{
			"every other value is kept",
			`{"web_search":{"num_requests": 1},"image_gen":{"input_tokens":33,"output_tokens":8.0e2,"future":null}}`, "image-a",
			`{"web_search":{"num_requests": 1},"image_gen":{"input_tokens":33,"output_tokens":8.0e2,"future":null,"model":"image-a"}}`,
		},
		{"name is escaped", `{"image_gen":{}}`, `a"b`, `{"image_gen":{"model":"a\"b"}}`},
		{"already named", `{"image_gen":{"model":"image-b"}}`, "image-a", `{"image_gen":{"model":"image-b"}}`},
		{"named with null", `{"image_gen":{"model":null,"input_tokens":1}}`, "image-a", `{"image_gen":{"model":"image-a","input_tokens":1}}`},
		{"named with a blank", `{"image_gen":{"model":" "}}`, "image-a", `{"image_gen":{"model":"image-a"}}`},
		{"unknown model", `{"image_gen":{}}`, "", `{"image_gen":{}}`},
		{"no report", `{"web_search":{}}`, "image-a", `{"web_search":{}}`},
		{"null report", `{"image_gen":null}`, "image-a", `{"image_gen":null}`},
		{"not an object", `[]`, "image-a", `[]`},
		{"absent", ``, "image-a", ``},
	} {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, string(WithImageToolModel(json.RawMessage(tt.usage), tt.model)))
		})
	}
}
