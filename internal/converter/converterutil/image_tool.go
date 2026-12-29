package converterutil

import (
	"encoding/json"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// HostedTool is what tells which model a built-in tool of a Responses answer
// ran. The fields are untyped: an unexpected value only means "unknown".
type HostedTool struct {
	Type  any `json:"type"`
	Model any `json:"model"`
}

// ImageToolModel returns the model a Responses answer names for its built-in
// image_generation tool. OpenAI fills tools[].model in the answer whether or
// not the request set it. Several such tools naming different models leave it
// unknown which of them drew the images, so none is returned.
func ImageToolModel(tools []HostedTool) string {
	model := ""
	for _, tool := range tools {
		if tool.Type != "image_generation" {
			continue
		}
		name, _ := tool.Model.(string)
		name = strings.TrimSpace(name)
		if name == "" || model != "" && name != model {
			return ""
		}
		model = name
	}
	return model
}

// WithImageToolModel returns a hosted tool usage object (tool_usage) whose
// image_gen report also names the model that drew the images. A Chat answer
// has no tools to name it in, and whoever bills the report needs it. Every
// other value keeps its bytes. The object is returned as is when the model is
// unknown, when it has no image_gen report, or when the report names one.
func WithImageToolModel(toolUsage json.RawMessage, model string) json.RawMessage {
	if model == "" {
		return toolUsage
	}
	usage, ok := jsonscan.ScanTop(toolUsage)
	if !ok {
		return toolUsage
	}
	raw, _ := usage.Raw("image_gen")
	report, ok := jsonscan.ScanTop(raw)
	if !ok {
		return toolUsage
	}
	named, _ := report.Raw("model")
	if name, _ := jsonscan.String(named); strings.TrimSpace(name) != "" {
		return toolUsage
	}
	name, err := json.Marshal(model)
	if err != nil {
		return toolUsage
	}
	return usage.Rewrite(jsonscan.Edit{
		Name: "image_gen",
		Raw:  report.Rewrite(jsonscan.Edit{Name: "model", Raw: name}),
	})
}
