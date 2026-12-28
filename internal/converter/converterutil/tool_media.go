package converterutil

// ValidateTextToolResult guards converters that serialize tool results as
// text. A media part would become JSON text (possibly a whole base64 clip).
// Arbitrary strings and objects remain opaque tool data.
func ValidateTextToolResult(value any, param string) error {
	parts, _ := value.([]any)
	for _, raw := range parts {
		part, _ := raw.(map[string]any)
		kind, _ := part["type"].(string)
		switch kind {
		case "input_audio", "input_video_reference", "video_url", "input_video", "video":
			return NewRequestValidationError(param, kind+" in tool results is not supported on this route")
		}
	}
	return nil
}
