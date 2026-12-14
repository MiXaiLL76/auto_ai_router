package responses

import "strings"

// ExtractInstructionsText extracts a plain-text string from the instructions field.
// instructions can be a string or an array of message objects whose content is a
// string or an array of parts; the text of input_text, output_text and text
// parts is kept, other parts have no plain-text form.
func ExtractInstructionsText(instructions interface{}) string {
	if instructions == nil {
		return ""
	}
	if s, ok := instructions.(string); ok {
		return s
	}
	// Array form — one line per string content or text part, in order.
	var sb strings.Builder
	if arr, ok := instructions.([]interface{}); ok {
		for _, item := range arr {
			m, ok := item.(map[string]interface{})
			if !ok {
				continue
			}
			switch content := m["content"].(type) {
			case string:
				appendInstructionsLine(&sb, content)
			case []interface{}:
				for _, part := range content {
					p, ok := part.(map[string]interface{})
					if !ok {
						continue
					}
					switch p["type"] {
					case "input_text", "output_text", "text":
						text, _ := p["text"].(string)
						appendInstructionsLine(&sb, text)
					}
				}
			}
		}
	}
	return sb.String()
}

// appendInstructionsLine adds a non-empty line, separated from the previous one by a newline.
func appendInstructionsLine(sb *strings.Builder, line string) {
	if line == "" {
		return
	}
	if sb.Len() > 0 {
		sb.WriteString("\n")
	}
	sb.WriteString(line)
}
