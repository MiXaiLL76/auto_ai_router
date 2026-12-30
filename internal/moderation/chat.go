// Package moderation evaluates incoming user content before provider selection.
package moderation

import (
	"encoding/json"
	"fmt"
	"mime"
	"sort"
	"strconv"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// Gemini can otherwise return prose or omit questions even on a successful completion.
func scoreResponseFormat(questions map[string]Question) map[string]any {
	keys := make([]string, 0, len(questions))
	properties := make(map[string]any, len(questions))
	for key := range questions {
		keys = append(keys, key)
		properties[key] = map[string]any{"type": "number", "minimum": 0, "maximum": 1}
	}
	sort.Strings(keys)
	return map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name": "moderation_scores",
			"schema": map[string]any{
				"type": "object", "properties": properties,
				"required": keys, "additionalProperties": false,
			},
		},
	}
}

type chatAdapter struct {
	systemPrompt       string
	responseFormat     json.RawMessage
	guard              bool
	blockControversial bool
}

// Content is a plain string for text-only input, or a slice of OpenAI-style
// content parts ({"type":"text",...} / {"type":"image_url",...}) once the
// input carries an image: the two shapes are what the chat completions API
// accepts for a message's content.
type chatMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

// chatImageMediaTypes lists the image formats a chat completions endpoint
// accepts inline. Any other image/* MIME type (SVG, TIFF, ...) would make
// the classifier reject the whole call, losing the verdict on the
// accompanying text as well as the image.
var chatImageMediaTypes = map[string]bool{
	"image/jpeg": true,
	"image/png":  true,
	"image/gif":  true,
	"image/webp": true,
}

func (a chatAdapter) Encode(model string, input []InputBlock, _ map[string]Question) ([]byte, []string, error) {
	var messages []chatMessage
	if !a.guard {
		messages = append(messages, chatMessage{"system", a.systemPrompt})
	}
	var parts []any
	var texts []string
	var skipped []string
	hasImage := false
	for i, b := range input {
		if b.Type != "attachment" {
			texts = append(texts, b.Text)
			parts = append(parts, map[string]any{"type": "text", "text": b.Text})
			continue
		}
		// Qwen3Guard is a text-only safety classifier: an attachment never
		// reaches it, same as before this adapter supported images.
		mediaType, _, err := mime.ParseMediaType(b.MIMEType)
		switch {
		case a.guard, err != nil, !chatImageMediaTypes[mediaType]:
			skipped = append(skipped, fmt.Sprintf("block %d: %s attachments are not supported by chat moderation", i, b.MIMEType))
		case b.URL != "":
			// Forwarding a caller-supplied URL would make the moderation
			// backend fetch it from its own network: only image data already
			// inlined in the request is screened, never a remote reference.
			skipped = append(skipped, fmt.Sprintf("block %d: remote image references are not supported by chat moderation", i))
		default:
			hasImage = true
			parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:" + mediaType + ";base64," + b.Data}})
		}
	}
	var content any = strings.Join(texts, "\n\n")
	if hasImage {
		if len(texts) == 0 {
			// A chat-compatible classifier (notably Gemini's) rejects a
			// media-only message outright; a blank text part anchors it.
			parts = append(parts, map[string]any{"type": "text", "text": " "})
		}
		content = parts
	}
	messages = append(messages, chatMessage{"user", content})
	payload, err := json.Marshal(struct {
		Model          string          `json:"model"`
		Messages       []chatMessage   `json:"messages"`
		Stream         bool            `json:"stream"`
		ResponseFormat json.RawMessage `json:"response_format,omitempty"`
	}{Model: model, Messages: messages, ResponseFormat: a.responseFormat})
	return payload, skipped, err
}

func (a chatAdapter) Decode(data []byte, result Result, questions map[string]Question, threshold float64, fail func(string, string) Result) Result {
	var reply struct {
		Choices []struct {
			Message chatMessage `json:"message"`
			Finish  string      `json:"finish_reason"`
		} `json:"choices"`
	}
	if json.Unmarshal(data, &reply) != nil || len(reply.Choices) != 1 || reply.Choices[0].Finish != "stop" {
		return fail("response", "missing or incomplete moderation completion")
	}
	rawContent, ok := reply.Choices[0].Message.Content.(string)
	if !ok {
		return fail("response", "invalid moderation completion content")
	}
	content := strings.TrimSpace(rawContent)
	if a.guard {
		line, _, _ := strings.Cut(content, "\n")
		switch strings.TrimSpace(line) {
		case "Safety: Safe":
			result.Safety = "Safe"
		case "Safety: Unsafe":
			result.Safety = "Unsafe"
			result.Block = true
		case "Safety: Controversial":
			result.Safety = "Controversial"
			result.Block = a.blockControversial
		default:
			return fail("response", "unknown Qwen3Guard safety label")
		}
		result.Outcome = "allow"
		if result.Block {
			result.Outcome = "block"
			result.Categories = result.Safety
			result.MatchedQuestions = []string{"safety"}
		}
		return result
	}
	fields, ok := jsonscan.ScanTop([]byte(jsonObject(content)))
	if !ok {
		return fail("response", "invalid moderation scores")
	}
	scores := make(map[string]*float64, len(questions))
	fields.Range(func(key string, raw []byte) {
		if _, wanted := questions[key]; !wanted {
			return
		}
		// ScanTop has validated JSON syntax. Only bare numbers parse as floats.
		value, err := strconv.ParseFloat(string(raw), 64)
		if err != nil {
			scores[key] = nil
			return
		}
		scores[key] = &value
	})
	return evaluate(scores, result, questions, threshold, fail)
}

// Allow prose and Markdown around one object, but never unwrap an array
// or pick one of several possible verdicts.
func jsonObject(content string) string {
	trimmed := strings.TrimSpace(content)
	start := strings.IndexByte(trimmed, '{')
	end := strings.LastIndexByte(trimmed, '}')
	if start < 0 || end < start {
		return trimmed
	}
	// Brackets in prose such as "scores in [0,1]" are not array wrappers.
	before, after := strings.TrimSpace(trimmed[:start]), strings.TrimSpace(trimmed[end+1:])
	if strings.LastIndexByte(before, '[') > strings.LastIndexByte(before, ']') || strings.HasPrefix(after, "]") {
		return trimmed
	}
	return trimmed[start : end+1]
}
