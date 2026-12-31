package moderation

import (
	"context"
	"encoding/json"
	"fmt"
	"mime"
	"net/url"
	"path"
	"strconv"
	"strings"
)

type InputBlock struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	Data     string `json:"data,omitempty"`
	MIMEType string `json:"mime_type,omitempty"`
	URL      string `json:"uri,omitempty"`
}

// inputForRequest collects the blocks to screen. notes holds the attachments
// that could not be read (a provider-native file id, a malformed reference):
// they are reported to the caller instead of aborting the extraction, so the
// rest of the request -- its text above all -- is still screened.
func inputForRequest(ctx context.Context, path string, body []byte) ([]InputBlock, []string, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	var request struct {
		Messages json.RawMessage `json:"messages"`
		Input    json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal(body, &request); err != nil {
		return nil, nil, err
	}
	// Both carry the request in `prompt`, a string or a list of them: the legacy
	// completions body and an image generation. An image request has no message
	// history and no attachment of its own -- what it asks for is the prompt.
	if path == "/v1/completions" || path == "/v1/images/generations" {
		texts, err := legacyPrompts(body)
		var blocks []InputBlock
		for _, text := range texts {
			blocks = append(blocks, InputBlock{Type: "text", Text: text})
		}
		return blocks, nil, err
	}
	raw := request.Messages
	compact := path == "/v1/responses/compact"
	if path == "/v1/responses" || compact {
		raw = request.Input
	}
	raw = json.RawMessage(strings.TrimSpace(string(raw)))
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil, nil
	}
	if raw[0] == '"' {
		return contentBlocks(ctx, raw, compact)
	}
	var items []json.RawMessage
	if raw[0] == '{' {
		items = []json.RawMessage{raw}
	} else if err := json.Unmarshal(raw, &items); err != nil {
		return nil, nil, err
	}
	var result []InputBlock
	var notes []string
	for _, item := range items {
		item = json.RawMessage(strings.TrimSpace(string(item)))
		if len(item) == 0 {
			continue
		}
		if compact && item[0] == '"' {
			blocks, skipped, err := contentBlocks(ctx, item, true)
			if err != nil {
				return nil, nil, err
			}
			result = append(result, blocks...)
			notes = append(notes, skipped...)
			continue
		}
		var message struct {
			Role    string          `json:"role"`
			Type    string          `json:"type"`
			Content json.RawMessage `json:"content"`
		}
		if err := json.Unmarshal(item, &message); err != nil {
			return nil, nil, err
		}
		if message.Role != "user" || (message.Type != "" && message.Type != "message") {
			continue
		}
		blocks, skipped, err := contentBlocks(ctx, message.Content, compact)
		if err != nil {
			return nil, nil, err
		}
		result = append(result, blocks...)
		notes = append(notes, skipped...)
	}
	return result, notes, nil
}

// contentBlocks collects the screenable blocks of one message's content, plus
// a note for each attachment it could not read.
func contentBlocks(ctx context.Context, raw json.RawMessage, compact bool) ([]InputBlock, []string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil, nil
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		if strings.TrimSpace(text) == "" {
			return nil, nil, nil
		}
		return []InputBlock{{Type: "text", Text: text}}, nil, nil
	}
	var parts []json.RawMessage
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil, nil, err
	}
	var blocks []InputBlock
	var notes []string
	for index, part := range parts {
		var partValue map[string]json.RawMessage
		if err := json.Unmarshal(part, &partValue); err != nil {
			return nil, nil, err
		}
		var kind, textValue string
		_ = json.Unmarshal(partValue["type"], &kind)
		_ = json.Unmarshal(partValue["text"], &textValue)
		switch kind {
		case "text", "input_text":
			if strings.TrimSpace(textValue) != "" {
				blocks = append(blocks, InputBlock{Type: "text", Text: textValue})
			}
		case "":
			if compact && strings.TrimSpace(textValue) != "" {
				blocks = append(blocks, InputBlock{Type: "text", Text: textValue})
			}
		case "tool_result":
			nested, nestedNotes, err := contentBlocks(ctx, partValue["content"], compact)
			if err != nil {
				return nil, nil, err
			}
			blocks = append(blocks, nested...)
			notes = append(notes, nestedNotes...)
		default:
			if !isAttachmentPart(partValue, kind) {
				continue
			}
			block, err := attachmentBlock(partValue)
			if err != nil {
				// An unreadable attachment must not abort the screening of the
				// rest: its text is still checked, and the attachment is
				// reported as a note for the audit row -- named by its position
				// and type so an operator can tell WHICH one was left out.
				notes = append(notes, attachmentNote(index, kind, partValue, err))
				continue
			}
			blocks = append(blocks, block)
		}
	}
	return blocks, notes, nil
}

// attachmentNote names an attachment that was not screened: its position in the
// message's content array, its type, and a best-effort label (the filename or
// the reference's host) -- never the attachment's own bytes.
func attachmentNote(index int, kind string, part map[string]json.RawMessage, reason error) string {
	label := ""
	var filename string
	if json.Unmarshal(part["filename"], &filename) == nil && filename != "" {
		label = " filename=" + filename
	} else {
		var reference string
		if json.Unmarshal(part["file_id"], &reference) == nil && reference != "" {
			label = " file_id=" + reference
		} else if json.Unmarshal(part["url"], &reference) == nil && reference != "" {
			if parsed, err := url.Parse(reference); err == nil && parsed.Host != "" {
				label = " host=" + parsed.Host
			}
		}
	}
	if kind == "" {
		kind = "attachment"
	}
	return "content[" + strconv.Itoa(index) + "] " + kind + label + ": " + reason.Error()
}

// A content part is an attachment when it carries media data or a media reference.
// The type hint also catches malformed media parts so they produce an input error.
func isAttachmentPart(part map[string]json.RawMessage, kind string) bool {
	for _, name := range []string{"image", "file", "audio", "video", "document"} {
		if strings.Contains(kind, name) {
			return true
		}
	}
	for key := range part {
		switch key {
		case "source", "data", "file_data", "file_id", "filename", "mime_type", "media_type", "url", "uri":
			return true
		}
		if strings.HasSuffix(key, "_url") || strings.HasSuffix(key, "_data") {
			return true
		}
	}
	return false
}

// Attachment data and references are normalized without selecting a media type.
func attachmentBlock(part map[string]json.RawMessage) (InputBlock, error) {
	var block InputBlock
	var filename, format string
	if err := readAttachmentFields(part, &block, &filename, &format); err != nil {
		return InputBlock{}, err
	}
	if block.URL == "" && block.Data == "" {
		return InputBlock{}, fmt.Errorf("attachment reference cannot be resolved")
	}
	if strings.HasPrefix(block.Data, "data:") && block.URL == "" {
		block.URL, block.Data = block.Data, ""
	}
	if strings.HasPrefix(block.URL, "data:") {
		header, data, ok := strings.Cut(strings.TrimPrefix(block.URL, "data:"), ",")
		mediaType, base64 := strings.CutSuffix(header, ";base64")
		if !ok || !base64 || data == "" {
			return InputBlock{}, fmt.Errorf("invalid attachment data URL")
		}
		block.URL, block.Data, block.MIMEType = "", data, mediaType
	}
	if block.MIMEType == "" && format != "" {
		block.MIMEType = "audio/" + format
	}
	if block.MIMEType == "" {
		if filename == "" && block.URL != "" {
			if parsed, err := url.Parse(block.URL); err == nil {
				filename = parsed.Path
			}
		}
		if value := mime.TypeByExtension(path.Ext(filename)); value != "" {
			block.MIMEType = strings.Split(value, ";")[0]
		}
	}
	if block.MIMEType == "" {
		block.MIMEType = "application/octet-stream"
	}
	block.Type = "attachment"
	return block, nil
}

func readAttachmentFields(part map[string]json.RawMessage, block *InputBlock, filename, format *string) error {
	for key, raw := range part {
		switch key {
		case "type", "text", "content", "file_id":
			continue
		case "url", "uri", "file_url":
			if err := json.Unmarshal(raw, &block.URL); err != nil {
				return fmt.Errorf("invalid attachment URL")
			}
		case "data", "file_data":
			if err := json.Unmarshal(raw, &block.Data); err != nil {
				return fmt.Errorf("invalid attachment data")
			}
		case "mime_type", "media_type":
			if err := json.Unmarshal(raw, &block.MIMEType); err != nil {
				return fmt.Errorf("invalid attachment MIME type")
			}
		case "filename":
			if err := json.Unmarshal(raw, filename); err != nil {
				return fmt.Errorf("invalid attachment filename")
			}
		case "format":
			if err := json.Unmarshal(raw, format); err != nil {
				return fmt.Errorf("invalid attachment format")
			}
		default:
			if strings.HasSuffix(key, "_url") || key == "source" || key == "file" || strings.HasPrefix(key, "input_") {
				var nested map[string]json.RawMessage
				if json.Unmarshal(raw, &nested) == nil {
					if err := readAttachmentFields(nested, block, filename, format); err != nil {
						return err
					}
					continue
				}
				if strings.HasSuffix(key, "_url") {
					if err := json.Unmarshal(raw, &block.URL); err != nil {
						return fmt.Errorf("invalid attachment reference")
					}
				}
			}
		}
	}
	return nil
}

func legacyPrompts(body []byte) ([]string, error) {
	var request struct {
		Prompt json.RawMessage `json:"prompt"`
	}
	if err := json.Unmarshal(body, &request); err != nil {
		return nil, err
	}
	var text string
	if json.Unmarshal(request.Prompt, &text) == nil {
		if strings.TrimSpace(text) == "" {
			return nil, nil
		}
		return []string{text}, nil
	}
	var prompts []string
	if json.Unmarshal(request.Prompt, &prompts) != nil {
		return nil, nil
	}
	var result []string
	for _, prompt := range prompts {
		if strings.TrimSpace(prompt) != "" {
			result = append(result, prompt)
		}
	}
	return result, nil
}

// ContainsAttachments inspects typed content blocks without fetching attachments.
// A malformed attachment reference still selects the request so Check can report its error.
func ContainsAttachments(path string, body []byte) bool {
	var request struct {
		Messages json.RawMessage `json:"messages"`
		Input    json.RawMessage `json:"input"`
	}
	if json.Unmarshal(body, &request) != nil {
		return false
	}
	var raw json.RawMessage
	switch path {
	case "/v1/chat/completions", "/v1/messages":
		raw = request.Messages
	case "/v1/responses", "/v1/responses/compact":
		raw = request.Input
	default:
		return false
	}
	var messages []json.RawMessage
	if json.Unmarshal(raw, &messages) != nil {
		messages = []json.RawMessage{raw}
	}
	for _, raw := range messages {
		var message struct {
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(raw, &message) == nil && contentContainsAttachments(message.Content) {
			return true
		}
	}
	return false
}

func contentContainsAttachments(raw json.RawMessage) bool {
	var parts []json.RawMessage
	if json.Unmarshal(raw, &parts) != nil {
		return false
	}
	for _, raw := range parts {
		var part struct {
			Type    string          `json:"type"`
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(raw, &part) != nil {
			continue
		}
		if part.Type != "" && part.Type != "text" && part.Type != "input_text" && part.Type != "tool_result" {
			var fields map[string]json.RawMessage
			if json.Unmarshal(raw, &fields) == nil && isAttachmentPart(fields, part.Type) {
				return true
			}
		}
		if part.Type == "tool_result" && contentContainsAttachments(part.Content) {
			return true
		}
	}
	return false
}
