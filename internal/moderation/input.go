package moderation

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"mime"
	"net/url"
	"path"
	"slices"
	"strconv"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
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
func inputForRequest(ctx context.Context, path string, body *reqbody.Body) ([]InputBlock, []string, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if body.Top() == nil {
		return nil, nil, errors.New("the request body is not a JSON object")
	}
	if path == "/v1/completions" {
		var blocks []InputBlock
		for _, text := range legacyPrompts(body) {
			blocks = append(blocks, InputBlock{Type: "text", Text: text})
		}
		return blocks, nil, nil
	}
	name := "messages"
	compact := path == "/v1/responses/compact"
	if path == "/v1/responses" || compact {
		name = "input"
	}
	raw := body.Top().RawFold(name)
	if len(raw) == 0 || jsonscan.IsNull(raw) {
		return nil, nil, nil
	}
	if raw[0] == '"' {
		return contentBlocks(ctx, raw, compact)
	}
	items, ok := conversation(body, name)
	if !ok {
		return nil, nil, fmt.Errorf("%s is neither text, a message nor an array", name)
	}
	var result []InputBlock
	var notes []string
	for _, item := range items {
		if compact && item.Raw[0] == '"' {
			blocks, skipped, err := contentBlocks(ctx, item.Raw, true)
			if err != nil {
				return nil, nil, err
			}
			result = append(result, blocks...)
			notes = append(notes, skipped...)
			continue
		}
		if item.Raw[0] != '{' && !jsonscan.IsNull(item.Raw) {
			return nil, nil, fmt.Errorf("%s holds an item that is not an object", name)
		}
		message, _ := jsonscan.ScanTop(item.Raw)
		role, err := foldedString(message, "role")
		if err != nil {
			return nil, nil, err
		}
		itemType, err := foldedString(message, "type")
		if err != nil {
			return nil, nil, err
		}
		if role != "user" || (itemType != "" && itemType != "message") {
			continue
		}
		blocks, skipped, err := contentBlocks(ctx, message.RawFold("content"), compact)
		if err != nil {
			return nil, nil, err
		}
		result = append(result, blocks...)
		notes = append(notes, skipped...)
	}
	return result, notes, nil
}

// conversation returns the items of the member name, a single one when it is an
// object. Like the converters, which decode into structs, the screening matches
// the names it reads without regard to case.
func conversation(body *reqbody.Body, name string) (items []jsonscan.Item, ok bool) {
	raw := body.Top().RawFold(name)
	if own := body.Raw(name); len(raw) > 0 && len(own) > 0 && &own[0] == &raw[0] && raw[0] == '[' {
		return body.Items(name)
	}
	return jsonscan.ScanItemList(raw)
}

// foldedString returns the text the member name leaves in a struct field: null
// keeps what an earlier spelling of the name has set.
func foldedString(top *jsonscan.Top, name string) (value string, err error) {
	for _, raw := range top.RawFoldAll(name) {
		if err := json.Unmarshal(raw, &value); err != nil {
			return "", err
		}
	}
	return value, nil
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

func legacyPrompts(body *reqbody.Body) []string {
	prompt := body.Top().RawFold("prompt")
	var text string
	if json.Unmarshal(prompt, &text) == nil {
		if strings.TrimSpace(text) == "" {
			return nil
		}
		return []string{text}
	}
	var prompts []string
	if json.Unmarshal(prompt, &prompts) != nil {
		return nil
	}
	var result []string
	for _, text := range prompts {
		if strings.TrimSpace(text) != "" {
			result = append(result, text)
		}
	}
	return result
}

// ContainsAttachments inspects typed content blocks without fetching attachments.
// A malformed attachment reference still selects the request so Check can report its error.
func ContainsAttachments(path string, body *reqbody.Body) bool {
	name := "messages"
	switch path {
	case "/v1/chat/completions", "/v1/messages":
	case "/v1/responses", "/v1/responses/compact":
		name = "input"
	default:
		return false
	}
	items, _ := conversation(body, name)
	return slices.ContainsFunc(items, func(item jsonscan.Item) bool {
		message, _ := jsonscan.ScanTop(item.Raw)
		return contentContainsAttachments(message.RawFold("content"))
	})
}

func contentContainsAttachments(raw []byte) bool {
	parts, _ := jsonscan.ScanItems(raw)
	for _, part := range parts {
		value, _ := jsonscan.ScanTop(part.Raw)
		kind, err := foldedString(value, "type")
		if err != nil {
			continue
		}
		switch kind {
		case "", "text", "input_text":
		case "tool_result":
			if contentContainsAttachments(value.RawFold("content")) {
				return true
			}
		default:
			var fields map[string]json.RawMessage
			if json.Unmarshal(part.Raw, &fields) == nil && isAttachmentPart(fields, kind) {
				return true
			}
		}
	}
	return false
}
