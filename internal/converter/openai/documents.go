package openai

import (
	"bytes"
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

// The router's Chat format carries a PDF as the Anthropic-shaped part
//
//	{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"..."}}
//
// (what /v1/messages hands over, see docs/getting-started/api.md). OpenAI Chat
// Completions has no such part: the same bytes go as
//
//	{"type":"file","file":{"file_data":"data:application/pdf;base64,...","filename":"..."}}
//
// A document given by URL has no Chat Completions form at all and is left as it
// is, for the provider to refuse.

// documentFilename names the file made from a document part, which has no file
// name of its own: OpenAI rejects file_data without one.
const documentFilename = "document.pdf"

var documentNeedle = []byte(`"document"`)

// DocumentFile returns the OpenAI file object for a base64 PDF document part.
// ok is false for any other source: a base64 document is a PDF in the
// Anthropic format, and OpenAI file inputs take only PDFs.
func DocumentFile(part map[string]interface{}) (file map[string]interface{}, ok bool) {
	source, _ := part["source"].(map[string]interface{})
	data, _ := source["data"].(string)
	if source["type"] != "base64" || source["media_type"] != "application/pdf" || data == "" {
		return nil, false
	}
	return map[string]interface{}{
		"file_data": "data:application/pdf;base64," + data,
		"filename":  documentFilename,
	}, true
}

// ConvertDocumentParts rewrites the base64 document parts of a Chat
// Completions body into file parts. cache_control is not carried over: OpenAI
// rejects it on a file part. A document with neither a base64 PDF nor a URL is
// a validation error. Tool messages are left alone. Bodies without
// such a part are returned unchanged.
func ConvertDocumentParts(body []byte) ([]byte, error) {
	if !bytes.Contains(body, documentNeedle) {
		return body, nil
	}
	var data map[string]json.RawMessage
	if err := json.Unmarshal(body, &data); err != nil {
		return body, nil
	}
	var messages []json.RawMessage
	if err := json.Unmarshal(data["messages"], &messages); err != nil {
		return body, nil
	}

	changed := false
	for i, rawMessage := range messages {
		// Skip the other messages undecoded: they may carry megabytes of base64.
		if !bytes.Contains(rawMessage, documentNeedle) {
			continue
		}
		var message map[string]json.RawMessage
		if err := json.Unmarshal(rawMessage, &message); err != nil {
			continue
		}
		var role string
		if err := json.Unmarshal(message["role"], &role); err != nil || role == "tool" {
			continue
		}
		var content []json.RawMessage
		if err := json.Unmarshal(message["content"], &content); err != nil {
			continue
		}
		contentChanged := false
		for j, rawPart := range content {
			if !bytes.Contains(rawPart, documentNeedle) {
				continue
			}
			var part map[string]interface{}
			if err := json.Unmarshal(rawPart, &part); err != nil || part["type"] != "document" {
				continue
			}
			file, ok := DocumentFile(part)
			if !ok {
				// A URL has no Chat Completions form: the provider refuses it.
				source, _ := part["source"].(map[string]interface{})
				if url, _ := source["url"].(string); source["type"] == "url" && url != "" {
					continue
				}
				return nil, converterutil.NewRequestValidationError("document.source", "unsupported document source")
			}
			converted, err := marshalWithoutHTMLEscape(map[string]interface{}{"type": "file", "file": file})
			if err != nil {
				continue
			}
			content[j] = converted
			contentChanged = true
		}
		if !contentChanged {
			continue
		}
		encodedContent, err := marshalWithoutHTMLEscape(content)
		if err != nil {
			continue
		}
		message["content"] = encodedContent
		encodedMessage, err := marshalWithoutHTMLEscape(message)
		if err != nil {
			continue
		}
		messages[i] = encodedMessage
		changed = true
	}
	if !changed {
		return body, nil
	}
	encodedMessages, err := marshalWithoutHTMLEscape(messages)
	if err != nil {
		return body, nil
	}
	data["messages"] = encodedMessages
	result, err := marshalWithoutHTMLEscape(data)
	if err != nil {
		return body, nil
	}
	return result, nil
}
