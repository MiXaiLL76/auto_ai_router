package openai

import (
	"bytes"
	"encoding/base64"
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

// DocumentFilename is the default name for an inline PDF without a filename.
const DocumentFilename = "document.pdf"

var (
	documentNeedle = []byte(`"document"`)
	unicodeEscape  = []byte(`\u`)
)

// A JSON string can spell any letter in "document" as a Unicode escape.
func mayContainDocument(raw []byte) bool {
	return bytes.Contains(raw, documentNeedle) || bytes.Contains(raw, unicodeEscape)
}

// DocumentFileSource converts a document into the file fields shared by
// OpenAI Chat and Responses, or returns its URL for routes that support links.
func DocumentFileSource(part map[string]interface{}, param string) (file map[string]interface{}, url string, err error) {
	source, _ := part["source"].(map[string]interface{})
	switch source["type"] {
	case "base64":
		data, _ := source["data"].(string)
		if source["media_type"] == "application/pdf" && data != "" {
			decoded, decodeErr := base64.StdEncoding.DecodeString(data)
			if decodeErr != nil || len(decoded) == 0 {
				return nil, "", converterutil.NewRequestValidationError(param+".data", "invalid or empty document base64 data")
			}
			return map[string]interface{}{
				"file_data": "data:application/pdf;base64," + data,
				"filename":  DocumentFilename,
			}, "", nil
		}
	case "url":
		if url, _ := source["url"].(string); url != "" {
			return nil, url, nil
		}
	}
	return nil, "", converterutil.NewRequestValidationError(param, "unsupported document source")
}

// ConvertDocumentParts rewrites the base64 document parts of a Chat
// Completions body into file parts. cache_control is not carried over: OpenAI
// rejects it on a file part. A document with neither a base64 PDF nor a URL is
// a validation error. Tool messages are left alone. Bodies without
// such a part are returned unchanged.
func ConvertDocumentParts(body []byte) ([]byte, error) {
	if !mayContainDocument(body) {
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
		if !mayContainDocument(rawMessage) {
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
			if !mayContainDocument(rawPart) {
				continue
			}
			var part map[string]interface{}
			if err := json.Unmarshal(rawPart, &part); err != nil || part["type"] != "document" {
				continue
			}
			file, url, err := DocumentFileSource(part, "document.source")
			if err != nil {
				return nil, err
			}
			if url != "" {
				continue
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
