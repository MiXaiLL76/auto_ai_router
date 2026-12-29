package openai

import (
	"bytes"
	"encoding/base64"
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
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

// A JSON string can spell any letter in "document" as a Unicode escape.
func mayContainDocument(raw []byte) bool {
	return bytes.Contains(raw, []byte(`"document"`)) || jsonscan.HasEscapedASCII(raw)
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
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body, nil
	}
	rawMessages, messagesOffset, ok := top.RawSpan("messages")
	if !ok || !mayContainDocument(rawMessages) {
		return body, nil
	}
	messages, roles, ok := jsonscan.ScanArrayMembers(rawMessages, "role")
	if !ok {
		return body, nil
	}

	changed := false
	for i, rawMessage := range messages {
		role, isString := jsonscan.String(roles[i])
		if role == "tool" || (!isString && !jsonscan.IsNull(roles[i])) || !mayContainDocument(rawMessage) {
			continue
		}
		message, ok := jsonscan.ScanTop(rawMessage)
		if !ok {
			continue
		}
		content, offset, ok := message.RawSpan("content")
		if !ok || !mayContainDocument(content) {
			continue
		}
		parts, types, ok := jsonscan.ScanArrayMembers(content, "type")
		if !ok {
			continue
		}
		contentChanged := false
		for j, rawType := range types {
			if kind, _ := jsonscan.String(rawType); kind != "document" {
				continue
			}
			var part map[string]interface{}
			if err := json.Unmarshal(parts[j], &part); err != nil {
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
			parts[j] = converted
			contentChanged = true
		}
		if contentChanged {
			messages[i] = jsonscan.SpliceArray(rawMessage, offset, len(content), parts)
			changed = true
		}
	}
	if !changed {
		return body, nil
	}
	return jsonscan.SpliceArray(body, messagesOffset, len(rawMessages), messages), nil
}
