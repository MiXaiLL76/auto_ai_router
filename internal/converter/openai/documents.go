package openai

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"encoding/json"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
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
func ConvertDocumentParts(body *reqbody.Body) (*reqbody.Body, error) {
	if !body.Contains(`"document"`) {
		return body, nil
	}
	var failure error
	converted := body.EditItems("messages", func(item jsonscan.Item) []byte {
		role, ok := jsonscan.String(item.Role())
		if !ok || role == "tool" || !bytes.Contains(item.Content(), []byte(`"document"`)) {
			return item.Raw
		}
		parts, ok := jsonscan.ScanItems(item.Content())
		if !ok {
			return item.Raw
		}
		content := make([][]byte, len(parts))
		changed := false
		for i, part := range parts {
			content[i] = part.Raw
			if partType, _ := jsonscan.String(part.Type()); partType != "document" {
				continue
			}
			var document map[string]interface{}
			if json.Unmarshal(part.Raw, &document) != nil {
				continue
			}
			file, url, err := DocumentFileSource(document, "document.source")
			if err != nil {
				failure = cmp.Or(failure, err)
				return item.Raw
			}
			if url != "" {
				continue
			}
			if converted, err := marshalWithoutHTMLEscape(map[string]interface{}{"type": "file", "file": file}); err == nil {
				content[i], changed = converted, true
			}
		}
		if !changed {
			return item.Raw
		}
		message, _ := jsonscan.ScanTop(item.Raw)
		return message.Rewrite(jsonscan.Edit{Name: "content", Raw: jsonscan.JoinArray(content)})
	})
	if failure != nil {
		return nil, failure
	}
	return converted, nil
}
