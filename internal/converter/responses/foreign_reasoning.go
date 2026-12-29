package responses

import (
	"bytes"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// DropReasoningHistory removes from a Responses input what binds it to the
// account that produced it: reasoning only that account can read (encrypted,
// id-only, rs_ references) and the ids of reasoning, messages and tool calls.
// Plain-text reasoning stays, without its id and encrypted_content.
func DropReasoningHistory(body *reqbody.Body) *reqbody.Body {
	return body.EditItems("input", func(scanned jsonscan.Item) []byte {
		itemType, _ := jsonscan.String(scanned.Type())
		if !accountBoundID[itemType] && itemType != "item_reference" && itemType != "" {
			return scanned.Raw
		}
		item, ok := jsonscan.ScanTop(scanned.Raw)
		if !ok {
			return scanned.Raw
		}
		switch {
		case itemType == "reasoning" && hasEncryptedContent(item) && nonEmptyArray(item, "content"):
			return item.Rewrite(jsonscan.Edit{Name: "id"}, jsonscan.Edit{Name: "encrypted_content"})
		case itemType == "reasoning" && !portableReasoning(item),
			(itemType == "item_reference" || itemType == "") && referencesReasoning(item):
			return nil
		case accountBoundID[itemType] && item.Has("id"):
			return item.Rewrite(jsonscan.Edit{Name: "id"})
		}
		return scanned.Raw
	})
}

// accountBoundID lists the item types whose id only the account that issued it accepts.
var accountBoundID = map[string]bool{
	"reasoning": true, "message": true, "function_call": true, "custom_tool_call": true,
	"web_search_call": true, "mcp_call": true,
}

// portableReasoning reports reasoning with its own text and no encrypted_content.
func portableReasoning(item *jsonscan.Top) bool {
	return !hasEncryptedContent(item) && (nonEmptyArray(item, "summary") || nonEmptyArray(item, "content"))
}

func hasEncryptedContent(item *jsonscan.Top) bool {
	raw, ok := item.Raw("encrypted_content")
	return ok && len(raw) > 2 && raw[0] == '"'
}

func nonEmptyArray(item *jsonscan.Top, name string) bool {
	raw, ok := item.Raw(name)
	return ok && raw[0] == '[' && len(bytes.TrimSpace(raw[1:len(raw)-1])) > 0
}

func referencesReasoning(item *jsonscan.Top) bool {
	raw, _ := item.Raw("id")
	id, _ := jsonscan.String(raw)
	return strings.HasPrefix(id, "rs_")
}
