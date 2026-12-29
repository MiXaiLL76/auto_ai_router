package responses

import (
	"bytes"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// DropReasoningHistory removes from a Responses input what binds it to the
// account that produced it: reasoning only that account can read (encrypted,
// id-only, rs_ references) and the ids of reasoning, messages and tool calls.
// Plain-text reasoning stays, without its id and encrypted_content.
func DropReasoningHistory(body []byte) []byte {
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body
	}
	inputRaw, offset, ok := top.RawSpan("input")
	if !ok || len(inputRaw) == 0 || inputRaw[0] != '[' {
		return body
	}
	items, types, ok := jsonscan.ScanArrayMembers(inputRaw, "type")
	if !ok {
		return body
	}
	kept := make([][]byte, 0, len(items))
	changed := false
	for i, item := range items {
		itemType, typeOK := codexItemType(types[i])
		if !typeOK {
			return body
		}
		if !accountBoundID[itemType] && itemType != "item_reference" && itemType != "" {
			kept = append(kept, item)
			continue
		}
		itemTop, scanned := jsonscan.ScanTop(item)
		switch {
		case !scanned:
			kept = append(kept, item)
		case itemType == "reasoning" && hasEncryptedContent(itemTop) && nonEmptyArray(itemTop, "content"):
			kept = append(kept, itemTop.Rewrite(jsonscan.Edit{Name: "id"}, jsonscan.Edit{Name: "encrypted_content"}))
			changed = true
		case itemType == "reasoning" && !portableReasoning(itemTop),
			(itemType == "item_reference" || itemType == "") && referencesReasoning(itemTop):
			changed = true
		case accountBoundID[itemType] && itemTop.Has("id"):
			kept = append(kept, itemTop.Rewrite(jsonscan.Edit{Name: "id"}))
			changed = true
		default:
			kept = append(kept, item)
		}
	}
	if !changed {
		return body
	}
	return jsonscan.SpliceArray(body, offset, len(inputRaw), kept)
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
