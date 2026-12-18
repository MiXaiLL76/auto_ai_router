package responses

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/jsonscan"
)

// DropReasoningHistory removes the account-bound reasoning from a Responses
// request's input so an account other than the one that made it can serve the
// conversation.
//
// Encrypted reasoning is decrypted only by the account that made it: another
// one answers invalid_encrypted_content. A reasoning item with no text of its
// own, or a reference to one, names an item stored by that account. Those go;
// plain-text reasoning is portable and stays. Messages and tool calls keep
// their content and call_id but lose their ids, because a provider pairs such
// an item that has an id with the reasoning item that preceded it and refuses
// the item alone.
//
// changed=false (and the body as it was) when nothing had to go or the input
// is not an array of items.
func DropReasoningHistory(body []byte) ([]byte, bool) {
	top, ok := jsonscan.ScanTop(body)
	if !ok {
		return body, false
	}
	inputRaw, ok := top.Raw("input")
	if !ok || len(inputRaw) == 0 || inputRaw[0] != '[' {
		return body, false
	}
	items, types, ok := jsonscan.ScanArrayMembers(inputRaw, "type")
	if !ok {
		return body, false
	}
	kept := make([][]byte, 0, len(items))
	dropped := false
	for i, item := range items {
		itemType, typeOK := codexItemType(types[i])
		if !typeOK {
			return body, false
		}
		itemTop, scanned := jsonscan.ScanTop(item)
		switch {
		case !scanned:
			kept = append(kept, item)
		case itemType == "reasoning" && !portableReasoning(itemTop),
			(itemType == "item_reference" || itemType == "") && referencesReasoning(itemTop):
			dropped = true
		case pairedWithReasoning[itemType] && itemTop.Has("id"):
			kept = append(kept, itemTop.Rewrite(jsonscan.Edit{Name: "id"}))
		default:
			kept = append(kept, item)
		}
	}
	if !dropped {
		return body, false
	}
	return top.Rewrite(jsonscan.Edit{Name: "input", Raw: jsonscan.JoinArray(kept)}), true
}

// pairedWithReasoning lists the item types a provider ties, by id, to the
// reasoning item before them.
var pairedWithReasoning = map[string]bool{"message": true, "function_call": true, "custom_tool_call": true}

// portableReasoning reports a reasoning item that carries its text and no
// encrypted_content.
func portableReasoning(item *jsonscan.Top) bool {
	if raw, ok := item.Raw("encrypted_content"); ok && len(raw) > 2 && raw[0] == '"' {
		return false
	}
	return nonEmptyArray(item, "summary") || nonEmptyArray(item, "content")
}

func nonEmptyArray(item *jsonscan.Top, name string) bool {
	raw, ok := item.Raw(name)
	return ok && len(raw) > 2 && raw[0] == '[' && len(bytes.TrimSpace(raw[1:len(raw)-1])) > 0
}

func referencesReasoning(item *jsonscan.Top) bool {
	raw, ok := item.Raw("id")
	if !ok {
		return false
	}
	var id string
	if err := json.Unmarshal(raw, &id); err != nil {
		return false
	}
	return strings.HasPrefix(id, "rs_")
}
