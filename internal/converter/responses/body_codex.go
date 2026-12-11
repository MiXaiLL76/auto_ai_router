package responses

import (
	"bytes"
	"encoding/json/jsontext"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// codexFields are the top-level fields PrepareCodexPassthrough reads or writes besides input and previous_response_id.
var codexFields = []string{"store", "metadata", "ttl", "instructions", "reasoning", "model", "tools", "additional_tools", "tool_choice"}

// Guard needles of codexInputNeedsWork.
const (
	compactionNeedle = `"compaction"`
	reasoningNeedle  = `"reasoning"`
)

// PrepareCodexPassthroughBody is PrepareCodexPassthrough as edits of b.
func PrepareCodexPassthroughBody(b *reqbody.Body, prevEntryHandled bool) error {
	names := codexFields[:len(codexFields):len(codexFields)]
	if prevEntryHandled {
		names = append(names, "previous_response_id")
	}
	if codexInputNeedsWork(b) {
		names = append(names, "input")
	}
	return b.Apply(names, func(body []byte) ([]byte, error) {
		return PrepareCodexPassthrough(body, prevEntryHandled), nil
	})
}

// codexInputNeedsWork reports whether PrepareCodexPassthrough may rewrite the input of b.
func codexInputNeedsWork(b *reqbody.Body) bool {
	input, ok := b.Field("input")
	if !ok {
		return false
	}
	switch input.Kind() {
	case '{':
		return true
	case '[':
	default:
		return false
	}
	if !bytes.Contains(input, []byte(compactionNeedle)) && !bytes.Contains(input, []byte(reasoningNeedle)) {
		return false
	}
	dec := jsontext.NewDecoder(bytes.NewBuffer(input), jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true))
	if _, err := dec.ReadToken(); err != nil {
		return true
	}
	for dec.PeekKind() != ']' {
		if dec.PeekKind() != '{' {
			if dec.SkipValue() != nil {
				return true
			}
			continue
		}
		if needs, err := codexItemNeedsWork(dec); err != nil || needs {
			return true
		}
	}
	return false
}

// codexItemNeedsWork reads one input item and reports whether it is a compaction or a reasoning item without a summary list.
func codexItemNeedsWork(dec *jsontext.Decoder) (bool, error) {
	if _, err := dec.ReadToken(); err != nil {
		return false, err
	}
	compaction, reasoning, summaryList := false, false, false
	for dec.PeekKind() != '}' {
		name, err := dec.ReadValue()
		if err != nil {
			return false, err
		}
		switch {
		case jsonStringEquals(name, "type"):
			itemType, err := dec.ReadValue()
			if err != nil {
				return false, err
			}
			compaction, reasoning = jsonStringEquals(itemType, "compaction"), jsonStringEquals(itemType, "reasoning")
		case jsonStringEquals(name, "summary"):
			summaryList = dec.PeekKind() == '['
			if err := dec.SkipValue(); err != nil {
				return false, err
			}
		default:
			if err := dec.SkipValue(); err != nil {
				return false, err
			}
		}
	}
	if _, err := dec.ReadToken(); err != nil {
		return false, err
	}
	return compaction || reasoning && !summaryList, nil
}

// jsonStringEquals reports whether raw is a JSON string with the value s.
func jsonStringEquals(raw jsontext.Value, s string) bool {
	if raw.Kind() != '"' {
		return false
	}
	if bytes.IndexByte(raw, '\\') < 0 {
		return string(raw[1:len(raw)-1]) == s
	}
	unquoted, err := jsontext.AppendUnquote(nil, raw)
	return err == nil && string(unquoted) == s
}
