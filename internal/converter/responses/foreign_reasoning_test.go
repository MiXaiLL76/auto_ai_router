package responses

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func decodeInput(t *testing.T, body []byte) []map[string]interface{} {
	t.Helper()
	var doc struct {
		Input []map[string]interface{} `json:"input"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		t.Fatalf("body does not decode: %v\n%s", err, body)
	}
	return doc.Input
}

func TestDropReasoningHistoryRemovesEncryptedReasoningAndIDs(t *testing.T) {
	body := []byte(`{"model":"m","stream":true,"input":[` +
		`{"role":"user","content":"hi"},` +
		`{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"AAA"},` +
		`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"ok"},` +
		`{"type":"reasoning","id":"rs_3","summary":[{"type":"summary_text","text":"think"}]},` +
		`{"type":"item_reference","id":"rs_2"},` +
		`{"id":"rs_4"},` +
		`{"type":"item_reference","id":"msg_9"},` +
		`{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"done"}]},` +
		`{"type":"reasoning","id":"rs_5","summary":[]},` +
		`{"type":"mcp_approval_request","id":"mcpr_1","server_label":"s","name":"t","arguments":"{}"}` +
		`],"include":["reasoning.encrypted_content"]}`)

	out := DropReasoningHistory(reqbody.Parse(body)).Bytes()
	input := decodeInput(t, out)
	if len(input) != 7 {
		t.Fatalf("expected 7 items, got %d: %s", len(input), out)
	}
	for _, item := range input {
		if item["type"] == "reasoning" {
			if item["id"] != nil || item["summary"] == nil || item["encrypted_content"] != nil {
				t.Fatalf("unexpected reasoning kept: %v", item)
			}
			continue
		}
		if item["type"] == "item_reference" {
			if item["id"] != "msg_9" {
				t.Fatalf("unexpected reference kept: %v", item)
			}
			continue
		}
		if item["type"] == "mcp_approval_request" {
			if item["id"] != "mcpr_1" {
				t.Fatalf("required id lost: %v", item)
			}
			continue
		}
		if _, has := item["id"]; has {
			t.Fatalf("id kept on %v", item)
		}
	}
	if input[1]["call_id"] != "call_1" || input[2]["call_id"] != "call_1" {
		t.Fatalf("call_id lost: %s", out)
	}
	var doc map[string]interface{}
	_ = json.Unmarshal(out, &doc)
	if doc["model"] != "m" || doc["stream"] != true || doc["include"] == nil {
		t.Fatalf("top-level fields changed: %s", out)
	}
}

func TestDropReasoningHistoryLeavesBodyWithoutReasoning(t *testing.T) {
	for _, body := range []string{
		`{"model":"m","input":[{"role":"user","content":"hi"},{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}]}`,
		`{"model":"m","input":[{"type":"reasoning","summary":[{"type":"summary_text","text":"t"}],"encrypted_content":null},{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}]}`,
		`{"model":"m","input":"hi"}`,
		`{"model":"m"}`,
		`not json`,
	} {
		if out := DropReasoningHistory(reqbody.Parse([]byte(body))).Bytes(); string(out) != body {
			t.Fatalf("body changed: %s -> %s", body, out)
		}
	}
}

func TestDropReasoningHistoryRemovesIDsWithoutReasoning(t *testing.T) {
	body := `{"model":"m","input":[{"role":"user","content":"hi"},` +
		`{"type":"message","id":"item_1","role":"assistant","content":"m"},` +
		`{"type":"function_call","id":"fc_1","call_id":"c","name":"f","arguments":"{}"}]}`
	want := `{"model":"m","input":[{"role":"user","content":"hi"},` +
		`{"type":"message","role":"assistant","content":"m"},` +
		`{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}]}`

	if out := string(DropReasoningHistory(reqbody.Parse([]byte(body))).Bytes()); out != want {
		t.Fatalf("got  %s\nwant %s", out, want)
	}
}

func TestDropReasoningHistoryRemovesHostedToolCallIDs(t *testing.T) {
	body := `{"model":"m","input":[{"role":"user","content":"hi"},` +
		`{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"q"}},` +
		`{"type":"mcp_call","id":"mcp_1","server_label":"s","name":"f","arguments":"{}","output":"ok"},` +
		`{"type":"file_search_call","id":"fs_1","status":"completed","queries":["q"]}]}`
	want := `{"model":"m","input":[{"role":"user","content":"hi"},` +
		`{"type":"web_search_call","status":"completed","action":{"type":"search","query":"q"}},` +
		`{"type":"mcp_call","server_label":"s","name":"f","arguments":"{}","output":"ok"},` +
		`{"type":"file_search_call","id":"fs_1","status":"completed","queries":["q"]}]}`

	if out := string(DropReasoningHistory(reqbody.Parse([]byte(body))).Bytes()); out != want {
		t.Fatalf("got  %s\nwant %s", out, want)
	}
}

func TestDropReasoningHistoryReadsEscapedReferenceID(t *testing.T) {
	body := `{"model":"m","input":[{"role":"user","content":"hi"},{"type":"item_reference","id":"\u0072s_1"},{"type":"item_reference","id":"msg_1"}]}`

	out := string(DropReasoningHistory(reqbody.Parse([]byte(body))).Bytes())

	if strings.Contains(out, `s_1`) || !strings.Contains(out, `"msg_1"`) {
		t.Fatalf("escaped reasoning reference kept: %s", out)
	}
}
