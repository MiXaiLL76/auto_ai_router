package anthropicresponses

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAnthropicToResponsesResponse_TextContent(t *testing.T) {
	body := `{
		"id": "msg_01",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "text", "text": "Hello, world!"}],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)
	require.NotNil(t, resp)

	assert.Equal(t, "response", resp.Object)
	assert.Equal(t, "claude-opus-4-5", resp.Model)
	assert.Equal(t, "completed", resp.Status)
	assert.Nil(t, resp.IncompleteDetails)

	require.Len(t, resp.Output, 1)
	msgItem := resp.Output[0]
	assert.Equal(t, "message", msgItem.Type)
	assert.Equal(t, "assistant", msgItem.Role)
	require.Len(t, msgItem.Content, 1)
	assert.Equal(t, "output_text", msgItem.Content[0].Type)
	assert.Equal(t, "Hello, world!", msgItem.Content[0].Text)

	require.NotNil(t, resp.Usage)
	assert.Equal(t, 10, resp.Usage.InputTokens)
	assert.Equal(t, 5, resp.Usage.OutputTokens)
	assert.Equal(t, 15, resp.Usage.TotalTokens)
}

func TestAnthropicToResponsesResponse_MaxTokens(t *testing.T) {
	body := `{
		"id": "msg_02",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "text", "text": "Partial..."}],
		"stop_reason": "max_tokens",
		"usage": {"input_tokens": 100, "output_tokens": 200}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	assert.Equal(t, "incomplete", resp.Status)
	require.NotNil(t, resp.IncompleteDetails)
	assert.Equal(t, "max_output_tokens", resp.IncompleteDetails.Reason)
}

// TestAnthropicToResponsesResponse_PauseTurn verifies that Anthropic's
// pause_turn stop_reason (a long-running server-tool turn paused mid-flight,
// not finished) maps to status "incomplete" rather than "completed" — the
// client must know to send the paused content back to continue, not treat
// the answer as final.
func TestAnthropicToResponsesResponse_PauseTurn(t *testing.T) {
	body := `{
		"id": "msg_pt",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "text", "text": "Still searching..."}],
		"stop_reason": "pause_turn",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	assert.Equal(t, "incomplete", resp.Status)
	require.NotNil(t, resp.IncompleteDetails)
	assert.Equal(t, "pause_turn", resp.IncompleteDetails.Reason)
}

func TestAnthropicToResponsesResponse_ToolUse(t *testing.T) {
	body := `{
		"id": "msg_03",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [
			{
				"type": "tool_use",
				"id": "tool_abc",
				"name": "get_weather",
				"input": {"city": "London"}
			}
		],
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 20, "output_tokens": 30}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	require.Len(t, resp.Output, 1)
	fc := resp.Output[0]
	assert.Equal(t, "function_call", fc.Type)
	assert.Equal(t, "tool_abc", fc.CallID)
	assert.Equal(t, "get_weather", fc.Name)

	var args map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(fc.Arguments), &args))
	assert.Equal(t, "London", args["city"])
}

// TestAnthropicToResponsesResponse_TruncatedToolCall verifies that a tool_use
// block whose JSON args never finished streaming (max_tokens mid-call) is
// dropped rather than surfaced as a function_call with fabricated {}
// arguments. The top-level status/incomplete_details already tell the client
// the response was cut off; a synthetic no-arg call would look like the model
// deliberately invoked the function, which the client can't tell apart from
// real truncation.
func TestAnthropicToResponsesResponse_TruncatedToolCall(t *testing.T) {
	body := `{
		"id": "msg_trunc",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-7",
		"content": [
			{"type": "text", "text": "I'll check the weather in Paris for you."},
			{"type": "tool_use", "id": "toolu_trunc", "name": "get_weather"}
		],
		"stop_reason": "max_tokens",
		"usage": {"input_tokens": 10, "output_tokens": 80}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-7", "", 0)
	require.NoError(t, err)

	assert.Equal(t, "incomplete", resp.Status)
	require.NotNil(t, resp.IncompleteDetails)
	assert.Equal(t, "max_output_tokens", resp.IncompleteDetails.Reason)

	for _, item := range resp.Output {
		assert.NotEqual(t, "function_call", item.Type, "truncated tool_use must not surface as a function_call")
	}

	require.Len(t, resp.Output, 1)
	assert.Equal(t, "message", resp.Output[0].Type)
	require.Len(t, resp.Output[0].Content, 1)
	assert.Equal(t, "I'll check the weather in Paris for you.", resp.Output[0].Content[0].Text)
}

// TestAnthropicToResponsesResponse_TruncatedToolCallDowngradesCompletedStatus covers a
// non-canonical upstream that reports stop_reason "tool_use" (normally -> status
// "completed") while the one tool_use block it forwarded was truncated (input nil) and
// got dropped. The client must not be told the response is "completed" when the one
// thing it was waiting for -- the tool call -- never arrived.
func TestAnthropicToResponsesResponse_TruncatedToolCallDowngradesCompletedStatus(t *testing.T) {
	body := `{
		"id": "msg_notools",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-7",
		"content": [{"type": "tool_use", "id": "toolu_trunc", "name": "get_weather"}],
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-7", "", 0)
	require.NoError(t, err)

	assert.Equal(t, "incomplete", resp.Status)
	require.NotNil(t, resp.IncompleteDetails)
	assert.Equal(t, "max_output_tokens", resp.IncompleteDetails.Reason)
	for _, item := range resp.Output {
		assert.NotEqual(t, "function_call", item.Type)
	}
}

// TestAnthropicToResponsesResponse_TruncatedComputerCallDropped covers a tool_use block
// named "computer" (the computer-use discriminator) that was truncated mid-call. The
// nil-Input check must run before the computer/function-call split, otherwise a
// truncated computer call slips through with a fabricated Action: nil and a "completed"
// status that claims the call finished when it didn't.
func TestAnthropicToResponsesResponse_TruncatedComputerCallDropped(t *testing.T) {
	body := `{
		"id": "msg_cctrunc",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-7",
		"content": [{"type": "tool_use", "id": "toolu_cctrunc", "name": "computer"}],
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-7", "", 0)
	require.NoError(t, err)

	assert.Equal(t, "incomplete", resp.Status)
	for _, item := range resp.Output {
		assert.NotEqual(t, "computer_call", item.Type, "truncated computer_call must not be surfaced with a fabricated nil action")
	}
}

// TestAnthropicToResponsesResponse_WebSearch verifies that a server_tool_use
// web_search block becomes a web_search_call output item with a
// {"type":"search","query":...} action (instead of being silently dropped,
// as it used to be before switch-case web_search support was added), and
// that citations on the following text block become url_citation
// annotations spanning the whole block (Anthropic's cited_text is an excerpt
// of the source page, not a located substring of the response text).
func TestAnthropicToResponsesResponse_WebSearch(t *testing.T) {
	body := `{
		"id": "msg_05",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [
			{
				"type": "server_tool_use",
				"id": "srvtoolu_01",
				"name": "web_search",
				"input": {"query": "claude shannon birth date"}
			},
			{
				"type": "web_search_tool_result",
				"tool_use_id": "srvtoolu_01",
				"content": [
					{"type": "web_search_result", "url": "https://en.wikipedia.org/wiki/Claude_Shannon", "title": "Claude Shannon - Wikipedia"}
				]
			},
			{
				"type": "text",
				"text": "Claude Shannon was born on April 30, 1916.",
				"citations": [
					{
						"type": "web_search_result_location",
						"url": "https://en.wikipedia.org/wiki/Claude_Shannon",
						"title": "Claude Shannon - Wikipedia",
						"cited_text": "born on April 30, 1916"
					}
				]
			}
		],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 20, "output_tokens": 30}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	require.Len(t, resp.Output, 2)

	wsCall := resp.Output[0]
	assert.Equal(t, "web_search_call", wsCall.Type)
	assert.Equal(t, "completed", wsCall.Status)
	action, ok := wsCall.Action.(map[string]interface{})
	require.True(t, ok, "Action must be a {type, query} map")
	assert.Equal(t, "search", action["type"])
	assert.Equal(t, "claude shannon birth date", action["query"])

	msg := resp.Output[1]
	assert.Equal(t, "message", msg.Type)
	require.Len(t, msg.Content, 1)
	text := msg.Content[0]
	assert.Equal(t, "Claude Shannon was born on April 30, 1916.", text.Text)
	require.Len(t, text.Annotations, 1)
	ann := text.Annotations[0]
	assert.Equal(t, "url_citation", ann.Type)
	assert.Equal(t, "https://en.wikipedia.org/wiki/Claude_Shannon", ann.URL)
	assert.Equal(t, "Claude Shannon - Wikipedia", ann.Title)
	assert.Equal(t, 0, ann.StartIndex)
	assert.Equal(t, len(text.Text), ann.EndIndex)
}

// TestAnthropicToResponsesResponse_WebSearchCitationSpansWholeBlock verifies
// that a citation whose cited_text is an excerpt from the source page (not a
// substring of the response text at all) still produces an annotation,
// spanning the whole text block rather than being dropped or mis-offset.
func TestAnthropicToResponsesResponse_WebSearchCitationSpansWholeBlock(t *testing.T) {
	body := `{
		"id": "msg_06",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [
			{
				"type": "text",
				"text": "Some answer text.",
				"citations": [
					{"type": "web_search_result_location", "url": "https://example.com", "cited_text": "not present anywhere"}
				]
			}
		],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 5, "output_tokens": 5}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	require.Len(t, resp.Output, 1)
	require.Len(t, resp.Output[0].Content, 1)
	annotations := resp.Output[0].Content[0].Annotations
	require.Len(t, annotations, 1)
	assert.Equal(t, "url_citation", annotations[0].Type)
	assert.Equal(t, "https://example.com", annotations[0].URL)
	assert.Equal(t, 0, annotations[0].StartIndex)
	assert.Equal(t, len("Some answer text."), annotations[0].EndIndex)
}

func TestAnthropicToResponsesResponse_Thinking(t *testing.T) {
	body := `{
		"id": "msg_04",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [
			{
				"type": "thinking",
				"thinking": "I am reasoning about this...",
				"signature": "enc_sig_xyz"
			},
			{"type": "text", "text": "Here is my answer."}
		],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 50, "output_tokens": 80}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	// Output: reasoning item first, then message item
	require.Len(t, resp.Output, 2)

	reasoning := resp.Output[0]
	assert.Equal(t, "reasoning", reasoning.Type)
	require.Len(t, reasoning.Summary, 1)
	assert.Equal(t, "summary_text", reasoning.Summary[0].Type)
	assert.Equal(t, "I am reasoning about this...", reasoning.Summary[0].Text)
	assert.Equal(t, "enc_sig_xyz", reasoning.EncryptedContent)

	msg := resp.Output[1]
	assert.Equal(t, "message", msg.Type)
	require.Len(t, msg.Content, 1)
	assert.Equal(t, "Here is my answer.", msg.Content[0].Text)
}

func TestAnthropicToResponsesResponse_EmptyContent(t *testing.T) {
	body := `{
		"id": "msg_05",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 5, "output_tokens": 0}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	// Should return at least one message item (even if empty)
	require.NotEmpty(t, resp.Output)
	assert.Equal(t, "message", resp.Output[0].Type)
}

func TestAnthropicToResponsesResponse_CachedTokens(t *testing.T) {
	body := `{
		"id": "msg_06",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "text", "text": "ok"}],
		"stop_reason": "end_turn",
		"usage": {
			"input_tokens": 100,
			"output_tokens": 50,
			"cache_read_input_tokens": 80
		}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	assert.Equal(t, 80, resp.Usage.InputTokensDetails.CachedTokens)
}

func TestAnthropicToResponsesResponse_CacheUsageUsesInclusiveInputTotal(t *testing.T) {
	body := `{
		"id": "msg_cache_total",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "text", "text": "ok"}],
		"stop_reason": "end_turn",
		"usage": {
			"input_tokens": 100,
			"output_tokens": 10,
			"cache_read_input_tokens": 80,
			"cache_creation_input_tokens": 20,
			"cache_creation": {"ephemeral_5m_input_tokens": 5, "ephemeral_1h_input_tokens": 15}
		}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)
	require.NotNil(t, resp.Usage)
	assert.Equal(t, 200, resp.Usage.InputTokens)
	assert.Equal(t, 210, resp.Usage.TotalTokens)

	raw, err := json.Marshal(resp.Usage.InputTokensDetails)
	require.NoError(t, err)
	var details map[string]interface{}
	require.NoError(t, json.Unmarshal(raw, &details))
	assert.Equal(t, float64(80), details["cached_tokens"])
	assert.Equal(t, float64(20), details["cache_creation_tokens"])
	ttlDetails := details["cache_creation_token_details"].(map[string]interface{})
	assert.Equal(t, float64(5), ttlDetails["ephemeral_5m_input_tokens"])
	assert.Equal(t, float64(15), ttlDetails["ephemeral_1h_input_tokens"])
}

func TestAnthropicToResponsesResponse_PreservesAlibabaCacheType(t *testing.T) {
	// cache_type is not part of Anthropic's native schema — it only appears
	// on a body this router itself produced (chatUsageToMessages, for an
	// Alibaba/Qwen credential answering a /v1/messages request), or on a
	// body relayed through an upstream AIR/proxy-type credential chaining
	// through another instance of this router. It must survive the
	// Anthropic -> Responses API conversion so billing (which reads this
	// converted usage back) still sees the explicit-cache marker.
	body := `{
		"id": "msg_alibaba_chained",
		"type": "message",
		"role": "assistant",
		"model": "qwen3.7-flash",
		"content": [{"type": "text", "text": "ok"}],
		"stop_reason": "end_turn",
		"usage": {
			"input_tokens": 6,
			"output_tokens": 511,
			"cache_read_input_tokens": 1486,
			"cache_creation_input_tokens": 335,
			"cache_creation": {"ephemeral_5m_input_tokens": 335},
			"cache_type": "ephemeral"
		}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "qwen3.7-flash", "", 0)
	require.NoError(t, err)
	require.NotNil(t, resp.Usage)

	raw, err := json.Marshal(resp.Usage.InputTokensDetails)
	require.NoError(t, err)
	var details map[string]interface{}
	require.NoError(t, json.Unmarshal(raw, &details))
	assert.Equal(t, "ephemeral", details["cache_type"])
	assert.Equal(t, float64(1486), details["cached_tokens"])
}

func TestAnthropicToResponsesResponse_CustomResponseID(t *testing.T) {
	body := `{
		"id": "msg_07",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "text", "text": "hi"}],
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 1, "output_tokens": 1}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "resp_custom_id", 1234567890)
	require.NoError(t, err)

	assert.Equal(t, "resp_custom_id", resp.ID)
	assert.Equal(t, int64(1234567890), resp.CreatedAt)
}

func TestAnthropicToResponsesResponse_RequiredSchemaFields(t *testing.T) {
	body := `{
		"id": "msg_schema",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "tool_use", "id": "tool_abc", "name": "get_weather", "input": {"city": "London"}}],
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 20, "output_tokens": 30}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	assert.Equal(t, "auto", resp.ToolChoice)
	assert.Equal(t, "disabled", resp.Truncation)
	assert.Equal(t, "default", resp.ServiceTier)
	require.NotNil(t, resp.Temperature)
	assert.Equal(t, 1.0, *resp.Temperature)
	require.NotNil(t, resp.TopP)
	assert.Equal(t, 1.0, *resp.TopP)
	require.NotNil(t, resp.Text)

	raw, err := json.Marshal(resp)
	require.NoError(t, err)

	var parsed map[string]interface{}
	require.NoError(t, json.Unmarshal(raw, &parsed))
	assert.Equal(t, "auto", parsed["tool_choice"])
	assert.Equal(t, "disabled", parsed["truncation"])
	assert.Equal(t, "default", parsed["service_tier"])
	assert.Equal(t, float64(1), parsed["temperature"])
	assert.Equal(t, float64(1), parsed["top_p"])
	_, hasText := parsed["text"]
	assert.True(t, hasText)
}

func TestAnthropicStopReasonToStatus(t *testing.T) {
	tests := []struct {
		reason   string
		status   string
		hasExtra bool
	}{
		{"end_turn", "completed", false},
		{"tool_use", "completed", false},
		{"stop_sequence", "completed", false},
		{"", "completed", false},
		{"max_tokens", "incomplete", true},
		{"schema_enforcement_failed", "incomplete", true},
		{"unknown_reason", "completed", false},
	}

	for _, tc := range tests {
		t.Run(tc.reason, func(t *testing.T) {
			status, details := anthropicStopReasonToStatus(tc.reason)
			assert.Equal(t, tc.status, status)
			if tc.hasExtra {
				require.NotNil(t, details)
			} else {
				assert.Nil(t, details)
			}
		})
	}
}

func TestAnthropicToResponsesResponse_ComputerCall(t *testing.T) {
	body := `{
		"id": "msg_computer",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [
			{
				"type": "tool_use",
				"id": "toolu_abc123",
				"name": "computer",
				"input": {"action": "screenshot"}
			}
		],
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	require.Len(t, resp.Output, 1)
	ci := resp.Output[0]
	assert.Equal(t, "computer_call", ci.Type)
	assert.Equal(t, "completed", ci.Status)
	assert.Equal(t, "toolu_abc123", ci.CallID)
	assert.Equal(t, "computer", ci.Name)
	action, ok := ci.Action.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "screenshot", action["action"])
}

func TestAnthropicToResponsesResponse_ToolUseWithoutAction_IsFunctionCall(t *testing.T) {
	body := `{
		"id": "msg_fn",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [
			{
				"type": "tool_use",
				"id": "toolu_fn1",
				"name": "get_weather",
				"input": {"city": "Paris"}
			}
		],
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 10, "output_tokens": 5}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	require.Len(t, resp.Output, 1)
	fc := resp.Output[0]
	assert.Equal(t, "function_call", fc.Type)
	assert.Equal(t, "toolu_fn1", fc.CallID)
	assert.Equal(t, "get_weather", fc.Name)
	assert.Contains(t, fc.Arguments, "Paris")
}

func TestAnthropicUsageToUsage(t *testing.T) {
	body := `{
		"id": "msg_08",
		"type": "message",
		"role": "assistant",
		"model": "claude-opus-4-5",
		"content": [{"type": "text", "text": "x"}],
		"stop_reason": "end_turn",
		"usage": {
			"input_tokens": 100,
			"output_tokens": 50,
			"cache_read_input_tokens": 30
		}
	}`

	resp, err := AnthropicToResponsesResponse([]byte(body), "claude-opus-4-5", "", 0)
	require.NoError(t, err)

	assert.Equal(t, 130, resp.Usage.InputTokens)
	assert.Equal(t, 50, resp.Usage.OutputTokens)
	assert.Equal(t, 180, resp.Usage.TotalTokens)
	assert.Equal(t, 30, resp.Usage.InputTokensDetails.CachedTokens)
}
