package responses

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestChatToResponse_DeepSeekNativeTools(t *testing.T) {
	body := []byte(`{
		"id":"chatcmpl-ds-1","object":"chat.completion","created":1766000000,"model":"deepseek-flash",
		"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"Iceland has about 394,000 people.",
			"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/iceland","title":"Iceland","start_index":0,"end_index":10}}],
			"server_tool_calls":[{"index":0,"reasoning_content":"","calls":[{"index":0,"id":"srvtoolu_s_00_test","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["Iceland population"]},"status":"completed","sources":[{"type":"url","url":"https://example.com/iceland","title":"Iceland"}]}]}]}}],
		"usage":{"prompt_tokens":1905,"completion_tokens":72,"total_tokens":1977,"server_tool_use":{"web_search_requests":1,"tool_search":2,"tool_fetch":0,"tool_image_search":0}}
	}`)
	out, err := ChatToResponse(body)
	require.NoError(t, err)
	var resp struct {
		Output []struct {
			Type    string `json:"type"`
			ID      string `json:"id"`
			Kind    string `json:"kind"`
			Status  string `json:"status"`
			Action  map[string]any
			Content []struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				Annotations []struct {
					Type  string `json:"type"`
					URL   string `json:"url"`
					Title string `json:"title"`
				} `json:"annotations"`
			} `json:"content"`
		} `json:"output"`
		Usage struct {
			ServerToolUse struct {
				WebSearchRequests int `json:"web_search_requests"`
				ToolSearch        int `json:"tool_search"`
				ToolFetch         int `json:"tool_fetch"`
			} `json:"server_tool_use"`
		} `json:"usage"`
	}
	require.NoError(t, json.Unmarshal(out, &resp))
	require.Len(t, resp.Output, 2, string(out))
	assert.Equal(t, "web_search_call", resp.Output[0].Type)
	assert.Equal(t, "search", resp.Output[0].Kind)
	assert.Equal(t, "srvtoolu_s_00_test", resp.Output[0].ID)
	assert.Equal(t, "completed", resp.Output[0].Status)
	action, _ := resp.Output[0].Action["queries"].([]any)
	require.Len(t, action, 1)
	assert.Equal(t, "Iceland population", action[0])
	assert.Equal(t, "message", resp.Output[1].Type)
	require.Len(t, resp.Output[1].Content, 1)
	require.Len(t, resp.Output[1].Content[0].Annotations, 1)
	assert.Equal(t, "url_citation", resp.Output[1].Content[0].Annotations[0].Type)
	assert.Equal(t, "https://example.com/iceland", resp.Output[1].Content[0].Annotations[0].URL)
	assert.Equal(t, 1, resp.Usage.ServerToolUse.WebSearchRequests)
	assert.Equal(t, 2, resp.Usage.ServerToolUse.ToolSearch)
}

func TestChatToResponse_DeepSeekReadURL(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-ds-2","object":"chat.completion","created":1766000001,"model":"deepseek-flash",
		"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"Reserved.","server_tool_calls":[{"index":0,"calls":[{"index":0,"id":"srvtoolu_rl_00_test","type":"deepseek_read_url","kind":"read_link","action":{"type":"read_link","url":"https://example.com"},"status":"completed","page":{"url":"https://example.com","title":"Example Domain"},"signature":"sig"}]}]}}],
		"usage":{"prompt_tokens":500,"completion_tokens":30,"total_tokens":530,"server_tool_use":{"tool_fetch":1}}}`)
	out, err := ChatToResponse(body)
	require.NoError(t, err)
	var resp struct {
		Output []struct {
			Type      string `json:"type"`
			Kind      string `json:"kind"`
			Action    map[string]any
			Page      map[string]any
			Signature string `json:"signature"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(out, &resp))
	require.Len(t, resp.Output, 2)
	assert.Equal(t, "web_search_call", resp.Output[0].Type)
	assert.Equal(t, "read_link", resp.Output[0].Kind)
	assert.Equal(t, "open_page", resp.Output[0].Action["type"])
	assert.Equal(t, "https://example.com", resp.Output[0].Action["url"])
	assert.Equal(t, "https://example.com", resp.Output[0].Page["url"])
	assert.Equal(t, "sig", resp.Output[0].Signature)
	assert.Equal(t, "message", resp.Output[1].Type)
}

func TestRequestToChatForModel_DeepSeekNativeToolsKeptAndHistoryRestored(t *testing.T) {
	body := []byte(`{
		"model":"deepseek-flash",
		"tools":[{"type":"deepseek_web_search"},{"type":"deepseek_read_url"},{"type":"web_search"},{"type":"function","name":"f","parameters":{"type":"object"}}],
		"tool_choice":{"type":"deepseek_web_search"},
		"input":[
			{"role":"user","content":"Summarize https://example.com/"},
			{"type":"web_search_call","id":"srvtoolu_rl_00_test","status":"completed","kind":"read_link","action":{"type":"open_page","url":"https://example.com"},"page":{"url":"https://example.com","title":"Example Domain"},"signature":"tQU8k-redacted"},
			{"type":"message","role":"assistant","content":[{"type":"output_text","text":"The page is reserved."}]},
			{"role":"user","content":"Quote the first sentence."}
		]
	}`)
	chat, err := RequestToChatForModel(body, true)
	require.NoError(t, err)
	var parsed map[string]any
	require.NoError(t, json.Unmarshal(chat, &parsed))
	tools, _ := parsed["tools"].([]any)
	require.Len(t, tools, 3)
	assert.Equal(t, "deepseek_web_search", tools[0].(map[string]any)["type"])
	assert.Equal(t, "deepseek_read_url", tools[1].(map[string]any)["type"])
	assert.Equal(t, "function", tools[2].(map[string]any)["type"])
	_, hasChoice := parsed["tool_choice"]
	assert.False(t, hasChoice, "tool_choice naming a native tool must be dropped")
	msgs, _ := parsed["messages"].([]any)
	require.Len(t, msgs, 3)
	assistant, ok := msgs[1].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "assistant", assistant["role"])
	steps, _ := assistant["server_tool_calls"].([]any)
	require.Len(t, steps, 1)
	step := steps[0].(map[string]any)
	calls := step["calls"].([]any)
	require.Len(t, calls, 1)
	call := calls[0].(map[string]any)
	assert.Equal(t, "deepseek_read_url", call["type"])
	assert.Equal(t, "read_link", call["kind"])
	assert.Equal(t, "tQU8k-redacted", call["signature"])
	action := call["action"].(map[string]any)
	assert.Equal(t, "read_link", action["type"])
	parts, _ := assistant["content"].([]any)
	require.Len(t, parts, 1)
	assert.Equal(t, "The page is reserved.", parts[0].(map[string]any)["text"])

	// Without the flag the native tools are dropped, as before.
	plain, err := RequestToChat(body)
	require.NoError(t, err)
	var plainMap map[string]any
	require.NoError(t, json.Unmarshal(plain, &plainMap))
	plainTools, _ := plainMap["tools"].([]any)
	require.Len(t, plainTools, 1)
	assert.Equal(t, "function", plainTools[0].(map[string]any)["type"])
}

func TestTransformChatStreamToResponses_DeepSeekNativeTools(t *testing.T) {
	chunk1 := "data: " + `{"id":"chatcmpl-ds-1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"role":"assistant","content":"Iceland has about 394,000 people."}}]}` + "\n\n"
	chunk2 := "data: " + `{"id":"chatcmpl-ds-1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"server_tool_calls":[{"index":0,"reasoning_content":"","calls":[{"index":0,"id":"srvtoolu_s_00_test","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["Iceland population"]},"status":"completed","sources":[{"type":"url","url":"https://example.com/iceland","title":"Iceland"}]}]}],"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/iceland","title":"Iceland","start_index":0,"end_index":10}}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":1905,"completion_tokens":72,"total_tokens":1977,"server_tool_use":{"tool_search":2}}}` + "\n\n"
	stream := chunk1 + chunk2 + "data: [DONE]\n\n"
	var out strings.Builder
	var completed *Response
	err := TransformChatStreamToResponses(strings.NewReader(stream), &out, "deepseek-flash", func(r *Response) { completed = r })
	require.NoError(t, err)
	assert.Contains(t, out.String(), "web_search_call")
	assert.Contains(t, out.String(), "srvtoolu_s_00_test")
	assert.Contains(t, out.String(), "url_citation")
	assert.Contains(t, out.String(), `"tool_search":2`)
	require.NotNil(t, completed)
	var wsCount, msgCount int
	for _, item := range completed.Output {
		switch item.Type {
		case "web_search_call":
			wsCount++
			assert.Equal(t, "search", item.Kind)
			assert.Equal(t, "srvtoolu_s_00_test", item.ID)
		case "message":
			msgCount++
			require.Len(t, item.Content, 1)
			require.Len(t, item.Content[0].Annotations, 1)
			assert.Equal(t, "https://example.com/iceland", item.Content[0].Annotations[0].URL)
		}
	}
	assert.Equal(t, 1, wsCount, "web_search_call should appear once")
	assert.Equal(t, 1, msgCount)
}

func TestRequestToChatForModel_DeepSeekHistoryOnlyKeptOnCapableRoute(t *testing.T) {
	body := []byte(`{
		"model":"deepseek-flash",
		"tools":[{"type":"function","name":"f"}],
		"input":[
			{"role":"user","content":"Read https://example.com"},
			{"type":"web_search_call","id":"srvtoolu_rl_00_test","status":"completed","kind":"read_link","action":{"type":"open_page","url":"https://example.com"},"page":{"url":"https://example.com","title":"Example Domain"},"signature":"sig"},
			{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Done."}]},
			{"role":"user","content":"Next"}
		]
	}`)
	// Capable DeepSeek route: the history is restored, even without the native
	// tool being declared on this turn.
	capable, err := RequestToChatForModel(body, true)
	require.NoError(t, err)
	var parsed map[string]any
	require.NoError(t, json.Unmarshal(capable, &parsed))
	msgs := parsed["messages"].([]any)
	assistant, ok := msgs[1].(map[string]any)
	require.True(t, ok)
	steps, _ := assistant["server_tool_calls"].([]any)
	require.Len(t, steps, 1)

	// Any other provider: the DeepSeek-only field must not leak there; the
	// native item becomes a plain synthetic tool turn instead.
	other, err := RequestToChatForModel(body, false)
	require.NoError(t, err)
	var otherParsed map[string]any
	require.NoError(t, json.Unmarshal(other, &otherParsed))
	for _, m := range otherParsed["messages"].([]any) {
		if msg, ok := m.(map[string]any); ok {
			_, has := msg["server_tool_calls"]
			assert.False(t, has, "server_tool_calls must not reach a non-DeepSeek route")
		}
	}
}

func TestTransformChatStreamToResponses_DeepSeekEventDrivenOrder(t *testing.T) {
	// DeepSeek's documented stream: server_tool_event call_started arrives
	// before the answer text, the final chunk carries server_tool_calls and
	// annotations. The call item is opened and indexed before the message.
	stream := "data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"server_tool_event":{"type":"call_started","step":0,"call":{"index":0,"id":"srvtoolu_s_00_test","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["q"]},"status":"completed"}},"delta":{"role":"assistant"}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"server_tool_event":{"type":"call_completed","step":0,"call":{"index":0,"id":"srvtoolu_s_00_test","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["q"]},"status":"completed","sources":[{"type":"url","url":"https://example.com"}]}},"delta":{"role":"assistant"}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"content":"Iceland has about 394,000 people."}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"server_tool_calls":[{"index":0,"reasoning_content":"","calls":[{"index":0,"id":"srvtoolu_s_00_test","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["q"]},"status":"completed","sources":[{"type":"url","url":"https://example.com"}]}]}],"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com","title":"Example","start_index":0,"end_index":5}}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"server_tool_use":{"tool_search":1}}}` + "\n\n" +
		"data: [DONE]\n\n"
	var out strings.Builder
	var completed *Response
	err := TransformChatStreamToResponses(strings.NewReader(stream), &out, "deepseek-flash", func(r *Response) { completed = r })
	require.NoError(t, err)
	require.NotNil(t, completed)
	require.Len(t, completed.Output, 2)
	assert.Equal(t, "web_search_call", completed.Output[0].Type)
	assert.Equal(t, "message", completed.Output[1].Type)
	addedCall := strings.Index(out.String(), `"type":"web_search_call"`)
	addedMsg := strings.Index(out.String(), `"type":"message"`)
	assert.Greater(t, addedMsg, addedCall, "the web_search_call item must be announced before the message")
	assert.Contains(t, out.String(), "response.web_search_call.completed")
}

func TestTransformChatStreamToResponses_DeepSeekTextStreamsIncrementallyWhenToolDeclaredButUnused(t *testing.T) {
	// A declared-but-unused native tool must not buffer the answer: each
	// content delta is written as its own output_text.delta as it arrives.
	stream := "data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello "}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"content":"world"}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}` + "\n\n" +
		"data: [DONE]\n\n"
	var out strings.Builder
	err := TransformChatStreamToResponses(strings.NewReader(stream), &out, "deepseek-flash")
	require.NoError(t, err)
	assert.Equal(t, 2, strings.Count(out.String(), "event: response.output_text.delta"), "each content delta must stream immediately")
	assert.Contains(t, out.String(), `"delta":"Hello "`)
	assert.Contains(t, out.String(), `"delta":"world"`)
}

func TestTransformChatStreamToResponses_DeepSeekFailedCallNotCompleted(t *testing.T) {
	stream := "data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"server_tool_event":{"type":"call_started","step":0,"call":{"index":0,"id":"srvtoolu_rl_00_fail","type":"deepseek_read_url","kind":"read_link","action":{"type":"read_link","url":"https://bad.example"},"status":"failed"}},"delta":{"role":"assistant"}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"server_tool_calls":[{"index":0,"calls":[{"index":0,"id":"srvtoolu_rl_00_fail","type":"deepseek_read_url","kind":"read_link","action":{"type":"read_link","url":"https://bad.example"},"status":"failed","error":{"code":"url_not_accessible"}}]}],"content":"Could not read."},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"server_tool_use":{"tool_fetch":1}}}` + "\n\n" + "data: [DONE]\n\n"
	var out strings.Builder
	var completed *Response
	err := TransformChatStreamToResponses(strings.NewReader(stream), &out, "deepseek-flash", func(r *Response) { completed = r })
	require.NoError(t, err)
	assert.NotContains(t, out.String(), "response.web_search_call.completed")
	assert.Contains(t, out.String(), `"status":"failed"`)
	require.NotNil(t, completed)
	require.NotEmpty(t, completed.Output)
	assert.Equal(t, "web_search_call", completed.Output[0].Type)
	assert.Equal(t, "failed", completed.Output[0].Status)
}

func TestChatToResponse_DeepSeekReadURLAbsentAction(t *testing.T) {
	body := []byte(`{"id":"x","object":"chat.completion","created":1,"model":"deepseek-flash","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"Read.","server_tool_calls":[{"index":0,"calls":[{"index":0,"id":"srvtoolu_rl_x","type":"deepseek_read_url","kind":"read_link","status":"completed"}]}]}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"server_tool_use":{"tool_fetch":1}}}`)
	out, err := ChatToResponse(body)
	require.NoError(t, err)
	var resp struct {
		Output []struct {
			Type   string `json:"type"`
			Action map[string]any
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(out, &resp))
	require.Len(t, resp.Output, 2)
	assert.Equal(t, "web_search_call", resp.Output[0].Type)
	action := resp.Output[0].Action
	require.NotNil(t, action)
	assert.Equal(t, "open_page", action["type"], "absent action must still fall back to open_page for read_link")
}

func TestChatToResponse_DeepSeekCitationsWithoutContent(t *testing.T) {
	body := []byte(`{"id":"x","object":"chat.completion","created":1,"model":"deepseek-flash","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com","title":"Ex","start_index":0,"end_index":0}}],"server_tool_calls":[{"index":0,"calls":[{"index":0,"id":"s1","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["q"]},"status":"completed"}]}]}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"server_tool_use":{"tool_search":1}}}`)
	out, err := ChatToResponse(body)
	require.NoError(t, err)
	var resp struct {
		Output []struct {
			Type    string `json:"type"`
			Content []struct {
				Type        string `json:"type"`
				Annotations []struct {
					URL string `json:"url"`
				} `json:"annotations"`
			} `json:"content"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(out, &resp))
	require.Len(t, resp.Output, 2)
	assert.Equal(t, "message", resp.Output[1].Type)
	require.Len(t, resp.Output[1].Content, 1)
	assert.Equal(t, "output_text", resp.Output[1].Content[0].Type)
	require.Len(t, resp.Output[1].Content[0].Annotations, 1)
	assert.Equal(t, "https://example.com", resp.Output[1].Content[0].Annotations[0].URL)
}

func TestTransformChatStreamToResponses_DeepSeekDoneCarriesFinalSignature(t *testing.T) {
	// call_completed has no signature (DeepSeek sends it only in the final
	// chunk's server_tool_calls): the output_item.done must carry it.
	stream := "data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"server_tool_event":{"type":"call_started","step":0,"call":{"index":0,"id":"srvtoolu_rl_1","type":"deepseek_read_url","kind":"read_link","action":{"type":"read_link","url":"https://example.com"},"status":"completed"}},"delta":{"role":"assistant"}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"server_tool_event":{"type":"call_completed","step":0,"call":{"index":0,"id":"srvtoolu_rl_1","type":"deepseek_read_url","kind":"read_link","action":{"type":"read_link","url":"https://example.com"},"status":"completed","page":{"url":"https://example.com","title":"Example Domain"}}},"delta":{"role":"assistant"}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"content":"Reserved."}}]}` + "\n\n" +
		"data: " + `{"id":"c1","object":"chat.completion.chunk","created":1766000000,"model":"deepseek-flash","choices":[{"index":0,"delta":{"server_tool_calls":[{"index":0,"reasoning_content":"","calls":[{"index":0,"id":"srvtoolu_rl_1","type":"deepseek_read_url","kind":"read_link","action":{"type":"read_link","url":"https://example.com"},"status":"completed","page":{"url":"https://example.com","title":"Example Domain"},"signature":"SIG-FINAL"}]}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"server_tool_use":{"tool_fetch":1}}}` + "\n\n" +
		"data: [DONE]\n\n"
	var out strings.Builder
	var completed *Response
	require.NoError(t, TransformChatStreamToResponses(strings.NewReader(stream), &out, "deepseek-flash", func(r *Response) { completed = r }))
	require.NotNil(t, completed)
	require.NotEmpty(t, completed.Output)
	assert.Equal(t, "web_search_call", completed.Output[0].Type)
	assert.Equal(t, "SIG-FINAL", completed.Output[0].Signature)
	assert.Equal(t, "open_page", completed.Output[0].Action.(map[string]any)["type"])
	assert.Equal(t, 2, strings.Count(out.String(), `event: response.output_item.done`), "one done event for the call and one for the message")
	// The call's done event carries the signature.
	doneIdx := strings.Index(out.String(), "event: response.output_item.done")
	assert.Contains(t, out.String()[doneIdx:doneIdx+400], "SIG-FINAL")
}

func TestChatToResponse_DeepSeekCitationsPerMultipartContent(t *testing.T) {
	body := []byte(`{"id":"x","object":"chat.completion","created":1,"model":"deepseek-flash","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":[{"type":"text","text":"First part. "},{"type":"text","text":"Second part has the citation."}],"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/a","title":"A","start_index":0,"end_index":5}},{"type":"url_citation","url_citation":{"url":"https://example.com/b","title":"B","start_index":12,"end_index":20}}],"server_tool_calls":[{"index":0,"calls":[{"index":0,"id":"s1","type":"deepseek_web_search","kind":"search","action":{"type":"search","queries":["q"]},"status":"completed"}]}]}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"server_tool_use":{"tool_search":1}}}`)
	out, err := ChatToResponse(body)
	require.NoError(t, err)
	var resp struct {
		Output []struct {
			Type    string `json:"type"`
			Content []struct {
				Text        string `json:"text"`
				Annotations []struct {
					URL        string `json:"url"`
					StartIndex int    `json:"start_index"`
					EndIndex   int    `json:"end_index"`
				} `json:"annotations"`
			} `json:"content"`
		} `json:"output"`
	}
	require.NoError(t, json.Unmarshal(out, &resp))
	require.Len(t, resp.Output, 2)
	msg := resp.Output[1]
	require.Equal(t, "message", msg.Type)
	require.Len(t, msg.Content, 2)
	require.Len(t, msg.Content[0].Annotations, 1, "first citation belongs to the first part")
	assert.Equal(t, "https://example.com/a", msg.Content[0].Annotations[0].URL)
	assert.Equal(t, 0, msg.Content[0].Annotations[0].StartIndex)
	assert.Equal(t, 5, msg.Content[0].Annotations[0].EndIndex)
	require.Len(t, msg.Content[1].Annotations, 1, "second citation belongs to the second part")
	assert.Equal(t, "https://example.com/b", msg.Content[1].Annotations[0].URL)
	assert.Equal(t, 0, msg.Content[1].Annotations[0].StartIndex, "offset is relative to the second part")
	assert.Equal(t, 8, msg.Content[1].Annotations[0].EndIndex)
}
