package anthropic

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMessagesToChat_DisabledThinkingEffort(t *testing.T) {
	for _, model := range []string{"qwen4-35b-a3b", "qwen/qwen4-max", "gpt-6-sol", "gpt-5", "qwen3-32b", "claude-opus-5-5"} {
		t.Run(model, func(t *testing.T) {
			chat, _, err := MessagesToChat([]byte(`{"model":"` + model + `","max_tokens":128,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"OK"}]}`))
			require.NoError(t, err)
			var body map[string]interface{}
			require.NoError(t, json.Unmarshal(chat, &body))
			switch model {
			case "gpt-5", "qwen3-32b", "claude-opus-5-5":
				assert.NotContains(t, body, "reasoning_effort")
			default:
				assert.Equal(t, "none", body["reasoning_effort"])
			}
			if model == "claude-opus-5-5" {
				assert.Equal(t, map[string]interface{}{"type": "disabled"}, body["thinking"])
			}
		})
	}
}

func TestMessagesToChat_ToolResultCacheControlRoundTrip(t *testing.T) {
	body := []byte(`{
		"model":"claude-opus-5-5","max_tokens":1024,
		"messages":[
			{"role":"assistant","content":[{"type":"tool_use","id":"toolu_test","name":"test","input":{}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_test","content":"result","cache_control":{"type":"ephemeral","ttl":"1h"}}]}
		]
	}`)
	chat, _, err := MessagesToChat(body)
	require.NoError(t, err)
	converted, err := OpenAIToAnthropic(chat, "", true, nil)
	require.NoError(t, err)

	messages := parseBody(t, converted)["messages"].([]interface{})
	require.Len(t, messages, 2)
	results := messages[1].(map[string]interface{})["content"].([]interface{})
	require.Len(t, results, 1)
	result, err := json.Marshal(results[0])
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"tool_result","tool_use_id":"toolu_test","content":[{"type":"text","text":"result"}],"cache_control":{"type":"ephemeral","ttl":"1h"}}`, string(result))
}

func TestTruncateToolNamePreservesUTF8(t *testing.T) {
	// A multi-byte-rune name whose byte length exceeds maxOpenAIToolNameLength must
	// not be sliced mid-rune, which would produce invalid UTF-8.
	name := strings.Repeat("Привет", 20) // Cyrillic "Привет" x20, 2 bytes/rune
	truncated := truncateToolName(name)

	require.True(t, utf8.ValidString(truncated), "truncated name must be valid UTF-8: %q", truncated)
	require.LessOrEqual(t, len(truncated), maxOpenAIToolNameLength)
}

func TestMessagesToChat(t *testing.T) {
	longName := strings.Repeat("tool", 20)
	body := []byte(`{
		"model":"claude-alias",
		"max_tokens":512,
		"system":[{"type":"text","text":"Be concise","cache_control":{"type":"ephemeral"}}],
		"messages":[
			{"role":"assistant","content":[
				{"type":"text","text":"Calling "},
				{"type":"tool_use","id":"tool.1","name":"` + longName + `","input":{"q":"weather"}}
			]},
			{"role":"user","content":[
				{"type":"tool_result","tool_use_id":"tool.1","content":[{"type":"text","text":"sunny"}]},
				{"type":"text","text":"Continue"},
				{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}
			]}
		],
		"tools":[{"name":"` + longName + `","description":"Search","input_schema":{"type":"object"}}],
		"tool_choice":{"type":"tool","name":"` + longName + `"},
		"stop_sequences":["STOP"],
		"metadata":{"user_id":"user-1"},
		"stream":true
	}`)

	converted, metadata, err := MessagesToChat(body)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(converted, &got))
	assert.Equal(t, "claude-alias", got["model"])
	assert.Equal(t, []interface{}{"STOP"}, got["stop"])
	assert.Equal(t, "user-1", got["user"])
	assert.Equal(t, map[string]interface{}{"include_usage": true}, got["stream_options"])
	require.Len(t, metadata.ToolNames, 1)

	messages := got["messages"].([]interface{})
	require.Len(t, messages, 4)
	assert.Equal(t, "system", messages[0].(map[string]interface{})["role"])
	assert.Equal(t, "assistant", messages[1].(map[string]interface{})["role"])
	assert.Equal(t, "tool", messages[2].(map[string]interface{})["role"])
	assert.Equal(t, "user", messages[3].(map[string]interface{})["role"])

	tool := got["tools"].([]interface{})[0].(map[string]interface{})
	truncated := tool["function"].(map[string]interface{})["name"].(string)
	assert.Len(t, truncated, maxOpenAIToolNameLength)
	assert.Equal(t, longName, metadata.ToolNames[truncated])
	assert.Equal(t, truncated, got["tool_choice"].(map[string]interface{})["function"].(map[string]interface{})["name"])
}

// OpenAI and Mistral reject a Chat request over context_management, a gateway in
// front of Claude reads it. The cache_control markers stay for every model.
func TestMessagesToChat_ContextManagementOnlyForClaude(t *testing.T) {
	const edits = `"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},`
	for model, kept := range map[string]string{
		"mistral-large-4-0":           "",
		"anthropic/claude-sonnet-4-6": edits,
	} {
		rest := `"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]}`
		converted, _, err := MessagesToChat([]byte(`{"model":"` + model + `","max_tokens":10,` + edits + rest))
		require.NoError(t, err)
		assert.JSONEq(t, `{"model":"`+model+`","max_tokens":10,`+kept+rest, string(converted))
	}
}

// TestMessagesToChat_SystemRoleInMessagesArray covers clients that send the system
// prompt as a role:"system"/"developer" message inside "messages" instead of using the
// top-level "system" field the Messages API spec requires — accepted for compatibility
// rather than rejected with "unsupported message role".
func TestMessagesToChat_SystemRoleInMessagesArray(t *testing.T) {
	body := []byte(`{
		"model":"claude-opus-4-8",
		"max_tokens":512,
		"messages":[
			{"role":"system","content":"Be concise"},
			{"role":"user","content":"Hi"}
		]
	}`)

	converted, _, err := MessagesToChat(body)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(converted, &got))
	messages := got["messages"].([]interface{})
	require.Len(t, messages, 2)
	first := messages[0].(map[string]interface{})
	assert.Equal(t, "system", first["role"])
	assert.Equal(t, "Be concise", first["content"])
	assert.Equal(t, "user", messages[1].(map[string]interface{})["role"])
}

func TestMessagesToChat_DocumentProviderFileIDRejected(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"max_tokens":128,
		"messages":[{
			"role":"user",
			"content":[{
				"type":"document",
				"source":{"type":"file","file_id":"file_abc"}
			}]
		}]
	}`)

	_, _, err := MessagesToChat(body)

	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.True(t, errors.As(err, &validationErr))
	assert.Equal(t, "messages.content.document.source.file_id", validationErr.Param)
	assert.Equal(t, "file_id is not supported for this route", validationErr.Message)
	assert.NotContains(t, err.Error(), "Anthropic")
}

// TestMessagesToChat_MaxTokensWrongTypeReportsParam covers a client sending
// "max_tokens" as a string on the native /v1/messages route, which must report
// invalid_type rather than being conflated with the field being absent.
func TestMessagesToChat_MaxTokensWrongTypeReportsParam(t *testing.T) {
	body := []byte(`{"model":"claude-haiku-4-5","max_tokens":"five","messages":[{"role":"user","content":"hi"}]}`)

	_, _, err := MessagesToChat(body)

	testhelpers.RequireValidationError(t, err, "max_tokens", "invalid_type")
}

// TestMessagesToChat_MaxTokensMissingReportsMissing covers the field genuinely absent
// (as opposed to present with the wrong type, above) -- must classify distinctly so a
// client can tell "you forgot this" apart from "you sent the wrong type".
func TestMessagesToChat_MaxTokensMissingReportsMissing(t *testing.T) {
	body := []byte(`{"model":"claude-haiku-4-5","messages":[{"role":"user","content":"hi"}]}`)

	_, _, err := MessagesToChat(body)

	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.True(t, errors.As(err, &validationErr))
	assert.Equal(t, "max_tokens", validationErr.Param)
	assert.NotEqual(t, "invalid_type", validationErr.Code)
}

// TestMessagesToChat_ModelWrongTypeReportsInvalidType covers review finding #2: a
// non-string "model" (e.g. 123) used to zero-value the type assertion to "", which
// matched the "model == \"\"" missing-parameter check before the invalid_type check
// below it ever ran -- the client got "Missing required parameter" for a field it did
// send, just with the wrong type. Type must now be checked before the empty-string
// value check.
func TestMessagesToChat_ModelWrongTypeReportsInvalidType(t *testing.T) {
	body := []byte(`{"model":123,"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)

	_, _, err := MessagesToChat(body)

	testhelpers.RequireValidationError(t, err, "model", "invalid_type")
}

func TestMessagesToChat_ModelMissingReportsMissing(t *testing.T) {
	body := []byte(`{"max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)

	_, _, err := MessagesToChat(body)

	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.True(t, errors.As(err, &validationErr))
	assert.Equal(t, "model", validationErr.Param)
	assert.NotEqual(t, "invalid_type", validationErr.Code)
}

// TestMessagesToChat_MessagesWrongTypeReportsInvalidType and
// TestMessagesToChat_MessagesEmptyReportsInvalidValue cover review finding #4:
// "messages" as a non-array and "messages" as an empty array used to both produce the
// same "Missing required parameter" -- present-wrong-type, present-empty-value, and
// genuinely-absent are three different client mistakes and must classify distinctly,
// same as max_tokens already does above.
func TestMessagesToChat_MessagesWrongTypeReportsInvalidType(t *testing.T) {
	body := []byte(`{"model":"claude-haiku-4-5","max_tokens":64,"messages":"not an array"}`)

	_, _, err := MessagesToChat(body)

	testhelpers.RequireValidationError(t, err, "messages", "invalid_type")
}

func TestMessagesToChat_MessagesEmptyReportsInvalidValue(t *testing.T) {
	body := []byte(`{"model":"claude-haiku-4-5","max_tokens":64,"messages":[]}`)

	_, _, err := MessagesToChat(body)

	testhelpers.RequireValidationError(t, err, "messages", "invalid_value")
}

func TestMessagesToChat_MessagesMissingReportsMissing(t *testing.T) {
	body := []byte(`{"model":"claude-haiku-4-5","max_tokens":64}`)

	_, _, err := MessagesToChat(body)

	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.True(t, errors.As(err, &validationErr))
	assert.Equal(t, "messages", validationErr.Param)
	assert.NotEqual(t, "invalid_type", validationErr.Code)
	assert.NotEqual(t, "invalid_value", validationErr.Code)
}

func TestMessagesToChat_MalformedDocumentSourceRejected(t *testing.T) {
	tests := []struct {
		name      string
		source    string
		wantParam string
	}{
		{
			name:      "base64 missing data",
			source:    `{"type":"base64","media_type":"application/pdf"}`,
			wantParam: "messages.content.document.source.data",
		},
		{
			name:      "base64 missing media type",
			source:    `{"type":"base64","data":"JVBERi0="}`,
			wantParam: "messages.content.document.source.media_type",
		},
		{
			name:      "url missing url",
			source:    `{"type":"url"}`,
			wantParam: "messages.content.document.source.url",
		},
		{
			name:      "unsupported source type",
			source:    `{"type":"unknown"}`,
			wantParam: "messages.content.document.source.type",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := []byte(`{
				"model":"claude-sonnet-4-5",
				"max_tokens":128,
				"messages":[{
					"role":"user",
					"content":[{
						"type":"document",
						"source":` + tt.source + `
					}]
				}]
			}`)

			_, _, err := MessagesToChat(body)

			require.Error(t, err)
			var validationErr *converterutil.RequestValidationError
			require.True(t, errors.As(err, &validationErr))
			assert.Equal(t, tt.wantParam, validationErr.Param)
		})
	}
}

func TestChatToMessages(t *testing.T) {
	longName := strings.Repeat("tool", 20)
	truncated := truncateToolName(longName)
	body := []byte(`{
		"id":"chatcmpl-1",
		"model":"model-alias",
		"choices":[{
			"index":0,
			"message":{
				"role":"assistant",
				"content":null,
				"reasoning_content":"thinking",
				"tool_calls":[{"id":"functions.weather:0","type":"function","function":{"name":"` + truncated + `","arguments":"{\"city\":\"Moscow\"}"}}]
			},
			"finish_reason":"tool_calls"
		}],
		"usage":{
			"prompt_tokens":120,
			"completion_tokens":8,
			"total_tokens":128,
			"prompt_tokens_details":{"cached_tokens":20,"cache_creation_tokens":10}
		}
	}`)

	converted, err := ChatToMessages(body, MessagesAdapterMetadata{ToolNames: map[string]string{truncated: longName}}, 0, 0)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(converted, &got))
	assert.Equal(t, "message", got["type"])
	assert.Equal(t, "assistant", got["role"])
	assert.Equal(t, "tool_use", got["stop_reason"])
	assert.Nil(t, got["stop_sequence"])
	content := got["content"].([]interface{})
	require.Len(t, content, 2)
	assert.Equal(t, "thinking", content[0].(map[string]interface{})["type"])
	tool := content[1].(map[string]interface{})
	assert.Equal(t, "tool_use", tool["type"])
	assert.Equal(t, "functions_weather_0", tool["id"])
	assert.Equal(t, longName, tool["name"])
	assert.Equal(t, "Moscow", tool["input"].(map[string]interface{})["city"])
	usage := got["usage"].(map[string]interface{})
	assert.Equal(t, float64(90), usage["input_tokens"])
	assert.Equal(t, float64(8), usage["output_tokens"])
	assert.Equal(t, float64(20), usage["cache_read_input_tokens"])
	assert.Equal(t, float64(10), usage["cache_creation_input_tokens"])
}

func TestChatToMessages_AlibabaExplicitCache(t *testing.T) {
	// Alibaba's cache_type (explicit cache marker) and its unsuffixed
	// cache_creation.ephemeral_5m_input_tokens detail (no _token_details
	// suffix) must survive the Chat Completions -> Messages API conversion
	// as our own extension field, since Anthropic's native schema has no
	// cache_type concept of its own.
	body := []byte(`{
		"id":"chatcmpl-1",
		"model":"qwen3.7-flash",
		"choices":[{
			"index":0,
			"message":{"role":"assistant","content":"hi"},
			"finish_reason":"stop"
		}],
		"usage":{
			"prompt_tokens":1827,
			"completion_tokens":511,
			"total_tokens":2338,
			"prompt_tokens_details":{"cached_tokens":1486,"cache_type":"ephemeral","cache_creation_input_tokens":335,"cache_write_tokens":335,"cache_creation":{"ephemeral_5m_input_tokens":335}}
		}
	}`)

	converted, err := ChatToMessages(body, MessagesAdapterMetadata{}, 0, 0)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(converted, &got))
	usage := got["usage"].(map[string]interface{})
	assert.Equal(t, "ephemeral", usage["cache_type"])
	assert.Equal(t, float64(1486), usage["cache_read_input_tokens"])
	assert.Equal(t, float64(335), usage["cache_creation_input_tokens"])
	cacheCreation := usage["cache_creation"].(map[string]interface{})
	assert.Equal(t, float64(335), cacheCreation["ephemeral_5m_input_tokens"])
}

func TestMessagesToChatPreservesThinkingForAnthropicProvider(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet",
		"max_tokens":4096,
		"thinking":{"type":"enabled","budget_tokens":1024},
		"messages":[
			{"role":"assistant","content":[
				{"type":"thinking","thinking":"reasoning","signature":"signature"},
				{"type":"tool_use","id":"functions.weather:0","name":"weather","input":{"city":"Moscow"}}
			]},
			{"role":"user","content":[
				{"type":"tool_result","tool_use_id":"functions.weather:0","content":"sunny"}
			]}
		]
	}`)

	chat, _, err := MessagesToChat(body)
	require.NoError(t, err)
	roundTrip, err := OpenAIToAnthropic(chat, "claude-sonnet", true, nil)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(roundTrip, &got))
	messages := got["messages"].([]interface{})
	assistant := messages[0].(map[string]interface{})["content"].([]interface{})
	assert.Equal(t, "thinking", assistant[0].(map[string]interface{})["type"])
	assert.Equal(t, "signature", assistant[0].(map[string]interface{})["signature"])
	assert.Equal(t, "functions_weather_0", assistant[1].(map[string]interface{})["id"])
	result := messages[1].(map[string]interface{})["content"].([]interface{})[0].(map[string]interface{})
	assert.Equal(t, "functions_weather_0", result["tool_use_id"])
}

func TestMessagesDocumentBase64RoundTrip(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"max_tokens":128,
		"messages":[{
			"role":"user",
			"content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]
		}]
	}`)

	block := roundTripFirstUserBlock(t, body)
	assert.Equal(t, "document", block["type"])
	source := block["source"].(map[string]interface{})
	assert.Equal(t, "base64", source["type"])
	assert.Equal(t, "application/pdf", source["media_type"])
	assert.Equal(t, "JVBERi0=", source["data"])
}

func TestMessagesDocumentURLRoundTrip(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"max_tokens":128,
		"messages":[{
			"role":"user",
			"content":[{"type":"document","source":{"type":"url","url":"https://example.com/document.pdf"}}]
		}]
	}`)

	block := roundTripFirstUserBlock(t, body)
	assert.Equal(t, "document", block["type"])
	source := block["source"].(map[string]interface{})
	assert.Equal(t, "url", source["type"])
	assert.Equal(t, "https://example.com/document.pdf", source["url"])
}

func TestMessagesImageBase64RoundTrip(t *testing.T) {
	body := []byte(`{
		"model":"claude-sonnet-4-5",
		"max_tokens":128,
		"messages":[{
			"role":"user",
			"content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]
		}]
	}`)

	block := roundTripFirstUserBlock(t, body)
	assert.Equal(t, "image", block["type"])
	source := block["source"].(map[string]interface{})
	assert.Equal(t, "base64", source["type"])
	assert.Equal(t, "image/png", source["media_type"])
	assert.Equal(t, "iVBORw0KGgo=", source["data"])
}

func TestTransformChatStreamToMessages(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"id":"chatcmpl-1","model":"model-alias","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
		"",
		`data: {"id":"chatcmpl-1","model":"model-alias","choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":null}]}`,
		"",
		`data: {"id":"chatcmpl-1","model":"model-alias","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}`,
		"",
		`data: {"id":"chatcmpl-1","model":"model-alias","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call.1","type":"function","function":{"name":"weather","arguments":""}}]},"finish_reason":null}]}`,
		"",
		`data: {"id":"chatcmpl-1","model":"model-alias","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Moscow\"}"}}]},"finish_reason":null}]}`,
		"",
		`data: {"id":"chatcmpl-1","model":"model-alias","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
		"",
		`data: {"id":"chatcmpl-1","model":"model-alias","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}`,
		"",
		"data: [DONE]",
		"",
	}, "\n")

	var output bytes.Buffer
	require.NoError(t, TransformChatStreamToMessages(strings.NewReader(stream), &output, "fallback-model", MessagesAdapterMetadata{}, 0, 0))

	got := output.String()
	assert.Contains(t, got, "event: message_start")
	assert.Contains(t, got, `"id":"chatcmpl-1"`)
	assert.Contains(t, got, `"thinking":"think","type":"thinking_delta"`)
	assert.Contains(t, got, `"text":"hello","type":"text_delta"`)
	assert.Contains(t, got, `"id":"call_1","input":{},"name":"weather","type":"tool_use"`)
	assert.Contains(t, got, `"partial_json":"{\"city\":\"Moscow\"}"`)
	assert.Contains(t, got, `"stop_reason":"tool_use"`)
	assert.Contains(t, got, `"input_tokens":10`)
	assert.Contains(t, got, `"output_tokens":4`)
	assert.True(t, strings.HasSuffix(got, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"))
}

// TestMessagesToChatPreservesVideoBlock covers the round trip for Anthropic-compatible
// providers that accept video content. Anthropic itself has no video block, so a client
// sending one is deliberately targeting a provider that reads it; the intermediate chat
// body has to carry the block through unchanged, or the request reaches the provider with
// the attachment missing and the model answers about media it never saw.
func TestMessagesToChatPreservesVideoBlock(t *testing.T) {
	body := []byte(`{
		"model":"video-capable-model",
		"max_tokens":128,
		"messages":[
			{"role":"user","content":[
				{"type":"text","text":"What happens in this video?"},
				{"type":"video","source":{"type":"url","url":"https://example.com/clip.mp4"}}
			]}
		]
	}`)

	converted, _, err := MessagesToChat(body)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(converted, &got))

	messages := got["messages"].([]interface{})
	require.Len(t, messages, 1)
	content := messages[0].(map[string]interface{})["content"].([]interface{})
	require.Len(t, content, 2)

	video := content[1].(map[string]interface{})
	assert.Equal(t, "video", video["type"])
	source := video["source"].(map[string]interface{})
	assert.Equal(t, "url", source["type"])
	assert.Equal(t, "https://example.com/clip.mp4", source["url"])
}

// TestMessagesToChatDropsVideoBlockWithoutSource guards the conversion against a malformed
// block: without a source there is nothing to forward, and emitting an empty attachment
// would be worse than leaving the text alone.
func TestMessagesToChatDropsVideoBlockWithoutSource(t *testing.T) {
	body := []byte(`{
		"model":"video-capable-model",
		"max_tokens":128,
		"messages":[
			{"role":"user","content":[
				{"type":"text","text":"Describe it"},
				{"type":"video"}
			]}
		]
	}`)

	converted, _, err := MessagesToChat(body)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(converted, &got))

	messages := got["messages"].([]interface{})
	require.Len(t, messages, 1)
	content := messages[0].(map[string]interface{})["content"].([]interface{})
	require.Len(t, content, 1)
	assert.Equal(t, "text", content[0].(map[string]interface{})["type"])
}

// TestMessagesToChatDropsVideoBlockWithUnrecognizedSource guards against forwarding a video
// block that the later Anthropic-shape conversion (mediaSourceFromMap) can't reconstruct: a
// source shape that isn't url/base64 would otherwise round-trip through chat only to be
// silently dropped downstream instead of never being kept in the first place.
func TestMessagesToChatDropsVideoBlockWithUnrecognizedSource(t *testing.T) {
	body := []byte(`{
		"model":"video-capable-model",
		"max_tokens":128,
		"messages":[
			{"role":"user","content":[
				{"type":"text","text":"Describe it"},
				{"type":"video","source":{"type":"file_id","file_id":"abc"}}
			]}
		]
	}`)

	converted, _, err := MessagesToChat(body)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(converted, &got))

	messages := got["messages"].([]interface{})
	require.Len(t, messages, 1)
	content := messages[0].(map[string]interface{})["content"].([]interface{})
	require.Len(t, content, 1)
	assert.Equal(t, "text", content[0].(map[string]interface{})["type"])
}

func roundTripFirstUserBlock(t *testing.T, messagesBody []byte) map[string]interface{} {
	t.Helper()

	chat, _, err := MessagesToChat(messagesBody)
	require.NoError(t, err)
	roundTrip, err := OpenAIToAnthropic(chat, "claude-sonnet-4-5", true, nil)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(roundTrip, &got))
	messages := got["messages"].([]interface{})
	require.NotEmpty(t, messages)
	content := messages[0].(map[string]interface{})["content"].([]interface{})
	require.NotEmpty(t, content)
	return content[0].(map[string]interface{})
}

// TestNormalizeMessagesForPassthrough_MalformedJSONClassifiesAs400 covers review item
// 3: this function's own json.Unmarshal of the client's raw /v1/messages passthrough
// body had the same plain-fmt.Errorf gap MessagesToChat was fixed for -- the exact same
// malformed request got a detailed 4xx on the credential that converts (MessagesToChat)
// and a generic 500 ("Failed to convert Messages API request") on a passthrough
// credential (this function), for no reason other than which route happened to handle
// it.
func TestNormalizeMessagesForPassthrough_MalformedJSONClassifiesAs400(t *testing.T) {
	_, err := NormalizeMessagesForPassthrough([]byte(`{not valid json`), "claude-opus-4.7", true)
	require.Error(t, err)
	var validationErr *converterutil.RequestValidationError
	require.True(t, errors.As(err, &validationErr))
	assert.Equal(t, "invalid_json", validationErr.Code)
}

// TestNormalizeMessagesForPassthrough_AdaptiveThinkingBeta covers the /v1/messages
// native-passthrough path: a client sending native Anthropic "thinking":{"type":"adaptive"}
// straight through still needs the effort-2025-11-24 beta. On Opus 4.7+ the sampling params
// (temperature/top_p/top_k) are dropped because those models reject them, so the client's
// temperature must not survive and the thinking side-effect must not re-add it.
func TestNormalizeMessagesForPassthrough_AdaptiveThinkingBeta(t *testing.T) {
	body := []byte(`{
		"model":"claude-opus-4.7",
		"max_tokens":100,
		"temperature":0.5,
		"messages":[{"role":"user","content":"hi"}],
		"thinking":{"type":"adaptive","effort":"high"},
		"anthropic_beta":["prompt-caching-2024-07-31"]
	}`)

	out, err := NormalizeMessagesForPassthrough(body, "claude-opus-4.7", true)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &got))
	assert.Equal(t, "adaptive", got["thinking"].(map[string]interface{})["type"])
	_, hasTemp := got["temperature"]
	assert.False(t, hasTemp, "temperature must be dropped for Opus 4.7+")
	assert.Equal(t,
		[]interface{}{"prompt-caching-2024-07-31", "effort-2025-11-24"},
		got["anthropic_beta"])
}

// TestNormalizeMessagesForPassthrough_SamplingRemoved verifies the native /v1/messages
// passthrough strips temperature/top_p/top_k for models that reject them (Opus 4.7+),
// even with no thinking config, and preserves them for older models.
func TestNormalizeMessagesForPassthrough_SamplingRemoved(t *testing.T) {
	body := `{"model":"M","max_tokens":100,"temperature":0.3,"top_p":0.9,"top_k":40,"messages":[{"role":"user","content":"hi"}]}`

	for _, m := range []string{"claude-opus-4-7", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "claude-fable-5"} {
		out, err := NormalizeMessagesForPassthrough([]byte(body), m, true)
		require.NoError(t, err)
		var got map[string]interface{}
		require.NoError(t, json.Unmarshal(out, &got))
		for _, k := range []string{"temperature", "top_p", "top_k"} {
			_, ok := got[k]
			assert.False(t, ok, "%s must be dropped for %s", k, m)
		}
	}
	for _, m := range []string{"claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"} {
		out, err := NormalizeMessagesForPassthrough([]byte(body), m, true)
		require.NoError(t, err)
		var got map[string]interface{}
		require.NoError(t, json.Unmarshal(out, &got))
		_, ok := got["temperature"]
		assert.True(t, ok, "temperature must be preserved for %s", m)
	}
}

// TestNormalizeMessagesForPassthrough_ThinkingForcesTempOnKeptModel guards the branch that
// re-adds temperature=1.0 when thinking is enabled on a model that still accepts sampling
// (Claude Sonnet 4.6 is adaptive-thinking but pre-4.7, so sampling is kept). Without this
// case, deleting that branch would silently omit the required temperature and no test fails.
func TestNormalizeMessagesForPassthrough_ThinkingForcesTempOnKeptModel(t *testing.T) {
	body := []byte(`{"model":"claude-sonnet-4-6","max_tokens":100,
		"messages":[{"role":"user","content":"hi"}],
		"thinking":{"type":"adaptive","effort":"high"}}`)

	out, err := NormalizeMessagesForPassthrough(body, "claude-sonnet-4-6", true)
	require.NoError(t, err)
	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &got))
	assert.Equal(t, 1.0, got["temperature"], "thinking must force temperature=1.0 on a sampling-accepting model")
}

// TestNormalizeMessagesForPassthrough_LegacyBudgetUpgradedOnAdaptiveModel covers a client
// still sending the legacy Claude 3.x "enabled"+budget_tokens shape to a model that only
// accepts the adaptive format — must be upgraded the same way OpenAIToAnthropic does, or the
// real Anthropic API would reject it.
func TestNormalizeMessagesForPassthrough_LegacyBudgetUpgradedOnAdaptiveModel(t *testing.T) {
	body := []byte(`{
		"model":"claude-opus-4.7",
		"max_tokens":100,
		"messages":[{"role":"user","content":"hi"}],
		"thinking":{"type":"enabled","budget_tokens":20000}
	}`)

	out, err := NormalizeMessagesForPassthrough(body, "claude-opus-4.7", true)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &got))
	thinking := got["thinking"].(map[string]interface{})
	assert.Equal(t, "adaptive", thinking["type"])
	assert.Equal(t, "high", got["output_config"].(map[string]interface{})["effort"])
	assert.Equal(t, []interface{}{"effort-2025-11-24"}, got["anthropic_beta"])
}

// TestNormalizeMessagesForPassthrough_DisablesThinkingForNonAnthropicBackend guards the
// CometAPI/ProMan passthrough case: omitting "thinking" means off for real Claude models, but
// other vendors behind these multi-vendor gateways default to autonomous thinking, silently
// burning tokens and truncating the visible answer unless explicitly disabled.
func TestNormalizeMessagesForPassthrough_DisablesThinkingForNonAnthropicBackend(t *testing.T) {
	body := []byte(`{
		"model":"claude-opus-4.7",
		"max_tokens":100,
		"messages":[{"role":"user","content":"hi"}]
	}`)

	out, err := NormalizeMessagesForPassthrough(body, "claude-opus-4.7", false)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &got))
	assert.Equal(t, "disabled", got["thinking"].(map[string]interface{})["type"])
}

// TestNormalizeMessagesForPassthrough_NoThinkingLeavesRealAnthropicBodyUntouched covers the
// common case: a plain request with no thinking config going to real Anthropic needs no
// normalization at all — omitting "thinking" already means off for Claude.
func TestNormalizeMessagesForPassthrough_NoThinkingLeavesRealAnthropicBodyUntouched(t *testing.T) {
	body := []byte(`{
		"model":"claude-opus-4.7",
		"max_tokens":100,
		"messages":[{"role":"user","content":"hi"}]
	}`)

	out, err := NormalizeMessagesForPassthrough(body, "claude-opus-4.7", true)
	require.NoError(t, err)

	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &got))
	assert.NotContains(t, got, "thinking")
}

// normalizePassthrough runs NormalizeMessagesForPassthrough on a one-message request with
// the extra top-level fields given (each starting with a comma).
func normalizePassthrough(t *testing.T, model string, realBackend bool, fields string) (map[string]interface{}, error) {
	t.Helper()
	body := `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}]` + fields + `}`
	out, err := NormalizeMessagesForPassthrough([]byte(body), model, realBackend)
	if err != nil {
		return nil, err
	}
	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &got))
	return got, nil
}

// An effort the client set explicitly is kept, for adaptive thinking and for a legacy
// budget upgraded to adaptive; none is injected over the model default.
func TestNormalizeMessagesForPassthrough_ExplicitEffortKept(t *testing.T) {
	for _, thinking := range []string{`{"type":"adaptive"}`, `{"type":"enabled","budget_tokens":2000}`} {
		got, err := normalizePassthrough(t, "claude-opus-4-8", true, `,"thinking":`+thinking+`,"output_config":{"effort":"xhigh"}`)
		require.NoError(t, err)
		assert.Equal(t, map[string]interface{}{"effort": "xhigh"}, got["output_config"], thinking)
	}
	got, err := normalizePassthrough(t, "claude-opus-4-8", true, `,"thinking":{"type":"adaptive"}`)
	require.NoError(t, err)
	assert.NotContains(t, got, "output_config", "no effort injected over the model default")
}

// An effort derived from the route catalog gets the same side effects as an explicit one:
// the native Anthropic passthrough must carry the effort beta header, and the model's
// required temperature. The client's own effort still wins over the route default.
func TestNormalizeMessagesForPassthrough_RouteEffortAddsBeta(t *testing.T) {
	profile := &config.MessagesReasoning{AdaptiveEffort: "high"}
	body := `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"}}`
	out, err := NormalizeMessagesForPassthroughWithReasoning([]byte(body), "claude-sonnet-4-6", true, profile)
	require.NoError(t, err)
	var got map[string]interface{}
	require.NoError(t, json.Unmarshal(out, &got))
	assert.Equal(t, map[string]interface{}{"effort": "high"}, got["output_config"])
	assert.Equal(t, []interface{}{"effort-2025-11-24"}, got["anthropic_beta"])
	assert.Equal(t, 1.0, got["temperature"])

	// The client's effort wins over the route default.
	clientBody := `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"},"output_config":{"effort":"low"}}`
	out, err = NormalizeMessagesForPassthroughWithReasoning([]byte(clientBody), "claude-sonnet-4-6", true, profile)
	require.NoError(t, err)
	got = nil
	require.NoError(t, json.Unmarshal(out, &got))
	assert.Equal(t, map[string]interface{}{"effort": "low"}, got["output_config"])

	// provider_default injects no effort, so no effort beta either.
	out, err = NormalizeMessagesForPassthroughWithReasoning([]byte(body), "claude-sonnet-4-6", true,
		&config.MessagesReasoning{AdaptiveEffort: config.MessagesAdaptiveProviderDefault})
	require.NoError(t, err)
	got = nil
	require.NoError(t, json.Unmarshal(out, &got))
	assert.NotContains(t, got, "output_config")
	assert.NotContains(t, got, "anthropic_beta")
}

func TestNormalizeMessagesForPassthrough_BlockBindingKeptWithBeta(t *testing.T) {
	got, err := normalizePassthrough(t, "claude-sonnet-5-5", true,
		`,"thinking":{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"drop_block"}},"output_config":{"effort":"medium"}`)
	require.NoError(t, err)
	assert.Equal(t, map[string]interface{}{"prefix_mismatch_behavior": "drop_block"}, got["thinking"].(map[string]interface{})["block_binding"])
	assert.Equal(t, []interface{}{thinkingBindingBeta}, got["anthropic_beta"])
}

// Thinking off the way each model takes it: Sonnet 5.5's "disabled" becomes
// between_tools, another model's between_tools becomes its own way to turn thinking off,
// and a model that can't run without thinking at that effort gets no thinking field (it
// runs adaptive) rather than a 400.
func TestNormalizeMessagesForPassthrough_ThinkingOffPerModel(t *testing.T) {
	betweenTools := map[string]interface{}{"type": "between_tools"}
	tests := []struct {
		name, model string
		realBackend bool
		fields      string
		want        interface{} // the thinking field; nil when absent
	}{
		{"sonnet 5.5 disabled", "claude-sonnet-5-5", true, `,"thinking":{"type":"disabled"},"output_config":{"effort":"high"}`, betweenTools},
		{"sonnet 5.5 between_tools", "claude-sonnet-5-5", true, `,"thinking":{"type":"between_tools"}`, betweenTools},
		{"sonnet 5 between_tools", "claude-sonnet-5", true, `,"thinking":{"type":"between_tools"}`, map[string]interface{}{"type": "disabled"}},
		{"opus 5.5 between_tools", "claude-opus-5-5", true, `,"thinking":{"type":"between_tools"}`, nil},
		{"opus 5 between_tools at max", "claude-opus-5", true, `,"thinking":{"type":"between_tools"},"output_config":{"effort":"max"}`, nil},
		{"gateway default-off sonnet 5.5", "claude-sonnet-5-5", false, ``, betweenTools},
		{"gateway default-off sonnet 5.5 at max", "claude-sonnet-5-5", false, `,"output_config":{"effort":"max"}`, nil},
		{"gateway default-off opus 5.5", "claude-opus-5-5", false, ``, nil},
		{"gateway default-off fable", "claude-fable-5-1", false, ``, nil},
		{"gateway default-off haiku 5.5 at xhigh", "claude-haiku-5-5", false, `,"output_config":{"effort":"xhigh"}`, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := normalizePassthrough(t, tt.model, tt.realBackend, tt.fields)
			require.NoError(t, err)
			assert.Equal(t, tt.want, got["thinking"])
		})
	}
}

// What the API rejects with Sonnet 5.5's between_tools is a router 400.
func TestNormalizeMessagesForPassthrough_InvalidThinkingOffRejected(t *testing.T) {
	for _, tt := range []struct{ fields, param string }{
		{`,"thinking":{"type":"between_tools"},"output_config":{"effort":"xhigh"}`, "output_config.effort"},
		{`,"thinking":{"type":"disabled"},"output_config":{"effort":"max"}`, "output_config.effort"},
		{`,"thinking":{"type":"between_tools","display":"summarized"}`, "thinking"},
		{`,"thinking":{"type":"between_tools","block_binding":{"prefix_mismatch_behavior":"error"}}`, "thinking"},
	} {
		_, err := normalizePassthrough(t, "claude-sonnet-5-5", true, tt.fields)
		testhelpers.RequireValidationError(t, err, tt.param, "")
	}
}

// The round trip rejects the same: the Chat form drops the effort beside thinking off, so
// OpenAIToAnthropic can't see it, and an OpenAI-compatible provider is never converted.
func TestMessagesToChat_InvalidThinkingOffRejected(t *testing.T) {
	for _, tt := range []struct{ fields, param string }{
		{`,"thinking":{"type":"between_tools"},"output_config":{"effort":"xhigh"}`, "output_config.effort"},
		{`,"thinking":{"type":"disabled"},"output_config":{"effort":"max"}`, "output_config.effort"},
		{`,"thinking":{"type":"between_tools","display":"summarized"}`, "thinking"},
		{`,"thinking":{"type":"between_tools","block_binding":{"prefix_mismatch_behavior":"error"}}`, "thinking"},
	} {
		body := `{"model":"claude-sonnet-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]` + tt.fields + `}`
		_, _, err := MessagesToChat([]byte(body))
		testhelpers.RequireValidationError(t, err, tt.param, "")
	}

	// Opus 5 has no between_tools rules, but it does have the effort limit:
	// it takes "disabled" to turn thinking off only up to effort "high", so
	// "disabled" at "max" is a request the model cannot serve -- the router
	// answers it itself rather than letting the provider's 400 through
	// (see validateThinkingOffEffort).
	body := `{"model":"claude-opus-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"},"output_config":{"effort":"max"}}`
	_, _, err := MessagesToChat([]byte(body))
	testhelpers.RequireValidationError(t, err, "output_config.effort", "")

	// A model that thinks only when asked has no such limit: for it, no
	// thinking field at all IS thinking off.
	body2 := `{"model":"claude-opus-4-7","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"},"output_config":{"effort":"max"}}`
	_, _, err = MessagesToChat([]byte(body2))
	require.NoError(t, err)
}

// The Messages API effort reaches Anthropic through the Chat adapter (Bedrock) next to a
// thinking config that thinks, over a budget-derived effort, and with thinking omitted on
// a model that thinks by default. It never travels as reasoning_effort beside disabled
// thinking: an OpenAI-compatible provider would read that as a request to reason.
func TestMessagesToChat_EffortThroughChatAdapter(t *testing.T) {
	convert := func(t *testing.T, model, fields string) (chat, anthropic map[string]interface{}) {
		t.Helper()
		body := `{"model":"` + model + `","max_tokens":100,"messages":[{"role":"user","content":"hi"}]` + fields + `}`
		chatBody, _, err := MessagesToChat([]byte(body))
		require.NoError(t, err)
		require.NoError(t, json.Unmarshal(chatBody, &chat))
		out, err := OpenAIToAnthropic(chatBody, model, true, nil)
		require.NoError(t, err)
		require.NoError(t, json.Unmarshal(out, &anthropic))
		return chat, anthropic
	}

	_, got := convert(t, "claude-opus-4-7", `,"thinking":{"type":"adaptive"},"output_config":{"effort":"low"}`)
	assert.Equal(t, map[string]interface{}{"effort": "low"}, got["output_config"])

	_, got = convert(t, "claude-opus-4-7", `,"thinking":{"type":"enabled","budget_tokens":2000},"output_config":{"effort":"xhigh"}`)
	assert.Equal(t, map[string]interface{}{"effort": "xhigh"}, got["output_config"], "the explicit effort wins over the budget")

	_, got = convert(t, "claude-sonnet-5-5", `,"output_config":{"effort":"low"}`)
	assert.Equal(t, map[string]interface{}{"type": "adaptive"}, got["thinking"], "omitting thinking runs adaptive on Sonnet 5.5")
	assert.Equal(t, map[string]interface{}{"effort": "low"}, got["output_config"])

	chat, got := convert(t, "claude-opus-4-7", `,"thinking":{"type":"disabled"},"output_config":{"effort":"high"}`)
	assert.NotContains(t, chat, "reasoning_effort")
	assert.NotContains(t, got, "thinking")

	// Without thinking on a model where that means off, thinking stays off: the effort
	// can't travel without turning it on.
	chat, got = convert(t, "claude-opus-4-7", `,"output_config":{"effort":"low"}`)
	assert.NotContains(t, chat, "reasoning_effort")
	assert.NotContains(t, got, "thinking")
}
