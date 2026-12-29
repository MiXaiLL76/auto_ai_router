package openai

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func decodeBody(t *testing.T, body []byte) map[string]any {
	t.Helper()
	var out map[string]any
	require.NoError(t, json.Unmarshal(body, &out))
	return out
}

func TestApplyDefaultParams(t *testing.T) {
	defaults := map[string]any{
		"chat_template_kwargs": map[string]any{"enable_thinking": false},
		"temperature":          0.7,
		"top_k":                20.0,
	}

	t.Run("fills only what the client left out", func(t *testing.T) {
		body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0.1}`)
		got := decodeBody(t, ApplyDefaultParams(reqbody.Parse(body), defaults).Bytes())
		assert.EqualValues(t, 0.1, got["temperature"], "the client's value wins")
		assert.EqualValues(t, 20, got["top_k"])
		assert.Equal(t, map[string]any{"enable_thinking": false}, got["chat_template_kwargs"])
		assert.Equal(t, "m", got["model"])
		assert.Len(t, got["messages"], 1)
	})

	t.Run("an explicit null from the client is respected", func(t *testing.T) {
		got := decodeBody(t, ApplyDefaultParams(reqbody.Parse([]byte(`{"model":"m","temperature":null}`)), defaults).Bytes())
		assert.Nil(t, got["temperature"])
		assert.Contains(t, got, "temperature")
	})

	t.Run("client chat_template_kwargs is not merged with the default", func(t *testing.T) {
		got := decodeBody(t, ApplyDefaultParams(reqbody.Parse([]byte(`{"model":"m","chat_template_kwargs":{"enable_thinking":true}}`)), defaults).Bytes())
		assert.Equal(t, map[string]any{"enable_thinking": true}, got["chat_template_kwargs"])
	})

	t.Run("client values keep their exact bytes", func(t *testing.T) {
		out := string(ApplyDefaultParams(reqbody.Parse([]byte(`{"model":"m","seed":12345678901234567890}`)), defaults).Bytes())
		assert.Contains(t, out, `"seed":12345678901234567890`)
	})

	t.Run("body is returned untouched when there is nothing to add", func(t *testing.T) {
		body := []byte(`{"model":"m", "temperature": 1, "top_k": 5, "chat_template_kwargs": {}}`)
		assert.Equal(t, string(body), string(ApplyDefaultParams(reqbody.Parse(body), defaults).Bytes()))
	})

	t.Run("no defaults", func(t *testing.T) {
		body := []byte(`{"model":"m"}`)
		assert.Equal(t, string(body), string(ApplyDefaultParams(reqbody.Parse(body), nil).Bytes()))
		assert.Equal(t, string(body), string(ApplyDefaultParams(reqbody.Parse(body), map[string]any{}).Bytes()))
	})

	t.Run("non-object bodies are left alone", func(t *testing.T) {
		for _, body := range []string{``, `not json`, `[1,2]`, `null`, `"text"`} {
			assert.Equal(t, body, string(ApplyDefaultParams(reqbody.Parse([]byte(body)), defaults).Bytes()), body)
		}
	})
}

func TestApplyDefaultParams_MaxTokensSynonym(t *testing.T) {
	defaults := map[string]any{"max_tokens": json.Number("1024")}

	t.Run("filled when the client set neither spelling", func(t *testing.T) {
		got := decodeBody(t, ApplyDefaultParams(reqbody.Parse([]byte(`{"model":"m"}`)), defaults).Bytes())
		assert.EqualValues(t, 1024, got["max_tokens"])
	})

	t.Run("not added next to the client's max_completion_tokens", func(t *testing.T) {
		got := decodeBody(t, ApplyDefaultParams(reqbody.Parse([]byte(`{"model":"m","max_completion_tokens":256}`)), defaults).Bytes())
		assert.EqualValues(t, 256, got["max_completion_tokens"])
		assert.NotContains(t, got, "max_tokens", "two spellings of one limit are ambiguous")
	})

	t.Run("the client's max_tokens wins", func(t *testing.T) {
		got := decodeBody(t, ApplyDefaultParams(reqbody.Parse([]byte(`{"model":"m","max_tokens":64}`)), defaults).Bytes())
		assert.EqualValues(t, 64, got["max_tokens"])
	})

	t.Run("a large seed default keeps every digit", func(t *testing.T) {
		out := string(ApplyDefaultParams(reqbody.Parse([]byte(`{"model":"m"}`)), map[string]any{"seed": json.Number("9007199254740993")}).Bytes())
		assert.Contains(t, out, `"seed":9007199254740993`)
	})

	t.Run("a default keyed max_completion_tokens is not added next to the client's max_tokens", func(t *testing.T) {
		got := decodeBody(t, ApplyDefaultParams(
			reqbody.Parse([]byte(`{"model":"m","max_tokens":64}`)),
			map[string]any{"max_completion_tokens": json.Number("1024")},
		).Bytes())
		assert.EqualValues(t, 64, got["max_tokens"])
		assert.NotContains(t, got, "max_completion_tokens", "two spellings of one limit are ambiguous")
	})
}

func TestResponsesDefaultParams(t *testing.T) {
	t.Run("token limit is renamed to max_output_tokens", func(t *testing.T) {
		defaults := map[string]any{"max_tokens": 512.0, "temperature": 0.7}
		got := ResponsesDefaultParams(defaults)
		assert.Equal(t, map[string]any{"max_output_tokens": 512.0, "temperature": 0.7}, got)
		assert.Contains(t, defaults, "max_tokens", "input map is not modified")
	})

	t.Run("max_completion_tokens wins over max_tokens", func(t *testing.T) {
		got := ResponsesDefaultParams(map[string]any{"max_tokens": 1.0, "max_completion_tokens": 2.0})
		assert.Equal(t, map[string]any{"max_output_tokens": 2.0}, got)
	})

	t.Run("client max_output_tokens is not overridden", func(t *testing.T) {
		body := []byte(`{"model":"m","input":"hi","max_output_tokens":10}`)
		got := decodeBody(t, ApplyDefaultParams(reqbody.Parse(body), ResponsesDefaultParams(map[string]any{"max_tokens": 512.0})).Bytes())
		assert.EqualValues(t, 10, got["max_output_tokens"])
		assert.NotContains(t, got, "max_tokens")
	})

	t.Run("no token limit leaves defaults as is", func(t *testing.T) {
		defaults := map[string]any{"temperature": 0.7}
		assert.Equal(t, defaults, ResponsesDefaultParams(defaults))
	})
}
