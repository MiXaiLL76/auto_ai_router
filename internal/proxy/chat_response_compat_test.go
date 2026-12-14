package proxy

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
)

func TestNormalizeSuccessfulResponseModelPreservesLargeNumbers(t *testing.T) {
	body := []byte(`{"model":"backend","sequence":9007199254740993,"nested":{"value":9223372036854775807}}`)

	normalized := normalizeSuccessfulResponseModel(body, "/v1/responses", "public")

	var fields map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(normalized, &fields))
	assert.JSONEq(t, `"public"`, string(fields["model"]))
	assert.Equal(t, "9007199254740993", string(fields["sequence"]))
	assert.Contains(t, string(fields["nested"]), "9223372036854775807")
}

func TestNormalizeSuccessfulResponseModelStreamPreservesLargeNumbers(t *testing.T) {
	stream := "data: {\"model\":\"backend\",\"sequence\":9007199254740993}\n\n"
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	logCtx := &RequestLogContext{Request: request, PublicModelID: "public"}

	normalized, err := io.ReadAll(normalizeSuccessfulResponseModelStream(
		strings.NewReader(stream),
		http.StatusOK,
		logCtx,
		"backend",
	))

	require.NoError(t, err)
	assert.Contains(t, string(normalized), `"model":"public"`)
	assert.Contains(t, string(normalized), `"sequence":9007199254740993`)
}

func TestNormalizeSuccessfulResponseModelStreamPreservesNestedModelForLiteLLM(t *testing.T) {
	stream := "data: {\"model\":\"backend\",\"response\":{\"model\":\"backend\"}}\n\n"
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	request, _ = withResponseCompatRequest(request)
	logCtx := &RequestLogContext{Request: request, PublicModelID: "public"}

	result, err := io.ReadAll(normalizeSuccessfulResponseModelStream(
		strings.NewReader(stream),
		http.StatusOK,
		logCtx,
		"backend",
	))

	require.NoError(t, err)
	assert.JSONEq(t,
		`{"model":"public","response":{"model":"backend"}}`,
		strings.TrimSpace(strings.TrimPrefix(string(result), "data:")),
	)
}

func TestNormalizeSuccessfulResponseModelStreamRewritesNestedResponseModel(t *testing.T) {
	// Without the response-compat marker the nested response.model is aliased
	// too, and is added when absent — parity with the old deep-decode path.
	stream := "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"backend\"}}\n\n" +
		"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_2\"}}\n\n"
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	logCtx := &RequestLogContext{Request: request, PublicModelID: "public"}

	result, err := io.ReadAll(normalizeSuccessfulResponseModelStream(
		strings.NewReader(stream),
		http.StatusOK,
		logCtx,
		"backend",
	))

	require.NoError(t, err)
	lines := strings.Split(string(result), "\n")
	assert.JSONEq(t,
		`{"type":"response.completed","response":{"id":"resp_1","model":"public"}}`,
		strings.TrimSpace(strings.TrimPrefix(lines[0], "data:")),
	)
	assert.JSONEq(t,
		`{"type":"response.created","response":{"id":"resp_2","model":"public"}}`,
		strings.TrimSpace(strings.TrimPrefix(lines[2], "data:")),
	)
}

func TestNormalizeSuccessfulResponseModelStreamKeepsOpaqueFieldsVerbatim(t *testing.T) {
	// The shallow rewrite must not disturb sibling fields — big ints, floats,
	// unicode escapes and nested structures all survive byte-for-byte.
	stream := `data: {"model":"backend","object":"chat.completion.chunk",` +
		`"created":1730000000123456789,"score":0.30000000000000004,` +
		`"choices":[{"delta":{"content":"café 🚀"}}]}` + "\n\n"
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	logCtx := &RequestLogContext{Request: request, PublicModelID: "public"}

	result, err := io.ReadAll(normalizeSuccessfulResponseModelStream(
		strings.NewReader(stream), http.StatusOK, logCtx, "backend",
	))

	require.NoError(t, err)
	out := strings.TrimSpace(strings.TrimPrefix(string(result), "data:"))
	assert.Contains(t, out, `"model":"public"`)
	assert.Contains(t, out, `"created":1730000000123456789`)
	assert.Contains(t, out, `"score":0.30000000000000004`)
	var payload struct {
		Choices []struct {
			Delta struct {
				Content string `json:"content"`
			} `json:"delta"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &payload))
	require.Len(t, payload.Choices, 1)
	assert.Equal(t, "café 🚀", payload.Choices[0].Delta.Content)
}

func TestNormalizeSuccessfulResponseModelStreamRewritesImageSizedLines(t *testing.T) {
	imageURL := "data:image/png;base64," + strings.Repeat("x", 2*1024*1024)
	stream := "data: {\"model\":\"canonical\",\"choices\":[{\"delta\":{\"images\":[{\"image_url\":{\"url\":" +
		strconv.Quote(imageURL) + "}}]}}]}\n\n"
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	logCtx := &RequestLogContext{Request: request, PublicModelID: "google/gemini-3-pro-image-preview"}

	result, err := io.ReadAll(normalizeSuccessfulResponseModelStream(
		strings.NewReader(stream),
		http.StatusOK,
		logCtx,
		"canonical",
	))

	require.NoError(t, err)
	line := strings.TrimSpace(strings.TrimPrefix(string(result), "data:"))
	var payload struct {
		Model   string `json:"model"`
		Choices []struct {
			Delta struct {
				Images []struct {
					ImageURL struct {
						URL string `json:"url"`
					} `json:"image_url"`
				} `json:"images"`
			} `json:"delta"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal([]byte(line), &payload))
	assert.Equal(t, "google/gemini-3-pro-image-preview", payload.Model)
	require.Len(t, payload.Choices, 1)
	require.Len(t, payload.Choices[0].Delta.Images, 1)
	assert.Equal(t, imageURL, payload.Choices[0].Delta.Images[0].ImageURL.URL)
}

func TestResponseModelStreamReaderBoundsOversizedLines(t *testing.T) {
	stream := "data: {\"model\":\"backend\",\"payload\":\"" + strings.Repeat("x", 2048) + "\"}\n\n"
	reader := &responseModelStreamReader{
		source:       bufio.NewReader(strings.NewReader(stream)),
		publicModel:  "public",
		maxLineBytes: 1024,
	}

	result, err := io.ReadAll(reader)

	require.NoError(t, err)
	assert.Equal(t, stream, string(result))
}

func TestNormalizeSuccessfulResponseModel_RewritesExistingImageModelOnly(t *testing.T) {
	for _, route := range []string{"/v1/images/generations", "/v1/images/edits"} {
		t.Run(route+" canonical backend model is aliased", func(t *testing.T) {
			withModel := []byte(`{"created":1,"data":[],"model":"canonical"}`)
			assert.JSONEq(t,
				`{"created":1,"data":[],"model":"google/gemini-3-pro-image-preview"}`,
				string(normalizeSuccessfulResponseModel(withModel, route, "google/gemini-3-pro-image-preview")),
			)
		})

		t.Run(route+" third-party echoed model is aliased", func(t *testing.T) {
			// An OpenAI-compatible image backend that passes through raw and
			// echoes its own "model" is presented under the client alias,
			// exactly like every non-image route.
			thirdParty := []byte(`{"created":1,"data":[{"b64_json":"aGk="}],"model":"vendor/their-image-model"}`)
			out := normalizeSuccessfulResponseModel(thirdParty, route, "alias/img")
			var payload struct {
				Model string `json:"model"`
				Data  []struct {
					B64JSON string `json:"b64_json"`
				} `json:"data"`
			}
			require.NoError(t, json.Unmarshal(out, &payload))
			assert.Equal(t, "alias/img", payload.Model)
			require.Len(t, payload.Data, 1)
			assert.Equal(t, "aGk=", payload.Data[0].B64JSON)
		})

		t.Run(route+" schema-less passthrough is untouched (no re-marshal)", func(t *testing.T) {
			withoutModel := []byte(`{"created":1,"data":[{"b64_json":"aGk="}]}`)
			out := normalizeSuccessfulResponseModel(withoutModel, route, "openai/gpt-image-1")
			assert.Equal(t, withoutModel, out)
			// The no-"model" fast path returns the caller's slice verbatim,
			// never routing it through unmarshal/re-marshal.
			assert.Same(t, &withoutModel[0], &out[0])
		})
	}
}

func TestNormalizeSuccessfulResponseModelStreamPreservesErrorEventsAndFraming(t *testing.T) {
	stream := "data: {\"model\":\"backend\",\"sequence\":1}\r\n\r\n" +
		"data: {\"error\":{\"message\":\"failed\"},\"model\":\"backend\"}\r\n\r\n" +
		"data: {\"type\":\"response.failed\",\"response\":{\"model\":\"backend\"}}\r\n\r\n" +
		"data: {\"type\":\"response.error\",\"model\":\"backend\"}\r\n\r\n" +
		"data: [DONE]\r\n\r\n"
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	logCtx := &RequestLogContext{Request: request, PublicModelID: "public"}

	result, err := io.ReadAll(normalizeSuccessfulResponseModelStream(
		strings.NewReader(stream),
		http.StatusOK,
		logCtx,
		"backend",
	))

	require.NoError(t, err)
	lines := strings.Split(string(result), "\r\n")
	assert.Contains(t, lines[0], `"model":"public"`)
	assert.Equal(t, `data: {"error":{"message":"failed"},"model":"backend"}`, lines[2])
	assert.Equal(t, `data: {"type":"response.failed","response":{"model":"backend"}}`, lines[4])
	assert.Equal(t, `data: {"type":"response.error","model":"backend"}`, lines[6])
	assert.Equal(t, "data: [DONE]", lines[8])
}

func echoStream(t *testing.T, stream string, echo *responses.ResponsesMetadata) []string {
	t.Helper()
	request := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	logCtx := &RequestLogContext{Request: request, responsesStreamEcho: echo}
	result, err := io.ReadAll(normalizeSuccessfulResponseModelStream(strings.NewReader(stream), http.StatusOK, logCtx, ""))
	require.NoError(t, err)
	return strings.Split(string(result), "\n")
}

func TestNormalizeSuccessfulResponseModelStreamEchoesRequestFields(t *testing.T) {
	echo := &responses.ResponsesMetadata{Store: true, PreviousResponseID: "resp_prev", Metadata: map[string]string{"job": "42"}}
	for _, eventType := range []string{"response.created", "response.in_progress", "response.completed", "response.incomplete"} {
		t.Run(eventType, func(t *testing.T) {
			line := `data: {"type":"` + eventType + `","response":{"id":"resp_1","store":false,"metadata":{},"previous_response_id":null}}`
			lines := echoStream(t, line+"\n\n", echo)

			var event struct {
				Response map[string]any `json:"response"`
			}
			require.NoError(t, json.Unmarshal([]byte(strings.TrimPrefix(lines[0], "data: ")), &event))
			assert.Equal(t, true, event.Response["store"])
			assert.Equal(t, map[string]any{"job": "42"}, event.Response["metadata"])
			assert.Equal(t, "resp_prev", event.Response["previous_response_id"])
			assert.Equal(t, "resp_1", event.Response["id"])
		})
	}
}

func TestNormalizeSuccessfulResponseModelStreamEchoFollowsJSONRule(t *testing.T) {
	// applyResponsesMetadata: store always, previous_response_id and metadata only when the request set them.
	line := `data: {"type":"response.completed","response":{"store":true,"metadata":{"provider":"x"},"previous_response_id":"resp_up"}}`
	lines := echoStream(t, line+"\n\n", &responses.ResponsesMetadata{})

	var event struct {
		Response map[string]any `json:"response"`
	}
	require.NoError(t, json.Unmarshal([]byte(strings.TrimPrefix(lines[0], "data: ")), &event))
	assert.Equal(t, false, event.Response["store"])
	assert.Equal(t, map[string]any{"provider": "x"}, event.Response["metadata"])
	assert.Equal(t, "resp_up", event.Response["previous_response_id"])
}

func TestNormalizeSuccessfulResponseModelStreamEchoLeavesOtherEventsAlone(t *testing.T) {
	echo := &responses.ResponsesMetadata{Store: true, Metadata: map[string]string{"job": "42"}}
	stream := "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hi\"}\n\n" +
		"data: {\"type\":\"response.failed\",\"response\":{\"store\":false,\"metadata\":{}}}\n\n" +
		"data: {\"type\":\"error\",\"error\":{\"message\":\"boom\"}}\n\n" +
		"data: [DONE]\n\n"
	lines := echoStream(t, stream, echo)

	assert.Equal(t, `data: {"type":"response.output_text.delta","delta":"Hi"}`, lines[0])
	assert.Equal(t, `data: {"type":"response.failed","response":{"store":false,"metadata":{}}}`, lines[2])
	assert.Equal(t, `data: {"type":"error","error":{"message":"boom"}}`, lines[4])
	assert.Equal(t, "data: [DONE]", lines[6])
}

func TestNormalizeSuccessfulResponseModelStreamWithoutEchoKeepsBytes(t *testing.T) {
	line := `data: {"type":"response.completed","response":{"store":false,"metadata":{}}}`
	assert.Equal(t, line, echoStream(t, line+"\n\n", nil)[0])
}

func TestNormalizeSuccessfulResponseModelStreamEchoAlreadyPresentKeepsBytes(t *testing.T) {
	line := `data: {"type":"response.completed","response":{"store":true,"metadata":{"job":"42"}}}`
	lines := echoStream(t, line+"\n\n", &responses.ResponsesMetadata{Store: true, Metadata: map[string]string{"job": "42"}})
	assert.Equal(t, line, lines[0])
}

func TestFinalizeStreamingLogKeepsExplicitZeroProviderUsage(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	logCtx := &RequestLogContext{
		Request:                request,
		promptTokensEstimateFn: func() int { return 123 },
	}
	lastChunk := []byte(`data: {"choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0}}`)

	prx.finalizeStreamingLog(logCtx, 456, lastChunk, "openai", http.StatusOK, false)

	require.NotNil(t, logCtx.TokenUsage)
	assert.Zero(t, logCtx.TokenUsage.PromptTokens)
	assert.Zero(t, logCtx.TokenUsage.CompletionTokens)
	assert.Equal(t, "provider", logCtx.UsageSource)
}
