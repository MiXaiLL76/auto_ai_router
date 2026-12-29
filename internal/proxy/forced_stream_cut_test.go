package proxy

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// A loosely typed client sends best_of / use_beam_search as a string, which
// the provider coerces: the request must stay non-streamed all the same.
func TestForcedStreamBlocker_StringValues(t *testing.T) {
	cases := map[string]struct {
		body string
		want string
	}{
		"best_of as a string":        {`{"prompt":"x","best_of":"3"}`, "best_of"},
		"best_of string with spaces": {`{"prompt":"x","best_of":" 2 "}`, "best_of"},
		"best_of string 1":           {`{"prompt":"x","best_of":"1"}`, ""},
		"best_of not a number":       {`{"prompt":"x","best_of":"many"}`, ""},
		"best_of empty string":       {`{"prompt":"x","best_of":""}`, ""},
		"best_of an object":          {`{"prompt":"x","best_of":{"n":3}}`, ""},
		"beam search as a string":    {`{"messages":[],"use_beam_search":"true"}`, "use_beam_search"},
		"beam search string off":     {`{"messages":[],"use_beam_search":"false"}`, ""},
		"beam search null":           {`{"messages":[],"use_beam_search":null}`, ""},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, tc.want, forcedStreamBlocker(reqbody.New([]byte(tc.body))))
		})
	}
}

// A provider converter (Vertex / Gemini, Anthropic, Bedrock) writes the
// stream's [DONE] itself, also when the provider's stream was cut: on a
// converted stream only a finish_reason proves the answer whole.
func TestReassembleForcedStream_SynthesizedDoneProvesNothing(t *testing.T) {
	text := `{"id":"c1","object":"chat.completion.chunk","created":1,"model":"gemini","choices":[{"index":0,"delta":{"role":"assistant","content":"The answer is"},"finish_reason":null}]}`
	finish := `{"id":"c1","object":"chat.completion.chunk","created":1,"model":"gemini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`
	cut := forcedSSE(text) + "data: [DONE]\n\n"

	_, err := reassembleForcedStream([]byte(cut), false, true)
	require.ErrorIs(t, err, errForcedStreamTruncated)

	// The same bytes from an OpenAI-wire provider carry the provider's own
	// [DONE]: a complete answer.
	_, err = reassembleForcedStream([]byte(cut), false, false)
	require.NoError(t, err)

	body, err := reassembleForcedStream([]byte(forcedSSE(text, finish)+"data: [DONE]\n\n"), false, true)
	require.NoError(t, err)
	assert.Contains(t, string(body), `"finish_reason":"stop"`)

	// The legacy completions shape follows the same rule.
	_, err = reassembleForcedStream([]byte(forcedSSE(`{"id":"cmpl-1","choices":[{"index":0,"text":"Hel"}]}`)+"data: [DONE]\n\n"), true, true)
	require.ErrorIs(t, err, errForcedStreamTruncated)
}

// simulatedTransformer tells which streams a converter rewrites.
func TestSimulatedTransformer_ReportsConvertedStreams(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cases := map[string]struct {
		typ       config.ProviderType
		prepared  orchestratedRequest
		converted bool
	}{
		"openai":                {config.ProviderTypeOpenAI, orchestratedRequest{}, false},
		"vllm":                  {config.ProviderTypeVLLM, orchestratedRequest{}, false},
		"vertex":                {config.ProviderTypeVertexAI, orchestratedRequest{}, true},
		"gemini":                {config.ProviderTypeGemini, orchestratedRequest{}, true},
		"bedrock":               {config.ProviderTypeBedrock, orchestratedRequest{}, true},
		"anthropic":             {config.ProviderTypeAnthropic, orchestratedRequest{}, true},
		"openai responses_only": {config.ProviderTypeOpenAI, orchestratedRequest{convertedToResponses: true}, true},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			cred := &config.CredentialConfig{Name: "c", Type: tc.typ}
			conv := converter.New(cred.EffectiveProviderType(), converter.RequestMode{ModelID: "m", DisplayModelID: "m", IsStreaming: true})
			_, converted := prx.simulatedTransformer(&tc.prepared, cred, conv, "m")
			assert.Equal(t, tc.converted, converted)
		})
	}
}

func TestDrainStream(t *testing.T) {
	var got strings.Builder
	overflow, err := drainStream(strings.NewReader("abcdef"), 0, func(chunk []byte) bool {
		got.Write(chunk)
		return true
	})
	require.NoError(t, err)
	assert.False(t, overflow)
	assert.Equal(t, "abcdef", got.String())

	// Over the limit: the chunk that crossed it is not handed over.
	calls := 0
	overflow, err = drainStream(strings.NewReader("abcdef"), 3, func([]byte) bool { calls++; return true })
	require.NoError(t, err)
	assert.True(t, overflow)
	assert.Zero(t, calls)

	// onChunk stops the read.
	calls = 0
	overflow, err = drainStream(io.MultiReader(strings.NewReader("a"), strings.NewReader("b")), 0, func([]byte) bool { calls++; return false })
	require.NoError(t, err)
	assert.False(t, overflow)
	assert.Equal(t, 1, calls)

	// A read error is returned as it is, a clean EOF is not an error.
	boom := errors.New("boom")
	_, err = drainStream(&errReader{data: []byte("x"), err: boom}, 0, nil)
	require.ErrorIs(t, err, boom)

	// The loop gate's drain reports the overflow as the body-size error.
	agg := newChatStreamAggregator()
	require.ErrorIs(t, drainLoopGateAttempt(agg, strings.NewReader("abcdef"), 3), ErrResponseBodyTooLarge)
	require.NoError(t, drainLoopGateAttempt(agg, strings.NewReader("abcdef"), 0))
}

// The stream-incompatible options keep a request non-streamed on every branch
// of applyForceStream, the Responses ones included.
func TestApplyForceStream_BlockerCoversResponsesBranches(t *testing.T) {
	prx := NewTestProxyBuilder().WithForceStreamForTTFT(true).Build()
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	body := []byte(`{"model":"m","input":"hi","use_beam_search":true}`)

	native := prx.applyForceStream(credentialPreparedRequest{body: reqbody.New(body), proxyBody: reqbody.New(body), path: "/v1/responses", nativeResponses: true},
		false, &config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, BaseURL: "http://upstream"}, req, false)
	assert.False(t, native.forcedNativeNonStream)
	assert.Equal(t, string(body), string(native.body.Bytes()))

	passthrough := prx.applyForceStream(credentialPreparedRequest{body: reqbody.New(body), proxyBody: reqbody.New(body), path: "/v1/responses", passthroughResponses: true},
		false, &config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, BaseURL: "http://upstream"}, req, false)
	assert.False(t, passthrough.forcedPassthroughNonStream)
	assert.Equal(t, string(body), string(passthrough.body.Bytes()))
}

// A native Responses stream (Anthropic / Vertex / Bedrock) that ended cleanly
// before its terminal event is a failed attempt, retried on the next
// credential: the converter's Response is marked StreamCut, and the client
// must not get the half-written answer as a 200 "completed".
func TestHandleSimulatedNativeNonStream_CutStreamRetriesOnNextCredential(t *testing.T) {
	var secondaryHits atomic.Int32
	secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		secondaryHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"error":{"message":"rate limited","type":"rate_limit_error"}}`)
	}))
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "primary", Type: config.ProviderTypeAnthropic, BaseURL: "http://primary.invalid", APIKey: "primary-key", RPM: 100, TPM: 100000},
		config.CredentialConfig{Name: "secondary", Type: config.ProviderTypeAnthropic, BaseURL: secondary.URL, APIKey: "secondary-key", Priority: 1, RPM: 100, TPM: 100000},
	).WithMaxProviderRetries(2).Build()

	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{}`))
	req.Header.Set("Authorization", "Bearer master-key")

	// A clean EOF: no transport error for the read to notice.
	resp := &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader("partial content")),
	}
	logCtx := &RequestLogContext{StartTime: time.Now(), RequestID: "test-native-cut", Request: req}
	cred := &config.CredentialConfig{Name: "primary", Type: config.ProviderTypeAnthropic, BaseURL: "http://primary.invalid"}
	nativeBody := []byte(`{"model":"claude-haiku-4.5","input":"hi"}`)
	prepared := &orchestratedRequest{
		streaming: false, nativeResponses: true, forcedNativeNonStream: true,
		body: reqbody.New(nativeBody), responsesMetadata: &responses.ResponsesMetadata{},
		baseBody: reqbody.New(nativeBody), baseProxyBody: reqbody.New(nativeBody), baseRealModelID: "claude-haiku-4.5", basePath: "/v1/responses",
		isResponsesAPI: true,
	}
	provResponses := &errorPropagatingProviderResponses{final: &responses.Response{
		ID: "resp_1", Object: "response", Model: "claude-haiku-4.5", Status: "completed", StreamCut: true,
	}}

	result := prx.attemptSimulatedNativeNonStream(resp, prepared, cred, provResponses, "claude-haiku-4.5",
		&RequestLogContext{StartTime: time.Now(), RequestID: "test-native-cut-attempt", Request: req})
	require.ErrorIs(t, result.streamErr, errForcedStreamTruncated)
	assert.True(t, result.transportFailure, "a cut stream is retried like a transport break")

	resp.Body = io.NopCloser(strings.NewReader("partial content"))
	w := httptest.NewRecorder()
	prx.handleSimulatedNonStream(w, req, resp, prepared, cred, provResponses, "claude-haiku-4.5", "claude-haiku-4.5",
		logCtx, nil, "http://upstream", prepared.body,
		false, false, false, time.Now(), map[string]bool{"primary": true}, map[string]bool{"primary": true}, 0)

	require.Equal(t, http.StatusTooManyRequests, w.Code, w.Body.String())
	assert.Equal(t, int32(1), secondaryHits.Load(), "a cut stream on the first credential must retry on the next one")
}

// The option keys are looked for once per client request, in its base body:
// an attempt of a request whose base body holds neither key skips the scan.
func TestForcedStreamBlockerForAttempt(t *testing.T) {
	clean := []byte(`{"model":"m","messages":[]}`)
	withBeam := []byte(`{"model":"m","messages":[],"use_beam_search":true}`)
	newRequest := func() *http.Request {
		return httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{}`))
	}

	// No scan on the request (a caller outside orchestrateRequest): the body
	// is checked as it is.
	assert.Equal(t, "use_beam_search", forcedStreamBlockerForAttempt(newRequest().Context(), reqbody.New(withBeam), nil))
	assert.Equal(t, "", forcedStreamBlockerForAttempt(newRequest().Context(), reqbody.New(clean), nil))

	upper := reqbody.Parse([]byte(`{"prompt":"x","BEST_OF":3}`))
	assert.Equal(t, "best_of", forcedStreamBlockerForAttempt(withForcedStreamBase(newRequest(), upper).Context(), upper, nil), "names match in any case")

	// The base body holds a key: every attempt's body is checked.
	keyed := withForcedStreamBase(newRequest(), reqbody.New(withBeam)).Context()
	assert.Equal(t, "use_beam_search", forcedStreamBlockerForAttempt(keyed, reqbody.New(withBeam), nil))
	assert.Equal(t, "", forcedStreamBlockerForAttempt(keyed, reqbody.New(clean), nil), "an attempt whose body lost the option is not blocked")

	// The base body holds neither key: the attempt's body is not scanned (the
	// keyed body stands for the scan that is skipped) ...
	scanned := withForcedStreamBase(newRequest(), reqbody.New(clean)).Context()
	assert.Equal(t, "", forcedStreamBlockerForAttempt(scanned, reqbody.New(clean), nil))
	assert.Equal(t, "", forcedStreamBlockerForAttempt(scanned, reqbody.New(withBeam), nil))
	assert.Equal(t, "", forcedStreamBlockerForAttempt(scanned, reqbody.New(withBeam), map[string]any{"temperature": 0.2}))
	// ... unless the credential's default params put an option there.
	assert.Equal(t, "use_beam_search", forcedStreamBlockerForAttempt(scanned, reqbody.New(withBeam), map[string]any{"use_beam_search": true}))
	assert.Equal(t, "best_of", forcedStreamBlockerForAttempt(scanned, reqbody.New([]byte(`{"prompt":"x","best_of":3}`)), map[string]any{"best_of": 3}))
}
