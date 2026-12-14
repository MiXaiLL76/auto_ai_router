package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/models"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
)

// responsesEchoUpstream is a provider (or a downstream router) streaming a
// Responses reply that echoes the request it received, as OpenAI does: store
// defaults to true, metadata to {}. lowerRouter makes it answer like an AIR
// router whose request had store and metadata taken off: store false.
type responsesEchoUpstream struct {
	mu          sync.Mutex
	lastBody    map[string]any
	lowerRouter bool
}

func (u *responsesEchoUpstream) handler(t *testing.T) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		var body map[string]any
		require.NoError(t, json.Unmarshal(raw, &body))
		u.mu.Lock()
		u.lastBody = body
		u.mu.Unlock()

		store := true
		if v, ok := body["store"].(bool); ok {
			store = v
		}
		if u.lowerRouter {
			store = false
		}
		metadata := body["metadata"]
		if metadata == nil {
			metadata = map[string]any{}
		}
		response := func(status string) map[string]any {
			return map[string]any{
				"id": "resp_up", "object": "response", "model": "gpt-4.1", "status": status,
				"store": store, "metadata": metadata, "previous_response_id": body["previous_response_id"],
				"output": []any{}, "usage": map[string]any{"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
			}
		}
		if stream, _ := body["stream"].(bool); !stream {
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(response("completed"))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Content-Digest", "sha-256=:provider:")
		w.WriteHeader(http.StatusOK)
		for _, event := range []map[string]any{
			{"type": "response.created", "response": response("in_progress")},
			{"type": "response.output_text.delta", "delta": "hi"},
			{"type": "response.completed", "response": response("completed")},
		} {
			payload, _ := json.Marshal(event)
			_, _ = io.WriteString(w, "event: "+event["type"].(string)+"\ndata: "+string(payload)+"\n\n")
		}
	})
}

func (u *responsesEchoUpstream) received() map[string]any {
	u.mu.Lock()
	defer u.mu.Unlock()
	return u.lastBody
}

// streamedResponseObjects returns each response object of a Responses SSE body, keyed by event type.
func streamedResponseObjects(t *testing.T, body string) map[string]map[string]any {
	t.Helper()
	out := map[string]map[string]any{}
	for _, line := range strings.Split(body, "\n") {
		payload, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		var event struct {
			Type     string         `json:"type"`
			Response map[string]any `json:"response"`
		}
		if json.Unmarshal([]byte(payload), &event) == nil && event.Response != nil {
			out[event.Type] = event.Response
		}
	}
	return out
}

func postResponses(t *testing.T, prx *Proxy, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	return w
}

const echoStreamRequest = `{"model":"gpt-4.1","input":"hi","stream":true,"store":true,"metadata":{"job":"42"}}`

func assertStreamEcho(t *testing.T, w *httptest.ResponseRecorder) {
	t.Helper()
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	objects := streamedResponseObjects(t, w.Body.String())
	for _, eventType := range []string{"response.created", "response.completed"} {
		require.Contains(t, objects, eventType)
		assert.Equal(t, true, objects[eventType]["store"], eventType)
		assert.Equal(t, map[string]any{"job": "42"}, objects[eventType]["metadata"], eventType)
	}
}

func TestResponsesStreamEcho_DirectPassthrough(t *testing.T) {
	upstream := &responsesEchoUpstream{}
	server := newIPv4Server(t, upstream.handler(t))
	defer server.Close()
	prx := NewTestProxyBuilder().WithSingleCredential("openai", "openai", server.URL, "key").Build()

	w := postResponses(t, prx, echoStreamRequest)

	assertStreamEcho(t, w)
	assert.NotContains(t, upstream.received(), "metadata", "the router keeps metadata itself")
	assert.Empty(t, w.Header().Get("Content-Digest"), "the provider's digest no longer covers the body")
}

func TestResponsesStreamEcho_PreservesSpendLogResponseIDAndTTFT(t *testing.T) {
	upstream := &responsesEchoUpstream{}
	server := newIPv4Server(t, upstream.handler(t))
	defer server.Close()
	prx := NewTestProxyBuilder().WithSingleCredential("openai", "openai", server.URL, "key").Build()
	spendLog := &stubLiteLLMManager{}
	prx.LiteLLMDB = spendLog
	setTestModelPrice(prx, "gpt-4.1", &models.ModelPrice{InputCostPerToken: 0.000001, OutputCostPerToken: 0.000002})

	// The echoed opening event exceeds both the response ID and TTFT scan limits.
	note := strings.Repeat("x", clientResponseIDScanLimit+1024)
	w := postResponses(t, prx, `{"model":"gpt-4.1","input":"hi","stream":true,"metadata":{"note":"`+note+`"}}`)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	created := streamedResponseObjects(t, w.Body.String())["response.created"]
	require.NotNil(t, created)
	assert.Equal(t, map[string]any{"note": note}, created["metadata"])
	require.Len(t, spendLog.loggedEntries, 1)
	assert.Equal(t, "resp_up", spendLog.loggedEntries[0].RequestID)
	assert.NotNil(t, spendLog.loggedEntries[0].CompletionStartTime)
}

func TestResponsesStreamEcho_Transit(t *testing.T) {
	upstream := &responsesEchoUpstream{lowerRouter: true}
	server := newIPv4Server(t, upstream.handler(t))
	defer server.Close()
	prx := NewTestProxyBuilder().WithCredentials(testProxyCredential("air-down", server.URL, false)).Build()

	w := postResponses(t, prx, echoStreamRequest)

	assertStreamEcho(t, w)
	assert.Empty(t, w.Header().Get("Content-Digest"))
}

func TestResponsesStreamEcho_FallbackRouter(t *testing.T) {
	primary := statusServer(t, http.StatusInternalServerError)
	upstream := &responsesEchoUpstream{lowerRouter: true}
	fallback := newIPv4Server(t, upstream.handler(t))
	defer fallback.Close()
	prx := NewTestProxyBuilder().WithPrimaryAndFallback(primary.URL, fallback.URL).WithMaxProviderRetries(1).Build()

	w := postResponses(t, prx, echoStreamRequest)

	assertStreamEcho(t, w)
	require.NotNil(t, upstream.received(), "the fallback router served the request")
}

func TestResponsesStreamEcho_PreviousResponseID(t *testing.T) {
	upstream := &responsesEchoUpstream{}
	server := newIPv4Server(t, upstream.handler(t))
	defer server.Close()
	prx := NewTestProxyBuilder().WithSingleCredential("openai", "openai", server.URL, "key").Build()
	prx.responseStore = &fakeResponseStore{entry: &responsestore.StoredEntry{
		ResponseID:     "resp_prev",
		CredentialName: "openai",
		ResponseJSON:   &responses.Response{ID: "resp_prev", Model: "gpt-4.1"},
	}}

	w := postResponses(t, prx, `{"model":"gpt-4.1","input":"next","stream":true,"store":true,"previous_response_id":"resp_prev"}`)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.NotContains(t, upstream.received(), "previous_response_id", "the router inlined the history itself")
	completed := streamedResponseObjects(t, w.Body.String())["response.completed"]
	require.NotNil(t, completed)
	assert.Equal(t, "resp_prev", completed["previous_response_id"])
	assert.Equal(t, true, completed["store"])
}

func TestResponsesStreamEcho_NonStreamKeepsJSONPath(t *testing.T) {
	upstream := &responsesEchoUpstream{}
	server := newIPv4Server(t, upstream.handler(t))
	defer server.Close()
	prx := NewTestProxyBuilder().WithSingleCredential("openai", "openai", server.URL, "key").Build()

	w := postResponses(t, prx, `{"model":"gpt-4.1","input":"hi","store":true,"metadata":{"job":"42"}}`)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	var body map[string]any
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &body))
	assert.Equal(t, true, body["store"])
	assert.Equal(t, map[string]any{"job": "42"}, body["metadata"])
}

// A JSON request the router forces to stream upstream is folded back into JSON
// and enriched there: the internal stream carries no echo, so it stays within
// the response size limit it fitted before.
func TestResponsesStreamEcho_ForcedStreamStaysJSON(t *testing.T) {
	prx := vertexEchoUpstream(t)
	prx.forceStreamForTTFT = true
	// The converted internal stream is about 8 KB with this metadata, and about
	// 16 KB if every response object in it echoed the metadata too.
	prx.maxResponseBodySize = 9000
	metadata := `{"note":"` + strings.Repeat("x", 4000) + `"}`

	w := postResponses(t, prx, `{"model":"gemini-4-argon","input":"hi","store":true,"metadata":`+metadata+`}`)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	var body map[string]any
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &body), w.Body.String())
	assert.Equal(t, true, body["store"])
	assert.Equal(t, map[string]any{"note": strings.Repeat("x", 4000)}, body["metadata"])
}

// response_compatibility: litellm filters routing keys out of metadata; the
// echoed stream goes through the same filter as the JSON reply.
func TestResponsesStreamEcho_LiteLLMFiltersRoutingMetadata(t *testing.T) {
	upstream := &responsesEchoUpstream{}
	server := newIPv4Server(t, upstream.handler(t))
	defer server.Close()
	prx := NewTestProxyBuilder().WithSingleCredential("openai", "openai", server.URL, "key").Build()
	prx.responseCompat = compatlitellm.New()

	stream := postResponses(t, prx, `{"model":"gpt-4.1","input":"hi","stream":true,"store":true,"metadata":{"job":"42","provider":"x"}}`)
	plain := postResponses(t, prx, `{"model":"gpt-4.1","input":"hi","store":true,"metadata":{"job":"42","provider":"x"}}`)

	require.Equal(t, http.StatusOK, stream.Code, stream.Body.String())
	require.Equal(t, http.StatusOK, plain.Code, plain.Body.String())
	var body map[string]any
	require.NoError(t, json.Unmarshal(plain.Body.Bytes(), &body))
	completed := streamedResponseObjects(t, stream.Body.String())["response.completed"]
	require.NotNil(t, completed)
	assert.Equal(t, map[string]any{"job": "42"}, completed["metadata"])
	assert.Equal(t, body["metadata"], completed["metadata"], "stream and JSON give the client the same metadata")
	assert.Equal(t, true, completed["store"])
}

// vertexEchoUpstream answers like Vertex AI: one Gemini candidate, streamed
// when the router asked streamGenerateContent.
func vertexEchoUpstream(t *testing.T) *Proxy {
	const answer = `{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},"finishReason":"STOP"}],` +
		`"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2,"totalTokenCount":5},"modelVersion":"gemini-4-argon"}`
	upstream := newLongDecodeUpstream(t, func(_ int, _ map[string]any, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(sseFrames(answer)))
	})
	prx, _ := upstream.proxy()
	return prx
}

// A provider converter (Vertex) builds the Responses stream itself; the client
// gets its request fields there too.
func TestResponsesStreamEcho_NativeConverter(t *testing.T) {
	prx := vertexEchoUpstream(t)

	w := postResponses(t, prx, `{"model":"gemini-4-argon","input":"hi","stream":true,"store":true,"metadata":{"job":"42"}}`)

	assertStreamEcho(t, w)
}
