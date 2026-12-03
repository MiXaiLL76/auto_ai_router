package proxy

import (
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	pricingmodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The three tests below are the end-to-end proof that the 429's kind lands on
// the attempt that carried it -- the row the spend log keeps per attempt --
// on the three paths where the attempt and the 429 can drift apart:
//
//   - a provider that hides a rate limit in the body of a 200 (a stream that
//     opens with an error event): the attempt's status stays the 200 the
//     provider answered, and the kind is on that attempt;
//   - a resend (the loop gate's restart): the resend is an upstream call of
//     its own, so its 429 is on its own row, not on the row of the attempt it
//     continues;
//   - a fan-out (the Vertex embeddings fan-out): the calls share one attempt,
//     and the kind is on that shared row.

// midStreamDailyQuotaEvent is a stream that opens with a terminal error event
// hiding a daily quota behind an HTTP 200: the provider answered 200 and said
// "Too many tokens per day" in the event.
const midStreamDailyQuotaEvent = "data: {\"response\":{\"id\":\"resp_1\",\"status\":\"failed\",\"error\":{\"code\":429,\"message\":\"Too many tokens per day\"},\"output\":[]},\"sequence_number\":0,\"type\":\"response.failed\"}\n\n"

func TestThrottleKindLandsOnTheAttemptThatAnswered200MidStream(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := sseServer(t, &primaryHits, midStreamDailyQuotaEvent)
	defer primary.Close()
	secondary := sseServer(t, &secondaryHits, streamOKChunks)
	defer secondary.Close()

	prx := twoCredentialProxy(primary.URL, secondary.URL)
	events := &stubKafkaManager{enabled: true}
	prx.kafkaLog = events
	setTestModelPrice(prx, "gpt-4", &pricingmodels.ModelPrice{})

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", streamChatRequestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	require.Len(t, events.events, 1)
	attempts := events.events[0].Attempts
	require.Len(t, attempts, 2, "the 429 sent the request to the next credential")
	assert.Equal(t, "primary", attempts[0].Credential)
	assert.Equal(t, http.StatusOK, attempts[0].HTTPStatus,
		"the provider answered 200: the kind does not rewrite the wire status")
	assert.Equal(t, string(upstreamerror.ThrottleKindDailyQuota), attempts[0].ThrottleKind,
		"the kind the router read out of the event belongs to the attempt that carried it")
	assert.Equal(t, "secondary", attempts[1].Credential)
	assert.Equal(t, http.StatusOK, attempts[1].HTTPStatus)
	assert.Empty(t, attempts[1].ThrottleKind, "the serving attempt carried no 429")
}

// A resend is an upstream call of its own: the loop gate's restart continues
// the generation of the attempt it follows, but it is a separate request to
// the provider, so a 429 it carries is on its own row and not on the row of
// the attempt it continues.
func TestThrottleKindLandsOnTheResendsOwnAttempt(t *testing.T) {
	resetLoopGateMetrics()
	sv, url := newScriptedVLLM(t, func(n int, w http.ResponseWriter, r *http.Request) bool {
		if n == 0 {
			return writeLoopGateEndless(w, r, "c1")
		}
		// The restart is answered with a 429 the router can classify.
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"code":429,"message":"Too many tokens per day"}}`))
		return false
	})
	prx := newLoopGateProxyWithGate(t, url, enforceGate(0, 3))
	events := &stubKafkaManager{enabled: true}
	prx.kafkaLog = events
	setTestModelPrice(prx, "qwen", &pricingmodels.ModelPrice{})

	w := postChat(t, prx, loopGateStreamRequest)

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	bodies, _ := sv.snapshot()
	require.Len(t, bodies, 2, "the attempt and its restart")
	require.Len(t, events.events, 1)
	attempts := events.events[0].Attempts
	require.Len(t, attempts, 2, "the restart is an attempt of its own")
	assert.Equal(t, http.StatusOK, attempts[0].HTTPStatus, "the attempt the restart continues")
	assert.Empty(t, attempts[0].ThrottleKind, "it carried no 429 of its own")
	assert.Equal(t, http.StatusTooManyRequests, attempts[1].HTTPStatus, "the restart's own answer")
	assert.Equal(t, string(upstreamerror.ThrottleKindDailyQuota), attempts[1].ThrottleKind,
		"the restart's 429 is on the restart's row, not on the row it continues")
}

// The Vertex embeddings fan-out sends one upstream call per input, and all
// of them are one attempt: the spend row is the attempt's, not the call's.
// The 429 one of the calls got therefore lands on that shared row.
func TestThrottleKindLandsOnTheSharedAttemptOfAFanOut(t *testing.T) {
	upstream, calls := embedTextUpstream(t, func(_, text string, w http.ResponseWriter) {
		if text == "c" {
			time.Sleep(50 * time.Millisecond) // let the inputs beside it finish
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"code":429,"message":"Too many tokens per day"}}`))
			return
		}
		writeTextEmbedding(w, map[string]string{"a": "1", "b": "2"}[text])
	})
	defer upstream.Close()
	prx, _ := newVertexEmbeddingProxy(t, upstream.URL, "grant-a")
	events := &stubKafkaManager{enabled: true}
	prx.kafkaLog = events

	w := postEmbeddings(prx, `{"model":"gemini-embedding-2","input":["a","b","c"]}`)

	assert.Equal(t, http.StatusTooManyRequests, w.Code, w.Body.String())
	assert.Len(t, calls(), 3, "one upstream call per input")
	require.Len(t, events.events, 1)
	attempts := events.events[0].Attempts
	require.Len(t, attempts, 1, "the fan-out's calls share one attempt")
	assert.Equal(t, "grant-a", attempts[0].Credential)
	assert.Equal(t, string(upstreamerror.ThrottleKindDailyQuota), attempts[0].ThrottleKind,
		"the kind of the call that got the 429 is on the attempt the calls share")
	// The row's own status is not asserted here: this test replaces the
	// router's client (the Vertex URL points at googleapis.com), and it is
	// the transport that records the status. The kind is put on the attempt by
	// the attempt's number, so it does not depend on that status at all.
}
