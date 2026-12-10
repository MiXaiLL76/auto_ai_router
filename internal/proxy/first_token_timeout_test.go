package proxy

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	streamRoleOnlyFrame = "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n"
	streamContentFrame  = "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}]}\n\n"
	streamKeepAlive     = ": ping\n\n"
)

// stallAfterChunksReadCloser serves the given chunks and then blocks until
// Close, modelling a provider that sent its response headers (and maybe a
// role-only frame) but never produces a token.
type stallAfterChunksReadCloser struct {
	chunks [][]byte
	done   chan struct{}
	once   sync.Once
}

func newStallAfterChunks(chunks ...string) *stallAfterChunksReadCloser {
	c := &stallAfterChunksReadCloser{done: make(chan struct{})}
	for _, chunk := range chunks {
		c.chunks = append(c.chunks, []byte(chunk))
	}
	return c
}

func (c *stallAfterChunksReadCloser) Read(p []byte) (int, error) {
	if len(c.chunks) == 0 {
		<-c.done
		return 0, errors.New("closed")
	}
	n := copy(p, c.chunks[0])
	c.chunks[0] = c.chunks[0][n:]
	if len(c.chunks[0]) == 0 {
		c.chunks = c.chunks[1:]
	}
	return n, nil
}

func (c *stallAfterChunksReadCloser) Close() error {
	c.once.Do(func() { close(c.done) })
	return nil
}

// peekFirstToken is the test-side wrapper: the caller's guarded closer is just
// the body's own Close, which is what proxy.go passes in production.
func peekFirstToken(resp *http.Response, budget time.Duration) (string, bool, bool) {
	return peekStreamFirstToken(resp, budget, func() { _ = resp.Body.Close() })
}

// TestPeekStreamFirstToken_ContentBeforeBudget: a stream that reaches content
// within the budget is forwarded unchanged, and every peeked byte is replayed.
func TestPeekStreamFirstToken_ContentBeforeBudget(t *testing.T) {
	body := &chunkedReadCloser{
		chunks: [][]byte{[]byte(streamRoleOnlyFrame), []byte(streamContentFrame)},
		err:    io.EOF,
	}
	resp := &http.Response{Body: body}

	payload, timedOut, capHit := peekFirstToken(resp, time.Second)
	require.False(t, timedOut)
	require.False(t, capHit)
	require.Empty(t, payload)

	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	assert.Equal(t, streamRoleOnlyFrame+streamContentFrame, string(got))
	require.NoError(t, resp.Body.Close())
	assert.True(t, body.closed)
}

// TestPeekStreamFirstToken_TimesOutWithoutContent: headers and a role-only
// frame are not a token. The peek must give up on the budget, close the body
// and report timedOut so the caller can retry another credential.
func TestPeekStreamFirstToken_TimesOutWithoutContent(t *testing.T) {
	body := newStallAfterChunks(streamRoleOnlyFrame)
	resp := &http.Response{Body: body}

	start := time.Now()
	payload, timedOut, _ := peekFirstToken(resp, 100*time.Millisecond)
	elapsed := time.Since(start)

	require.True(t, timedOut, "a role-only stream must not count as a first token")
	require.Empty(t, payload)
	assert.Less(t, elapsed, 2*time.Second, "the budget must end the peek, not the request timeout")
}

// TestPeekStreamFirstToken_KeepAliveFirstFrameKeepsBudget: a leading comment /
// keep-alive frame must not be mistaken for an unrecognized stream shape and
// disable the budget. The content that follows still counts as the first token.
func TestPeekStreamFirstToken_KeepAliveFirstFrameKeepsBudget(t *testing.T) {
	body := &chunkedReadCloser{
		chunks: [][]byte{[]byte(streamKeepAlive), []byte(streamContentFrame)},
		err:    io.EOF,
	}
	resp := &http.Response{Body: body}

	payload, timedOut, capHit := peekFirstToken(resp, time.Second)
	require.False(t, timedOut, "a keep-alive is not a stream shape")
	require.False(t, capHit)
	require.Empty(t, payload)

	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	assert.Equal(t, streamKeepAlive+streamContentFrame, string(got))
}

// TestPeekStreamFirstToken_KeepAliveThenStallTimesOut is the regression for the
// shape latch: before the fix the first keep-alive frame froze the shape as
// "unrecognized" and the peek committed immediately, so a real stall after it
// reached the client. The budget must stay armed.
func TestPeekStreamFirstToken_KeepAliveThenStallTimesOut(t *testing.T) {
	body := newStallAfterChunks(streamKeepAlive)
	resp := &http.Response{Body: body}

	payload, timedOut, _ := peekFirstToken(resp, 100*time.Millisecond)
	require.True(t, timedOut, "the budget must survive a leading keep-alive frame")
	require.Empty(t, payload)
}

// TestPeekStreamFirstToken_TerminalErrorStillDetected: the existing stream-start
// terminal-error check must survive the longer peek. An error frame is not a
// generated token, but it still has to be reported (not timed out).
func TestPeekStreamFirstToken_TerminalErrorStillDetected(t *testing.T) {
	body := &chunkedReadCloser{chunks: [][]byte{[]byte(streamStartRateLimitEvent)}, err: io.EOF}
	payload, timedOut, _ := peekFirstToken(&http.Response{Body: body}, time.Second)

	require.False(t, timedOut)
	assert.Contains(t, payload, "rate_limit_exceeded")
	assert.Equal(t, http.StatusTooManyRequests, statusCodeFromProviderStreamError(payload))
}

// TestPeekStreamFirstToken_NoBudgetStopsAtFirstFrame pins the opt-out: with no
// budget the function is the old first-frame peek and must not consume the
// content frame waiting for a token.
func TestPeekStreamFirstToken_NoBudgetStopsAtFirstFrame(t *testing.T) {
	body := &chunkedReadCloser{
		chunks: [][]byte{[]byte(streamRoleOnlyFrame), []byte(streamContentFrame)},
		err:    io.EOF,
	}
	resp := &http.Response{Body: body}

	payload, timedOut, capHit := peekFirstToken(resp, 0)
	require.False(t, timedOut)
	require.False(t, capHit)
	require.Empty(t, payload)
	require.Len(t, body.chunks, 1, "the content frame must still be unread after a first-frame-only peek")
	assert.Equal(t, streamContentFrame, string(body.chunks[0]))
}

// TestPeekStreamFirstToken_NonSSECommits: a body that is not an SSE stream has
// no first-token marker to wait for, so it is committed immediately instead of
// being held until the budget.
func TestPeekStreamFirstToken_NonSSECommits(t *testing.T) {
	const jsonBody = `{"id":"resp_1","status":"in_progress"}`
	body := &chunkedReadCloser{chunks: [][]byte{[]byte(jsonBody)}, err: io.EOF}
	resp := &http.Response{Body: body}

	start := time.Now()
	payload, timedOut, _ := peekFirstToken(resp, time.Second)
	elapsed := time.Since(start)

	require.False(t, timedOut)
	require.Empty(t, payload)
	assert.Less(t, elapsed, 500*time.Millisecond, "a non-SSE body must not wait out the first-token budget")
	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	assert.Equal(t, jsonBody, string(got))
}

// TestPeekStreamFirstToken_UnrecognizedShapeCommits: a stream shape the TTFT
// scanner cannot parse (Gemini/Vertex's candidates[]) must commit at the first
// data frame instead of waiting out the budget -- otherwise every healthy
// Gemini response would be retried as a stall when a server-wide budget is set.
func TestPeekStreamFirstToken_UnrecognizedShapeCommits(t *testing.T) {
	const geminiFrame = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"\"}]}}]}\n\n"
	body := newStallAfterChunks(geminiFrame)
	resp := &http.Response{Body: body}

	start := time.Now()
	payload, timedOut, _ := peekFirstToken(resp, time.Second)
	elapsed := time.Since(start)

	require.False(t, timedOut, "an unparseable stream shape must not be treated as a stall")
	require.Empty(t, payload)
	assert.Less(t, elapsed, 500*time.Millisecond, "it must commit without waiting for the budget")

	got := make([]byte, len(geminiFrame))
	_, err := io.ReadFull(resp.Body, got)
	require.NoError(t, err)
	assert.Equal(t, geminiFrame, string(got))
	require.NoError(t, resp.Body.Close())
}

// TestPeekStreamFirstToken_SplitDataPrefixStillFindsContent: a TCP read
// boundary that splits the leading "data: " prefix must not hide the first
// frame's content. The scanner sees every byte, not only the post-latch ones.
func TestPeekStreamFirstToken_SplitDataPrefixStillFindsContent(t *testing.T) {
	frame := "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
	body := &chunkedReadCloser{
		chunks: [][]byte{[]byte(frame[:3]), []byte(frame[3:])},
		err:    io.EOF,
	}
	resp := &http.Response{Body: body}

	payload, timedOut, _ := peekFirstToken(resp, time.Second)
	require.False(t, timedOut, "the split prefix must not manufacture a timeout")
	require.Empty(t, payload)

	got, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	assert.Equal(t, frame, string(got))
}

// TestPeekStreamFirstToken_BufferCapReportsCapHit: a verbose but content-free
// preamble must commit at the cap (bounded memory) and report capHit so the
// caller can log that the rest of the budget was abandoned -- never silently.
func TestPeekStreamFirstToken_BufferCapReportsCapHit(t *testing.T) {
	preamble := strings.Repeat(streamKeepAlive, streamFirstTokenBufferLimit/len(streamKeepAlive)+1)
	body := newStallAfterChunks(preamble)
	resp := &http.Response{Body: body}

	payload, timedOut, capHit := peekFirstToken(resp, 10*time.Second)
	require.False(t, timedOut)
	require.True(t, capHit, "hitting the cap must be reported, not silently committed")
	require.Empty(t, payload)
}

// TestPeekStreamFirstToken_ClosesBodyOnceOnTimeout: the timer and the caller
// share the once-guarded closer, so a budget miss closes the body exactly once.
func TestPeekStreamFirstToken_ClosesBodyOnceOnTimeout(t *testing.T) {
	body := newStallAfterChunks(streamRoleOnlyFrame)
	resp := &http.Response{Body: body}
	var closes atomic.Int32
	var once sync.Once
	closeBody := func() {
		once.Do(func() {
			closes.Add(1)
			_ = body.Close()
		})
	}

	_, timedOut, _ := peekStreamFirstToken(resp, 50*time.Millisecond, closeBody)
	require.True(t, timedOut)
	closeBody() // the caller's timeout branch closes it a second time
	assert.Equal(t, int32(1), closes.Load(), "a budget miss must not close the body twice")
}

// TestPeekStreamFirstToken_TransportTimeoutIsRetryable: a read that fails with
// a timeout before any content is an attempt failure, not a successful stream
// to forward. The timer is the primary signal, but a transport-level timeout
// must not be misread as a commit either.
func TestPeekStreamFirstToken_TransportTimeoutIsRetryable(t *testing.T) {
	body := &chunkedReadCloser{
		chunks: [][]byte{[]byte(streamRoleOnlyFrame)},
		err:    &netTimeoutError{msg: "i/o timeout"},
	}
	resp := &http.Response{Body: body}

	_, timedOut, _ := peekFirstToken(resp, 10*time.Second)
	require.True(t, timedOut, "a timeout before content must be retried, not forwarded")
}

// TestEffectiveFirstTokenTimeout_ModelOverrideWins pins the resolution order
// model -> credential -> server for the first-token budget.
func TestEffectiveFirstTokenTimeout_ModelOverrideWins(t *testing.T) {
	manager := models.New(testhelpers.NewTestLogger(), 50, []config.ModelRPMConfig{
		{Name: "deepseek-flash", Credential: "ali", FirstTokenTimeout: 5 * time.Second},
		{Name: "opted-out", Credential: "ali", FirstTokenTimeout: -time.Second},
	})
	prx := NewTestProxyBuilder().
		WithModelManager(manager).
		WithFirstTokenTimeout(8 * time.Second).
		Build()
	cred := &config.CredentialConfig{Name: "ali", FirstTokenTimeout: 6 * time.Second}

	assert.Equal(t, 5*time.Second, prx.effectiveFirstTokenTimeout(cred, "deepseek-flash"),
		"the per-model value must win over the credential's 6s")
	assert.Equal(t, 6*time.Second, prx.effectiveFirstTokenTimeout(cred, "some-other-model"),
		"a model without its own entry must inherit the credential's value")
	assert.Equal(t, -time.Second, prx.effectiveFirstTokenTimeout(cred, "opted-out"),
		"a negative per-model value is a real opt-out")
	assert.Equal(t, 8*time.Second, prx.effectiveFirstTokenTimeout(&config.CredentialConfig{Name: "other"}, "some-other-model"),
		"a credential without its own value falls back to the server default")
}

// stallingSSEServer sends headers and a role-only frame, then stalls until the
// client goes away -- the "headers fast, first token never" failure mode.
func stallingSSEServer(t *testing.T, hits *atomic.Int32) *httptest.Server {
	t.Helper()
	return newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, streamRoleOnlyFrame)
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
}

// TestFirstTokenTimeout_RetriesOnNextCredential is the end-to-end claim: a
// provider that answers quickly but never produces a token is abandoned on the
// budget and the request is served by the next credential, with the client
// seeing a normal 200 stream.
func TestFirstTokenTimeout_RetriesOnNextCredential(t *testing.T) {
	var primaryHits, secondaryHits atomic.Int32
	primary := stallingSSEServer(t, &primaryHits)
	defer primary.Close()
	secondary := sseServer(t, &secondaryHits, streamOKChunks)
	defer secondary.Close()

	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{
			Name: "primary", Type: config.ProviderTypeOpenAI, BaseURL: primary.URL, APIKey: "primary-key",
			RPM: 100, TPM: 100000,
		},
		config.CredentialConfig{
			Name: "secondary", Type: config.ProviderTypeOpenAI, BaseURL: secondary.URL, APIKey: "secondary-key",
			Priority: 1, RPM: 100, TPM: 100000,
		},
	).WithMaxProviderRetries(3).WithFirstTokenTimeout(150 * time.Millisecond).Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", streamChatRequestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), primaryHits.Load())
	assert.Equal(t, int32(1), secondaryHits.Load())
	assert.Contains(t, w.Body.String(), "hello")
	assert.True(t, prx.balancer.IsBanned("primary", "gpt-4"),
		"a first-token miss must ban the credential for this model")
}

// TestFirstTokenTimeout_AllCredentialsTimeoutReturns408: when every credential
// stalls before the first token the client gets a timeout, not a hung request
// or an empty 200 stream.
func TestFirstTokenTimeout_AllCredentialsTimeoutReturns408(t *testing.T) {
	var hits atomic.Int32
	primary := stallingSSEServer(t, &hits)
	defer primary.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("only", config.ProviderTypeOpenAI, primary.URL, "only-key").
		WithFirstTokenTimeout(120 * time.Millisecond).
		Build()

	w := httptest.NewRecorder()
	start := time.Now()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", streamChatRequestBody))
	elapsed := time.Since(start)

	assert.Equal(t, http.StatusRequestTimeout, w.Code, w.Body.String())
	assert.Less(t, elapsed, 3*time.Second, "the first-token budget, not request_timeout, must end the request")
	assert.Equal(t, int32(1), hits.Load())
	assert.True(t, prx.balancer.IsBanned("only", "gpt-4"))
}

// TestFirstTokenTimeout_DisabledForwardsSlowStream: with no budget configured
// a slow first token is forwarded as before -- the feature is strictly opt-in.
func TestFirstTokenTimeout_DisabledForwardsSlowStream(t *testing.T) {
	var hits atomic.Int32
	slow := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, streamRoleOnlyFrame)
		w.(http.Flusher).Flush()
		time.Sleep(300 * time.Millisecond)
		_, _ = io.WriteString(w, streamContentFrame)
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer slow.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("slow", config.ProviderTypeOpenAI, slow.URL, "slow-key").
		Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", streamChatRequestBody))

	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	assert.Equal(t, int32(1), hits.Load())
	assert.Contains(t, w.Body.String(), "hello")
}

// TestExtractCompletionDeltaText_ToolCallStart covers the two shapes that used
// to count only argument deltas: a tool_use block start (Anthropic) and an
// output_item.added function call (Responses) both announce a tool call before
// any argument arrives, and both are a first token for the TTFT scan.
func TestExtractCompletionDeltaText_ToolCallStart(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		want    string
	}{
		{
			name:    "anthropic tool_use start",
			payload: `data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}}`,
			want:    "get_weather",
		},
		{
			name:    "anthropic text block start",
			payload: `data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			want:    "",
		},
		{
			name:    "responses function_call item start",
			payload: `data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","name":"get_weather"}}`,
			want:    "get_weather",
		},
		{
			name:    "responses message item start",
			payload: `data: {"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}`,
			want:    "",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, extractCompletionDeltaText([]byte(tc.payload)))
		})
	}
}
