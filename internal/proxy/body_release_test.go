package proxy

// Request-body release while a response stream is open.

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	rtmetrics "runtime/metrics"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"weak"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

const (
	releaseBodySize    = 1_200_000
	releaseControlSize = 16_000
	releaseStreams     = 40
	releaseHeapShare   = 0.15
	releaseTrackMin    = 64 << 10
	releaseTail        = 2 * time.Second
	releaseWait        = 30 * time.Second
)

type releaseRoute struct {
	route routeSpec
	model string
}

var releaseRoutes = []releaseRoute{
	{routeSpec{ID: "chat-air-budget", API: "chat", Cred: string(config.ProviderTypeAIR), Key: "budget"}, "gpt-4o"},
	{routeSpec{ID: "chat-openai", API: "chat", Cred: string(config.ProviderTypeOpenAI), Key: "master"}, "gpt-4o"},
	{routeSpec{ID: "messages-air-budget", API: "messages", Cred: string(config.ProviderTypeAIR), Key: "budget"}, "claude-sonnet-4-5"},
	{routeSpec{ID: "messages-anthropic", API: "messages", Cred: string(config.ProviderTypeAnthropic), Key: "master"}, "claude-sonnet-4-5"},
	{routeSpec{ID: "responses-air-budget", API: "responses", Cred: string(config.ProviderTypeAIR), Key: "budget"}, "gpt-4o"},
	{routeSpec{ID: "responses-openai", API: "responses", Cred: string(config.ProviderTypeOpenAI), Key: "master"}, "gpt-4o"},
	{routeSpec{ID: "chat-gemini", API: "chat", Cred: string(config.ProviderTypeGemini), Key: "master"}, "gemini-2.5-flash"},
}

// releaseText returns about 4 KB of filler prose numbered by i.
func releaseText(i int) string {
	var b strings.Builder
	for j := 0; b.Len() < 4000; j++ {
		fmt.Fprintf(&b, "Step %d.%d: open internal/pkg%d/file%d.go, read the handler and list the callers of Run%d. ", i, j, i%17, j%29, i+j)
	}
	return b.String()
}

// releaseBody returns a streamed client body of api for model of at least size bytes.
func releaseBody(api, model string, size int) []byte {
	n := size/4000 + 1
	if n%2 == 0 {
		n++
	}
	params := map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string"}}, "required": []any{"path"}}
	var body map[string]any
	switch api {
	case "messages":
		msgs := make([]any, n)
		for i := range msgs {
			role := "user"
			if i%2 == 1 {
				role = "assistant"
			}
			msgs[i] = map[string]any{"role": role, "content": []any{map[string]any{"type": "text", "text": releaseText(i + 1)}}}
		}
		body = map[string]any{
			"model": model, "max_tokens": 1000, "stream": true, "messages": msgs,
			"system": []any{map[string]any{"type": "text", "text": releaseText(0), "cache_control": map[string]any{"type": "ephemeral"}}},
			"tools":  []any{map[string]any{"name": "read_file", "description": "Read a file", "input_schema": params}},
		}
	case "responses":
		input := make([]any, n)
		for i := range input {
			role, part := "user", "input_text"
			if i%2 == 1 {
				role, part = "assistant", "output_text"
			}
			input[i] = map[string]any{"role": role, "content": []any{map[string]any{"type": part, "text": releaseText(i + 1)}}}
		}
		body = map[string]any{
			"model": model, "stream": true, "store": false, "instructions": releaseText(0), "input": input,
			"tools": []any{map[string]any{"type": "function", "name": "read_file", "description": "Read a file", "parameters": params}},
		}
	default:
		msgs := make([]any, n+1)
		msgs[0] = map[string]any{"role": "system", "content": releaseText(0)}
		for i := 1; i <= n; i++ {
			role := "user"
			if i%2 == 0 {
				role = "assistant"
			}
			msgs[i] = map[string]any{"role": role, "content": releaseText(i)}
		}
		body = map[string]any{
			"model": model, "stream": true, "stream_options": map[string]any{"include_usage": true}, "max_tokens": 1000,
			"user": "release-test", "messages": msgs,
			"tools": []any{map[string]any{"type": "function", "function": map[string]any{"name": "read_file", "description": "Read a file", "parameters": params}}},
		}
	}
	return encodeJSON(body)
}

func releaseFormat(path string) string {
	switch {
	case strings.Contains(path, ":streamGenerateContent"), strings.Contains(path, ":generateContent"):
		return "gemini"
	case strings.HasSuffix(path, "/messages"):
		return "messages"
	case strings.HasSuffix(path, "/responses"):
		return "responses"
	}
	return "chat"
}

// releaseStream returns an upstream stream of format split after its first text.
func releaseStream(format string) (head, tail string) {
	switch format {
	case "messages":
		return sseStream(
				"message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"usage":{"input_tokens":1234,"output_tokens":1}}}`,
				"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`,
			), sseStream(
				"content_block_stop", `{"type":"content_block_stop","index":0}`,
				"message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}`,
				"message_stop", `{"type":"message_stop"}`,
			)
	case "responses":
		msg := `{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"ok","annotations":[]}]}`
		done := `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"m","output":[` + msg + `],"usage":{"input_tokens":1234,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":1239}}`
		return sseStream(
				"response.created", `{"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","created_at":1,"status":"in_progress","model":"m","output":[]}}`,
				"response.output_item.added", `{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"message","id":"msg_1","status":"in_progress","role":"assistant","content":[]}}`,
				"response.output_text.delta", `{"type":"response.output_text.delta","sequence_number":2,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"ok"}`,
			), sseStream(
				"response.output_item.done", `{"type":"response.output_item.done","sequence_number":3,"output_index":0,"item":`+msg+`}`,
				"response.completed", `{"type":"response.completed","sequence_number":4,"response":`+done+`}`,
			)
	case "gemini":
		return sseStream("", `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"index":0}],"modelVersion":"m"}`),
			sseStream("", `{"candidates":[{"content":{"role":"model","parts":[{"text":"!"}]},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":1234,"candidatesTokenCount":5,"totalTokenCount":1239},"modelVersion":"m"}`)
	}
	return sseStream("", `{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]}`),
		sseStream(
			"", `{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			"", `{"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":1234,"completion_tokens":5,"total_tokens":1239}}`,
			"", "[DONE]",
		)
}

// releaseSink counts upstream body bytes and keeps weak pointers to the large slices they are written from.
type releaseSink struct {
	n    int64
	ptrs []weak.Pointer[byte]
}

func (s *releaseSink) Write(p []byte) (int, error) {
	if len(p) >= releaseTrackMin {
		s.ptrs = append(s.ptrs, weak.Make(&p[0]))
	}
	s.n += int64(len(p))
	return len(p), nil
}

// releaseUpstream answers every request with a stream whose tail waits for the gate; it keeps no body bytes.
type releaseUpstream struct {
	mu    sync.Mutex
	gate  chan struct{}
	sinks []*releaseSink
}

// hold makes the next streams wait after their first text until the returned func runs.
func (u *releaseUpstream) hold() func() {
	gate := make(chan struct{})
	u.mu.Lock()
	u.gate = gate
	u.mu.Unlock()
	return sync.OnceFunc(func() { close(gate) })
}

func (u *releaseUpstream) RoundTrip(req *http.Request) (*http.Response, error) {
	sink := &releaseSink{}
	if req.Body != nil {
		_, _ = io.Copy(sink, req.Body)
		_ = req.Body.Close()
	}
	u.mu.Lock()
	u.sinks = append(u.sinks, sink)
	gate := u.gate
	u.mu.Unlock()

	head, tail := releaseStream(releaseFormat(req.URL.Path))
	pr, pw := io.Pipe()
	go func() {
		if _, err := io.WriteString(pw, head); err != nil {
			return
		}
		if gate != nil {
			select {
			case <-gate:
			case <-req.Context().Done():
				_ = pw.CloseWithError(req.Context().Err())
				return
			}
		}
		_, _ = io.WriteString(pw, tail)
		_ = pw.Close()
	}()
	return &http.Response{
		Status: "200 OK", StatusCode: http.StatusOK, Proto: "HTTP/1.1", ProtoMajor: 1, ProtoMinor: 1,
		Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: pr, ContentLength: -1, Request: req,
	}, nil
}

func (u *releaseUpstream) tracked() []weak.Pointer[byte] {
	u.mu.Lock()
	defer u.mu.Unlock()
	var out []weak.Pointer[byte]
	for _, s := range u.sinks {
		out = append(out, s.ptrs...)
	}
	return out
}

func (u *releaseUpstream) requests() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return len(u.sinks)
}

func (u *releaseUpstream) reset() {
	u.mu.Lock()
	defer u.mu.Unlock()
	u.sinks = nil
}

// releaseDB is the LiteLLM database of the release tests; LogSpend waits tail before it records.
type releaseDB struct {
	*stubDB
	tail    time.Duration
	entered chan struct{}
	once    sync.Once
}

func newReleaseDB(e *stubEnv, tail time.Duration) *releaseDB {
	return &releaseDB{stubDB: &stubDB{tokens: e.tokens()}, tail: tail, entered: make(chan struct{})}
}

func (d *releaseDB) LogSpend(entry *dbmodels.SpendLogEntry) error {
	d.once.Do(func() { close(d.entered) })
	time.Sleep(d.tail)
	return d.stubDB.LogSpend(entry)
}

// releaseClient is a client body that keeps a weak pointer to the buffer of its first read when that buffer fits the whole body.
type releaseClient struct {
	r     *bytes.Reader
	size  int
	first bool
	whole bool
	buf   weak.Pointer[byte]
}

func (c *releaseClient) Read(p []byte) (int, error) {
	if !c.first && len(p) > 0 {
		c.first = true
		if len(p) >= c.size {
			c.whole, c.buf = true, weak.Make(&p[0])
		}
	}
	return c.r.Read(p)
}

func (c *releaseClient) Close() error { return nil }

// releaseWriter is a flushable ResponseWriter that reports its first body write.
type releaseWriter struct {
	header http.Header
	first  chan struct{}
	once   sync.Once
	mu     sync.Mutex
	status int
	body   bytes.Buffer
}

func newReleaseWriter() *releaseWriter {
	return &releaseWriter{header: http.Header{}, first: make(chan struct{})}
}

func (w *releaseWriter) Header() http.Header { return w.header }

func (w *releaseWriter) WriteHeader(code int) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.status == 0 {
		w.status = code
	}
}

func (w *releaseWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	if w.status == 0 {
		w.status = http.StatusOK
	}
	w.body.Write(p)
	w.mu.Unlock()
	if len(p) > 0 {
		w.once.Do(func() { close(w.first) })
	}
	return len(p), nil
}

func (w *releaseWriter) Flush() {}

func (w *releaseWriter) result() (int, string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.status, w.body.String()
}

// releaseCall is one client request running in the background.
type releaseCall struct {
	client *releaseClient
	w      *releaseWriter
	done   chan struct{}
	panic  any
}

func newReleaseEnv(t *testing.T) *stubEnv {
	t.Helper()
	budget := 100.0
	price := map[string]any{"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000000000001}
	doc := map[string]map[string]any{"gpt-4o": price, "claude-sonnet-4-5": price, "gemini-2.5-flash": price}
	file := filepath.Join(t.TempDir(), "prices.json")
	if err := os.WriteFile(file, encodeJSON(doc), 0o600); err != nil {
		t.Fatal(err)
	}
	prices := routermodels.NewModelPriceRegistry()
	if _, err := prices.LoadPriceDocument(file); err != nil {
		t.Fatal(err)
	}
	return &stubEnv{keys: map[string]keySpec{"budget": {BudgetUSD: &budget}}, prices: prices, vk: newStubValkey(t), maxBodyMB: 35}
}

func (e *stubEnv) releaseProxy(rr releaseRoute, up *releaseUpstream, db *releaseDB) *Proxy {
	return e.newProxy(rr.route, []string{rr.model}, up, db)
}

func (e *stubEnv) releaseRequest(route routeSpec, body io.ReadCloser, size int) *http.Request {
	req := httptest.NewRequest(http.MethodPost, stubAPIPaths[route.API], body)
	req.ContentLength = int64(size)
	req.Header.Set("Authorization", "Bearer "+e.tokenFor(route.Key))
	req.Header.Set("Content-Type", "application/json")
	if route.API == "messages" {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	return req
}

func (e *stubEnv) startRelease(prx *Proxy, route routeSpec, body []byte) *releaseCall {
	c := &releaseCall{client: &releaseClient{r: bytes.NewReader(body), size: len(body)}, w: newReleaseWriter(), done: make(chan struct{})}
	req := e.releaseRequest(route, c.client, len(body))
	go func() {
		defer close(c.done)
		defer func() { c.panic = recover() }()
		prx.ProxyRequest(c.w, req)
	}()
	return c
}

// wait reports whether the handler returned within releaseWait.
func (c *releaseCall) wait() bool {
	select {
	case <-c.done:
		return true
	case <-time.After(releaseWait):
		return false
	}
}

// opened reports whether the client got its first bytes while the handler still runs.
func (c *releaseCall) opened() bool {
	select {
	case <-c.w.first:
	case <-c.done:
		return false
	case <-time.After(releaseWait):
		return false
	}
	select {
	case <-c.done:
		return false
	default:
		return true
	}
}

func releaseGC() {
	runtime.GC()
	runtime.GC()
}

func releaseLiveHeap() int64 {
	s := []rtmetrics.Sample{{Name: "/gc/heap/live:bytes"}}
	rtmetrics.Read(s)
	return int64(s[0].Value.Uint64())
}

// releaseCheck reports body buffers of call that are still reachable and body bytes still counted.
func releaseCheck(t *testing.T, phase string, call *releaseCall, up *releaseUpstream, prx *Proxy) {
	t.Helper()
	switch {
	case !call.client.whole:
		t.Errorf("%s: the client body was not read into one buffer of its Content-Length", phase)
	case call.client.buf.Value() != nil:
		t.Errorf("%s: the client body buffer is reachable", phase)
	}
	ptrs := up.tracked()
	if len(ptrs) == 0 {
		t.Errorf("%s: no upstream body write of %d bytes or more to track", phase, releaseTrackMin)
	}
	alive := 0
	for _, p := range ptrs {
		if p.Value() != nil {
			alive++
		}
	}
	if alive > 0 {
		t.Errorf("%s: %d of %d upstream body slices are reachable", phase, alive, len(ptrs))
	}
	if n := prx.bodyLimiter.InFlight(); n != 0 {
		t.Errorf("%s: %d body bytes in flight", phase, n)
	}
}

// TestBodyReleaseDuringStream checks that the client body and the body sent upstream are freed while the stream is open and during a slow handler tail.
func TestBodyReleaseDuringStream(t *testing.T) {
	env := newReleaseEnv(t)
	for _, rr := range releaseRoutes {
		t.Run(rr.route.ID, func(t *testing.T) {
			body := releaseBody(rr.route.API, rr.model, releaseBodySize)
			up := &releaseUpstream{}
			db := newReleaseDB(env, releaseTail)
			prx := env.releaseProxy(rr, up, db)
			open := up.hold()
			call := env.startRelease(prx, rr.route, body)
			t.Cleanup(func() {
				open()
				if !call.wait() {
					t.Errorf("handler did not return within %s", releaseWait)
				}
			})

			if !call.opened() {
				status, out := call.w.result()
				t.Fatalf("no client bytes while the upstream stream is open: status %d, panic %v, %.300s", status, call.panic, out)
			}
			releaseGC()
			releaseCheck(t, "stream", call, up, prx)

			open()
			select {
			case <-db.entered:
				releaseGC()
				releaseCheck(t, "tail", call, up, prx)
			case <-call.done:
				t.Errorf("handler returned without a spend log")
			case <-time.After(releaseWait):
				t.Errorf("no spend log within %s after the stream ended", releaseWait)
			}
			if !call.wait() {
				t.Fatalf("handler did not return within %s", releaseWait)
			}
			if call.panic != nil {
				t.Fatalf("handler panicked: %v", call.panic)
			}
			if status, out := call.w.result(); status != http.StatusOK {
				t.Errorf("status %d: %.300s", status, out)
			}
			if n := prx.bodyLimiter.InFlight(); n != 0 {
				t.Errorf("after the request: %d body bytes in flight", n)
			}
		})
	}
}

// TestBodyReleaseConcurrentStreams checks that the live heap a body adds per open stream stays a small share of the body.
func TestBodyReleaseConcurrentStreams(t *testing.T) {
	env := newReleaseEnv(t)
	for _, rr := range releaseRoutes {
		t.Run(rr.route.ID, func(t *testing.T) {
			small := releaseBody(rr.route.API, rr.model, releaseControlSize)
			control := releaseOpenStreamsHeap(t, env, rr, small)
			body := releaseBody(rr.route.API, rr.model, releaseBodySize)
			perStream := releaseOpenStreamsHeap(t, env, rr, body)
			byBody := perStream - control
			limit := releaseHeapShare * float64(len(body))
			t.Logf("live heap per open stream %.0f B, %.0f B with a %d B body; the body adds %.0f B, limit %.0f B (%.2f of %d B)",
				perStream, control, len(small), byBody, limit, releaseHeapShare, len(body))
			if byBody > limit {
				t.Errorf("the body adds %.0f B of live heap per open stream, over %.0f B", byBody, limit)
			}
		})
	}
}

// releaseOpenStreamsHeap returns the live heap per stream while releaseStreams streams of body on rr are open.
func releaseOpenStreamsHeap(t *testing.T, env *stubEnv, rr releaseRoute, body []byte) float64 {
	t.Helper()
	up := &releaseUpstream{}
	prx := env.releaseProxy(rr, up, newReleaseDB(env, 0))
	warm := env.startRelease(prx, rr.route, body)
	if !warm.wait() {
		t.Fatalf("warm-up request did not return within %s", releaseWait)
	}
	if status, out := warm.w.result(); status != http.StatusOK {
		t.Fatalf("warm-up status %d, panic %v: %.300s", status, warm.panic, out)
	}
	up.reset()
	releaseGC()
	before := releaseLiveHeap()

	open := up.hold()
	calls := make([]*releaseCall, releaseStreams)
	defer func() {
		open()
		for _, c := range calls {
			if c != nil {
				c.wait()
			}
		}
	}()
	for i := range calls {
		calls[i] = env.startRelease(prx, rr.route, body)
	}
	for i, c := range calls {
		if !c.opened() {
			status, out := c.w.result()
			t.Fatalf("stream %d: no client bytes while the upstream stream is open: status %d, panic %v, %.300s", i, status, c.panic, out)
		}
	}
	releaseGC()
	during := releaseLiveHeap()
	if n := prx.bodyLimiter.InFlight(); n != 0 {
		t.Errorf("%d body bytes in flight with %d streams of %d B open", n, releaseStreams, len(body))
	}
	open()
	for i, c := range calls {
		if !c.wait() {
			t.Fatalf("stream %d: handler did not return within %s", i, releaseWait)
		}
	}
	return float64(during-before) / releaseStreams
}

// TestBodyReleaseOverloadedBeforeRead checks that a body over the in-flight cap gets 503 with Retry-After: 1 before any byte is read.
func TestBodyReleaseOverloadedBeforeRead(t *testing.T) {
	env := newReleaseEnv(t)
	rr := releaseRoutes[1]
	body := releaseBody(rr.route.API, rr.model, releaseBodySize)
	up := &releaseUpstream{}
	prx := env.releaseProxy(rr, up, newReleaseDB(env, 0))
	prx.bodyLimiter = reqbody.NewLimiter(int64(len(body))/2, nil)

	pr, pw := io.Pipe()
	var read atomic.Int64
	writerDone := make(chan struct{})
	go func() {
		defer close(writerDone)
		n, err := pw.Write(body)
		read.Store(int64(n))
		if err == nil {
			_ = pw.Close()
		}
	}()
	w := newReleaseWriter()
	req := env.releaseRequest(rr.route, pr, len(body))
	done := make(chan struct{})
	go func() {
		defer close(done)
		prx.ProxyRequest(w, req)
	}()
	select {
	case <-done:
	case <-time.After(releaseWait):
		_ = pr.CloseWithError(errors.New("test timeout"))
		t.Fatalf("handler did not return within %s", releaseWait)
	}
	_ = pr.CloseWithError(io.ErrClosedPipe)
	<-writerDone

	if status, out := w.result(); status != http.StatusServiceUnavailable {
		t.Errorf("status %d, want 503: %.300s", status, out)
	}
	if got := w.Header().Get("Retry-After"); got != "1" {
		t.Errorf("Retry-After %q, want 1", got)
	}
	if n := read.Load(); n != 0 {
		t.Errorf("%d body bytes read, want 0", n)
	}
	if n := up.requests(); n != 0 {
		t.Errorf("%d upstream requests, want 0", n)
	}
	if n := prx.bodyLimiter.InFlight(); n != 0 {
		t.Errorf("%d body bytes in flight after the request", n)
	}
}
