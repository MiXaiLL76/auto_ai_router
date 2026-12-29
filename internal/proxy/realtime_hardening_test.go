package proxy

import (
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// blockingSpendDB is a spend sink that holds LogSpend until the test lets it
// go, standing in for a full Kafka or LiteLLM queue.
type blockingSpendDB struct {
	*realtimeTestDB
	entered   chan struct{}
	release   chan struct{}
	releaseMu sync.Once
}

func newBlockingSpendDB(inner *realtimeTestDB) *blockingSpendDB {
	return &blockingSpendDB{
		realtimeTestDB: inner,
		entered:        make(chan struct{}, 1),
		release:        make(chan struct{}),
	}
}

func (d *blockingSpendDB) LogSpend(entry *dbmodels.SpendLogEntry) error {
	select {
	case d.entered <- struct{}{}:
	default:
	}
	<-d.release
	return d.realtimeTestDB.LogSpend(entry)
}

func (d *blockingSpendDB) unblock() {
	d.releaseMu.Do(func() { close(d.release) })
}

func TestRealtimeBookingDoesNotBlockTheRelay(t *testing.T) {
	h := newRealtimeHarness()
	store := newFakeRealtimeClusterStore()
	var blocking *blockingSpendDB
	f := newRealtimeFixture(t, config.RealtimeProtocolGemini, h.start(t), 0, func(p *Proxy) {
		blocking = newBlockingSpendDB(p.LiteLLMDB.(*realtimeTestDB))
		p.LiteLLMDB = blocking
		p.realtimeCluster = store
		p.realtimeMaxConcurrentSessions = 1
		p.realtimeCloseGrace = 200 * time.Millisecond
	})
	defer blocking.unblock()

	c, _, err := f.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	defer func() { _ = c.Close() }()
	u := h.upstreamConn(t)
	s := f.waitSession(t)
	require.NotNil(t, s)

	// The provider reports usage; the spend sink blocks. The frame still
	// reaches the client, which proves the relay goroutine did not wait for
	// the sink.
	require.NoError(t, u.WriteMessage(websocket.BinaryMessage, []byte(`{"usageMetadata":{"responseTokenCount":30}}`)))
	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	_, body, err := c.ReadMessage()
	require.NoError(t, err, "the usage frame must reach the client while the spend sink is blocked")
	assert.Contains(t, string(body), "usageMetadata")

	select {
	case <-blocking.entered:
	case <-time.After(2 * time.Second):
		t.Fatal("the booking worker never reached the spend sink")
	}
	assert.Empty(t, f.db.waitEntries(t, 0), "the spend row is not written while the sink is blocked")

	// End the session from the provider side. close() must give the
	// admission slots back immediately, even though the booking worker is
	// still stuck in the sink.
	require.NoError(t, u.Close())
	waitFor(t, func() bool { return store.empty() })
	assert.Equal(t, 1, f.proxy.realtimeSessions.count(),
		"the session stays in the registry until its spend is written")

	// Once the sink unblocks, the queued usage is flushed and only then the
	// session leaves the registry.
	blocking.unblock()
	waitRealtimeRegistryEmpty(t, f.proxy.realtimeSessions)
	entries := f.db.waitEntries(t, 1)
	require.Len(t, entries, 1)
	assert.Equal(t, 30, entries[0].TotalTokens)
}

func TestRealtimeBookingQueueFullDropsWithoutBlocking(t *testing.T) {
	h := newRealtimeHarness()
	var blocking *blockingSpendDB
	f := newRealtimeFixture(t, config.RealtimeProtocolGemini, h.start(t), 0, func(p *Proxy) {
		blocking = newBlockingSpendDB(p.LiteLLMDB.(*realtimeTestDB))
		p.LiteLLMDB = blocking
		p.realtimeCloseGrace = 200 * time.Millisecond
	})
	defer blocking.unblock()

	c, _, err := f.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	defer func() { _ = c.Close() }()
	u := h.upstreamConn(t)
	s := f.waitSession(t)
	require.NotNil(t, s)

	// The first report blocks the worker in the sink.
	require.NoError(t, u.WriteMessage(websocket.BinaryMessage, []byte(`{"usageMetadata":{"responseTokenCount":1}}`)))
	select {
	case <-blocking.entered:
	case <-time.After(2 * time.Second):
		t.Fatal("the booking worker never reached the spend sink")
	}

	// Fill the queue past its capacity from the test goroutine; every call
	// must return promptly because the queue drops instead of blocking.
	start := time.Now()
	for i := 0; i < realtimeBookingQueueSize+8; i++ {
		s.bookRealtimeUsage(&converter.TokenUsage{PromptTokens: 1, CompletionTokens: 1}, time.Now())
	}
	assert.Less(t, time.Since(start), 500*time.Millisecond,
		"a full booking queue must not block the caller")

	blocking.unblock()
	require.NoError(t, u.Close())
	waitRealtimeRegistryEmpty(t, f.proxy.realtimeSessions)
}

func TestRealtimeMessageRateLimitClosesTheSession(t *testing.T) {
	h := newRealtimeHarness()
	f := newRealtimeFixture(t, config.RealtimeProtocolGemini, h.start(t), 0, func(p *Proxy) {
		p.realtimeMaxMessagesPerSecond = 1
		p.realtimeMaxMBPerSecond = -1
		p.realtimeCloseGrace = 200 * time.Millisecond
	})
	c, _, err := f.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	defer func() { _ = c.Close() }()
	u := h.upstreamConn(t)
	s := f.waitSession(t)
	require.NotNil(t, s)

	// The burst admits the first message.
	require.NoError(t, c.WriteMessage(websocket.TextMessage, []byte(`{"first":1}`)))
	require.NoError(t, u.SetReadDeadline(time.Now().Add(2*time.Second)))
	_, _, err = u.ReadMessage()
	require.NoError(t, err)

	// The second message in the same instant is over the limit: the client
	// is told why and the session ends with message_rate_limit.
	require.NoError(t, c.WriteMessage(websocket.TextMessage, []byte(`{"second":2}`)))
	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	body := readUntil(t, c, "rate_limit_exceeded")
	assert.Contains(t, string(body), "message rate limit")

	waitRealtimeRegistryEmpty(t, f.proxy.realtimeSessions)
	s.mu.Lock()
	outcome := s.outcome
	s.mu.Unlock()
	assert.Equal(t, "message_rate_limit", outcome)
}

func TestRealtimeRateLimiterTokenBucket(t *testing.T) {
	t0 := time.Now().Add(time.Second)

	t.Run("message rate", func(t *testing.T) {
		l := newRealtimeSessionRateLimiter(2, 0, 1024)
		require.NotNil(t, l)
		assert.True(t, l.allow(t0, 10))
		assert.True(t, l.allow(t0, 10))
		assert.False(t, l.allow(t0, 10), "burst is exhausted")
		assert.True(t, l.allow(t0.Add(500*time.Millisecond), 10), "half a second refills one message")
		assert.False(t, l.allow(t0.Add(500*time.Millisecond), 10))
	})

	t.Run("byte rate", func(t *testing.T) {
		l := newRealtimeSessionRateLimiter(0, 1, 2*1024*1024)
		require.NotNil(t, l)
		// The burst is at least one maximum-size frame.
		assert.True(t, l.allow(t0, 2*1024*1024))
		assert.False(t, l.allow(t0, 2*1024*1024))
		// One second refills the sustained rate: 1 MB, not the 2 MB burst.
		assert.False(t, l.allow(t0.Add(time.Second), 2*1024*1024))
		assert.True(t, l.allow(t0.Add(2*time.Second), 2*1024*1024))
	})

	t.Run("a rejected byte does not spend a message token", func(t *testing.T) {
		l := newRealtimeSessionRateLimiter(1, 1, 2*1024*1024)
		require.NotNil(t, l)
		assert.False(t, l.allow(t0, 3*1024*1024), "over the byte burst")
		assert.True(t, l.allow(t0, 10), "the message token is still there")
	})

	t.Run("unlimited", func(t *testing.T) {
		assert.Nil(t, newRealtimeSessionRateLimiter(0, 0, 1024))
		var l *realtimeRateLimiter
		assert.True(t, l.allow(t0, 1<<30))
	})
}
