package kafkalog

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fullQueueLogger has a queue of one, already full, and no worker.
func fullQueueLogger(t *testing.T, timeout time.Duration) *Logger[*SpendEvent] {
	t.Helper()
	l := newTestLogger(1)
	l.config.LogQueueFullTimeout = &timeout
	require.NoError(t, l.Log(&SpendEvent{RequestID: "fills-the-queue"}))
	return l
}

func TestLogger_Log_ZeroQueueFullTimeoutDoesNotWait(t *testing.T) {
	l := fullQueueLogger(t, 0)

	start := time.Now()
	err := l.Log(&SpendEvent{RequestID: "dropped"})

	assert.ErrorIs(t, err, ErrQueueFull)
	assert.Less(t, time.Since(start), 100*time.Millisecond)
	stats := l.Stats()
	assert.Equal(t, uint64(1), stats.Queued)
	assert.Equal(t, uint64(1), stats.Dropped)
	assert.Equal(t, uint64(1), stats.QueueFullCount)
}

func TestLogger_Log_ZeroQueueFullTimeoutQueuesWhenThereIsRoom(t *testing.T) {
	l := newTestLogger(100)
	zero := time.Duration(0)
	l.config.LogQueueFullTimeout = &zero

	for range 100 {
		require.NoError(t, l.Log(&SpendEvent{RequestID: "queued"}))
	}
	assert.Zero(t, l.Stats().Dropped)
}

func TestLogger_Log_WaitsForTheQueueFullTimeout(t *testing.T) {
	l := fullQueueLogger(t, 200*time.Millisecond)

	start := time.Now()
	err := l.Log(&SpendEvent{RequestID: "dropped"})
	elapsed := time.Since(start)

	assert.ErrorIs(t, err, ErrQueueFull)
	assert.GreaterOrEqual(t, elapsed, 200*time.Millisecond)
	assert.Less(t, elapsed, 2*time.Second)
}

func TestLogger_Log_QueuesWhenRoomFreesWithinTheQueueFullTimeout(t *testing.T) {
	l := fullQueueLogger(t, 5*time.Second)
	go func() {
		time.Sleep(50 * time.Millisecond)
		<-l.queue
	}()

	require.NoError(t, l.Log(&SpendEvent{RequestID: "queued-after-wait"}))
	assert.Zero(t, l.Stats().Dropped)
	require.Len(t, l.queue, 1)
	assert.Equal(t, "queued-after-wait", (<-l.queue).RequestID)
}

func TestConfig_ApplyDefaults_KeepsAnExplicitZeroQueueFullTimeout(t *testing.T) {
	cfg := &Config{}
	cfg.ApplyDefaults()
	assert.Equal(t, 5*time.Second, cfg.QueueFullTimeout(), "today's wait by default")

	zero := time.Duration(0)
	cfg = &Config{LogQueueFullTimeout: &zero}
	cfg.ApplyDefaults()
	assert.Zero(t, cfg.QueueFullTimeout())
	cfg.Brokers = []string{"kafka:9092"}
	require.NoError(t, cfg.Validate())

	for _, invalid := range []time.Duration{-time.Second, 6 * time.Second} {
		cfg.LogQueueFullTimeout = &invalid
		assert.ErrorContains(t, cfg.Validate(), "log_queue_full_timeout must be between 0 and 5s")
	}
}
