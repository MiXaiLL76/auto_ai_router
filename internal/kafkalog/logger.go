package kafkalog

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/twmb/franz-go/pkg/kgo"
	"github.com/twmb/franz-go/pkg/sasl/plain"
	"github.com/twmb/franz-go/pkg/sasl/scram"
)

// healthCheckInterval is how often the background worker probes broker
// connectivity via Client.Ping to keep IsHealthy() current even when the
// queue is idle.
const healthCheckInterval = 15 * time.Second

// dlqRecoveryInterval mirrors spendlog's DLQ recovery cadence.
const dlqRecoveryInterval = 5 * time.Minute

// dlqMaxSize caps the in-memory dead letter queue (same bound as spendlog).
const dlqMaxSize = 10

// defaultBackoffDurations is the wait before each produce attempt of a
// batch; its length is the number of attempts before the batch goes to the
// DLQ.
var defaultBackoffDurations = []time.Duration{0, 1 * time.Second, 5 * time.Second, 30 * time.Second}

// Keyed is the constraint Logger[T] events must satisfy: a stable key so
// retries/reprocessing of the same logical event stay ordered on the same
// Kafka partition. Both *SpendEvent and *RawBodyEvent key by request_id.
type Keyed interface {
	Key() []byte
}

// Stats holds kafkalog producer statistics for observability.
type Stats struct {
	QueueLen       int
	QueueCap       int
	Queued         uint64
	Produced       uint64
	Dropped        uint64
	Errors         uint64
	BatchesOK      uint64
	QueueFullCount uint64
	DLQSize        int
	DLQCount       uint64
	DLQRecovered   uint64
	DLQOverflow    uint64
	Healthy        bool
}

// deadLetterBatch represents a batch that failed to produce after all retries.
type deadLetterBatch[T Keyed] struct {
	batch     []T
	failedAt  time.Time
	lastError error
	attempts  int
}

// Logger is an asynchronous Kafka producer, generic over the event type it
// publishes (T is a pointer type implementing Keyed, e.g. *SpendEvent or
// *RawBodyEvent) so the spend-log and raw-body write-paths share one
// tested queue/batch/retry/DLQ implementation instead of two copies of it.
//
// Mirrors internal/litellmdb/spendlog.Logger: queueing Log(), batching,
// retry with exponential backoff, an in-memory Dead Letter Queue, and
// graceful shutdown. Unlike spendlog, broker unavailability never drops the
// process — see Manager.IsHealthy. It holds callers only once the queue is
// full, for at most log_queue_full_timeout.
type Logger[T Keyed] struct {
	client *kgo.Client
	topic  string
	logger *slog.Logger
	config *Config

	// produce is the synchronous produce call every flush goes through and
	// backoffDurations the retry schedule; NewLogger binds them to
	// client.ProduceSync and defaultBackoffDurations, tests substitute both
	// so the retry/DLQ paths run without a broker or real waits.
	produce          func(ctx context.Context, rs ...*kgo.Record) kgo.ProduceResults
	backoffDurations []time.Duration

	queue chan T

	stopChan  chan struct{}
	wg        sync.WaitGroup
	shutdown  atomic.Bool
	startOnce sync.Once

	healthy atomic.Bool

	queued         uint64
	produced       uint64
	dropped        uint64
	errors         uint64
	batchesOK      uint64
	queueFullCount uint64
	dlqCount       uint64
	dlqRecovered   uint64
	dlqOverflow    uint64

	dlqMu sync.Mutex
	dlq   []*deadLetterBatch[T]
}

// NewLogger creates a new asynchronous Kafka producer logger. The underlying
// client connects lazily — broker unavailability at construction time is not
// an error, it only keeps IsHealthy() false until a connection succeeds.
//
// T is not inferable from cfg, so callers must instantiate it explicitly,
// e.g. NewLogger[*SpendEvent](cfg) or NewLogger[*RawBodyEvent](cfg).
func NewLogger[T Keyed](cfg *Config) (*Logger[T], error) {
	opts := []kgo.Opt{
		kgo.SeedBrokers(cfg.Brokers...),
		kgo.ClientID(cfg.ClientID),
		kgo.DefaultProduceTopic(cfg.Topic),
	}

	if cfg.TLSEnabled {
		tlsConf := &tls.Config{MinVersion: tls.VersionTLS12}
		if cfg.TLSCACert != "" {
			pemData, err := os.ReadFile(cfg.TLSCACert)
			if err != nil {
				return nil, fmt.Errorf("kafkalog: read tls_ca_cert %q: %w", cfg.TLSCACert, err)
			}
			pool := x509.NewCertPool()
			if !pool.AppendCertsFromPEM(pemData) {
				return nil, fmt.Errorf("kafkalog: no valid certificates found in tls_ca_cert %q", cfg.TLSCACert)
			}
			tlsConf.RootCAs = pool
		}
		opts = append(opts, kgo.DialTLSConfig(tlsConf))
	}

	switch cfg.SASLMechanism {
	case "PLAIN":
		auth := plain.Auth{User: cfg.SASLUsername, Pass: cfg.SASLPassword}
		opts = append(opts, kgo.SASL(auth.AsMechanism()))
	case "SCRAM-SHA-256":
		auth := scram.Auth{User: cfg.SASLUsername, Pass: cfg.SASLPassword}
		opts = append(opts, kgo.SASL(auth.AsSha256Mechanism()))
	case "SCRAM-SHA-512":
		auth := scram.Auth{User: cfg.SASLUsername, Pass: cfg.SASLPassword}
		opts = append(opts, kgo.SASL(auth.AsSha512Mechanism()))
	}

	client, err := kgo.NewClient(opts...)
	if err != nil {
		return nil, fmt.Errorf("kafkalog: create client: %w", err)
	}

	l := &Logger[T]{
		client:           client,
		topic:            cfg.Topic,
		logger:           cfg.Logger,
		config:           cfg,
		produce:          client.ProduceSync,
		backoffDurations: defaultBackoffDurations,
		queue:            make(chan T, cfg.LogQueueSize),
		stopChan:         make(chan struct{}),
	}
	return l, nil
}

// Start starts the background workers, health checker and DLQ recovery loop.
// Safe to call multiple times (idempotent).
func (l *Logger[T]) Start() {
	l.startOnce.Do(func() {
		numWorkers := l.config.LogWorkers
		if numWorkers <= 0 {
			numWorkers = 1
		}

		l.wg.Add(numWorkers + 2)
		for i := 0; i < numWorkers; i++ {
			go l.worker()
		}
		go l.healthCheckWorker()
		go l.dlqRecoveryWorker()
		l.logger.Info("[Kafka] Logger started",
			"topic", l.topic,
			"queue_size", l.config.LogQueueSize,
			"batch_size", l.config.LogBatchSize,
			"flush_interval", l.config.LogFlushInterval,
			"workers", numWorkers,
		)
	})
}

// Log adds an event to the queue with backpressure handling.
// BLOCKING: waits up to log_queue_full_timeout (5s by default) for queue space if full; 0 does not wait.
// Returns ErrQueueFull if the timeout is reached (event not queued).
//
// Callers are expected to have already nil-checked event: a generic T
// constrained only by Keyed cannot be safely compared to nil here (a typed
// nil pointer wrapped as T would not compare equal to an untyped nil), so
// each public entry point (Manager.LogSpend, RawBodyManager.LogRawBody)
// does that check itself before calling in.
func (l *Logger[T]) Log(event T) error {
	select {
	case l.queue <- event:
		atomic.AddUint64(&l.queued, 1)
		return nil
	default:
	}

	timeout := l.config.QueueFullTimeout()
	if timeout > 0 {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()

		select {
		case l.queue <- event:
			atomic.AddUint64(&l.queued, 1)
			return nil
		case <-ctx.Done():
		}
	}
	atomic.AddUint64(&l.dropped, 1)
	atomic.AddUint64(&l.queueFullCount, 1)
	l.logger.Error("[Kafka] Event dropped: queue full timeout",
		"request_id", string(event.Key()),
		"queue_len", len(l.queue),
		"queue_cap", cap(l.queue),
		"timeout_sec", timeout.Seconds(),
	)
	return ErrQueueFull
}

// IsHealthy reports the last known broker connectivity state.
func (l *Logger[T]) IsHealthy() bool {
	return l.healthy.Load()
}

// Stats returns current producer statistics.
func (l *Logger[T]) Stats() Stats {
	l.dlqMu.Lock()
	dlqSize := len(l.dlq)
	l.dlqMu.Unlock()

	return Stats{
		QueueLen:       len(l.queue),
		QueueCap:       cap(l.queue),
		Queued:         atomic.LoadUint64(&l.queued),
		Produced:       atomic.LoadUint64(&l.produced),
		Dropped:        atomic.LoadUint64(&l.dropped),
		Errors:         atomic.LoadUint64(&l.errors),
		BatchesOK:      atomic.LoadUint64(&l.batchesOK),
		QueueFullCount: atomic.LoadUint64(&l.queueFullCount),
		DLQSize:        dlqSize,
		DLQCount:       atomic.LoadUint64(&l.dlqCount),
		DLQRecovered:   atomic.LoadUint64(&l.dlqRecovered),
		DLQOverflow:    atomic.LoadUint64(&l.dlqOverflow),
		Healthy:        l.IsHealthy(),
	}
}

// Shutdown stops the logger and waits for all queued events to be flushed.
// Idempotent: safe to call multiple times.
func (l *Logger[T]) Shutdown(ctx context.Context) error {
	if !l.shutdown.CompareAndSwap(false, true) {
		return nil
	}

	l.logger.Info("[Kafka] Logger shutting down...", "pending", len(l.queue))

	close(l.stopChan)

	done := make(chan struct{})
	go func() {
		l.wg.Wait()
		// The final worker flush may have failed after DLQ recovery exited.
		l.dlqMu.Lock()
		for _, batch := range l.dlq {
			for _, event := range batch.batch {
				releaseScoped(event)
			}
		}
		l.dlqMu.Unlock()
		close(done)
	}()

	var shutdownErr error
	select {
	case <-done:
		l.logger.Info("[Kafka] Logger shutdown complete",
			"produced", atomic.LoadUint64(&l.produced),
			"dropped", atomic.LoadUint64(&l.dropped),
			"errors", atomic.LoadUint64(&l.errors),
			"dlq_size", l.dlqSize(),
		)
	case <-ctx.Done():
		l.logger.Warn("[Kafka] Logger shutdown timeout", "pending", len(l.queue))
		shutdownErr = ctx.Err()
	}

	l.client.Close()
	return shutdownErr
}

func (l *Logger[T]) dlqSize() int {
	l.dlqMu.Lock()
	defer l.dlqMu.Unlock()
	return len(l.dlq)
}

// worker is the background goroutine that batches and produces the queue.
func (l *Logger[T]) worker() {
	defer l.wg.Done()

	batch := make([]T, 0, l.config.LogBatchSize)
	ticker := time.NewTicker(l.config.LogFlushInterval)
	defer ticker.Stop()

	for {
		select {
		case <-l.stopChan:
			l.drainQueue(&batch)
			if len(batch) > 0 {
				l.flushBatch(batch)
			}
			return

		case event := <-l.queue:
			batch = append(batch, event)
			if len(batch) >= l.config.LogBatchSize {
				l.flushBatch(batch)
				batch = batch[:0]
			}

		case <-ticker.C:
			if len(batch) > 0 {
				l.flushBatch(batch)
				batch = batch[:0]
			}
		}
	}
}

func (l *Logger[T]) drainQueue(batch *[]T) {
	for {
		select {
		case event := <-l.queue:
			*batch = append(*batch, event)
		default:
			return
		}
	}
}

// flushBatch produces a batch to Kafka with retry and DLQ fallback.
// Retry strategy mirrors spendlog: 0s, 1s, 5s, 30s backoff, 4 attempts total.
func (l *Logger[T]) flushBatch(batch []T) {
	if len(batch) == 0 {
		return
	}

	maxAttempts := len(l.backoffDurations)

	// pending shrinks to the records Kafka rejected after every attempt:
	// resending the whole batch would publish the accepted records again.
	pending := batch
	var lastErr error
	for attempt := 0; attempt < maxAttempts; attempt++ {
		if attempt > 0 {
			select {
			case <-time.After(l.backoffDurations[attempt]):
			case <-l.stopChan:
				failed, finalErr := l.produceBatch(pending)
				if finalErr == nil {
					atomic.AddUint64(&l.batchesOK, 1)
					l.healthy.Store(true)
					return
				}
				atomic.AddUint64(&l.errors, uint64(len(failed)))
				l.healthy.Store(false)
				l.addToDLQ(failed, finalErr, attempt)
				return
			}
		}

		failed, err := l.produceBatch(pending)
		if err == nil {
			atomic.AddUint64(&l.batchesOK, 1)
			l.healthy.Store(true)
			return
		}

		lastErr = err
		l.healthy.Store(false)
		l.logger.Warn("[Kafka] Batch produce failed",
			"attempt", attempt+1,
			"max_attempts", maxAttempts,
			"batch_size", len(pending),
			"failed_count", len(failed),
			"error", err,
		)
		pending = failed
	}

	atomic.AddUint64(&l.errors, uint64(len(pending)))
	l.addToDLQ(pending, lastErr, maxAttempts)
}

// produceBatch marshals and synchronously produces a batch of events, keyed
// by request_id so retries/reprocessing stay ordered per request, and counts
// the records Kafka accepted as produced. It returns the events whose records
// Kafka did not accept, matched by record rather than by position, together
// with the first produce error; events that fail to marshal are logged,
// counted as errors and skipped, never retried.
func (l *Logger[T]) produceBatch(batch []T) ([]T, error) {
	records := make([]*kgo.Record, 0, len(batch))
	sent := make([]T, 0, len(batch)) // sent[i] is the event behind records[i]
	for _, event := range batch {
		value, err := json.Marshal(event)
		if err != nil {
			atomic.AddUint64(&l.errors, 1)
			releaseScoped(event)
			l.logger.Error("[Kafka] Failed to marshal event, skipping",
				"request_id", string(event.Key()), "error", err)
			continue
		}
		record := &kgo.Record{
			Key:   event.Key(),
			Value: value,
			Topic: l.topic,
		}
		records = append(records, record)
		sent = append(sent, event)
	}
	if len(records) == 0 {
		return nil, nil
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	failed, err := failedEvents(l.produce(ctx, records...), records, sent)
	atomic.AddUint64(&l.produced, uint64(len(records))-uint64(len(failed)))
	return failed, err
}

// failedEvents returns the events behind the records that came back with an
// error, in the order of the batch, plus the first such error (nil when every
// record was accepted). Results arrive in completion order, so they are
// matched by record; the set for that is built only once an error is found,
// keeping a fully accepted batch free of it.
func failedEvents[T Keyed](results kgo.ProduceResults, records []*kgo.Record, sent []T) ([]T, error) {
	firstErr := results.FirstErr()
	if firstErr == nil {
		for _, event := range sent {
			releaseScoped(event)
		}
		return nil, nil
	}
	rejected := make(map[*kgo.Record]struct{}, len(results))
	for _, result := range results {
		if result.Err != nil {
			rejected[result.Record] = struct{}{}
		}
	}
	var failed []T
	for i, record := range records {
		if _, ok := rejected[record]; ok {
			failed = append(failed, sent[i])
		} else {
			releaseScoped(sent[i])
		}
	}
	return failed, firstErr
}

// appendToDLQLocked appends dlb to the DLQ, evicting the oldest entry first
// if already at capacity. Must be called with dlqMu held. This is the single
// enforcement point for dlqMaxSize: addToDLQ (brand new failures) and
// flushDLQ (batches that failed recovery and go back in) both route through
// it, so the cap holds regardless of which path is writing — previously
// flushDLQ re-added failed batches with a plain append, which could push the
// DLQ past dlqMaxSize while new failures were being added concurrently by
// the worker.
func (l *Logger[T]) appendToDLQLocked(dlb *deadLetterBatch[T]) {
	if len(l.dlq) >= dlqMaxSize {
		dropped := l.dlq[0]
		l.dlq = l.dlq[1:]
		atomic.AddUint64(&l.dlqOverflow, 1)
		l.logger.Error("[Kafka] DLQ overflow - batch dropped",
			"dropped_batch_size", len(dropped.batch),
			"dropped_at", dropped.failedAt,
			"dlq_size", len(l.dlq),
		)
		l.notifyFallback(dropped.batch, "dlq_overflow")
		for _, event := range dropped.batch {
			releaseScoped(event)
		}
	}
	l.dlq = append(l.dlq, dlb)
}

// notifyFallback calls config.FallbackNotifier for every event in batch,
// on its own goroutine, so a batch permanently dropped from the DLQ doesn't block
// the caller (holding dlqMu) on Postgres round-trips. Request IDs are copied
// upfront since dropped.batch's backing array must not be retained/mutated
// after appendToDLQLocked returns.
func (l *Logger[T]) notifyFallback(batch []T, reason string) {
	if l.config.FallbackNotifier == nil || len(batch) == 0 {
		return
	}
	requestIDs := make([]string, len(batch))
	for i, event := range batch {
		requestIDs[i] = string(event.Key())
	}
	// Counted in wg so Shutdown waits for the notifier before returning. The
	// caller is itself a goroutine counted in wg, so this Add can't race Wait.
	l.wg.Add(1)
	go func() {
		defer l.wg.Done()
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		for _, requestID := range requestIDs {
			if err := l.config.FallbackNotifier(ctx, requestID, reason); err != nil {
				l.logger.Warn("[Kafka] Failed to flag row for fallback resend",
					"request_id", requestID,
					"reason", reason,
					"error", err,
				)
			}
		}
	}()
}

func (l *Logger[T]) addToDLQ(batch []T, lastErr error, attempts int) {
	l.dlqMu.Lock()
	defer l.dlqMu.Unlock()

	// Copy the batch: the caller's worker loop reuses batch's backing array via
	// batch[:0] + append immediately after this returns, and dlqRecoveryWorker
	// reads dlb.batch concurrently from a different goroutine. Without a copy,
	// both goroutines end up racing on (and corrupting) the same backing array.
	batchCopy := append([]T(nil), batch...)

	dlb := &deadLetterBatch[T]{
		batch:     batchCopy,
		failedAt:  time.Now(),
		lastError: lastErr,
		attempts:  attempts,
	}

	l.appendToDLQLocked(dlb)
	atomic.AddUint64(&l.dlqCount, 1)

	l.logger.Error("[Kafka] Batch sent to Dead Letter Queue",
		"batch_size", len(batch),
		"dlq_size", len(l.dlq),
		"last_error", lastErr,
		"attempts", attempts,
	)
}

// healthCheckWorker periodically pings the brokers so IsHealthy() reflects
// connectivity even while the queue is idle (no batches being produced).
func (l *Logger[T]) healthCheckWorker() {
	defer l.wg.Done()

	ticker := time.NewTicker(healthCheckInterval)
	defer ticker.Stop()

	l.probeHealth()

	for {
		select {
		case <-l.stopChan:
			return
		case <-ticker.C:
			l.probeHealth()
		}
	}
}

func (l *Logger[T]) probeHealth() {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	err := l.client.Ping(ctx)
	healthy := err == nil
	if l.healthy.Swap(healthy) != healthy {
		if healthy {
			l.logger.Info("[Kafka] Broker connectivity restored")
		} else {
			l.logger.Warn("[Kafka] Broker connectivity lost", "error", err)
		}
	}
}

// dlqRecoveryWorker periodically retries failed batches from the DLQ.
func (l *Logger[T]) dlqRecoveryWorker() {
	defer l.wg.Done()

	ticker := time.NewTicker(dlqRecoveryInterval)
	defer ticker.Stop()

	for {
		select {
		case <-l.stopChan:
			l.flushDLQ()
			return
		case <-ticker.C:
			l.flushDLQ()
		}
	}
}

func (l *Logger[T]) flushDLQ() {
	l.dlqMu.Lock()
	if len(l.dlq) == 0 {
		l.dlqMu.Unlock()
		return
	}
	dlqCopy := make([]*deadLetterBatch[T], len(l.dlq))
	copy(dlqCopy, l.dlq)
	l.dlq = l.dlq[:0]
	l.dlqMu.Unlock()

	for _, dlb := range dlqCopy {
		failed, err := l.produceBatch(dlb.batch)
		if err == nil {
			atomic.AddUint64(&l.batchesOK, 1)
			atomic.AddUint64(&l.dlqRecovered, 1)
			l.healthy.Store(true)
			l.logger.Warn("[Kafka] Batch recovered from DLQ",
				"batch_size", len(dlb.batch),
				"time_in_dlq", time.Since(dlb.failedAt).String(),
			)
			continue
		}

		// Only the records Kafka still rejected go back; the rest were
		// published by this attempt and must not be sent again.
		dlb.batch = failed
		l.dlqMu.Lock()
		l.appendToDLQLocked(dlb)
		l.dlqMu.Unlock()
	}
}
