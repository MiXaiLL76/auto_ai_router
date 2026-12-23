// Package kafkalog publishes an expanded copy of every SpendLogEntry to a
// Kafka topic ("air.spend_logs") for downstream ClickHouse analytics,
// alongside (not instead of) the existing LiteLLM Postgres write path. It
// also has a second, independently-toggleable write-path (RawBodyManager)
// that publishes raw request/response bodies for failed requests only, to
// its own topic -- kept separate from spend events because that data is
// bulky and short-retention, unlike the spend/billing rows in air.logs.
//
// Architecture mirrors internal/litellmdb/spendlog: async queue -> batch ->
// retry with backoff -> in-memory Dead Letter Queue -> graceful shutdown.
// Unlike litellmdb, Kafka availability is never required for request
// processing to proceed — see Manager.IsHealthy. Both write-paths share the
// same generic Logger[T] engine (see logger.go), just parameterized over a
// different event type and pointed at a different topic.
package kafkalog

import (
	"context"
	"errors"
	"log/slog"
	"sync/atomic"
)

// Manager is the spend-log write-path interface.
type Manager interface {
	// LogSpend queues a spend event for asynchronous publishing to Kafka.
	// Returns an error only if the event could not be queued (e.g. queue full).
	LogSpend(event *SpendEvent) error

	// IsEnabled reports whether Kafka publishing is configured on.
	IsEnabled() bool

	// IsHealthy reports current broker connectivity. Kafka being unhealthy
	// never blocks request processing — it only affects this flag and metrics.
	IsHealthy() bool

	// Stats returns producer statistics for observability.
	Stats() Stats

	// Shutdown stops the producer, flushing pending events.
	Shutdown(ctx context.Context) error
}

// ==================== NoopManager ====================

// NoopManager is a no-op implementation used when Kafka publishing is disabled.
type NoopManager struct{}

// NewNoopManager creates a new no-op manager.
func NewNoopManager() *NoopManager {
	return &NoopManager{}
}

func (n *NoopManager) LogSpend(_ *SpendEvent) error { return nil }
func (n *NoopManager) IsEnabled() bool              { return false }
func (n *NoopManager) IsHealthy() bool              { return false }
func (n *NoopManager) Stats() Stats                 { return Stats{} }
func (n *NoopManager) Shutdown(_ context.Context) error {
	return nil
}

// ==================== DefaultManager ====================

// DefaultManager is the real implementation of Manager, backed by a Kafka producer Logger.
type DefaultManager struct {
	logger *Logger[*SpendEvent]
	log    *slog.Logger
}

// New creates a new Manager instance and starts the background producer.
// Never fails hard on broker unavailability: the client connects lazily and
// IsHealthy() reflects connectivity once probed, matching the "no
// kafka.is_required" decision — Kafka issues degrade the health flag, not
// startup or request processing.
func New(cfg *Config) (Manager, error) {
	cfg.ApplyDefaults()

	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	logger, err := NewLogger[*SpendEvent](cfg)
	if err != nil {
		return nil, err
	}
	logger.Start()

	m := &DefaultManager{
		logger: logger,
		log:    cfg.Logger,
	}

	cfg.Logger.Info("Kafka spend logger initialized",
		"brokers", cfg.Brokers,
		"topic", cfg.Topic,
		"log_queue_size", cfg.LogQueueSize,
	)

	return m, nil
}

func (m *DefaultManager) LogSpend(event *SpendEvent) error {
	if event == nil {
		return nil
	}
	return m.logger.Log(event)
}

func (m *DefaultManager) IsEnabled() bool { return true }

func (m *DefaultManager) IsHealthy() bool { return m.logger.IsHealthy() }

func (m *DefaultManager) Stats() Stats { return m.logger.Stats() }

func (m *DefaultManager) Shutdown(ctx context.Context) error {
	m.log.Info("Shutting down Kafka spend logger...")
	err := m.logger.Shutdown(ctx)
	m.log.Info("Kafka spend logger shutdown complete")
	return err
}

// ==================== RawBodyManager ====================

// RawBodyManager is the raw-body write-path interface. Structurally
// identical to Manager (same lifecycle: enabled/healthy/stats/shutdown), but
// kept as its own interface -- rather than a second type parameter on
// Manager -- so a caller holding just a Manager can't accidentally call
// LogRawBody, and vice versa; the two write-paths are independently
// enabled and genuinely optional in different ways (see
// docs/litellm-integration/kafka_spend_log.md).
type RawBodyManager interface {
	// LogRawBody queues a raw request/response body event for a failed
	// request. Returns an error only if the event could not be queued.
	LogRawBody(event *RawBodyEvent) error

	IsEnabled() bool
	IsHealthy() bool
	Stats() Stats
	Shutdown(ctx context.Context) error
}

// NoopRawBodyManager is a no-op implementation used when raw-body
// publishing is disabled (the default).
type NoopRawBodyManager struct{}

// NewNoopRawBodyManager creates a new no-op raw-body manager.
func NewNoopRawBodyManager() *NoopRawBodyManager {
	return &NoopRawBodyManager{}
}

func (n *NoopRawBodyManager) LogRawBody(_ *RawBodyEvent) error { return nil }
func (n *NoopRawBodyManager) IsEnabled() bool                  { return false }
func (n *NoopRawBodyManager) IsHealthy() bool                  { return false }
func (n *NoopRawBodyManager) Stats() Stats                     { return Stats{} }
func (n *NoopRawBodyManager) Shutdown(_ context.Context) error {
	return nil
}

// DefaultRawBodyManager is the real implementation of RawBodyManager.
type DefaultRawBodyManager struct {
	scopedBytes atomic.Int64
	logger      *Logger[*RawBodyEvent]
	log         *slog.Logger
}

// NewRawBody creates a new RawBodyManager instance and starts its
// background producer. cfg is a plain kafkalog.Config pointed at the
// raw-bodies topic (same brokers/TLS/SASL as the spend-log cfg is the
// common case, but that's the caller's choice, not enforced here).
func NewRawBody(cfg *Config) (RawBodyManager, error) {
	cfg.ApplyDefaults()

	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	logger, err := NewLogger[*RawBodyEvent](cfg)
	if err != nil {
		return nil, err
	}
	logger.Start()

	m := &DefaultRawBodyManager{
		logger: logger,
		log:    cfg.Logger,
	}

	cfg.Logger.Info("Kafka raw-body logger initialized",
		"brokers", cfg.Brokers,
		"topic", cfg.Topic,
		"log_queue_size", cfg.LogQueueSize,
	)

	return m, nil
}

const maxScopedBytes = 64 << 20

// ErrScopedBudget means the manager did not enqueue or retain the event.
var ErrScopedBudget = errors.New("scoped capture budget exhausted")

func (m *DefaultRawBodyManager) LogRawBody(event *RawBodyEvent) error {
	if event == nil {
		return nil
	}
	if event.ScopedBytes > 0 {
		n := int64(event.ScopedBytes)
		for {
			used := m.scopedBytes.Load()
			if n > maxScopedBytes-used {
				return ErrScopedBudget
			}
			if m.scopedBytes.CompareAndSwap(used, used+n) {
				break
			}
		}
		event.owner = m
	}
	if err := m.logger.Log(event); err != nil {
		releaseScoped(event)
		return err
	}
	return nil
}

// Ownership passes to the worker on enqueue. Retries (including DLQ)
// retain the charge until final delivery or permanent discard.
func releaseScoped[T Keyed](event T) {
	e, ok := any(event).(*RawBodyEvent)
	if !ok || e == nil || e.owner == nil {
		return
	}
	e.RequestBody = ""
	e.owner.scopedBytes.Add(-int64(e.ScopedBytes))
	e.owner = nil
}

func (m *DefaultRawBodyManager) IsEnabled() bool { return true }

func (m *DefaultRawBodyManager) IsHealthy() bool { return m.logger.IsHealthy() }

func (m *DefaultRawBodyManager) Stats() Stats { return m.logger.Stats() }

func (m *DefaultRawBodyManager) Shutdown(ctx context.Context) error {
	m.log.Info("Shutting down Kafka raw-body logger...")
	err := m.logger.Shutdown(ctx)
	m.log.Info("Kafka raw-body logger shutdown complete")
	return err
}

// ==================== RouterResponseManager ====================

// RouterResponseManager is the router-response write-path interface: what
// the router answered to the client, published to its own topic. Same
// lifecycle as the other managers, and kept as its own interface for the
// same reason RawBodyManager is one (a caller holding a Manager cannot
// accidentally publish a response body).
type RouterResponseManager interface {
	// LogRouterResponse queues a router-response event. Returns an error
	// only if the event could not be queued.
	LogRouterResponse(event *RouterResponseEvent) error

	IsEnabled() bool
	IsHealthy() bool
	Stats() Stats
	Shutdown(ctx context.Context) error
}

// NoopRouterResponseManager is a no-op implementation used when the
// router-response publishing is disabled (the default).
type NoopRouterResponseManager struct{}

// NewNoopRouterResponseManager creates a new no-op router-response manager.
func NewNoopRouterResponseManager() *NoopRouterResponseManager {
	return &NoopRouterResponseManager{}
}

func (n *NoopRouterResponseManager) LogRouterResponse(_ *RouterResponseEvent) error { return nil }
func (n *NoopRouterResponseManager) IsEnabled() bool                                { return false }
func (n *NoopRouterResponseManager) IsHealthy() bool                                { return false }
func (n *NoopRouterResponseManager) Stats() Stats                                   { return Stats{} }
func (n *NoopRouterResponseManager) Shutdown(_ context.Context) error               { return nil }

// DefaultRouterResponseManager is the real implementation of
// RouterResponseManager.
type DefaultRouterResponseManager struct {
	logger *Logger[*RouterResponseEvent]
	log    *slog.Logger
}

// NewRouterResponse creates a new RouterResponseManager instance and starts
// its background producer. cfg is a plain kafkalog.Config pointed at the
// router-responses topic (same brokers/TLS/SASL as the spend-log cfg is the
// common case, but that's the caller's choice, not enforced here).
func NewRouterResponse(cfg *Config) (RouterResponseManager, error) {
	cfg.ApplyDefaults()

	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	logger, err := NewLogger[*RouterResponseEvent](cfg)
	if err != nil {
		return nil, err
	}
	logger.Start()

	m := &DefaultRouterResponseManager{
		logger: logger,
		log:    cfg.Logger,
	}

	cfg.Logger.Info("Kafka router-response logger initialized",
		"brokers", cfg.Brokers,
		"topic", cfg.Topic,
		"log_queue_size", cfg.LogQueueSize,
	)

	return m, nil
}

func (m *DefaultRouterResponseManager) LogRouterResponse(event *RouterResponseEvent) error {
	if event == nil {
		return nil
	}
	return m.logger.Log(event)
}

func (m *DefaultRouterResponseManager) IsEnabled() bool { return true }

func (m *DefaultRouterResponseManager) IsHealthy() bool { return m.logger.IsHealthy() }

func (m *DefaultRouterResponseManager) Stats() Stats { return m.logger.Stats() }

func (m *DefaultRouterResponseManager) Shutdown(ctx context.Context) error {
	m.log.Info("Shutting down Kafka router-response logger...")
	err := m.logger.Shutdown(ctx)
	m.log.Info("Kafka router-response logger shutdown complete")
	return err
}

// ==================== Compile-time interface checks ====================

var _ Manager = (*DefaultManager)(nil)
var _ Manager = (*NoopManager)(nil)
var _ RawBodyManager = (*DefaultRawBodyManager)(nil)
var _ RawBodyManager = (*NoopRawBodyManager)(nil)
