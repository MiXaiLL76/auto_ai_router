package proxy

import (
	"context"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/valkey-io/valkey-go"
)

// defaultThoughtSignatureTTL is how long an issued thought signature stays
// mapped to the credential that issued it. A Gemini conversation may pause for
// hours between a tool call and the next turn; a day comfortably covers that
// while keeping the store bounded.
const defaultThoughtSignatureTTL = 24 * time.Hour

// thoughtSignatureStore remembers which credential issued a Gemini thought
// signature (keyed by the signature's hash). Unlike the session store it is
// always on: a signature refused by the wrong platform is a hard 400 that no
// session id can avoid.
type thoughtSignatureStore interface {
	Get(signatureKey string) (string, bool)
	Set(signatureKey, credentialName string)
	// SetMany records a batch of signature keys for one credential: one
	// batched round trip on Redis instead of one per signature, and a single
	// local write. Keys may be empty.
	SetMany(signatureKeys []string, credentialName string)
	Len() int
	StartCleanup(ctx context.Context, interval time.Duration)
}

type thoughtSignatureEntry struct {
	credentialName string
	lastAccess     time.Time
}

// localThoughtSignatureStore is the process-local signature -> credential map.
type localThoughtSignatureStore struct {
	mu      sync.Mutex
	entries map[string]*thoughtSignatureEntry
	ttl     time.Duration
	now     func() time.Time
}

func newLocalThoughtSignatureStore(ttl time.Duration) *localThoughtSignatureStore {
	if ttl <= 0 {
		ttl = defaultThoughtSignatureTTL
	}
	return &localThoughtSignatureStore{
		entries: make(map[string]*thoughtSignatureEntry),
		ttl:     ttl,
		now:     time.Now,
	}
}

func (s *localThoughtSignatureStore) Get(signatureKey string) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()

	entry, ok := s.entries[signatureKey]
	if !ok {
		return "", false
	}
	if s.now().Sub(entry.lastAccess) > s.ttl {
		delete(s.entries, signatureKey)
		return "", false
	}
	return entry.credentialName, true
}

func (s *localThoughtSignatureStore) Set(signatureKey, credentialName string) {
	if signatureKey == "" || credentialName == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.entries[signatureKey] = &thoughtSignatureEntry{
		credentialName: credentialName,
		lastAccess:     s.now(),
	}
}

func (s *localThoughtSignatureStore) SetMany(signatureKeys []string, credentialName string) {
	if credentialName == "" || len(signatureKeys) == 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	for _, key := range signatureKeys {
		if key == "" {
			continue
		}
		s.entries[key] = &thoughtSignatureEntry{credentialName: credentialName, lastAccess: now}
	}
}

func (s *localThoughtSignatureStore) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cleanupExpiredLocked(s.now())
	return len(s.entries)
}

func (s *localThoughtSignatureStore) StartCleanup(ctx context.Context, interval time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.mu.Lock()
			s.cleanupExpiredLocked(s.now())
			s.mu.Unlock()
		}
	}
}

func (s *localThoughtSignatureStore) cleanupExpiredLocked(now time.Time) {
	for key, entry := range s.entries {
		if now.Sub(entry.lastAccess) > s.ttl {
			delete(s.entries, key)
		}
	}
}

// redisThoughtSignatureStore shares signature -> credential bindings through
// Redis/Valkey (key "{prefix}thoughtsig:{key}", native PX TTL) and mirrors
// every write into a local store. After a Redis error it serves from the
// local copy for redisSessionRetryAfter before trying Redis again, the same
// degradation the session store uses.
type redisThoughtSignatureStore struct {
	kv        sessionKV
	keyPrefix string
	ttl       time.Duration
	local     *localThoughtSignatureStore
	logger    *slog.Logger
	now       func() time.Time
	retryAt   atomic.Int64
	degraded  atomic.Bool
}

func newRedisThoughtSignatureStore(client valkey.Client, keyPrefix string, ttl time.Duration, logger *slog.Logger) *redisThoughtSignatureStore {
	return newRedisThoughtSignatureStoreWithKV(valkeySessionKV{client: client}, keyPrefix, ttl, logger)
}

func newRedisThoughtSignatureStoreWithKV(kv sessionKV, keyPrefix string, ttl time.Duration, logger *slog.Logger) *redisThoughtSignatureStore {
	if ttl <= 0 {
		ttl = defaultThoughtSignatureTTL
	}
	return &redisThoughtSignatureStore{
		kv:        kv,
		keyPrefix: keyPrefix,
		ttl:       ttl,
		local:     newLocalThoughtSignatureStore(ttl),
		logger:    logger,
		now:       time.Now,
	}
}

// key is the Redis key of one signature: the signature is already a SHA-256
// hex string, so the key length is fixed and independent of the client's input.
func (s *redisThoughtSignatureStore) key(signatureKey string) string {
	return s.keyPrefix + "thoughtsig:" + signatureKey
}

func (s *redisThoughtSignatureStore) redisAvailable() bool {
	return s.now().UnixNano() >= s.retryAt.Load()
}

func (s *redisThoughtSignatureStore) fail(op string, err error) {
	s.retryAt.Store(s.now().Add(redisSessionRetryAfter).UnixNano())
	if s.degraded.CompareAndSwap(false, true) && s.logger != nil {
		s.logger.Warn("Thought-signature routing: Redis unavailable, using replica-local bindings",
			"operation", op, "error", err, "retry_after", redisSessionRetryAfter)
	}
}

func (s *redisThoughtSignatureStore) succeed() {
	if s.degraded.CompareAndSwap(true, false) && s.logger != nil {
		s.logger.Info("Thought-signature routing: Redis reachable again, bindings are shared")
	}
}

func (s *redisThoughtSignatureStore) Get(signatureKey string) (string, bool) {
	if !s.redisAvailable() {
		return s.local.Get(signatureKey)
	}
	ctx, cancel := context.WithTimeout(context.Background(), redisSessionCommandTimeout)
	defer cancel()
	cred, found, err := s.kv.Get(ctx, s.key(signatureKey))
	if err != nil {
		s.fail("get", err)
		return s.local.Get(signatureKey)
	}
	s.succeed()
	return cred, found
}

func (s *redisThoughtSignatureStore) Set(signatureKey, credentialName string) {
	s.SetMany([]string{signatureKey}, credentialName)
}

// SetMany mirrors the keys locally and writes them to Redis in one pipeline
// (a single round trip, one bounded timeout), so a response with many signed
// parts does not hold the request goroutine through one command per signature.
func (s *redisThoughtSignatureStore) SetMany(signatureKeys []string, credentialName string) {
	if credentialName == "" || len(signatureKeys) == 0 {
		return
	}
	s.local.SetMany(signatureKeys, credentialName)
	if !s.redisAvailable() {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), redisSessionCommandTimeout)
	defer cancel()
	if err := s.kv.SetMany(ctx, s.redisKeys(signatureKeys), credentialName, s.ttl); err != nil {
		s.fail("set", err)
		return
	}
	s.succeed()
}

// redisKeys maps signature keys to their Redis keys, dropping empty ones.
func (s *redisThoughtSignatureStore) redisKeys(signatureKeys []string) []string {
	keys := make([]string, 0, len(signatureKeys))
	for _, key := range signatureKeys {
		if key != "" {
			keys = append(keys, s.key(key))
		}
	}
	return keys
}

// Len reports the replica-local mirror only; the shared keyspace is not scanned.
func (s *redisThoughtSignatureStore) Len() int { return s.local.Len() }

func (s *redisThoughtSignatureStore) StartCleanup(ctx context.Context, interval time.Duration) {
	s.local.StartCleanup(ctx, interval)
}
