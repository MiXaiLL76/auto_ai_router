package ratelimit

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/valkey-io/valkey-go"
)

const (
	rpmWindow = 60 * time.Second
	tpmWindow = 60 * time.Second

	// maxRetries is the maximum number of extra attempts on transient network errors.
	maxRetries = 2

	// defaultCommandTimeout caps the duration of a single Redis command when no
	// tighter deadline already exists on the context.
	defaultCommandTimeout = 3 * time.Second
)

// Lua script: atomically check+record RPM in a ZSET sliding window.
// KEYS[1] = rpm key
// ARGV[1] = now (unix ms as string)
// ARGV[2] = window size in ms
// ARGV[3] = limit (-1 = unlimited)
// ARGV[4] = unique member id
// Returns 1 if allowed, 0 if rejected.
const luaTryAllowRPM = `
local key    = KEYS[1]
local now    = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit  = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if limit ~= -1 and count >= limit then
  return 0
end
redis.call('ZADD', key, now, member)
redis.call('EXPIRE', key, tonumber(ARGV[5]))
return 1
`

// Lua script: check RPM without recording.
const luaCanAllowRPM = `
local key    = KEYS[1]
local now    = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit  = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local count = redis.call('ZCARD', key)
if limit ~= -1 and count >= limit then
  return 0
end
return 1
`

// luaTPMWindowSum sums a TPM hash whose fields are unix seconds and values are
// token counts, counting only the seconds inside the window. The read costs
// O(window seconds) regardless of request rate.
const luaTPMWindowSum = `
local function tpm_window_sum(key, now_ms, window_ms)
  local sec = math.floor(now_ms / 1000)
  local oldest = sec - math.floor(window_ms / 1000)
  local h = redis.call('HGETALL', key)
  local total = 0
  for i = 1, #h, 2 do
    if tonumber(h[i]) > oldest then
      total = total + tonumber(h[i + 1])
    end
  end
  return total
end
`

// Lua script: check TPM (sum of token counts in window) without recording.
const luaCanAllowTPM = luaTPMWindowSum + `
local limit = tonumber(ARGV[3])
if limit == -1 then return 1 end
if tpm_window_sum(KEYS[1], tonumber(ARGV[1]), tonumber(ARGV[2])) >= limit then return 0 end
return 1
`

// Lua script: record token consumption into the current second's bucket.
// ARGV[3] = token count. Expired buckets are pruned once the hash holds more
// than two windows of seconds, which keeps it bounded without a read.
// KEYS[2] (optional) = per-call marker kept for ARGV[5] seconds, so a retry of
// a call that already ran is not counted twice.
//
//nolint:gosec // G101: false positive — Lua script text, not a credential
const luaConsumeTokens = `
if KEYS[2] and not redis.call('SET', KEYS[2], 1, 'NX', 'EX', tonumber(ARGV[5])) then
  return 0
end
local key    = KEYS[1]
local sec    = math.floor(tonumber(ARGV[1]) / 1000)
local span   = math.floor(tonumber(ARGV[2]) / 1000)
redis.call('HINCRBY', key, sec, ARGV[3])
if redis.call('HLEN', key) > 2 * span then
  for _, f in ipairs(redis.call('HKEYS', key)) do
    if tonumber(f) <= sec - span then redis.call('HDEL', key, f) end
  end
end
redis.call('EXPIRE', key, tonumber(ARGV[4]))
return 1
`

// Lua script: get current RPM count.
const luaCurrentRPM = `
local key    = KEYS[1]
local now    = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
return redis.call('ZCARD', key)
`

// Lua script: get current TPM sum.
const luaCurrentTPM = luaTPMWindowSum + `
return tpm_window_sum(KEYS[1], tonumber(ARGV[1]), tonumber(ARGV[2]))
`

// Lua script: atomic TryAllowAll — check cred RPM+TPM + optional model RPM+TPM,
// record cred+model RPM only if all checks pass.
//
// KEYS[1] = cred rpm key
// KEYS[2] = cred tpm key
// KEYS[3] = model rpm key (present only when model limits are configured)
// KEYS[4] = model tpm key (present only when model limits are configured)
// ARGV[1] = now ms
// ARGV[2] = window ms
// ARGV[3] = cred rpm limit
// ARGV[4] = cred tpm limit
// ARGV[5] = model rpm limit
// ARGV[6] = model tpm limit
// ARGV[7] = cred rpm member (uuid)
// ARGV[8] = model rpm member (uuid)
// ARGV[9] = ttl (seconds)
// Returns 1 allowed, 0 rejected.
const luaTryAllowAll = luaTPMWindowSum + `
local now    = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local ttl    = tonumber(ARGV[9])

local function check_rpm(key, limit)
  redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
  local count = redis.call('ZCARD', key)
  if limit ~= -1 and count >= limit then return false end
  return true
end

local function check_tpm(key, limit)
  if limit == -1 then return true end
  return tpm_window_sum(key, now, window) < limit
end

local function record_rpm(key, member)
  redis.call('ZADD', key, now, member)
  redis.call('EXPIRE', key, ttl)
end

-- Check all limits first.
if not check_rpm(KEYS[1], tonumber(ARGV[3])) then return 0 end
if not check_tpm(KEYS[2], tonumber(ARGV[4])) then return 0 end
if #KEYS >= 3 then
  if not check_rpm(KEYS[3], tonumber(ARGV[5])) then return 0 end
  if not check_tpm(KEYS[4], tonumber(ARGV[6])) then return 0 end
end

-- All passed — record RPM.
record_rpm(KEYS[1], ARGV[7])
if #KEYS >= 3 then
  record_rpm(KEYS[3], ARGV[8])
end
return 1
`

// Lua script: release (undo) exactly the RPM entry tryAllowAll recorded for a
// caller that then decided not to use the candidate (a retry candidate the
// balancer already selected and recorded, but a budget check rejected before
// any request was sent). The member is the uuid tryAllowAll generated and
// returned as the lease, so ZREM removes exactly this caller's record —
// never the newest entry in the ZSET, which under concurrent requests on the
// same key could belong to another request.
//
// KEYS[1] = cred rpm key
// KEYS[2] = model rpm key (optional — only included when the candidate has a
// model-level limit; absent otherwise)
// ARGV[1] = cred member (uuid)
// ARGV[2] = model member (uuid, empty when KEYS has no second key)
const luaReleaseRPM = `
redis.call('ZREM', KEYS[1], ARGV[1])
if #KEYS >= 2 and ARGV[2] ~= '' then
  redis.call('ZREM', KEYS[2], ARGV[2])
end
return 1
`

// Hot-path scripts go through EVALSHA and fall back to EVAL on NOSCRIPT.
var (
	scriptTryAllowRPM   = valkey.NewLuaScript(luaTryAllowRPM)
	scriptCanAllowRPM   = valkey.NewLuaScript(luaCanAllowRPM)
	scriptCanAllowTPM   = valkey.NewLuaScript(luaCanAllowTPM)
	scriptConsumeTokens = valkey.NewLuaScript(luaConsumeTokens)
	scriptCurrentRPM    = valkey.NewLuaScript(luaCurrentRPM)
	scriptCurrentTPM    = valkey.NewLuaScript(luaCurrentTPM)
	scriptTryAllowAll   = valkey.NewLuaScript(luaTryAllowAll)
	scriptReleaseRPM    = valkey.NewLuaScript(luaReleaseRPM)
)

// RedisBackend implements counterBackend using Valkey/Redis.
// It is exported so that the underlying valkey.Client can be reused by other
// packages (e.g. responsestore) via Client().
type RedisBackend struct {
	client         valkey.Client
	keyPrefix      string
	keyTTL         int           // seconds
	commandTimeout time.Duration // per-command deadline cap
	// keepKeysOnDelete is set for counters shared with other deployments:
	// deleteKey leaves them to expire via keyTTL instead of wiping usage
	// that other deployments recorded.
	keepKeysOnDelete bool
}

// NewValkeyClient creates a valkey.Client from RedisConfig.
// Callers that need to share one connection across multiple subsystems should
// call this once and pass the resulting client to each subsystem's constructor.
func NewValkeyClient(cfg config.RedisConfig) (valkey.Client, error) {
	opt := valkey.ClientOption{
		InitAddress:       cfg.InitAddresses,
		Username:          cfg.Username,
		Password:          cfg.Password,
		SelectDB:          cfg.SelectDB,
		ForceSingleClient: cfg.ForceSingleClient,
		ConnWriteTimeout:  cfg.ConnWriteTimeout,
		Dialer:            net.Dialer{Timeout: cfg.ConnectTimeout},
	}
	if cfg.TLSEnabled {
		opt.TLSConfig = &tls.Config{MinVersion: tls.VersionTLS12}
	}
	client, err := valkey.NewClient(opt)
	if err != nil {
		return nil, fmt.Errorf("redis: failed to create client: %w", err)
	}
	return client, nil
}

// NewRedisBackend creates a Redis/Valkey-backed counterBackend from config.
func NewRedisBackend(cfg config.RedisConfig) (*RedisBackend, error) {
	client, err := NewValkeyClient(cfg)
	if err != nil {
		return nil, err
	}
	keyTTL := cfg.KeyTTL
	if keyTTL == 0 {
		keyTTL = 120
	}
	cmdTimeout := cfg.CommandTimeout
	if cmdTimeout == 0 {
		cmdTimeout = defaultCommandTimeout
	}
	b := NewRedisBackendFromClientWithTTL(client, cfg.KeyPrefix, keyTTL)
	b.commandTimeout = cmdTimeout
	return b, nil
}

// NewRedisBackendFromClient wraps an existing valkey.Client with default TTL and command timeout.
// Useful when a single client is shared between rate limiting and other stores.
func NewRedisBackendFromClient(client valkey.Client, keyPrefix string) *RedisBackend {
	return NewRedisBackendFromClientWithTTL(client, keyPrefix, 120)
}

// NewRedisBackendFromClientWithTTL wraps an existing valkey.Client with custom TTL.
func NewRedisBackendFromClientWithTTL(client valkey.Client, keyPrefix string, keyTTL int) *RedisBackend {
	return &RedisBackend{
		client:         client,
		keyPrefix:      keyPrefix,
		keyTTL:         keyTTL,
		commandTimeout: defaultCommandTimeout,
	}
}

// Client returns the underlying valkey.Client so it can be shared with other components.
func (b *RedisBackend) Client() valkey.Client { return b.client }

// WithSharedKeyPrefix returns a backend for counters shared with other
// deployments: it reuses b's client, key TTL and command timeout, namespaces
// its keys under prefix, and never deletes keys (removing a model in one
// deployment must not wipe usage recorded by the others; idle keys expire via
// the key TTL). The copy does not own the client: close only the original.
func (b *RedisBackend) WithSharedKeyPrefix(prefix string) *RedisBackend {
	c := *b
	c.keyPrefix = prefix
	c.keepKeysOnDelete = true
	return &c
}

// KeyPrefix returns the namespace prepended to every key of this backend.
func (b *RedisBackend) KeyPrefix() string { return b.keyPrefix }

// Close shuts down the underlying Valkey client.
func (b *RedisBackend) Close() { b.client.Close() }

// Ping performs a health check on the Redis connection.
func (b *RedisBackend) Ping(ctx context.Context) error {
	return b.client.Do(ctx, b.client.B().Ping().Build()).Error()
}

func (b *RedisBackend) rpmKey(key string) string { return b.keyPrefix + "rpm:" + b.hashTag(key) }
func (b *RedisBackend) tpmKey(key string) string { return b.keyPrefix + "tpmb:" + b.hashTag(key) }

// hashTag wraps key in a Redis hash tag so that all keys for the same credential
// land in the same hash slot. This is required by valkey-go's multi-key EVAL slot
// validation (enforced even on single-node deployments).
//
// Credential keys ("c:foo")     → "{c:foo}"
// Model keys     ("m:foo:bar")  → "{c:foo}:m:foo:bar"  (inherits cred's slot)
// Other keys                    → "{key}"
func (b *RedisBackend) hashTag(key string) string {
	if strings.HasPrefix(key, "m:") {
		rest := key[2:] // "credname:modelname"
		if i := strings.IndexByte(rest, ':'); i != -1 {
			return "{c:" + rest[:i] + "}:" + key
		}
	}
	return "{" + key + "}"
}

func nowMS() int64 { return time.Now().UTC().UnixMilli() }

// cmdCtx returns a context bounded by b.commandTimeout when the parent has no
// tighter deadline. Always call the returned cancel function.
func (b *RedisBackend) cmdCtx(parent context.Context) (context.Context, context.CancelFunc) {
	if b.commandTimeout <= 0 {
		return parent, func() {}
	}
	if d, ok := parent.Deadline(); ok && time.Until(d) <= b.commandTimeout {
		return parent, func() {}
	}
	return context.WithTimeout(parent, b.commandTimeout)
}

// isTransientError returns true when the error indicates a recoverable network
// condition and retrying the operation is safe.
//
// Timeouts are NOT retried: a timed-out write may have already been committed
// on the server, so retrying could cause double-counting. Context cancellation
// means the caller has given up and should not be retried either.
func isTransientError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	// io.EOF: server closed the connection; safe to reconnect and retry.
	if errors.Is(err, io.EOF) {
		return true
	}
	// net.Error with Timeout() == true: read timed out, command may have executed.
	// net.Error with Timeout() == false: connection setup failed; safe to retry.
	var netErr net.Error
	if errors.As(err, &netErr) {
		return !netErr.Timeout()
	}
	return false
}

// doWithRetry executes fn, retrying up to maxRetries times on transient errors.
// Each attempt uses a per-command timeout via cmdCtx.
//
// The uuid member used by write operations (tryAllowRPM, tryAllowAll) is
// captured by the caller before invoking doWithRetry. Because Redis ZADD
// with the same member only updates its score, a retry after a silent success
// does not double-count the entry — the net effect is a single recorded event
// with the latest timestamp.
func (b *RedisBackend) doWithRetry(ctx context.Context, fn func(context.Context) (int64, error)) (int64, error) {
	var (
		res int64
		err error
	)
	for attempt := 0; attempt <= maxRetries; attempt++ {
		if attempt > 0 {
			backoff := time.Duration(attempt) * 20 * time.Millisecond
			select {
			case <-ctx.Done():
				return 0, ctx.Err()
			case <-time.After(backoff):
			}
		}
		cmdCtx, cancel := b.cmdCtx(ctx)
		res, err = fn(cmdCtx)
		cancel()
		if err == nil || !isTransientError(err) {
			return res, err
		}
	}
	return res, err
}

func (b *RedisBackend) tryAllowRPM(ctx context.Context, key string, limit int) bool {
	now := nowMS()
	member := uuid.New().String()
	res, err := b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return scriptTryAllowRPM.Exec(ctx, b.client,
			[]string{b.rpmKey(key)},
			[]string{
				fmt.Sprintf("%d", now),
				fmt.Sprintf("%d", rpmWindow.Milliseconds()),
				fmt.Sprintf("%d", limit),
				member,
				fmt.Sprintf("%d", b.keyTTL),
			}).AsInt64()
	})
	if err != nil {
		return false
	}
	return res == 1
}

func (b *RedisBackend) canAllowRPM(ctx context.Context, key string, limit int) bool {
	now := nowMS()
	res, err := b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return scriptCanAllowRPM.Exec(ctx, b.client,
			[]string{b.rpmKey(key)},
			[]string{
				fmt.Sprintf("%d", now),
				fmt.Sprintf("%d", rpmWindow.Milliseconds()),
				fmt.Sprintf("%d", limit),
			}).AsInt64()
	})
	if err != nil {
		return false
	}
	return res == 1
}

func (b *RedisBackend) canAllowTPM(ctx context.Context, key string, limit int) bool {
	if limit == -1 {
		return true
	}
	now := nowMS()
	res, err := b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return scriptCanAllowTPM.Exec(ctx, b.client,
			[]string{b.tpmKey(key)},
			[]string{
				fmt.Sprintf("%d", now),
				fmt.Sprintf("%d", tpmWindow.Milliseconds()),
				fmt.Sprintf("%d", limit),
			}).AsInt64()
	})
	if err != nil {
		return false
	}
	return res == 1
}

func (b *RedisBackend) consumeTokens(ctx context.Context, key string, tokenCount int) {
	now := nowMS()
	bucketKey := b.tpmKey(key)
	opKey := bucketKey + ":op:" + uuid.New().String()
	_, _ = b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return 0, scriptConsumeTokens.Exec(ctx, b.client,
			[]string{bucketKey, opKey},
			[]string{
				fmt.Sprintf("%d", now),
				fmt.Sprintf("%d", tpmWindow.Milliseconds()),
				fmt.Sprintf("%d", tokenCount),
				fmt.Sprintf("%d", b.keyTTL),
				fmt.Sprintf("%d", b.consumeDedupTTL()),
			}).Error()
	})
}

// consumeDedupTTL returns how long, in seconds, a consumeTokens marker must live to cover every retry.
func (b *RedisBackend) consumeDedupTTL() int {
	if b.commandTimeout <= 0 {
		return int(defaultContextTimeout / time.Second)
	}
	return int(time.Duration(maxRetries+1)*b.commandTimeout/time.Second) + 1
}

func (b *RedisBackend) currentRPM(ctx context.Context, key string) int {
	now := nowMS()
	res, err := b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return scriptCurrentRPM.Exec(ctx, b.client,
			[]string{b.rpmKey(key)},
			[]string{fmt.Sprintf("%d", now), fmt.Sprintf("%d", rpmWindow.Milliseconds())},
		).AsInt64()
	})
	if err != nil {
		return 0
	}
	return int(res)
}

func (b *RedisBackend) currentTPM(ctx context.Context, key string) int {
	now := nowMS()
	res, err := b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return scriptCurrentTPM.Exec(ctx, b.client,
			[]string{b.tpmKey(key)},
			[]string{fmt.Sprintf("%d", now), fmt.Sprintf("%d", tpmWindow.Milliseconds())},
		).AsInt64()
	})
	if err != nil {
		return 0
	}
	return int(res)
}

func (b *RedisBackend) tryAllowAll(
	ctx context.Context,
	credKey string, credRPM, credTPM int,
	modelKey string, modelRPM, modelTPM int,
) (bool, RPMLease) {
	now := nowMS()
	credMember := uuid.New().String()
	modelMember := uuid.New().String()

	credRPMKey := b.rpmKey(credKey)
	credTPMKey := b.tpmKey(credKey)

	keys := []string{credRPMKey, credTPMKey}
	if modelKey != "" {
		keys = append(keys, b.rpmKey(modelKey), b.tpmKey(modelKey))
	}
	args := []string{
		fmt.Sprintf("%d", now),
		fmt.Sprintf("%d", rpmWindow.Milliseconds()),
		fmt.Sprintf("%d", credRPM),
		fmt.Sprintf("%d", credTPM),
		fmt.Sprintf("%d", modelRPM),
		fmt.Sprintf("%d", modelTPM),
		credMember,
		modelMember,
		fmt.Sprintf("%d", b.keyTTL),
	}

	res, err := b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return scriptTryAllowAll.Exec(ctx, b.client, keys, args).AsInt64()
	})
	if err != nil || res != 1 {
		return false, RPMLease{}
	}
	lease := RPMLease{valid: true, credKey: credKey, modelKey: modelKey, credMember: credMember}
	if modelKey != "" {
		lease.modelMember = modelMember
	}
	return true, lease
}

// releaseRPM undoes exactly the RPM records lease identifies — see
// luaReleaseRPM's doc comment. Best effort: swallows errors the same way
// other release-style paths in this codebase do (budget_enforcement.go's
// releaseBudgetReservations), since a transient Redis error here must not
// fail the request that is already past the decision it is trying to undo
// bookkeeping for.
func (b *RedisBackend) releaseRPM(ctx context.Context, lease RPMLease) {
	if lease.IsZero() {
		return
	}
	keys := []string{b.rpmKey(lease.credKey)}
	args := []string{lease.credMember}
	if lease.modelKey != "" {
		keys = append(keys, b.rpmKey(lease.modelKey))
		args = append(args, lease.modelMember)
	}
	_, _ = b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
		return scriptReleaseRPM.Exec(ctx, b.client, keys, args).AsInt64()
	})
}

// batchCurrentStats returns [rpm, tpm] for each key in a single pipeline round-trip.
func (b *RedisBackend) batchCurrentStats(ctx context.Context, keys []string) map[string][2]int {
	out, _ := b.batchCurrentStatsErr(ctx, keys)
	return out
}

// batchCurrentStatsErr is like batchCurrentStats but also surfaces the first
// Redis command error encountered, for callers that need connectivity
// visibility (e.g. HybridBackend.doSync — see redis_todo.md item 3).
func (b *RedisBackend) batchCurrentStatsErr(ctx context.Context, keys []string) (map[string][2]int, error) {
	out, _, err := b.batchCurrentStatsFailed(ctx, keys)
	return out, err
}

// batchCurrentStatsFailed is like batchCurrentStatsErr but also reports which
// keys could not be read. Their entries in the returned map are zero, so
// callers that must tell "no usage" from "unknown" (HybridBackend.applySync)
// need this set.
func (b *RedisBackend) batchCurrentStatsFailed(ctx context.Context, keys []string) (map[string][2]int, map[string]bool, error) {
	if len(keys) == 0 {
		return nil, nil, nil
	}
	now := nowMS()
	nowStr := fmt.Sprintf("%d", now)
	windowStr := fmt.Sprintf("%d", rpmWindow.Milliseconds())

	cmds := make([]valkey.Completed, 0, len(keys)*2)
	for _, key := range keys {
		cmds = append(cmds,
			b.client.B().Eval().
				Script(luaCurrentRPM).Numkeys(1).
				Key(b.rpmKey(key)).Arg(nowStr).Arg(windowStr).
				Build(),
			b.client.B().Eval().
				Script(luaCurrentTPM).Numkeys(1).
				Key(b.tpmKey(key)).Arg(nowStr).Arg(windowStr).
				Build(),
		)
	}

	cmdCtx, cancel := b.cmdCtx(ctx)
	defer cancel()

	results := b.client.DoMulti(cmdCtx, cmds...)

	out := make(map[string][2]int, len(keys))
	var failed map[string]bool
	var firstErr error
	for i, key := range keys {
		var rpm, tpm int64
		v, rpmErr := results[i*2].AsInt64()
		if rpmErr == nil {
			rpm = v
		}
		v, tpmErr := results[i*2+1].AsInt64()
		if tpmErr == nil {
			tpm = v
		}
		if err := errors.Join(rpmErr, tpmErr); err != nil {
			if failed == nil {
				failed = make(map[string]bool)
			}
			failed[key] = true
			if firstErr == nil {
				firstErr = err
			}
		}
		out[key] = [2]int{int(rpm), int(tpm)}
	}
	return out, failed, firstErr
}

// setCurrentUsage is a no-op for the Redis backend: all replicas write to the
// shared Redis instance directly, so remote-sync is unnecessary.
func (b *RedisBackend) setCurrentUsage(_ context.Context, _ string, _, _ int) {}

func (b *RedisBackend) deleteKey(ctx context.Context, key string) {
	if b.keepKeysOnDelete {
		return
	}
	for _, redisKey := range []string{b.rpmKey(key), b.tpmKey(key)} {
		_, _ = b.doWithRetry(ctx, func(ctx context.Context) (int64, error) {
			return 0, b.client.Do(ctx, b.client.B().Del().Key(redisKey).Build()).Error()
		})
	}
}
