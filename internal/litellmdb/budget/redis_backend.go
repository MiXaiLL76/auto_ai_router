package budget

import (
	"context"
	"strconv"
	"time"

	"github.com/valkey-io/valkey-go"
)

// commandTimeout caps a single Redis command when the parent context has no
// tighter deadline.
const commandTimeout = 3 * time.Second

// luaTryReserve atomically seeds the counter from db_spend (only when the key is
// absent), checks the new total against max_budget, and only then adds est_cost.
// max_budget < 0 means unlimited (always allowed, spend still tracked).
// Returns 1 if allowed, 0 if rejected.
//
// The decision is made before the increment, so a rejected reservation never
// touches the counter. Incrementing and rolling back leaves a float residue
// (0.99 + 10 - 10 is not 0.99), and that residue made a later reservation of
// exactly the remaining budget read as over it.
//
// The TTL is refreshed only for an accepted reservation. A rejected one is left
// with the TTL it already had: refreshing it would let a client that keeps
// retrying over budget keep a stale counter alive indefinitely, and a counter
// that never expires never reseeds from the DB spend.
const luaTryReserve = `
local key = KEYS[1]
local db_spend = tonumber(ARGV[1])
local est_cost = tonumber(ARGV[2])
local max_budget = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])
local seeded = redis.call('EXISTS', key) == 1
if not seeded then
  redis.call('SET', key, db_spend)
end
local current = tonumber(redis.call('GET', key))
if max_budget >= 0 and current + est_cost > max_budget then
  if not seeded then
    redis.call('DEL', key)
  end
  return 0
end
redis.call('INCRBYFLOAT', key, est_cost)
redis.call('EXPIRE', key, ttl)
return 1
`

// luaReconcileOnce applies delta at most once per (entity, operation): KEYS[2]
// remembers the operations this entity has already accepted, so a retry of a
// decrement whose reply was lost is a no-op instead of a second subtraction.
// Returns 1 when applied, 0 when the operation was already there.
//
// The marker lives as long as a reservation counter can (10x the TTL), so an
// operation cannot be replayed after its marker expired while the counter it
// adjusted is still alive.
const luaReconcileOnce = `
local key = KEYS[1]
local ops = KEYS[2]
local delta = ARGV[1]
local ttl = tonumber(ARGV[2])
local marker_ttl = tonumber(ARGV[3])
local op = ARGV[4]
if redis.call('SISMEMBER', ops, op) == 1 then
  return 0
end
local applied = redis.call('INCRBYFLOAT', key, delta)
redis.call('EXPIRE', key, ttl)
redis.call('SADD', ops, op)
redis.call('EXPIRE', ops, marker_ttl)
if tonumber(applied) < 0 then
  -- A counter below zero means this decrement outlived the reservation it
  -- belonged to: clamp it back to zero rather than credit the account.
  redis.call('SET', key, 0)
  redis.call('EXPIRE', key, ttl)
end
return 1
`

// scriptTryReserve runs luaTryReserve via EVALSHA, falling back to EVAL on NOSCRIPT.
var scriptTryReserve = valkey.NewLuaScript(luaTryReserve)

// scriptReconcileOnce runs luaReconcileOnce via EVALSHA, falling back to EVAL on NOSCRIPT.
var scriptReconcileOnce = valkey.NewLuaScript(luaReconcileOnce)

// redisReserveBackend implements reserveBackend directly against Redis/Valkey:
// every TryReserve/Reconcile is one synchronous round trip (Lua-atomic).
type redisReserveBackend struct {
	client    valkey.Client
	keyPrefix string
	ttl       time.Duration
}

func newRedisReserveBackend(client valkey.Client, keyPrefix string, ttl time.Duration) *redisReserveBackend {
	return &redisReserveBackend{client: client, keyPrefix: keyPrefix, ttl: ttl}
}

func (b *redisReserveBackend) key(entity string) string { return b.keyPrefix + entity }

func (b *redisReserveBackend) cmdCtx(parent context.Context) (context.Context, context.CancelFunc) {
	if d, ok := parent.Deadline(); ok && time.Until(d) <= commandTimeout {
		return parent, func() {}
	}
	return context.WithTimeout(parent, commandTimeout)
}

func (b *redisReserveBackend) tryReserve(ctx context.Context, entity string, dbSpend, estimatedCost, maxBudget float64) (bool, error) {
	cmdCtx, cancel := b.cmdCtx(ctx)
	defer cancel()

	res, err := scriptTryReserve.Exec(cmdCtx, b.client,
		[]string{b.key(entity)},
		[]string{
			strconv.FormatFloat(dbSpend, 'f', -1, 64),
			strconv.FormatFloat(estimatedCost, 'f', -1, 64),
			strconv.FormatFloat(maxBudget, 'f', -1, 64),
			strconv.FormatInt(int64(b.ttl.Seconds()), 10),
		}).AsInt64()
	if err != nil {
		return false, err
	}
	return res == 1, nil
}

func (b *redisReserveBackend) reconcile(ctx context.Context, entity string, delta float64) error {
	return b.reconcileOnce(ctx, entity, delta, "")
}

// reconcileOnce applies delta at most once per operationID. An empty
// operationID keeps the plain, non-idempotent adjustment that TryReserve
// callers' final reconciliation has always used -- it runs once per request, on
// a context with its own deadline, and a retry there would double-count.
//
// The caller passes the same operationID on a retry of a failed call: that is
// how a decrement whose reply was lost after the server applied it stays a
// single subtraction.
func (b *redisReserveBackend) reconcileOnce(ctx context.Context, entity string, delta float64, operationID string) error {
	if operationID == "" {
		return b.reconcilePlain(ctx, entity, delta)
	}
	cmdCtx, cancel := b.cmdCtx(ctx)
	defer cancel()

	// A marker set may live as long as the counter it guards: a per-operation
	// member is small, and the set expires on its own once the entity is idle.
	markerTTL := max(int64(b.ttl.Seconds())*10, markerMinTTLSeconds)
	_, err := scriptReconcileOnce.Exec(cmdCtx, b.client,
		[]string{b.key(entity), b.opsKey(entity)},
		[]string{
			strconv.FormatFloat(delta, 'f', -1, 64),
			strconv.FormatInt(int64(b.ttl.Seconds()), 10),
			strconv.FormatInt(markerTTL, 10),
			operationID,
		}).AsInt64()
	return err
}

// markerMinTTLSeconds keeps a per-operation marker alive well past any single
// request's retry window, even with a very short reservation TTL.
const markerMinTTLSeconds = 600

// opsKey holds the operation IDs already applied to entity's counter.
func (b *redisReserveBackend) opsKey(entity string) string { return b.key(entity) + ":ops" }

func (b *redisReserveBackend) reconcilePlain(ctx context.Context, entity string, delta float64) error {
	cmdCtx, cancel := b.cmdCtx(ctx)
	defer cancel()

	key := b.key(entity)
	if err := b.client.Do(cmdCtx, b.client.B().Incrbyfloat().
		Key(key).
		Increment(delta).
		Build()).Error(); err != nil {
		return err
	}
	// Best-effort TTL refresh; a stale TTL is harmless (the key just expires and
	// reseeds from DB on next use), so an error here is not propagated.
	_ = b.client.Do(cmdCtx, b.client.B().Expire().
		Key(key).
		Seconds(int64(b.ttl.Seconds())).
		Build()).Error()
	return nil
}
