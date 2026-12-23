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
// The comparison is decimal, matching how INCRBYFLOAT stores the counter: Lua
// numbers are doubles, so 0.1 + 0.2 would read as more than a 0.3 budget while
// Redis itself would hold exactly 0.3. Both sides are scaled by 1e12 and rounded
// to integers -- far below the precision of any real budget figure, far above
// the residue a double accumulates over one addition.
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
local scale = 1000000000000
local function scaled(value)
  return math.floor(value * scale + 0.5)
end
local seeded = redis.call('EXISTS', key) == 1
if not seeded then
  redis.call('SET', key, db_spend)
end
local current = tonumber(redis.call('GET', key))
if max_budget >= 0 and scaled(current) + scaled(est_cost) > scaled(max_budget) then
  if not seeded then
    redis.call('DEL', key)
  end
  return 0
end
redis.call('INCRBYFLOAT', key, est_cost)
redis.call('EXPIRE', key, ttl)
return 1
`

// scriptTryReserve runs luaTryReserve via EVALSHA, falling back to EVAL on NOSCRIPT.
var scriptTryReserve = valkey.NewLuaScript(luaTryReserve)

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
