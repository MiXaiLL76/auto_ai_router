package proxy

// Cluster-wide realtime session counters.
//
// A realtime session cap is only a cap on the provider account and on the
// spend pipeline if every replica counts against the same number: six pods
// with a per-process cap of 50 admit 300 sessions, and six pods with a
// per-credential cap of 10 admit 60 on an account whose provider quota may be
// 20. The counters therefore live in Redis (the same Valkey the router uses
// for budget reservations and session bindings) when one is configured, and
// every member is a short lease: a pod that dies leaves its slots behind only
// until the lease expires, and a live session refreshes its lease on the ping
// tick.
//
// Redis is an optimisation and a cluster-wide limit, not a hard dependency:
// a Redis error degrades admission to the in-process counters. The process
// cap falls back to DefaultRealtimeLocalFallbackLimit (or the configured cap
// if lower), so a Redis outage cannot multiply the total session count by the
// replica count; the per-key and per-credential caps become per-process for
// the duration of the outage (they are bounded by that process cap).

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/valkey-io/valkey-go"
)

const (
	// realtimeClusterLeaseTTL is how long a slot survives without a refresh.
	// A live session refreshes it every realtimePingInterval (30s), so a
	// crashed pod frees its slots within 90s.
	realtimeClusterLeaseTTL = 90 * time.Second
	// realtimeClusterCommandTimeout bounds one Redis call on the session
	// admission path. Admission happens once per session, not per request,
	// but a hung Redis must not hold the WebSocket upgrade indefinitely.
	realtimeClusterCommandTimeout = time.Second
)

// luaRealtimeAcquireGlobalAndKey atomically admits a session against the
// cluster-wide cap and, when enabled, the per-key cap. The member is added to
// both only when both admit it.
//
// KEYS[1] = global zset, KEYS[2] = key zset
// ARGV[1] = member, ARGV[2] = lease ttl ms, ARGV[3] = global limit,
// ARGV[4] = key limit, ARGV[5] = key enabled ("1"/"0")
// Returns 0 admitted, 1 key limit, 2 global limit.
const luaRealtimeAcquireGlobalAndKey = `
local global_key = KEYS[1]
local key_key = KEYS[2]
local member = ARGV[1]
local ttl = tonumber(ARGV[2])
local global_limit = tonumber(ARGV[3])
local key_limit = tonumber(ARGV[4])
local key_enabled = ARGV[5] == '1' and key_limit > 0
local global_enabled = global_limit > 0

local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)

if key_enabled then
  redis.call('ZREMRANGEBYSCORE', key_key, '-inf', now)
  if redis.call('ZCARD', key_key) >= key_limit then
    return 1
  end
end
if global_enabled then
  redis.call('ZREMRANGEBYSCORE', global_key, '-inf', now)
  if redis.call('ZCARD', global_key) >= global_limit then
    return 2
  end
end
if key_enabled then
  redis.call('ZADD', key_key, now + ttl, member)
  redis.call('PEXPIRE', key_key, ttl * 2)
end
if global_enabled then
  redis.call('ZADD', global_key, now + ttl, member)
  redis.call('PEXPIRE', global_key, ttl * 2)
end
return 0
`

// luaRealtimeAcquireUpstream admits a session against one credential's
// cluster-wide cap.
//
// KEYS[1] = credential zset
// ARGV[1] = member, ARGV[2] = lease ttl ms, ARGV[3] = limit
// Returns 1 admitted, 0 at the limit.
const luaRealtimeAcquireUpstream = `
local key = KEYS[1]
local member = ARGV[1]
local ttl = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
if limit <= 0 then return 1 end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', key, '-inf', now)
if redis.call('ZCARD', key) >= limit then
  return 0
end
redis.call('ZADD', key, now + ttl, member)
redis.call('PEXPIRE', key, ttl * 2)
return 1
`

// luaRealtimeRelease removes a member from every key it may hold.
// KEYS are the zsets, ARGV[1] is the member.
const luaRealtimeRelease = `
for i = 1, #KEYS do
  redis.call('ZREM', KEYS[i], ARGV[1])
end
return 1
`

// luaRealtimeRefresh extends the lease of a member that is still present.
// A key the member never held is left alone (ZSCORE is nil), so one refresh
// call can cover global, key and credential slots.
// KEYS are the zsets, ARGV[1] = member, ARGV[2] = lease ttl ms.
const luaRealtimeRefresh = `
local member = ARGV[1]
local ttl = tonumber(ARGV[2])
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local refreshed = 0
for i = 1, #KEYS do
  if redis.call('ZSCORE', KEYS[i], member) then
    redis.call('ZADD', KEYS[i], now + ttl, member)
    redis.call('PEXPIRE', KEYS[i], ttl * 2)
    refreshed = refreshed + 1
  end
end
return refreshed
`

var (
	scriptRealtimeAcquireGlobalAndKey = valkey.NewLuaScript(luaRealtimeAcquireGlobalAndKey)
	scriptRealtimeAcquireUpstream     = valkey.NewLuaScript(luaRealtimeAcquireUpstream)
	scriptRealtimeRelease             = valkey.NewLuaScript(luaRealtimeRelease)
	scriptRealtimeRefresh             = valkey.NewLuaScript(luaRealtimeRefresh)
)

// realtimeClusterStore is the cluster-wide admission counter. It is an
// interface so a test can share a fake between two Proxy instances (two
// replicas) or make it fail and exercise the local fallback.
type realtimeClusterStore interface {
	// acquireGlobalAndKey returns "" when the session is admitted, or one of
	// realtimeOutcomeKeyLimit / realtimeOutcomeGlobalLimit.
	acquireGlobalAndKey(ctx context.Context, member, keyID string, keyLimit, globalLimit int) (string, error)
	releaseGlobalAndKey(ctx context.Context, member, keyID string) error
	acquireCredential(ctx context.Context, member, credential string, limit int) (bool, error)
	releaseCredential(ctx context.Context, member, credential string) error
	// refresh extends the lease of every slot the member still holds.
	refresh(ctx context.Context, member, keyID, credential string) error
}

type valkeyRealtimeClusterStore struct {
	client valkey.Client
	prefix string
	ttl    time.Duration
}

// realtimeClusterKeyNamespace wraps the whole namespace in a Redis hash tag so
// that the global, per-key and per-credential zsets of one router land in the
// same hash slot: the admission, release and refresh scripts touch several of
// them in one EVAL, and valkey-go rejects a multi-key EVAL whose keys hash to
// different slots (enforced even on a single-node deployment). The rate-limit
// backend uses the same trick (ratelimit.RedisBackend.hashTag). Admission is
// once per session, so concentrating the realtime keys in one slot is cheap.
func realtimeClusterKeyNamespace(prefix string) string {
	if prefix == "" {
		prefix = "air:realtime:"
	}
	if strings.HasPrefix(prefix, "{") {
		return prefix
	}
	return "{" + prefix + "}"
}

func newValkeyRealtimeClusterStore(client valkey.Client, prefix string, ttl time.Duration) *valkeyRealtimeClusterStore {
	if ttl <= 0 {
		ttl = realtimeClusterLeaseTTL
	}
	return &valkeyRealtimeClusterStore{
		client: client,
		prefix: realtimeClusterKeyNamespace(prefix),
		ttl:    ttl,
	}
}

func (s *valkeyRealtimeClusterStore) globalKey() string { return s.prefix + "global" }
func (s *valkeyRealtimeClusterStore) keyKey(keyID string) string {
	return s.prefix + "key:" + keyID
}
func (s *valkeyRealtimeClusterStore) credentialKey(credential string) string {
	return s.prefix + "cred:" + credential
}

func (s *valkeyRealtimeClusterStore) commandContext(parent context.Context) (context.Context, context.CancelFunc) {
	if parent == nil {
		parent = context.Background()
	}
	if deadline, ok := parent.Deadline(); ok && time.Until(deadline) <= realtimeClusterCommandTimeout {
		return parent, func() {}
	}
	return context.WithTimeout(parent, realtimeClusterCommandTimeout)
}

func (s *valkeyRealtimeClusterStore) acquireGlobalAndKey(
	ctx context.Context,
	member, keyID string,
	keyLimit, globalLimit int,
) (string, error) {
	cmdCtx, cancel := s.commandContext(ctx)
	defer cancel()
	keyEnabled := "0"
	if keyID != "" && keyLimit > 0 {
		keyEnabled = "1"
	}
	result, err := scriptRealtimeAcquireGlobalAndKey.Exec(cmdCtx, s.client,
		[]string{s.globalKey(), s.keyKey(keyID)},
		[]string{
			member,
			fmt.Sprintf("%d", s.ttl.Milliseconds()),
			fmt.Sprintf("%d", globalLimit),
			fmt.Sprintf("%d", keyLimit),
			keyEnabled,
		}).ToInt64()
	if err != nil {
		return "", err
	}
	switch result {
	case 0:
		return "", nil
	case 1:
		return realtimeOutcomeKeyLimit, nil
	case 2:
		return realtimeOutcomeGlobalLimit, nil
	default:
		return "", fmt.Errorf("unexpected realtime admission result %d", result)
	}
}

func (s *valkeyRealtimeClusterStore) releaseGlobalAndKey(ctx context.Context, member, keyID string) error {
	cmdCtx, cancel := s.commandContext(ctx)
	defer cancel()
	keys := []string{s.globalKey()}
	if keyID != "" {
		keys = append(keys, s.keyKey(keyID))
	}
	return scriptRealtimeRelease.Exec(cmdCtx, s.client, keys, []string{member}).Error()
}

func (s *valkeyRealtimeClusterStore) acquireCredential(ctx context.Context, member, credential string, limit int) (bool, error) {
	if limit <= 0 {
		return true, nil
	}
	cmdCtx, cancel := s.commandContext(ctx)
	defer cancel()
	result, err := scriptRealtimeAcquireUpstream.Exec(cmdCtx, s.client,
		[]string{s.credentialKey(credential)},
		[]string{member, fmt.Sprintf("%d", s.ttl.Milliseconds()), fmt.Sprintf("%d", limit)}).ToInt64()
	if err != nil {
		return false, err
	}
	return result == 1, nil
}

func (s *valkeyRealtimeClusterStore) releaseCredential(ctx context.Context, member, credential string) error {
	cmdCtx, cancel := s.commandContext(ctx)
	defer cancel()
	return scriptRealtimeRelease.Exec(cmdCtx, s.client,
		[]string{s.credentialKey(credential)}, []string{member}).Error()
}

func (s *valkeyRealtimeClusterStore) refresh(ctx context.Context, member, keyID, credential string) error {
	cmdCtx, cancel := s.commandContext(ctx)
	defer cancel()
	keys := []string{s.globalKey()}
	if keyID != "" {
		keys = append(keys, s.keyKey(keyID))
	}
	if credential != "" {
		keys = append(keys, s.credentialKey(credential))
	}
	return scriptRealtimeRefresh.Exec(cmdCtx, s.client, keys,
		[]string{member, fmt.Sprintf("%d", s.ttl.Milliseconds())}).Error()
}
