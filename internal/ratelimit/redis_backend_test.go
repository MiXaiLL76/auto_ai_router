package ratelimit

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockNetError implements net.Error for testing isTransientError.
type mockNetError struct {
	timeout bool
}

func (e *mockNetError) Error() string   { return fmt.Sprintf("mock net error (timeout=%v)", e.timeout) }
func (e *mockNetError) Timeout() bool   { return e.timeout }
func (e *mockNetError) Temporary() bool { return false }

// redisBackendForTest creates a real RedisBackend from VALKEY_ADDR env var,
// or skips the test if the variable is not set.
func redisBackendForTest(t *testing.T, prefix string) *RedisBackend {
	t.Helper()
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
	}
	cfg := config.RedisConfig{
		InitAddresses:     []string{addr},
		ForceSingleClient: true,
		KeyPrefix:         prefix,
		KeyTTL:            60,
	}
	b, err := NewRedisBackend(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { b.Close() })
	return b
}

// ── isTransientError ────────────────────────────────────────────────────────

func TestIsTransientError_nil(t *testing.T) {
	assert.False(t, isTransientError(nil))
}

func TestIsTransientError_EOF(t *testing.T) {
	assert.True(t, isTransientError(io.EOF))
}

func TestIsTransientError_contextCanceled(t *testing.T) {
	assert.False(t, isTransientError(context.Canceled))
}

func TestIsTransientError_deadlineExceeded(t *testing.T) {
	assert.False(t, isTransientError(context.DeadlineExceeded))
}

func TestIsTransientError_nonTimeoutNetError(t *testing.T) {
	// non-timeout net.Error → connection setup failure → safe to retry
	err := &mockNetError{timeout: false}
	assert.True(t, isTransientError(err))
}

func TestIsTransientError_timeoutNetError(t *testing.T) {
	// timeout net.Error → command may have already executed → not safe to retry
	err := &mockNetError{timeout: true}
	assert.False(t, isTransientError(err))
}

func TestIsTransientError_wrappedEOF(t *testing.T) {
	wrapped := fmt.Errorf("outer: %w", io.EOF)
	assert.True(t, isTransientError(wrapped))
}

func TestIsTransientError_wrappedContextCanceled(t *testing.T) {
	wrapped := fmt.Errorf("outer: %w", context.Canceled)
	assert.False(t, isTransientError(wrapped))
}

func TestIsTransientError_genericError(t *testing.T) {
	assert.False(t, isTransientError(errors.New("some other error")))
}

// ── cmdCtx ──────────────────────────────────────────────────────────────────

func TestCmdCtx_ZeroTimeout_ReturnsParent(t *testing.T) {
	b := &RedisBackend{commandTimeout: 0}
	parent := context.Background()
	ctx, cancel := b.cmdCtx(parent)
	defer cancel()

	_, hasDeadline := ctx.Deadline()
	assert.False(t, hasDeadline, "zero commandTimeout should not add a deadline")
}

func TestCmdCtx_WithTimeout_AddsDeadline(t *testing.T) {
	b := &RedisBackend{commandTimeout: 500 * time.Millisecond}
	ctx, cancel := b.cmdCtx(context.Background())
	defer cancel()

	deadline, ok := ctx.Deadline()
	assert.True(t, ok, "should have a deadline")
	remaining := time.Until(deadline)
	assert.Greater(t, remaining, time.Duration(0))
	assert.LessOrEqual(t, remaining, 500*time.Millisecond)
}

func TestCmdCtx_ParentDeadlineTighter_ReturnsParent(t *testing.T) {
	b := &RedisBackend{commandTimeout: 5 * time.Second}
	// parent deadline is 100ms — much tighter than commandTimeout
	parent, parentCancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer parentCancel()

	ctx, cancel := b.cmdCtx(parent)
	defer cancel()

	parentDeadline, _ := parent.Deadline()
	ctxDeadline, ok := ctx.Deadline()
	assert.True(t, ok)
	// The ctx deadline should equal the parent's (not commandTimeout's)
	assert.Equal(t, parentDeadline, ctxDeadline)
}

// ── key helpers ─────────────────────────────────────────────────────────────

func TestRedisBackend_WithSharedKeyPrefix(t *testing.T) {
	b := &RedisBackend{keyPrefix: "ru01", keyTTL: 60, commandTimeout: 2 * time.Second}
	c := b.WithSharedKeyPrefix("air-balancer:")

	assert.Equal(t, "air-balancer:rpm:{c:mycred}:m:mycred:mymodel", c.rpmKey("m:mycred:mymodel"))
	assert.Equal(t, "air-balancer:", c.KeyPrefix())
	assert.Equal(t, 60, c.keyTTL)
	assert.Equal(t, 2*time.Second, c.commandTimeout)
	// The original backend keeps its namespace and still deletes keys.
	assert.Equal(t, "ru01rpm:{c:mycred}:m:mycred:mymodel", b.rpmKey("m:mycred:mymodel"))
	assert.False(t, b.keepKeysOnDelete)
	// Shared counters are never deleted: with a nil client a real DEL would panic.
	assert.NotPanics(t, func() { c.deleteKey(context.Background(), "m:mycred:mymodel") })
}

// Two deployments with different key_prefix but the same balancer prefix must
// see each other's traffic for the same credential/model, and removing the
// model in one deployment must not wipe the other's usage.
func TestRedisBackend_Integration_WithSharedKeyPrefix(t *testing.T) {
	shared := fmt.Sprintf("test:balancer:%d:", time.Now().UnixNano())
	deployA := redisBackendForTest(t, "test:ru01:").WithSharedKeyPrefix(shared)
	deployB := redisBackendForTest(t, "test:ru02:").WithSharedKeyPrefix(shared)
	ctx := context.Background()
	key := "m:grant:claude-opus-4.6"
	cleanup := redisBackendForTest(t, shared)
	t.Cleanup(func() { cleanup.deleteKey(ctx, key) })

	require.True(t, deployA.tryAllowRPM(ctx, key, 4))
	require.True(t, deployA.tryAllowRPM(ctx, key, 4))
	assert.Equal(t, 2, deployB.currentRPM(ctx, key))

	require.True(t, deployB.tryAllowRPM(ctx, key, 4))
	require.True(t, deployB.tryAllowRPM(ctx, key, 4))
	assert.False(t, deployB.tryAllowRPM(ctx, key, 4), "joint limit of 4 must be reached across both deployments")

	deployA.deleteKey(ctx, key)
	assert.Equal(t, 4, deployB.currentRPM(ctx, key), "model removal in A must not reset B's usage")
}

func TestRedisBackend_KeyFunctions(t *testing.T) {
	b := &RedisBackend{keyPrefix: "rl:"}
	// Credential key: wrapped in hash tag for slot consistency.
	assert.Equal(t, "rl:rpm:{c:mycred}", b.rpmKey("c:mycred"))
	assert.Equal(t, "rl:tpmb:{c:mycred}", b.tpmKey("c:mycred"))
	// Model key: inherits credential's hash tag.
	assert.Equal(t, "rl:rpm:{c:mycred}:m:mycred:mymodel", b.rpmKey("m:mycred:mymodel"))
	assert.Equal(t, "rl:tpmb:{c:mycred}:m:mycred:mymodel", b.tpmKey("m:mycred:mymodel"))
	// Generic key: wrapped as-is.
	assert.Equal(t, "rl:rpm:{other}", b.rpmKey("other"))
}

func TestRedisBackend_KeyFunctions_EmptyPrefix(t *testing.T) {
	b := &RedisBackend{keyPrefix: ""}
	assert.Equal(t, "rpm:{c:mycred}", b.rpmKey("c:mycred"))
	assert.Equal(t, "tpmb:{c:mycred}", b.tpmKey("c:mycred"))
}

// ── constructors ────────────────────────────────────────────────────────────

func TestNewRedisBackendFromClientWithTTL(t *testing.T) {
	// nil client is fine for construction only
	b := NewRedisBackendFromClientWithTTL(nil, "prefix:", 90)
	assert.Equal(t, "prefix:", b.keyPrefix)
	assert.Equal(t, 90, b.keyTTL)
	assert.Equal(t, defaultCommandTimeout, b.commandTimeout)
}

func TestNewRedisBackendFromClient_DefaultTTL(t *testing.T) {
	b := NewRedisBackendFromClient(nil, "test:")
	assert.Equal(t, "test:", b.keyPrefix)
	assert.Equal(t, 120, b.keyTTL)
}

// ── setCurrentUsage no-op ───────────────────────────────────────────────────

func TestRedisBackend_SetCurrentUsage_IsNoOp(t *testing.T) {
	b := &RedisBackend{}
	// Should not panic; does nothing.
	b.setCurrentUsage(context.Background(), "any-key", 100, 5000)
}

// ── integration tests (require VALKEY_ADDR) ─────────────────────────────────

func TestRedisBackend_Integration_Ping(t *testing.T) {
	b := redisBackendForTest(t, "test:ping:")
	err := b.Ping(context.Background())
	assert.NoError(t, err)
}

func TestRedisBackend_Integration_Client(t *testing.T) {
	b := redisBackendForTest(t, "test:client:")
	assert.NotNil(t, b.Client())
}

func TestRedisBackend_Integration_TryAllowRPM_UnderLimit(t *testing.T) {
	b := redisBackendForTest(t, "test:rpm1:")
	ctx := context.Background()

	// limit=5, make 5 requests — all should pass
	for i := 0; i < 5; i++ {
		assert.True(t, b.tryAllowRPM(ctx, "cred1", 5), "request %d should be allowed", i+1)
	}
}

func TestRedisBackend_Integration_TryAllowRPM_OverLimit(t *testing.T) {
	b := redisBackendForTest(t, "test:rpm2:")
	ctx := context.Background()

	// fill up to limit=3
	for i := 0; i < 3; i++ {
		b.tryAllowRPM(ctx, "cred1", 3)
	}
	// 4th must be rejected
	assert.False(t, b.tryAllowRPM(ctx, "cred1", 3))
}

func TestRedisBackend_Integration_TryAllowRPM_Unlimited(t *testing.T) {
	b := redisBackendForTest(t, "test:rpm3:")
	ctx := context.Background()

	for i := 0; i < 200; i++ {
		assert.True(t, b.tryAllowRPM(ctx, "cred1", -1))
	}
}

func TestRedisBackend_Integration_CanAllowRPM_NoRecord(t *testing.T) {
	b := redisBackendForTest(t, "test:canrpm:")
	ctx := context.Background()

	// canAllowRPM should not record — RPM counter stays 0
	assert.True(t, b.canAllowRPM(ctx, "cred1", 2))
	assert.Equal(t, 0, b.currentRPM(ctx, "cred1"))

	// Actually record one
	b.tryAllowRPM(ctx, "cred1", 2)
	assert.Equal(t, 1, b.currentRPM(ctx, "cred1"))

	// canAllow still true (1 < 2)
	assert.True(t, b.canAllowRPM(ctx, "cred1", 2))
	// Record second
	b.tryAllowRPM(ctx, "cred1", 2)
	// Now at limit — canAllow false
	assert.False(t, b.canAllowRPM(ctx, "cred1", 2))
}

func TestRedisBackend_Integration_ConsumeTokens_And_CurrentTPM(t *testing.T) {
	b := redisBackendForTest(t, "test:tpm1:")
	ctx := context.Background()

	assert.Equal(t, 0, b.currentTPM(ctx, "cred1"))

	b.consumeTokens(ctx, "cred1", 500)
	assert.Equal(t, 500, b.currentTPM(ctx, "cred1"))

	b.consumeTokens(ctx, "cred1", 300)
	assert.Equal(t, 800, b.currentTPM(ctx, "cred1"))
}

func TestRedisBackend_Integration_CanAllowTPM_Unlimited(t *testing.T) {
	b := redisBackendForTest(t, "test:tpm2:")
	ctx := context.Background()

	// limit=-1 means unlimited
	b.consumeTokens(ctx, "cred1", 999999)
	assert.True(t, b.canAllowTPM(ctx, "cred1", -1))
}

func TestRedisBackend_Integration_CanAllowTPM_AtLimit(t *testing.T) {
	b := redisBackendForTest(t, "test:tpm3:")
	ctx := context.Background()

	b.consumeTokens(ctx, "cred1", 1000)
	assert.False(t, b.canAllowTPM(ctx, "cred1", 1000))
}

// Integration tests use real key prefixes matching production ("c:" for credentials,
// "m:credname:model" for models) so that hashTag() generates consistent slot assignments
// and multi-key EVAL does not panic.

func TestRedisBackend_Integration_TryAllowAll_AllPass(t *testing.T) {
	b := redisBackendForTest(t, "test:all1:")
	ctx := context.Background()

	// Use production-format keys: "c:" prefix for creds, "m:cred:model" for models.
	allowed, _ := b.tryAllowAll(ctx, "c:cred1", 10, 10000, "m:cred1:model1", 5, 5000)
	assert.True(t, allowed)
	// tryAllowAll and currentRPM use the same rpmKey() — counters must be visible.
	assert.Equal(t, 1, b.currentRPM(ctx, "c:cred1"), "cred RPM must be recorded")
	assert.Equal(t, 1, b.currentRPM(ctx, "m:cred1:model1"), "model RPM must be recorded")
}

func TestRedisBackend_Integration_TryAllowAll_CredRPMExhausted(t *testing.T) {
	b := redisBackendForTest(t, "test:all2:")
	ctx := context.Background()

	// Exhaust cred RPM using the same key that tryAllowAll will check.
	b.tryAllowRPM(ctx, "c:cred1", 2)
	b.tryAllowRPM(ctx, "c:cred1", 2)

	allowed, _ := b.tryAllowAll(ctx, "c:cred1", 2, -1, "m:cred1:model1", 10, -1)
	assert.False(t, allowed)
	// Model RPM must not have been recorded (check failed before record).
	assert.Equal(t, 0, b.currentRPM(ctx, "m:cred1:model1"))
}

func TestRedisBackend_Integration_TryAllowAll_ModelRPMExhausted(t *testing.T) {
	b := redisBackendForTest(t, "test:all3:")
	ctx := context.Background()

	// Exhaust model RPM using the same key that tryAllowAll will check.
	b.tryAllowRPM(ctx, "m:cred1:model1", 2)
	b.tryAllowRPM(ctx, "m:cred1:model1", 2)

	allowed, _ := b.tryAllowAll(ctx, "c:cred1", 10, -1, "m:cred1:model1", 2, -1)
	assert.False(t, allowed)
	// Cred RPM must NOT have been recorded (atomic check-and-record).
	assert.Equal(t, 0, b.currentRPM(ctx, "c:cred1"))
}

func TestRedisBackend_Integration_TryAllowAll_NoModel(t *testing.T) {
	b := redisBackendForTest(t, "test:all4:")
	ctx := context.Background()

	// Empty modelKey means no model checks.
	allowed, _ := b.tryAllowAll(ctx, "c:cred1", 10, -1, "", -1, -1)
	assert.True(t, allowed)
	assert.Equal(t, 1, b.currentRPM(ctx, "c:cred1"))
}

func TestRedisBackend_Integration_TryAllowAll_CredTPMExhausted(t *testing.T) {
	b := redisBackendForTest(t, "test:all5:")
	ctx := context.Background()

	// Fill cred TPM; consumeTokens and tryAllowAll share the same tpmKey().
	b.consumeTokens(ctx, "c:cred1", 1000)

	allowed, _ := b.tryAllowAll(ctx, "c:cred1", 10, 1000, "", -1, -1)
	assert.False(t, allowed, "cred TPM at limit must block")
	// RPM must not have been recorded.
	assert.Equal(t, 0, b.currentRPM(ctx, "c:cred1"))
}

func TestRedisBackend_Integration_TryAllowAll_ConsumeTokensVisible(t *testing.T) {
	b := redisBackendForTest(t, "test:all6:")
	ctx := context.Background()

	// consumeTokens and tryAllowAll must read/write the same TPM key.
	b.consumeTokens(ctx, "c:cred1", 500)
	assert.Equal(t, 500, b.currentTPM(ctx, "c:cred1"))

	// 500 < 1000 limit → allowed.
	allowed, _ := b.tryAllowAll(ctx, "c:cred1", 10, 1000, "", -1, -1)
	assert.True(t, allowed)

	// Consume remaining budget.
	b.consumeTokens(ctx, "c:cred1", 500)
	assert.Equal(t, 1000, b.currentTPM(ctx, "c:cred1"))

	// At limit → rejected.
	allowed, _ = b.tryAllowAll(ctx, "c:cred1", 10, 1000, "", -1, -1)
	assert.False(t, allowed)
}

func TestRedisBackend_Integration_CurrentRPM_Empty(t *testing.T) {
	b := redisBackendForTest(t, "test:curr1:")
	ctx := context.Background()
	assert.Equal(t, 0, b.currentRPM(ctx, "nonexistent"))
}

func TestRedisBackend_Integration_CurrentTPM_Empty(t *testing.T) {
	b := redisBackendForTest(t, "test:curr2:")
	ctx := context.Background()
	assert.Equal(t, 0, b.currentTPM(ctx, "nonexistent"))
}

func consumeTokensAt(t *testing.T, b *RedisBackend, key string, nowMs int64, tokens int) {
	t.Helper()
	err := scriptConsumeTokens.Exec(context.Background(), b.client,
		[]string{b.tpmKey(key)},
		[]string{
			strconv.FormatInt(nowMs, 10),
			strconv.FormatInt(tpmWindow.Milliseconds(), 10),
			strconv.Itoa(tokens),
			strconv.Itoa(b.keyTTL),
		}).Error()
	require.NoError(t, err)
}

func TestRedisBackend_Integration_TPMBucketsDropExpiredSeconds(t *testing.T) {
	b := redisBackendForTest(t, "test:tpmb1:")
	ctx := context.Background()
	key := fmt.Sprintf("cred-%d", time.Now().UnixNano())
	now := nowMS()

	consumeTokensAt(t, b, key, now-61_000, 500)
	consumeTokensAt(t, b, key, now-30_000, 20)
	consumeTokensAt(t, b, key, now, 7)

	assert.Equal(t, 27, b.currentTPM(ctx, key))
	assert.True(t, b.canAllowTPM(ctx, key, 28))
	assert.False(t, b.canAllowTPM(ctx, key, 27))
}

func TestRedisBackend_Integration_ConsumeTokensRetryCountedOnce(t *testing.T) {
	b := redisBackendForTest(t, "test:tpmb3:")
	ctx := context.Background()
	key := fmt.Sprintf("cred-%d", time.Now().UnixNano())
	opKey := b.tpmKey(key) + ":op:retry"
	args := []string{
		strconv.FormatInt(nowMS(), 10),
		strconv.FormatInt(tpmWindow.Milliseconds(), 10),
		"40",
		strconv.Itoa(b.keyTTL),
		strconv.Itoa(b.consumeDedupTTL()),
	}

	for i := 0; i < 2; i++ {
		require.NoError(t, scriptConsumeTokens.Exec(ctx, b.client, []string{b.tpmKey(key), opKey}, args).Error())
	}
	b.consumeTokens(ctx, key, 2)

	assert.Equal(t, 42, b.currentTPM(ctx, key))
}

func TestRedisBackend_Integration_TPMBucketsStayBounded(t *testing.T) {
	b := redisBackendForTest(t, "test:tpmb2:")
	ctx := context.Background()
	key := fmt.Sprintf("cred-%d", time.Now().UnixNano())
	now := nowMS()

	for s := int64(300); s >= 0; s-- {
		consumeTokensAt(t, b, key, now-s*1000, 1)
	}

	n, err := b.client.Do(ctx, b.client.B().Hlen().Key(b.tpmKey(key)).Build()).AsInt64()
	require.NoError(t, err)
	assert.LessOrEqual(t, n, int64(2*tpmWindow/time.Second)+1)

	total, err := scriptCurrentTPM.Exec(ctx, b.client,
		[]string{b.tpmKey(key)},
		[]string{strconv.FormatInt(now, 10), strconv.FormatInt(tpmWindow.Milliseconds(), 10)},
	).AsInt64()
	require.NoError(t, err)
	assert.Equal(t, int64(60), total)
}

func TestRedisBackend_Integration_ScriptsSurviveScriptFlush(t *testing.T) {
	b := redisBackendForTest(t, "test:evalsha1:")
	ctx := context.Background()
	key := fmt.Sprintf("cred-%d", time.Now().UnixNano())

	require.NoError(t, b.client.Do(ctx, b.client.B().ScriptFlush().Build()).Error())

	assert.True(t, b.tryAllowRPM(ctx, key, 2))
	assert.True(t, b.tryAllowRPM(ctx, key, 2))
	assert.False(t, b.tryAllowRPM(ctx, key, 2))
	b.consumeTokens(ctx, key, 7)
	assert.Equal(t, 2, b.currentRPM(ctx, key))
	assert.Equal(t, 7, b.currentTPM(ctx, key))
	allowed, _ := b.tryAllowAll(ctx, key+":c", -1, -1, key+":m", -1, -1)
	assert.True(t, allowed)
}

func TestRedisBackend_Integration_HotPathUsesEvalsha(t *testing.T) {
	b := redisBackendForTest(t, "test:evalsha2:")
	ctx := context.Background()
	key := fmt.Sprintf("cred-%d", time.Now().UnixNano())

	require.True(t, b.tryAllowRPM(ctx, key, -1))
	before := evalshaCalls(t, b)
	for i := 0; i < 3; i++ {
		require.True(t, b.tryAllowRPM(ctx, key, -1))
	}
	assert.GreaterOrEqual(t, evalshaCalls(t, b)-before, int64(3))
}

func evalshaCalls(t *testing.T, b *RedisBackend) int64 {
	t.Helper()
	info, err := b.client.Do(context.Background(), b.client.B().Info().Section("commandstats").Build()).ToString()
	require.NoError(t, err)
	for _, line := range strings.Split(info, "\n") {
		rest, ok := strings.CutPrefix(strings.TrimSpace(line), "cmdstat_evalsha:calls=")
		if !ok {
			continue
		}
		n, err := strconv.ParseInt(rest[:strings.IndexByte(rest, ',')], 10, 64)
		require.NoError(t, err)
		return n
	}
	return 0
}

// TestNewRedisBackend_Integration tests constructor with a real connection.
func TestNewRedisBackend_Integration(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
	}
	cfg := config.RedisConfig{
		InitAddresses:     []string{addr},
		ForceSingleClient: true,
		KeyPrefix:         "test:ctor:",
	}
	b, err := NewRedisBackend(cfg)
	require.NoError(t, err)
	defer b.Close()

	// defaults applied: KeyTTL=120, commandTimeout=defaultCommandTimeout
	assert.Equal(t, 120, b.keyTTL)
	assert.Equal(t, defaultCommandTimeout, b.commandTimeout)
}

func TestNewRedisBackend_Integration_CustomTTL(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
	}
	cfg := config.RedisConfig{
		InitAddresses:     []string{addr},
		ForceSingleClient: true,
		KeyTTL:            300,
		CommandTimeout:    2 * time.Second,
	}
	b, err := NewRedisBackend(cfg)
	require.NoError(t, err)
	defer b.Close()

	assert.Equal(t, 300, b.keyTTL)
	assert.Equal(t, 2*time.Second, b.commandTimeout)
}

// A review of PR #553 found that releasing a budget-rejected candidate's RPM
// slot removed the NEWEST entry in the sliding window (ZREVRANGE 0 0), not
// the one that caller actually recorded. Under concurrent requests on the
// same key that deletes another request's record. The release now takes the
// lease tryAllowAll returned (the exact ZSET member), so it removes exactly
// this caller's entry.
func TestRedisBackend_Integration_ReleaseRPMRemovesOnlyItsOwnRecord(t *testing.T) {
	b := redisBackendForTest(t, "test:release-own:"+t.TempDir()+":")
	ctx := context.Background()

	// Request A and request B both take a slot on the same credential.
	okA, leaseA := b.tryAllowAll(ctx, "c:cred1", 10, -1, "", -1, -1)
	require.True(t, okA)
	okB, leaseB := b.tryAllowAll(ctx, "c:cred1", 10, -1, "", -1, -1)
	require.True(t, okB)
	require.Equal(t, 2, b.currentRPM(ctx, "c:cred1"))

	// A decides not to use its slot and releases its lease. B's record must
	// survive and A's must be gone: assert on the exact ZSET members, not
	// just the count - both the old newest-entry release and the lease-based
	// one leave the count at 1, they only differ in WHOSE record was removed.
	b.releaseRPM(ctx, leaseA)
	members := b.rpmMembersForTest(t, "c:cred1")
	assert.NotContains(t, members, leaseA.credMember, "A's own record must be the one removed")
	assert.Contains(t, members, leaseB.credMember, "B's record must survive A's release")
	assert.Equal(t, 1, b.currentRPM(ctx, "c:cred1"))
}

// rpmMembersForTest returns the raw ZSET members currently in a credential's
// RPM key, so a test can assert which request's record was released.
func (b *RedisBackend) rpmMembersForTest(t *testing.T, credKey string) []string {
	t.Helper()
	res, err := b.client.Do(context.Background(), b.client.B().Zrange().Key(b.rpmKey(credKey)).Min("-inf").Max("+inf").Byscore().Build()).AsStrSlice()
	require.NoError(t, err)
	return res
}

// The same guarantee for the model-level RPM key: a candidate with a
// model-level limit records into two ZSETs, and the lease must cover both.
func TestRedisBackend_Integration_ReleaseRPMRemovesCredAndModelRecords(t *testing.T) {
	b := redisBackendForTest(t, "test:release-both:"+t.TempDir()+":")
	ctx := context.Background()

	ok, lease := b.tryAllowAll(ctx, "c:cred1", 10, -1, "m:cred1:model1", 10, -1)
	require.True(t, ok)
	require.Equal(t, 1, b.currentRPM(ctx, "c:cred1"))
	require.Equal(t, 1, b.currentRPM(ctx, "m:cred1:model1"))

	b.releaseRPM(ctx, lease)
	assert.Equal(t, 0, b.currentRPM(ctx, "c:cred1"))
	assert.Equal(t, 0, b.currentRPM(ctx, "m:cred1:model1"))
}

// Concurrent releases of DIFFERENT requests' leases on the same key must each
// remove only their own record: a "newest entry" release could strip a record
// another in-flight request is still relying on. Run many pairs and assert the
// window always keeps the records whose leases were NOT released.
func TestRedisBackend_Integration_ConcurrentReleaseKeepsOtherRequestsRecords(t *testing.T) {
	b := redisBackendForTest(t, "test:release-concurrent:"+t.TempDir()+":")
	ctx := context.Background()

	const total = 20
	leases := make([]RPMLease, 0, total)
	for i := 0; i < total; i++ {
		ok, lease := b.tryAllowAll(ctx, "c:cred1", 100, -1, "", -1, -1)
		require.True(t, ok)
		leases = append(leases, lease)
	}
	require.Equal(t, total, b.currentRPM(ctx, "c:cred1"))

	// Release the first half concurrently; the second half must survive.
	done := make(chan struct{}, total/2)
	for i := 0; i < total/2; i++ {
		go func(l RPMLease) {
			b.releaseRPM(ctx, l)
			done <- struct{}{}
		}(leases[i])
	}
	for i := 0; i < total/2; i++ {
		<-done
	}
	assert.Equal(t, total/2, b.currentRPM(ctx, "c:cred1"),
		"each release must remove exactly its own record, leaving the rest intact")
}
