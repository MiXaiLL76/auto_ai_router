// Package budget tests exercise the Redis-backed reservation against a real
// Redis/Valkey (VALKEY_ADDR), mirroring internal/ratelimit's integration-test
// convention: seeding from the DB spend snapshot, atomic reject-and-rollback
// over budget, unlimited budgets, reconcile adjustments, and the nil-client
// no-op degradation are all covered end to end.
package budget

import (
	"context"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/valkey-io/valkey-go"
)

// reserverForTest builds a Reserver backed by a real Redis/Valkey from
// VALKEY_ADDR, mirroring internal/ratelimit's integration-test convention.
// Skips the test when the variable is unset.
func reserverForTest(t *testing.T, prefix string) *Reserver {
	t.Helper()
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
	}
	client, err := valkey.NewClient(valkey.ClientOption{
		InitAddress:       []string{addr},
		ForceSingleClient: true,
	})
	if err != nil {
		t.Fatalf("failed to create valkey client: %v", err)
	}
	t.Cleanup(client.Close)
	// Unique suffix: keys outlive the test (1m TTL), so reruns must not share them.
	return New(client, prefix+strconv.FormatInt(time.Now().UnixNano(), 10)+":", time.Minute)
}

func TestTryReserve_SeedsFromDBSpendAndAllows(t *testing.T) {
	r := reserverForTest(t, "test:budget:seed:")
	ctx := context.Background()
	entity := "token:seed"

	allowed, err := r.TryReserve(ctx, entity, 90, 5, 100)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if !allowed {
		t.Fatal("expected first reservation under budget to be allowed")
	}
}

func TestTryReserve_RejectsAndRollsBack(t *testing.T) {
	r := reserverForTest(t, "test:budget:reject:")
	ctx := context.Background()
	entity := "token:reject"

	allowed, err := r.TryReserve(ctx, entity, 99, 5, 100)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if allowed {
		t.Fatal("expected reservation over budget to be rejected")
	}
	allowed, err = r.TryReserve(ctx, entity, 99, 0.5, 100)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if !allowed {
		t.Fatal("expected cheap reservation after rollback to be allowed (rollback failed)")
	}
}

func TestTryReserve_UnlimitedAlwaysAllows(t *testing.T) {
	r := reserverForTest(t, "test:budget:unlimited:")
	allowed, err := r.TryReserve(context.Background(), "token:unlimited", 1e9, 1e9, -1)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if !allowed {
		t.Fatal("expected unlimited budget (max < 0) to always allow")
	}
}

func TestReconcile_AdjustsCounter(t *testing.T) {
	r := reserverForTest(t, "test:budget:reconcile:")
	ctx := context.Background()
	entity := "token:reconcile"
	allowed, err := r.TryReserve(ctx, entity, 50, 40, 100)
	if err != nil || !allowed {
		t.Fatalf("setup reservation failed: allowed=%v err=%v", allowed, err)
	}
	if err := r.Reconcile(ctx, entity, -30); err != nil {
		t.Fatalf("Reconcile error: %v", err)
	}
	allowed, err = r.TryReserve(ctx, entity, 50, 39, 100)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if !allowed {
		t.Fatal("expected room after reconcile reduced the counter")
	}
	if err := r.Reconcile(ctx, entity, 50); err != nil {
		t.Fatalf("Reconcile error: %v", err)
	}
	allowed, err = r.TryReserve(ctx, entity, 50, 1, 100)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if allowed {
		t.Fatal("expected rejection after reconcile pushed counter over budget")
	}
}

func TestNilReserver_NoOp(t *testing.T) {
	ctx := context.Background()
	var nilReserver *Reserver
	allowed, err := nilReserver.TryReserve(ctx, "e", 0, 1, 1)
	if err != nil || !allowed {
		t.Fatalf("nil Reserver TryReserve should be no-op allow: allowed=%v err=%v", allowed, err)
	}
	if err := nilReserver.Reconcile(ctx, "e", 1); err != nil {
		t.Fatalf("nil Reserver Reconcile should be no-op: %v", err)
	}
	rc := New(nil, "test:budget:nilclient:", time.Minute)
	allowed, err = rc.TryReserve(ctx, "e", 100, 100, 1)
	if err != nil || !allowed {
		t.Fatalf("nil-client Reserver TryReserve should be no-op allow: allowed=%v err=%v", allowed, err)
	}
	if err := rc.Reconcile(ctx, "e", 5); err != nil {
		t.Fatalf("nil-client Reserver Reconcile should be no-op: %v", err)
	}
}

// A rejected reservation must not refresh the counter's TTL: a client that keeps
// retrying over budget would otherwise keep a stale counter alive forever, and a
// counter that never expires never reseeds from the DB spend.
func TestTryReserve_RefusalDoesNotExtendTheTTL(t *testing.T) {
	r := reserverForTest(t, "test:budget:ttl:")
	ctx := context.Background()
	entity := "token:ttl"

	allowed, err := r.TryReserve(ctx, entity, 100, 1, 100)
	if err != nil || allowed {
		t.Fatalf("expected a refusal over budget, got allowed=%v err=%v", allowed, err)
	}
	backend := r.backend.(*redisReserveBackend)

	// Shorten the counter's life, then refuse again: the TTL must stay short.
	shorten := func(seconds int64) {
		t.Helper()
		if err := backend.client.Do(ctx, backend.client.B().Expire().
			Key(backend.key(entity)).Seconds(seconds).Build()).Error(); err != nil {
			t.Fatalf("failed to shorten the TTL: %v", err)
		}
	}
	ttl := func() time.Duration {
		t.Helper()
		d, err := backend.client.Do(ctx, backend.client.B().Ttl().Key(backend.key(entity)).Build()).AsInt64()
		if err != nil {
			t.Fatalf("failed to read the TTL: %v", err)
		}
		return time.Duration(d) * time.Second
	}

	shorten(3)
	before := ttl()
	for range 3 {
		allowed, err = r.TryReserve(ctx, entity, 100, 1, 100)
		if err != nil || allowed {
			t.Fatalf("expected a refusal over budget, got allowed=%v err=%v", allowed, err)
		}
		if after := ttl(); after > before {
			t.Fatalf("a rejected reservation extended the TTL: %v -> %v", before, after)
		}
	}
}

// 0.1 + 0.2 is 0.30000000000000004 as a double, but Redis holds exactly 0.3:
// a reservation that fills the budget precisely must be allowed, not refused.
func TestTryReserve_ExactFillWithDecimals(t *testing.T) {
	r := reserverForTest(t, "test:budget:decimal:")
	ctx := context.Background()
	entity := "token:decimal"

	allowed, err := r.TryReserve(ctx, entity, 0.1, 0.2, 0.3)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if !allowed {
		t.Fatal("a reservation that exactly fills the budget must be allowed")
	}

	allowed, err = r.TryReserve(ctx, entity, 0, 0.0001, 0.3)
	if err != nil {
		t.Fatalf("TryReserve error: %v", err)
	}
	if allowed {
		t.Fatal("a reservation above the budget must be refused")
	}
}
