// Integration test against a real Redis (VALKEY_ADDR), mirroring how the
// worker writes bans. Skipped when the env var is unset.
package banreader

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/fail2ban"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/valkey-io/valkey-go"
)

type valkeyClient = valkey.Client

func readerClient(t *testing.T, prefix string) (valkeyClient, config.RedisConfig, bool) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		return nil, config.RedisConfig{}, false
	}
	cfg := config.RedisConfig{
		InitAddresses:   []string{addr},
		SelectDB:        9,
		KeyPrefix:       "rl-test:", // unrelated: the reader must ignore it
		HealthKeyPrefix: prefix,
		SyncInterval:    200 * time.Millisecond,
		KeyTTL:          3600,
	}
	client, err := ratelimit.NewValkeyClient(cfg)
	require.NoError(t, err)
	return client, cfg, true
}

func seedBan(t *testing.T, client valkeyClient, cfg config.RedisConfig, member string, until int64) {
	key := cfg.HealthKeyPrefix + "openai:bans"
	err := client.Do(context.Background(),
		client.B().Zadd().Key(key).ScoreMember().ScoreMember(float64(until), member).Build()).Error()
	require.NoError(t, err)
	_ = client.Do(context.Background(), client.B().Sadd().Key(cfg.HealthKeyPrefix+"providers").Member("openai").Build()).Error()
}

func seedBanDetails(t *testing.T, client valkeyClient, cfg config.RedisConfig, member string, code int64, reason string) {
	err := client.Do(context.Background(),
		client.B().Hset().Key(cfg.HealthKeyPrefix+"openai:ban:"+member).FieldValue().
			FieldValue("until", "0").
			FieldValue("code", fmt.Sprintf("%d", code)).
			FieldValue("reason", reason).
			FieldValue("origin", "fail2ban").
			Build()).Error()
	require.NoError(t, err)
}

func TestReaderMaterializesAndLiftsBans(t *testing.T) {
	client, cfg, ok := readerClient(t, "brt:")
	if !ok {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
		return
	}
	now := time.Now().UTC().Unix()
	seedBan(t, client, cfg, "cred1|gpt-4o", now+120)
	seedBanDetails(t, client, cfg, "cred1|gpt-4o", 429, "status 429")

	f2b := fail2ban.New(3, 0, []int{})
	r := New(client, cfg, f2b, []string{"openai"}, 200*time.Millisecond, slog.Default())
	r.sync(context.Background())

	assert.True(t, f2b.IsBanned("cred1", "gpt-4o"), "model ban materialized into fail2ban")
	assert.False(t, r.IsDead("cred1"), "model ban is not an account dead")

	// Remove the ban in Redis -> next sync lifts it locally.
	err := client.Do(context.Background(),
		client.B().Zrem().Key(cfg.HealthKeyPrefix+"openai:bans").Member("cred1|gpt-4o").Build()).Error()
	require.NoError(t, err)
	r.sync(context.Background())
	assert.False(t, f2b.IsBanned("cred1", "gpt-4o"), "vanished ban is lifted")

	// Wildcard ban kills the account for the balancer's IsDead path.
	seedBan(t, client, cfg, "cred2|*", now+300)
	seedBanDetails(t, client, cfg, "cred2|*", 401, "status 401")
	r.sync(context.Background())
	assert.True(t, r.IsDead("cred2"), "wildcard ban reported as dead account")
	cred, model := splitBanKey("cred1|gpt-4o")
	assert.Equal(t, "cred1", cred)
	assert.Equal(t, "gpt-4o", model)
}

// reconcileBans lifts a worker ban when it expires, but must leave a longer
// local ban in place: the worker's short 429 ban must not undo a Bedrock
// daily-quota ban the reader only observed.
func TestReconcileBansKeepsLongerLocalBan(t *testing.T) {
	f2b := fail2ban.New(1, 0, []int{429})
	now := time.Now().UTC()

	// The worker bans the pair for 30s; the reader materializes it.
	workerUntil := now.Add(30 * time.Second).Unix()
	applied := reconcileBans(f2b, map[string]int64{}, map[string]banEntry{
		banKey("cred1", "gpt-4o"): {cred: "cred1", model: "gpt-4o", until: workerUntil, code: 429, reason: "banned by health worker"},
	})
	require.True(t, f2b.IsBanned("cred1", "gpt-4o"))

	// The router sets a much longer local ban on the same pair (daily quota).
	f2b.BanUntil("cred1", "gpt-4o", 429, now.Add(6*time.Hour), "bedrock_daily_token_quota_exhausted")

	// The worker's 30s ban expires and vanishes from the snapshot.
	reconcileBans(f2b, applied, map[string]banEntry{})

	assert.True(t, f2b.IsBanned("cred1", "gpt-4o"),
		"a longer local ban must survive the worker's short ban expiring")
}

// When the worker's ban is the only one, its expiry lifts it as before.
func TestReconcileBansLiftsWorkerOwnBan(t *testing.T) {
	f2b := fail2ban.New(1, 0, []int{429})
	now := time.Now().UTC()

	workerUntil := now.Add(30 * time.Second).Unix()
	applied := reconcileBans(f2b, map[string]int64{}, map[string]banEntry{
		banKey("cred1", "gpt-4o"): {cred: "cred1", model: "gpt-4o", until: workerUntil, code: 429, reason: "banned by health worker"},
	})
	require.True(t, f2b.IsBanned("cred1", "gpt-4o"))

	reconcileBans(f2b, applied, map[string]banEntry{})

	assert.False(t, f2b.IsBanned("cred1", "gpt-4o"), "the reader's own ban is lifted on expiry")
}

// A Redis read failure must NOT lift applied bans: a partial snapshot is
// indistinguishable from "bans disappeared", so the reader aborts the sync
// and leaves fail2ban untouched (bans live until their own expiry).
func TestReaderKeepsBansOnRedisFailure(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
		return
	}
	cfg := config.RedisConfig{
		InitAddresses:   []string{addr},
		SelectDB:        9,
		HealthKeyPrefix: "brt3:",
		KeyTTL:          3600,
	}
	seedClient, err := ratelimit.NewValkeyClient(cfg)
	require.NoError(t, err)
	t.Cleanup(func() {
		ctx := context.Background()
		// cleanup via SCAN like the other tests
		_ = seedClient.Do(ctx, seedClient.B().Scan().Cursor(0).Match("brt3:*").Count(100).Build()).Error()
	})

	now := time.Now().UTC().Unix()
	seedBan(t, seedClient, cfg, "cred1|gpt-4o", now+120)
	seedBanDetails(t, seedClient, cfg, "cred1|gpt-4o", 429, "status 429")

	readerClient, err := ratelimit.NewValkeyClient(cfg)
	require.NoError(t, err)

	f2b := fail2ban.New(3, 0, []int{})
	r := New(readerClient, cfg, f2b, []string{"openai"}, 100*time.Millisecond, slog.Default())
	r.sync(context.Background())
	assert.True(t, f2b.IsBanned("cred1", "gpt-4o"), "precondition: ban materialized")

	// Simulate Redis going dark for the reader.
	readerClient.Close()
	r.sync(context.Background())

	assert.True(t, f2b.IsBanned("cred1", "gpt-4o"),
		"a failed snapshot read must not unban live bans")
}

// The worker's snapshot is published as gauges, so that a ban explains itself
// from the metrics: the code the worker was told, who decided it and why. The
// API in the cluster is otherwise the only place those three live, and asking
// it needs a port-forward.
func TestReaderPublishesBansAsMetrics(t *testing.T) {
	client, cfg, ok := readerClient(t, "brm:")
	if !ok {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
		return
	}
	now := time.Now().UTC().Unix()
	seedBan(t, client, cfg, "cred-metric|gpt-6.1-sol", now+120)
	seedBanDetails(t, client, cfg, "cred-metric|gpt-6.1-sol", 403, "status 403")

	f2b := fail2ban.New(3, 0, []int{})
	r := New(client, cfg, f2b, []string{"openai"}, 200*time.Millisecond, slog.Default())
	r.sync(context.Background())

	value, found := gaugeFor("cred-metric", "gpt-6.1-sol")
	require.True(t, found, "the ban must be published as a gauge")
	assert.Equal(t, float64(1), value)
	assert.Equal(t, "403", labelOf("cred-metric", "gpt-6.1-sol", "status_code"))
	assert.Equal(t, "fail2ban", labelOf("cred-metric", "gpt-6.1-sol", "origin"))
	assert.Equal(t, "status 403", labelOf("cred-metric", "gpt-6.1-sol", "reason"))

	// The ban goes away in Redis: the next sync must delete the series, not
	// leave a stale 1 behind for every future scrape to report.
	err := client.Do(context.Background(),
		client.B().Zrem().Key(cfg.HealthKeyPrefix+"openai:bans").Member("cred-metric|gpt-6.1-sol").Build()).Error()
	require.NoError(t, err)
	r.sync(context.Background())

	_, found = gaugeFor("cred-metric", "gpt-6.1-sol")
	assert.False(t, found, "a lifted ban must leave no series behind")
}

// gaugeFor reads the value of the published ban gauge for one pair, and
// whether the series exists at all (a lifted ban deletes it).
func gaugeFor(credential, model string) (float64, bool) {
	return collectBanGauge(func(labels map[string]string) bool {
		return labels["credential"] == credential && labels["model"] == model
	})
}

// labelOf reads one label of the published series for a pair.
func labelOf(credential, model, name string) string {
	_, labels := collectBanGaugeLabels(func(l map[string]string) bool {
		return l["credential"] == credential && l["model"] == model
	})
	return labels[name]
}

func collectBanGauge(match func(map[string]string) bool) (float64, bool) {
	value, _ := collectBanGaugeLabels(match)
	return value, value == 1
}

func collectBanGaugeLabels(match func(map[string]string) bool) (float64, map[string]string) {
	families, err := prometheus.DefaultGatherer.Gather()
	if err != nil {
		return 0, nil
	}
	for _, family := range families {
		if family.GetName() != "auto_ai_router_ban_active" {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, pair := range metric.GetLabel() {
				labels[pair.GetName()] = pair.GetValue()
			}
			if match(labels) {
				return metric.GetGauge().GetValue(), labels
			}
		}
	}
	return 0, nil
}

// The origin the worker recorded must reach the ban-event counter, not be
// flattened to the router's own "fail2ban": the whole point of the label is to
// tell the worker's rule decision apart from its whole-account trigger, in
// history as well as in the live gauge.
func TestReaderKeepsTheWorkersOrigin(t *testing.T) {
	client, cfg, ok := readerClient(t, "bro:")
	if !ok {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
		return
	}
	now := time.Now().UTC().Unix()
	seedBan(t, client, cfg, "cred-origin|gpt-6.1-sol", now+300)
	err := client.Do(context.Background(),
		client.B().Hset().Key(cfg.HealthKeyPrefix+"openai:ban:cred-origin|gpt-6.1-sol").FieldValue().
			FieldValue("until", "0").
			FieldValue("code", "403").
			FieldValue("reason", "status 403").
			FieldValue("origin", "multi_model").
			Build()).Error()
	require.NoError(t, err)

	f2b := fail2ban.New(3, 0, []int{})
	r := New(client, cfg, f2b, []string{"openai"}, 200*time.Millisecond, slog.Default())
	r.sync(context.Background())

	assert.Equal(t, "multi_model", labelOf("cred-origin", "gpt-6.1-sol", "origin"))

	// The counter carries it too -- that is the series a dashboard queries for
	// "how many bans of each origin yesterday", so a wrong origin there is a
	// wrong answer for every past day, not just for this scrape.
	assert.Equal(t, float64(1), banEventCount("cred-origin", "gpt-6.1-sol", "403", "multi_model"),
		"the ban event must be counted under the worker's own origin")
	assert.Equal(t, float64(0), banEventCount("cred-origin", "gpt-6.1-sol", "403", "fail2ban"),
		"and not under the router's default")

	// The remaining-seconds series exists and counts down from the ban's until.
	got := remainingFor("cred-origin", "gpt-6.1-sol", "multi_model")
	assert.Greater(t, got, float64(0), "a live ban must report its remaining time")
	assert.LessOrEqual(t, got, float64(300))
}

// remainingFor reads the BanRemainingSeconds value for one triple.
func remainingFor(credential, model, origin string) float64 {
	families, err := prometheus.DefaultGatherer.Gather()
	if err != nil {
		return -1
	}
	for _, family := range families {
		if family.GetName() != "auto_ai_router_ban_remaining_seconds" {
			continue
		}
		for _, metric := range family.GetMetric() {
			m := map[string]string{}
			for _, pair := range metric.GetLabel() {
				m[pair.GetName()] = pair.GetValue()
			}
			if m["credential"] == credential && m["model"] == model && m["origin"] == origin {
				return metric.GetGauge().GetValue()
			}
		}
	}
	return -1
}

// banEventCount reads one series of the ban-event counter.
func banEventCount(credential, model, code, origin string) float64 {
	families, err := prometheus.DefaultGatherer.Gather()
	if err != nil {
		return -1
	}
	for _, family := range families {
		if family.GetName() != "auto_ai_router_credential_ban_events_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			m := map[string]string{}
			for _, pair := range metric.GetLabel() {
				m[pair.GetName()] = pair.GetValue()
			}
			if m["credential"] == credential && m["model"] == model &&
				m["error_code"] == code && m["origin"] == origin {
				return metric.GetCounter().GetValue()
			}
		}
	}
	return 0
}

// A ban whose mutable labels change while it stays active is a DIFFERENT
// series. The old one must be deleted: a key-only check would leave it frozen
// in Prometheus forever, since the ban key itself never disappeared.
func TestReaderDeletesStaleSeriesWhenLabelsChange(t *testing.T) {
	client, cfg, ok := readerClient(t, "brc:")
	if !ok {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
		return
	}
	const cred, model = "cred-mutable", "gpt-6.1-sol"
	now := time.Now().UTC().Unix()
	seedBan(t, client, cfg, cred+"|"+model, now+300)
	setDetails := func(origin, reason string) {
		err := client.Do(context.Background(),
			client.B().Hset().Key(cfg.HealthKeyPrefix+"openai:ban:"+cred+"|"+model).FieldValue().
				FieldValue("until", "0").
				FieldValue("code", "403").
				FieldValue("reason", reason).
				FieldValue("origin", origin).
				Build()).Error()
		require.NoError(t, err)
	}

	setDetails("fail2ban", "status 403")
	f2b := fail2ban.New(3, 0, []int{})
	r := New(client, cfg, f2b, []string{"openai"}, 200*time.Millisecond, slog.Default())
	r.sync(context.Background())
	assert.Equal(t, "fail2ban", labelOf(cred, model, "origin"), "precondition: first origin published")

	// The worker re-decides the same ban under a different origin, keeping it
	// active (same until).
	setDetails("multi_model", "status 403")
	r.sync(context.Background())

	assert.Equal(t, "multi_model", labelOf(cred, model, "origin"), "new labels published")
	assert.False(t, seriesExists(cred, model, "fail2ban"),
		"the series under the old origin must be deleted, not left frozen")
}

// seriesExists reports whether a BanActive series still carries this origin.
func seriesExists(credential, model, origin string) bool {
	families, err := prometheus.DefaultGatherer.Gather()
	if err != nil {
		return false
	}
	for _, family := range families {
		if family.GetName() != "auto_ai_router_ban_active" {
			continue
		}
		for _, metric := range family.GetMetric() {
			m := map[string]string{}
			for _, pair := range metric.GetLabel() {
				m[pair.GetName()] = pair.GetValue()
			}
			if m["credential"] == credential && m["model"] == model && m["origin"] == origin {
				return true
			}
		}
	}
	return false
}
