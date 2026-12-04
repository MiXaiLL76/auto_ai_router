// Package banreader mirrors the health worker's bans from Redis into the
// router's local fail2ban, so the balancer keeps working unchanged while the
// ban decisions live in the worker. It also feeds the account-level liveness
// check (whole-account wildcard bans) used by the balancer's IsDead path.
//
// Key layout (mirror of the healthcheck-service store):
//
//	{prefix}{provider}:bans       ZSET member=credential|model (* = whole
//	                              account), score=ban_until (unix secs).
//	{prefix}{provider}:ban:{key}  HASH details: until/code/reason/origin.
//	{prefix}providers             SET of provider namespaces.
package banreader

import (
	"context"
	"fmt"
	"log/slog"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/fail2ban"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/valkey-io/valkey-go"
)

const wildcardModel = "*"

// Reader refreshes the local fail2ban from the worker's Redis bans.
type Reader struct {
	client       valkey.Client
	keyPrefix    string
	providersKey string
	f2b          *fail2ban.Fail2Ban
	localTypes   []string // credential types from config (fallback providers)
	interval     time.Duration
	logger       *slog.Logger

	mu      sync.RWMutex
	dead    map[string]int64 // credential -> wildcard ban until (0 = none)
	applied map[string]int64 // ban key -> the worker's ban until (Unix seconds)
	// published and publishedRemaining are the label sets BanActive and
	// BanRemainingSeconds hold from the previous sync, so the bans that
	// disappeared can be deleted instead of lingering.
	published          map[string][]string
	publishedRemaining map[string][]string
}

// New creates the reader over the shared valkey client. localTypes are the
// credential provider types known from the static config; the worker's
// providers set is merged over them. interval 0 uses 2s.
//
// The reader keys live under cfg.HealthKeyPrefix (default "hc:"), a
// namespace dedicated to the health worker — deliberately NOT cfg.KeyPrefix,
// which other subsystems (budget, auth, response store, rate limits, hybrid
// sync) share for their own keys. Likewise, the poll interval comes from the
// caller (account_events.reader_interval), not from redis.sync_interval,
// which the budget/rate-limit hybrid backends share.
func New(client valkey.Client, cfg config.RedisConfig, f2b *fail2ban.Fail2Ban, localTypes []string, interval time.Duration, logger *slog.Logger) *Reader {
	if interval <= 0 {
		interval = 2 * time.Second
	}
	healthPrefix := cfg.HealthKeyPrefix
	if healthPrefix == "" {
		healthPrefix = "hc:"
	}
	return &Reader{
		client:       client,
		keyPrefix:    healthPrefix,
		providersKey: healthPrefix + "providers",
		f2b:          f2b,
		localTypes:   localTypes,
		interval:     interval,
		logger:       logger,
		dead:         map[string]int64{},
		applied:      map[string]int64{},
	}
}

// Start runs the sync loop until ctx is cancelled.
func (r *Reader) Start(ctx context.Context) {
	ticker := time.NewTicker(r.interval)
	defer ticker.Stop()
	r.sync(ctx)
	r.logger.Info("Health worker ban reader started", "interval", r.interval)
	for {
		select {
		case <-ctx.Done():
			r.logger.Info("Health worker ban reader stopped")
			return
		case <-ticker.C:
			r.sync(ctx)
		}
	}
}

// IsDead reports whether the account is banned as a whole (wildcard ban
// active in the latest snapshot). Unknown accounts are alive (fail-open).
func (r *Reader) IsDead(name string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	until, ok := r.dead[name]
	return ok && until > time.Now().UTC().Unix()
}

type banEntry struct {
	cred   string
	model  string
	until  int64
	code   int64
	reason string
	// origin is who decided the ban: the health worker's own rules
	// ("fail2ban") or its whole-account trigger ("multi_model"). The worker
	// writes it into the ban's hash beside code and reason; empty when the
	// hash does not carry it (an older worker, or a ban this router made
	// locally before the external decisions were wired).
	origin string
}

// providers returns the set of provider namespaces to scan: the router's
// own credential types unioned with the worker's providers registry.
func (r *Reader) providers(ctx context.Context) []string {
	set := map[string]bool{}
	for _, t := range r.localTypes {
		if t != "" {
			set[t] = true
		}
	}
	if members, err := r.client.Do(ctx,
		r.client.B().Smembers().Key(r.providersKey).Build()).AsStrSlice(); err == nil {
		for _, m := range members {
			set[m] = true
		}
	}
	out := make([]string, 0, len(set))
	for p := range set {
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

// sync pulls the active bans from Redis, materializes them in fail2ban and
// updates the wildcard liveness map.
//
// The snapshot is atomic: any read failure aborts the whole sync BEFORE the
// diff step. A partial snapshot must never be diffed against the applied
// bans — records missing from it are indistinguishable from lifted bans, so
// a transient Redis blip would silently unban live bans and let traffic hit
// accounts the worker still considers dead. On failure the applied bans
// simply stay until their own timer expires or the next successful sync.
func (r *Reader) sync(ctx context.Context) {
	now := time.Now().UTC().Unix()

	var keyProv []string // detail keys in provider order for the pipelined read
	provOf := map[string]string{}
	want := map[string]banEntry{}
	for _, provider := range r.providers(ctx) {
		entries, err := r.client.Do(ctx,
			r.client.B().Zrangebyscore().
				Key(r.keyPrefix+provider+":bans").
				Min(fmt.Sprintf("%d", now)).
				Max("+inf").
				Withscores().
				Build(),
		).AsZScores()
		if err != nil {
			r.logger.Warn("Ban reader: failed to scan bans, aborting sync (applied bans stay intact)",
				"provider", provider, "error", err)
			return
		}
		for _, ze := range entries {
			cred, model := splitBanKey(ze.Member)
			key := banKey(cred, model)
			want[key] = banEntry{
				cred:   cred,
				model:  model,
				until:  int64(ze.Score),
				code:   429,
				reason: "banned by health worker",
			}
			keyProv = append(keyProv, key)
			provOf[key] = provider
		}
	}

	r.fillDetails(ctx, keyProv, provOf, want)

	r.mu.Lock()
	defer r.mu.Unlock()

	r.applied = reconcileBans(r.f2b, r.applied, want)

	// Publish the worker's snapshot as gauges, so that a ban can be explained
	// from the metrics without asking the worker's API. Done under r.mu, after
	// the cache is consistent, and from `want` rather than from fail2ban: this
	// is the worker's view, including the code and origin it decided on, which
	// fail2ban does not carry.
	publishBanMetrics(r.published, r.publishedRemaining, want, now)
	r.published = banMetricLabels(want)
	r.publishedRemaining = remainingMetricLabels(want)

	// Wildcard liveness map for the balancer's account-level check.
	dead := map[string]int64{}
	for _, e := range want {
		if e.model == wildcardModel {
			dead[e.cred] = e.until
		}
	}
	r.dead = dead
}

// reconcileBans applies the worker's snapshot to fail2ban and lifts the bans
// the worker no longer reports. applied maps a ban key to the worker's ban
// until (Unix seconds); the returned map replaces it.
//
// A ban is lifted only when the reader set it. BanUntil never shortens, so a
// local ban that outlives the worker's (a Bedrock daily quota, an admin ban)
// is one the worker merely observed -- lifting it when the worker's short ban
// expires would put traffic back on an account that is still exhausted.
func reconcileBans(f2b *fail2ban.Fail2Ban, applied map[string]int64, want map[string]banEntry) map[string]int64 {
	// Apply bans the local cache does not have yet (never shortens).
	for key, e := range want {
		if _, seen := applied[key]; !seen {
			f2b.BanUntilFromWorker(e.cred, e.model, int(e.code), time.Unix(e.until, 0).UTC(), e.reason, e.origin)
		}
	}
	for key, workerUntil := range applied {
		if _, keep := want[key]; keep {
			continue
		}
		cred, model := splitBanKey(key)
		if f2b.BanOutlives(cred, model, time.Unix(workerUntil, 0).UTC()) {
			continue
		}
		f2b.Unban(cred, model)
	}
	next := make(map[string]int64, len(want))
	for key, e := range want {
		next[key] = e.until
	}
	return next
}

// banMetricLabels is the set of label combinations BanActive currently holds,
// so a later sync can delete the ones whose ban is gone.
func banMetricLabels(want map[string]banEntry) map[string][]string {
	out := make(map[string][]string, len(want))
	for key, e := range want {
		out[key] = banMetricValues(e)
	}
	return out
}

// banMetricValues is one ban as its gauge labels.
func banMetricValues(e banEntry) []string {
	return []string{e.cred, e.model, strconv.FormatInt(e.code, 10), e.origin, e.reason}
}

// publishBanMetrics sets one gauge per live ban and removes the ones that are
// no longer there. previously is the last published set (label values by ban
// key, and the same for the remaining-seconds series); a ban that stayed keeps
// its series, so it is set again rather than deleted and re-created.
func publishBanMetrics(previously, previouslyRemaining map[string][]string, want map[string]banEntry, now int64) {
	// Delete by the label VALUES last published, not by whether the ban key
	// still exists: a ban whose mutable labels changed (origin from
	// "fail2ban" to "multi_model", a different status_code or reason) is a
	// different series, and the old one would otherwise linger forever --
	// the key still exists, so a key-only check never deletes it.
	for key, values := range previously {
		if e, still := want[key]; still && sameLabels(values, banMetricValues(e)) {
			continue
		}
		monitoring.BanActive.DeleteLabelValues(values...)
	}
	remaining := make(map[string][]string, len(want))
	for key, e := range want {
		monitoring.BanActive.WithLabelValues(banMetricValues(e)...).Set(1)
		values := remainingValues(e)
		monitoring.BanRemainingSeconds.WithLabelValues(values...).Set(remainingSeconds(e, now))
		remaining[key] = values
	}
	// Same for the countdown: delete the series whose labels no longer match.
	for key, values := range previouslyRemaining {
		if e, still := want[key]; still && sameLabels(values, remainingValues(e)) {
			continue
		}
		monitoring.BanRemainingSeconds.DeleteLabelValues(values...)
	}
}

// sameLabels reports whether two published label sets are the same series.
func sameLabels(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// remainingValues is one ban as its remaining-seconds labels.
func remainingValues(e banEntry) []string {
	return []string{e.cred, e.model, e.origin}
}

// remainingSeconds is how long a ban has left, 0 for a permanent one (the
// worker's own convention: `until` 0 and `remaining_seconds` 0 together).
func remainingSeconds(e banEntry, now int64) float64 {
	if e.until <= 0 {
		return 0
	}
	if left := e.until - now; left > 0 {
		return float64(left)
	}
	return 0
}

// fillDetails reads the ban detail hashes in one pipelined round trip,
// using the provider namespace each key was scanned from.
func (r *Reader) fillDetails(ctx context.Context, keys []string, provOf map[string]string, want map[string]banEntry) {
	if len(keys) == 0 {
		return
	}
	cmds := make([]valkey.Completed, 0, len(keys))
	for _, key := range keys {
		p := provOf[key]
		if p == "" {
			p = "unknown"
		}
		cmds = append(cmds, r.client.B().Hgetall().Key(r.keyPrefix+p+":ban:"+key).Build())
	}
	results := r.client.DoMulti(ctx, cmds...)
	for i, key := range keys {
		fields, err := results[i].AsMap()
		if err != nil {
			r.logger.Debug("Ban details read failed, using defaults", "ban", key, "error", err)
			continue
		}
		e := want[key]
		if v, ok := fields["code"]; ok {
			e.code = atoiSafe(stringFromMsg(v))
		}
		if v, ok := fields["reason"]; ok {
			e.reason = stringFromMsg(v)
		}
		if v, ok := fields["origin"]; ok {
			e.origin = stringFromMsg(v)
		}
		want[key] = e
	}
}

func banKey(credential, model string) string {
	return credential + "|" + model
}

func splitBanKey(key string) (credential, model string) {
	idx := strings.IndexByte(key, '|')
	if idx < 0 {
		return key, ""
	}
	return key[:idx], key[idx+1:]
}

func atoiSafe(s string) int64 {
	var v int64
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < '0' || c > '9' {
			return 0
		}
		v = v*10 + int64(c-'0')
	}
	return v
}

func stringFromMsg(m valkey.ValkeyMessage) string {
	bs, _ := m.AsBytes()
	return string(bs)
}

// remainingMetricLabels is the set of label combinations BanRemainingSeconds
// holds, so the series of a lifted ban can be deleted.
func remainingMetricLabels(want map[string]banEntry) map[string][]string {
	out := make(map[string][]string, len(want))
	for key, e := range want {
		out[key] = remainingValues(e)
	}
	return out
}
