// Package balancer selects an upstream credential for each request across the configured providers.
package balancer

import (
	"errors"
	"io"
	"log/slog"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/fail2ban"

	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/scope"
)

// ModelChecker interface for checking model availability
type ModelChecker interface {
	HasModel(credentialName, modelID string) bool
	GetCredentialsForModel(modelID string) []string
	GetModelWeightForCredential(modelID, credentialName string) int
	// LearnedModelPriorityForCredential returns the per-model priority learned from an
	// upstream /health poll for a proxy/AIR credential, plus a flag that is false only
	// when nothing has been learned. A learned 0 (upstream's best group) is authoritative
	// and must not fall through to the credential's static priority: field.
	LearnedModelPriorityForCredential(modelID, credentialName string) (int, bool)
	// GetConfiguredModelPriorityForCredential returns the static per-(model, credential)
	// priority override from config.yaml (models[].priority) or the catalog's air_priority,
	// plus a flag that is false when the model entry does not set one. Unlike the learned
	// value above this is a local knob; it applies to non-proxy credentials only and is
	// ignored for is_fallback credentials.
	GetConfiguredModelPriorityForCredential(modelID, credentialName string) (int, bool)
	// GetModelPriorityTiersForCredential returns the learned per-priority-tier breakdown
	// for a proxy/AIR credential serving modelID (sorted ascending by priority), or nil
	// when the credential is a single implicit tier. Design B (review_158 item 3): a
	// proxy credential fronting an upstream that spans several priority groups expands
	// into one balancer candidate per tier.
	GetModelPriorityTiersForCredential(modelID, credentialName string) []httputil.ModelPriorityTier
	IsEnabled() bool
}

var (
	ErrNoCredentialsAvailable = errors.New("no credentials available")
	ErrRateLimitExceeded      = errors.New("rate limit exceeded")
)

type candidateEntry struct {
	absIdx int
	cred   *config.CredentialConfig
	// tier is set only when this entry is one learned primary-priority tier of a
	// proxy/AIR credential for the request model (Design B). Picking a tier candidate
	// still routes the real request to cred — the tier only governs which primary
	// priority group the candidate sits in, its SWRR weight, and a local cumulative
	// rate-limit gate so this router cascades off its own tier-1 saturation without
	// waiting for the next /health poll.
	tier *tierCandidate
}

type tierCandidate struct {
	priority int
	weight   int
	// cumLimitRPM/TPM: this tier's own aggregate cap plus every lower-priority tier's,
	// so "current model usage >= cumLimitRPM" means tiers <= this one are full and the
	// candidate should be skipped in favour of the next group. <= 0 means uncapped.
	// Capacity of tiers the upstream reports really banned is left out — a banned
	// contributor's limit is not available right now and must not inflate a live tier's cap.
	cumLimitRPM int
	cumLimitTPM int
	// pricierCurrentRPM/TPM: summed upstream-reported usage of every tier with a strictly
	// higher priority number (a costlier fallback group). This router keeps a single
	// aggregate (cred, model) counter with no tier attribution; before comparing it with a
	// cheaper tier's cumulative cap we subtract the usage the upstream attributes to
	// pricier tiers, so fallback-tier load cannot spuriously close a cheaper tier that has
	// in fact recovered.
	pricierCurrentRPM int
	pricierCurrentTPM int
	// ownLimitRPM/TPM and ownCurrentRPM/TPM are this tier's own aggregate cap and the
	// upstream's last-polled usage against it. tierHasHeadroom gates on these (the
	// upstream's own view of this specific tier) in addition to the cumulative-cap check
	// against this router's local aggregate counter — the two can disagree when the
	// upstream does not consume capacity strictly in priority order. <= 0 limit means
	// uncapped.
	ownLimitRPM   int
	ownCurrentRPM int
	ownLimitTPM   int
	ownCurrentTPM int
	banned        bool // every upstream leaf credential in this tier is really banned (not merely saturated)
}

type RoundRobin struct {
	mu              sync.RWMutex
	credentials     []config.CredentialConfig
	staticCreds     []config.CredentialConfig // immutable snapshot of YAML-defined credentials
	credentialIndex map[string]int            // O(1) lookup by name instead of O(n) search
	credentialFold  map[string]int            // same, keyed by lowercased name: metadata restrictions match case-insensitively
	swrr            map[schedKey]*swrrState   // smooth weighted round-robin state per selection cycle
	fail2ban        *fail2ban.Fail2Ban
	rateLimiter     *ratelimit.RPMLimiter
	// health mirrors the worker's per-account liveness (alive/dead).
	// Always set: defaulted to a no-op that reports every account alive
	// when the feature is disabled.
	health       HealthChecker
	modelChecker ModelChecker
	logger       *slog.Logger
}

func New(credentials []config.CredentialConfig, f2b *fail2ban.Fail2Ban, rl *ratelimit.RPMLimiter) *RoundRobin {
	if f2b == nil {
		panic("balancer.New: fail2ban must not be nil")
	}
	if rl == nil {
		panic("balancer.New: rateLimiter must not be nil")
	}

	credentialIndex := make(map[string]int, len(credentials))
	credentialFold := make(map[string]int, len(credentials))
	for i, c := range credentials {
		// Normalize TPM: 0 means "not configured" → treat as unlimited (-1).
		// Convention: -1 = unlimited, positive = limit.
		tpm := c.TPM
		if tpm == 0 {
			tpm = -1
		}
		rl.AddCredentialWithTPM(c.Name, c.RPM, tpm)
		credentialIndex[c.Name] = i
		credentialFold[strings.ToLower(c.Name)] = i
	}

	rr := &RoundRobin{
		credentials:     credentials,
		staticCreds:     append([]config.CredentialConfig(nil), credentials...),
		credentialIndex: credentialIndex,
		credentialFold:  credentialFold,
		swrr:            make(map[schedKey]*swrrState),
		fail2ban:        f2b,
		rateLimiter:     rl,
		health:          NewNoopHealthChecker(),
		modelChecker:    nil,
		logger:          slog.New(slog.NewTextHandler(io.Discard, &slog.HandlerOptions{Level: slog.LevelInfo})),
	}

	// Validate fallback configuration (cycle detection and unused fallback detection)
	rr.validateFallbackConfiguration()

	return rr
}

// SetLogger sets the logger for the RoundRobin balancer
func (r *RoundRobin) SetLogger(logger *slog.Logger) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.logger = logger
}

// SetModelChecker sets the model checker for filtering credentials by model
func (r *RoundRobin) SetModelChecker(mc ModelChecker) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.modelChecker = mc
}

func (r *RoundRobin) UpdateProviderScopes(
	expected config.CredentialConfig,
	scopes, deniedScopes []string,
	expression *scope.Expression,
	known bool,
) bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	cred := r.getCredentialByName(expected.Name)
	if cred == nil || !expected.SameProviderIdentity(*cred) {
		return false
	}

	cred.ProviderScopes = scope.NormalizeList(scopes)
	cred.ProviderDeniedScopes = scope.NormalizeList(deniedScopes)
	cred.ProviderScopeExpression = scope.NormalizeExpression(expression)
	cred.ProviderScopeKnown = known
	return true
}

// getCredentialByName finds a credential by name (must be called with lock held)
func (r *RoundRobin) getCredentialByName(name string) *config.CredentialConfig {
	idx, ok := r.credentialIndex[name]
	if !ok {
		return nil
	}
	return &r.credentials[idx]
}

// IsProxyCredential checks if a credential uses proxy/AIR remote-router transport.
func (r *RoundRobin) IsProxyCredential(credentialName string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()

	cred := r.getCredentialByName(credentialName)
	return cred != nil && cred.IsProxyLike()
}

// CredentialByName returns a copy of the named credential, or nil when no
// credential has that name. Callers that need more than the two predicates
// below use this instead of reaching into the balancer's slice.
func (r *RoundRobin) CredentialByName(credentialName string) *config.CredentialConfig {
	r.mu.RLock()
	defer r.mu.RUnlock()

	cred := r.getCredentialByName(credentialName)
	if cred == nil {
		return nil
	}
	clone := *cred
	return &clone
}

// CanonicalCredentialName resolves a name to the credential's own configured
// spelling, or returns it unchanged when no credential has that name.
//
// Restrictions that come from metadata are matched case-insensitively (see
// models.TokenInfo.CredentialDenylist), while every exclusion map in this
// package is keyed by the credential's exact name. Without this resolution a
// lowercased entry never matches a credential configured with capitals, and
// the exclusion silently does nothing.
func (r *RoundRobin) CanonicalCredentialName(credentialName string) string {
	r.mu.RLock()
	defer r.mu.RUnlock()

	if idx, ok := r.credentialFold[strings.ToLower(credentialName)]; ok {
		return r.credentials[idx].Name
	}
	return credentialName
}

// IsBanned checks if a specific credential+model pair is currently banned
func (r *RoundRobin) IsBanned(credentialName, modelID string) bool {
	return r.fail2ban.IsBanned(credentialName, modelID)
}

// HasAnyBan checks if a credential has any banned models
func (r *RoundRobin) HasAnyBan(credentialName string) bool {
	return r.fail2ban.HasAnyBan(credentialName)
}

// MinRemainingBanForModel returns the shortest time remaining until any
// fail2ban-banned credential for modelID becomes available again, scoped to
// the candidates actually relevant to this request: credentials visible
// under visibility that serve modelID, minus exclude (credentials already
// tried and rejected earlier in this same request). A ban on a credential
// outside that set can never affect when this caller will next succeed, so
// including it would report a Retry-After that's meaningless to them.
func (r *RoundRobin) MinRemainingBanForModel(modelID string, exclude map[string]bool, visibility scope.Context) (time.Duration, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	var shortest time.Duration
	found := false
	for i := range r.credentials {
		cred := &r.credentials[i]
		if exclude[cred.Name] {
			continue
		}
		if !cred.VisibleTo(visibility) {
			continue
		}
		if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() && !r.hasModel(cred.Name, modelID, visibility) {
			continue
		}
		remaining, ok := r.fail2ban.RemainingBan(cred.Name, modelID)
		if !ok {
			continue
		}
		if !found || remaining < shortest {
			shortest = remaining
			found = true
		}
	}
	return shortest, found
}

// defaultRetryAfterFallback is the last-resort Retry-After hint used when no
// active ban and no per-credential 429 ban-duration rule can be found for a
// model (e.g. the model has no eligible credentials left to inspect). A 429
// reaching the client must always carry a Retry-After, so this constant
// exists purely to guarantee that — it is never a precise ETA.
const defaultRetryAfterFallback = 30 * time.Second

// DefaultRetryAfterForModel returns a Retry-After duration to report on a 429
// for modelID, scoped to the same candidate set as MinRemainingBanForModel.
// It first tries an active ban (a precise ETA); if none is active, it falls
// back to the shortest *configured* 429 ban duration among eligible
// credentials, so the header is still meaningful; if that also yields
// nothing (no eligible credentials, or all have permanent-ban rules),
// it returns defaultRetryAfterFallback. This method never reports "no
// Retry-After" — callers use it precisely to guarantee the header is always
// present on a 429.
func (r *RoundRobin) DefaultRetryAfterForModel(modelID string, exclude map[string]bool, visibility scope.Context) time.Duration {
	if remaining, ok := r.MinRemainingBanForModel(modelID, exclude, visibility); ok {
		return remaining
	}

	r.mu.RLock()
	defer r.mu.RUnlock()

	var shortest time.Duration
	found := false
	for i := range r.credentials {
		cred := &r.credentials[i]
		if exclude[cred.Name] {
			continue
		}
		if !cred.VisibleTo(visibility) {
			continue
		}
		if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() && !r.hasModel(cred.Name, modelID, visibility) {
			continue
		}
		duration, ok := r.fail2ban.DefaultBanDuration(cred.Name, http.StatusTooManyRequests)
		if !ok {
			continue
		}
		if !found || duration < shortest {
			shortest = duration
			found = true
		}
	}
	if !found {
		return defaultRetryAfterFallback
	}
	return shortest
}

// GetProxyCredentials returns all proxy/AIR remote-router credentials.
func (r *RoundRobin) GetProxyCredentials() []config.CredentialConfig {
	r.mu.RLock()
	defer r.mu.RUnlock()

	var proxies []config.CredentialConfig
	for _, cred := range r.credentials {
		if cred.IsProxyLike() {
			proxies = append(proxies, cred)
		}
	}
	return proxies
}

// NextForModel returns the next available credential that supports the specified model
func (r *RoundRobin) NextForModel(modelID string) (*config.CredentialConfig, error) {
	return r.NextForModelScoped(modelID, scope.AdminContext())
}

// NextFallbackForModel returns the next available fallback credential
func (r *RoundRobin) NextFallbackForModel(modelID string) (*config.CredentialConfig, error) {
	return r.NextFallbackForModelScoped(modelID, scope.AdminContext())
}

// NextFallbackProxyForModel returns the next available fallback proxy credential
func (r *RoundRobin) NextFallbackProxyForModel(modelID string) (*config.CredentialConfig, error) {
	return r.NextFallbackProxyForModelScoped(modelID, scope.AdminContext())
}

func (r *RoundRobin) NextForModelScoped(modelID string, visibility scope.Context) (*config.CredentialConfig, error) {
	return r.nextScoped(modelID, false, false, visibility, nil)
}

func (r *RoundRobin) NextFallbackForModelScoped(modelID string, visibility scope.Context) (*config.CredentialConfig, error) {
	return r.nextScoped(modelID, true, false, visibility, nil)
}

func (r *RoundRobin) NextFallbackForModelExcludingScoped(modelID string, exclude map[string]bool, visibility scope.Context) (*config.CredentialConfig, error) {
	return r.nextExcludingScoped(modelID, true, false, "", exclude, visibility, nil)
}

func (r *RoundRobin) NextFallbackProxyForModelScoped(modelID string, visibility scope.Context) (*config.CredentialConfig, error) {
	return r.nextScoped(modelID, true, true, visibility, nil)
}

func (r *RoundRobin) NextFallbackProxyForModelExcludingScoped(modelID string, exclude map[string]bool, visibility scope.Context) (*config.CredentialConfig, error) {
	return r.nextExcludingScoped(modelID, true, true, "", exclude, visibility, nil)
}

// NextSpecific tries to return a specific credential by name without advancing the
// round-robin state. It still applies model availability, ban, and rate-limit checks.
func (r *RoundRobin) NextSpecific(credentialName, modelID string) (*config.CredentialConfig, error) {
	return r.NextSpecificScoped(credentialName, modelID, scope.AdminContext())
}

func (r *RoundRobin) NextSpecificScoped(credentialName, modelID string, visibility scope.Context) (*config.CredentialConfig, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	idx, ok := r.credentialIndex[credentialName]
	if !ok {
		return nil, ErrNoCredentialsAvailable
	}

	cred := &r.credentials[idx]
	if !cred.VisibleTo(visibility) {
		return nil, ErrNoCredentialsAvailable
	}
	if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() {
		if !r.hasModel(credentialName, modelID, visibility) {
			return nil, ErrNoCredentialsAvailable
		}
	}

	if r.fail2ban.IsBanned(credentialName, modelID) {
		return nil, ErrNoCredentialsAvailable
	}

	if r.health.IsDead(credentialName) {
		// Exact-pick path: the health-check service says the account is
		// dead, so the credential is not available at all.
		return nil, ErrNoCredentialsAvailable
	}

	if !r.rateLimiter.TryAllowAll(credentialName, modelID) {
		return nil, ErrRateLimitExceeded
	}

	return cred, nil
}

// CredentialAvailable reports whether credentialName can serve modelID right
// now: it exists, is visible under visibility, serves the model, is not banned
// or dead, and has rate-limit headroom. It is a read-only precheck that does
// not consume a rate-limit slot (unlike NextSpecificScoped / the selection
// paths, which commit one on success).
func (r *RoundRobin) CredentialAvailable(credentialName, modelID string, visibility scope.Context) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()

	idx, ok := r.credentialIndex[credentialName]
	if !ok {
		return false
	}
	cred := &r.credentials[idx]
	if !cred.VisibleTo(visibility) {
		return false
	}
	if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() {
		if !r.hasModel(credentialName, modelID, visibility) {
			return false
		}
	}
	if r.fail2ban.IsBanned(credentialName, modelID) {
		return false
	}
	if r.health.IsDead(credentialName) {
		return false
	}
	return r.canPassRateLimits(credentialName, modelID)
}

func (r *RoundRobin) nextScoped(modelID string, allowOnlyFallback, allowOnlyProxy bool, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, error) {
	return r.nextExcludingScoped(modelID, allowOnlyFallback, allowOnlyProxy, "", nil, visibility, lease)
}

// nextExcluding is the core credential selection logic with optional exclude set.
// Excluded credentials are skipped entirely and don't count as candidates.
//
// The algorithm runs in three phases:
//  1. Build a candidate list via structural filters (exclude, type/fallback, model availability).
//     These are time-stable properties — they don't change between requests.
//  2. Drop banned candidates, then pick by smooth weighted round-robin per selection cycle
//     (grouped by the explicit priority: field for the primary pool — see selectPriorityGroupCandidate).
//  3. Commit the highest-priority candidate that passes its rate limits.
func (r *RoundRobin) nextExcludingScoped(modelID string, allowOnlyFallback, allowOnlyProxy bool, requiredType config.ProviderType, exclude map[string]bool, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	// Phase 1: Build candidate list using only structural (time-stable) filters.
	var candidates []candidateEntry

	for i := range r.credentials {
		cred := &r.credentials[i]

		if len(exclude) > 0 && exclude[cred.Name] {
			continue
		}

		if allowOnlyProxy && !cred.IsProxyLike() {
			monitoring.CredentialSelectionRejected.WithLabelValues("type_not_allowed").Inc()
			continue
		}

		if requiredType != "" && cred.Type != requiredType {
			monitoring.CredentialSelectionRejected.WithLabelValues("type_mismatch").Inc()
			continue
		}

		if allowOnlyFallback {
			if !cred.IsFallback {
				monitoring.CredentialSelectionRejected.WithLabelValues("fallback_not_available").Inc()
				continue
			}
		} else if cred.IsFallback {
			monitoring.CredentialSelectionRejected.WithLabelValues("fallback_only").Inc()
			continue
		}
		if !cred.VisibleTo(visibility) {
			monitoring.CredentialSelectionRejected.WithLabelValues("scope_not_allowed").Inc()
			continue
		}

		// Check model availability before ban/rate checks.
		// model_not_available is a structural property, not a temporary issue.
		if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() {
			if !r.hasModel(cred.Name, modelID, visibility) {
				monitoring.CredentialSelectionRejected.WithLabelValues("model_not_available").Inc()
				continue
			}
		}

		candidates = append(candidates, candidateEntry{absIdx: i, cred: cred})
	}

	if len(candidates) == 0 {
		return nil, ErrNoCredentialsAvailable
	}

	// The AIR Chain Fallback pool (allowOnlyFallback) and the proxy-only pool
	// (allowOnlyProxy) are a separate mechanism from priority groups (see
	// docs/advanced/balancing.md "AIR Chain Fallback") — they stay a flat weighted pool.
	if allowOnlyFallback || allowOnlyProxy {
		key := withOverrideKey(r.schedKeyFor(modelID, allowOnlyFallback, allowOnlyProxy, requiredType, hasActiveExclusion(exclude), candidateCycleKey(candidates)), visibility)
		live, rateLimitHit := r.liveCandidates(modelID, candidates)
		return r.selectWeightedLiveCandidate(modelID, live, key, rateLimitHit, visibility, lease)
	}

	// Primary pool: cascade through primaryPriority() groups (ascending; credentials
	// without an explicit priority: all share group 0, which is tried first — a config
	// that never sets priority: stays one flat weighted pool). SWRR runs within the
	// lowest-numbered group that still has a live member. Proxy/AIR credentials whose
	// upstream spans several priority groups for this model are first expanded into one
	// candidate per learned tier (Design B).
	candidates = r.expandTierCandidates(candidates, modelID)
	// selectPriorityGroupCandidate derives each group's cycle key itself (membership +
	// the identity's override suffix), so keyBase only carries the non-scope fields.
	keyBase := r.schedKeyFor(modelID, allowOnlyFallback, allowOnlyProxy, requiredType, hasActiveExclusion(exclude), "")
	priorityOf := func(cred *config.CredentialConfig, modelID string) int {
		return r.primaryPriorityWithOverrides(cred, modelID, visibility)
	}
	cred, found, rateLimitHit := r.selectPriorityGroupCandidate(modelID, candidates, keyBase, priorityOf, visibility, lease)
	if found {
		return cred, nil
	}
	if rateLimitHit {
		return nil, ErrRateLimitExceeded
	}
	return nil, ErrNoCredentialsAvailable
}

// expandTierCandidates replaces each proxy/AIR candidate that has a learned multi-tier
// breakdown for modelID with one candidate per tier (Design B). Everything else passes
// through unchanged, so the common single-tier / direct-provider case is a no-op.
func (r *RoundRobin) expandTierCandidates(candidates []candidateEntry, modelID string) []candidateEntry {
	if modelID == "" || r.modelChecker == nil || !r.modelChecker.IsEnabled() {
		return candidates
	}
	// Allocate the per-candidate breakdown slice lazily — the overwhelmingly common case
	// is that nothing expands (no proxy candidate, or none multi-tier), and this runs on
	// every primary selection under r.mu.
	var breakdowns [][]httputil.ModelPriorityTier
	for i, c := range candidates {
		if c.cred.IsProxyLike() {
			if tiers := r.modelChecker.GetModelPriorityTiersForCredential(modelID, c.cred.Name); tiersRoutable(tiers) {
				if breakdowns == nil {
					breakdowns = make([][]httputil.ModelPriorityTier, len(candidates))
				}
				breakdowns[i] = tiers
			}
		}
	}
	if breakdowns == nil {
		return candidates
	}

	out := make([]candidateEntry, 0, len(candidates)*2)
	for i, c := range candidates {
		tiers := breakdowns[i]
		if !tiersRoutable(tiers) {
			out = append(out, c)
			continue
		}
		// Grand total of the upstream's per-tier usage, so each tier can subtract the
		// share the upstream attributes to strictly-pricier tiers from this router's
		// tier-blind aggregate counter (see tierCandidate.pricierCurrentRPM).
		totalCurRPM, totalCurTPM := 0, 0
		for _, t := range tiers {
			totalCurRPM += t.CurrentRPM
			totalCurTPM += t.CurrentTPM
		}
		cumRPM, cumTPM := 0, 0
		uncappedRPM, uncappedTPM := false, false
		seenCurRPM, seenCurTPM := 0, 0
		for _, t := range tiers { // already sorted ascending by priority
			tc := &tierCandidate{
				priority:      t.Priority,
				weight:        t.Weight,
				banned:        t.Banned,
				ownLimitRPM:   t.LimitRPM,
				ownCurrentRPM: t.CurrentRPM,
				ownLimitTPM:   t.LimitTPM,
				ownCurrentTPM: t.CurrentTPM,
			}
			seenCurRPM += t.CurrentRPM
			seenCurTPM += t.CurrentTPM
			tc.pricierCurrentRPM = totalCurRPM - seenCurRPM
			tc.pricierCurrentTPM = totalCurTPM - seenCurTPM
			// A really-banned tier's capacity is not available right now — keep its limit
			// out of this and every cheaper live tier's cumulative cap (a banned cheap
			// tier must not let a live pricier tier over-admit). Its own candidate is
			// dropped in liveCandidates regardless.
			if !t.Banned {
				if t.LimitRPM <= 0 {
					uncappedRPM = true
				} else if !uncappedRPM {
					cumRPM += t.LimitRPM
				}
				if t.LimitTPM <= 0 {
					uncappedTPM = true
				} else if !uncappedTPM {
					cumTPM += t.LimitTPM
				}
			}
			if uncappedRPM {
				tc.cumLimitRPM = -1
			} else {
				tc.cumLimitRPM = cumRPM
			}
			if uncappedTPM {
				tc.cumLimitTPM = -1
			} else {
				tc.cumLimitTPM = cumTPM
			}
			out = append(out, candidateEntry{absIdx: c.absIdx, cred: c.cred, tier: tc})
		}
	}
	return out
}

// tiersRoutable reports whether a learned per-tier breakdown should drive candidate
// expansion. A 2+ tier breakdown always does. A single tier only does when it carries a
// real upstream ban — otherwise the credential stays on the scalar priority path
// unchanged, but a lone banned tier still has to reach the balancer so the credential is
// dropped for a model its sole upstream tier has banned (scalar priority holds no ban
// state, so the ban would otherwise be invisible to this router and the next one).
func tiersRoutable(tiers []httputil.ModelPriorityTier) bool {
	if len(tiers) >= 2 {
		return true
	}
	return len(tiers) == 1 && tiers[0].Banned
}

func (r *RoundRobin) liveCandidates(modelID string, candidates []candidateEntry) ([]candidateEntry, bool) {
	live := make([]candidateEntry, 0, len(candidates))
	rateLimitHit := false
	for _, c := range candidates {
		if c.tier != nil && c.tier.banned {
			// Upstream /health reports every leaf credential in this tier really banned
			// (not merely RPM/TPM-saturated — that is handled by tierHasHeadroom below,
			// which sets rateLimitHit so the caller surfaces 429, not 503).
			monitoring.CredentialSelectionRejected.WithLabelValues("banned").Inc()
			continue
		}
		if r.fail2ban.IsBanned(c.cred.Name, modelID) {
			monitoring.CredentialSelectionRejected.WithLabelValues("banned").Inc()
			continue
		}
		if r.health.IsDead(c.cred.Name) {
			// The health-check service marked this account dead fork
			// every model; skipping it here lets another credential
			// serve and keeps the dead one out of the rotation.
			monitoring.CredentialSelectionRejected.WithLabelValues("dead").Inc()
			continue
		}
		if c.tier != nil && !r.tierHasHeadroom(c.cred.Name, modelID, c.tier) {
			// Local cumulative gate: tiers up to and including this one are full, so the
			// upstream has cascaded to a pricier group — cascade locally too rather than
			// keep pouring tier-1-priced traffic at a proxy serving it at tier-N cost.
			monitoring.CredentialSelectionRejected.WithLabelValues("rate_limit").Inc()
			rateLimitHit = true
			continue
		}
		if !r.canPassRateLimits(c.cred.Name, modelID) {
			monitoring.CredentialSelectionRejected.WithLabelValues("rate_limit").Inc()
			rateLimitHit = true
			continue
		}
		live = append(live, c)
	}
	return live, rateLimitHit
}

// tierHasHeadroom reports whether this tier can still take traffic. Two independent gates,
// either of which closing the tier:
//
//  1. The upstream's own last-polled view of THIS tier: ownCurrentRPM/TPM >= ownLimitRPM/TPM.
//     The upstream may consume capacity out of priority order (a pricier tier filled while
//     a cheaper one recovered), so its per-tier counters are not reconstructable from this
//     router's single aggregate (cred, model) counter.
//  2. This router's own committed usage against the cumulative cap (this tier's cap plus
//     every cheaper tier's): reads the same aggregate counter that
//     selectWeightedLiveCandidate's TryAllowAll records into, so this router's own traffic
//     moves the cascade forward with no /health-poll lag. The counter has no tier
//     attribution, so usage the upstream reports against strictly-pricier tiers
//     (tc.pricierCurrent*) is subtracted first — otherwise fallback-tier load would count
//     against a cheaper tier's small cap and close it even after it recovered.
func (r *RoundRobin) tierHasHeadroom(credentialName, modelID string, tc *tierCandidate) bool {
	if tc.ownLimitRPM > 0 && tc.ownCurrentRPM >= tc.ownLimitRPM {
		return false
	}
	if tc.ownLimitTPM > 0 && tc.ownCurrentTPM >= tc.ownLimitTPM {
		return false
	}
	if tc.cumLimitRPM > 0 {
		localRPM := r.rateLimiter.GetCurrentModelRPM(credentialName, modelID) - tc.pricierCurrentRPM
		if localRPM >= tc.cumLimitRPM {
			return false
		}
	}
	if tc.cumLimitTPM > 0 {
		localTPM := r.rateLimiter.GetCurrentModelTPM(credentialName, modelID) - tc.pricierCurrentTPM
		if localTPM >= tc.cumLimitTPM {
			return false
		}
	}
	return true
}

func (r *RoundRobin) selectWeightedLiveCandidate(modelID string, live []candidateEntry, key schedKey, rateLimitHit bool, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, error) {
	if len(live) == 0 {
		if rateLimitHit {
			return nil, ErrRateLimitExceeded
		}
		return nil, ErrNoCredentialsAvailable
	}

	// Smooth weighted round-robin over candidates that are available now.
	// Banned/rate-limited credentials are dropped before this point so they don't
	// accumulate weight while down — otherwise a high-weight provider would burst on recovery.
	// With equal weights this degenerates to the historical round-robin sequence.
	state := r.swrrStateFor(key)
	liveWeights := make(map[string]int, len(live))
	for _, c := range live {
		liveWeights[c.cred.Name] = r.candidateWeightWithOverrides(c, modelID, visibility)
	}
	total := state.advance(liveWeights)

	// Order by running counter (desc); ties keep the structural candidate order so that
	// equal weights reproduce the historical ascending round-robin sequence.
	sort.SliceStable(live, func(i, j int) bool {
		return state.currentOf(live[i].cred.Name) > state.currentOf(live[j].cred.Name)
	})

	// Phase 3: Commit the highest-priority candidate that passes its rate limits.
	// TryAllowAllLease atomically checks credential + model RPM/TPM and records usage
	// only on success, preventing TOCTOU races after the non-recording precheck above.
	// It also returns the lease identifying the records it made, so a caller that
	// decides not to use this candidate (a retry candidate rejected by a later budget
	// check) can release exactly those records instead of guessing which entry in the
	// sliding window is "newest" - which under concurrent requests on the same key
	// could remove another request's record.
	for _, c := range live {
		allowed, l := r.rateLimiter.TryAllowAllLease(c.cred.Name, modelID)
		if !allowed {
			monitoring.CredentialSelectionRejected.WithLabelValues("rate_limit").Inc()
			rateLimitHit = true
			continue
		}
		if lease != nil {
			*lease = l
		}
		state.commit(c.cred.Name, total)
		return c.cred, nil
	}

	// Prioritize rate limit error: if any candidate hit rate limit, surface it even if
	// others were banned. This gives callers accurate signal for backoff/retry logic.
	if rateLimitHit {
		return nil, ErrRateLimitExceeded
	}
	// All candidates are banned (or none remain after ban + rate-limit filtering).
	return nil, ErrNoCredentialsAvailable
}

func (r *RoundRobin) canPassRateLimits(credentialName, modelID string) bool {
	if !r.rateLimiter.CanAllow(credentialName) || !r.rateLimiter.AllowTokens(credentialName) {
		return false
	}
	if modelID == "" {
		return true
	}
	return r.rateLimiter.CanAllowModel(credentialName, modelID) &&
		r.rateLimiter.AllowModelTokens(credentialName, modelID)
}

func hasActiveExclusion(exclude map[string]bool) bool {
	for _, excluded := range exclude {
		if excluded {
			return true
		}
	}
	return false
}

func candidateCycleKey(candidates []candidateEntry) string {
	if len(candidates) == 0 {
		return ""
	}
	names := make([]string, 0, len(candidates))
	for _, c := range candidates {
		names = append(names, c.cred.Name)
	}
	sort.Strings(names)
	return strings.Join(names, "\x00")
}

// NextForModelExcluding returns the next available non-fallback credential that supports
// the specified model, excluding credentials in the exclude set.
func (r *RoundRobin) NextForModelExcluding(modelID string, exclude map[string]bool) (*config.CredentialConfig, error) {
	return r.NextForModelExcludingScoped(modelID, exclude, scope.AdminContext())
}

func (r *RoundRobin) NextForModelExcludingScoped(modelID string, exclude map[string]bool, visibility scope.Context) (*config.CredentialConfig, error) {
	return r.nextExcludingScoped(modelID, false, false, "", exclude, visibility, nil)
}

// NextSameTypeForModelExcluding returns the next available non-fallback credential of the
// same type as credType, excluding credentials in the exclude set. Used for same-type
// credential retry on provider errors (429/5xx/auth errors) to prevent cross-type routing.
func (r *RoundRobin) NextSameTypeForModelExcluding(modelID string, credType config.ProviderType, exclude map[string]bool) (*config.CredentialConfig, error) {
	return r.NextSameTypeForModelExcludingScoped(modelID, credType, exclude, scope.AdminContext())
}

func (r *RoundRobin) NextSameTypeForModelExcludingScoped(modelID string, credType config.ProviderType, exclude map[string]bool, visibility scope.Context) (*config.CredentialConfig, error) {
	return r.nextExcludingScoped(modelID, false, false, credType, exclude, visibility, nil)
}

func (r *RoundRobin) NextRetryForModelExcluding(modelID string, current *config.CredentialConfig, exclude, attempted map[string]bool) (*config.CredentialConfig, error) {
	cred, _, err := r.NextRetryForModelExcludingScopedLease(modelID, current, exclude, attempted, scope.AdminContext())
	return cred, err
}

// Exclusions restrict selection. Only dispatched attempts advance retry history.
func (r *RoundRobin) NextRetryForModelExcludingScoped(modelID string, current *config.CredentialConfig, exclude, attempted map[string]bool, visibility scope.Context) (*config.CredentialConfig, error) {
	cred, _, err := r.NextRetryForModelExcludingScopedLease(modelID, current, exclude, attempted, visibility)
	return cred, err
}

// NextRetryForModelExcludingScopedLease is NextRetryForModelExcludingScoped
// that also returns the lease identifying the RPM records the selection just
// made (see ratelimit.RPMLease). The caller must keep it until it knows the
// candidate will actually be used, and release it via ReleaseLease if a later
// check (the retry-time budget check) rejects the candidate before any request
// is sent - releasing exactly these records, not whichever entry in the
// sliding window happens to be newest.
func (r *RoundRobin) NextRetryForModelExcludingScopedLease(modelID string, current *config.CredentialConfig, exclude, attempted map[string]bool, visibility scope.Context) (*config.CredentialConfig, ratelimit.RPMLease, error) {
	if current == nil {
		return nil, ratelimit.RPMLease{}, ErrNoCredentialsAvailable
	}
	if current.IsFallback {
		var fallbackLease ratelimit.RPMLease
		cred, err := r.nextExcludingScoped(modelID, false, false, current.Type, exclude, visibility, &fallbackLease)
		return cred, fallbackLease, err
	}
	// No same-type-only step for an unprioritized current credential: nextPriorityRetry
	// already is "every credential with an explicit priority tier, lowest tier first, any
	// type, falling through to the unprioritized tail if none qualify" — passing 0 (which
	// is exactly the resolved tier whenever current itself has none) covers the
	// unprioritized case through the very same cascade used below for prioritized ones,
	// instead of a separate same-type-only search. Trying same-type first and only
	// widening on a dead end was its own source of confusion — the cascade order stopped
	// matching what it looks like it does (retry through every credential of the model)
	// and started silently depending on which types happen to be configured for it.
	//
	// The first special case: once this chain has actually dispatched to a real
	// priority tier (hasTriedPriorityCredential), a later unprioritized node must not pick
	// up some unrelated credential's priority tier that this chain never cascaded through —
	// narrow to the unprioritized pool instead of reopening the full priority search.
	// The tier is resolved through effectivePriority so a per-model override groups the
	// retry cascade exactly as it groups the primary pool.
	currentPriority, learned := r.learnedProxyPriority(current, modelID)
	if !learned {
		currentPriority = r.effectivePriorityWithOverrides(current, modelID, visibility)
	}
	var lease ratelimit.RPMLease
	if currentPriority <= 0 && r.hasTriedPriorityCredential(modelID, attempted, visibility) {
		cred, err := r.nextUnprioritizedRetry(modelID, exclude, visibility, &lease)
		return cred, lease, err
	}
	// The second one: a tier learned from an upstream's /health ranks that upstream's own
	// credentials and does not show which tiers this chain has been through (a sticky
	// session reaches the upstream at any tier). Start from the lowest tier, so that
	// untried credentials below the learned one are not skipped.
	if learned {
		currentPriority = 0
	}
	cred, err := r.nextPriorityRetry(modelID, currentPriority, exclude, attempted, visibility, &lease)
	return cred, lease, err
}

func (r *RoundRobin) nextPriorityRetry(modelID string, minPriority int, exclude, attempted map[string]bool, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	priorityCandidates, unprioritizedCandidates := r.splitPriorityRetryCandidatesLocked(modelID, minPriority, exclude, visibility)
	cred, found, priorityRateLimitHit := r.selectPriorityRetryCandidateLocked(modelID, priorityCandidates, visibility, lease)
	if found {
		return cred, nil
	}
	cred, err := r.selectUnprioritizedRetryCandidateLocked(modelID, unprioritizedCandidates, priorityRateLimitHit, visibility, lease)
	if err == nil {
		return cred, nil
	}
	// The search came up empty. Before reporting "no credentials available",
	// check the credentials this chain actually dispatched to: one that was
	// used and is now over its rate limit explains the dead end far better
	// than "there is nothing here" -- and the two mean different things to
	// the caller (a 429 with a Retry-After vs a 503). The credential just used
	// is excluded from the search above precisely because it was already
	// tried, so without this check a model served by a single
	// momentarily-over-its-limit credential always reports the latter.
	//
	// The scan looks at attempted (credentials a request was actually sent
	// to), NOT at exclude: exclude also carries credentials that were never
	// dispatched to at all -- a reasoning_only credential on a request without
	// reasoning, an organization-policy denylist entry, a system_one split.
	// One of those being over its limit from unrelated traffic says nothing
	// about why this request failed, and letting it decide turns a genuine
	// transport failure into a false "all credentials rate limited".
	if errors.Is(err, ErrNoCredentialsAvailable) && r.attemptedCredentialRateLimitedLocked(modelID, attempted, visibility) {
		return nil, ErrRateLimitExceeded
	}
	return nil, err
}

// attemptedCredentialRateLimitedLocked reports whether every credential
// eligible for modelID has actually been dispatched to by this chain, and at
// least one of them is now over its rate limit. It runs only after the
// normal search found nothing, so it never diverts a request that could have
// been served by another credential. The caller holds r.mu.
//
// Requiring every eligible credential to be in attempted (not just scanning
// whichever ones happen to be there) matters once a caller can exclude a
// candidate for a reason this package knows nothing about - proxy.go's
// retry-time budget check rejects a candidate the balancer itself already
// found live, excluding it (triedCreds) without ever marking it attempted (a
// request was never actually sent to it). A third-party review reproduced the
// resulting misattribution: the chain's originally-dispatched credential
// happened to be rate-limited for unrelated reasons, and that alone got
// reported as "the pool is rate limited" even though the real, more recent
// reason nothing was left was a budget rejection on a different, untried-for-
// rate-limiting candidate. An eligible credential missing from attempted
// means this function cannot tell why it is not a candidate anymore, so it
// must not guess that the dead end is about rate limiting at all.
func (r *RoundRobin) attemptedCredentialRateLimitedLocked(modelID string, attempted map[string]bool, visibility scope.Context) bool {
	if len(attempted) == 0 {
		return false
	}
	anyRateLimited := false
	for i := range r.credentials {
		cred := &r.credentials[i]
		if !cred.VisibleTo(visibility) {
			continue
		}
		if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() {
			if !r.hasModel(cred.Name, modelID, visibility) {
				continue
			}
		}
		if !attempted[cred.Name] {
			return false
		}
		if r.credentialRateLimited(cred.Name, modelID) {
			anyRateLimited = true
		}
	}
	return anyRateLimited
}

// nextUnprioritizedRetry searches only the unprioritized pool (no credential with an
// explicit priority tier is considered, at any tier). Used once this retry chain has
// already dispatched to a real priority-tiered credential — see NextRetryForModelExcludingScoped —
// so a later unprioritized node doesn't pick up some other, unrelated priority tier that
// was never part of this chain's own cascade.
func (r *RoundRobin) nextUnprioritizedRetry(modelID string, exclude map[string]bool, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	_, candidates := r.splitRetryCandidatesLocked(modelID, 1, true, exclude, visibility)
	return r.selectUnprioritizedRetryCandidateLocked(modelID, candidates, false, visibility, lease)
}

func (r *RoundRobin) splitPriorityRetryCandidatesLocked(modelID string, minPriority int, exclude map[string]bool, visibility scope.Context) ([]candidateEntry, []candidateEntry) {
	return r.splitRetryCandidatesLocked(modelID, minPriority, false, exclude, visibility)
}

// splitRetryCandidatesLocked classifies retry candidates into priority-tier candidates and
// the unprioritized pool. With unprioritizedOnly set (nextUnprioritizedRetry) the priority
// candidates are never populated: only credentials whose resolved tier is the default
// group (0) are returned, including a proxy's tier-0 candidates from its learned
// breakdown. A multi-tier proxy must still be reachable there: its breakdown normally
// expands entirely into priority candidates, and if the narrowing dropped those, a chain
// that has already tried a real tier would lose a live default-group proxy entirely
// (second qodo round / critical review finding on #488).
func (r *RoundRobin) splitRetryCandidatesLocked(modelID string, minPriority int, unprioritizedOnly bool, exclude map[string]bool, visibility scope.Context) ([]candidateEntry, []candidateEntry) {
	priorityCandidates := make([]candidateEntry, 0, len(r.credentials))
	unprioritizedCandidates := make([]candidateEntry, 0, len(r.credentials))
	for i := range r.credentials {
		cred := &r.credentials[i]
		if len(exclude) > 0 && exclude[cred.Name] {
			continue
		}
		if cred.IsFallback {
			monitoring.CredentialSelectionRejected.WithLabelValues("fallback_only").Inc()
			continue
		}
		if !cred.VisibleTo(visibility) {
			monitoring.CredentialSelectionRejected.WithLabelValues("scope_not_allowed").Inc()
			continue
		}
		if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() {
			if !r.hasModel(cred.Name, modelID, visibility) {
				monitoring.CredentialSelectionRejected.WithLabelValues("model_not_available").Inc()
				continue
			}
		}
		// The learned breakdown decides the bucket, the scalar does not. A proxy whose
		// scalar is 0 (the upstream served the model from its best group at the last
		// poll) still needs its tiers expanded: tier 0 is usually full in this router's
		// own cumulative gate while higher tiers are open, and leaving the credential in
		// the unprioritized pool would select it without any of those tier checks.
		if tiersRoutable(r.learnedTiers(cred, modelID)) {
			if unprioritizedOnly {
				for _, e := range r.expandTierCandidates([]candidateEntry{{absIdx: i, cred: cred}}, modelID) {
					if e.tier == nil {
						// Breakdown replaced between reads: same scalar fallback as the
						// general path.
						if r.effectivePriorityWithOverrides(cred, modelID, visibility) <= 0 {
							unprioritizedCandidates = append(unprioritizedCandidates, e)
						}
						continue
					}
					if e.tier.priority <= 0 && proxyTierUsable(e.tier) {
						unprioritizedCandidates = append(unprioritizedCandidates, e)
					}
				}
				continue
			}
			r.appendTierRetryCandidates(modelID, cred, i, minPriority, &priorityCandidates, &unprioritizedCandidates, visibility)
			continue
		}
		effPriority := r.effectivePriorityWithOverrides(cred, modelID, visibility)
		if effPriority <= 0 {
			unprioritizedCandidates = append(unprioritizedCandidates, candidateEntry{absIdx: i, cred: cred})
			continue
		}
		if unprioritizedOnly {
			continue
		}
		if effPriority < minPriority {
			monitoring.CredentialSelectionRejected.WithLabelValues("fallback_not_available").Inc()
			continue
		}
		priorityCandidates = append(priorityCandidates, candidateEntry{absIdx: i, cred: cred})
	}
	return priorityCandidates, unprioritizedCandidates
}

// learnedTiers returns the routable learned per-tier breakdown for a proxy/AIR credential,
// or nil. Single-tier / direct credentials have none.
func (r *RoundRobin) learnedTiers(cred *config.CredentialConfig, modelID string) []httputil.ModelPriorityTier {
	if modelID == "" || !cred.IsProxyLike() || r.modelChecker == nil || !r.modelChecker.IsEnabled() {
		return nil
	}
	return r.modelChecker.GetModelPriorityTiersForCredential(modelID, cred.Name)
}

// appendTierRetryCandidates expands one proxy/AIR credential into per-tier retry
// candidates. A single scalar cannot describe a multi-tier proxy: at the last poll it is
// only the tier the upstream was serving from then, and this router's own cumulative gate
// may have closed it while higher tiers stay open — so every learned tier is classified on
// its own priority rather than through the scalar (qodo findings on #488: tier-0 proxies
// skipping retry limits, and the scalar hiding a live higher tier).
//
// The retry floor (minPriority) is the tier the chain last dispatched to, or 0 after a
// proxy/AIR credential with a learned tier. It must not silently skip a cheaper tier the
// upstream serves again, and it must not dead-end on a tier the upstream no longer serves —
// so the floor in force here is the cheapest usable tier of this breakdown. Only a tier
// saturated in the upstream's own view or really banned upstream is not usable; the local
// cumulative gate and the atomic rate-limit check still happen in liveCandidates, which
// owns them.
func (r *RoundRobin) appendTierRetryCandidates(modelID string, cred *config.CredentialConfig, absIdx int, minPriority int, priorityCandidates, unprioritizedCandidates *[]candidateEntry, visibility scope.Context) {
	expanded := r.expandTierCandidates([]candidateEntry{{absIdx: absIdx, cred: cred}}, modelID)
	if len(expanded) == 1 && expanded[0].tier == nil {
		// A health poll replaced the breakdown between the caller's read and this one:
		// fall back to the scalar classification the non-tier path uses, never to an
		// unclassified candidate that would bypass the floor.
		effPriority := r.effectivePriorityWithOverrides(cred, modelID, visibility)
		if effPriority <= 0 {
			*unprioritizedCandidates = append(*unprioritizedCandidates, expanded[0])
			return
		}
		if effPriority < minPriority {
			monitoring.CredentialSelectionRejected.WithLabelValues("fallback_not_available").Inc()
			return
		}
		*priorityCandidates = append(*priorityCandidates, expanded[0])
		return
	}

	floor := -1
	for _, e := range expanded {
		if e.tier != nil && proxyTierUsable(e.tier) && (floor < 0 || e.tier.priority < floor) {
			floor = e.tier.priority
		}
	}
	if floor < 0 {
		// proxyTierUsable only covers the upstream's own view: every tier may look closed
		// there (the upstream has cascaded past them) while this router's cumulative gate
		// still admits the cheapest one. Keep all tiers and let liveCandidates — which owns
		// that gate — decide; dropping them here would end the retry early.
		*priorityCandidates = append(*priorityCandidates, expanded...)
		return
	}
	if floor != minPriority {
		// The cheapest usable tier is not the floor the chain arrived with: either the tier
		// it moved past recovered (floor below) or the cheap tiers it demanded are gone
		// upstream (floor above). Restart the cascade at the cheapest usable tier — a stale
		// floor would either skip a cheaper tier the upstream serves again or dead-end on
		// one it no longer serves. Tiers below it that are usable stay out of this hop; the
		// next retry in the chain re-evaluates them from the new floor.
		minPriority = floor
	}

	for _, e := range expanded {
		if e.tier == nil {
			*priorityCandidates = append(*priorityCandidates, e)
			continue
		}
		if !proxyTierUsable(e.tier) {
			monitoring.CredentialSelectionRejected.WithLabelValues("rate_limit").Inc()
			continue
		}
		if e.tier.priority < minPriority {
			monitoring.CredentialSelectionRejected.WithLabelValues("fallback_not_available").Inc()
			continue
		}
		*priorityCandidates = append(*priorityCandidates, e)
	}
}

// proxyTierUsable mirrors the availability checks liveCandidates applies to a tier
// candidate (real upstream ban and the upstream's own saturation view), without the
// local rate-limit gate: this only decides how to classify the candidate for the cascade,
// the actual admission still happens in liveCandidates.
func proxyTierUsable(tc *tierCandidate) bool {
	if tc.banned {
		return false
	}
	if tc.ownLimitRPM > 0 && tc.ownCurrentRPM >= tc.ownLimitRPM {
		return false
	}
	if tc.ownLimitTPM > 0 && tc.ownCurrentTPM >= tc.ownLimitTPM {
		return false
	}
	return true
}

func (r *RoundRobin) hasModel(credentialName, modelID string, visibility scope.Context) bool {
	if scoped, ok := r.modelChecker.(interface {
		HasModelScoped(credentialName, modelID string, visibility scope.Context) bool
	}); ok {
		return scoped.HasModelScoped(credentialName, modelID, visibility)
	}
	return r.modelChecker.HasModel(credentialName, modelID)
}

// selectPriorityGroupCandidate picks a live candidate from candidates using priority-group
// cascading: candidates are bucketed by priorityOf (ascending), and SWRR runs within the
// lowest-priority group that has at least one live (not banned, not rate-limited) member.
// A group cascades to the next only when every member of the current group is currently
// down — so partial degradation (some group members down) keeps serving that same group
// instead of moving to the next one.
//
// priorityOf selects the grouping key: primaryPriority for the primary pool (explicit
// priority: field only), effectivePriority for the retry cascade (also fallback_priority).
//
// keyBase supplies the non-priority, non-scope fields of the SWRR schedKey (model,
// fallback/proxy-only flags, required type, excluding); this function fills in
// keyBase.priority and keyBase.scopeKey per selected group so each priority tier gets its
// own independent SWRR cycle, keyed by that tier's full (structural) membership so the
// cycle survives transient bans/unbans within the tier.
//
// Returns (cred, found, rateLimitHit). found is true only on a successful pick; when every
// group is fully down, found is false and the caller decides between ErrRateLimitExceeded
// and ErrNoCredentialsAvailable using rateLimitHit.
func (r *RoundRobin) selectPriorityGroupCandidate(modelID string, candidates []candidateEntry, keyBase schedKey, priorityOf func(*config.CredentialConfig, string) int, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, bool, bool) {
	if len(candidates) == 0 {
		return nil, false, false
	}
	// An identity with metadata overrides keys its own rotation state; keep that
	// suffix on every priority group's cycle (they are separate schedKeys).
	overrideKey := scopeOverrideKey(visibility)

	groups := make(map[int][]candidateEntry, len(candidates))
	priorities := make([]int, 0, len(candidates))
	for _, c := range candidates {
		// A tier candidate (Design B) carries its own priority — the tier the upstream
		// serves this model from. Otherwise priorityOf resolves the credential's group:
		// a per-model priority learned from an upstream /health poll for proxy/AIR
		// credentials (learnedProxyPriority in weighted.go), else its static priority:.
		p := priorityOf(c.cred, modelID)
		if c.tier != nil {
			p = c.tier.priority
		}
		if _, ok := groups[p]; !ok {
			priorities = append(priorities, p)
		}
		groups[p] = append(groups[p], c)
	}
	sort.Ints(priorities)

	rateLimitHit := false
	for _, p := range priorities {
		group := groups[p]
		live, groupRateLimitHit := r.liveCandidates(modelID, group)
		if groupRateLimitHit {
			rateLimitHit = true
		}
		if len(live) == 0 {
			// Whole group is currently down (banned or rate-limited) — cascade to the
			// next priority group.
			continue
		}

		key := keyBase
		key.priority = p
		key.scopeKey = candidateCycleKey(group)
		if overrideKey != "" {
			key.scopeKey += "\x00ov:" + overrideKey
		}
		cred, err := r.selectWeightedLiveCandidate(modelID, live, key, groupRateLimitHit, visibility, lease)
		if err == nil {
			return cred, true, rateLimitHit
		}
		// live is non-empty here, so selectWeightedLiveCandidate's only failure mode
		// is every member losing the atomic TryAllowAll race in its Phase 3 loop (the
		// len(live)==0 short-circuit at its top can't fire) — always ErrRateLimitExceeded,
		// never ErrNoCredentialsAvailable. That's a real possibility near RPM/TPM limits
		// under concurrency: liveCandidates' non-recording precheck can pass for several
		// candidates that then all fail the atomic recheck. Previously this returned
		// immediately with that error, which surfaced as a 429 to the caller even when a
		// lower-priority group had full untouched capacity — the flat pool this cascade
		// replaced would have kept trying other candidates instead. Record the hit and
		// keep cascading; the caller falls back to ErrNoCredentialsAvailable only if
		// rateLimitHit never got set at all.
		rateLimitHit = true
	}
	return nil, false, rateLimitHit
}

func (r *RoundRobin) selectPriorityRetryCandidateLocked(modelID string, candidates []candidateEntry, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, bool, bool) {
	keyBase := r.schedKeyFor(modelID, false, false, "", true, "")
	priorityOf := func(cred *config.CredentialConfig, modelID string) int {
		return r.effectivePriorityWithOverrides(cred, modelID, visibility)
	}
	return r.selectPriorityGroupCandidate(modelID, candidates, keyBase, priorityOf, visibility, lease)
}

func (r *RoundRobin) selectUnprioritizedRetryCandidateLocked(modelID string, candidates []candidateEntry, priorRateLimitHit bool, visibility scope.Context, lease *ratelimit.RPMLease) (*config.CredentialConfig, error) {
	if len(candidates) == 0 {
		if priorRateLimitHit {
			return nil, ErrRateLimitExceeded
		}
		return nil, ErrNoCredentialsAvailable
	}

	live, rateLimitHit := r.liveCandidates(modelID, candidates)
	rateLimitHit = rateLimitHit || priorRateLimitHit
	if len(live) == 0 {
		if rateLimitHit {
			return nil, ErrRateLimitExceeded
		}
		return nil, ErrNoCredentialsAvailable
	}

	key := withOverrideKey(r.schedKeyFor(modelID, false, false, "", true, candidateCycleKey(candidates)), visibility)
	key.priority = -1
	return r.selectWeightedLiveCandidate(modelID, live, key, rateLimitHit, visibility, lease)
}

// credentialRateLimited reports whether the credential is currently over its
// own RPM/TPM limit for modelID (or for the credential as a whole when the
// model has no separate limit). It is the same check liveCandidates performs,
// but for one named credential rather than a candidate list -- used to tell
// "this credential cannot take another request right now" apart from "this
// credential does not serve the model" for a credential that was already tried
// and therefore no longer part of the search.
func (r *RoundRobin) credentialRateLimited(credentialName, modelID string) bool {
	if r.rateLimiter == nil {
		return false
	}
	if !r.rateLimiter.CanAllow(credentialName) || !r.rateLimiter.AllowTokens(credentialName) {
		return true
	}
	if modelID == "" {
		return false
	}
	return !r.rateLimiter.CanAllowModel(credentialName, modelID) ||
		!r.rateLimiter.AllowModelTokens(credentialName, modelID)
}

// hasTriedPriorityCredential reports whether this retry chain has already dispatched to
// a credential with a real priority tier (not a fallback/proxy credential, whose tiers are
// a different mechanism). Used by NextRetryForModelExcludingScoped to narrow a later
// unprioritized node to the unprioritized pool instead of reopening the full priority
// search and possibly landing on an unrelated tier this chain never cascaded through.
func (r *RoundRobin) hasTriedPriorityCredential(modelID string, attempted map[string]bool, visibility scope.Context) bool {
	if len(attempted) == 0 {
		return false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()

	for name, tried := range attempted {
		if !tried {
			continue
		}
		cred := r.getCredentialByName(name)
		// A per-model override can put an otherwise unprioritized credential into a real
		// tier, so the resolved tier (not the credential's own field) decides here too.
		if cred != nil && r.effectivePriorityWithOverrides(cred, modelID, visibility) > 0 && !cred.IsFallback && !cred.IsProxyLike() {
			return true
		}
	}
	return false
}

// SetHealthChecker installs the account-liveness view used when picking
// credentials. Nil-safe callers do not exist: a no-op checker is the default,
// so tests and disabled setups keep behaving as before.
func (r *RoundRobin) SetHealthChecker(hc HealthChecker) {
	r.health = hc
}

func (r *RoundRobin) RecordResponse(credentialName, modelID string, statusCode int) {
	r.fail2ban.RecordResponse(credentialName, modelID, statusCode)
}

func (r *RoundRobin) BanUntil(credentialName, modelID string, statusCode int, until time.Time, reason string) {
	r.fail2ban.BanUntil(credentialName, modelID, statusCode, until, reason)
}

// IsTopPriorityForModel reports whether credentialName sits in the best
// (lowest-numbered) primary priority group among the non-fallback credentials
// that serve modelID, are visible to visibility and are not in exclude. Bans and
// rate limits do not matter: the tier is a property of the configuration, so a
// credential that only serves because the primary tier is down is not "top".
func (r *RoundRobin) IsTopPriorityForModel(credentialName, modelID string, exclude map[string]bool, visibility scope.Context) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()

	target := r.getCredentialByName(credentialName)
	if target == nil || target.IsFallback {
		return false
	}
	checkModels := modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled()
	mine := r.primaryPriorityWithOverrides(target, modelID, visibility)
	for i := range r.credentials {
		c := &r.credentials[i]
		if c.Name == credentialName || c.IsFallback || exclude[c.Name] || !c.VisibleTo(visibility) {
			continue
		}
		if checkModels && !r.hasModel(c.Name, modelID, visibility) {
			continue
		}
		if r.primaryPriorityWithOverrides(c, modelID, visibility) < mine {
			return false
		}
	}
	return true
}

// HasCredential reports whether a credential with this name is configured
// (static or DB-sourced).
func (r *RoundRobin) HasCredential(credentialName string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.getCredentialByName(credentialName) != nil
}

// AdminBan bans a credential for one model, or for every model when modelID is
// empty or fail2ban.WildcardModel. A ttl of 0 means until AdminUnban.
func (r *RoundRobin) AdminBan(credentialName, modelID string, ttl time.Duration, reason string) fail2ban.BanPair {
	return r.fail2ban.AdminBan(credentialName, modelID, ttl, reason)
}

// AdminUnban lifts admin/automatic bans and returns how many active bans were
// removed. An empty modelID removes every ban of the credential.
func (r *RoundRobin) AdminUnban(credentialName, modelID string) int {
	return r.fail2ban.AdminUnban(credentialName, modelID)
}

// GetActiveBans returns the currently active bans ordered by credential and model.
func (r *RoundRobin) GetActiveBans() []fail2ban.BanPair {
	return r.fail2ban.GetActiveBans()
}

func (r *RoundRobin) GetCredentialsSnapshot() []config.CredentialConfig {
	r.mu.RLock()
	defer r.mu.RUnlock()
	creds := make([]config.CredentialConfig, len(r.credentials))
	copy(creds, r.credentials)
	return creds
}

// CredentialNamesMatching returns the names of the credentials match accepts,
// in configuration order, without copying the configs (GetCredentialsSnapshot
// does): cheap enough for the per-request routing filters.
func (r *RoundRobin) CredentialNamesMatching(match func(*config.CredentialConfig) bool) []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var names []string
	for i := range r.credentials {
		if match(&r.credentials[i]) {
			names = append(names, r.credentials[i].Name)
		}
	}
	return names
}

func (r *RoundRobin) GetAvailableCount() int {
	r.mu.RLock()
	defer r.mu.RUnlock()

	count := 0
	for _, cred := range r.credentials {
		if cred.VisibleTo(scope.AdminContext()) && !r.fail2ban.HasAnyBan(cred.Name) {
			count++
		}
	}
	return count
}

func (r *RoundRobin) GetBannedCount() int {
	return r.fail2ban.GetBannedCount()
}

// GetBannedPairs returns all currently banned credential+model pairs with error details
func (r *RoundRobin) GetBannedPairs() []fail2ban.BanPair {
	return r.fail2ban.GetBannedPairs()
}

// UpdateDBCredentials atomically replaces the DB-sourced portion of the credential list.
// Static (YAML-defined) credentials are always preserved unchanged.
// New credentials are registered in the rate limiter; stale entries are left in the rate
// limiter but will never be selected since they are absent from the credential list.
func (r *RoundRobin) UpdateDBCredentials(dbCreds []config.CredentialConfig) {
	r.mu.Lock()
	defer r.mu.Unlock()

	existing := make(map[string]config.CredentialConfig, len(r.credentials))
	for _, credential := range r.credentials {
		existing[credential.Name] = credential
	}

	// Build name set of static creds so we can skip duplicates from DB.
	staticNames := make(map[string]bool, len(r.staticCreds))
	for _, c := range r.staticCreds {
		staticNames[c.Name] = true
	}

	// Filter out DB creds that clash with static names.
	filtered := make([]config.CredentialConfig, 0, len(dbCreds))
	for _, c := range dbCreds {
		if !staticNames[c.Name] {
			filtered = append(filtered, c)
		}
	}

	// DB credentials never pass through config.Validate, so apply the same
	// is_fallback → FallbackPriorityGroup pinning here.
	config.NormalizeFallbackPriorities(filtered)

	// Merge static + new DB creds.
	newCreds := append(append([]config.CredentialConfig(nil), r.staticCreds...), filtered...)
	if len(newCreds) == 0 {
		// Nothing to update — keep existing credentials to avoid empty-list panics.
		return
	}
	for i := range newCreds {
		preserveProviderScopeMetadata(&newCreds[i], existing[newCreds[i].Name])
	}

	// Upsert rate-limiter limits for all DB creds (not just new ones).
	// AddCredentialWithTPM overwrites the existing entry, so calling it every sync
	// guarantees that RPM/TPM changes in DB are picked up immediately.
	for _, c := range filtered {
		tpm := c.TPM
		if tpm == 0 {
			tpm = -1
		}
		r.rateLimiter.AddCredentialWithTPM(c.Name, c.RPM, tpm)
	}

	// Rebuild the O(1) index.
	newIndex := make(map[string]int, len(newCreds))
	newFold := make(map[string]int, len(newCreds))
	for i, c := range newCreds {
		newIndex[c.Name] = i
		newFold[strings.ToLower(c.Name)] = i
	}

	r.credentials = newCreds
	r.credentialIndex = newIndex
	r.credentialFold = newFold
}

func preserveProviderScopeMetadata(next *config.CredentialConfig, previous config.CredentialConfig) {
	if !next.IsProxyLike() {
		return
	}
	if next.SameProviderIdentity(previous) {
		next.ProviderScopes = append([]string(nil), previous.ProviderScopes...)
		next.ProviderDeniedScopes = append([]string(nil), previous.ProviderDeniedScopes...)
		next.ProviderScopeExpression = scope.NormalizeExpression(previous.ProviderScopeExpression)
		next.ProviderScopeKnown = previous.ProviderScopeKnown
		return
	}
	if next.ProviderScopeExpression == nil && len(next.ProviderScopes) == 0 && len(next.ProviderDeniedScopes) == 0 {
		next.ProviderScopeExpression = scope.FalseExpression()
	}
}

// validateFallbackConfiguration validates fallback credential configuration
// Logs count of fallback credentials
func (r *RoundRobin) validateFallbackConfiguration() {
	fallbackCount := 0
	for _, cred := range r.credentials {
		if cred.IsFallback {
			fallbackCount++
		}
	}

	if fallbackCount == 0 {
		r.logger.Info("No fallback credentials configured")
	} else {
		r.logger.Info("Fallback credential validation completed",
			"total_credentials", len(r.credentials),
			"fallback_credentials", fallbackCount,
		)
	}
}
