package balancer

import (
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/scope"
)

// swrrNode holds the smooth weighted round-robin state for a single credential.
type swrrNode struct {
	current int
}

// schedKey identifies an independent SWRR cycle. Using a comparable struct (rather than a
// formatted string) keeps it allocation-free on the selection hot path.
type schedKey struct {
	model        string
	fallbackOnly bool
	proxyOnly    bool
	reqType      config.ProviderType
	excluding    bool
	priority     int
	scopeKey     string
}

// swrrState is the SWRR scheduler for one schedKey. Nodes are keyed by credential name so
// the live set can be reconciled cheaply on every request.
type swrrState struct {
	nodes    map[string]*swrrNode
	lastUsed time.Time // updated on every swrrStateFor lookup; see PruneStaleSWRRState
}

func newSWRRState() *swrrState {
	return &swrrState{nodes: make(map[string]*swrrNode), lastUsed: time.Now()}
}

// advance reconciles the live node set, accumulates effective weight into each live node's
// running counter (nginx smooth weighted round-robin), and returns the total live weight.
// Banned/excluded credentials are absent from liveWeights, so they neither accumulate
// (which would cause a burst when they recover) nor get selected.
func (s *swrrState) advance(liveWeights map[string]int) int {
	for name := range s.nodes {
		if _, ok := liveWeights[name]; !ok {
			delete(s.nodes, name)
		}
	}
	total := 0
	for name, w := range liveWeights {
		n, ok := s.nodes[name]
		if !ok {
			n = &swrrNode{}
			s.nodes[name] = n
		}
		n.current += w
		total += w
	}
	return total
}

// commit charges the selected credential the total live weight, the SWRR step that keeps
// long-run selection proportional to configured weights.
func (s *swrrState) commit(name string, total int) {
	if n, ok := s.nodes[name]; ok {
		n.current -= total
	}
}

func (s *swrrState) currentOf(name string) int {
	if n, ok := s.nodes[name]; ok {
		return n.current
	}
	return 0
}

// schedKeyFor builds the SWRR cycle key. The model is only part of the key when model
// filtering is active; otherwise every model shares one candidate set, so they must share
// one cycle too – keeping the key out avoids unbounded map growth from arbitrary model
// names. overrideKey is the non-empty identity key for a scope that carries per-credential
// priority/weight overrides, so identities with different overrides do not share one
// rotation state; an empty overrideKey (no overrides) keeps the historical key exactly.
// Must be called with r.mu held.
func (r *RoundRobin) schedKeyFor(modelID string, allowOnlyFallback, allowOnlyProxy bool, requiredType config.ProviderType, excluding bool, scopeKey string) schedKey {
	model := modelID
	if model == "" || r.modelChecker == nil || !r.modelChecker.IsEnabled() {
		model = ""
	}
	return schedKey{model: model, fallbackOnly: allowOnlyFallback, proxyOnly: allowOnlyProxy, reqType: requiredType, excluding: excluding, scopeKey: scopeKey}
}

// scopeOverrideKey returns an identity's non-empty override key when its scope carries
// per-credential priority/weight overrides ("" otherwise, so override-free requests keep
// sharing the historical SWRR cycles).
func scopeOverrideKey(visibility scope.Context) string {
	if !visibility.HasCredentialOverrides() {
		return ""
	}
	return visibility.Key()
}

// withOverrideKey folds scopeOverrideKey into a SWRR cycle key base: an identity with
// overrides keys its own cycle, while everyone without overrides shares the base.
func withOverrideKey(keyBase schedKey, visibility scope.Context) schedKey {
	if override := scopeOverrideKey(visibility); override != "" {
		keyBase.scopeKey += "\x00ov:" + override
	}
	return keyBase
}

// swrrStateFor returns (creating if needed) the SWRR scheduler for a selection cycle.
// Must be called with r.mu held.
//
// r.swrr is never pruned by removing unreachable keys as they go stale, only by
// PruneStaleSWRRState — schedKey.priority and .scopeKey (candidateCycleKey, the sorted
// membership of a priority group) are both derived from effectivePriority(), which for
// proxy/AIR credentials can fluctuate as an upstream's health-learned priority changes
// (sub-credentials banning/unbanning). Each distinct (priority, membership) combination
// ever observed leaves its own entry behind once priority moves on, so a caller that
// only touches lastUsed here and never removes entries would grow this map without
// bound over a long-running process's lifetime.
func (r *RoundRobin) swrrStateFor(key schedKey) *swrrState {
	st, ok := r.swrr[key]
	if !ok {
		st = newSWRRState()
		r.swrr[key] = st
	}
	st.lastUsed = time.Now()
	return st
}

// PruneStaleSWRRState removes SWRR scheduler entries not looked up (via swrrStateFor)
// within maxAge, returning the count removed. Intended to be called periodically from a
// background updater (see cmd/server/main.go's startProxyStatsUpdater) — selection
// itself never prunes, so without a periodic external caller r.swrr grows unbounded per
// swrrStateFor's doc comment.
func (r *RoundRobin) PruneStaleSWRRState(maxAge time.Duration) int {
	r.mu.Lock()
	defer r.mu.Unlock()

	cutoff := time.Now().Add(-maxAge)
	removed := 0
	for key, st := range r.swrr {
		// !After rather than Before so maxAge:0 honestly means "prune everything":
		// with a coarse monotonic clock (Windows, ~500µs steps) lastUsed and cutoff
		// can land in the same tick, and a strict Before would spare the entry.
		if !st.lastUsed.After(cutoff) {
			delete(r.swrr, key)
			removed++
		}
	}
	return removed
}

// EffectiveWeight resolves the weighted round-robin fallback chain: model-level override,
// then credential default, then 1.
func EffectiveWeight(modelWeight, credWeight int) int {
	if modelWeight > 0 {
		return modelWeight
	}
	if credWeight > 0 {
		return credWeight
	}
	return 1
}

// learnedProxyPriority returns the per-model priority learned from an upstream /health
// poll for a proxy/AIR credential (e.g. ru01's "grant-pol01"/"comet-ger01" proxy
// credentials picking up per-model priority from pol01/ger01). ok is false when there is
// no upstream to poll, the model checker is off, or nothing has been learned yet.
//
// A learned priority of 0 (the upstream serves the model in its best group) is a real,
// authoritative value — ok is true and callers must use it, not fall through to the
// credential's static priority: field. See internal/models/manager.go
// (LearnedModelPriorityForCredential) for the matching contract note.
func (r *RoundRobin) learnedProxyPriority(cred *config.CredentialConfig, modelID string) (int, bool) {
	if modelID != "" && cred.IsProxyLike() && r.modelChecker != nil && r.modelChecker.IsEnabled() {
		return r.modelChecker.LearnedModelPriorityForCredential(modelID, cred.Name)
	}
	return 0, false
}

// configuredModelPriority returns the static per-(model, credential) priority override
// (models[].priority / air_priority). ok is false when unset, when the model checker is
// off, or when the override must not apply:
//   - proxy/AIR credentials: their per-model tier is learned from the upstream's /health
//     (Design B) and the upstream node is authoritative;
//   - is_fallback credentials: they are pinned to FallbackPriorityGroup and must stay
//     last. Config.Validate rejects the combination for an explicit credential, but a
//     global model entry (no credential) would otherwise reach fallback credentials.
func (r *RoundRobin) configuredModelPriority(cred *config.CredentialConfig, modelID string) (int, bool) {
	if modelID == "" || cred.IsProxyLike() || cred.IsFallback {
		return 0, false
	}
	if r.modelChecker == nil || !r.modelChecker.IsEnabled() {
		return 0, false
	}
	return r.modelChecker.GetConfiguredModelPriorityForCredential(modelID, cred.Name)
}

// primaryPriority resolves the primary-pool priority group for cred: the learned
// per-model proxy priority if any, else a per-model override, else the explicit
// `priority:` field (Priority).
// Unlike effectivePriority it never falls back to fallback_priority — that field is a
// retry-only ordering knob (docs/advanced/balancing.md "fallback_priority"), and folding
// it into primary-pool grouping silently turns every existing fallback_priority config
// into hard primary priority steps on upgrade (a flat weighted pool becomes exclusive
// tiers). Primary-pool grouping opts in only via the explicit priority: field.
func (r *RoundRobin) primaryPriority(cred *config.CredentialConfig, modelID string) int {
	return r.primaryPriorityBase(cred, modelID)
}

// primaryPriorityWithOverrides is primaryPriority with the identity's metadata
// overrides (credential_priority from key/team/organization). The identity's
// override is the most specific statement and wins over the router's own
// cascade (learned proxy tier, models[].priority, then the credential's own
// priority). It still does not apply to is_fallback credentials (pinned last)
// or proxy/AIR credentials' learned cascade.
func (r *RoundRobin) primaryPriorityWithOverrides(cred *config.CredentialConfig, modelID string, visibility scope.Context) int {
	if cred == nil {
		return 0
	}
	if priority, ok := visibility.CredentialPriorityFor(cred.Name); ok && !cred.IsFallback && !cred.IsProxyLike() {
		return priority
	}
	return r.primaryPriorityBase(cred, modelID)
}

// primaryPriorityBase resolves the router's own primary-pool priority for a
// credential: learned proxy tier, then models[].priority, then the explicit
// priority field.
func (r *RoundRobin) primaryPriorityBase(cred *config.CredentialConfig, modelID string) int {
	if p, ok := r.learnedProxyPriority(cred, modelID); ok {
		return p
	}
	if p, ok := r.configuredModelPriority(cred, modelID); ok {
		return p
	}
	return cred.Priority
}

// effectivePriority resolves the priority tier for the retry cascade: the learned
// per-model proxy priority if any, else a per-model override, else the credential's
// static EffectivePriority() (which does include fallback_priority — retry ordering is
// exactly what that field was always for).
func (r *RoundRobin) effectivePriority(cred *config.CredentialConfig, modelID string) int {
	return r.effectivePriorityBase(cred, modelID)
}

// effectivePriorityBase resolves the router's own retry-cascade tier for a
// credential: learned proxy tier, then models[].priority, then EffectivePriority().
func (r *RoundRobin) effectivePriorityBase(cred *config.CredentialConfig, modelID string) int {
	if p, ok := r.learnedProxyPriority(cred, modelID); ok {
		return p
	}
	if p, ok := r.configuredModelPriority(cred, modelID); ok {
		return p
	}
	return cred.EffectivePriority()
}

// effectivePriorityWithOverrides is effectivePriority with the identity's
// metadata overrides (credential_priority). Same precedence as
// primaryPriorityWithOverrides; an override states the retry tier too, so a
// key/team/organization can order the whole cascade.
func (r *RoundRobin) effectivePriorityWithOverrides(cred *config.CredentialConfig, modelID string, visibility scope.Context) int {
	if cred == nil {
		return 0
	}
	if priority, ok := visibility.CredentialPriorityFor(cred.Name); ok && !cred.IsFallback && !cred.IsProxyLike() {
		return priority
	}
	return r.effectivePriorityBase(cred, modelID)
}

// candidateWeight is the SWRR weight for one selection candidate: a tier candidate
// (Design B) uses its learned tier weight (the summed weight of the upstream leaf
// credentials in that tier), everything else falls through to effectiveWeight.
func (r *RoundRobin) candidateWeight(c candidateEntry, modelID string) int {
	if c.tier != nil && c.tier.weight > 0 {
		return c.tier.weight
	}
	return r.effectiveWeightBase(c.cred, modelID)
}

// candidateWeightWithOverrides is candidateWeight with the identity's metadata
// weight override (credential_weight). An explicit weight beats the learned
// tier weight too: the operator named the share they want for this identity.
func (r *RoundRobin) candidateWeightWithOverrides(c candidateEntry, modelID string, visibility scope.Context) int {
	if weight, ok := visibility.CredentialWeightFor(c.cred.Name); ok {
		return weight
	}
	if c.tier != nil && c.tier.weight > 0 {
		return c.tier.weight
	}
	return r.effectiveWeightBase(c.cred, modelID)
}

// effectiveWeight resolves the weight for a (credential, model) pair, mirroring how RPM
// is resolved: model-level override first, then the credential default, then 1.
func (r *RoundRobin) effectiveWeight(cred *config.CredentialConfig, modelID string) int {
	return r.effectiveWeightBase(cred, modelID)
}

// effectiveWeightBase resolves the router's own weight for a (credential, model)
// pair: model-level override first, then the credential default, then 1.
func (r *RoundRobin) effectiveWeightBase(cred *config.CredentialConfig, modelID string) int {
	modelWeight := 0
	if modelID != "" && r.modelChecker != nil && r.modelChecker.IsEnabled() {
		modelWeight = r.modelChecker.GetModelWeightForCredential(modelID, cred.Name)
	}
	return EffectiveWeight(modelWeight, cred.Weight)
}

// effectiveWeightWithOverrides is effectiveWeight with the identity's metadata
// weight override (credential_weight) taking precedence over the model-level
// override, the credential's own weight and the default 1.
func (r *RoundRobin) effectiveWeightWithOverrides(cred *config.CredentialConfig, modelID string, visibility scope.Context) int {
	if weight, ok := visibility.CredentialWeightFor(cred.Name); ok {
		return weight
	}
	return r.effectiveWeightBase(cred, modelID)
}
