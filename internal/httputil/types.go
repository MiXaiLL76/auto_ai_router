package httputil

import (
	"time"

	"github.com/mixaill76/auto_ai_router/internal/scope"
)

// ProxyHealthResponse represents the JSON response from /health endpoint
type ProxyHealthResponse struct {
	Status               string                           `json:"status"`
	CredentialsAvailable int                              `json:"credentials_available"`
	CredentialsBanned    int                              `json:"credentials_banned"`
	TotalCredentials     int                              `json:"total_credentials"`
	Credentials          map[string]CredentialHealthStats `json:"credentials"`
	Models               map[string]ModelHealthStats      `json:"models"`
	// AirConfig reports the air_price_profile / air_model_catalog /
	// air_rollout state this router currently has loaded from
	// LiteLLM_Config. Omitted entirely when litellm_db.sync_config is off
	// (nil, so the existing response shape is unchanged for every caller
	// not using this feature).
	AirConfig *AirConfigHealth `json:"air_config,omitempty"`
}

// AirConfigHealth is the /health snapshot of this router's air_* state: an
// operator promoting a migration stage (shadow -> canary -> full) can
// confirm what version/digest is actually installed, and which rollout
// mode is active, without reading logs or the database directly.
type AirConfigHealth struct {
	// PriceProfiles is keyed by price_profile_id (air_org_policy.price_profile_id
	// / config.yaml's price_profile_id), not by organization -- several
	// organizations routinely share one profile.
	PriceProfiles map[string]AirPriceProfileHealth `json:"price_profiles,omitempty"`
	// Catalog is nil until a usable air_model_catalog version has loaded at
	// least once (see models.ModelCatalogStore's zero value).
	Catalog *AirCatalogHealth `json:"catalog,omitempty"`
	Rollout AirRolloutHealth  `json:"rollout"`
}

// AirPriceProfileHealth is one price profile's currently loaded version.
type AirPriceProfileHealth struct {
	Version string `json:"version"`
	SHA256  string `json:"sha256"`
	// Stale is true when the most recent air config sync could not refresh
	// this profile (see models.PriceProfileVersion) -- it is still served
	// for shadow comparison/diagnostics, but canary/full billing falls back
	// to the file-sourced price instead of this version.
	Stale bool `json:"stale,omitempty"`
}

// AirCatalogHealth is the currently loaded air_model_catalog version.
type AirCatalogHealth struct {
	Version string `json:"version"`
	SHA256  string `json:"sha256,omitempty"`
}

// AirRolloutStageHealth is one air_rollout component's (prices or catalog)
// current stage.
type AirRolloutStageHealth struct {
	Mode        string `json:"mode"`
	DBPercentBP int    `json:"db_percent_bp,omitempty"`
}

// AirRolloutHealth is the air_rollout row's two independent stages.
type AirRolloutHealth struct {
	Prices  AirRolloutStageHealth `json:"prices"`
	Catalog AirRolloutStageHealth `json:"catalog"`
}

// CredentialHealthStats represents health stats for a single credential
type CredentialHealthStats struct {
	Type       string `json:"type"`
	BaseURL    string `json:"base_url,omitempty"`
	IsFallback bool   `json:"is_fallback"`
	// IsProxyLike is the backend's own cred.IsProxyLike() verdict (proxy or air today),
	// exposed so dashboard code does not have to hardcode the list of proxy-like types
	// and drift when a new one is added.
	IsProxyLike       bool              `json:"is_proxy_like"`
	IsBanned          bool              `json:"is_banned"`
	Weight            int               `json:"weight"`
	FallbackPriority  int               `json:"fallback_priority,omitempty"`
	Priority          int               `json:"priority,omitempty"`
	Scopes            []string          `json:"scopes,omitempty"`
	DeniedScopes      []string          `json:"denied_scopes,omitempty"`
	ScopeExpression   *scope.Expression `json:"scope_expression,omitempty"`
	CurrentRPM        int               `json:"current_rpm"`
	CurrentTPM        int               `json:"current_tpm"`
	LimitRPM          int               `json:"limit_rpm"`
	LimitTPM          int               `json:"limit_tpm"`
	BannedErrorCounts map[int]int       `json:"banned_error_counts,omitempty"` // aggregated error counts from banned models
	// BanOrigin/BanReason/BanUntil describe why the credential is banned: the
	// admin ban if there is one, otherwise the automatic ban expiring last.
	// BanUntil is omitted for a permanent ban.
	BanOrigin string     `json:"ban_origin,omitempty"` // "admin" or "fail2ban"
	BanReason string     `json:"ban_reason,omitempty"`
	BanUntil  *time.Time `json:"ban_until,omitempty"`
}

// ModelPriorityTier is one learned primary-priority tier of a proxy/AIR credential for a
// model: the aggregate (summed) capacity + weight of all the upstream leaf credentials
// that serve the model at that priority. A proxy credential expands into one balancer
// candidate per tier (see internal/balancer candidate expansion), each in its own
// primary priority group with its own local rate-limit bucket, so this router can
// cascade off its own tier-1 saturation without waiting for the next /health poll.
type ModelPriorityTier struct {
	Priority   int  `json:"priority"`
	Weight     int  `json:"weight"`
	LimitRPM   int  `json:"limit_rpm"`
	LimitTPM   int  `json:"limit_tpm"`
	CurrentRPM int  `json:"current_rpm"`
	CurrentTPM int  `json:"current_tpm"`
	Banned     bool `json:"banned"` // every upstream leaf credential in this tier is currently banned
}

// ModelHealthStats represents health stats for a single model
type ModelHealthStats struct {
	Credential string `json:"credential"`
	// PriorityTiers is the per-tier breakdown for a proxy/AIR credential serving this
	// model from an upstream that itself spans several priority groups. Empty for a
	// direct provider credential (or an upstream with a single tier) — callers then fall
	// back to the scalar Priority/Weight/Limit* fields below as one implicit tier. A
	// downstream router reads this to keep the tier structure across chain hops.
	PriorityTiers []ModelPriorityTier `json:"priority_tiers,omitempty"`
	// RealCredential is the actual leaf credential serving this model behind a
	// proxy/AIR credential (e.g. Credential="router2", RealCredential="mock2"),
	// learned from that upstream's own /health response. Empty when Credential
	// already is the real one (not a proxy/AIR relay) — display code should
	// fall back to Credential in that case. Display-only, never used for routing.
	RealCredential string `json:"real_credential,omitempty"`
	Model          string `json:"model"`
	IsBanned       bool   `json:"is_banned"`
	Weight         int    `json:"weight"`
	Priority       int    `json:"priority,omitempty"`
	// PrioritySet marks Priority as authoritative. Priority has to keep its `omitempty`
	// (older peers ignore field presence of a 0 group, and 0 is the default group), so a
	// resolved tier of 0 would otherwise be indistinguishable from "not published":
	// EffectiveHealthPriority would then fall back to the credential's own — possibly
	// higher — tier. A router that resolved a per-model override to 0 sets this, and a
	// downstream reader must prefer Priority regardless of its value.
	PrioritySet     bool              `json:"priority_set,omitempty"`
	CurrentRPM      int               `json:"current_rpm"`
	CurrentTPM      int               `json:"current_tpm"`
	LimitRPM        int               `json:"limit_rpm"`
	LimitTPM        int               `json:"limit_tpm"`
	Scopes          []string          `json:"scopes,omitempty"`
	DeniedScopes    []string          `json:"denied_scopes,omitempty"`
	ScopeExpression *scope.Expression `json:"scope_expression,omitempty"`
	ErrorCodeCounts map[int]int       `json:"error_code_counts,omitempty"` // error code -> count when banned
	ProviderError   string            `json:"provider_error,omitempty"`
	BanUntil        *time.Time        `json:"ban_until,omitempty"`
	BanOrigin       string            `json:"ban_origin,omitempty"` // "admin" or "fail2ban"
}

// EffectiveHealthWeight resolves the health weight fallback chain:
// model-level override, then credential default, then 1.
func EffectiveHealthWeight(modelStats ModelHealthStats, credStats CredentialHealthStats) int {
	if modelStats.Weight > 0 {
		return modelStats.Weight
	}
	if credStats.Weight > 0 {
		return credStats.Weight
	}
	return 1
}

// EffectiveHealthPriority resolves the priority-group fallback chain for a model on this
// credential's connection, mirroring EffectiveHealthWeight: model-level priority, then
// the credential-level priority, then 0 (the default group). Only the explicit priority
// field is consulted — never fallback_priority — so a value learned here can safely drive
// a downstream proxy credential's primary-pool grouping (see balancer.primaryPriority);
// folding fallback_priority in would turn a retry-only knob into hard primary tiers.
//
// PrioritySet makes a published 0 authoritative: a router that resolved a per-model
// override to the default group reports priority: 0, and without the flag this would read
// as "no model priority" and silently promote the entry to the credential's own tier. It
// only distinguishes zero from absent — a negative value stays unset here rather than
// becoming the cheapest group on a downstream router.
func EffectiveHealthPriority(modelStats ModelHealthStats, credStats CredentialHealthStats) int {
	if modelStats.PrioritySet && modelStats.Priority >= 0 {
		return modelStats.Priority
	}
	if modelStats.Priority > 0 {
		return modelStats.Priority
	}
	if credStats.Priority > 0 {
		return credStats.Priority
	}
	return 0
}

// ModelHealthEntryLive reports whether the upstream leaf credential behind this
// /health model entry can take traffic for the model right now: not banned, and
// neither its RPM nor TPM budget currently exhausted. Mirrors the webui dashboard's
// isRowLive().
//
// A proxy credential learns a single scalar priority per model by MIN-folding its
// upstream's per-tier entries (internal/proxy/remote.go updateModelLimits). Folding in
// only *live* entries keeps that scalar tracking the tier the upstream is actually
// serving from: when the cheap tier is saturated the upstream has already cascaded to a
// pricier one, and MIN must rise with it so the local balancer can prefer a mid-priced
// alternative instead of over-sending to a proxy that only looks cheap.
func ModelHealthEntryLive(s ModelHealthStats) bool {
	if s.IsBanned {
		return false
	}
	if s.LimitRPM > 0 && s.CurrentRPM >= s.LimitRPM {
		return false
	}
	if s.LimitTPM > 0 && s.CurrentTPM >= s.LimitTPM {
		return false
	}
	return true
}

// ModelPriorityTierLive mirrors ModelHealthEntryLive for a single learned tier: not
// fully banned, and neither its aggregate RPM nor TPM budget exhausted.
func ModelPriorityTierLive(t ModelPriorityTier) bool {
	if t.Banned {
		return false
	}
	if t.LimitRPM > 0 && t.CurrentRPM >= t.LimitRPM {
		return false
	}
	if t.LimitTPM > 0 && t.CurrentTPM >= t.LimitTPM {
		return false
	}
	return true
}
