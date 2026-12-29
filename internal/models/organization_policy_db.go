package models

import (
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
)

// dbOrganizationPolicyWarnings holds the (organization, error) pairs
// already warned about, so a row stuck failing the same way logs once per
// distinct failure instead of on every sync cycle -- the same reasoning and
// mechanism as internal/proxy's missingPriceReferenceWarnings. A row that
// starts failing a different way (a different error message) is a
// different key, so it is free to warn again.
var dbOrganizationPolicyWarnings sync.Map

// dbOrganizationPolicyPrereqWarned dedups the one log line BuildDBOrganizationPolicies
// emits for as long as opts' litellm_db prerequisites stay unmet, instead of
// repeating it every sync cycle. Reset once the prerequisites are met again,
// so a later regression warns afresh.
var dbOrganizationPolicyPrereqWarned atomic.Bool

// BuildDBOrganizationPolicies decodes every air_org_policy row into an
// *OrganizationPolicy, skipping (and logging once) any row whose price
// profile has not resolved in priceProfileStore yet, or that fails the same
// allowlist/mapping validation LoadOrganizationPolicies enforces for
// config.yaml. One bad row must not prevent every other organization's row
// from being applied this cycle; OrganizationPolicyStore.Replace keeps the
// previous value (marked Stale) for any organization this call omits, so a
// transient failure degrades the same way a stuck price-profile sync does.
//
// opts gates the whole call exactly the way LoadOrganizationPolicies gates
// config.yaml's organization_policies: custom-priced policies depend on
// spend logs actually being written, so sync_config being on is not enough
// on its own. Unlike the file loader (which fails startup), an unmet
// prerequisite here returns no policies at all rather than erroring the
// whole sync cycle -- the operator fixes the config and the next cycle
// picks DB organizations up, instead of load_db_models being held hostage
// by an organization_policies misconfiguration.
func BuildDBOrganizationPolicies(
	orgPolicies map[string]queries.AirOrgPolicy,
	manager *Manager,
	priceProfileStore *PriceProfileStore,
	opts OrganizationPolicyLoadOptions,
	logger *slog.Logger,
) map[string]*OrganizationPolicy {
	if len(orgPolicies) == 0 {
		return nil
	}
	if !opts.LiteLLMDBEnabled || !opts.LiteLLMDBRequired || opts.DisableSpendLogsWrite {
		if !dbOrganizationPolicyPrereqWarned.Swap(true) && logger != nil {
			logger.Warn("Air config sync: air_org_policy rows present but litellm_db prerequisites (enabled, is_required, !disable_spend_logs_write) are not all met; ignoring every row until they are (logged once)",
				"organizations_seen", len(orgPolicies))
		}
		return nil
	}
	dbOrganizationPolicyPrereqWarned.Store(false)

	result := make(map[string]*OrganizationPolicy, len(orgPolicies))
	for organizationID, row := range orgPolicies {
		policy, err := buildDBOrganizationPolicy(organizationID, row, manager, priceProfileStore)
		if err != nil {
			warnDBOrganizationPolicyOnce(logger, organizationID, err)
			continue
		}
		result[organizationID] = policy
	}
	return result
}

// buildDBOrganizationPolicy mirrors LoadOrganizationPolicies' per-policy
// construction, except the price source is whatever priceProfileStore
// currently holds for row.PriceProfileID (a DB-sourced air_price_profile
// version) instead of a model_prices_link file -- an air_org_policy row has
// no file counterpart to load from.
func buildDBOrganizationPolicy(
	organizationID string,
	row queries.AirOrgPolicy,
	manager *Manager,
	priceProfileStore *PriceProfileStore,
) (*OrganizationPolicy, error) {
	responseCostMode, err := config.ParseResponseCostMode(row.ResponseCostMode)
	if err != nil {
		return nil, fmt.Errorf("response_cost_mode: %w", err)
	}
	policy := &OrganizationPolicy{
		OrganizationID:            organizationID,
		ResponseCostMode:          responseCostMode,
		ReturnResponseCostInBody:  row.ReturnResponseCostInBody,
		credentialDenylist:        filterNonEmptyStrings(row.CredentialDenylist),
		disableAutoCacheControl:   row.DisableAutoCacheControl,
		disableForceStreamForTTFT: row.DisableForceStreamForTTFT,
		VATIncluded:               row.VATIncluded,
	}
	if row.PriceProfileID == "" {
		// Mirrors config.ValidateOrganizationPolicies: model overrides
		// require a price profile. Without this check a row that sets
		// restrictions but no price_profile_id would silently install as
		// an unrestricted simple policy (HasCustomPricing() false skips
		// every organization model check on admission) instead of being
		// rejected the way the equivalent config.yaml entry is.
		if row.AllowlistSet || len(row.ModelAllowlist) > 0 || len(row.ModelMappings) > 0 {
			return nil, fmt.Errorf("model_allowlist/model_mappings/allowlist_set require a price_profile_id")
		}
		return policy, nil
	}
	if manager == nil || priceProfileStore == nil {
		return nil, fmt.Errorf("price profile %q: no model manager or price profile store wired", row.PriceProfileID)
	}
	profile, ok := priceProfileStore.Profile(row.PriceProfileID)
	if !ok {
		return nil, fmt.Errorf("price profile %q has not loaded yet", row.PriceProfileID)
	}
	if profile.Stale {
		// Treated the same as "not loaded yet": a DB-only organization has
		// no file tariff to fall back to, so building (and thereby
		// confirming fresh) a policy from a Stale profile would bake a
		// possibly-outdated snapshot into ProfileSHA256/prices while
		// reporting it as this cycle's good state. Returning an error
		// instead leaves OrganizationPolicyStore.Replace holding whatever
		// this organization last resolved to (see its own doc comment),
		// which keeps serving the previous, confirmed-non-stale snapshot.
		return nil, fmt.Errorf("price profile %q is stale (not refreshed by the latest sync)", row.PriceProfileID)
	}
	policy.PriceProfileID = row.PriceProfileID
	policy.ProfileSHA256 = profile.SHA256
	policy.ProfileVersion = profile.Version
	policy.dbSourced = true
	policy.prices = profile.Prices
	policy.AllowlistSet = row.AllowlistSet
	policy.allowlist = make(map[string]struct{}, len(row.ModelAllowlist))
	for _, modelID := range row.ModelAllowlist {
		if modelID == "" {
			continue
		}
		policy.allowlist[modelID] = struct{}{}
	}
	policy.mappings = make(map[string]string, len(row.ModelMappings))
	for source, target := range row.ModelMappings {
		if source == "" || target == "" {
			continue
		}
		policy.mappings[source] = target
		if _, ok := manager.ResolveOrganizationMappingTarget(target); !ok {
			return nil, fmt.Errorf("model mapping %q target %q is not an active direct route or active model_alias", source, target)
		}
	}
	if row.AllowlistSet {
		for _, modelID := range row.ModelAllowlist {
			if modelID == "" {
				continue
			}
			if !policy.inSurface(manager, modelID) {
				return nil, fmt.Errorf("allowlisted model %q is not routable", modelID)
			}
			if resolution, err := manager.ResolveOrganizationModel(policy, modelID); err != nil || resolution.ModelPrice == nil {
				return nil, fmt.Errorf("allowlisted model %q has no profile price", modelID)
			}
		}
	}
	return policy, nil
}

// filterNonEmptyStrings drops empty entries, the same tolerance
// LoadOrganizationPolicies' config.yaml validation enforces strictly (there,
// an empty credential_denylist entry fails startup); a DB row degrades
// instead of being rejected wholesale over one blank entry.
func filterNonEmptyStrings(values []string) []string {
	if len(values) == 0 {
		return nil
	}
	next := make([]string, 0, len(values))
	for _, value := range values {
		if value != "" {
			next = append(next, value)
		}
	}
	return next
}

func warnDBOrganizationPolicyOnce(logger *slog.Logger, organizationID string, err error) {
	key := organizationID + "\x00" + err.Error()
	if _, warned := dbOrganizationPolicyWarnings.LoadOrStore(key, struct{}{}); warned {
		return
	}
	if logger == nil {
		return
	}
	logger.Warn("Air config sync: ignoring an air_org_policy row (logged once)",
		"organization_id", organizationID, "error", err)
}
