package models

import (
	"fmt"
	"log/slog"
	"sync"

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

// BuildDBOrganizationPolicies decodes every air_org_policy row into an
// *OrganizationPolicy, skipping (and logging once) any row whose price
// profile has not resolved in priceProfileStore yet, or that fails the same
// allowlist/mapping validation LoadOrganizationPolicies enforces for
// config.yaml. One bad row must not prevent every other organization's row
// from being applied this cycle; OrganizationPolicyStore.Replace keeps the
// previous value (marked Stale) for any organization this call omits, so a
// transient failure degrades the same way a stuck price-profile sync does.
func BuildDBOrganizationPolicies(
	orgPolicies map[string]queries.AirOrgPolicy,
	manager *Manager,
	priceProfileStore *PriceProfileStore,
	logger *slog.Logger,
) map[string]*OrganizationPolicy {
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
	}
	if row.PriceProfileID == "" {
		return policy, nil
	}
	if manager == nil || priceProfileStore == nil {
		return nil, fmt.Errorf("price profile %q: no model manager or price profile store wired", row.PriceProfileID)
	}
	profile, ok := priceProfileStore.Profile(row.PriceProfileID)
	if !ok {
		return nil, fmt.Errorf("price profile %q has not loaded yet", row.PriceProfileID)
	}
	policy.PriceProfileID = row.PriceProfileID
	policy.ProfileSHA256 = profile.SHA256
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
			if _, ok := policy.prices[modelID]; !ok {
				return nil, fmt.Errorf("allowlisted model %q has no exact profile price", modelID)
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
