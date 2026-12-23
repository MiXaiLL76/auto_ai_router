package models

import "sync"

// modelCatalogShadowDiffLogged holds the air_model_catalog versions whose
// shadow-mode comparison against config.yaml has already been logged, so a
// version logs its diff (or its agreement) once instead of on every air
// config sync for as long as it remains current -- the same reasoning as
// missingPriceReferenceWarnings/priceShadowComparisonWarnings in
// internal/proxy. A new catalog version is a different key, so it is free
// to log again: the comparison may be different now.
var modelCatalogShadowDiffLogged sync.Map

// ApplyDBModelCatalog installs catalog's model_alias, accepted_model_alias
// and client_model_ids as the catalog this router serves, replacing their
// config.yaml-loaded counterparts in full rather than merging into them --
// an air_model_catalog row defines the complete surface for each of these
// three sections, the same way config.yaml's own client_model_ids
// distinguishes "omitted" (legacy inferred surface) from "explicitly empty"
// (deny-all boundary) in SetClientModelIDs. The caller (syncAirConfig) is
// responsible for only calling this once air_rollout.catalog has reached
// "full"; ApplyDBModelCatalog itself does not consult the rollout stage.
//
// Called on every air config sync while full is active, so catalog.Version
// is used to no-op a repeat call for the same (immutable) version rather
// than rebuilding and invalidating every model-discovery cache on each
// cycle for no reason.
func (m *Manager) ApplyDBModelCatalog(catalog ModelCatalog) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.catalogOverrideActive && m.dbCatalogVersion == catalog.Version {
		return
	}
	nextAliases := filterModelAliasMap(catalog.ModelAlias)
	nextAccepted := filterModelAliasMap(catalog.AcceptedModelAlias)
	m.logger.Info("DB model catalog override active: model_alias, accepted_model_alias and client_model_ids now served from air_model_catalog",
		"catalog_version", catalog.Version,
		"model_aliases", len(nextAliases),
		"accepted_model_aliases", len(nextAccepted),
		"client_model_ids_configured", catalog.ClientModelIDs != nil,
		"client_model_ids", len(catalog.ClientModelIDs),
	)
	m.catalogOverrideActive = true
	m.dbCatalogVersion = catalog.Version
	m.dbModelAliases = nextAliases
	m.dbAcceptedModelAliases = nextAccepted
	m.dbClientModelIDs = catalog.ClientModelIDs
	m.rebuildModelCatalogLocked()
}

// ClearDBModelCatalogOverride reverts model_alias, accepted_model_alias and
// client_model_ids to their config.yaml-loaded values. Called by
// syncAirConfig whenever air_rollout.catalog is not "full" (including
// "off", "shadow", or an unrecognised value); a no-op once already cleared.
func (m *Manager) ClearDBModelCatalogOverride() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.catalogOverrideActive {
		return
	}
	m.logger.Info("DB model catalog override cleared: model_alias, accepted_model_alias and client_model_ids reverted to config.yaml",
		"catalog_version", m.dbCatalogVersion)
	m.catalogOverrideActive = false
	m.dbCatalogVersion = ""
	m.dbModelAliases = nil
	m.dbAcceptedModelAliases = nil
	m.dbClientModelIDs = nil
	m.rebuildModelCatalogLocked()
}

// rebuildModelCatalogLocked recomputes the effective modelAliases,
// acceptedModelAliases, clientModelIDs and clientModelSurfaceConfigured
// from either the config.yaml-loaded static values or the DB catalog
// override installed by ApplyDBModelCatalog, and drops every cache derived
// from them -- the same two steps (m.allModels = nil,
// invalidateAllModelsCachesLocked) every other catalog mutator in
// manager.go performs. Callers must already hold m.mu for writing.
func (m *Manager) rebuildModelCatalogLocked() {
	aliases, accepted, clientIDs, surfaceConfigured := m.staticModelAliases, m.staticAcceptedModelAliases, m.staticClientModelIDs, m.staticClientModelSurfaceConfigured
	if m.catalogOverrideActive {
		aliases, accepted, clientIDs, surfaceConfigured = m.dbModelAliases, m.dbAcceptedModelAliases, m.dbClientModelIDs, m.dbClientModelIDs != nil
	}
	m.modelAliases = aliases
	m.acceptedModelAliases = accepted
	m.clientModelSurfaceConfigured = surfaceConfigured
	m.clientModelIDs = make(map[string]struct{}, len(clientIDs))
	for _, modelID := range clientIDs {
		m.clientModelIDs[modelID] = struct{}{}
	}
	m.allModels = nil
	m.invalidateAllModelsCachesLocked()
}

// LogModelCatalogShadowDiff compares catalog (the DB-sourced
// air_model_catalog row) against the config.yaml-loaded model_alias,
// accepted_model_alias and client_model_ids this router is actually
// serving, and logs the difference once per catalog version (see
// modelCatalogShadowDiffLogged) without ever changing what's served. Called
// by syncAirConfig while air_rollout.catalog is "shadow", mirroring
// internal/proxy's logPriceShadowComparison log-only role for prices.
func (m *Manager) LogModelCatalogShadowDiff(catalog ModelCatalog) {
	if catalog.Version == "" {
		return
	}
	if _, logged := modelCatalogShadowDiffLogged.LoadOrStore(catalog.Version, struct{}{}); logged {
		return
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	dbAliases := filterModelAliasMap(catalog.ModelAlias)
	dbAccepted := filterModelAliasMap(catalog.AcceptedModelAlias)
	aliasesAdded, aliasesRemoved, aliasesChanged := diffAliasMaps(m.staticModelAliases, dbAliases)
	acceptedAdded, acceptedRemoved, acceptedChanged := diffAliasMaps(m.staticAcceptedModelAliases, dbAccepted)
	clientIDsAdded, clientIDsRemoved := diffClientModelIDs(m.staticClientModelIDs, catalog.ClientModelIDs)
	surfaceChanged := m.staticClientModelSurfaceConfigured != (catalog.ClientModelIDs != nil)

	fields := []any{
		"catalog_version", catalog.Version,
		"model_alias_added", aliasesAdded, "model_alias_removed", aliasesRemoved, "model_alias_changed", aliasesChanged,
		"accepted_model_alias_added", acceptedAdded, "accepted_model_alias_removed", acceptedRemoved, "accepted_model_alias_changed", acceptedChanged,
		"client_model_ids_added", clientIDsAdded, "client_model_ids_removed", clientIDsRemoved, "client_model_ids_surface_changed", surfaceChanged,
	}
	if aliasesAdded == 0 && aliasesRemoved == 0 && aliasesChanged == 0 &&
		acceptedAdded == 0 && acceptedRemoved == 0 && acceptedChanged == 0 &&
		clientIDsAdded == 0 && clientIDsRemoved == 0 && !surfaceChanged {
		m.logger.Info("Model catalog shadow comparison: DB catalog agrees with config.yaml (logged once per version)", fields...)
		return
	}
	m.logger.Warn("Model catalog shadow comparison: DB catalog disagrees with config.yaml (logged once per version)", fields...)
}

// filterModelAliasMap builds a clean alias map from a DB-sourced
// model_alias/accepted_model_alias section, dropping self-referencing or
// empty entries the same way the config.yaml-loaded SetModelAliases and
// SetAcceptedModelAliases do, so a malformed air_model_catalog row degrades
// the same way a malformed config.yaml section would rather than
// registering a nonsensical alias.
func filterModelAliasMap(aliases map[string]string) map[string]string {
	next := make(map[string]string, len(aliases))
	for alias, target := range aliases {
		if alias == "" || target == "" || alias == target {
			continue
		}
		next[alias] = target
	}
	return next
}

// diffAliasMaps counts entries present only in b (added), only in a
// (removed), or in both with a different target (changed).
func diffAliasMaps(a, b map[string]string) (added, removed, changed int) {
	for alias, target := range b {
		if prev, ok := a[alias]; !ok {
			added++
		} else if prev != target {
			changed++
		}
	}
	for alias := range a {
		if _, ok := b[alias]; !ok {
			removed++
		}
	}
	return added, removed, changed
}

// diffClientModelIDs counts model IDs present only in b (added) or only in
// a (removed), ignoring order and duplicates.
func diffClientModelIDs(a, b []string) (added, removed int) {
	setA := make(map[string]struct{}, len(a))
	for _, id := range a {
		setA[id] = struct{}{}
	}
	setB := make(map[string]struct{}, len(b))
	for _, id := range b {
		setB[id] = struct{}{}
	}
	for id := range setB {
		if _, ok := setA[id]; !ok {
			added++
		}
	}
	for id := range setA {
		if _, ok := setB[id]; !ok {
			removed++
		}
	}
	return added, removed
}
