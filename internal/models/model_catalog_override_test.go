package models

import (
	"context"
	"log/slog"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// recordingHandler captures every log record's level and message, so a test
// can assert on what was logged without depending on text formatting -- the
// same pattern internal/proxy's organization_policy_test.go uses for
// logPriceShadowComparison.
type recordingHandler struct {
	records []slog.Record
}

func (h *recordingHandler) Enabled(context.Context, slog.Level) bool { return true }
func (h *recordingHandler) Handle(_ context.Context, r slog.Record) error {
	h.records = append(h.records, r)
	return nil
}
func (h *recordingHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *recordingHandler) WithGroup(string) slog.Handler      { return h }

func newTestManagerWithStaticCatalog(t *testing.T) *Manager {
	t.Helper()
	logger := slog.New(slog.DiscardHandler)
	m := New(logger, 0, nil)
	m.SetModelAliases(map[string]string{"gpt-4": "openai/gpt-4"})
	m.SetAcceptedModelAliases(map[string]string{"legacy-gpt-4": "openai/gpt-4"})
	m.SetClientModelIDs([]string{"gpt-4"})
	return m
}

// TestApplyDBModelCatalog_ReplacesStaticSectionsWholesale: full mode must
// substitute model_alias/accepted_model_alias/client_model_ids outright,
// not merge them with config.yaml's -- an air_model_catalog row defines the
// complete surface, per the migration plan's section 4.2.
func TestApplyDBModelCatalog_ReplacesStaticSectionsWholesale(t *testing.T) {
	m := newTestManagerWithStaticCatalog(t)

	m.ApplyDBModelCatalog(ModelCatalog{
		Version:            "v1",
		ModelAlias:         map[string]string{"gpt-5": "openai/gpt-5"},
		AcceptedModelAlias: map[string]string{"legacy-gpt-5": "openai/gpt-5"},
		ClientModelIDs:     []string{"gpt-5"},
	})

	resolved, aliased := m.ResolveAlias("gpt-5")
	assert.True(t, aliased)
	assert.Equal(t, "openai/gpt-5", resolved)
	// The static alias must no longer resolve: full mode replaces, it does
	// not overlay on top of config.yaml.
	_, aliased = m.ResolveAlias("gpt-4")
	assert.False(t, aliased, "the config.yaml alias must not resolve once a DB catalog override is active")

	assert.Equal(t, "openai/gpt-5", m.acceptedModelAliases["legacy-gpt-5"])
	_, stillThere := m.acceptedModelAliases["legacy-gpt-4"]
	assert.False(t, stillThere)

	_, allowed := m.clientModelIDs["gpt-5"]
	assert.True(t, allowed)
	_, allowed = m.clientModelIDs["gpt-4"]
	assert.False(t, allowed)
	assert.True(t, m.clientModelSurfaceConfigured)
}

// TestApplyDBModelCatalog_EmptyClientModelIDsIsDenyAll: an air_model_catalog
// row that explicitly sets client_model_ids to an empty (non-nil) list is a
// deny-all boundary, same as config.yaml's own client_model_ids: [] via
// SetClientModelIDs -- not "fall back to the legacy inferred surface".
func TestApplyDBModelCatalog_EmptyClientModelIDsIsDenyAll(t *testing.T) {
	m := newTestManagerWithStaticCatalog(t)

	m.ApplyDBModelCatalog(ModelCatalog{Version: "v1", ClientModelIDs: []string{}})

	assert.True(t, m.clientModelSurfaceConfigured, "an explicit empty client_model_ids must still count as configured")
	assert.Empty(t, m.clientModelIDs)
}

// TestApplyDBModelCatalog_NilClientModelIDsPreservesLegacySurface: a catalog
// row that omits client_model_ids entirely must not install a deny-all
// boundary -- nil is "not configured", distinct from an explicit empty list.
func TestApplyDBModelCatalog_NilClientModelIDsPreservesLegacySurface(t *testing.T) {
	m := newTestManagerWithStaticCatalog(t)

	m.ApplyDBModelCatalog(ModelCatalog{Version: "v1"})

	assert.False(t, m.clientModelSurfaceConfigured)
	assert.Empty(t, m.clientModelIDs)
}

// TestClearDBModelCatalogOverride_RevertsToConfigYAML: once air_rollout.catalog
// leaves "full", syncAirConfig calls ClearDBModelCatalogOverride, and the
// router must go back to serving exactly what config.yaml set, not an empty
// catalog.
func TestClearDBModelCatalogOverride_RevertsToConfigYAML(t *testing.T) {
	m := newTestManagerWithStaticCatalog(t)
	m.ApplyDBModelCatalog(ModelCatalog{Version: "v1", ModelAlias: map[string]string{"gpt-5": "openai/gpt-5"}})

	m.ClearDBModelCatalogOverride()

	resolved, aliased := m.ResolveAlias("gpt-4")
	assert.True(t, aliased)
	assert.Equal(t, "openai/gpt-4", resolved)
	_, aliased = m.ResolveAlias("gpt-5")
	assert.False(t, aliased, "the DB alias must no longer resolve once the override is cleared")
	assert.Equal(t, "openai/gpt-4", m.acceptedModelAliases["legacy-gpt-4"])
	_, allowed := m.clientModelIDs["gpt-4"]
	assert.True(t, allowed)
	assert.False(t, m.catalogOverrideActive)
	assert.Empty(t, m.dbCatalogVersion)

	// A second call must be a harmless no-op, not re-log or re-rebuild.
	m.ClearDBModelCatalogOverride()
	resolved, aliased = m.ResolveAlias("gpt-4")
	assert.True(t, aliased)
	assert.Equal(t, "openai/gpt-4", resolved)
}

// TestApplyDBModelCatalog_SameVersionIsANoop: syncAirConfig calls
// ApplyDBModelCatalog on every sync cycle while full is active; an
// unchanged (immutable) catalog version must not re-rebuild or re-log.
func TestApplyDBModelCatalog_SameVersionIsANoop(t *testing.T) {
	logger := slog.New(slog.DiscardHandler)
	m := New(logger, 0, nil)
	catalog := ModelCatalog{Version: "v1", ModelAlias: map[string]string{"gpt-5": "openai/gpt-5"}}

	m.ApplyDBModelCatalog(catalog)
	m.ApplyDBModelCatalog(catalog)
	assert.Equal(t, "v1", m.dbCatalogVersion)

	// A different version, even with identical content, must be re-applied
	// (identity, not deep equality, drives the no-op check -- see
	// ApplyDBModelCatalog's doc comment).
	catalog.Version = "v2"
	m.ApplyDBModelCatalog(catalog)
	assert.Equal(t, "v2", m.dbCatalogVersion)
}

// TestApplyDBModelCatalog_FiltersSelfReferencingAndEmptyEntries: a malformed
// air_model_catalog row must degrade the same way a malformed config.yaml
// section does (SetModelAliases/SetAcceptedModelAliases), not register a
// self-referencing or empty alias.
func TestApplyDBModelCatalog_FiltersSelfReferencingAndEmptyEntries(t *testing.T) {
	m := New(slog.New(slog.DiscardHandler), 0, nil)

	m.ApplyDBModelCatalog(ModelCatalog{
		Version: "v1",
		ModelAlias: map[string]string{
			"gpt-5":       "openai/gpt-5",
			"gpt-4":       "gpt-4", // self-referencing, must be dropped
			"":            "openai/gpt-5",
			"gpt-5-empty": "",
		},
	})

	assert.Len(t, m.modelAliases, 1)
	assert.Equal(t, "openai/gpt-5", m.modelAliases["gpt-5"])
}

// TestLogModelCatalogShadowDiff_NeverChangesEffectiveState: shadow mode must
// only ever compare and log -- it must never install the DB catalog.
func TestLogModelCatalogShadowDiff_NeverChangesEffectiveState(t *testing.T) {
	m := newTestManagerWithStaticCatalog(t)

	m.LogModelCatalogShadowDiff(ModelCatalog{Version: "v1", ModelAlias: map[string]string{"gpt-5": "openai/gpt-5"}})

	_, aliased := m.ResolveAlias("gpt-5")
	assert.False(t, aliased, "shadow mode must never install the DB-sourced alias")
	resolved, aliased := m.ResolveAlias("gpt-4")
	assert.True(t, aliased)
	assert.Equal(t, "openai/gpt-4", resolved)
	assert.False(t, m.catalogOverrideActive)
}

// TestLogModelCatalogShadowDiff_LogsOncePerVersion: a disagreeing catalog
// version must log a warning the first time, then stay silent for the same
// version, mirroring logPriceShadowComparison/warnPriceEventOnce's dedup.
func TestLogModelCatalogShadowDiff_LogsOncePerVersion(t *testing.T) {
	handler := &recordingHandler{}
	m := New(slog.New(handler), 0, nil)
	m.SetModelAliases(map[string]string{"gpt-4": "openai/gpt-4"})

	catalog := ModelCatalog{Version: "shadow-diff-test-v1", ModelAlias: map[string]string{"gpt-5": "openai/gpt-5"}}
	m.LogModelCatalogShadowDiff(catalog)
	m.LogModelCatalogShadowDiff(catalog)

	var warnings int
	for _, r := range handler.records {
		if r.Level == slog.LevelWarn && r.Message == "Model catalog shadow comparison: DB catalog disagrees with config.yaml (logged once per version)" {
			warnings++
		}
	}
	assert.Equal(t, 1, warnings, "the disagreement must be logged exactly once for this catalog version")
}

// TestLogModelCatalogShadowDiff_AgreementIsLoggedToo: a catalog version
// identical to config.yaml must also log (at Info, once), so an operator
// watching the migration can see a clean shadow window and promote to full
// with confidence -- not just see silence that could equally mean nothing
// ran.
func TestLogModelCatalogShadowDiff_AgreementIsLoggedToo(t *testing.T) {
	handler := &recordingHandler{}
	m := New(slog.New(handler), 0, nil)
	m.SetModelAliases(map[string]string{"gpt-4": "openai/gpt-4"})

	catalog := ModelCatalog{Version: "shadow-agree-test-v1", ModelAlias: map[string]string{"gpt-4": "openai/gpt-4"}}
	m.LogModelCatalogShadowDiff(catalog)

	var found bool
	for _, r := range handler.records {
		if r.Level == slog.LevelInfo && r.Message == "Model catalog shadow comparison: DB catalog agrees with config.yaml (logged once per version)" {
			found = true
		}
	}
	require.True(t, found)
}
