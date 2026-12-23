package proxy

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestHealthCheck_AirConfigNilWhenStoresNotWired: a router with
// litellm_db.sync_config off (the default, and every existing deployment
// today) must get the exact same /health shape it always has -- no
// air_config key at all, not an empty/zero one.
func TestHealthCheck_AirConfigNilWhenStoresNotWired(t *testing.T) {
	prx := createHealthTestProxy(1)

	_, status := prx.HealthCheck()

	assert.Nil(t, status.AirConfig)
}

// TestHealthCheck_AirConfigReportsPriceProfilesAndStaleFlag: each price
// profile priceProfileStore holds must be reported with its current
// version, SHA-256 and Stale flag -- an operator's only way to confirm
// what this process actually has loaded without reading its logs.
func TestHealthCheck_AirConfigReportsPriceProfilesAndStaleFlag(t *testing.T) {
	priceProfileStore := models.NewPriceProfileStore()
	priceProfileStore.Replace(map[string]models.PriceProfileVersion{
		"profile-1": {Version: "v1", SHA256: "abc123", Prices: map[string]*models.ModelPrice{}},
	})
	// A second Replace that omits profile-1 marks it Stale without dropping it.
	priceProfileStore.Replace(map[string]models.PriceProfileVersion{})

	prx := NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithAirConfigStores(priceProfileStore, models.NewModelCatalogStore(), models.NewRolloutStore()).
		Build()

	_, status := prx.HealthCheck()

	require.NotNil(t, status.AirConfig)
	profile, ok := status.AirConfig.PriceProfiles["profile-1"]
	require.True(t, ok)
	assert.Equal(t, "v1", profile.Version)
	assert.Equal(t, "abc123", profile.SHA256)
	assert.True(t, profile.Stale, "a profile the latest sync could not refresh must be reported Stale")
}

// TestHealthCheck_AirConfigCatalogNilUntilLoaded: ModelCatalogStore's zero
// value (no air_model_catalog version has ever synced successfully) must
// report Catalog as nil, not an empty-but-present version.
func TestHealthCheck_AirConfigCatalogNilUntilLoaded(t *testing.T) {
	prx := NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithAirConfigStores(models.NewPriceProfileStore(), models.NewModelCatalogStore(), models.NewRolloutStore()).
		Build()

	_, status := prx.HealthCheck()

	require.NotNil(t, status.AirConfig)
	assert.Nil(t, status.AirConfig.Catalog)
}

// TestHealthCheck_AirConfigReportsCatalogAndRollout: once a catalog
// version has loaded, its version/SHA-256 and both air_rollout stages must
// be reported.
func TestHealthCheck_AirConfigReportsCatalogAndRollout(t *testing.T) {
	modelCatalogStore := models.NewModelCatalogStore()
	modelCatalogStore.Replace(models.ModelCatalog{Version: "v2", SHA256: "catalog-sha"})
	rolloutStore := models.NewRolloutStore()
	rolloutStore.Replace(
		models.Rollout{Mode: models.RolloutCanary, DBPercentBP: 2500},
		models.Rollout{Mode: models.RolloutFull},
	)

	prx := NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithAirConfigStores(models.NewPriceProfileStore(), modelCatalogStore, rolloutStore).
		Build()

	_, status := prx.HealthCheck()

	require.NotNil(t, status.AirConfig)
	require.NotNil(t, status.AirConfig.Catalog)
	assert.Equal(t, "v2", status.AirConfig.Catalog.Version)
	assert.Equal(t, "catalog-sha", status.AirConfig.Catalog.SHA256)
	assert.Equal(t, "canary", status.AirConfig.Rollout.Prices.Mode)
	assert.Equal(t, 2500, status.AirConfig.Rollout.Prices.DBPercentBP)
	assert.Equal(t, "full", status.AirConfig.Rollout.Catalog.Mode)
}

// TestHealthCheckScoped_AirConfigOmittedForPublicScope is a Qodo-flagged
// regression: every price profile id/version/SHA-256 and both rollout
// stages are internal deployment details, the same sensitivity as the rest
// of /health's admin-only content. handleHealth falls back to
// scope.PublicContext() for an unauthenticated request, so air_config must
// stay nil for anything but visibility.Admin -- not returned to every
// caller regardless of scope.
func TestHealthCheckScoped_AirConfigOmittedForPublicScope(t *testing.T) {
	modelCatalogStore := models.NewModelCatalogStore()
	modelCatalogStore.Replace(models.ModelCatalog{Version: "v2", SHA256: "catalog-sha"})

	prx := NewTestProxyBuilder().
		WithMasterKey("test-key").
		WithAirConfigStores(models.NewPriceProfileStore(), modelCatalogStore, models.NewRolloutStore()).
		Build()

	_, adminStatus := prx.HealthCheckScoped(scope.AdminContext())
	require.NotNil(t, adminStatus.AirConfig, "sanity: admin scope must still see it")

	_, publicStatus := prx.HealthCheckScoped(scope.PublicContext())
	assert.Nil(t, publicStatus.AirConfig, "an unauthenticated/public-scope caller must not see air_config")
}
