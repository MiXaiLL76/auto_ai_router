package models

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func encodePriceProfileRow(t *testing.T, payload string, sha string) []byte {
	t.Helper()
	if sha == "" {
		sum := sha256.Sum256([]byte(payload))
		sha = hex.EncodeToString(sum[:])
	}
	return []byte(`{"sha256":"` + sha + `","payload":` + quoteJSON(t, payload) + `}`)
}

func quoteJSON(t *testing.T, s string) string {
	t.Helper()
	raw, err := json.Marshal(s)
	require.NoError(t, err)
	return string(raw)
}

func TestParsePriceProfileConfig_LoadsVersionsPointersAndRollout(t *testing.T) {
	payloadV1 := `{"public/a":{"input_cost_per_token":0.001,"output_cost_per_token":0.002}}`
	payloadV2 := `{"public/a":{"input_cost_per_token":0.0005,"output_cost_per_token":0.001}}`
	rows := []PriceProfileConfigRow{
		{Name: "air_price_profile:cloud-ru:v1", Value: encodePriceProfileRow(t, payloadV1, "")},
		{Name: "air_price_profile:cloud-ru:v2", Value: encodePriceProfileRow(t, payloadV2, "")},
		{Name: "air_price_profile:cloud-ru", Value: []byte(`{"current_version":"v2"}`)},
		{Name: "air_price_rollout", Value: []byte(`{"mode":"canary","db_percent_bp":500,"version_canary":{"profile_id":"cloud-ru","version":"v2","percent_bp":100}}`)},
		{Name: "air_price_profile:unrelated:row", Value: []byte(`{"sha256":"x","payload":"{}"}`)}, // invalid → reported, others still load
	}

	snapshot, errs := ParsePriceProfileConfig(rows)

	require.Len(t, snapshot.Versions["cloud-ru"], 2)
	v1 := snapshot.Versions["cloud-ru"]["v1"]
	require.NotNil(t, v1)
	assert.Equal(t, "cloud-ru", v1.ProfileID)
	assert.Equal(t, "v1", v1.Version)
	assert.NotEmpty(t, v1.SHA256)
	require.Contains(t, v1.Prices, "public/a")
	assert.Equal(t, 0.001, v1.Prices["public/a"].InputCostPerToken)
	assert.Equal(t, 0.002, v1.Prices["public/a"].OutputCostPerToken)

	v2 := snapshot.Versions["cloud-ru"]["v2"]
	require.NotNil(t, v2)
	assert.Equal(t, 0.0005, v2.Prices["public/a"].InputCostPerToken)

	assert.Equal(t, "v2", snapshot.Current["cloud-ru"])
	assert.Equal(t, PriceRolloutCanary, snapshot.Rollout.EffectiveMode())
	assert.Equal(t, 500, snapshot.Rollout.DBPercentBP)
	require.NotNil(t, snapshot.Rollout.VersionCanary)
	assert.Equal(t, "cloud-ru", snapshot.Rollout.VersionCanary.ProfileID)
	assert.Equal(t, "v2", snapshot.Rollout.VersionCanary.Version)
	assert.Equal(t, 100, snapshot.Rollout.VersionCanary.PercentBP)

	// The empty payload of the unrelated row is rejected without failing the rest.
	require.Len(t, errs, 1)
	assert.Contains(t, errs[0].Error(), "air_price_profile:unrelated:row")
	assert.Nil(t, snapshot.Versions["unrelated"])
}

func TestParsePriceProfileConfig_DigestMismatchIsRejected(t *testing.T) {
	payload := `{"public/a":{"input_cost_per_token":0.001}}`
	rows := []PriceProfileConfigRow{
		{Name: "air_price_profile:cloud-ru:v1", Value: encodePriceProfileRow(t, payload, "deadbeef")},
	}
	snapshot, errs := ParsePriceProfileConfig(rows)

	require.Len(t, errs, 1)
	assert.Contains(t, errs[0].Error(), "payload digest mismatch")
	assert.Empty(t, snapshot.Versions["cloud-ru"])
}

func TestParsePriceProfileConfig_InvalidPayloadRejected(t *testing.T) {
	cases := []struct {
		name    string
		payload string
		wantErr string
	}{
		{name: "null row", payload: `{"public/a":null}`, wantErr: "null price row"},
		{name: "unknown field", payload: `{"public/a":{"made_up":1,"input_cost_per_token":1}}`, wantErr: "unknown price field"},
		{name: "empty row", payload: `{"public/a":{}}`, wantErr: "empty price row"},
		{name: "duplicate model key", payload: `{"public/a":{"input_cost_per_token":1},"public/a":{"input_cost_per_token":2}}`, wantErr: "duplicate"},
		{name: "bad schedule", payload: `{"public/a":{"input_cost_per_token":1,"pricing_schedule":[{"name":"a","start_utc":"00:00","end_utc":"12:00"}]}}`, wantErr: "is not covered"},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			rows := []PriceProfileConfigRow{
				{Name: "air_price_profile:p:v1", Value: encodePriceProfileRow(t, tt.payload, "")},
			}
			snapshot, errs := ParsePriceProfileConfig(rows)
			require.NotEmpty(t, errs)
			assert.Contains(t, errs[0].Error(), tt.wantErr)
			assert.Empty(t, snapshot.Versions["p"])
		})
	}
}

func TestParsePriceProfileConfig_DanglingPointerDropped(t *testing.T) {
	rows := []PriceProfileConfigRow{
		{Name: "air_price_profile:p", Value: []byte(`{"current_version":"v9"}`)},
		{Name: "air_price_profile:p:v1", Value: encodePriceProfileRow(t, `{"m":{"input_cost_per_token":1}}`, "")},
	}
	snapshot, errs := ParsePriceProfileConfig(rows)
	require.Contains(t, snapshot.Versions["p"], "v1")
	assert.NotContains(t, snapshot.Current, "p")
	require.NotEmpty(t, errs)
	assert.Contains(t, errs[len(errs)-1].Error(), "is not loaded")
}

func TestParsePriceProfileConfig_InvalidRolloutFallsBackToOff(t *testing.T) {
	cases := map[string]string{
		"unknown mode":    `{"mode":"sometimes","db_percent_bp":100}`,
		"percent too big": `{"mode":"canary","db_percent_bp":20000}`,
		"negative bp":     `{"mode":"canary","db_percent_bp":-1}`,
		"bad canary":      `{"mode":"canary","version_canary":{"profile_id":"p","percent_bp":10}}`,
		"unknown field":   `{"mode":"off","sneaky":true}`,
	}
	for name, raw := range cases {
		t.Run(name, func(t *testing.T) {
			snapshot, errs := ParsePriceProfileConfig([]PriceProfileConfigRow{{Name: PriceRolloutConfigKey, Value: []byte(raw)}})
			require.NotEmpty(t, errs)
			assert.Equal(t, PriceRolloutOff, snapshot.Rollout.EffectiveMode(), "an unreadable rollout must mean off")
			assert.Equal(t, 0, snapshot.Rollout.DBPercentBP)
		})
	}
}

func TestParsePriceProfileConfig_RolloutOffByDefault(t *testing.T) {
	snapshot, errs := ParsePriceProfileConfig(nil)
	assert.Empty(t, errs)
	assert.Equal(t, PriceRolloutOff, snapshot.Rollout.EffectiveMode())
	assert.Empty(t, snapshot.Versions)
}

func TestPriceProfileStore(t *testing.T) {
	payload := `{"public/a":{"input_cost_per_token":0.001}}`
	snapshot, errs := ParsePriceProfileConfig([]PriceProfileConfigRow{
		{Name: "air_price_profile:p:v1", Value: encodePriceProfileRow(t, payload, "")},
		{Name: "air_price_profile:p", Value: []byte(`{"current_version":"v1"}`)},
		{Name: "air_price_rollout", Value: []byte(`{"mode":"shadow","db_percent_bp":1000}`)},
	})
	require.Empty(t, errs)

	store := NewPriceProfileStore()
	store.Replace(&snapshot)

	assert.Equal(t, PriceRolloutShadow, store.Rollout().EffectiveMode())
	assert.Equal(t, 1000, store.Rollout().DBPercentBP)
	assert.NotNil(t, store.Version("p", "v1"))
	assert.Nil(t, store.Version("p", "v2"))
	current := store.CurrentVersion("p")
	require.NotNil(t, current)
	assert.Equal(t, "v1", current.Version)
	assert.Nil(t, store.CurrentVersion("other"))

	// A later snapshot replaces the whole state; nil clears it.
	store.Replace(nil)
	assert.Equal(t, PriceRolloutOff, store.Rollout().EffectiveMode())
	assert.Nil(t, store.Version("p", "v1"))

	var nilStore *PriceProfileStore
	assert.Equal(t, PriceRolloutOff, nilStore.Rollout().EffectiveMode())
	assert.Nil(t, nilStore.Version("p", "v1"))
	assert.Nil(t, nilStore.CurrentVersion("p"))
}
