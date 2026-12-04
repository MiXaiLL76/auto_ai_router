package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReasoningProfileValidatesConfiguredServiceTier(t *testing.T) {
	for _, tc := range []struct {
		name       string
		profile    string
		tier       string
		wantReject bool
	}{
		{name: "same route", profile: "test", tier: "priority", wantReject: true},
		{name: "model-wide rule", tier: "priority", wantReject: true},
		{name: "another route", profile: "other", tier: "priority"},
		{name: "standard", profile: "test", tier: "standard"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{
				Credentials: []CredentialConfig{{Name: "test", Type: ProviderTypeOpenAI}},
				Models: []ModelRPMConfig{
					{Name: "test-model", Credential: tc.profile, ReasoningProfile: ReasoningProfileNativeAdaptive},
					{Name: "test-model", Credential: "test", ServiceTier: tc.tier},
				},
			}
			err := cfg.validateModels()
			if tc.wantReject {
				if err == nil || !strings.Contains(err.Error(), "service_tier") {
					t.Fatalf("expected service tier error, got %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestReasoningProfileValidatesEffectiveEffortMap(t *testing.T) {
	invalid := &ReasoningEffortMap{Mapping: map[string]string{"low": "none"}}
	valid := &ReasoningEffortMap{Mapping: map[string]string{"minimal": "low"}}

	for _, tc := range []struct {
		name      string
		profile   string
		mapCred   string
		effortMap *ReasoningEffortMap
		override  *ReasoningEffortMap
		wantError string
	}{
		{name: "same route rejects none", profile: "primary", mapCred: "primary", effortMap: invalid, wantError: `"low" maps to "none"`},
		{name: "route inherits model map", profile: "primary", effortMap: invalid, wantError: `"low" maps to "none"`},
		{name: "route inherits model profile", mapCred: "primary", effortMap: invalid, wantError: `"low" maps to "none"`},
		{name: "another credential is ordinary", profile: "primary", mapCred: "reserve", effortMap: invalid},
		{name: "route map takes precedence", profile: "primary", effortMap: invalid, override: valid},
		{name: "last map for same route takes precedence", profile: "primary", mapCred: "primary", effortMap: invalid, override: valid},
		{name: "valid alias without default", profile: "primary", mapCred: "primary", effortMap: valid},
		{name: "valid default", profile: "primary", mapCred: "primary", effortMap: &ReasoningEffortMap{Default: "medium"}},
		{name: "profile with no map", profile: "primary", mapCred: "primary"},
		{name: "invalid default", profile: "primary", mapCred: "primary", effortMap: &ReasoningEffortMap{Default: "off"}, wantError: `"default" maps to "off"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{Models: []ModelRPMConfig{
				{Name: "test-model", Credential: tc.profile, ReasoningProfile: ReasoningProfileNativeAdaptive},
				{Name: "test-model", Credential: tc.mapCred, ReasoningEffortMap: tc.effortMap},
				{Name: "test-model", Credential: "primary", ReasoningEffortMap: tc.override},
				{Name: "other-model", Credential: "primary", ReasoningEffortMap: invalid},
				{Name: "legacy", Model: "MiniMax-M3.1-Flash", Credential: "primary", ReasoningEffortMap: invalid},
			}}
			err := cfg.validateModels()
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("want %q, got %v", tc.wantError, err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestLoadRejectsNativeAdaptiveEffortMapToNone(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	config := `
server:
  master_key: test-master
credentials:
  - name: test
    type: anthropic
    api_key: test-key
    base_url: https://example.invalid
    rpm: 100
    models:
      - name: test-model
        reasoning_profile: native_adaptive
        reasoning_effort_map: {low: none}
`
	if err := os.WriteFile(path, []byte(config), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil || !strings.Contains(err.Error(), `reasoning_effort_map: "low" maps to "none"`) {
		t.Fatalf("expected invalid mapped effort configuration, got %v", err)
	}
}
