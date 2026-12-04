package config

import (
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
