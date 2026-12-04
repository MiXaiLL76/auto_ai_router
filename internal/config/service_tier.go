package config

import (
	"fmt"

	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
)

func (c *Config) validateServiceTiers() error {
	credentials := make(map[string]CredentialConfig, len(c.Credentials))
	for _, cred := range c.Credentials {
		credentials[cred.Name] = cred
	}
	// This override is model-wide; match the manager's last non-nil entry.
	passthrough := make(map[string]bool)
	type modelRoute struct{ model, credential string }
	nativeAdaptive := make(map[modelRoute]bool)
	for _, model := range c.Models {
		if model.ReasoningProfile == ReasoningProfileNativeAdaptive {
			nativeAdaptive[modelRoute{model.Name, model.Credential}] = true
		}
		if model.PassthroughMessages != nil {
			passthrough[model.Name] = *model.PassthroughMessages
		}
	}
	for _, model := range c.Models {
		if model.ServiceTier == "" {
			continue
		}
		if model.Credential == "" {
			return fmt.Errorf("model %s: service_tier requires a credential", model.Name)
		}
		cred, known := credentials[model.Credential]
		if !known && !c.LiteLLMDB.Enabled {
			return fmt.Errorf("model %s: service_tier references unknown credential %s", model.Name, model.Credential)
		}
		if known && (cred.EffectiveProviderType() != ProviderTypeOpenAI || cred.SystemOne) {
			return fmt.Errorf("model %s: service_tier requires an OpenAI-compatible Chat or Responses credential", model.Name)
		}
		if passthrough[model.Name] {
			return fmt.Errorf("model %s: service_tier is incompatible with passthrough_messages", model.Name)
		}
		realModel := model.Model
		if realModel == "" {
			realModel = model.Name
		}
		if err := converterutil.ValidateServiceTier(model.ServiceTier, realModel,
			nativeAdaptive[modelRoute{model.Name, model.Credential}] || nativeAdaptive[modelRoute{model: model.Name}]); err != nil {
			return fmt.Errorf("model %s on credential %s: %w", model.Name, model.Credential, err)
		}
	}
	return nil
}
