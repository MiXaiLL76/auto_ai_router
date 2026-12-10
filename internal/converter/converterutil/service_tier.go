package converterutil

import "strings"

// IsNativeAdaptiveModel identifies models whose thinking and tier constraints
// apply regardless of the provider's wire protocol.
func IsNativeAdaptiveModel(model string) bool {
	lower := strings.ToLower(model)
	return strings.Contains(lower, "minimax-m3.1-flash") || strings.Contains(lower, "minimax-m4")
}

// ValidateServiceTier is shared by operator config and client request validation.
func ValidateServiceTier(tier, model string) error {
	if tier == "" || !IsNativeAdaptiveModel(model) {
		return nil
	}
	switch strings.ToLower(tier) {
	case "auto", "default", "standard", "standard_only":
		return nil
	}
	return NewRequestValidationError("service_tier",
		`this model has no service tiers: omit service_tier or use "auto"`)
}
