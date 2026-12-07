package converterutil

import "strings"

// IsNativeAdaptiveModel identifies models whose thinking and tier constraints
// apply regardless of the provider's wire protocol.
func IsNativeAdaptiveModel(model string, nativeAdaptive ...bool) bool {
	// Keep the legacy default for deployments that predate reasoning_profile.
	return (len(nativeAdaptive) > 0 && nativeAdaptive[0]) || strings.Contains(strings.ToLower(model), "minimax-m3.1-flash")
}

// IsNativeAdaptiveEffort reports whether an effort is accepted on the native wire.
func IsNativeAdaptiveEffort(effort string) bool {
	switch effort {
	case "low", "medium", "high", "xhigh", "max":
		return true
	default:
		return false
	}
}

// ValidateServiceTier is shared by operator config and client request validation.
func ValidateServiceTier(tier, model string, nativeAdaptive ...bool) error {
	if tier == "" || !IsNativeAdaptiveModel(model, nativeAdaptive...) {
		return nil
	}
	switch strings.ToLower(tier) {
	case "auto", "default", "standard", "standard_only":
		return nil
	}
	return NewRequestValidationError("service_tier",
		`this model has no service tiers: omit service_tier or use "auto"`)
}
