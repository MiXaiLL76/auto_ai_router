package config

import "fmt"

const MessagesAdaptiveProviderDefault = "provider_default"

// MessagesReasoning overrides thinking controls for a model route loaded from the catalog.
type MessagesReasoning struct {
	AdaptiveEffort string               `json:"adaptive_effort"`
	AllowDisabled  *bool                `json:"allow_disabled"`
	BudgetTiers    []MessagesBudgetTier `json:"budget_tiers"`
}

type MessagesBudgetTier struct {
	MinTokens int    `json:"min_tokens"`
	Effort    string `json:"effort"`
}

func (r *MessagesReasoning) Validate() error {
	if r == nil {
		return fmt.Errorf("expected a profile object")
	}
	if r.AdaptiveEffort != "" && r.AdaptiveEffort != MessagesAdaptiveProviderDefault && !validMessagesEffort(r.AdaptiveEffort) {
		return fmt.Errorf("unsupported adaptive_effort %q", r.AdaptiveEffort)
	}
	if len(r.BudgetTiers) > 0 && r.BudgetTiers[0].MinTokens != 0 {
		return fmt.Errorf("budget_tiers must start at zero")
	}
	for i, tier := range r.BudgetTiers {
		if !validMessagesEffort(tier.Effort) {
			return fmt.Errorf("unsupported effort at budget_tiers[%d]", i)
		}
		if i > 0 && tier.MinTokens <= r.BudgetTiers[i-1].MinTokens {
			return fmt.Errorf("budget_tiers thresholds must strictly increase")
		}
	}
	return nil
}

func validMessagesEffort(effort string) bool {
	switch effort {
	case "minimal", "low", "medium", "high", "xhigh", "max":
		return true
	default:
		return false
	}
}
