package config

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

func (r *MessagesReasoning) Valid() bool {
	if r == nil {
		return false
	}
	if r.AdaptiveEffort != "" && r.AdaptiveEffort != MessagesAdaptiveProviderDefault && !validMessagesEffort(r.AdaptiveEffort) {
		return false
	}
	if r.BudgetTiers != nil && (len(r.BudgetTiers) == 0 || r.BudgetTiers[0].MinTokens != 0) {
		return false
	}
	for i, tier := range r.BudgetTiers {
		if !validMessagesEffort(tier.Effort) || (i > 0 && tier.MinTokens <= r.BudgetTiers[i-1].MinTokens) {
			return false
		}
	}
	return true
}

func validMessagesEffort(effort string) bool {
	switch effort {
	case "minimal", "low", "medium", "high", "xhigh", "max":
		return true
	default:
		return false
	}
}
