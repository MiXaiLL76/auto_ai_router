package httputil

import "context"

type serviceTierKey struct{}

// WithServiceTier carries the tier read from this attempt's outgoing body to its
// client span. It does not claim that the provider accepted or billed that tier.
func WithServiceTier(ctx context.Context, tier string) context.Context {
	return context.WithValue(ctx, serviceTierKey{}, tier)
}

func ServiceTierFromContext(ctx context.Context) string {
	tier, _ := ctx.Value(serviceTierKey{}).(string)
	return tier
}
