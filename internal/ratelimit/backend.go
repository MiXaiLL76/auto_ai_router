// Package ratelimit enforces request and token rate limits, locally or via a shared backend.
package ratelimit

import "context"

// counterBackend is the pluggable storage layer for RPM/TPM sliding-window counters.
// All implementations must be safe for concurrent use.
//
// Key naming is the caller's responsibility; the backend treats keys as opaque strings.
// limit == -1 always means "unlimited" for RPM/TPM checks.
type counterBackend interface {
	// tryAllowRPM atomically removes expired entries, checks the RPM limit, and
	// records the request if allowed. Returns true when the request is permitted.
	tryAllowRPM(ctx context.Context, key string, limit int) bool

	// canAllowRPM checks the RPM limit without recording the request.
	canAllowRPM(ctx context.Context, key string, limit int) bool

	// canAllowTPM checks whether the sum of tokens in the sliding window is below limit.
	canAllowTPM(ctx context.Context, key string, limit int) bool

	// consumeTokens records tokenCount tokens consumed at the current time.
	consumeTokens(ctx context.Context, key string, tokenCount int)

	// currentRPM returns the number of requests recorded in the last 60 seconds.
	currentRPM(ctx context.Context, key string) int

	// currentTPM returns the sum of tokens recorded in the last 60 seconds.
	currentTPM(ctx context.Context, key string) int

	// tryAllowAll atomically checks credential RPM+TPM and, if modelKey != "",
	// model RPM+TPM. Records credential and model RPM only when all checks pass.
	// limit == -1 means unlimited for any individual limit.
	tryAllowAll(ctx context.Context, credKey string, credRPM, credTPM int, modelKey string, modelRPM, modelTPM int) bool

	// releaseLastRPM undoes the RPM recording a successful tryAllowAll just made
	// for credKey (and modelKey, if non-empty): the caller selected a candidate
	// to actually use it, then decided not to (e.g. a retry candidate the
	// balancer already selected and recorded, but a budget check rejected
	// before any request was sent). Best-effort: if the moment has passed (the
	// window already rolled past the matching record), there may be nothing
	// left to correctly attribute the release to, so a backend may no-op rather
	// than risk releasing an unrelated, later recording.
	releaseLastRPM(ctx context.Context, credKey, modelKey string)

	// setCurrentUsage overwrites the sliding-window counters to reflect the given
	// current RPM and TPM values. Used to sync state from remote proxies.
	// Redis backends may implement this as a no-op.
	setCurrentUsage(ctx context.Context, key string, currentRPM, currentTPM int)

	// deleteKey removes all RPM/TPM counters for key.
	deleteKey(ctx context.Context, key string)

	// batchCurrentStats returns [rpm, tpm] for each key in a single round-trip.
	// Keys not found in storage return [0, 0].
	batchCurrentStats(ctx context.Context, keys []string) map[string][2]int
}
