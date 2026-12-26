// Package ratelimit enforces request and token rate limits, locally or via a shared backend.
package ratelimit

import "context"

// RPMLease identifies the exact RPM records one successful tryAllowAll made,
// so a caller that consumed a slot and then decided not to use it can release
// exactly those records. Without the lease, a release could only guess (the
// newest entry in the window), and under concurrent requests on the same key
// that guess can hit another request's record instead of this caller's.
//
// The fields are backend-specific and opaque to callers: a lease is only ever
// handed back to the backend that issued it, through releaseRPM.
type RPMLease struct {
	valid bool

	credKey  string
	modelKey string

	// Local backend: the one-second bucket each record landed in.
	credSec  int64
	modelSec int64

	// Redis backend: the ZSET member each record was added as.
	credMember  string
	modelMember string
}

// IsZero reports whether the lease was never issued (a no-op release).
func (l RPMLease) IsZero() bool { return !l.valid }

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
	// model RPM+TPM. Records credential and model RPM only when all checks pass,
	// and returns a lease identifying those exact records.
	// limit == -1 means unlimited for any individual limit.
	tryAllowAll(ctx context.Context, credKey string, credRPM, credTPM int, modelKey string, modelRPM, modelTPM int) (bool, RPMLease)

	// releaseRPM undoes exactly the RPM records lease identifies (see RPMLease):
	// the caller selected a candidate to actually use it, then decided not to
	// (e.g. a retry candidate the balancer already selected and recorded, but a
	// budget check rejected before any request was sent). Removing the exact
	// records is what makes the release safe under concurrent requests on the
	// same key: a "newest entry" release could remove another request's record.
	// Best-effort: an already-expired record is simply gone, nothing to undo.
	releaseRPM(ctx context.Context, lease RPMLease)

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
