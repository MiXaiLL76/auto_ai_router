package models

import (
	"crypto/sha256"
	"encoding/binary"
)

// RolloutMode is one stage of moving a billing input (prices, the model
// catalog) from file/config.yaml to the database.
type RolloutMode string

const (
	// RolloutOff serves exclusively from the file/config.yaml source, same
	// as before the database-backed path existed. The default: an unset or
	// unrecognized mode is treated as off, never as a more active stage.
	RolloutOff RolloutMode = "off"
	// RolloutShadow serves from the file source, same as off, but signals
	// that the DB-sourced value should also be computed and compared
	// against it for logging, so discrepancies surface before anything
	// depends on the DB value.
	RolloutShadow RolloutMode = "shadow"
	// RolloutCanary serves a percentage of keys from the DB source (bucketed
	// by a stable hash of the key, so one key's traffic never flaps between
	// sources mid-rollout) and the rest from the file source.
	RolloutCanary RolloutMode = "canary"
	// RolloutFull serves every key from the DB source.
	RolloutFull RolloutMode = "full"
)

// Rollout is one rollout stage: prices and the model catalog each carry
// their own (see Rollout.Prices / Rollout.Catalog in the air_rollout row),
// so one can be ahead of the other.
type Rollout struct {
	Mode RolloutMode
	// DBPercentBP is the share of keys canary serves from the DB source, in
	// basis points (0-10000 = 0%-100%). Meaningless outside RolloutCanary.
	DBPercentBP int
}

// UseDB reports whether a request identified by key should be served from
// the DB-sourced value under this rollout stage, rather than the
// file/config.yaml one. Shadow deliberately answers false: it wants the DB
// value computed for comparison (see Shadow), never served.
func (r Rollout) UseDB(key string) bool {
	switch r.Mode {
	case RolloutFull:
		return true
	case RolloutCanary:
		if r.DBPercentBP <= 0 {
			return false
		}
		if r.DBPercentBP >= 10000 {
			return true
		}
		return rolloutBucket(key) < r.DBPercentBP
	default: // "", RolloutOff, RolloutShadow, or anything unrecognized
		return false
	}
}

// Shadow reports whether this rollout stage wants the DB-sourced value
// computed and compared against the file-sourced one even though UseDB
// never serves it.
func (r Rollout) Shadow() bool {
	return r.Mode == RolloutShadow
}

// rolloutBucket maps key onto [0, 10000) with a stable hash, so the same key
// always lands in the same bucket for the life of a rollout (no flapping
// between sources as other keys are added or removed) and so bucket
// assignment cannot be predicted or gamed from the key alone without
// computing the hash.
func rolloutBucket(key string) int {
	sum := sha256.Sum256([]byte(key))
	return int(binary.BigEndian.Uint32(sum[:4]) % 10000)
}
