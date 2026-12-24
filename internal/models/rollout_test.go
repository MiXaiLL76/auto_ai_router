package models

import (
	"fmt"
	"testing"
)

func TestRollout_UseDB(t *testing.T) {
	tests := []struct {
		name string
		r    Rollout
		want bool
	}{
		{"zero value is off", Rollout{}, false},
		{"off", Rollout{Mode: RolloutOff}, false},
		{"shadow never serves DB", Rollout{Mode: RolloutShadow}, false},
		{"full always serves DB", Rollout{Mode: RolloutFull}, true},
		{"canary at 0bp serves nothing", Rollout{Mode: RolloutCanary, DBPercentBP: 0}, false},
		{"canary at 10000bp serves everything", Rollout{Mode: RolloutCanary, DBPercentBP: 10000}, true},
		{"unrecognized mode behaves as off", Rollout{Mode: "bogus"}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.r.UseDB("some-key"); got != tt.want {
				t.Fatalf("UseDB() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestRollout_Shadow(t *testing.T) {
	if !(Rollout{Mode: RolloutShadow}).Shadow() {
		t.Fatal("expected shadow mode to report Shadow() == true")
	}
	for _, mode := range []RolloutMode{RolloutOff, RolloutCanary, RolloutFull, ""} {
		if (Rollout{Mode: mode}).Shadow() {
			t.Fatalf("expected %q to report Shadow() == false", mode)
		}
	}
}

// Canary bucketing must be stable for a given key (no flapping between
// sources as the rollout runs) and must track the configured percentage
// roughly, not just always-true or always-false.
func TestRollout_CanaryBucketingIsStableAndProportional(t *testing.T) {
	r := Rollout{Mode: RolloutCanary, DBPercentBP: 5000} // 50%

	keys := make([]string, 0, 2000)
	for i := 0; i < 2000; i++ {
		keys = append(keys, distinctTestKey(i))
	}

	// Stability: calling UseDB twice for the same key and rollout must agree.
	for _, key := range keys[:50] {
		first := r.UseDB(key)
		second := r.UseDB(key)
		if first != second {
			t.Fatalf("UseDB(%q) was not stable across calls: %v then %v", key, first, second)
		}
	}

	// Proportionality: at 50%, roughly half of a large key set lands on DB.
	useDB := 0
	for _, key := range keys {
		if r.UseDB(key) {
			useDB++
		}
	}
	pct := float64(useDB) / float64(len(keys))
	if pct < 0.4 || pct > 0.6 {
		t.Fatalf("expected roughly 50%% of keys to use DB at 5000bp, got %.1f%% (%d/%d)", pct*100, useDB, len(keys))
	}
}

func distinctTestKey(i int) string {
	return fmt.Sprintf("key-%d", i)
}
