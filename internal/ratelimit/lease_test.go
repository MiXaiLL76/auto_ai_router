package ratelimit

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A review of PR #553 found that releasing a budget-rejected candidate's RPM
// slot decremented whatever the current second's bucket held, not the record
// that caller made. Under concurrent requests on the same key that could
// remove another request's slot. The lease returned by TryAllowAllLease
// identifies the exact bucket, so releasing it leaves other records alone.
func TestLocalReleaseLeaseRemovesOnlyItsOwnRecord(t *testing.T) {
	rl := New()
	rl.AddCredentialWithTPM("cred", 10, -1)

	okA, leaseA := rl.TryAllowAllLease("cred", "")
	require.True(t, okA)
	okB, _ := rl.TryAllowAllLease("cred", "")
	require.True(t, okB)
	require.Equal(t, 2, rl.GetCurrentRPM("cred"))

	rl.ReleaseLease(leaseA)
	assert.Equal(t, 1, rl.GetCurrentRPM("cred"),
		"releasing A's lease must remove only A's record, not B's")
}

// The lease also covers the model-level RPM key: a candidate with a
// model-level limit records into both, and releasing it must clear both.
func TestLocalReleaseLeaseRemovesCredAndModelRecords(t *testing.T) {
	rl := New()
	rl.AddCredentialWithTPM("cred", 10, -1)
	rl.AddModelWithTPM("cred", "model", 10, -1)

	ok, lease := rl.TryAllowAllLease("cred", "model")
	require.True(t, ok)
	require.Equal(t, 1, rl.GetCurrentRPM("cred"))
	require.Equal(t, 1, rl.GetCurrentModelRPM("cred", "model"))

	rl.ReleaseLease(lease)
	assert.Equal(t, 0, rl.GetCurrentRPM("cred"))
	assert.Equal(t, 0, rl.GetCurrentModelRPM("cred", "model"))
}

// A zero lease (a failed TryAllowAll) must be a harmless no-op.
func TestReleaseZeroLeaseIsNoop(t *testing.T) {
	rl := New()
	rl.AddCredentialWithTPM("cred", 10, -1)
	ok, _ := rl.TryAllowAllLease("cred", "")
	require.True(t, ok)

	rl.ReleaseLease(RPMLease{})
	assert.Equal(t, 1, rl.GetCurrentRPM("cred"))
}
