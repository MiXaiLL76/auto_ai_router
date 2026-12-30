package video

import (
	"context"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/stretchr/testify/require"
)

func TestPostgresStoreIdempotencyIsolationAndLeaseFencing(t *testing.T) {
	databaseURL := os.Getenv("AIR_VIDEO_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("AIR_VIDEO_TEST_DATABASE_URL is not set")
	}
	pool, err := pgxpool.New(t.Context(), databaseURL)
	require.NoError(t, err)
	t.Cleanup(pool.Close)

	store := NewPostgresStore(pool)
	require.NoError(t, MigrateDatabase(t.Context(), databaseURL))
	require.NoError(t, store.CheckSchema(t.Context()))
	org := "video-test-" + uuid.NewString()
	t.Cleanup(func() {
		_, _ = pool.Exec(context.Background(), `DELETE FROM air_video_uploads WHERE organization_id=$1`, org)
		_, _ = pool.Exec(context.Background(), `DELETE FROM air_video_jobs WHERE organization_id=$1`, org)
	})

	principal := Principal{
		OrganizationID:     org,
		PriceProfileID:     "r8",
		PriceProfileSHA256: "sha",
		RatePerSecond:      "0.07",
		Currency:           "USD",
	}
	request := CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5, AspectRatio: "16:9"}
	const callers = 12
	jobs := make(chan *Job, callers)
	errors := make(chan error, callers)
	var wg sync.WaitGroup
	for range callers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			job, _, createErr := store.CreateJob(t.Context(), principal, "same-key", request, "same-hash")
			if createErr != nil {
				errors <- createErr
				return
			}
			jobs <- job
		}()
	}
	wg.Wait()
	close(jobs)
	close(errors)
	for createErr := range errors {
		require.NoError(t, createErr)
	}
	var id string
	for job := range jobs {
		if id == "" {
			id = job.ID
		}
		require.Equal(t, id, job.ID)
	}

	job, err := store.GetJob(t.Context(), org, id)
	require.NoError(t, err)
	require.Equal(t, StateReserving, job.State)
	job, err = store.ActivateJob(t.Context(), job, Reservation{ID: id, Handle: id, Amount: "0.35", Currency: "USD"})
	require.NoError(t, err)

	claimed, err := store.ClaimJob(t.Context(), "worker-a", time.Now().UTC(), 5*time.Minute)
	require.NoError(t, err)
	require.Equal(t, id, claimed.ID)
	require.Equal(t, "worker-a", claimed.LeaseOwner)
	require.Greater(t, claimed.Version, job.Version)

	_, err = store.GetJob(t.Context(), "foreign-org", id)
	require.ErrorIs(t, err, ErrNotFound)
	_, err = store.Transition(t.Context(), job, StateSubmitting, JobUpdate{})
	require.ErrorIs(t, err, ErrStateChanged)

	cost, reason := "0.24", "SAFETY.INPUT.PUBLIC_FIGURE"
	failed, err := store.Transition(t.Context(), claimed, StateFailed, JobUpdate{ProviderCost: &cost, ProviderCostReason: &reason})
	require.NoError(t, err)
	require.Equal(t, cost, failed.ProviderCost)
	require.Equal(t, reason, failed.ProviderCostReason)

	// A rejected job is failed for the client and claimable at once, although
	// the worker that rejected it held a lease.
	_, _, err = store.CreateJob(t.Context(), Principal{OrganizationID: org, RatePerSecond: "0.07", Currency: "USD"}, "refused", CreateRequest{Model: "runway/gen4.5", DurationSeconds: 5}, "refused-hash")
	require.NoError(t, err)
	refused, err := store.ClaimJob(t.Context(), "worker-a", time.Now().UTC().Add(time.Minute), 5*time.Minute)
	require.NoError(t, err)
	refused, err = store.RejectJob(t.Context(), refused, "insufficient_quota", "refused")
	require.NoError(t, err)
	require.Equal(t, StateReleasing, refused.State)
	require.Equal(t, StatusFailed, refused.Status)
	_, err = store.RejectJob(t.Context(), refused, "insufficient_quota", "refused")
	require.ErrorIs(t, err, ErrStateChanged)

	reclaimed, err := store.ClaimJob(t.Context(), "worker-b", time.Now().UTC().Add(time.Second), 5*time.Minute)
	require.NoError(t, err)
	require.Equal(t, refused.ID, reclaimed.ID)
	retried, err := store.Transition(t.Context(), reclaimed, StateReleasing, JobUpdate{IncrementAttempts: true})
	require.NoError(t, err)
	require.Equal(t, StatusFailed, retried.Status)
	done, err := store.Transition(t.Context(), retried, StateFailed, JobUpdate{})
	require.NoError(t, err)
	require.Equal(t, StatusFailed, done.Status)

	// Refusing a cancellation puts the job back to processing and forgets the request.
	_, _, err = store.CreateJob(t.Context(), Principal{OrganizationID: org, RatePerSecond: "0.07", Currency: "USD"}, "cancelled", CreateRequest{Model: "runway/gen4.5", DurationSeconds: 5}, "cancelled-hash")
	require.NoError(t, err)
	running, err := store.ClaimJob(t.Context(), "worker-a", time.Now().UTC().Add(time.Minute), 5*time.Minute)
	require.NoError(t, err)
	_, err = store.RequestCancel(t.Context(), org, running.ID)
	require.NoError(t, err)
	kept := ""
	for _, to := range []State{StateCancelRequested, StateCancelling, StateProcessing} {
		running, err = store.Transition(t.Context(), running, to, JobUpdate{ErrorCode: &kept, RetainLease: true})
		require.NoError(t, err)
		require.Equal(t, to != StateProcessing, running.CancelRequested)
	}
	require.Equal(t, StateProcessing, running.State)
}
