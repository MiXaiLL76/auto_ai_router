package proxy

import (
	"context"
	"errors"
	"os"
	"sync"
	"testing"

	"github.com/google/uuid"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/auth"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/video"
	"github.com/stretchr/testify/require"
)

type fixedVideoTokens struct{ info dbmodels.TokenInfo }

func (f fixedVideoTokens) LoadTokenInfo(context.Context, auth.TokenQuerier, string) (*dbmodels.TokenInfo, error) {
	info := f.info
	return &info, nil
}

// Parallel jobs of one key never hold more than its budget, and a job that
// ends frees its hold.
func TestVideoBillingHoldsBudgetAcrossParallelJobs(t *testing.T) {
	databaseURL := os.Getenv("AIR_VIDEO_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("AIR_VIDEO_TEST_DATABASE_URL is not set")
	}
	require.NoError(t, video.MigrateDatabase(t.Context(), databaseURL))
	pool, err := pgxpool.New(t.Context(), databaseURL)
	require.NoError(t, err)
	t.Cleanup(pool.Close)
	org := "video-hold-" + uuid.NewString()
	t.Cleanup(func() {
		_, _ = pool.Exec(context.Background(), `DELETE FROM air_video_jobs WHERE organization_id=$1`, org)
	})

	budget := 1.0 // 0.35 per job: two fit, the third does not
	billing := NewVideoBilling(nil, pool, fixedVideoTokens{dbmodels.TokenInfo{
		Token: "key-hash", OrganizationID: org, DirectOrganizationID: org, MaxBudget: &budget, Spend: 0.2,
	}})
	store := video.NewPostgresStore(pool)
	principal := video.Principal{
		OrganizationID: org, APIKeyHash: "key-hash", PriceProfileID: "r8",
		PriceProfileSHA256: "sha", RatePerSecond: "0.07", Currency: "USD",
	}
	request := video.CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5, AspectRatio: "16:9"}

	const callers = 8
	jobs := make([]*video.Job, callers)
	for i := range jobs {
		jobs[i], _, err = store.CreateJob(t.Context(), principal, uuid.NewString(), request, uuid.NewString())
		require.NoError(t, err)
	}
	results := make([]error, callers)
	var wg sync.WaitGroup
	for i := range jobs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, results[i] = billing.Reserve(t.Context(), jobs[i], "")
		}()
	}
	wg.Wait()
	var held []*video.Job
	for i, result := range results {
		if result == nil {
			held = append(held, jobs[i])
			continue
		}
		require.True(t, errors.Is(result, video.ErrQuota), result)
	}
	require.Len(t, held, 2)

	// A repeated reserve of a held job is a no-op, not a second hold.
	_, err = billing.Reserve(t.Context(), held[0], "")
	require.NoError(t, err)

	// A finished job frees its hold for the next one.
	_, err = store.RejectJob(t.Context(), held[0], "test", "done")
	require.NoError(t, err)
	var next *video.Job
	for i, result := range results {
		if result != nil {
			next = jobs[i]
			break
		}
	}
	_, err = billing.Reserve(t.Context(), next, "")
	require.NoError(t, err)

	// A team key's organization comes from its team: TokenInfo leaves
	// OrganizationID empty, and the organization budget still counts the
	// holds of other keys of the organization.
	orgBudget := 1.1 // two holds of 0.35 remain above: one more fits, a second does not
	teamBilling := NewVideoBilling(nil, pool, fixedVideoTokens{dbmodels.TokenInfo{
		Token: "team-key-hash", TeamID: "team", TeamOrganizationID: org,
		OrgMaxBudget: &orgBudget, OrgSpend: new(float64),
	}})
	teamPrincipal := principal
	teamPrincipal.APIKeyHash, teamPrincipal.TeamID = "team-key-hash", "team"
	var teamResults []error
	for range 2 {
		job, _, createErr := store.CreateJob(t.Context(), teamPrincipal, uuid.NewString(), request, uuid.NewString())
		require.NoError(t, createErr)
		_, reserveErr := teamBilling.Reserve(t.Context(), job, "")
		teamResults = append(teamResults, reserveErr)
	}
	require.NoError(t, teamResults[0])
	require.ErrorIs(t, teamResults[1], video.ErrQuota)

	// A key moved to another team since its job was created is refused: the
	// job's holds and locks name the old team.
	movedBilling := NewVideoBilling(nil, pool, fixedVideoTokens{dbmodels.TokenInfo{
		Token: "team-key-hash", TeamID: "other-team", TeamOrganizationID: org,
	}})
	moved, _, err := store.CreateJob(t.Context(), teamPrincipal, uuid.NewString(), request, uuid.NewString())
	require.NoError(t, err)
	_, err = movedBilling.Reserve(t.Context(), moved, "")
	require.ErrorIs(t, err, video.ErrQuota)

	// A key without an organization holds its budget the same way.
	keyHash := "solo-" + uuid.NewString()
	t.Cleanup(func() {
		_, _ = pool.Exec(context.Background(), `DELETE FROM air_video_jobs WHERE organization_id=$1`, "key:"+keyHash)
	})
	soloBudget := 0.7 // spend 0.1: one job of 0.35 fits, a second does not
	soloBilling := NewVideoBilling(nil, pool, fixedVideoTokens{dbmodels.TokenInfo{Token: keyHash, MaxBudget: &soloBudget, Spend: 0.1}})
	soloPrincipal := video.Principal{APIKeyHash: keyHash, RatePerSecond: "0.07", Currency: "USD"}
	var soloResults []error
	for range 2 {
		job, _, createErr := store.CreateJob(t.Context(), soloPrincipal, uuid.NewString(), request, uuid.NewString())
		require.NoError(t, createErr)
		require.Equal(t, "key:"+keyHash, job.OrganizationID)
		_, reserveErr := soloBilling.Reserve(t.Context(), job, "")
		soloResults = append(soloResults, reserveErr)
	}
	require.NoError(t, soloResults[0])
	require.ErrorIs(t, soloResults[1], video.ErrQuota)
}
