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
	rejected, err := store.RejectJob(t.Context(), held[0], "test", "done")
	require.NoError(t, err)
	_, err = store.Transition(t.Context(), rejected, video.StateFailed, video.JobUpdate{})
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

// A job an organization pays for is not held against its owner's personal
// budget: the payer recorded at admission leaves it out of the user level. A
// job admitted before the payer was recorded has none and is still counted.
func TestVideoBillingLeavesOrganizationJobsOutOfTheOwnersHolds(t *testing.T) {
	databaseURL := os.Getenv("AIR_VIDEO_TEST_DATABASE_URL")
	if databaseURL == "" {
		t.Skip("AIR_VIDEO_TEST_DATABASE_URL is not set")
	}
	require.NoError(t, video.MigrateDatabase(t.Context(), databaseURL))
	pool, err := pgxpool.New(t.Context(), databaseURL)
	require.NoError(t, err)
	t.Cleanup(pool.Close)
	user, org, personalKey := "owner-"+uuid.NewString(), "video-payer-"+uuid.NewString(), "personal-"+uuid.NewString()
	t.Cleanup(func() {
		_, _ = pool.Exec(context.Background(), `DELETE FROM air_video_jobs WHERE organization_id = ANY($1)`,
			[]string{org, "key:" + personalKey})
	})
	store := video.NewPostgresStore(pool)
	request := video.CreateRequest{Model: "runway/gen4.5", Prompt: "test", DurationSeconds: 5, AspectRatio: "16:9"}
	create := func(principal video.Principal) *video.Job {
		job, _, createErr := store.CreateJob(t.Context(), principal, uuid.NewString(), request, uuid.NewString())
		require.NoError(t, createErr)
		require.Equal(t, "0.35", job.QuotedAmount)
		return job
	}

	orgBilling := NewVideoBilling(nil, pool, fixedVideoTokens{dbmodels.TokenInfo{
		Token: "org-key-hash", UserID: user, OrganizationID: org, DirectOrganizationID: org, Payer: dbmodels.PayerOrganization,
	}})
	orgPrincipal := video.Principal{
		OrganizationID: org, APIKeyHash: "org-key-hash", UserID: user, PriceProfileID: "r8",
		PriceProfileSHA256: "sha", RatePerSecond: "0.07", Currency: "USD", Payer: string(dbmodels.PayerOrganization),
	}
	_, err = orgBilling.Reserve(t.Context(), create(orgPrincipal), "")
	require.NoError(t, err)

	budget := 0.5 // nothing spent: one personal job of 0.35 fits beside the organization's
	personalBilling := NewVideoBilling(nil, pool, fixedVideoTokens{dbmodels.TokenInfo{
		Token: personalKey, UserID: user, Payer: dbmodels.PayerOwner, UserMaxBudget: &budget, UserSpend: new(float64),
	}})
	personalPrincipal := video.Principal{
		APIKeyHash: personalKey, UserID: user, RatePerSecond: "0.07", Currency: "USD", Payer: string(dbmodels.PayerOwner),
	}
	personal := create(personalPrincipal)
	_, err = personalBilling.Reserve(t.Context(), personal, "")
	require.NoError(t, err, "the organization's job is not held against the owner's budget")
	rejected, err := store.RejectJob(t.Context(), personal, "test", "done")
	require.NoError(t, err)
	_, err = store.Transition(t.Context(), rejected, video.StateFailed, video.JobUpdate{})
	require.NoError(t, err)

	// A job admitted as its owner's and reserved once its organization pays (the
	// setting changed in between) is refused: no user level would be checked,
	// yet Settle would charge the owner's 0.10 by the payer recorded at admission.
	small := 0.10
	switched := NewVideoBilling(nil, pool, fixedVideoTokens{dbmodels.TokenInfo{
		Token: "org-key-hash", UserID: user, OrganizationID: org, DirectOrganizationID: org, Payer: dbmodels.PayerOrganization,
		UserMaxBudget: &small, UserSpend: new(float64),
	}})
	admittedAsOwners := orgPrincipal
	admittedAsOwners.Payer = string(dbmodels.PayerOwner)
	_, err = switched.Reserve(t.Context(), create(admittedAsOwners), "")
	require.ErrorIs(t, err, video.ErrQuota)

	// a job held before the payer was recorded has none: counted, an overcount
	legacy := create(orgPrincipal)
	_, err = orgBilling.Reserve(t.Context(), legacy, "")
	require.NoError(t, err)
	_, err = pool.Exec(t.Context(), `UPDATE air_video_jobs SET principal = principal - 'payer' WHERE id = $1`, legacy.ID)
	require.NoError(t, err)
	_, err = personalBilling.Reserve(t.Context(), create(personalPrincipal), "")
	require.ErrorIs(t, err, video.ErrQuota)
}
