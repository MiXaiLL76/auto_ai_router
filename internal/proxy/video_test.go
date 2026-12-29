package proxy

import (
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/mixaill76/auto_ai_router/internal/video"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type videoSpendCommitter struct {
	entries []*dbmodels.SpendLogEntry
}

func TestVideoPrincipalResolverUsesOrganizationPolicyPrice(t *testing.T) {
	pricePath := filepath.Join(t.TempDir(), "prices.json")
	require.NoError(t, os.WriteFile(pricePath, []byte(`{"runway/gen4_turbo":{"output_cost_per_video_per_second":0.07}}`), 0600))
	manager := routermodels.New(testhelpers.NewTestLogger(), 100, nil)
	manager.SetClientModelIDs([]string{"runway/gen4_turbo"})
	manager.SetExternalModelIDs([]string{"runway/gen4_turbo"})
	policies, err := routermodels.LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "r8",
		ModelPricesLink: pricePath,
		AllowlistSet:    true,
		ModelAllowlist:  []string{"runway/gen4_turbo"},
	}}, manager, routermodels.OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled: true, LiteLLMDBRequired: true,
	})
	require.NoError(t, err)
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"video-key": {
			Token: "video-key-hash", UserID: "user-1", TeamID: "team-1",
			DirectOrganizationID: "org-1", OrganizationID: "org-1", Payer: dbmodels.PayerOrganization,
		},
	}}
	// Personal user limits do not apply to keys assigned to a team.
	userBudget := 10.0
	db.tokens["video-key"].UserMaxBudget = &userBudget
	builder := NewTestProxyBuilder().WithMasterKey("master-key")
	builder.config.ModelManager = manager
	builder.config.OrganizationPolicies = policies
	prx := builder.Build()
	prx.LiteLLMDB = db

	request := httptest.NewRequest(http.MethodPost, "/v1/videos", nil)
	request.Header.Set("Authorization", "Bearer video-key")
	response := httptest.NewRecorder()
	principal, err := NewVideoPrincipalResolver(prx, nil).ResolvePrincipal(response, request, "runway/gen4_turbo")
	require.NoError(t, err)
	require.Equal(t, "org-1", principal.OrganizationID)
	require.Equal(t, "video-key-hash", principal.APIKeyHash)
	require.Equal(t, "r8", principal.PriceProfileID)
	require.Equal(t, "0.07", principal.RatePerSecond)
	require.Equal(t, "USD", principal.Currency)
	require.Equal(t, "organization", principal.Payer, "the payer is recorded at admission")

	t.Run("team override sets the video rate", func(t *testing.T) {
		originalRegistry := prx.priceRegistry
		prx.priceRegistry = routermodels.NewModelPriceRegistry()
		t.Cleanup(func() { prx.priceRegistry = originalRegistry })
		_, err := prx.priceRegistry.LoadPriceDocument(writeProxyPolicyPrices(t, `{
			"$overrides":{"teams":{"team-1":{"runway/gen4_turbo":{"output_cost_per_video_per_second":0.02}}}}
		}`))
		require.NoError(t, err)

		request := httptest.NewRequest(http.MethodPost, "/v1/videos", nil)
		request.Header.Set("Authorization", "Bearer video-key")
		principal, err := NewVideoPrincipalResolver(prx, nil).ResolvePrincipal(httptest.NewRecorder(), request, "runway/gen4_turbo")
		require.NoError(t, err)
		require.Equal(t, "0.02", principal.RatePerSecond)
	})

	t.Run("credential restriction blocks creation and keeps existing jobs accessible", func(t *testing.T) {
		db.tokens["video-key"].TeamMetadata = map[string]interface{}{"allowed_cred": []string{"route-01"}}
		t.Cleanup(func() { db.tokens["video-key"].TeamMetadata = nil })
		resolver := NewVideoPrincipalResolver(prx, nil)
		request := httptest.NewRequest(http.MethodPost, "/v1/videos", nil)
		request.Header.Set("Authorization", "Bearer video-key")
		response := httptest.NewRecorder()
		_, err := resolver.ResolvePrincipal(response, request, "runway/gen4_turbo")
		require.ErrorIs(t, err, errNoPermittedCredential)
		require.Equal(t, http.StatusServiceUnavailable, response.Code)
		require.NotContains(t, response.Body.String(), "route-01")

		expected := principal
		expected.RatePerSecond = ""
		// An existing-job lookup (model == "") returns before videoPrice is
		// ever called, so it never sets PriceSource either.
		expected.PriceSource = ""
		for _, method := range []string{http.MethodGet, http.MethodDelete} {
			request := httptest.NewRequest(method, "/v1/videos/vid-existing", nil)
			request.Header.Set("Authorization", "Bearer video-key")
			existing, err := resolver.ResolvePrincipal(httptest.NewRecorder(), request, "")
			require.NoError(t, err)
			require.Equal(t, expected, existing)
		}
	})

	prx.keyRateLimitsEnabled = true
	prx.keyRateLimiter = ratelimit.New()
	limit := int64(1)
	db.tokens["video-key"].RPMLimit = &limit
	// A repeat of an existing Idempotency-Key gets its job back and does not
	// count against RPM; any other create does.
	resolver := NewVideoPrincipalResolver(prx, videoKnownKeys{"org-1/known": true})
	for _, step := range []struct {
		idem string
		want int
	}{{"", http.StatusOK}, {"known", http.StatusOK}, {"new", http.StatusTooManyRequests}} {
		request := httptest.NewRequest(http.MethodPost, "/v1/videos", nil)
		request.Header.Set("Authorization", "Bearer video-key")
		request.Header.Set("Idempotency-Key", step.idem)
		response := httptest.NewRecorder()
		_, err = resolver.ResolvePrincipal(response, request, "runway/gen4_turbo")
		require.Equal(t, step.want, response.Code, "idempotency key %q", step.idem)
		require.Equal(t, step.want == http.StatusOK, err == nil)
	}
}

// TestVideoPrincipalResolverLogsShadowComparison: a custom-priced
// organization's video jobs must be covered by the same shadow-mode price
// comparison as chat/vision requests (admitOrganizationModel), not only
// bypass it because video resolves its price through a different path
// (videoPrice).
func TestVideoPrincipalResolverLogsShadowComparison(t *testing.T) {
	pricePath := filepath.Join(t.TempDir(), "prices.json")
	require.NoError(t, os.WriteFile(pricePath, []byte(`{"runway/gen4_turbo":{"output_cost_per_video_per_second":0.07}}`), 0600))
	manager := routermodels.New(testhelpers.NewTestLogger(), 100, nil)
	manager.SetClientModelIDs([]string{"runway/gen4_turbo"})
	manager.SetExternalModelIDs([]string{"runway/gen4_turbo"})
	policies, err := routermodels.LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "r8",
		ModelPricesLink: pricePath,
		AllowlistSet:    true,
		ModelAllowlist:  []string{"runway/gen4_turbo"},
	}}, manager, routermodels.OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled: true, LiteLLMDBRequired: true,
	})
	require.NoError(t, err)
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"video-key": {
			Token: "video-key-hash", UserID: "user-1", TeamID: "team-1",
			DirectOrganizationID: "org-1", OrganizationID: "org-1", Payer: dbmodels.PayerOrganization,
		},
	}}
	userBudget := 10.0
	db.tokens["video-key"].UserMaxBudget = &userBudget

	store := routermodels.NewPriceProfileStore()
	store.Replace(map[string]routermodels.PriceProfileVersion{
		// Deliberately different from the file price (0.07) to force a
		// shadow disagreement.
		"r8": {Prices: map[string]*routermodels.ModelPrice{"runway/gen4_turbo": {OutputCostPerVideoPerSecond: 0.05}}},
	})
	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutShadow}, routermodels.Rollout{})

	builder := NewTestProxyBuilder().WithMasterKey("master-key")
	builder.config.ModelManager = manager
	builder.config.OrganizationPolicies = policies
	builder.config.PriceProfileStore = store
	builder.config.RolloutStore = rollout
	prx := builder.Build()
	prx.LiteLLMDB = db
	handler := &recordingHandler{}
	prx.logger = slog.New(handler)

	request := httptest.NewRequest(http.MethodPost, "/v1/videos", nil)
	request.Header.Set("Authorization", "Bearer video-key")
	_, err = NewVideoPrincipalResolver(prx, nil).ResolvePrincipal(httptest.NewRecorder(), request, "runway/gen4_turbo")
	require.NoError(t, err)

	var found bool
	for _, record := range handler.records {
		if record.Level == slog.LevelWarn && strings.Contains(record.Message, "disagree") {
			found = true
			break
		}
	}
	require.True(t, found, "expected a price shadow disagreement warning among the logged records")
}

type videoKnownKeys map[string]bool

func (k videoKnownKeys) HasIdempotencyKey(_ context.Context, org, idem string) (bool, error) {
	return k[org+"/"+idem], nil
}

func TestVideoRateLimitedAppliesRPMOnly(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.keyRateLimitsEnabled = true
	prx.keyRateLimiter = ratelimit.New()
	one, tokens := int64(1), int64(1)
	info := &dbmodels.TokenInfo{Token: "key", TeamID: "team", TeamRPMLimit: &one, TPMLimit: &tokens}
	require.False(t, prx.videoRateLimited(t.Context(), info), "the first request fits, TPM is ignored")
	require.True(t, prx.videoRateLimited(t.Context(), info), "the team RPM is spent")
	require.False(t, prx.videoRateLimited(t.Context(), &dbmodels.TokenInfo{Token: "other", TPMLimit: &tokens}))

	prx.keyRateLimitsEnabled = false
	require.False(t, prx.videoRateLimited(t.Context(), info), "disabled key rate limits admit")
}

func TestVideoBudgetExceededCountsHoldsPerLevel(t *testing.T) {
	keyBudget, teamBudget := 1.0, 10.0
	info := &dbmodels.TokenInfo{
		Token: "key", TeamID: "team", UserID: "user",
		MaxBudget: &keyBudget, Spend: 0.3,
		TeamMaxBudget: &teamBudget, TeamSpend: &keyBudget,
	}
	levels := budgetLevels(info)
	require.False(t, videoBudgetExceeded(levels, videoHolds{key: 0.35}, 0.35))
	require.True(t, videoBudgetExceeded(levels, videoHolds{key: 0.36}, 0.35), "key holds exceed the key budget")
	require.True(t, videoBudgetExceeded(levels, videoHolds{team: 8.7}, 0.35), "team holds exceed the team budget")
	require.False(t, videoBudgetExceeded(levels, videoHolds{user: 100, org: 100}, 0.35), "levels without a budget ignore holds")
}

func (c *videoSpendCommitter) CommitSpend(_ context.Context, entry *dbmodels.SpendLogEntry) (litellmdb.SpendCommitResult, error) {
	c.entries = append(c.entries, entry)
	return litellmdb.SpendCommitResult{Inserted: len(c.entries) == 1, EffectiveRequestID: entry.RequestID}, nil
}

func TestVideoBillingUsesStableSpendIdentityAndOrganizationProfile(t *testing.T) {
	committer := new(videoSpendCommitter)
	billing := NewVideoBilling(committer, nil, nil)
	job := &video.Job{
		ID:           "vid-stable",
		CreatedAt:    time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC),
		QuotedAmount: "0.35",
		Currency:     "USD",
		Request: video.CreateRequest{
			Model:           "runway/gen4_turbo",
			DurationSeconds: 5,
		},
		Principal: video.Principal{
			OrganizationID:     "org-1",
			APIKeyHash:         "key-hash",
			UserID:             "user-1",
			TeamID:             "team-1",
			BillingTeamID:      "team-1",
			PriceProfileID:     "cloud-ru-usd-2026-07-15-r8",
			PriceProfileSHA256: "profile-sha",
			RatePerSecond:      "0.07",
			Currency:           "USD",
			Payer:              "organization",
		},
	}

	require.NoError(t, billing.Settle(t.Context(), job, job.ID+":settle"))
	require.NoError(t, billing.Settle(t.Context(), job, job.ID+":settle"))
	require.Len(t, committer.entries, 2)
	for _, entry := range committer.entries {
		require.Equal(t, job.ID, entry.RequestID)
		require.Equal(t, job.ID, entry.AirEventID)
		require.Equal(t, "avideo_generation", entry.CallType)
		require.Equal(t, 0.35, entry.Spend)
		require.Equal(t, "org-1", entry.OrganizationID)
		require.Equal(t, "key-hash", entry.APIKey)
		require.Equal(t, "team-1", entry.BillingTeamID)
		require.Equal(t, dbmodels.PayerOrganization, entry.Payer)
		var metadata map[string]any
		require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &metadata))
		require.Equal(t, float64(5), metadata["video_duration_seconds"])
		require.Equal(t, "cloud-ru-usd-2026-07-15-r8", metadata["organization_price_profile_id"])
	}
}

func TestVideoBillingChargesUnfinishedJobTheProviderCharged(t *testing.T) {
	committer := new(videoSpendCommitter)
	billing := NewVideoBilling(committer, nil, nil)
	job := &video.Job{
		ID:           "vid-refused",
		QuotedAmount: "0.30",
		Request:      video.CreateRequest{Model: "runway/gen4.5", DurationSeconds: 2},
		Principal:    video.Principal{OrganizationID: "org-1", APIKeyHash: "key-hash", Payer: "organization"},
	}
	job.ErrorCode, job.ErrorMessage = "provider_failed", "Text prompt did not pass moderation"
	job.ProviderCost, job.ProviderCostReason = "0.24", "SAFETY.INPUT.PUBLIC_FIGURE"
	require.NoError(t, billing.Release(t.Context(), job, ""))
	require.Len(t, committer.entries, 1)
	entry := committer.entries[0]
	require.Equal(t, job.ID, entry.RequestID)
	require.Equal(t, "failure", entry.Status)
	require.Equal(t, 0.30, entry.Spend, "the client pays the quoted amount")
	require.Equal(t, "key-hash", entry.APIKey)
	var metadata map[string]any
	require.NoError(t, json.Unmarshal([]byte(entry.Metadata), &metadata))
	require.Equal(t, 0.24, metadata["provider_reported_cost"])
	require.Equal(t, "failure", metadata["status"])
	require.Equal(t, map[string]any{
		"error_message": "The prompt was blocked by the provider's content policy",
		"error_code":    float64(http.StatusBadRequest),
		"error_class":   "BadRequestError",
	}, metadata["error_information"])
}

// Every failed job is logged with the error fields of a text request, and
// costs nothing unless the provider charged for it. The job's own text may come from
// the provider and is never logged.
func TestVideoBillingLogsFailedJobAsFailure(t *testing.T) {
	for code, want := range map[string]struct {
		status  int
		class   string
		message string
	}{
		"cancelled":              {StatusClientClosedRequest, "ClientDisconnected", "Cancelled by the client"},
		"insufficient_quota":     {http.StatusPaymentRequired, "InsufficientQuotaError", "Budget exceeded"},
		"internal_error":         {http.StatusInternalServerError, "InternalServerError", "Request failed"},
		"provider_failed":        {http.StatusBadGateway, "APIConnectionError", "Request failed"},
		"submission_unknown":     {http.StatusBadGateway, "APIConnectionError", "Request failed"},
		video.CodeResultDownload: {http.StatusInternalServerError, "InternalServerError", "The generated video could not be downloaded or stored"},
		video.CodeContentPolicy:  {http.StatusBadRequest, "BadRequestError", "The prompt was blocked by the provider's content policy"},
		video.CodeInvalidImage:   {http.StatusBadRequest, "BadRequestError", "Invalid image data"},
	} {
		t.Run(code, func(t *testing.T) {
			committer := new(videoSpendCommitter)
			job := &video.Job{ID: "vid-failed", QuotedAmount: "0.30", ErrorCode: code, ErrorMessage: "job text"}
			require.NoError(t, NewVideoBilling(committer, nil, nil).Release(t.Context(), job, ""))
			require.Len(t, committer.entries, 1)
			require.Equal(t, "failure", committer.entries[0].Status)
			require.Zero(t, committer.entries[0].Spend)
			var metadata map[string]any
			require.NoError(t, json.Unmarshal([]byte(committer.entries[0].Metadata), &metadata))
			require.NotContains(t, metadata, "provider_reported_cost")
			require.Equal(t, map[string]any{
				"error_message": want.message,
				"error_code":    float64(want.status),
				"error_class":   want.class,
			}, metadata["error_information"])
		})
	}
}

// A Qodo-flagged Medium finding: the window a schedule resolved at admission
// (recorded on video.Principal.PriceWindow by ResolvePrincipal) must reach
// settlement metadata the same way a text/vision request's spend event
// records billing_price_window, and must not appear at all for a job whose
// price had no schedule.
func TestVideoBillingRecordsPriceWindow(t *testing.T) {
	committer := new(videoSpendCommitter)
	billing := NewVideoBilling(committer, nil, nil)
	job := &video.Job{
		ID:           "vid-window",
		CreatedAt:    time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC),
		QuotedAmount: "0.35",
		Currency:     "USD",
		Request: video.CreateRequest{
			Model:           "runway/gen4_turbo",
			DurationSeconds: 5,
		},
		Principal: video.Principal{
			OrganizationID: "org-1",
			APIKeyHash:     "key-hash",
			RatePerSecond:  "0.07",
			Currency:       "USD",
			Payer:          "organization",
			PriceWindow:    "night",
		},
	}

	require.NoError(t, billing.Settle(t.Context(), job, job.ID+":settle"))
	require.Len(t, committer.entries, 1)
	var metadata map[string]any
	require.NoError(t, json.Unmarshal([]byte(committer.entries[0].Metadata), &metadata))
	assert.Equal(t, "night", metadata["billing_price_window"])
}

func TestVideoBillingOmitsPriceWindowWhenUnscheduled(t *testing.T) {
	committer := new(videoSpendCommitter)
	billing := NewVideoBilling(committer, nil, nil)
	job := &video.Job{
		ID:           "vid-no-window",
		CreatedAt:    time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC),
		QuotedAmount: "0.35",
		Currency:     "USD",
		Request: video.CreateRequest{
			Model:           "runway/gen4_turbo",
			DurationSeconds: 5,
		},
		Principal: video.Principal{
			OrganizationID: "org-1",
			APIKeyHash:     "key-hash",
			RatePerSecond:  "0.07",
			Currency:       "USD",
			Payer:          "organization",
		},
	}

	require.NoError(t, billing.Settle(t.Context(), job, job.ID+":settle"))
	require.Len(t, committer.entries, 1)
	var metadata map[string]any
	require.NoError(t, json.Unmarshal([]byte(committer.entries[0].Metadata), &metadata))
	assert.NotContains(t, metadata, "billing_price_window")
}

// A Qodo-flagged Medium finding: videoPrice/ResolvePrincipal resolved a
// scheduled price's window but never recorded it on the principal, so a
// video job's settlement metadata could never say which window applied.
func TestVideoPrincipalResolverPropagatesPriceWindow(t *testing.T) {
	pricePath := filepath.Join(t.TempDir(), "prices.json")
	require.NoError(t, os.WriteFile(pricePath, []byte(`{"runway/gen4_turbo":{
		"output_cost_per_video_per_second":0.07,
		"pricing_schedule":[
			{"name":"day","start_utc":"06:00","end_utc":"18:00","output_cost_per_video_per_second":0.07},
			{"name":"night","start_utc":"18:00","end_utc":"06:00","output_cost_per_video_per_second":0.03}
		]
	}}`), 0600))
	manager := routermodels.New(testhelpers.NewTestLogger(), 100, nil)
	manager.SetClientModelIDs([]string{"runway/gen4_turbo"})
	manager.SetExternalModelIDs([]string{"runway/gen4_turbo"})
	policies, err := routermodels.LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "r8",
		ModelPricesLink: pricePath,
		AllowlistSet:    true,
		ModelAllowlist:  []string{"runway/gen4_turbo"},
	}}, manager, routermodels.OrganizationPolicyLoadOptions{
		LiteLLMDBEnabled: true, LiteLLMDBRequired: true,
	})
	require.NoError(t, err)
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"video-key": {
			Token: "video-key-hash", UserID: "user-1", TeamID: "team-1",
			DirectOrganizationID: "org-1", OrganizationID: "org-1", Payer: dbmodels.PayerOrganization,
		},
	}}
	builder := NewTestProxyBuilder().WithMasterKey("master-key")
	builder.config.ModelManager = manager
	builder.config.OrganizationPolicies = policies
	prx := builder.Build()
	prx.LiteLLMDB = db

	request := httptest.NewRequest(http.MethodPost, "/v1/videos", nil)
	request.Header.Set("Authorization", "Bearer video-key")
	response := httptest.NewRecorder()
	principal, err := NewVideoPrincipalResolver(prx, nil).ResolvePrincipal(response, request, "runway/gen4_turbo")
	require.NoError(t, err)
	require.Contains(t, []string{"day", "night"}, principal.PriceWindow,
		"whichever window the admission instant fell into must be recorded on the principal")
	if principal.PriceWindow == "day" {
		assert.Equal(t, "0.07", principal.RatePerSecond)
	} else {
		assert.Equal(t, "0.03", principal.RatePerSecond)
	}
}

// A user or team key without an organization owns its jobs and is priced
// from model_prices_link with its team's overrides. A key of an organization
// without a video policy still gets 404.
func TestVideoPrincipalResolverPricesKeysWithoutOrganization(t *testing.T) {
	manager := routermodels.New(testhelpers.NewTestLogger(), 100, nil)
	manager.SetExternalModelIDs([]string{"runway/gen4_turbo"})
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"user-key": {Token: "user-key-hash", UserID: "user-1"},
		"team-key": {Token: "team-key-hash", UserID: "user-1", TeamID: "team-1", CostMarginLayers: []dbmodels.CostMarginLayer{{
			Providers: dbmodels.CostMarginConfig{"runway": {Percentage: 0.2, FixedAmount: 0.01}},
		}}},
		"global-key": {Token: "global-key-hash", UserID: "user-2", CostMarginLayers: []dbmodels.CostMarginLayer{{
			Providers: dbmodels.CostMarginConfig{"global": {Percentage: 0.1}},
		}}},
		"dangling-key": {Token: "dangling-key-hash", TeamID: "team-deleted", TeamDangling: true},
		"org-key":      {Token: "org-key-hash", TeamID: "team-2", TeamOrganizationID: "org-without-policy"},
	}}
	builder := NewTestProxyBuilder().WithMasterKey("master-key")
	builder.config.ModelManager = manager
	prx := builder.Build()
	prx.LiteLLMDB = db
	prx.priceRegistry = routermodels.NewModelPriceRegistry()
	_, err := prx.priceRegistry.LoadPriceDocument(writeProxyPolicyPrices(t, `{
		"runway/gen4_turbo":{"output_cost_per_video_per_second":0.05},
		"$overrides":{"teams":{"team-1":{"runway/gen4_turbo":{"output_cost_per_video_per_second":0.04}}}}
	}`))
	require.NoError(t, err)
	resolve := func(key, model string) (video.Principal, int, error) {
		request := httptest.NewRequest(http.MethodPost, "/v1/videos", nil)
		request.Header.Set("Authorization", "Bearer "+key)
		response := httptest.NewRecorder()
		principal, err := NewVideoPrincipalResolver(prx, nil).ResolvePrincipal(response, request, model)
		return principal, response.Code, err
	}

	principal, _, err := resolve("user-key", "runway/gen4_turbo")
	require.NoError(t, err)
	require.Equal(t, "key:user-key-hash", principal.Scope())
	require.Empty(t, principal.OrganizationID)
	require.Equal(t, "0.05", principal.RatePerSecond)

	principal, _, err = resolve("team-key", "runway/gen4_turbo")
	require.NoError(t, err)
	require.Equal(t, "key:team-key-hash", principal.Scope())
	require.Equal(t, "team-1", principal.TeamID)
	require.Equal(t, "0.04", principal.RatePerSecond)
	require.Equal(t, "0.2", principal.MarginPercent)
	require.Equal(t, "0.01", principal.MarginFixedAmount)

	principal, _, err = resolve("global-key", "runway/gen4_turbo")
	require.NoError(t, err)
	require.Equal(t, "0.1", principal.MarginPercent)

	_, code, err := resolve("dangling-key", "runway/gen4_turbo")
	require.Error(t, err)
	require.Equal(t, http.StatusForbidden, code)

	// The master key has no budget row to hold against.
	_, code, err = resolve("master-key", "runway/gen4_turbo")
	require.Error(t, err)
	require.Equal(t, http.StatusNotFound, code)

	_, code, err = resolve("user-key", "runway/unknown")
	require.Error(t, err)
	require.Equal(t, http.StatusNotFound, code)

	_, code, err = resolve("org-key", "runway/gen4_turbo")
	require.Error(t, err)
	require.Equal(t, http.StatusNotFound, code)
}
