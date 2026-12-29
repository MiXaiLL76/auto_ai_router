package proxy

import (
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The schedule test fixtures below mirror infra's price list shape: a base
// rate with pricing_schedule windows overriding it during UTC hours.

const schedulePricesJSON = `{"gpt-4o-mini":{
	"input_cost_per_token":1e-6,
	"output_cost_per_token":2e-6,
	"pricing_schedule":[
		{"name":"day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":1e-6,"output_cost_per_token":2e-6},
		{"name":"night","start_utc":"18:00","end_utc":"06:00","input_cost_per_token":5e-7,"output_cost_per_token":1e-6}
	]
}}`

func scheduleRegistry(t *testing.T, body string) *routermodels.ModelPriceRegistry {
	t.Helper()
	registry := routermodels.NewModelPriceRegistry()
	prices, err := routermodels.LoadModelPrices(writeProxyPolicyPrices(t, body))
	require.NoError(t, err)
	registry.Update(prices)
	return registry
}

func TestResolveBillingPrice_AppliesScheduleWindowAtRequestStart(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.priceRegistry = scheduleRegistry(t, schedulePricesJSON)

	// 10:00 UTC -> day window.
	dayCtx := testLogCtx(t)
	dayCtx.StartTime = time.Date(2026, 12, 18, 10, 0, 0, 0, time.UTC)
	dayCtx.ModelID = "gpt-4o-mini"
	_, dayPrice := prx.resolveBillingPrice(dayCtx, "gpt-4o-mini", "gpt-4o-mini", "")
	require.NotNil(t, dayPrice)
	assert.Equal(t, 1e-6, dayPrice.InputCostPerToken)
	assert.Equal(t, "day", dayCtx.PriceWindow)

	// 22:00 UTC -> night window, cheaper rates.
	nightCtx := testLogCtx(t)
	nightCtx.StartTime = time.Date(2026, 12, 18, 22, 0, 0, 0, time.UTC)
	nightCtx.ModelID = "gpt-4o-mini"
	_, nightPrice := prx.resolveBillingPrice(nightCtx, "gpt-4o-mini", "gpt-4o-mini", "")
	require.NotNil(t, nightPrice)
	assert.Equal(t, 5e-7, nightPrice.InputCostPerToken)
	assert.Equal(t, 1e-6, nightPrice.OutputCostPerToken)
	assert.Equal(t, "night", nightCtx.PriceWindow)
}

func TestResolveBillingPrice_ScheduleInstantFrozenForTheRequest(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.priceRegistry = scheduleRegistry(t, schedulePricesJSON)

	logCtx := testLogCtx(t)
	logCtx.StartTime = time.Date(2026, 12, 18, 17, 59, 59, 0, time.UTC) // still day
	logCtx.ModelID = "gpt-4o-mini"

	_, first := prx.resolveBillingPrice(logCtx, "gpt-4o-mini", "gpt-4o-mini", "")
	require.NotNil(t, first)
	assert.Equal(t, "day", logCtx.PriceWindow)
	frozen := logCtx.priceAt
	require.False(t, frozen.IsZero())

	// Even after the wall clock (or the caller's later lookup) would fall into
	// the next window, the request's cached billing price stays on its instant.
	_, again := prx.resolveBillingPrice(logCtx, "gpt-4o-mini", "gpt-4o-mini", "")
	assert.Same(t, first, again)
	assert.Equal(t, frozen, logCtx.priceAt)

	// A fresh resolution at a different instant would see the other window, but
	// this request must keep its frozen window.
	_, other, otherWindow := lookupBillingModelPriceWindowAt(prx.priceRegistry, frozen.Add(30*time.Second), "gpt-4o-mini", "gpt-4o-mini", "")
	assert.Equal(t, "night", otherWindow)
	require.NotNil(t, other)
	assert.Equal(t, 5e-7, other.InputCostPerToken)
}

func TestBillingPriceResolver_AppliesScheduleForReferencedToolModel(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.priceRegistry = scheduleRegistry(t, `{
		"gpt-4o-mini": {"input_cost_per_token":1e-6, "image_generation_tool_model":"img-model"},
		"img-model": {"input_cost_per_token":1e-5, "pricing_schedule":[
			{"name":"day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":1e-5},
			{"name":"night","start_utc":"18:00","end_utc":"06:00","input_cost_per_token":2e-5}
		]}
	}`)

	logCtx := testLogCtx(t)
	logCtx.StartTime = time.Date(2026, 12, 18, 20, 0, 0, 0, time.UTC) // night
	resolver := prx.billingPriceResolver(logCtx)
	resolved := resolver("img-model")
	require.NotNil(t, resolved)
	assert.Equal(t, 2e-5, resolved.InputCostPerToken, "the referenced model's schedule window is resolved too")
	// A Qodo-flagged Confirmed finding: the tool model's own resolved window
	// must be recorded somewhere auditable, kept apart from the primary
	// model's PriceWindow (which this resolver call must not touch).
	assert.Equal(t, "night", logCtx.ToolPriceWindow)
	assert.Empty(t, logCtx.PriceWindow, "resolving the referenced tool model's price must not overwrite the primary model's window")
}

// The companion case: a referenced tool model with no schedule of its own
// must clear any stale window from a previous resolution on the same
// logCtx, not report whatever ToolPriceWindow happened to be set before.
func TestBillingPriceResolver_ClearsToolPriceWindowWhenReferencedModelHasNoSchedule(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.priceRegistry = scheduleRegistry(t, `{
		"gpt-4o-mini": {"input_cost_per_token":1e-6, "image_generation_tool_model":"img-model"},
		"img-model": {"input_cost_per_token":1e-5}
	}`)

	logCtx := testLogCtx(t)
	logCtx.ToolPriceWindow = "stale-window"
	resolver := prx.billingPriceResolver(logCtx)
	resolved := resolver("img-model")
	require.NotNil(t, resolved)
	assert.Empty(t, logCtx.ToolPriceWindow)
}

func TestOrganizationTariffScheduleApplies(t *testing.T) {
	var upstreamModel string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		upstreamModel, _ = body["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"route-a","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000,"completion_tokens":100,"total_tokens":1100}}`))
	}))
	defer upstream.Close()

	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{
		"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1"},
	}}
	tariff := `{"public/shared":{
		"input_cost_per_token":1e-3,
		"output_cost_per_token":2e-3,
		"pricing_schedule":[
			{"name":"day","start_utc":"00:00","end_utc":"12:00","input_cost_per_token":1e-3,"output_cost_per_token":2e-3},
			{"name":"night","start_utc":"12:00","end_utc":"00:00","input_cost_per_token":5e-4,"output_cost_per_token":1e-3}
		]
	}}`
	prx := newOrganizationPolicyProxy(t, upstream.URL, db, []config.OrganizationPolicyConfig{{
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, tariff),
		ModelMappings:   map[string]string{"public/shared": "route-a"},
	}})

	// The policy's profile is loaded synchronously; a request during the night
	// window must be billed at the night rates. The request start time is
	// stamped when ProxyRequest begins (wall clock), so drive the resolution
	// through a logCtx whose StartTime is placed in the night window and check
	// the full path's admission + billing on that context.
	logCtx := testLogCtx(t)
	logCtx.StartTime = time.Date(2026, 12, 18, 20, 0, 0, 0, time.UTC)
	logCtx.TokenInfo = db.tokens["token"]
	policy, dangling := prx.OrganizationPolicyForTokenInfo(db.tokens["token"])
	require.False(t, dangling)
	require.NotNil(t, policy)
	logCtx.OrganizationPolicy = policy
	dbgW := httptest.NewRecorder()
	_, _, _, admitted := prx.admitOrganizationModel(dbgW, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`)), reqbody.New([]byte(`{"model":"public/shared","messages":[]}`)), "public/shared", logCtx)
	require.True(t, admitted, "response: %s", dbgW.Body.String())
	require.NotNil(t, logCtx.ModelPrice)
	assert.Equal(t, "night", logCtx.PriceWindow)
	assert.Equal(t, 5e-4, logCtx.ModelPrice.InputCostPerToken)

	// A full request on the same proxy still succeeds and bills using whatever
	// window the request's start falls into (no schedule panic).
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"public/shared","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer token")
	w := httptest.NewRecorder()
	prx.ProxyRequest(w, req)
	require.Equal(t, http.StatusOK, w.Code)
	assert.Equal(t, "route-a", upstreamModel)
	require.Len(t, db.logs, 1)
}

func TestCheckModelPriceAvailable_PopulatesPriceWindow(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.priceRegistry = scheduleRegistry(t, schedulePricesJSON)

	logCtx := testLogCtx(t)
	logCtx.StartTime = time.Date(2026, 12, 18, 3, 0, 0, 0, time.UTC) // night
	logCtx.ModelID = "gpt-4o-mini"
	w := httptest.NewRecorder()
	r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)

	ok := prx.checkModelPriceAvailable(w, r, logCtx, "gpt-4o-mini", "gpt-4o-mini")
	require.True(t, ok)
	assert.Equal(t, "night", logCtx.PriceWindow)
	require.NotNil(t, logCtx.ModelPrice)
	assert.Equal(t, 5e-7, logCtx.ModelPrice.InputCostPerToken)
}

// Retry path: a retry that resolves its price through resolveRetryBillingPrice
// must use the request's frozen instant, not a fresh wall-clock lookup.
func TestResolveRetryBillingPrice_UsesFrozenInstant(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.priceRegistry = scheduleRegistry(t, schedulePricesJSON)

	logCtx := testLogCtx(t)
	logCtx.StartTime = time.Date(2026, 12, 18, 10, 0, 0, 0, time.UTC)
	_ = logCtx.priceInstant()
	assert.Equal(t, time.Date(2026, 12, 18, 10, 0, 0, 0, time.UTC), logCtx.priceAt)

	_, price, window := lookupBillingModelPriceWindowAt(prx.priceRegistry, logCtx.priceInstant(), "gpt-4o-mini", "gpt-4o-mini", "")
	require.NotNil(t, price)
	assert.Equal(t, "day", window)
	assert.Equal(t, 1e-6, price.InputCostPerToken)
}

// A Qodo-flagged Altitude finding: two independent call sites hand-copied
// the same six-field "set the resolved billing price" block, and both had
// to be fixed by hand when PriceWindow was added - exactly the kind of edit
// a future third copy is liable to miss. setBillingPrice is the shared
// setter now; this locks in that every field moves together, including the
// two internal cache fields (billingPriceResolved/billingPriceModelID/
// billingPrice) that resolveBillingPrice's short-circuit reads back.
func TestSetBillingPrice_UpdatesEveryField(t *testing.T) {
	logCtx := &RequestLogContext{}
	price := &routermodels.ModelPrice{InputCostPerToken: 1}

	logCtx.setBillingPrice("public/a", price, "night")

	assert.Equal(t, "public/a", logCtx.PriceModelID)
	assert.Same(t, price, logCtx.ModelPrice)
	assert.Equal(t, "night", logCtx.PriceWindow)
	assert.True(t, logCtx.billingPriceResolved)
	assert.Equal(t, "public/a", logCtx.billingPriceModelID)
	assert.Same(t, price, logCtx.billingPrice)

	// A later call with a different window (e.g. a worse attempt's response
	// discarded in favor of an earlier remembered one) must overwrite every
	// field, not leave a stale value from the first call on any of them.
	otherPrice := &routermodels.ModelPrice{InputCostPerToken: 2}
	logCtx.setBillingPrice("public/b", otherPrice, "")
	assert.Equal(t, "public/b", logCtx.PriceModelID)
	assert.Same(t, otherPrice, logCtx.ModelPrice)
	assert.Empty(t, logCtx.PriceWindow)
	assert.Equal(t, "public/b", logCtx.billingPriceModelID)
	assert.Same(t, otherPrice, logCtx.billingPrice)
}

// The context without a request (nil logCtx) resolves schedule windows at now.
func TestPriceInstant_NilAndZeroStartTime(t *testing.T) {
	var nilCtx *RequestLogContext
	got := nilCtx.priceInstant()
	assert.False(t, got.IsZero())

	logCtx := &RequestLogContext{}
	got = logCtx.priceInstant()
	assert.False(t, got.IsZero())
	assert.Equal(t, got, logCtx.priceInstant())
}

// ModelPriceRegistry.GetPriceAt/GetPriceAnyAt (a Qodo-flagged dead API that
// bypassed org/team/key overrides) were removed - this test now exercises
// the same "any candidate, schedule resolved" behavior through the actual
// production path, lookupBillingModelPriceWindowAt.
func TestLookupBillingModelPriceWindowAt_FindsSchedule(t *testing.T) {
	registry := scheduleRegistry(t, schedulePricesJSON)
	at := time.Date(2026, 12, 18, 22, 0, 0, 0, time.UTC)
	matched, price, window := lookupBillingModelPriceWindowAt(registry, at, "openai/gpt-4o-mini", "", "")
	assert.Equal(t, "openai/gpt-4o-mini", matched)
	require.NotNil(t, price)
	assert.Equal(t, "night", window)
	assert.Equal(t, 5e-7, price.InputCostPerToken)

	// context check: the helper's resolver path must not mutate the base row.
	base := registry.GetPrice("gpt-4o-mini")
	require.NotNil(t, base)
	assert.Equal(t, 1e-6, base.InputCostPerToken)
	_ = context.Background()
}

// deepseekScheduleJSON mirrors the real production shape (infra's
// k8s/apps/prices/default.ts, deepseek-v4-flash-0731): 8 named windows,
// Mon-Fri split six ways plus two weekend halves, full-week coverage. Not a
// toy two-window example -- this is the exact case #501 never had to prove
// end to end, because it predates effectiveOrganizationPrice's rollout.
const deepseekScheduleJSON = `{"deepseek-v4-flash-0731":{
	"input_cost_per_token":0.000000572,
	"output_cost_per_token":0.000001716,
	"rate":1.3,
	"pricing_schedule":[
		{"name":"t00-01","start_utc":"00:00","end_utc":"01:00","days":["mon","tue","wed","thu","fri"],"input_cost_per_token":0.000000286,"output_cost_per_token":0.000000858,"rate":1.3},
		{"name":"t01-04","start_utc":"01:00","end_utc":"04:00","days":["mon","tue","wed","thu","fri"],"input_cost_per_token":0.000000572,"output_cost_per_token":0.000001716,"rate":1.3},
		{"name":"t04-06","start_utc":"04:00","end_utc":"06:00","days":["mon","tue","wed","thu","fri"],"input_cost_per_token":0.000000286,"output_cost_per_token":0.000000858,"rate":1.3},
		{"name":"t06-10","start_utc":"06:00","end_utc":"10:00","days":["mon","tue","wed","thu","fri"],"input_cost_per_token":0.000000572,"output_cost_per_token":0.000001716,"rate":1.3},
		{"name":"t10-14","start_utc":"10:00","end_utc":"14:00","days":["mon","tue","wed","thu","fri"],"input_cost_per_token":0.000000286,"output_cost_per_token":0.000000858,"rate":1.3},
		{"name":"t14-24","start_utc":"14:00","end_utc":"24:00","days":["mon","tue","wed","thu","fri"],"input_cost_per_token":0.000000286,"output_cost_per_token":0.000000858,"rate":1.3},
		{"name":"w00-14","start_utc":"00:00","end_utc":"14:00","days":["sat","sun"],"input_cost_per_token":0.000000286,"output_cost_per_token":0.000000858,"rate":1.3},
		{"name":"w14-24","start_utc":"14:00","end_utc":"24:00","days":["sat","sun"],"input_cost_per_token":0.000000286,"output_cost_per_token":0.000000858,"rate":1.3}
	]
}}`

// TestDBSourcedScheduleAppliesCorrectWindow_RolloutFull is the net-new
// scenario PR #501 never covered: a DB-sourced price profile (the
// account-service-published air_price_profile this session's admin UI
// writes) carrying a real pricing_schedule, served live under rollout
// full, bills the correct window at several UTC instants -- peak and
// off-peak on a weekday, and a weekend window.
func TestDBSourcedScheduleAppliesCorrectWindow_RolloutFull(t *testing.T) {
	prices, _, err := routermodels.DecodeStrictPriceProfile([]byte(deepseekScheduleJSON), "test profile")
	require.NoError(t, err)

	priceProfileStore := routermodels.NewPriceProfileStore()
	priceProfileStore.Replace(map[string]routermodels.PriceProfileVersion{
		"deepseek-profile": {Version: "v1", SHA256: "test-sha", Prices: prices},
	})

	manager := routermodels.New(slog.New(slog.DiscardHandler), 0, nil)
	built := routermodels.BuildDBOrganizationPolicies(
		map[string]queries.AirOrgPolicy{"org-1": {PriceProfileID: "deepseek-profile"}},
		manager, priceProfileStore,
		routermodels.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true},
		slog.New(slog.DiscardHandler),
	)
	policy := built["org-1"]
	require.NotNil(t, policy, "sanity: the DB-sourced policy must have built")

	rollout := routermodels.NewRolloutStore()
	rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutFull}, routermodels.Rollout{})

	prx := &Proxy{
		logger:            slog.New(slog.DiscardHandler),
		priceProfileStore: priceProfileStore,
		rolloutStore:      rollout,
		priceRegistry:     routermodels.NewModelPriceRegistry(),
	}

	cases := []struct {
		name       string
		at         time.Time
		wantWindow string
		wantInput  float64
	}{
		{"monday peak", time.Date(2026, 12, 21, 2, 0, 0, 0, time.UTC), "t01-04", 0.000000572},
		{"monday off-peak", time.Date(2026, 12, 21, 12, 0, 0, 0, time.UTC), "t10-14", 0.000000286},
		{"saturday", time.Date(2026, 12, 26, 10, 0, 0, 0, time.UTC), "w00-14", 0.000000286},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			filePrice, _ := policy.Price("deepseek-v4-flash-0731") // the policy's own DB-derived snapshot
			effectivePrice, source := prx.effectiveOrganizationPrice(t.Context(), policy, "any-key", "deepseek-v4-flash-0731", filePrice)
			require.Equal(t, priceSourceDB, source.Source)
			require.True(t, source.Live, "rollout full must select the live DB profile")

			logCtx := testLogCtx(t)
			logCtx.StartTime = tc.at
			resolved, window := prx.requestBillingPrices(logCtx).ApplyAt(logCtx.priceInstant(), "deepseek-v4-flash-0731", effectivePrice)
			require.NotNil(t, resolved)
			assert.Equal(t, tc.wantWindow, window)
			assert.InDelta(t, tc.wantInput, resolved.InputCostPerToken, 1e-12)
		})
	}
}

// TestModelPricesEqual_Schedule guards the shadow-comparison fix:
// comparing two schedules byte-for-byte (the plain json.Marshal comparison
// every other field uses) would false-positive "disagree" on two
// numerically identical windows written differently, and would ignore the
// schedule's effect on billing entirely if it ever agreed by accident.
// modelPricesEqual must instead resolve both sides at every hour of the
// week and compare the resolved rows.
func TestModelPricesEqual_Schedule(t *testing.T) {
	// Same two windows, same billing outcome at every hour of the week --
	// written with a different literal spelling of the identical number.
	fileSide, _, err := routermodels.DecodeStrictPriceProfile([]byte(`{"m":{
		"input_cost_per_token":1e-6,
		"pricing_schedule":[
			{"name":"day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":1e-6},
			{"name":"night","start_utc":"18:00","end_utc":"06:00","input_cost_per_token":5e-7}
		]
	}}`), "file")
	require.NoError(t, err)
	dbSide, _, err := routermodels.DecodeStrictPriceProfile([]byte(`{"m":{
		"input_cost_per_token":0.000001,
		"pricing_schedule":[
			{"name":"day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":0.000001},
			{"name":"night","start_utc":"18:00","end_utc":"06:00","input_cost_per_token":0.0000005}
		]
	}}`), "db")
	require.NoError(t, err)

	assert.True(t, modelPricesEqual(fileSide["m"], dbSide["m"]),
		"numerically identical schedules written with different literal spellings must agree, not false-positive on a textual diff")

	// A real difference (the night rate actually differs) must still be caught.
	dbSideDifferent, _, err := routermodels.DecodeStrictPriceProfile([]byte(`{"m":{
		"input_cost_per_token":0.000001,
		"pricing_schedule":[
			{"name":"day","start_utc":"06:00","end_utc":"18:00","input_cost_per_token":0.000001},
			{"name":"night","start_utc":"18:00","end_utc":"06:00","input_cost_per_token":0.0000009}
		]
	}}`), "db")
	require.NoError(t, err)
	assert.False(t, modelPricesEqual(fileSide["m"], dbSideDifferent["m"]), "a real rate difference inside a window must still be reported")

	// Neither side scheduled: unchanged plain comparison, still exact.
	assert.True(t, modelPricesEqual(&routermodels.ModelPrice{InputCostPerToken: 1}, &routermodels.ModelPrice{InputCostPerToken: 1}))
	assert.False(t, modelPricesEqual(&routermodels.ModelPrice{InputCostPerToken: 1}, &routermodels.ModelPrice{InputCostPerToken: 2}))
}

// A Qodo-flagged Medium finding: resolveRetryBillingPrice's fresh-lookup
// branch (no custom pricing reused from logCtx) called LookupAt but dropped
// the window it returned, so a retried request on a scheduled model never
// recorded which window its retry was billed from.
func TestResolveRetryBillingPrice_FreshLookupPropagatesWindow(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	prx.priceRegistry = scheduleRegistry(t, schedulePricesJSON)

	logCtx := testLogCtx(t)
	logCtx.StartTime = time.Date(2026, 12, 18, 22, 0, 0, 0, time.UTC) // night

	id, price, window := prx.resolveRetryBillingPrice(logCtx, "gpt-4o-mini", "gpt-4o-mini", "")
	require.NotNil(t, price)
	assert.Equal(t, "gpt-4o-mini", id)
	assert.Equal(t, "night", window)
	assert.Equal(t, 5e-7, price.InputCostPerToken)
}

// The companion branch: a custom-priced organization's retry reuses the
// logCtx's already-resolved price and must reuse its PriceWindow too, not
// report no window for a request that was in fact billed from one.
func TestResolveRetryBillingPrice_CustomPricingReusesStoredWindow(t *testing.T) {
	policy := &routermodels.OrganizationPolicy{
		OrganizationID: "org-1", PriceProfileID: "profile-1", ProfileSHA256: "sha",
	}
	price := &routermodels.ModelPrice{InputCostPerToken: 0.001}
	logCtx := &RequestLogContext{
		OrganizationPolicy: policy,
		PriceModelID:       "public/shared",
		ModelPrice:         price,
		PriceWindow:        "day",
	}
	prx := NewTestProxyBuilder().Build()

	id, resolved, window := prx.resolveRetryBillingPrice(logCtx, "public/shared", "route-b", "route-b")
	assert.Equal(t, "public/shared", id)
	assert.Same(t, price, resolved)
	assert.Equal(t, "day", window)
}

// A Qodo-flagged Medium finding: logPriceShadowComparison's cache
// (priceShadowComparisonResults) must cache modelPricesEqual's actual
// result, not just dedupe the warning - a second call with the same
// (profile, file SHA, DB version, model) key must return the first call's
// result even when given different price arguments the second time, and a
// different key must not share that cached result.
func TestCachedModelPricesEqual_CachesResultByKey(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	policy := &routermodels.OrganizationPolicy{PriceProfileID: "profile-cache", ProfileSHA256: "sha-1"}
	filePrice := &routermodels.ModelPrice{InputCostPerToken: 1}
	dbPriceEqual := &routermodels.ModelPrice{InputCostPerToken: 1}
	dbPriceDifferent := &routermodels.ModelPrice{InputCostPerToken: 2}

	first := prx.cachedModelPricesEqual(policy, "v1", "public/a", filePrice, dbPriceEqual)
	require.True(t, first)

	// Same key, genuinely different inputs this time: the cached (true) result
	// must still come back, not a fresh (false) recomputation.
	second := prx.cachedModelPricesEqual(policy, "v1", "public/a", filePrice, dbPriceDifferent)
	assert.True(t, second, "a cache hit must return the first call's result, not recompute from the new arguments")

	// A different DB version is a different key: it must be compared fresh and
	// correctly report the real disagreement.
	third := prx.cachedModelPricesEqual(policy, "v2", "public/a", filePrice, dbPriceDifferent)
	assert.False(t, third, "a new cache key must not inherit another key's cached result")
}

// A Qodo-flagged Confirmed finding: priceShadowComparisonResults is a
// package-level, process-lifetime sync.Map with nothing anywhere evicting a
// stale (profile, SHA, version, model) key once that version is no longer
// live - every profile sync just adds more entries forever. This locks in
// the fix: once the map's approximate entry count passes
// priceShadowComparisonResultsMaxEntries, it resets wholesale (cheap: a
// reset only costs a round of cache misses, never a wrong result).
func TestCachedModelPricesEqual_ResetsOnceMaxEntriesExceeded(t *testing.T) {
	prx := NewTestProxyBuilder().Build()

	previousMax := priceShadowComparisonResultsMaxEntries
	priceShadowComparisonResultsMaxEntries = 2
	t.Cleanup(func() {
		priceShadowComparisonResultsMaxEntries = previousMax
		priceShadowComparisonResults.Range(func(k, _ any) bool {
			priceShadowComparisonResults.Delete(k)
			return true
		})
		priceShadowComparisonResultsCount.Store(0)
	})

	policy := &routermodels.OrganizationPolicy{PriceProfileID: "profile-evict", ProfileSHA256: "sha-evict"}
	equal := &routermodels.ModelPrice{InputCostPerToken: 1}

	// Fill past the (lowered) cap with distinct keys.
	prx.cachedModelPricesEqual(policy, "v1", "model-a", equal, equal)
	prx.cachedModelPricesEqual(policy, "v1", "model-b", equal, equal)
	prx.cachedModelPricesEqual(policy, "v1", "model-c", equal, equal)

	// The very first key must have been evicted by the reset - prove it by
	// swapping in a genuinely different result under the same key and
	// confirming the cache reports the NEW value instead of a stale hit.
	different := &routermodels.ModelPrice{InputCostPerToken: 2}
	got := prx.cachedModelPricesEqual(policy, "v1", "model-a", equal, different)
	assert.False(t, got, "a reset cache must recompute instead of returning the pre-reset cached value")
}

// resolveOrganizationPriceAt is the shared price-computation core
// admitOrganizationModel (chat/image) and videoPrice (video jobs) both call
// once their own authorization checks pass. Unifying the two surfaces was
// itself a Qodo-flagged Altitude finding on PR #546 - videoPrice had
// independently duplicated admitOrganizationModel's policy-present/
// policy-absent dispatch shape, which is exactly why billing_price_window
// needed a separate follow-up fix at each surface rather than one. This
// directly exercises both branches of the now-shared function.
func TestResolveOrganizationPriceAt(t *testing.T) {
	t.Run("nil policy looks up the file-sourced registry", func(t *testing.T) {
		prx := NewTestProxyBuilder().Build()
		prx.priceRegistry = scheduleRegistry(t, schedulePricesJSON)
		logCtx := testLogCtx(t)
		logCtx.StartTime = time.Date(2026, 12, 18, 22, 0, 0, 0, time.UTC) // night

		_, resolved, window, source := prx.resolveOrganizationPriceAt(t.Context(), logCtx, nil, "", "ignored-without-a-policy", "", nil, []string{"gpt-4o-mini"})
		require.NotNil(t, resolved)
		assert.Equal(t, "night", window)
		assert.Equal(t, 5e-7, resolved.InputCostPerToken)
		assert.Equal(t, priceSourceInfo{Source: priceSourceFile}, source, "a nil policy must report the plain file source, with no DB version/digest")
	})

	t.Run("non-nil policy resolves through effectiveOrganizationPrice and ApplyAt", func(t *testing.T) {
		prices, _, err := routermodels.DecodeStrictPriceProfile([]byte(deepseekScheduleJSON), "test profile")
		require.NoError(t, err)

		priceProfileStore := routermodels.NewPriceProfileStore()
		priceProfileStore.Replace(map[string]routermodels.PriceProfileVersion{
			"deepseek-profile": {Version: "v1", SHA256: "test-sha", Prices: prices},
		})
		rollout := routermodels.NewRolloutStore()
		rollout.Replace(routermodels.Rollout{Mode: routermodels.RolloutFull}, routermodels.Rollout{})

		prx := &Proxy{
			logger:            slog.New(slog.DiscardHandler),
			priceProfileStore: priceProfileStore,
			rolloutStore:      rollout,
			priceRegistry:     routermodels.NewModelPriceRegistry(),
		}
		policy := &routermodels.OrganizationPolicy{OrganizationID: "org-1", PriceProfileID: "deepseek-profile"}
		basePrice := &routermodels.ModelPrice{InputCostPerToken: 1} // the file-side baseline; irrelevant once rollout full selects the DB profile live

		logCtx := testLogCtx(t)
		logCtx.StartTime = time.Date(2026, 12, 21, 2, 0, 0, 0, time.UTC) // Monday peak

		_, resolved, window, source := prx.resolveOrganizationPriceAt(t.Context(), logCtx, policy, "any-key", "deepseek-v4-flash-0731", "deepseek-v4-flash-0731", basePrice, []string{"deepseek-v4-flash-0731"})
		require.NotNil(t, resolved)
		assert.Equal(t, "t01-04", window)
		assert.InDelta(t, 0.000000572, resolved.InputCostPerToken, 1e-12)
		assert.Equal(t, priceSourceDB, source.Source)
		assert.True(t, source.Live, "rollout full must select the live DB profile, not the file-side basePrice passed in")
	})
}
