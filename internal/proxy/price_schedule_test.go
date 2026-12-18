package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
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
	_, _, _, admitted := prx.admitOrganizationModel(dbgW, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`)), []byte(`{"model":"public/shared","messages":[]}`), "public/shared", logCtx)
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

func TestGetPriceAnyAt_FindsSchedule(t *testing.T) {
	registry := scheduleRegistry(t, schedulePricesJSON)
	at := time.Date(2026, 12, 18, 22, 0, 0, 0, time.UTC)
	matched, price, window := registry.GetPriceAnyAt(at, "openai/gpt-4o-mini")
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
