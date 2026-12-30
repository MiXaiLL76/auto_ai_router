package proxy

import (
	"bytes"
	"context"
	"mime/multipart"
	"net/http/httptest"
	"os"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/valkey-io/valkey-go"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/budget"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// reservationProxy is a tiktoken-on proxy with a real Redis reservation, plus a
// reader for the counter a reserved entity maps to.
type reservationProxy struct {
	*Proxy
	client valkey.Client
	prefix string
}

func newReservationProxy(t *testing.T) *reservationProxy {
	t.Helper()
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	t.Cleanup(client.Close)

	prx := NewTestProxyBuilder().WithTiktokenEnabled(true).Build()
	prx.budgetReservationEnabled = true
	prefix := "test-zai-reserve-" + t.TempDir() + ":"
	prx.budgetReserver = budget.New(client, prefix, time.Minute)
	setTestModelPrice(prx, "model-a", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
	return &reservationProxy{Proxy: prx, client: client, prefix: prefix}
}

func (r *reservationProxy) read(t *testing.T, entity string) float64 {
	t.Helper()
	value, err := r.client.Do(context.Background(), r.client.B().Get().Key(r.prefix+entity).Build()).AsFloat64()
	require.NoError(t, err)
	return value
}

// A body that is not JSON still reserves the default completion estimate: a
// multipart image edit has no prompt count to read, but its cost is not
// unknown, so a budget too small for it is refused as before.
func TestMultipartRequestStillReservesTheCompletionEstimate(t *testing.T) {
	prx := newReservationProxy(t)

	var buf bytes.Buffer
	writer := multipart.NewWriter(&buf)
	require.NoError(t, writer.WriteField("model", "model-a"))
	require.NoError(t, writer.WriteField("prompt", "blue"))
	image, err := writer.CreateFormFile("image", "image.png")
	require.NoError(t, err)
	_, err = image.Write([]byte("image"))
	require.NoError(t, err)
	require.NoError(t, writer.Close())

	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &dbmodels.TokenInfo{Token: "image", MaxBudget: pointerTo(1.0)}
	logCtx.Credential = &config.CredentialConfig{Name: "route", Type: config.ProviderTypeOpenAI}

	w := httptest.NewRecorder()
	request := httptest.NewRequest("POST", "/v1/images/edits", &buf)
	request.Header.Set("Content-Type", writer.FormDataContentType())

	allowed := prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", reqbody.Parse(buf.Bytes()))
	assert.False(t, allowed, "a multipart body must still be priced and can exceed the budget")
	assert.Equal(t, 402, w.Code)
}

// The retry adjustment keeps the reserved amount equal to the current route's
// estimate: a dearer route reserves the difference, a cheaper one releases it,
// and the same estimate reserves nothing twice.
func TestAdjustReservationForRetryTracksTheEstimate(t *testing.T) {
	prx := newReservationProxy(t)

	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &dbmodels.TokenInfo{Token: "resize", MaxBudget: pointerTo(1000.0)}
	logCtx.Credential = &config.CredentialConfig{Name: "route", Type: config.ProviderTypeOpenAI}

	w := httptest.NewRecorder()
	request := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	small := []byte(`{"messages":[],"max_tokens":10}`)
	large := []byte(`{"messages":[],"max_tokens":70}`)
	require.True(t, prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", reqbody.Parse(small)))

	smallCost, known := prx.estimateRequestCost(logCtx, "model-a", "model-a", "model-a", reqbody.Parse(small))
	require.True(t, known)
	largeCost, known := prx.estimateRequestCost(logCtx, "model-a", "model-a", "model-a", reqbody.Parse(large))
	require.True(t, known)
	require.Greater(t, largeCost, smallCost)

	const entity = "token:resize"
	assert.InDelta(t, smallCost, prx.read(t, entity), 1e-9)

	// A dearer route: the difference is reserved.
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", reqbody.Parse(large)))
	assert.InDelta(t, largeCost, prx.read(t, entity), 1e-9)

	// The same estimate again reserves nothing twice.
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", reqbody.Parse(large)))
	assert.InDelta(t, largeCost, prx.read(t, entity), 1e-9)

	// A cheaper route: the reservation stays until the request ends.
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", reqbody.Parse(small)))
	assert.InDelta(t, largeCost, prx.read(t, entity), 1e-9)

	// The final reconciliation still lands on the true cost.
	prx.reconcileBudgetAndRateLimits(logCtx, 7)
	assert.InDelta(t, 7.0, prx.read(t, entity), 1e-9)
}

// A cheaper route only moves the tracked amount: the release itself is the final
// reconciliation's, so there is no second operation whose failure has to be
// compensated. The counter keeps the larger figure until the request ends.
func TestAdjustReservationForRetryDefersTheRelease(t *testing.T) {
	prx := newReservationProxy(t)

	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &dbmodels.TokenInfo{Token: "defer", MaxBudget: pointerTo(1000.0)}
	logCtx.Credential = &config.CredentialConfig{Name: "route", Type: config.ProviderTypeOpenAI}

	w := httptest.NewRecorder()
	request := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	large := []byte(`{"messages":[],"max_tokens":70}`)
	small := []byte(`{"messages":[],"max_tokens":10}`)
	require.True(t, prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", reqbody.Parse(large)))

	const entity = "token:defer"
	largeCost := prx.read(t, entity)
	smallCost, known := prx.estimateRequestCost(logCtx, "model-a", "model-a", "model-a", reqbody.Parse(small))
	require.True(t, known)
	require.Greater(t, largeCost, smallCost)

	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", reqbody.Parse(small)))

	require.Len(t, logCtx.reservedEntities, 1)
	assert.InDelta(t, largeCost, logCtx.reservedEntities[0].amount, 1e-9,
		"a cheaper route keeps the reservation until the request ends")
	assert.InDelta(t, largeCost, prx.read(t, entity), 1e-9)

	prx.reconcileBudgetAndRateLimits(logCtx, 7)
	assert.InDelta(t, 7.0, prx.read(t, entity), 1e-9)

	// The freed budget is really available to the next request.
	allowed, err := prx.budgetReserver.TryReserve(request.Context(), entity, 7, 40, 100)
	require.NoError(t, err)
	assert.True(t, allowed)
}

// A refusal on the dearer route must release exactly what the counter holds, not
// the (already reduced) tracked amount -- otherwise the difference stays
// reserved for a request that never ran.
func TestAdjustReservationRefusalReleasesTheTrackedAmount(t *testing.T) {
	prx := newReservationProxy(t)

	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &dbmodels.TokenInfo{Token: "refuse", MaxBudget: pointerTo(100.0)}
	logCtx.Credential = &config.CredentialConfig{Name: "route", Type: config.ProviderTypeOpenAI}

	w := httptest.NewRecorder()
	request := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	large := []byte(`{"messages":[],"max_tokens":70}`)
	small := []byte(`{"messages":[],"max_tokens":10}`)
	require.True(t, prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", reqbody.Parse(small)))
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", reqbody.Parse(large)))

	// Far more than the budget can cover: the request must be refused, and the
	// reservation released back to nothing.
	huge := []byte(`{"messages":[],"max_tokens":100000}`)
	require.False(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", reqbody.Parse(huge)))
	assert.Equal(t, 402, w.Code)
	assert.Empty(t, logCtx.reservedEntities)

	assert.InDelta(t, 0.0, prx.read(t, "token:refuse"), 1e-9, "nothing must stay reserved")
}

// A review of PR #553 found that the retry-time budget check priced the
// CANDIDATE by the PREVIOUS route's tariff. budgetCoversRetry called
// resolveBillingPrice, which returns the price cached on logCtx for the first
// route (billingPriceResolved), while the candidate's own price is only
// written into logCtx once the candidate is actually used - so a dearer
// candidate passed a budget check it should have failed and was sent (200
// instead of the expected 402).
//
// This locks the candidate-price path directly: the same request body, a
// cheap first route and a 5x dearer candidate, with a budget that covers the
// cheap route's estimate but not the candidate's - budgetCoversRetry must
// refuse.
func TestBudgetCoversRetryPricesTheCandidateNotThePreviousRoute(t *testing.T) {
	prx := newReservationProxy(t)

	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &dbmodels.TokenInfo{Token: "cand-price", MaxBudget: pointerTo(1000.0)}
	first := &config.CredentialConfig{Name: "first", Type: config.ProviderTypeOpenAI}
	logCtx.Credential = first
	logCtx.ModelID = "model-a"
	logCtx.RealModelID = "model-a"

	w := httptest.NewRecorder()
	request := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"messages":[],"max_tokens":10}`)
	// Reserve as the cheap first route: the price resolved and cached on logCtx
	// is the cheap one (1 USD per token).
	require.True(t, prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", reqbody.Parse(body)))
	reserved := prx.read(t, "token:cand-price")
	require.Greater(t, reserved, 0.0, "sanity: the cheap route reserved something")

	// The candidate is 5x dearer. Its own price is NOT installed on logCtx yet
	// (useRetryCredential has not run): exactly the state budgetCoversRetry
	// sees. Set the cap just above what the cheap route already holds, so the
	// cheap estimate still fits but the dearer candidate's does not: the check
	// must refuse.
	logCtx.TokenInfo.MaxBudget = pointerTo(reserved + 0.01)
	candidatePrice := &routermodels.ModelPrice{InputCostPerToken: 5, OutputCostPerToken: 5}
	budgetOK, _ := prx.budgetCoversRetry(request, logCtx, first, "model-a", "model-a", reqbody.Parse(body), candidatePrice)
	assert.False(t, budgetOK, "a dearer candidate must be priced by its own tariff, not the previous route's")
}
