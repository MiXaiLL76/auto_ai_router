package proxy

import (
	"bytes"
	"context"
	"mime/multipart"
	"net/http/httptest"
	"os"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/budget"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/valkey-io/valkey-go"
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

	allowed := prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", buf.Bytes())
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
	require.True(t, prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", small))

	smallCost, known := prx.estimateRequestCost(logCtx, "model-a", "model-a", "model-a", small)
	require.True(t, known)
	largeCost, known := prx.estimateRequestCost(logCtx, "model-a", "model-a", "model-a", large)
	require.True(t, known)
	require.Greater(t, largeCost, smallCost)

	const entity = "token:resize"
	assert.InDelta(t, smallCost, prx.read(t, entity), 1e-9)

	// A dearer route: the difference is reserved.
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", large))
	assert.InDelta(t, largeCost, prx.read(t, entity), 1e-9)

	// The same estimate again reserves nothing twice.
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", large))
	assert.InDelta(t, largeCost, prx.read(t, entity), 1e-9)

	// A cheaper route: the extra amount is released, not held until the end.
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", small))
	assert.InDelta(t, smallCost, prx.read(t, entity), 1e-9)

	// The final reconciliation still lands on the true cost.
	prx.reconcileBudgetAndRateLimits(logCtx, 7)
	assert.InDelta(t, 7.0, prx.read(t, entity), 1e-9)
}

// A release whose reply is lost after Redis ran it is retried with the same
// operation ID, so it lands once: the counter and the tracked amount both end at
// the cheaper estimate, and the request can still use the freed budget.
func TestAdjustReservationForRetryAppliesALostReplyOnce(t *testing.T) {
	prx := newReservationProxy(t)

	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &dbmodels.TokenInfo{Token: "lost", MaxBudget: pointerTo(100.0)}
	logCtx.Credential = &config.CredentialConfig{Name: "route", Type: config.ProviderTypeOpenAI}

	w := httptest.NewRecorder()
	request := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	large := []byte(`{"messages":[],"max_tokens":70}`)
	small := []byte(`{"messages":[],"max_tokens":10}`)
	require.True(t, prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", large))

	const entity = "token:lost"
	initial := prx.read(t, entity)
	smallCost, known := prx.estimateRequestCost(logCtx, "model-a", "model-a", "model-a", small)
	require.True(t, known)

	// Redis has already applied the same release; the reply is what got lost.
	require.NoError(t, prx.budgetReserver.ReconcileOnce(
		request.Context(), entity, smallCost-initial, releaseOpID(logCtx, entity, smallCost-initial)))

	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", small))

	assert.InDelta(t, smallCost, prx.read(t, entity), 1e-9, "the retried release must not subtract twice")
	require.Len(t, logCtx.reservedEntities, 1)
	assert.InDelta(t, smallCost, logCtx.reservedEntities[0].amount, 1e-9)

	prx.reconcileBudgetAndRateLimits(logCtx, 7)
	assert.InDelta(t, 7.0, prx.read(t, entity), 1e-9)

	// The freed budget is really available to the next request.
	allowed, err := prx.budgetReserver.TryReserve(request.Context(), entity, 7, 40, 100)
	require.NoError(t, err)
	assert.True(t, allowed, "the counter must not stay above the request's cost")
}

// A release the client reports as never sent is not applied: the counter still
// holds the full reservation, so the tracked amount must keep it too -- the
// final reconciliation then has nothing extra to release.
func TestAdjustReservationForRetryKeepsTheAmountWhenNotSent(t *testing.T) {
	prx := newReservationProxy(t)

	logCtx := testLogCtx(t)
	logCtx.TokenInfo = &dbmodels.TokenInfo{Token: "unsent", MaxBudget: pointerTo(1000.0)}
	logCtx.Credential = &config.CredentialConfig{Name: "route", Type: config.ProviderTypeOpenAI}

	w := httptest.NewRecorder()
	request := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	large := []byte(`{"messages":[],"max_tokens":70}`)
	small := []byte(`{"messages":[],"max_tokens":10}`)
	require.True(t, prx.enforceBudgetAndRateLimits(w, request, logCtx, "model-a", "model-a", large))
	require.Len(t, logCtx.reservedEntities, 1)
	tracked := logCtx.reservedEntities[0].amount
	require.InDelta(t, tracked, prx.read(t, "token:unsent"), 1e-9)

	// A closed client refuses every command with ErrClosing: the command never
	// reached Redis, so nothing was applied.
	closed, err := ratelimit.NewValkeyClient(config.RedisConfig{
		InitAddresses: []string{os.Getenv("VALKEY_ADDR")}, ForceSingleClient: true,
	})
	require.NoError(t, err)
	closed.Close()
	live := prx.budgetReserver
	prx.budgetReserver = budget.New(closed, prx.prefix, time.Minute)
	require.True(t, prx.adjustReservationForRetry(w, request, logCtx, logCtx.Credential, "model-a", "model-a", small))
	prx.budgetReserver = live

	require.Len(t, logCtx.reservedEntities, 1)
	assert.InDelta(t, tracked, logCtx.reservedEntities[0].amount, 1e-9,
		"an unapplied release must keep the larger amount")
	require.Len(t, logCtx.pendingReleases, 1, "an unconfirmed release waits for the final reconciliation")

	// The counter still holds the full reservation; the final reconciliation
	// releases the difference exactly once.
	prx.reconcileBudgetAndRateLimits(logCtx, 7)
	assert.InDelta(t, 7.0, prx.read(t, "token:unsent"), 1e-9)
}
