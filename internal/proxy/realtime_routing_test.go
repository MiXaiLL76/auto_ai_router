package proxy

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/require"
)

type realtimeBudgetCap struct{ *fakeReservation }

func (a realtimeBudgetCap) TryReserve(ctx context.Context, key string, spend, cost, limit float64) (bool, error) {
	if cost+spend > limit {
		return false, nil
	}
	return a.fakeReservation.TryReserve(ctx, key, spend, cost, limit)
}

func TestRealtimeCredentialFallback(t *testing.T) {
	// The first deployment reserves $3 per minute and the second $0.30.
	// Force the first selection via the resumption preference.
	for _, tc := range []struct {
		name      string
		budget    float64
		busy      int
		retries   int
		wantDials int32
		wantError int
	}{
		{name: "reprice after failed handshake", budget: 5, retries: 1, wantDials: 1},
		{name: "skip unaffordable deployment", budget: 1},
		{name: "skip busy credential", budget: 5, busy: 1},
		{name: "both unaffordable", budget: 0.1, wantError: http.StatusPaymentRequired},
		{name: "both busy", budget: 5, busy: 2, wantError: http.StatusTooManyRequests},
		{name: "provider retries disabled", budget: 5, wantDials: 1, wantError: http.StatusBadGateway},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var dials atomic.Int32
			bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				dials.Add(1)
				w.WriteHeader(http.StatusBadGateway)
			}))
			defer bad.Close()
			h := newRealtimeHarness()
			url := h.start(t)
			first := config.CredentialConfig{
				Name: "first", Type: config.ProviderTypeOpenAI, APIKey: "test", BaseURL: bad.URL, RealtimeBaseURL: bad.URL,
				RPM: 1000, TPM: 100000, RealtimeSessionLimit: 1,
			}
			second := first
			second.Name, second.BaseURL, second.RealtimeBaseURL = "second", url, url
			creds := []config.CredentialConfig{first, second}
			m := models.New(testhelpers.NewTestLogger(), 1000, []config.ModelRPMConfig{
				{Name: realtimeTestModel, Model: "route-expensive", Credential: first.Name, RPM: 1000, TPM: 100000, Realtime: config.RealtimeProtocolGemini},
				{Name: realtimeTestModel, Model: "route-cheap", Credential: second.Name, RPM: 1000, TPM: 100000, Realtime: config.RealtimeProtocolGemini},
			})
			f := newRealtimePoolFixture(t, m, creds)
			p := f.proxy
			p.maxProviderRetries = tc.retries
			p.sessionStore = NewSessionStore(time.Minute)
			p.sessionStore.Set("test", realtimeTestModel, first.Name)
			p.priceRegistry = models.NewModelPriceRegistry()
			p.priceRegistry.Update(map[string]*models.ModelPrice{
				"route-expensive": {OutputCostPerToken: 0.002},
				"route-cheap":     {OutputCostPerToken: 0.0002},
			})
			for _, cred := range creds[:tc.busy] {
				require.True(t, p.realtimeSessions.acquireCredential(cred.Name, 1))
				defer p.realtimeSessions.releaseCredential(cred.Name)
			}
			res := realtimeBudgetCap{newFakeReservation(-1)}
			f.db.tokens[realtimeTestClient].MaxBudget = &tc.budget
			p.budgetReservationEnabled = true
			p.budgetReserver = res

			c, r, err := f.dial(t, "?model="+realtimeTestModel+"&handle=test")
			if c != nil {
				defer func() { _ = c.Close() }()
			}
			require.Equal(t, tc.wantDials, dials.Load())
			if tc.busy == 0 {
				require.True(t, p.realtimeSessions.acquireCredential(first.Name, 1), "first slot leaked")
				p.realtimeSessions.releaseCredential(first.Name)
			}
			if tc.wantError != 0 {
				require.Error(t, err)
				require.NotNil(t, r)
				defer func() { _ = r.Body.Close() }()
				require.Equal(t, tc.wantError, r.StatusCode)
				require.Empty(t, h.upConn)
				require.Zero(t, p.realtimeSessions.count())
				for _, amount := range res.outstanding() {
					require.InDelta(t, 0, amount, 1e-9)
				}
				return
			}
			require.NoError(t, err)
			s := f.waitSession(t)
			require.Equal(t, second.Name, s.credential.Name)
			require.Equal(t, "route-cheap", s.realModel)
			require.Equal(t, "route-cheap", s.log.PriceModelID)
			require.Len(t, res.outstanding(), 1)
			for _, amount := range res.outstanding() {
				require.InDelta(t, 0.30, amount, 1e-9)
			}
			u := h.upstreamConn(t)
			require.NoError(t, u.WriteMessage(websocket.TextMessage, []byte(`{"usageMetadata":{"responseTokenCount":30}}`)))
			rows := f.db.waitEntries(t, 1)
			require.Len(t, rows, 1)
			require.InDelta(t, 0.006, rows[0].Spend, 1e-9)
		})
	}
}
