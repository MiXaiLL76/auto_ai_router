package proxy

import (
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/require"
)

func setRealtimeTestTariff(t *testing.T, f *realtimeFixture, model string) {
	t.Helper()
	reg, err := models.LoadOrganizationPolicies([]config.OrganizationPolicyConfig{{
		AllowlistSet:    true,
		ModelAllowlist:  []string{model},
		OrganizationID:  "org-1",
		PriceProfileID:  "profile-1",
		ModelPricesLink: writeProxyPolicyPrices(t, `{"`+model+`":{"input_cost_per_token":0.001,"output_cost_per_token":0.002}}`),
	}}, f.proxy.modelManager, models.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true})
	require.NoError(t, err)
	f.proxy.SetOrganizationPolicies(reg)
	info := f.db.tokens[realtimeTestClient]
	info.DirectOrganizationID = "org-1"
	info.OrganizationID = "org-1"
}

func TestRealtimeOrganizationAllowlistRejectsModel(t *testing.T) {
	h := newRealtimeHarness()
	f := newRealtimeFixture(t, config.RealtimeProtocolGemini, h.start(t), 0)
	setRealtimeTestTariff(t, f, realtimeTestPlainModel)
	c, r, err := f.dial(t, "?model="+realtimeTestModel)
	if c != nil {
		defer func() { _ = c.Close() }()
	}
	require.Error(t, err)
	require.NotNil(t, r)
	require.Equal(t, 404, r.StatusCode)
}

func TestRealtimeBinaryUsageUsesOrganizationTariff(t *testing.T) {
	h := newRealtimeHarness()
	f := newRealtimeFixture(t, config.RealtimeProtocolGemini, h.start(t), 0)
	setRealtimeTestTariff(t, f, realtimeTestModel)
	c, _, err := f.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	defer func() { _ = c.Close() }()
	u := h.upstreamConn(t)
	require.NoError(t, u.WriteMessage(websocket.BinaryMessage, []byte(`{"usageMetadata":{"responseTokenCount":30}}`)))
	require.NoError(t, c.SetReadDeadline(time.Now().Add(time.Second)))
	kind, _, err := c.ReadMessage()
	require.NoError(t, err)
	require.Equal(t, websocket.BinaryMessage, kind)
	entries := f.db.waitEntries(t, 1)
	require.Len(t, entries, 1)
	require.Equal(t, 30, entries[0].TotalTokens)
	require.InDelta(t, 0.06, entries[0].Spend, 1e-10)
	require.Contains(t, string(entries[0].Metadata), "profile-1")
}

func TestRealtimeUsageBetweenSettlementAndRenewal(t *testing.T) {
	for _, tc := range []struct {
		name     string
		refuseAt int
		allowed  bool
	}{{"renewed", -1, true}, {"refused", 1, false}} {
		t.Run(tc.name, func(t *testing.T) {
			h := newRealtimeHarness()
			res := newFakeReservation(tc.refuseAt)
			f := newRealtimeFixture(t, config.RealtimeProtocolGemini, h.start(t), 0, func(p *Proxy) {
				p.budgetReserver = res
				p.budgetReservationEnabled = true
			})
			b := 10.0
			f.db.tokens[realtimeTestClient].MaxBudget = &b
			c, _, err := f.dial(t, "?model="+realtimeTestModel)
			require.NoError(t, err)
			defer func() { _ = c.Close() }()
			s := f.waitSession(t)
			s.settleRealtimeInterval(t.Context())
			s.handleGeminiFrame([]byte(`{"usageMetadata":{"responseTokenCount":30}}`))
			require.Equal(t, tc.allowed, s.reserveNextInterval(t.Context()))
			s.settleRealtimeInterval(t.Context())
			require.Positive(t, s.totalActual)
			require.NotEmpty(t, res.outstanding())
			for _, actual := range res.outstanding() {
				require.InDelta(t, s.totalActual, actual, 1e-10)
			}
		})
	}
}

func TestRealtimeSecondBinarySetupIsRefused(t *testing.T) {
	h := newRealtimeHarness()
	f := newRealtimeFixture(t, config.RealtimeProtocolGemini, h.start(t), 0)
	c, _, err := f.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	defer func() { _ = c.Close() }()
	u := h.upstreamConn(t)
	require.NoError(t, u.SetReadDeadline(time.Now().Add(2*time.Second)))
	require.NoError(t, c.WriteMessage(websocket.TextMessage, []byte(`{"setup":{}}`)))
	_, _, err = u.ReadMessage()
	require.NoError(t, err)
	require.NoError(t, c.WriteMessage(websocket.BinaryMessage, []byte(`{"setup":{"model":"models/other"}}`)))
	_, data, err := u.ReadMessage()
	require.Error(t, err, "unexpected second setup on provider socket: %s", data)
	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	readUntil(t, c, "invalid_request")
}
