package webui

import (
	"net/url"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

var testNow = time.Date(2026, 12, 31, 12, 0, 0, 0, time.UTC)

func modelNames(cards []ModelCard) []string {
	names := make([]string, len(cards))
	for i, c := range cards {
		names[i] = c.Model
	}
	return names
}

func findModel(t *testing.T, view HealthView, model string) ModelCard {
	t.Helper()
	for _, c := range view.Models {
		if c.Model == model {
			return c
		}
	}
	require.Failf(t, "model card not found", "%s in %v", model, modelNames(view.Models))
	return ModelCard{}
}

func TestParseHealthQuery(t *testing.T) {
	assert.Equal(t, HealthQuery{Sort: sortCompact}, parseHealthQuery(url.Values{}))
	assert.Equal(t, HealthQuery{Q: "gpt", Sort: sortByTraffic},
		parseHealthQuery(url.Values{"q": {" gpt "}, "sort": {"traffic"}}))
	assert.Equal(t, sortCompact, parseHealthQuery(url.Values{"sort": {"sideways"}}).Sort)

	assert.Empty(t, HealthQuery{Sort: sortCompact}.URLQuery().Encode(), "defaults stay out of the address")
	assert.Equal(t, "sort=name", parseHealthQuery(url.Values{"sort": {"name"}}).URLQuery().Encode())
	assert.Equal(t, "q=gpt&sort=traffic", HealthQuery{Q: "gpt", Sort: sortByTraffic}.URLQuery().Encode())
}

func TestHealthViewTotals(t *testing.T) {
	view := BuildHealthView(sampleHealth(), HealthQuery{Sort: sortByName}, testNow)

	assert.Equal(t, "degraded", view.Status)
	assert.Equal(t, classWarn, view.StatusClass)
	assert.Equal(t, 2, view.Total)
	assert.Equal(t, 50, view.AvailablePct)
	assert.Equal(t, 1, view.AdminBanned)
	assert.Equal(t, 2, view.ModelTotal)

	require.Len(t, view.Credentials, 2)
	assert.Equal(t, "anthropic-1", view.Credentials[0].Name, "credentials are listed by name")
	assert.True(t, view.Credentials[0].Ban.Admin)
	assert.Equal(t, "maintenance", view.Credentials[0].Ban.Reason)
	assert.Equal(t, 30, view.Credentials[1].RPM.Percent)
}

func TestHealthViewUnknownStatusIsBad(t *testing.T) {
	view := BuildHealthView(&httputil.ProxyHealthResponse{Status: "unhealthy"}, HealthQuery{}, testNow)
	assert.Equal(t, classBad, view.StatusClass)

	assert.Equal(t, classQuiet, BuildHealthView(nil, HealthQuery{}, testNow).StatusClass)
}

// Primary tiers come in ascending order, fallback credentials form one group
// after them, and the first tier that can take traffic is the one serving.
func TestModelCardGroupsByPriorityTier(t *testing.T) {
	health := &httputil.ProxyHealthResponse{
		Credentials: map[string]httputil.CredentialHealthStats{
			"cheap":   {Type: "openai"},
			"cheap-b": {Type: "openai"},
			"pricey":  {Type: "openai"},
			"spare":   {Type: "openai", IsFallback: true},
			"spare-2": {Type: "openai", IsFallback: true},
		},
		Models: map[string]httputil.ModelHealthStats{
			// The cheap tier is out: one credential banned, one at its limit.
			"1": {Credential: "cheap", Model: "gpt", IsBanned: true, ErrorCodeCounts: map[int]int{429: 2}},
			"2": {Credential: "cheap-b", Model: "gpt", CurrentRPM: 10, LimitRPM: 10},
			"3": {Credential: "pricey", Model: "gpt", Priority: 5},
			"4": {Credential: "spare", Model: "gpt", Priority: 1},
			"5": {Credential: "spare-2", Model: "gpt", Priority: 7},
		},
	}

	card := findModel(t, BuildHealthView(health, HealthQuery{}, testNow), "gpt")

	require.Len(t, card.Groups, 3)
	assert.Equal(t, "priority 0 (default)", card.Groups[0].Label())
	assert.Equal(t, "exhausted", card.Groups[0].State)
	assert.Equal(t, "priority 5", card.Groups[1].Label())
	assert.True(t, card.Groups[1].IsServing)
	assert.Equal(t, "serving now", card.Groups[1].State)
	assert.True(t, card.Groups[2].IsFallback)
	assert.Equal(t, "standby", card.Groups[2].State)
	assert.Len(t, card.Groups[2].Rows, 2, "every fallback credential is in the one fallback group, whatever its priority")

	rows := card.Groups[0].Rows
	require.Len(t, rows, 2)
	assert.Equal(t, Badge{Class: classBad, Text: "banned · 2×429"}, rows[0].Status)
	assert.Equal(t, Badge{Class: classWarn, Text: "limit"}, rows[1].Status)
	assert.Equal(t, 10, card.RPM)
}

// A proxy credential whose upstream spans several tiers is drawn as one row
// per tier, each in its own group.
func TestModelCardExpandsProxyTiers(t *testing.T) {
	health := &httputil.ProxyHealthResponse{
		Credentials: map[string]httputil.CredentialHealthStats{
			"router2": {Type: "proxy", IsProxyLike: true, BaseURL: "https://ger01.example:8443/v1"},
		},
		Models: map[string]httputil.ModelHealthStats{
			"1": {
				Credential: "router2", RealCredential: "leaf", Model: "gpt", Weight: 9,
				PriorityTiers: []httputil.ModelPriorityTier{
					{Priority: 0, Weight: 2, CurrentRPM: 5, LimitRPM: 10, Banned: true},
					{Priority: 3, Weight: 4, CurrentRPM: 1, LimitRPM: 50},
				},
			},
		},
	}

	card := findModel(t, BuildHealthView(health, HealthQuery{}, testNow), "gpt")

	require.Len(t, card.Groups, 2)
	first, second := card.Groups[0].Rows[0], card.Groups[1].Rows[0]
	assert.Equal(t, "leaf", first.Credential, "the row names the credential doing the work")
	assert.Equal(t, "ger01.example:8443", first.Router)
	assert.Equal(t, 2, first.Weight)
	assert.Equal(t, classBad, first.Status.Class)
	assert.Equal(t, 4, second.Weight)
	assert.Equal(t, 2, second.RPM.Percent)
	assert.True(t, card.Groups[1].IsServing)
}

func TestModelRowAdminBanTooltip(t *testing.T) {
	until := testNow.Add(90 * time.Minute)
	health := &httputil.ProxyHealthResponse{
		Credentials: map[string]httputil.CredentialHealthStats{"c": {Type: "openai"}},
		Models: map[string]httputil.ModelHealthStats{
			"1": {Credential: "c", Model: "gpt", IsBanned: true, BanOrigin: "admin", ProviderError: "quota review", BanUntil: &until},
		},
	}

	row := findModel(t, BuildHealthView(health, HealthQuery{}, testNow), "gpt").Groups[0].Rows[0]

	assert.Equal(t, "banned · admin", row.Status.Text)
	assert.Equal(t, "quota review · until Dec 31 13:30 UTC · 1h 30m left", row.Status.Title)
	assert.Equal(t, "local", row.Router)
}

func TestModelFilterAndSort(t *testing.T) {
	health := &httputil.ProxyHealthResponse{
		Credentials: map[string]httputil.CredentialHealthStats{"c": {Type: "openai"}},
		Models: map[string]httputil.ModelHealthStats{
			"1": {Credential: "c", Model: "gpt-4o", CurrentRPM: 5},
			"2": {Credential: "c", Model: "Claude-Sonnet", CurrentRPM: 50},
			"3": {Credential: "c", Model: "gpt-4o-mini", CurrentRPM: 20},
			"4": {Credential: "other", Model: "gpt-4o", Priority: 1},
		},
	}

	compact := BuildHealthView(health, parseHealthQuery(url.Values{}), testNow)
	assert.Equal(t, []string{"gpt-4o", "Claude-Sonnet", "gpt-4o-mini"}, modelNames(compact.Models))

	byName := BuildHealthView(health, HealthQuery{Sort: sortByName}, testNow)
	assert.Equal(t, []string{"Claude-Sonnet", "gpt-4o", "gpt-4o-mini"}, modelNames(byName.Models))

	byTraffic := BuildHealthView(health, HealthQuery{Sort: sortByTraffic}, testNow)
	assert.Equal(t, []string{"Claude-Sonnet", "gpt-4o-mini", "gpt-4o"}, modelNames(byTraffic.Models))

	filtered := BuildHealthView(health, HealthQuery{Q: "GPT"}, testNow)
	assert.Equal(t, []string{"gpt-4o", "gpt-4o-mini"}, modelNames(filtered.Models))
	assert.Equal(t, 3, filtered.ModelTotal, "the total counts models before filtering")
}

func TestBan(t *testing.T) {
	assert.Equal(t, "until unban", newBan("fail2ban", "", nil, testNow).UntilText())

	past := testNow.Add(-time.Minute)
	expiring := newBan("fail2ban", "", &past, testNow)
	assert.True(t, expiring.Expiring())
	assert.Equal(t, "expiring", expiring.UntilText())

	future := testNow.Add(26 * time.Hour)
	ban := newBan("admin", "why", &future, testNow)
	assert.True(t, ban.Admin)
	assert.Equal(t, "1d 2h", ban.Remaining)
	assert.Equal(t, "2027-01-01T14:00:00Z", ban.UntilISO())
}
