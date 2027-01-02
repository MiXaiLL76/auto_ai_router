package webui

import (
	"net/url"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

func routeTitles(cards []RouteCard) []string {
	titles := make([]string, len(cards))
	for i, c := range cards {
		titles[i] = c.Title
	}
	return titles
}

func TestParseTraceQuery(t *testing.T) {
	assert.Equal(t, TraceQuery{Focus: rootFocus, Mode: routeModeAll}, parseTraceQuery(url.Values{}))

	q := parseTraceQuery(url.Values{
		"focus":     {"root/core"},
		"providers": {"openai, anthropic,openai,"},
		"mode":      {"problems"},
		"q":         {"claude"},
	})
	assert.Equal(t, TraceQuery{Focus: "root/core", Providers: []string{"anthropic", "openai"}, Mode: routeModeProblems, Q: "claude"}, q)
	assert.Equal(t, "focus=root%2Fcore&mode=problems&providers=anthropic%2Copenai&q=claude", q.URLQuery().Encode())

	assert.Equal(t, routeModeAll, parseTraceQuery(url.Values{"mode": {"everything"}}).Mode)
	assert.Empty(t, parseTraceQuery(url.Values{}).URLQuery().Encode())
}

// The filter form sends its hidden state first and the clicked button last,
// so the last value of a repeated field is the one the user chose.
func TestParseTraceQueryLastValueWins(t *testing.T) {
	q := parseTraceQuery(url.Values{
		"focus":     {"root", "root/core"},
		"providers": {"openai", ""},
	})

	assert.Equal(t, "root/core", q.Focus)
	assert.Empty(t, q.Providers, `the "all" chip clears the provider filter`)
}

func TestToggledProviders(t *testing.T) {
	q := TraceQuery{Providers: []string{"anthropic", "openai"}}

	assert.Equal(t, "anthropic", q.toggledProviders("openai"))
	assert.Equal(t, "anthropic,google,openai", q.toggledProviders("google"))
}

func TestTraceViewOverview(t *testing.T) {
	view := BuildTraceView(sampleTrace(), parseTraceQuery(url.Values{}), testNow)

	assert.Equal(t, "healthy", view.Status)
	assert.Equal(t, 2, view.RouterCount)
	assert.Equal(t, 5, view.CredentialCount)
	assert.Equal(t, 4, view.ModelRouteCount)

	require.Len(t, view.Tabs, 2)
	assert.Equal(t, TraceTab{Path: "root", Label: "root", Routes: 3, StatusClass: classOK, Active: true}, view.Tabs[0])
	assert.Equal(t, TraceTab{Path: "root/core", Label: "core", Routes: 2, StatusClass: classWarn}, view.Tabs[1])

	var providers []string
	for _, p := range view.Providers {
		providers = append(providers, p.Name)
	}
	assert.Equal(t, []string{"anthropic", "openai", "proxy"}, providers, "families come in the fixed order, proxy last")
	assert.True(t, view.AllProviders())
}

func TestTraceFocusRoutes(t *testing.T) {
	view := BuildTraceView(sampleTrace(), parseTraceQuery(url.Values{}), testNow)
	focus := view.Focus

	assert.Equal(t, "edge", focus.RouterID)
	assert.Equal(t, 3, focus.Visible)
	assert.Equal(t, 1, focus.FallbackCount)
	assert.Equal(t, []string{"openai", "core"}, routeTitles(focus.Primary), "direct sources come before proxy credentials")
	assert.Equal(t, []string{"anthropic"}, routeTitles(focus.Fallback))

	direct, proxy := focus.Primary[0], focus.Primary[1]
	assert.Equal(t, "api.openai.com/v1", direct.URLText)
	assert.Equal(t, "30 / 100", direct.RPM)
	assert.Equal(t, 30, direct.UsagePct)
	assert.Empty(t, direct.DrillPath)
	assert.True(t, proxy.IsProxy)
	assert.Equal(t, "root/core", proxy.DrillPath, "a proxy route opens the router behind it")
	assert.Equal(t, []string{"anthropic"}, proxy.Families)
}

func TestTraceFocusFollowsQuery(t *testing.T) {
	view := BuildTraceView(sampleTrace(), parseTraceQuery(url.Values{"focus": {"root/core"}}), testNow)

	assert.Equal(t, "core", view.Focus.RouterID)
	assert.True(t, view.Tabs[1].Active)
	require.Len(t, view.Focus.Primary, 1)
	assert.Equal(t, "1 banned", view.Focus.Primary[0].StatusText)
	assert.Equal(t, 2, view.Focus.Primary[0].Credentials, "credentials of one source share a card")

	gone := BuildTraceView(sampleTrace(), parseTraceQuery(url.Values{"focus": {"root/removed"}}), testNow)
	assert.Equal(t, rootFocus, gone.Query.Focus, "a focus that no longer exists falls back to the root router")
	assert.Equal(t, "edge", gone.Focus.RouterID)
}

func TestTraceFilters(t *testing.T) {
	build := func(values url.Values) FocusView {
		return BuildTraceView(sampleTrace(), parseTraceQuery(values), testNow).Focus
	}

	fallback := build(url.Values{"mode": {"fallback"}})
	assert.Empty(t, fallback.Primary)
	assert.Equal(t, []string{"anthropic"}, routeTitles(fallback.Fallback))
	assert.Equal(t, 3, fallback.Routes)
	assert.Equal(t, 1, fallback.Visible)

	assert.Equal(t, []string{"openai"}, routeTitles(build(url.Values{"providers": {"openai"}}).Primary))
	assert.Equal(t, []string{"core"}, routeTitles(build(url.Values{"q": {"CLAUDE"}}).Primary), "the search covers model names")
	assert.Zero(t, build(url.Values{"mode": {"problems"}}).Visible)

	problems := BuildTraceView(sampleTrace(), parseTraceQuery(url.Values{"focus": {"root/core"}, "mode": {"problems"}}), testNow)
	assert.Equal(t, 1, problems.Focus.Visible, "a banned credential is a problem")
}

func TestTraceRouterTables(t *testing.T) {
	view := BuildTraceView(sampleTrace(), parseTraceQuery(url.Values{}), testNow)

	require.Len(t, view.Routers, 2)
	root, core := view.Routers[0], view.Routers[1]
	assert.True(t, root.Open)
	assert.False(t, core.Open, "only the root and the router in focus start open")
	assert.Equal(t, "core", core.Via)
	assert.NotEqual(t, root.ID, core.ID)

	require.Len(t, core.Rows, 2)
	banned := core.Rows[1]
	assert.Equal(t, "anthropic-2", banned.Name)
	assert.Equal(t, Badge{Class: classBad, Text: "banned"}, banned.Status)
	assert.Equal(t, "3×429", banned.Errors)
	assert.Equal(t, "idle", banned.RPM)
}

func TestTopology(t *testing.T) {
	view := BuildTraceView(sampleTrace(), parseTraceQuery(url.Values{}), testNow)
	root := view.Topology

	require.NotNil(t, root)
	assert.Equal(t, "edge", root.RouterID)
	assert.Equal(t, 3, root.Total)
	require.Len(t, root.Leaves, 2, "a proxy credential is a branch, not a leaf")
	assert.Equal(t, "backup", root.Leaves[0].Name)
	assert.Equal(t, "30 rpm", root.Leaves[1].RPM)

	require.Len(t, root.Children, 1)
	core := root.Children[0]
	assert.Equal(t, "core", core.Via)
	assert.Equal(t, "12 rpm", core.EdgeRPM, "the edge carries the traffic of the credentials behind it")
	assert.Equal(t, 1, core.OK)
	assert.Equal(t, 2, core.Total)
	assert.True(t, core.Leaves[1].IsBanned)
}

func TestTopologyUnreachableAndShared(t *testing.T) {
	shared := &httputil.ProxyTraceResponse{
		RouterID: "shared", Status: "healthy",
		Credentials: map[string]httputil.CredentialHealthStats{"leaf": {Type: "openai"}},
	}
	trace := &httputil.ProxyTraceResponse{
		RouterID: "edge", Status: "degraded",
		Credentials: map[string]httputil.CredentialHealthStats{
			"a": {Type: "proxy"}, "b": {Type: "proxy"}, "down": {Type: "proxy"},
		},
		Upstreams: map[string]*httputil.ProxyTraceResponse{
			"a": shared, "b": shared, "down": {FetchError: "connection refused"},
		},
	}

	view := BuildTraceView(trace, parseTraceQuery(url.Values{}), testNow)

	children := view.Topology.Children
	require.Len(t, children, 3)
	assert.Len(t, children[0].Leaves, 1)
	assert.Len(t, children[1].Leaves, 1, "routers are never merged by id: two can report the same one")
	assert.Equal(t, "connection refused", children[2].Error)
	assert.Equal(t, "down", children[2].RouterID)

	assert.Equal(t, 3, view.RouterCount, "an unreachable upstream is not a router in the chain")
	var down RouteCard
	for _, card := range view.Focus.Primary {
		if card.Title == "down" {
			down = card
		}
	}
	assert.Equal(t, "unreachable", down.StatusText)
	assert.Empty(t, down.DrillPath)
}

func TestTopologyDepthLimit(t *testing.T) {
	// A loop: the trace follows it hop after hop.
	trace := &httputil.ProxyTraceResponse{RouterID: "a"}
	tip := trace
	for i := 0; i < maxTopologyDepth+5; i++ {
		next := &httputil.ProxyTraceResponse{RouterID: "a"}
		tip.Credentials = map[string]httputil.CredentialHealthStats{"self": {Type: "proxy"}}
		tip.Upstreams = map[string]*httputil.ProxyTraceResponse{"self": next}
		tip = next
	}

	node, depth := topology(trace, "", "", 0), 0
	for len(node.Children) > 0 {
		node, depth = node.Children[0], depth+1
	}

	assert.Equal(t, maxTopologyDepth, depth)
	assert.True(t, node.Cut)
}

func TestTraceViewWithoutTrace(t *testing.T) {
	for _, trace := range []*httputil.ProxyTraceResponse{nil, {FetchError: "boom"}} {
		view := BuildTraceView(trace, parseTraceQuery(url.Values{"focus": {"root/x"}}), testNow)
		assert.Empty(t, view.Tabs)
		assert.Nil(t, view.Topology)
		assert.Equal(t, rootFocus, view.Query.Focus)
	}
}

func TestInferFamilies(t *testing.T) {
	cases := []struct {
		entry traceEntry
		want  []string
	}{
		{traceEntry{name: "azure-gr1", credType: "openai", models: []string{"gpt-4o"}}, []string{"openai"}},
		{traceEntry{name: "mix", credType: "openai", models: []string{"claude-sonnet", "gemini-pro"}}, []string{"anthropic", "google"}},
		{traceEntry{name: "upstream", credType: "proxy", isProxy: true, models: []string{"glm-5"}}, []string{"zai", "proxy"}},
		{traceEntry{name: "mystery", credType: "custom"}, []string{"custom"}},
		// "gpt" inside a longer word is not the OpenAI family.
		{traceEntry{name: "egpt-archive", credType: "custom"}, []string{"custom"}},
	}
	for _, tc := range cases {
		assert.Equal(t, tc.want, inferFamilies(tc.entry), tc.entry.name)
	}
}

func TestInferSource(t *testing.T) {
	cases := map[string]string{
		"openrouter_main": "openrouter",
		"or-2":            "openrouter",
		"azure-gr3":       "grants",
		"azure-east":      "azure",
		"Vertex Prod":     "google",
		"plain":           "openai",
	}
	for name, want := range cases {
		assert.Equal(t, want, inferSource(name, "openai"), name)
	}
}
