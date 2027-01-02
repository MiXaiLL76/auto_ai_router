package webui

import (
	"fmt"
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

// Trace page route filters.
const (
	routeModeAll      = "all"
	routeModePrimary  = "primary"
	routeModeFallback = "fallback"
	routeModeProblems = "problems"
)

// rootFocus is the focus path of the router that served the page. A
// downstream router's path is its parent's path plus the credential that
// leads to it: "root/router2/router3".
const rootFocus = "root"

// TraceQuery is the state of the trace page's filter form.
type TraceQuery struct {
	// Focus is the path of the router whose routes are shown.
	Focus string
	// Providers limits routes to these model families. Empty means all.
	Providers []string
	// Mode is one of the routeMode constants.
	Mode string
	// Q filters routes by credential, type, family or model name.
	Q string
}

func parseTraceQuery(v url.Values) TraceQuery {
	q := TraceQuery{Focus: lastValue(v, "focus"), Mode: routeModeAll, Q: lastValue(v, "q")}
	if q.Focus == "" {
		q.Focus = rootFocus
	}
	switch mode := lastValue(v, "mode"); mode {
	case routeModePrimary, routeModeFallback, routeModeProblems:
		q.Mode = mode
	}
	seen := map[string]bool{}
	for _, p := range strings.Split(lastValue(v, "providers"), ",") {
		if p = strings.TrimSpace(p); p != "" && !seen[p] {
			seen[p] = true
			q.Providers = append(q.Providers, p)
		}
	}
	sort.Strings(q.Providers)
	return q
}

// URLQuery is the query string that reproduces this state, without defaults.
func (q TraceQuery) URLQuery() url.Values {
	v := url.Values{}
	if q.Focus != "" && q.Focus != rootFocus {
		v.Set("focus", q.Focus)
	}
	if len(q.Providers) > 0 {
		v.Set("providers", strings.Join(q.Providers, ","))
	}
	if q.Mode != "" && q.Mode != routeModeAll {
		v.Set("mode", q.Mode)
	}
	if q.Q != "" {
		v.Set("q", q.Q)
	}
	return v
}

// ProvidersValue is the providers filter as one form value.
func (q TraceQuery) ProvidersValue() string { return strings.Join(q.Providers, ",") }

func (q TraceQuery) hasProvider(name string) bool {
	for _, p := range q.Providers {
		if p == name {
			return true
		}
	}
	return false
}

// toggledProviders is the providers form value after switching one family.
func (q TraceQuery) toggledProviders(name string) string {
	next := make([]string, 0, len(q.Providers)+1)
	found := false
	for _, p := range q.Providers {
		if p == name {
			found = true
			continue
		}
		next = append(next, p)
	}
	if !found {
		next = append(next, name)
	}
	sort.Strings(next)
	return strings.Join(next, ",")
}

// TraceView is everything the trace page shows.
type TraceView struct {
	Query       TraceQuery
	Status      string
	StatusClass string
	UpdatedAt   time.Time

	RouterCount     int
	CredentialCount int
	ModelRouteCount int

	Tabs      []TraceTab
	Providers []ProviderChip
	Focus     FocusView
	Topology  *TopologyNode
	Routers   []RouterTable
}

// URLQuery implements the live page contract (see page.view).
func (v TraceView) URLQuery() url.Values { return v.Query.URLQuery() }

// AllProviders reports that no provider filter is set.
func (v TraceView) AllProviders() bool { return len(v.Query.Providers) == 0 }

// TraceTab selects the router in focus.
type TraceTab struct {
	Path        string
	Label       string
	Routes      int
	StatusClass string
	Active      bool
}

// ProviderChip toggles one model family in the provider filter.
type ProviderChip struct {
	Name   string
	Active bool
	// Value is the providers form value after the toggle.
	Value string
}

// FocusView is the route diagram of the router in focus.
type FocusView struct {
	RouterID    string
	Status      string
	StatusClass string
	Routes      int
	Models      int

	Visible       int
	FallbackCount int
	Problems      int
	VisibleModels int

	Primary  []RouteCard
	Fallback []RouteCard
}

// RouteCard is a group of credentials that reach the same source: either one
// proxy credential, or every direct credential of one source on one line.
type RouteCard struct {
	ID    string
	Title string
	// Role is "primary" or "fallback".
	Role        string
	StatusClass string
	StatusText  string
	IsProxy     bool
	APITypes    string
	URLText     string
	URLTitle    string
	Credentials int
	Models      int
	Weight      string
	RPM         string
	Families    []string
	MoreCount   int
	ModelNames  string
	UsagePct    int
	// DrillPath is the focus path of the upstream router behind a proxy
	// credential, empty when there is nothing to drill into.
	DrillPath string
}

// TopologyNode is one router in the chain tree.
type TopologyNode struct {
	RouterID    string
	Status      string
	StatusClass string
	// Via is the credential on the parent router that leads here.
	Via string
	// EdgeRPM is the traffic flowing from the parent, formatted.
	EdgeRPM string
	OK      int
	Total   int
	// Error is set when the upstream router could not be reached.
	Error string
	// Cut marks the depth limit of the drawing: the routers behind this one
	// are not drawn.
	Cut      bool
	Leaves   []TopologyLeaf
	Children []*TopologyNode
}

// TopologyLeaf is a direct provider credential of a router.
type TopologyLeaf struct {
	Name     string
	Type     string
	IsBanned bool
	Errors   string
	RPM      string
}

// RouterTable lists the credentials of one router in the chain.
type RouterTable struct {
	ID          string
	RouterID    string
	Status      string
	StatusClass string
	Via         string
	Visible     int
	Total       int
	Open        bool
	Rows        []TraceRow
}

// TraceRow is one credential in a RouterTable.
type TraceRow struct {
	Name       string
	Source     string
	APIType    string
	Role       string
	RoleClass  string
	Families   string
	Status     Badge
	URLText    string
	URLTitle   string
	RPM        string
	TPM        string
	Models     string
	Examples   string
	ExamplesTT string
	Errors     string
}

// traceRouter is one reachable router in the chain.
type traceRouter struct {
	trace *httputil.ProxyTraceResponse
	path  string
	via   string
}

// collectRouters walks the chain depth-first, skipping unreachable upstreams.
func collectRouters(trace *httputil.ProxyTraceResponse, path, via string, acc []traceRouter) []traceRouter {
	if trace == nil || trace.FetchError != "" {
		return acc
	}
	acc = append(acc, traceRouter{trace: trace, path: path, via: via})
	for _, name := range sortedKeys(trace.Upstreams) {
		acc = collectRouters(trace.Upstreams[name], childPath(path, name), name, acc)
	}
	return acc
}

func childPath(parent, credential string) string {
	return parent + "/" + url.PathEscape(credential)
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// traceEntry is one credential of a router, with everything the filters and
// the views need worked out once.
type traceEntry struct {
	name       string
	credType   string
	isProxy    bool
	isFallback bool
	isBanned   bool
	currentRPM int
	currentTPM int
	limitRPM   int
	limitTPM   int
	weight     int
	errors     map[int]int
	baseURL    string
	models     []string
	upstream   *httputil.ProxyTraceResponse
	families   []string
	source     string
	usage      float64
}

func (e traceEntry) upstreamDown() bool {
	return e.upstream != nil && e.upstream.FetchError != ""
}

func (e traceEntry) problem() bool {
	return e.isBanned || e.usage >= nearLimitRatio || e.upstreamDown()
}

func traceEntries(router *httputil.ProxyTraceResponse) []traceEntry {
	modelsByCred := map[string][]string{}
	for _, m := range router.Models {
		modelsByCred[m.Credential] = append(modelsByCred[m.Credential], m.Model)
	}
	entries := make([]traceEntry, 0, len(router.Credentials))
	for _, name := range sortedKeys(router.Credentials) {
		c := router.Credentials[name]
		models := modelsByCred[name]
		sort.Strings(models)
		e := traceEntry{
			name:       name,
			credType:   c.Type,
			isProxy:    c.IsProxyLike || c.Type == "proxy",
			isFallback: c.IsFallback,
			isBanned:   c.IsBanned,
			currentRPM: c.CurrentRPM,
			currentTPM: c.CurrentTPM,
			limitRPM:   c.LimitRPM,
			limitTPM:   c.LimitTPM,
			weight:     max(1, c.Weight),
			errors:     c.BannedErrorCounts,
			baseURL:    c.BaseURL,
			models:     models,
			upstream:   router.Upstreams[name],
		}
		if e.credType == "" {
			e.credType = "unknown"
		}
		e.families = inferFamilies(e)
		e.source = inferSource(e.name, e.credType)
		e.usage = max(ratio(e.currentRPM, e.limitRPM), ratio(e.currentTPM, e.limitTPM))
		entries = append(entries, e)
	}
	return entries
}

type nameRule struct {
	name string
	re   *regexp.Regexp
}

// familyRules recognise the model family a credential serves from its name
// and the models behind it. A credential can serve several families.
var familyRules = []nameRule{
	{"anthropic", regexp.MustCompile(`anthropic|claude`)},
	{"openai", regexp.MustCompile(`openai|azure|(^|[^a-z])(gpt[-_a-z0-9.]*|text-embedding|dall-e|chatgpt)([^a-z]|$)`)},
	{"google", regexp.MustCompile(`google|gemini|vertex|imagen`)},
	{"zai", regexp.MustCompile(`(^|[^a-z])(zai|glm|chatglm)([^a-z]|$)`)},
	{"qwen", regexp.MustCompile(`qwen|dashscope|alibaba`)},
	{"deepseek", regexp.MustCompile(`deepseek`)},
	{"kimi", regexp.MustCompile(`(^|[^a-z])(kimi|moonshot)([^a-z]|$)`)},
	{"yandex", regexp.MustCompile(`yandex`)},
	{"xai", regexp.MustCompile(`(^|[^a-z])(xai|grok)([^a-z]|$)`)},
	{"meta", regexp.MustCompile(`llama|meta`)},
}

// familyOrder is the display order of the provider filter; "proxy" comes
// last and anything unknown follows alphabetically.
var familyOrder = func() map[string]int {
	order := map[string]int{}
	for i, r := range familyRules {
		order[r.name] = i
	}
	order["proxy"] = len(familyRules)
	return order
}()

func inferFamilies(e traceEntry) []string {
	hay := strings.ToLower(e.name + " " + strings.Join(e.models, " "))
	var families []string
	for _, rule := range familyRules {
		if rule.re.MatchString(hay) {
			families = append(families, rule.name)
		}
	}
	if e.isProxy {
		families = append(families, "proxy")
	}
	if len(families) == 0 {
		families = append(families, e.credType)
	}
	return families
}

// sourceRules recognise where a credential's capacity comes from, by the
// naming convention of the credential. Credentials of one source are drawn
// as one route card.
var sourceRules = []nameRule{
	{"cheapgpt", regexp.MustCompile(`(^|-)cheapgpt($|-)`)},
	{"cometapi", regexp.MustCompile(`(^|-)cometapi($|-)`)},
	{"sosana", regexp.MustCompile(`(^|-)sosana($|-)`)},
	{"openrouter", regexp.MustCompile(`(^|-)openrouter($|-)|(^|-)or($|-)`)},
	{"grants", regexp.MustCompile(`(^|-)grant\d*($|-)|(^|-)gr\d*($|-)|(^|-)gr-[^-]+|(^|-)azure-gr\d*($|-)|(^|-)gr\d+-`)},
	{"zai", regexp.MustCompile(`(^|-)zai($|-)|(^|-)zai-\d+`)},
	{"yandex", regexp.MustCompile(`yandex`)},
	{"azure", regexp.MustCompile(`azure`)},
	{"bedrock", regexp.MustCompile(`bedrock`)},
	{"google", regexp.MustCompile(`google|gemini|vertex`)},
}

var sourceSeparators = regexp.MustCompile(`[_\s]+`)

func inferSource(name, credType string) string {
	compact := sourceSeparators.ReplaceAllString(strings.ToLower(name), "-")
	for _, rule := range sourceRules {
		if rule.re.MatchString(compact) {
			return rule.name
		}
	}
	return credType
}

func (q TraceQuery) matches(e traceEntry) bool {
	if len(q.Providers) > 0 {
		hit := false
		for _, f := range e.families {
			hit = hit || q.hasProvider(f)
		}
		if !hit {
			return false
		}
	}
	switch q.Mode {
	case routeModePrimary:
		if e.isFallback {
			return false
		}
	case routeModeFallback:
		if !e.isFallback {
			return false
		}
	case routeModeProblems:
		if !e.problem() {
			return false
		}
	}
	needle := strings.ToLower(strings.TrimSpace(q.Q))
	if needle == "" {
		return true
	}
	hay := strings.ToLower(strings.Join([]string{
		e.name, e.credType, strings.Join(e.families, " "), strings.Join(e.models, " "),
	}, " "))
	return strings.Contains(hay, needle)
}

func filterEntries(entries []traceEntry, q TraceQuery) []traceEntry {
	out := make([]traceEntry, 0, len(entries))
	for _, e := range entries {
		if q.matches(e) {
			out = append(out, e)
		}
	}
	return out
}

// BuildTraceView turns a /trace response into the trace page.
func BuildTraceView(trace *httputil.ProxyTraceResponse, q TraceQuery, now time.Time) TraceView {
	view := TraceView{Query: q, UpdatedAt: now, Status: "unknown", StatusClass: classQuiet}
	routers := collectRouters(trace, rootFocus, "", nil)
	if len(routers) == 0 {
		view.Query.Focus = rootFocus
		return view
	}
	if trace.Status != "" {
		view.Status = trace.Status
	}
	view.StatusClass = statusClass(trace.Status)

	// A focus that no longer exists (the upstream went away) falls back to
	// the root router.
	focus := routers[0]
	for _, r := range routers {
		if r.path == q.Focus {
			focus = r
		}
	}
	q.Focus = focus.path
	view.Query = q

	entriesByPath := make(map[string][]traceEntry, len(routers))
	families := map[string]bool{}
	view.RouterCount = len(routers)
	for i, r := range routers {
		entries := traceEntries(r.trace)
		entriesByPath[r.path] = entries
		view.CredentialCount += len(r.trace.Credentials)
		view.ModelRouteCount += len(r.trace.Models)
		for _, e := range entries {
			for _, f := range e.families {
				families[f] = true
			}
		}

		label := rootFocus
		if i > 0 {
			label = firstNonEmpty(r.via, r.trace.RouterID, "router")
		}
		view.Tabs = append(view.Tabs, TraceTab{
			Path:        r.path,
			Label:       truncate(label, 24),
			Routes:      len(r.trace.Credentials),
			StatusClass: statusClass(r.trace.Status),
			Active:      r.path == focus.path,
		})
	}

	view.Providers = providerChips(families, q)
	view.Focus = focusView(focus, entriesByPath[focus.path], q)
	view.Topology = topology(trace, "", "", 0)
	for i, r := range routers {
		view.Routers = append(view.Routers, routerTable(r, entriesByPath[r.path], q, i == 0 || r.path == focus.path))
	}
	return view
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func providerChips(families map[string]bool, q TraceQuery) []ProviderChip {
	names := make([]string, 0, len(families))
	for f := range families {
		names = append(names, f)
	}
	sort.Slice(names, func(i, j int) bool {
		oi, iKnown := familyOrder[names[i]]
		oj, jKnown := familyOrder[names[j]]
		switch {
		case iKnown && jKnown:
			return oi < oj
		case iKnown != jKnown:
			return iKnown
		default:
			return names[i] < names[j]
		}
	})
	chips := make([]ProviderChip, 0, len(names))
	for _, name := range names {
		chips = append(chips, ProviderChip{Name: name, Active: q.hasProvider(name), Value: q.toggledProviders(name)})
	}
	return chips
}

// routeGroup is the set of entries behind one route card.
type routeGroup struct {
	title    string
	source   string
	isProxy  bool
	fallback bool
	entries  []traceEntry
}

// groupEntries puts each proxy credential on its own card and merges direct
// credentials that share a source and a line (primary or fallback).
func groupEntries(entries []traceEntry) []routeGroup {
	type key struct {
		fallback bool
		source   string
	}
	var groups []routeGroup
	bySource := map[key]int{}
	for _, e := range entries {
		if e.isProxy {
			groups = append(groups, routeGroup{title: e.name, source: "proxy", isProxy: true, fallback: e.isFallback, entries: []traceEntry{e}})
			continue
		}
		k := key{e.isFallback, e.source}
		idx, ok := bySource[k]
		if !ok {
			idx = len(groups)
			bySource[k] = idx
			groups = append(groups, routeGroup{title: e.source, source: e.source, fallback: e.isFallback})
		}
		groups[idx].entries = append(groups[idx].entries, e)
	}
	sort.SliceStable(groups, func(i, j int) bool {
		a, b := groups[i], groups[j]
		if a.fallback != b.fallback {
			return !a.fallback
		}
		if a.isProxy != b.isProxy {
			return !a.isProxy
		}
		return a.title < b.title
	})
	return groups
}

func focusView(focus traceRouter, entries []traceEntry, q TraceQuery) FocusView {
	visible := filterEntries(entries, q)
	view := FocusView{
		RouterID:    firstNonEmpty(focus.trace.RouterID, "router"),
		Status:      firstNonEmpty(focus.trace.Status, "unknown"),
		StatusClass: statusClass(focus.trace.Status),
		Routes:      len(entries),
		Models:      len(focus.trace.Models),
		Visible:     len(visible),
	}
	models := map[string]bool{}
	for _, e := range visible {
		if e.isFallback {
			view.FallbackCount++
		}
		if e.problem() {
			view.Problems++
		}
		for _, m := range e.models {
			models[m] = true
		}
	}
	view.VisibleModels = len(models)

	for _, g := range groupEntries(visible) {
		card := routeCard(g, focus.path)
		if g.fallback {
			view.Fallback = append(view.Fallback, card)
		} else {
			view.Primary = append(view.Primary, card)
		}
	}
	return view
}

const (
	maxFamilyChips    = 4
	maxModelNamesHint = 16
)

func routeCard(g routeGroup, focusPath string) RouteCard {
	card := RouteCard{
		Title:       g.title,
		Role:        routeModePrimary,
		IsProxy:     g.isProxy,
		Credentials: len(g.entries),
	}
	if g.fallback {
		card.Role = routeModeFallback
	}
	card.ID = domID("route-"+card.Role, g.title)

	var (
		currentRPM, currentTPM, limitRPM, limitTPM, weight, banned int
		upstreamDown                                               bool
		models                                                     = map[string]bool{}
		modelNames, families, apiTypes, urls                       []string
		seenFamily, seenType, seenURL                              = map[string]bool{}, map[string]bool{}, map[string]bool{}
	)
	for _, e := range g.entries {
		currentRPM += e.currentRPM
		currentTPM += e.currentTPM
		limitRPM += max(0, e.limitRPM)
		limitTPM += max(0, e.limitTPM)
		weight += e.weight
		if e.isBanned {
			banned++
		}
		upstreamDown = upstreamDown || e.upstreamDown()
		for _, m := range e.models {
			models[m] = true
			if len(modelNames) < maxModelNamesHint {
				modelNames = append(modelNames, m)
			}
		}
		for _, f := range e.families {
			if f != "proxy" && !seenFamily[f] {
				seenFamily[f] = true
				families = append(families, f)
			}
		}
		if !seenType[e.credType] {
			seenType[e.credType] = true
			apiTypes = append(apiTypes, e.credType)
		}
		if e.baseURL != "" && !seenURL[e.baseURL] {
			seenURL[e.baseURL] = true
			urls = append(urls, e.baseURL)
		}
	}
	usage := max(ratio(currentRPM, limitRPM), ratio(currentTPM, limitTPM))

	switch {
	case banned > 0:
		card.StatusClass, card.StatusText = classBad, fmt.Sprintf("%d banned", banned)
	case upstreamDown:
		card.StatusClass, card.StatusText = classBad, "unreachable"
	case usage >= nearLimitRatio:
		card.StatusClass, card.StatusText = classWarn, "near limit"
	default:
		card.StatusClass, card.StatusText = classOK, "healthy"
	}

	if len(families) == 0 {
		families = []string{g.source}
	}
	if len(families) > maxFamilyChips {
		card.MoreCount = len(families) - maxFamilyChips
		families = families[:maxFamilyChips]
	}
	card.Families = families
	card.ModelNames = strings.Join(modelNames, ", ")
	card.APITypes = strings.Join(apiTypes, ", ")
	card.Models = len(models)
	card.Weight = formatCount(weight)
	card.RPM = formatRate(currentRPM, limitRPM)
	card.UsagePct = int(min(1, usage)*100 + 0.5)

	if len(urls) > 0 {
		card.URLText = compactURL(urls[0])
		if len(urls) > 1 {
			card.URLText += " +" + strconv.Itoa(len(urls)-1)
		}
		card.URLTitle = strings.Join(urls, "\n")
	}

	if first := g.entries[0]; g.isProxy && first.upstream != nil && !first.upstreamDown() {
		card.DrillPath = childPath(focusPath, first.name)
	}
	return card
}

// maxTopologyDepth is how many hops of the chain are drawn. A real chain is a
// few hops deep; the limit only keeps a misconfigured loop, which the trace
// follows for many hops, from flooding the page.
const maxTopologyDepth = 8

// topology draws the chain as a tree. Routers are not merged by id: two
// routers can report the same id (it defaults to the host name), and hiding
// one of them would be worse than drawing a shared upstream twice.
func topology(router *httputil.ProxyTraceResponse, via, edgeRPM string, depth int) *TopologyNode {
	node := &TopologyNode{Via: via, EdgeRPM: edgeRPM}
	if router == nil {
		node.RouterID, node.Error, node.StatusClass = via, "no response", classBad
		return node
	}
	if router.FetchError != "" {
		node.RouterID, node.Error, node.StatusClass = via, router.FetchError, classBad
		return node
	}
	node.RouterID = firstNonEmpty(router.RouterID, via, "router")
	node.Status = firstNonEmpty(router.Status, "unknown")
	node.StatusClass = statusClass(router.Status)
	node.Total = len(router.Credentials)
	for _, c := range router.Credentials {
		if !c.IsBanned {
			node.OK++
		}
	}
	for _, name := range sortedKeys(router.Credentials) {
		c := router.Credentials[name]
		if _, isUpstream := router.Upstreams[name]; isUpstream || c.IsProxyLike || c.Type == "proxy" {
			continue
		}
		leaf := TopologyLeaf{Name: name, Type: firstNonEmpty(c.Type, "unknown"), IsBanned: c.IsBanned, Errors: formatErrorCounts(c.BannedErrorCounts)}
		if c.CurrentRPM > 0 {
			leaf.RPM = formatCount(c.CurrentRPM) + " rpm"
		}
		node.Leaves = append(node.Leaves, leaf)
	}
	if depth >= maxTopologyDepth {
		node.Cut = len(router.Upstreams) > 0
		return node
	}
	for _, name := range sortedKeys(router.Upstreams) {
		up := router.Upstreams[name]
		edge := ""
		if rpm := leafRPM(up); rpm > 0 {
			edge = formatCount(rpm) + " rpm"
		}
		node.Children = append(node.Children, topology(up, name, edge, depth+1))
	}
	return node
}

// leafRPM sums the traffic of the direct provider credentials below a
// router, following proxy credentials down the chain.
func leafRPM(router *httputil.ProxyTraceResponse) int {
	if router == nil || router.FetchError != "" {
		return 0
	}
	total := 0
	for name, c := range router.Credentials {
		if up, ok := router.Upstreams[name]; ok {
			total += leafRPM(up)
		} else if !c.IsProxyLike && c.Type != "proxy" {
			total += c.CurrentRPM
		}
	}
	return total
}

const maxExampleModels = 3

func routerTable(r traceRouter, entries []traceEntry, q TraceQuery, open bool) RouterTable {
	table := RouterTable{
		ID:          domID("router", r.path),
		RouterID:    firstNonEmpty(r.trace.RouterID, "—"),
		Status:      firstNonEmpty(r.trace.Status, "unknown"),
		StatusClass: statusClass(r.trace.Status),
		Via:         r.via,
		Total:       len(entries),
		Open:        open,
	}
	for _, e := range filterEntries(entries, q) {
		row := TraceRow{
			Name:      e.name,
			Source:    e.source,
			APIType:   e.credType,
			Role:      routeModePrimary,
			RoleClass: classInfo,
			URLText:   firstNonEmpty(compactURL(e.baseURL), "—"),
			URLTitle:  e.baseURL,
			RPM:       formatRate(e.currentRPM, e.limitRPM),
			TPM:       formatRate(e.currentTPM, e.limitTPM),
			Models:    "—",
			Examples:  "—",
			Errors:    firstNonEmpty(formatErrorCounts(e.errors), "—"),
		}
		if e.isFallback {
			row.Role, row.RoleClass = routeModeFallback, classWarn
		}
		var families []string
		for _, f := range e.families {
			if f != "proxy" {
				families = append(families, f)
			}
		}
		row.Families = firstNonEmpty(strings.Join(families, ", "), e.credType)
		switch {
		case e.isBanned:
			row.Status = Badge{Class: classBad, Text: "banned"}
		case e.upstreamDown():
			row.Status = Badge{Class: classBad, Text: "upstream error", Title: e.upstream.FetchError}
		case e.usage >= nearLimitRatio:
			row.Status = Badge{Class: classWarn, Text: "near limit"}
		default:
			row.Status = Badge{Class: classOK, Text: "ok"}
		}
		if len(e.models) > 0 {
			row.Models = strconv.Itoa(len(e.models))
			row.ExamplesTT = strings.Join(e.models[:min(maxExampleModels, len(e.models))], ", ")
			row.Examples = truncate(row.ExamplesTT, 42)
		}
		table.Rows = append(table.Rows, row)
	}
	table.Visible = len(table.Rows)
	return table
}
