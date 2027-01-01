package webui

import (
	"net/url"
	"sort"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

// Health page sort orders.
const (
	sortCompact   = "compact"
	sortByName    = "name"
	sortByTraffic = "traffic"
)

// HealthQuery is the state of the health page's filter form.
type HealthQuery struct {
	// Q filters model cards by a substring of the model name.
	Q string
	// Sort controls the model card order.
	Sort string
}

func parseHealthQuery(v url.Values) HealthQuery {
	q := HealthQuery{Q: lastValue(v, "q"), Sort: sortCompact}
	switch order := lastValue(v, "sort"); order {
	case sortByName, sortByTraffic:
		q.Sort = order
	}
	return q
}

// URLQuery is the query string that reproduces this state. Defaults are left
// out so the address stays short.
func (q HealthQuery) URLQuery() url.Values {
	v := url.Values{}
	if q.Q != "" {
		v.Set("q", q.Q)
	}
	if q.Sort == sortByName || q.Sort == sortByTraffic {
		v.Set("sort", q.Sort)
	}
	return v
}

// HealthView is everything the health page shows.
type HealthView struct {
	Query       HealthQuery
	Status      string
	StatusClass string
	UpdatedAt   time.Time

	Total        int
	Available    int
	AvailablePct int
	Banned       int
	AdminBanned  int

	Credentials []CredentialCard
	// Models are the cards left after filtering, in display order.
	Models []ModelCard
	// ModelTotal counts the cards before filtering.
	ModelTotal int
}

// URLQuery implements the live page contract (see page.view).
func (v HealthView) URLQuery() url.Values { return v.Query.URLQuery() }

// Ban says why and until when something is banned.
type Ban struct {
	// Admin is true for a ban an operator set through /api/ban; otherwise the
	// ban is automatic (fail2ban).
	Admin  bool
	Reason string
	// Until is nil for a ban that lasts until someone lifts it.
	Until *time.Time
	// Remaining is the time left, already formatted. Empty when Until is nil
	// or has passed.
	Remaining string
}

func newBan(origin, reason string, until *time.Time, now time.Time) Ban {
	b := Ban{Admin: origin == "admin", Reason: reason, Until: until}
	if until != nil && until.After(now) {
		b.Remaining = formatRemaining(until.Sub(now))
	}
	return b
}

// Expiring reports a ban whose end time has passed but which the router has
// not lifted yet.
func (b Ban) Expiring() bool { return b.Until != nil && b.Remaining == "" }

// UntilISO is the end of the ban for a <time datetime> attribute.
func (b Ban) UntilISO() string {
	if b.Until == nil {
		return ""
	}
	return b.Until.UTC().Format(time.RFC3339)
}

// UntilStamp is the end of the ban in UTC, shown until the browser rewrites
// it into the viewer's local time.
func (b Ban) UntilStamp() string {
	if b.Until == nil {
		return ""
	}
	return b.Until.UTC().Format("Jan 2 15:04 UTC")
}

// UntilText is the plain-text form, for tooltips.
func (b Ban) UntilText() string {
	switch {
	case b.Until == nil:
		return "until unban"
	case b.Expiring():
		return "expiring"
	default:
		return "until " + b.UntilStamp() + " · " + b.Remaining + " left"
	}
}

// CredentialCard is one credential on the health page.
type CredentialCard struct {
	ID         string
	Name       string
	Type       string
	TypeClass  string
	Weight     int
	IsFallback bool
	IsBanned   bool
	Ban        Ban
	// Errors are the error counts that led to the ban, formatted.
	Errors string
	RPM    Usage
	TPM    Usage
}

// ModelCard is one model with its credentials grouped into priority tiers.
type ModelCard struct {
	ID    string
	Model string
	// RPM and TPM are summed over every credential serving the model.
	RPM    int
	TPM    int
	Groups []PriorityGroup
}

// TableRows counts both the credential rows and their tier headings.
func (m ModelCard) TableRows() int {
	rows := len(m.Groups)
	for _, group := range m.Groups {
		rows += len(group.Rows)
	}
	return rows
}

// PriorityGroup is one tier of a model's credentials. The router tries tiers
// in order and only moves on when a whole tier cannot take traffic.
type PriorityGroup struct {
	Priority   int
	IsFallback bool
	// IsServing marks the first tier that can take traffic right now.
	IsServing bool
	// State is "serving now", "standby" or "exhausted".
	State string
	Rows  []ModelRow
}

// Label names the tier.
func (g PriorityGroup) Label() string {
	switch {
	case g.IsFallback:
		return "fallback · last resort"
	case g.Priority == 0:
		return "priority 0 (default)"
	default:
		return "priority " + formatCount(g.Priority)
	}
}

// ModelRow is one credential serving a model within a tier.
type ModelRow struct {
	// Credential is the credential doing the work: the leaf behind a proxy
	// credential when the upstream reported one, otherwise the credential
	// itself.
	Credential string
	// Router is "local" for a direct provider credential and the upstream
	// host for a proxy credential.
	Router     string
	IsFallback bool
	Weight     int
	RPM        Usage
	TPM        Usage
	Status     Badge
	live       bool
}

// BuildHealthView turns a /health response into the health page.
func BuildHealthView(h *httputil.ProxyHealthResponse, q HealthQuery, now time.Time) HealthView {
	view := HealthView{Query: q, UpdatedAt: now}
	if h == nil {
		view.Status, view.StatusClass = "unknown", classQuiet
		return view
	}
	view.Status = h.Status
	view.StatusClass = statusClass(h.Status)
	if view.StatusClass == classQuiet {
		// A router that reports anything but healthy or degraded is down.
		view.StatusClass = classBad
	}
	view.Total = h.TotalCredentials
	view.Available = h.CredentialsAvailable
	view.Banned = h.CredentialsBanned
	if view.Total > 0 {
		view.AvailablePct = int(float64(view.Available)/float64(view.Total)*100 + 0.5)
	}

	view.Credentials = credentialCards(h.Credentials, now)
	for _, c := range view.Credentials {
		if c.IsBanned && c.Ban.Admin {
			view.AdminBanned++
		}
	}

	cards := modelCards(h, now)
	view.ModelTotal = len(cards)
	view.Models = filterAndSortModels(cards, q)
	return view
}

func credentialCards(creds map[string]httputil.CredentialHealthStats, now time.Time) []CredentialCard {
	cards := make([]CredentialCard, 0, len(creds))
	for name, c := range creds {
		card := CredentialCard{
			ID:         domID("cred", name),
			Name:       name,
			Type:       c.Type,
			TypeClass:  credentialTypeClass(c.Type),
			Weight:     max(1, c.Weight),
			IsFallback: c.IsFallback,
			IsBanned:   c.IsBanned,
			RPM:        newUsage(c.CurrentRPM, c.LimitRPM),
			TPM:        newUsage(c.CurrentTPM, c.LimitTPM),
		}
		if c.IsBanned {
			card.Ban = newBan(c.BanOrigin, c.BanReason, c.BanUntil, now)
			card.Errors = formatErrorCounts(c.BannedErrorCounts)
		}
		cards = append(cards, card)
	}
	sort.Slice(cards, func(i, j int) bool { return lessFold(cards[i].Name, cards[j].Name) })
	return cards
}

// expandTiers splits a proxy credential's row into one row per upstream
// priority tier, mirroring how the balancer expands the credential into one
// candidate per tier. A row without a tier breakdown stays as it is.
func expandTiers(row httputil.ModelHealthStats) []httputil.ModelHealthStats {
	tiers := row.PriorityTiers
	if len(tiers) < 2 {
		// A lone tier is only reported when it is banned.
		if len(tiers) == 1 && tiers[0].Banned {
			row.IsBanned = true
		}
		return []httputil.ModelHealthStats{row}
	}
	out := make([]httputil.ModelHealthStats, 0, len(tiers))
	for _, t := range tiers {
		r := row
		r.Priority = t.Priority
		r.Weight = t.Weight
		r.CurrentRPM, r.LimitRPM = t.CurrentRPM, t.LimitRPM
		r.CurrentTPM, r.LimitTPM = t.CurrentTPM, t.LimitTPM
		r.IsBanned = row.IsBanned || t.Banned
		out = append(out, r)
	}
	return out
}

// modelCards groups /health model rows by model, then by priority tier.
//
// Fallback credentials form one group below every primary tier: the fallback
// pool is only tried once the whole primary pool is exhausted, so placing its
// rows in a numbered tier would misstate when they serve.
func modelCards(h *httputil.ProxyHealthResponse, now time.Time) []ModelCard {
	type tierKey struct {
		fallback bool
		priority int
	}
	type modelAcc struct {
		card  ModelCard
		tiers map[tierKey]*PriorityGroup
	}
	byModel := map[string]*modelAcc{}

	for _, raw := range h.Models {
		acc := byModel[raw.Model]
		if acc == nil {
			acc = &modelAcc{
				card:  ModelCard{ID: domID("model", raw.Model), Model: raw.Model},
				tiers: map[tierKey]*PriorityGroup{},
			}
			byModel[raw.Model] = acc
		}
		acc.card.RPM += raw.CurrentRPM
		acc.card.TPM += raw.CurrentTPM

		cred, known := h.Credentials[raw.Credential]
		rows := []httputil.ModelHealthStats{raw}
		if !cred.IsFallback {
			rows = expandTiers(raw)
		}
		for _, r := range rows {
			key := tierKey{fallback: cred.IsFallback}
			if !cred.IsFallback {
				key.priority = r.Priority
			}
			group := acc.tiers[key]
			if group == nil {
				group = &PriorityGroup{Priority: key.priority, IsFallback: key.fallback}
				acc.tiers[key] = group
			}
			group.Rows = append(group.Rows, modelRow(r, cred, known, now))
		}
	}

	cards := make([]ModelCard, 0, len(byModel))
	for _, acc := range byModel {
		groups := make([]PriorityGroup, 0, len(acc.tiers))
		for _, g := range acc.tiers {
			sort.SliceStable(g.Rows, func(i, j int) bool { return lessFold(g.Rows[i].Credential, g.Rows[j].Credential) })
			groups = append(groups, *g)
		}
		// Primary tiers in ascending order, then the fallback group.
		sort.Slice(groups, func(i, j int) bool {
			if groups[i].IsFallback != groups[j].IsFallback {
				return !groups[i].IsFallback
			}
			return groups[i].Priority < groups[j].Priority
		})
		serving := false
		for i := range groups {
			live := false
			for _, r := range groups[i].Rows {
				live = live || r.live
			}
			switch {
			case live && !serving:
				groups[i].IsServing, groups[i].State = true, "serving now"
				serving = true
			case live:
				groups[i].State = "standby"
			default:
				groups[i].State = "exhausted"
			}
		}
		acc.card.Groups = groups
		cards = append(cards, acc.card)
	}
	return cards
}

func modelRow(m httputil.ModelHealthStats, cred httputil.CredentialHealthStats, credKnown bool, now time.Time) ModelRow {
	row := ModelRow{
		Credential: m.Credential,
		Router:     "—",
		IsFallback: cred.IsFallback,
		Weight:     max(1, m.Weight),
		RPM:        newUsage(m.CurrentRPM, m.LimitRPM),
		TPM:        newUsage(m.CurrentTPM, m.LimitTPM),
		live:       httputil.ModelHealthEntryLive(m),
	}
	if m.RealCredential != "" {
		row.Credential = m.RealCredential
	}
	if credKnown {
		row.Router = "local"
		if cred.IsProxyLike {
			if host := hostOf(cred.BaseURL); host != "" {
				row.Router = host
			}
		}
	}

	switch {
	case m.IsBanned && m.BanOrigin == "admin":
		ban := newBan(m.BanOrigin, m.ProviderError, m.BanUntil, now)
		// The status column is narrow: the detail goes into the tooltip.
		title := ban.UntilText()
		if ban.Reason != "" {
			title = ban.Reason + " · " + title
		}
		row.Status = Badge{Class: classWarn, Text: "banned · admin", Title: title}
	case m.IsBanned:
		text := "banned"
		if errs := formatErrorCounts(m.ErrorCodeCounts); errs != "" {
			text += " · " + errs
		}
		row.Status = Badge{Class: classBad, Text: text}
	case !row.live:
		row.Status = Badge{Class: classWarn, Text: "limit"}
	default:
		row.Status = Badge{Class: classOK, Text: "live"}
	}
	return row
}

func filterAndSortModels(cards []ModelCard, q HealthQuery) []ModelCard {
	needle := strings.ToLower(strings.TrimSpace(q.Q))
	out := make([]ModelCard, 0, len(cards))
	for _, c := range cards {
		if needle == "" || strings.Contains(strings.ToLower(c.Model), needle) {
			out = append(out, c)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		switch q.Sort {
		case sortByTraffic:
			ti, tj := out[i].RPM+out[i].TPM, out[j].RPM+out[j].TPM
			if ti != tj {
				return ti > tj
			}
		case sortCompact, "":
			ri, rj := out[i].TableRows(), out[j].TableRows()
			if ri != rj {
				return ri > rj
			}
		}
		return lessFold(out[i].Model, out[j].Model)
	})
	return out
}
