package webui

import (
	"fmt"
	"hash/fnv"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Usage thresholds shared by every page, as a percentage of the limit.
const (
	usageWarnPercent = 60
	usageBadPercent  = 80
	// nearLimitRatio marks a route as "near limit" on the trace page.
	nearLimitRatio = 0.85
)

// Status classes. They are CSS class names (see css/30-components.css) and
// the only vocabulary views use to say how healthy something is.
const (
	classOK    = "ok"
	classWarn  = "warn"
	classBad   = "bad"
	classInfo  = "info"
	classQuiet = "quiet"
)

// Badge is a small status label.
type Badge struct {
	Class string
	Text  string
	Title string
}

// statusClass maps a router status ("healthy", "degraded", "unhealthy") to a
// status class. An unknown status gets no colour.
func statusClass(status string) string {
	switch status {
	case "healthy":
		return classOK
	case "degraded":
		return classWarn
	case "unhealthy":
		return classBad
	default:
		return classQuiet
	}
}

// credentialTypeClass colours a credential by its provider type.
func credentialTypeClass(credType string) string {
	switch credType {
	case "openai":
		return classOK
	case "vertex-ai", "gemini", "proxy", "air":
		return classInfo
	case "anthropic", "bedrock":
		return classWarn
	default:
		return classQuiet
	}
}

// formatCount shortens a number: 950, 1.5k, 12k, 3.4M.
func formatCount(n int) string {
	switch {
	case n < 0:
		return "unlimited"
	case n >= 1_000_000:
		return trimDecimal(float64(n)/1_000_000) + "M"
	case n >= 1_000:
		return trimDecimal(float64(n)/1_000) + "k"
	default:
		return strconv.Itoa(n)
	}
}

func trimDecimal(f float64) string {
	return strings.TrimSuffix(strconv.FormatFloat(f, 'f', 1, 64), ".0")
}

// formatRate renders current usage against a limit: "12 / 100",
// "12 / unlimited", or "idle" when there is neither traffic nor a limit.
func formatRate(current, limit int) string {
	switch {
	case limit > 0:
		return formatCount(current) + " / " + formatCount(limit)
	case current > 0:
		return formatCount(current) + " / unlimited"
	default:
		return "idle"
	}
}

// formatErrorCounts renders error code counts as "3×429 1×500", ordered by
// code so the text does not jump between refreshes.
func formatErrorCounts(counts map[int]int) string {
	codes := make([]int, 0, len(counts))
	for code := range counts {
		codes = append(codes, code)
	}
	sort.Ints(codes)
	parts := make([]string, 0, len(codes))
	for _, code := range codes {
		parts = append(parts, fmt.Sprintf("%d×%d", counts[code], code))
	}
	return strings.Join(parts, " ")
}

// formatRemaining renders a time left as "<1m", "12m", "3h 5m" or "2d 4h".
func formatRemaining(d time.Duration) string {
	mins := int((d + time.Minute - 1) / time.Minute)
	if mins < 1 {
		return "<1m"
	}
	if mins < 60 {
		return fmt.Sprintf("%dm", mins)
	}
	hours, mins := mins/60, mins%60
	if hours < 24 {
		if mins == 0 {
			return fmt.Sprintf("%dh", hours)
		}
		return fmt.Sprintf("%dh %dm", hours, mins)
	}
	days, hours := hours/24, hours%24
	if hours == 0 {
		return fmt.Sprintf("%dd", days)
	}
	return fmt.Sprintf("%dd %dh", days, hours)
}

// Usage is current load against a limit.
type Usage struct {
	Current int
	Limit   int
	// Percent of the limit in use, 0..100. Zero when there is no limit.
	Percent int
	// Level is a status class: empty, "warn" or "bad".
	Level string
}

func newUsage(current, limit int) Usage {
	u := Usage{Current: current, Limit: limit}
	if limit > 0 {
		u.Percent = min(100, int(float64(current)/float64(limit)*100+0.5))
	}
	switch {
	case u.Percent >= usageBadPercent:
		u.Level = classBad
	case u.Percent >= usageWarnPercent:
		u.Level = classWarn
	}
	return u
}

// Limited reports whether a limit is set.
func (u Usage) Limited() bool { return u.Limit > 0 }

// Idle reports whether there is neither a limit nor any traffic.
func (u Usage) Idle() bool { return u.Limit <= 0 && u.Current <= 0 }

// Label is the raw count: "12 / 100", "12 / ∞" or "—".
func (u Usage) Label() string {
	switch {
	case u.Limited():
		return formatCount(u.Current) + " / " + formatCount(u.Limit)
	case u.Current > 0:
		return formatCount(u.Current) + " / ∞"
	default:
		return "—"
	}
}

// ratio is current/limit, or 0 without a limit.
func ratio(current, limit int) float64 {
	if limit <= 0 {
		return 0
	}
	return float64(max(0, current)) / float64(limit)
}

// truncate shortens s to at most limit runes, ending in an ellipsis.
func truncate(s string, limit int) string {
	runes := []rune(s)
	if len(runes) <= limit {
		return s
	}
	return string(runes[:max(0, limit-1)]) + "…"
}

// compactURL drops the scheme and trailing slash of a URL for display.
func compactURL(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ""
	}
	if u, err := url.Parse(raw); err == nil && u.Host != "" {
		return truncate(u.Host+strings.TrimSuffix(u.Path, "/"), 42)
	}
	raw = strings.TrimPrefix(strings.TrimPrefix(raw, "https://"), "http://")
	return truncate(raw, 42)
}

// hostOf returns the host of a URL, or "" when it has none.
func hostOf(raw string) string {
	raw = strings.TrimPrefix(strings.TrimPrefix(strings.TrimSpace(raw), "https://"), "http://")
	if i := strings.IndexByte(raw, '/'); i >= 0 {
		raw = raw[:i]
	}
	return raw
}

// domID builds an element id from a name. Ids let a morph swap match an
// element to its previous version, so they must be stable and unique: the
// readable part is the name with unsafe characters replaced, and a short hash
// of the full name keeps two names that sanitise alike apart.
func domID(prefix, name string) string {
	var b strings.Builder
	b.WriteString(prefix)
	b.WriteByte('-')
	for _, r := range name {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.':
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	h := fnv.New32a()
	_, _ = h.Write([]byte(name))
	fmt.Fprintf(&b, "-%08x", h.Sum32())
	return b.String()
}

// lessFold orders strings case-insensitively, falling back to byte order so
// the result is total.
func lessFold(a, b string) bool {
	la, lb := strings.ToLower(a), strings.ToLower(b)
	if la != lb {
		return la < lb
	}
	return a < b
}

// lastValue returns the last value of a query parameter. A page's filter
// form echoes its state in hidden fields and a clicked button adds its own
// value after them, so the last one is the user's latest choice.
func lastValue(v url.Values, key string) string {
	vals := v[key]
	if len(vals) == 0 {
		return ""
	}
	return strings.TrimSpace(vals[len(vals)-1])
}
