package models

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"time"
)

// PriceScheduleWindow is one window of a ModelPrice.PricingSchedule: the UTC
// hours (and optionally weekdays) it covers, plus the price fields that differ
// from the base row while the window is in effect.
//
// The format is the one infra's price lists already use (`pricing_schedule` in
// `infra/k8s/apps/prices/*.ts`): `name`, `start_utc`, `end_utc`, optional
// `days`, and override fields at the top level of the window object.
type PriceScheduleWindow struct {
	Name     string
	StartUTC string
	EndUTC   string
	Days     []string
	Override map[string]json.RawMessage
}

var priceScheduleWindowMeta = map[string]bool{
	"name":      true,
	"start_utc": true,
	"end_utc":   true,
	"days":      true,
}

// UnmarshalJSON decodes a window and keeps every non-metadata key as an
// override to be applied to the base price row.
func (w *PriceScheduleWindow) UnmarshalJSON(data []byte) error {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	if raw, ok := fields["name"]; ok {
		if err := json.Unmarshal(raw, &w.Name); err != nil {
			return fmt.Errorf("pricing_schedule window name: %w", err)
		}
	}
	if raw, ok := fields["start_utc"]; ok {
		if err := json.Unmarshal(raw, &w.StartUTC); err != nil {
			return fmt.Errorf("pricing_schedule window start_utc: %w", err)
		}
	}
	if raw, ok := fields["end_utc"]; ok {
		if err := json.Unmarshal(raw, &w.EndUTC); err != nil {
			return fmt.Errorf("pricing_schedule window end_utc: %w", err)
		}
	}
	if raw, ok := fields["days"]; ok {
		if err := json.Unmarshal(raw, &w.Days); err != nil {
			return fmt.Errorf("pricing_schedule window days: %w", err)
		}
	}
	w.Name = strings.TrimSpace(w.Name)
	w.StartUTC = strings.TrimSpace(w.StartUTC)
	w.EndUTC = strings.TrimSpace(w.EndUTC)
	w.Override = make(map[string]json.RawMessage)
	for key, raw := range fields {
		if priceScheduleWindowMeta[key] {
			continue
		}
		w.Override[key] = raw
	}
	return nil
}

// MarshalJSON emits the window in the same flat shape it is written in.
func (w PriceScheduleWindow) MarshalJSON() ([]byte, error) {
	fields := make(map[string]json.RawMessage, len(w.Override)+4)
	for key, raw := range w.Override {
		fields[key] = raw
	}
	name, err := json.Marshal(w.Name)
	if err != nil {
		return nil, err
	}
	fields["name"] = name
	start, err := json.Marshal(w.StartUTC)
	if err != nil {
		return nil, err
	}
	fields["start_utc"] = start
	end, err := json.Marshal(w.EndUTC)
	if err != nil {
		return nil, err
	}
	fields["end_utc"] = end
	if len(w.Days) > 0 {
		days, err := json.Marshal(w.Days)
		if err != nil {
			return nil, err
		}
		fields["days"] = days
	}
	return json.Marshal(fields)
}

var weekDays = []string{"mon", "tue", "wed", "thu", "fri", "sat", "sun"}

const weekHours = 7 * 24

// parseScheduleHour parses "HH:00" (or "HH:00:00") into an hour 0..24. Every
// boundary must be a full hour, as in infra's renderer.
func parseScheduleHour(value, where string) (int, error) {
	parts := strings.Split(value, ":")
	if len(parts) != 2 && len(parts) != 3 {
		return 0, fmt.Errorf("%s: expected HH:MM or HH:MM:SS in UTC, got %q", where, value)
	}
	for _, p := range parts[1:] {
		if p != "00" {
			return 0, fmt.Errorf("%s: a window boundary must be a full hour, got %q", where, value)
		}
	}
	hour, err := strconv.Atoi(parts[0])
	if err != nil || hour < 0 || hour > 24 || fmt.Sprintf("%02d", hour) != parts[0] {
		return 0, fmt.Errorf("%s: hour out of 00..24: %q", where, value)
	}
	return hour, nil
}

// scheduleWindowHours returns the UTC hours a window covers. `end_utc: 00:00`
// means midnight at the end of the day (24), and a start after the end wraps
// past midnight.
func scheduleWindowHours(w PriceScheduleWindow, where string) ([]int, error) {
	start, err := parseScheduleHour(w.StartUTC, where+".start_utc")
	if err != nil {
		return nil, err
	}
	rawEnd, err := parseScheduleHour(w.EndUTC, where+".end_utc")
	if err != nil {
		return nil, err
	}
	start %= 24
	end := rawEnd
	if end == 0 {
		end = 24
	}
	var hours []int
	if start < end {
		for h := start; h < end; h++ {
			hours = append(hours, h)
		}
	} else {
		for h := start; h < 24; h++ {
			hours = append(hours, h)
		}
		for h := 0; h < end; h++ {
			hours = append(hours, h)
		}
	}
	return hours, nil
}

func scheduleWindowDays(w PriceScheduleWindow, where string) ([]int, error) {
	if w.Days == nil {
		days := make([]int, len(weekDays))
		for i := range days {
			days[i] = i
		}
		return days, nil
	}
	if len(w.Days) == 0 {
		return nil, fmt.Errorf("%s.days: expected a non-empty list of weekdays; a window on every day has no days field", where)
	}
	seen := make(map[int]bool, len(w.Days))
	days := make([]int, 0, len(w.Days))
	for _, day := range w.Days {
		idx := -1
		for i, name := range weekDays {
			if day == name {
				idx = i
				break
			}
		}
		if idx < 0 {
			return nil, fmt.Errorf("%s.days: only %s are allowed (got %q)", where, strings.Join(weekDays, ", "), day)
		}
		if seen[idx] {
			return nil, fmt.Errorf("%s.days: a weekday is listed twice", where)
		}
		seen[idx] = true
		days = append(days, idx)
	}
	return days, nil
}

// preparePricingSchedule validates a row's schedule (every hour of the week
// must be covered exactly once by the windows, as infra's renderer requires)
// and precomputes the effective price row of each window.
func preparePricingSchedule(p *ModelPrice) error {
	if p == nil || len(p.PricingSchedule) == 0 {
		return nil
	}
	if p.scheduleWindows != nil {
		return nil
	}
	bySlot := make([]string, weekHours)
	seenNames := make(map[string]bool, len(p.PricingSchedule))
	for i, win := range p.PricingSchedule {
		where := fmt.Sprintf("pricing_schedule[%d]", i)
		if win.Name == "" {
			return fmt.Errorf("%s: a window needs a non-empty name", where)
		}
		if seenNames[win.Name] {
			return fmt.Errorf("%s: window %q declared more than once", where, win.Name)
		}
		seenNames[win.Name] = true
		hours, err := scheduleWindowHours(win, where)
		if err != nil {
			return err
		}
		days, err := scheduleWindowDays(win, where)
		if err != nil {
			return err
		}
		for _, day := range days {
			for _, hour := range hours {
				slot := day*24 + hour
				if bySlot[slot] != "" {
					return fmt.Errorf("pricing_schedule: %s %02d:00 covered by both %q and %q", weekDays[day], hour, bySlot[slot], win.Name)
				}
				bySlot[slot] = win.Name
			}
		}
	}
	for slot, name := range bySlot {
		if name == "" {
			return fmt.Errorf("pricing_schedule: %s %02d:00 is not covered", weekDays[slot/24], slot%24)
		}
	}
	resolved := make(map[string]*ModelPrice, len(p.PricingSchedule))
	for _, win := range p.PricingSchedule {
		price, err := resolveScheduleWindow(p, win)
		if err != nil {
			return fmt.Errorf("pricing_schedule window %q: %w", win.Name, err)
		}
		resolved[win.Name] = price
	}
	p.scheduleWindows = resolved
	p.scheduleSlots = bySlot
	return nil
}

// resolveScheduleWindow applies one window's overrides to a copy of the base
// row (without the schedule itself) through the same JSON shape the row was
// written in, so every ModelPrice field can be overridden.
func resolveScheduleWindow(base *ModelPrice, win PriceScheduleWindow) (*ModelPrice, error) {
	known := modelPriceJSONFields()
	for field := range win.Override {
		name, _, _ := strings.Cut(field, ",")
		if _, ok := known[name]; !ok || field == "pricing_schedule" {
			return nil, fmt.Errorf("unknown price field %q", field)
		}
	}
	baseCopy := *base
	baseCopy.PricingSchedule = nil
	baseCopy.scheduleWindows = nil
	baseCopy.scheduleSlots = nil
	raw, err := json.Marshal(&baseCopy)
	if err != nil {
		return nil, err
	}
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, err
	}
	for key, value := range win.Override {
		doc[key] = value
	}
	merged, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	var resolved ModelPrice
	dec := json.NewDecoder(bytes.NewReader(merged))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&resolved); err != nil {
		return nil, err
	}
	// A window's overrides are checked for known field names and JSON types
	// above, but that alone would let a window reach billing with a price
	// an ordinary strict row could never have - a negative tool charge, an
	// unsupported tool key, or malformed image-tier/request-defaults data.
	// The same semantic checks a strict row gets apply to the resolved row.
	if err := validateStrictImagePricing(doc, &resolved); err != nil {
		return nil, err
	}
	if err := validateStrictToolAndModePricing(&resolved); err != nil {
		return nil, err
	}
	return &resolved, nil
}

// scheduleWindowFor returns the name of the window covering at (UTC), or "".
// A prepared row answers from its 168-slot week table (monday first, as the
// days are listed in the format).
func scheduleWindowFor(p *ModelPrice, at time.Time) string {
	if p == nil || len(p.PricingSchedule) == 0 {
		return ""
	}
	utc := at.UTC()
	day := (int(utc.Weekday()) + 6) % 7 // Monday=0 .. Sunday=6
	hour := utc.Hour()
	if len(p.scheduleSlots) == weekHours {
		return p.scheduleSlots[day*24+hour]
	}
	for _, win := range p.PricingSchedule {
		hours, err := scheduleWindowHours(win, win.Name)
		if err != nil {
			continue
		}
		days, err := scheduleWindowDays(win, win.Name)
		if err != nil {
			continue
		}
		dayMatch, hourMatch := false, false
		for _, d := range days {
			if d == day {
				dayMatch = true
				break
			}
		}
		for _, h := range hours {
			if h == hour {
				hourMatch = true
				break
			}
		}
		if dayMatch && hourMatch {
			return win.Name
		}
	}
	return ""
}

// PriceAt returns the price row in effect at `at` (UTC) and the name of the
// pricing_schedule window that applied (empty without a schedule or when no
// window covers the instant). A row without a schedule returns itself.
func (p *ModelPrice) PriceAt(at time.Time) (*ModelPrice, string) {
	if p == nil || len(p.PricingSchedule) == 0 {
		return p, ""
	}
	window := scheduleWindowFor(p, at)
	if window == "" {
		return p, ""
	}
	if resolved := p.scheduleWindows[window]; resolved != nil {
		return resolved, window
	}
	for _, win := range p.PricingSchedule {
		if win.Name != window {
			continue
		}
		if resolved, err := resolveScheduleWindow(p, win); err == nil {
			return resolved, window
		}
		break
	}
	// The window's rates could not be resolved (an unprepared row with a
	// malformed override, reaching this ad-hoc fallback) - bill the
	// undiscounted base row, and do not report a window name for rates that
	// were never actually applied.
	return p, ""
}

// prepareLoadedPrice validates a freshly loaded row's pricing_schedule and
// precomputes its windows. A schedule that does not cover the week exactly
// once is dropped from the row (with a warning) instead of failing the whole
// price load: pricing without the schedule is the pre-schedule behavior and
// is always safer than rejecting every other model in the file.
func prepareLoadedPrice(modelName string, price *ModelPrice) *ModelPrice {
	if price == nil || len(price.PricingSchedule) == 0 {
		return price
	}
	price.scheduleWindows = nil
	price.scheduleSlots = nil
	if err := preparePricingSchedule(price); err != nil {
		slog.Warn("pricing_schedule ignored: invalid schedule",
			"model", modelName,
			"error", err,
		)
		price.PricingSchedule = nil
		return price
	}
	return price
}

// ResolveAt returns the price row in effect at `at` (UTC) and the name of the
// pricing_schedule window that applied ("" when the row has no schedule).
// Rows without a schedule return themselves unchanged.
func (r *ModelPriceRegistry) GetPriceAt(modelName string, at time.Time) (*ModelPrice, string) {
	p := r.GetPrice(modelName)
	if p == nil {
		return nil, ""
	}
	return p.PriceAt(at)
}

// GetPriceAnyAt is GetPriceAny with the pricing_schedule window resolved at
// `at` (UTC). It returns the matched candidate name, the effective price row
// and the window name that applied ("" without a schedule).
func (r *ModelPriceRegistry) GetPriceAnyAt(at time.Time, modelNames ...string) (string, *ModelPrice, string) {
	matched, price := r.GetPriceAny(modelNames...)
	if price == nil {
		return matched, nil, ""
	}
	resolved, window := price.PriceAt(at)
	return matched, resolved, window
}
