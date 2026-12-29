package models

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"time"
)

type priceField struct {
	index int
	value float64
}
type modelPatches map[string][]priceField
type priceOverrides map[string]map[string]modelPatches

// Compile field offsets once at load time. Only scalar cost fields are editable.
func (o *priceOverrides) UnmarshalJSON(data []byte) error {
	var groups map[string]map[string]map[string]map[string]*float64
	if err := json.Unmarshal(data, &groups); err != nil {
		return fmt.Errorf("invalid $overrides: %w", err)
	}
	if groups == nil {
		return fmt.Errorf("$overrides must be an object")
	}
	fields := map[string]int{}
	for f := range reflect.TypeFor[ModelPrice]().Fields() {
		name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
		if f.Type.Kind() == reflect.Float64 && strings.Contains(name, "cost") {
			fields[name] = f.Index[0]
		}
	}
	parsed := priceOverrides{}
	for group, owners := range groups {
		if (group != "teams" && group != "organizations" && group != "keys") || owners == nil {
			return fmt.Errorf("invalid price override group %q", group)
		}
		parsed[group] = map[string]modelPatches{}
		for owner, models := range owners {
			if owner == "" || models == nil {
				return fmt.Errorf("invalid owner in %s", group)
			}
			patches := modelPatches{}
			for model, row := range models {
				id := strings.ToLower(strings.TrimSpace(model))
				if _, dup := patches[id]; dup || id == "" || row == nil {
					return fmt.Errorf("invalid or duplicate override for model %q", model)
				}
				var patch []priceField
				for name, value := range row {
					i, ok := fields[name]
					if !ok || value == nil || *value < 0 {
						return fmt.Errorf("invalid price override for model %q field %q", model, name)
					}
					patch = append(patch, priceField{i, *value})
				}
				patches[id] = patch
			}
			parsed[group][owner] = patches
		}
	}
	*o = parsed
	return nil
}

// BillingPrices pins the registry generation and the caller's applicable patches.
type BillingPrices struct {
	fallback                   map[string]*ModelPrice
	ProfileID, Version, SHA256 string
	prices                     map[string]*ModelPrice
	layers                     [3]modelPatches
}

func (r *ModelPriceRegistry) BillingPrices(org, team, key string) *BillingPrices {
	if r == nil {
		return &BillingPrices{}
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	snapshot := r.snapshotLocked(key)
	snapshot.layers = [3]modelPatches{
		r.overrides["organizations"][org],
		r.overrides["teams"][team],
		r.overrides["keys"][key],
	}
	return &snapshot
}

// Apply patches base's cost fields with the caller's org/team/key override
// layers, in that priority order. It does not resolve a pricing_schedule -
// every production caller that needs one uses ApplyAt instead; Apply stays
// for the handful of callers (GetPriceAny's raw name-matching lookup, and
// Lookup below) with no instant to resolve one against at all.
func (b *BillingPrices) Apply(id string, base *ModelPrice) *ModelPrice {
	return b.applyOverrideLayers(id, base)
}

// applyOverrideLayers is the actual override-patching logic shared by Apply
// and ApplyAt, so a future fix to the matching order or the copy-on-write
// behavior only has to be made once.
func (b *BillingPrices) applyOverrideLayers(id string, base *ModelPrice) *ModelPrice {
	if base == nil {
		return nil
	}
	price := base
	for _, layer := range b.layers {
		if len(layer) == 0 {
			continue
		}
		for _, field := range layer[strings.ToLower(strings.TrimSpace(id))] {
			if price == base {
				copyPrice := *base
				price = &copyPrice
			}
			reflect.ValueOf(price).Elem().Field(field.index).SetFloat(field.value)
		}
	}
	return price
}

// Lookup matches the first of ids with a price row (raw key, then the
// normalised/prefix-stripped key) and applies the caller's override layers.
// It does not resolve a pricing_schedule; see LookupAt.
func (b *BillingPrices) Lookup(ids ...string) (string, *ModelPrice) {
	id, price, _, _ := b.lookup(time.Time{}, false, ids...)
	return id, price
}

// LookupAt is Lookup with the row's pricing_schedule resolved at `at` (UTC,
// "now" when zero - the same "zero means now" convention this package's
// other *At entry points already use) before the caller's override layers
// apply. The third result is the name of the schedule window that applied
// ("" without a schedule).
func (b *BillingPrices) LookupAt(at time.Time, ids ...string) (string, *ModelPrice, string) {
	id, price, window, _ := b.LookupDefaultAt(at, ids...)
	return id, price, window
}

// FileSnapshot keeps override layers pinned when the default DB tariff misses.
func (b *BillingPrices) FileSnapshot() *BillingPrices {
	if b.fallback == nil {
		return b
	}
	return &BillingPrices{prices: b.fallback, layers: b.layers}
}

// LookupDefaultAt reports whether a DB row actually supplied the price.
func (b *BillingPrices) LookupDefaultAt(at time.Time, ids ...string) (string, *ModelPrice, string, bool) {
	return b.lookup(at, true, ids...)
}

func (b *BillingPrices) lookup(at time.Time, resolveSchedule bool, ids ...string) (string, *ModelPrice, string, bool) {
	id, price, window := b.lookupRows(at, resolveSchedule, ids...)
	if price == nil && b.fallback != nil {
		id, price, window = b.FileSnapshot().lookupRows(at, resolveSchedule, ids...)
		return id, price, window, false
	}
	return id, price, window, price != nil && b.ProfileID != ""
}

func (b *BillingPrices) lookupRows(at time.Time, resolveSchedule bool, ids ...string) (string, *ModelPrice, string) {
	for _, id := range ids {
		if id == "" {
			continue
		}
		key := strings.ToLower(strings.TrimSpace(id))
		price := b.prices[key]
		if price == nil {
			key = NormalizeModelName(id)
			price = b.prices[key]
		}
		if price == nil {
			continue
		}
		if price.sourceRow != "" {
			key = price.sourceRow
		}
		if !resolveSchedule {
			return id, b.applyOverrideLayers(key, price), ""
		}
		resolved, window := price.PriceAt(resolveAtOrNow(at))
		return id, b.applyOverrideLayers(key, resolved), window
	}
	return "", nil, ""
}

// ApplyAt is Apply with the row's pricing_schedule resolved at `at` (UTC,
// "now" when zero) before the override layers apply.
func (b *BillingPrices) ApplyAt(at time.Time, id string, base *ModelPrice) (*ModelPrice, string) {
	if base == nil {
		return nil, ""
	}
	resolved, window := base.PriceAt(resolveAtOrNow(at))
	return b.applyOverrideLayers(id, resolved), window
}

// resolveAtOrNow is the "zero means now" convention every *At entry point in
// this package shares (see RequestLogContext.priceInstant and
// lookupBillingModelPriceWindowAt in internal/proxy/billing_price.go): a
// caller with no instant of its own (a test helper, or a future caller that
// forgets to set one) must resolve against the current time, not against
// time.Time{}'s zero value (year 1, which PriceAt would otherwise read as a
// literal, very early Monday 00:00).
func resolveAtOrNow(at time.Time) time.Time {
	if at.IsZero() {
		return time.Now().UTC()
	}
	return at
}
