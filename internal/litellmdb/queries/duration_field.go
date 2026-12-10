package queries

import (
	"bytes"
	"encoding/json"
)

// DurationField is a budget value exactly as the contract's own doc states it
// (docs/litellm-integration/litellm_db.md: "budgets, `"15s"` or seconds") - a quoted duration/seconds
// string ("15s", "15") or a bare JSON number (15), both meant to reach config.ParseDurationOrSeconds
// unchanged (it already accepts either shape as text).
//
// Before this type, every one of these fields was a plain *string, so a row that held the number 15
// instead of the string "15" failed json.Unmarshal for that one field - and because pgx's jsonb decode
// surfaces a row's unmarshal error through rows.Err() rather than that row's own Scan (queryModels'
// per-row `continue` never saw it), one mistyped timeout on one deployment discarded every DB model for
// the whole sync: the router started without any of them, and a later sync kept the last good snapshot
// instead of picking up anything new. Accepting both shapes - and, failing that, leaving the field unset
// rather than returning an error - keeps a single bad value field-scoped, the same rule every value's
// *own* parse failure already gets one line down in applyAirModelParams/applyAirCredentialInfo.
type DurationField string

// UnmarshalJSON accepts a JSON string, a JSON number, or null/absent; any other shape (an object, an
// array, a bool) leaves the field at its zero value instead of failing - this type's whole point is that
// no shape ever aborts the row.
func (d *DurationField) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err == nil {
			*d = DurationField(s)
		}
		return nil
	}
	var num json.Number
	if err := json.Unmarshal(trimmed, &num); err == nil {
		*d = DurationField(num.String())
	}
	return nil
}
