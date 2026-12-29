package models

// RealtimeSessionLimitMetadataField is the identity metadata key that
// overrides the server's per-key cap on concurrent realtime sessions
// (server.realtime_key_session_limit). It is read from the key's own
// metadata, its team's and its organization's; the first level that states a
// usable value wins (key -> team -> organization).
//
// The value is one integer:
//
//	{ "realtime_session_limit": 10 }   // cap this identity at 10 sessions
//	{ "realtime_session_limit": -1 }   // unlimited (subject to the server-wide cap)
//	{ "realtime_session_limit": 0 }    // inherit the next level / the server default
//
// A malformed value (a string, a bool, a fraction, a value below -1 or an
// absurdly large one) is ignored at that level, reported in Malformed so the
// caller can warn, and the next level is consulted. The limit is per router
// process, like every realtime session counter.
const RealtimeSessionLimitMetadataField = "realtime_session_limit"

// RealtimeSessionLimitOverride is the per-key realtime session cap read from
// the key's, team's and organization's metadata, already resolved by
// precedence.
type RealtimeSessionLimitOverride struct {
	// Value is the winning cap: positive for a cap, -1 for unlimited, 0 when
	// no level states a usable value (use the server default).
	Value int

	// Configured reports whether any level carried the field at all, even
	// if its value was malformed or zero.
	Configured bool

	// Malformed names the levels whose value could not be used. A caller that
	// can warn should: a malformed override is ignored rather than failing
	// the session.
	Malformed []string
}

// RealtimeSessionLimitOverride returns the per-key realtime session cap the
// identity's key, team and organization state, resolved key -> team ->
// organization (the first level stating a non-zero usable value wins).
func (t *TokenInfo) RealtimeSessionLimitOverride() RealtimeSessionLimitOverride {
	result := RealtimeSessionLimitOverride{}
	if t == nil {
		return result
	}
	for _, level := range []struct {
		name     string
		metadata map[string]interface{}
	}{
		{"key", t.Metadata},
		{"team", t.TeamMetadata},
		{"organization", t.OrganizationMetadata},
	} {
		value, ok := level.metadata[RealtimeSessionLimitMetadataField]
		if !ok || value == nil {
			continue
		}
		result.Configured = true
		number, ok := metadataInt(value)
		if !ok || number < -1 || number > maxCredentialOverrideValue {
			result.Malformed = append(result.Malformed, level.name)
			continue
		}
		if number == 0 {
			// 0 inherits: the next level (or the server default) decides.
			continue
		}
		result.Value = number
		return result
	}
	return result
}
