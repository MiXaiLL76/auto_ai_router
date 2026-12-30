package modeltable

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/litellmdb/queries"
	manager "github.com/mixaill76/auto_ai_router/internal/models"
)

const (
	airPriceProfileKey = "air_price_profile"
	airModelCatalogKey = "air_model_catalog"
	airOrgPolicyKey    = "air_org_policy"
	airRolloutKey      = "air_rollout"
)

// AirPriceVersion is one version of a price profile this router could
// decode: the prices it resolves to and the SHA-256 of the exact payload
// bytes they came from.
type AirPriceVersion struct {
	SHA256 string
	Prices map[string]*manager.ModelPrice
}

// AirPriceProfile is one price profile read from LiteLLM_Config: every
// version this router could decode, and which one is current.
type AirPriceProfile struct {
	CurrentVersion string
	Versions       map[string]AirPriceVersion
}

// AirModelCatalogVersion is one model-catalog version this router could
// decode: the content it resolves to, embedded so callers keep reading
// catalog.ModelAlias etc. directly, plus the SHA-256 of the exact payload
// bytes it came from -- surfaced on /health (see internal/proxy/health.go)
// so an operator can confirm the version actually installed matches what
// account-service most recently wrote, the same way AirPriceVersion.SHA256
// already does for price profiles.
type AirModelCatalogVersion struct {
	SHA256 string
	queries.AirModelCatalogPayload
}

// AirConfigRows is everything this router read from the air_* rows of
// LiteLLM_Config in one sync cycle.
//
// A row this parser cannot use -- malformed JSON, a SHA-256 that no longer
// matches its payload, a payload the strict price decoder rejects -- is
// reported in Errors and otherwise skipped, so one bad version or policy
// never blocks the rest of the sync. Applying any of this to live router
// state is a separate step; FetchAirConfig only reads and validates.
type AirConfigRows struct {
	PriceProfiles  map[string]AirPriceProfile
	ModelCatalog   map[string]AirModelCatalogVersion
	CatalogVersion string
	OrgPolicies    map[string]queries.AirOrgPolicy
	Rollout        queries.AirRollout
	// RolloutInvalid is true when an air_rollout row exists but failed to
	// decode this cycle (malformed JSON, an unknown field). Rollout is then
	// its zero value, which must not be mistaken for "no rollout configured,
	// serve off": the caller should keep whatever rollout stage it already
	// has instead of reverting it to off because of one bad sync.
	RolloutInvalid bool
	Errors         []error
}

// FetchAirConfig reads every air_* row of LiteLLM_Config in one query and
// decodes it by key. It is independent of FetchModelsForAIR: a deployment
// can sync one without the other.
func (a *ProxyModelTable) FetchAirConfig(ctx context.Context) (AirConfigRows, error) {
	conn, err := a.acquire(ctx)
	if err != nil {
		return AirConfigRows{}, err
	}
	defer conn.Release()

	rows, err := conn.Query(ctx, queries.QueryAirConfig)
	if err != nil {
		a.logger.Error("Failed to execute QueryAirConfig", "error", err)
		return AirConfigRows{}, err
	}
	defer rows.Close()

	var raw []queries.AirConfigRow
	for rows.Next() {
		var row queries.AirConfigRow
		if err := rows.Scan(&row.ParamName, &row.ParamValue); err != nil {
			a.logger.Error("Failed to scan air config row", "error", err)
			continue
		}
		raw = append(raw, row)
	}
	if err := rows.Err(); err != nil {
		a.logger.Error("Failed to read QueryAirConfig rows", "error", err)
		return AirConfigRows{}, err
	}

	// Logging is the caller's job (syncAirConfig): it is the one production
	// caller, and logging here too would print every row error and summary
	// twice per sync tick.
	return buildAirConfig(raw), nil
}

// buildAirConfig turns raw LiteLLM_Config air_* rows into AirConfigRows. It
// performs no I/O, so the whole decode -- including the SHA-256 check and
// the strict price decoder -- can be exercised against exported data, the
// same way buildAIRModels is.
func buildAirConfig(rows []queries.AirConfigRow) AirConfigRows {
	result := AirConfigRows{
		PriceProfiles: make(map[string]AirPriceProfile),
		ModelCatalog:  make(map[string]AirModelCatalogVersion),
		OrgPolicies:   make(map[string]queries.AirOrgPolicy),
	}
	profilePointers := make(map[string]string) // profile_id -> current_version, from the pointer row
	var catalogPointer string

	for _, row := range rows {
		if err := applyAirConfigRow(&result, profilePointers, &catalogPointer, row); err != nil {
			result.Errors = append(result.Errors, fmt.Errorf("%s: %w", row.ParamName, err))
		}
	}

	// A pointer naming a version that never decoded (a typo, a version that
	// failed validation, one that was never written) must not be presented
	// as current: whatever applies this later would otherwise act on a
	// version that silently doesn't exist.
	for profileID, version := range profilePointers {
		profile, ok := result.PriceProfiles[profileID]
		if !ok {
			profile = AirPriceProfile{Versions: make(map[string]AirPriceVersion)}
		}
		if _, ok := profile.Versions[version]; !ok {
			result.Errors = append(result.Errors, fmt.Errorf("air_price_profile:%s: current_version %q has no usable version row", profileID, version))
		} else {
			profile.CurrentVersion = version
		}
		result.PriceProfiles[profileID] = profile
	}
	if catalogPointer != "" {
		if _, ok := result.ModelCatalog[catalogPointer]; !ok {
			result.Errors = append(result.Errors, fmt.Errorf("air_model_catalog: current_version %q has no usable version row", catalogPointer))
		} else {
			result.CatalogVersion = catalogPointer
		}
	}

	return result
}

func applyAirConfigRow(result *AirConfigRows, profilePointers map[string]string, catalogPointer *string, row queries.AirConfigRow) error {
	switch {
	case row.ParamName == airRolloutKey:
		// Decoded into a local value first: encoding/json fills fields as it
		// goes, so unmarshaling straight into result.Rollout could leave it
		// holding part of a row that failed partway through and was
		// reported as skipped.
		var rollout queries.AirRollout
		if err := strictUnmarshal(row.ParamValue, &rollout); err != nil {
			result.RolloutInvalid = true
			return err
		}
		result.Rollout = rollout
		return nil

	case row.ParamName == airModelCatalogKey:
		var pointer queries.AirPointer
		if err := strictUnmarshal(row.ParamValue, &pointer); err != nil {
			return err
		}
		*catalogPointer = pointer.CurrentVersion
		return nil

	case strings.HasPrefix(row.ParamName, airModelCatalogKey+":"):
		version := strings.TrimPrefix(row.ParamName, airModelCatalogKey+":")
		payload, err := decodeAirVersionedCatalog(row.ParamValue)
		if err != nil {
			return err
		}
		result.ModelCatalog[version] = payload
		return nil

	case strings.HasPrefix(row.ParamName, airOrgPolicyKey+":"):
		orgID := strings.TrimPrefix(row.ParamName, airOrgPolicyKey+":")
		var policy queries.AirOrgPolicy
		if err := strictUnmarshal(row.ParamValue, &policy); err != nil {
			return err
		}
		result.OrgPolicies[orgID] = policy
		return nil

	case strings.HasPrefix(row.ParamName, airPriceProfileKey+":"):
		rest := strings.TrimPrefix(row.ParamName, airPriceProfileKey+":")
		profileID, version, hasVersion := strings.Cut(rest, ":")
		if !hasVersion {
			var pointer queries.AirPointer
			if err := strictUnmarshal(row.ParamValue, &pointer); err != nil {
				return err
			}
			profilePointers[profileID] = pointer.CurrentVersion
			return nil
		}
		decoded, err := decodeAirPriceVersion(row.ParamValue)
		if err != nil {
			return err
		}
		profile, ok := result.PriceProfiles[profileID]
		if !ok {
			profile = AirPriceProfile{Versions: make(map[string]AirPriceVersion)}
		}
		profile.Versions[version] = decoded
		result.PriceProfiles[profileID] = profile
		return nil

	default:
		return errors.New("unrecognized air_* row")
	}
}

// strictUnmarshal decodes data into v, rejecting unknown fields. A typo in a
// key, or a field this version of the router does not yet know about, must
// surface as an error: the response_cost_in_body/return_response_cost_in_body
// mismatch this would have caught immediately is exactly the failure mode a
// lenient json.Unmarshal lets through silently.
func strictUnmarshal(data json.RawMessage, v any) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	return decoder.Decode(v)
}

// decodeAirPriceVersion verifies a price-profile version's SHA-256 and runs
// its payload through the same strict decoder organization tariffs use, so
// a price read from the database never means something different than the
// same payload would mean as a config.yaml price file.
func decodeAirPriceVersion(raw json.RawMessage) (AirPriceVersion, error) {
	var versioned queries.AirVersionedPayload
	if err := json.Unmarshal(raw, &versioned); err != nil {
		return AirPriceVersion{}, fmt.Errorf("invalid version row: %w", err)
	}
	prices, sha256hex, err := manager.DecodeStrictPriceProfile([]byte(versioned.Payload), "price profile")
	if err != nil {
		return AirPriceVersion{}, err
	}
	if versioned.SHA256 != sha256hex {
		return AirPriceVersion{}, fmt.Errorf("sha256 mismatch: stored %q, computed %q", versioned.SHA256, sha256hex)
	}
	if len(prices) == 0 {
		return AirPriceVersion{}, fmt.Errorf("empty price profile")
	}
	return AirPriceVersion{SHA256: sha256hex, Prices: prices}, nil
}

// decodeAirVersionedCatalog verifies a model-catalog version's SHA-256 and
// decodes its payload. Unknown fields are rejected, the same as a price
// row: a catalog field this router doesn't know about (a typo, or one
// account-service added before the router learned to read it) must be
// reported, not silently dropped from the decoded result.
//
// client_model_ids is required. The payload is applied wholesale
// (ApplyDBModelCatalog), and a nil client_model_ids means "not configured":
// the deny-all boundary would be lifted and every backend model id would
// become routable to ordinary keys. An omitted or null field -- which in the
// DB catalog can only be a writer bug, since both routers always set it --
// is therefore rejected here, the same way a bad sha256 is: the version is
// not used and the error is reported. An explicit empty list ([]) is valid
// and stays a deny-all boundary. The two alias maps are left optional: a
// missing one just means no aliases, it cannot widen the client surface.
func decodeAirVersionedCatalog(raw json.RawMessage) (AirModelCatalogVersion, error) {
	var versioned queries.AirVersionedPayload
	if err := json.Unmarshal(raw, &versioned); err != nil {
		return AirModelCatalogVersion{}, fmt.Errorf("invalid version row: %w", err)
	}
	sum := sha256.Sum256([]byte(versioned.Payload))
	got := hex.EncodeToString(sum[:])
	if versioned.SHA256 != got {
		return AirModelCatalogVersion{}, fmt.Errorf("sha256 mismatch: stored %q, computed %q", versioned.SHA256, got)
	}
	var payload queries.AirModelCatalogPayload
	if err := strictUnmarshal(json.RawMessage(versioned.Payload), &payload); err != nil {
		return AirModelCatalogVersion{}, fmt.Errorf("invalid catalog payload: %w", err)
	}
	// A missing key and an explicit null both decode to a nil slice, while []
	// decodes to a non-nil empty slice: nil is exactly the "not configured"
	// case that would lift the boundary, and it is what must be rejected.
	if payload.ClientModelIDs == nil {
		return AirModelCatalogVersion{}, fmt.Errorf("invalid catalog payload: \"client_model_ids\" is required (use [] for deny-all)")
	}
	return AirModelCatalogVersion{SHA256: got, AirModelCatalogPayload: payload}, nil
}
