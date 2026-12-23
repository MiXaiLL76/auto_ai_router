package modeltable

import (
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
	ModelCatalog   map[string]queries.AirModelCatalogPayload
	CatalogVersion string
	OrgPolicies    map[string]queries.AirOrgPolicy
	Rollout        queries.AirRollout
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

	result := buildAirConfig(raw)
	for _, rowErr := range result.Errors {
		a.logger.Warn("Air config: ignoring a row", "error", rowErr)
	}
	a.logger.Debug("Air config fetched",
		"price_profiles", len(result.PriceProfiles),
		"model_catalog_versions", len(result.ModelCatalog),
		"catalog_version", result.CatalogVersion,
		"org_policies", len(result.OrgPolicies),
		"errors", len(result.Errors),
	)
	return result, nil
}

// buildAirConfig turns raw LiteLLM_Config air_* rows into AirConfigRows. It
// performs no I/O, so the whole decode -- including the SHA-256 check and
// the strict price decoder -- can be exercised against exported data, the
// same way buildAIRModels is.
func buildAirConfig(rows []queries.AirConfigRow) AirConfigRows {
	result := AirConfigRows{
		PriceProfiles: make(map[string]AirPriceProfile),
		ModelCatalog:  make(map[string]queries.AirModelCatalogPayload),
		OrgPolicies:   make(map[string]queries.AirOrgPolicy),
	}
	profileVersionPointers := make(map[string]string)

	for _, row := range rows {
		if err := applyAirConfigRow(&result, profileVersionPointers, row); err != nil {
			result.Errors = append(result.Errors, fmt.Errorf("%s: %w", row.ParamName, err))
		}
	}

	for profileID, version := range profileVersionPointers {
		profile := result.PriceProfiles[profileID]
		profile.CurrentVersion = version
		result.PriceProfiles[profileID] = profile
	}

	return result
}

func applyAirConfigRow(result *AirConfigRows, profilePointers map[string]string, row queries.AirConfigRow) error {
	switch {
	case row.ParamName == airRolloutKey:
		return json.Unmarshal(row.ParamValue, &result.Rollout)

	case row.ParamName == airModelCatalogKey:
		var pointer queries.AirPointer
		if err := json.Unmarshal(row.ParamValue, &pointer); err != nil {
			return err
		}
		result.CatalogVersion = pointer.CurrentVersion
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
		if err := json.Unmarshal(row.ParamValue, &policy); err != nil {
			return err
		}
		result.OrgPolicies[orgID] = policy
		return nil

	case strings.HasPrefix(row.ParamName, airPriceProfileKey+":"):
		rest := strings.TrimPrefix(row.ParamName, airPriceProfileKey+":")
		profileID, version, hasVersion := strings.Cut(rest, ":")
		if !hasVersion {
			var pointer queries.AirPointer
			if err := json.Unmarshal(row.ParamValue, &pointer); err != nil {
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

// decodeAirPriceVersion verifies a price-profile version's SHA-256 and runs
// its payload through the same strict decoder organization tariffs use, so
// a price read from the database never means something different than the
// same payload would mean as a config.yaml price file.
func decodeAirPriceVersion(raw json.RawMessage) (AirPriceVersion, error) {
	var versioned queries.AirVersionedPayload
	if err := json.Unmarshal(raw, &versioned); err != nil {
		return AirPriceVersion{}, fmt.Errorf("invalid version row: %w", err)
	}
	prices, sha256hex, err := manager.DecodeStrictPriceProfile([]byte(versioned.Payload))
	if err != nil {
		return AirPriceVersion{}, err
	}
	if versioned.SHA256 != sha256hex {
		return AirPriceVersion{}, fmt.Errorf("sha256 mismatch: stored %q, computed %q", versioned.SHA256, sha256hex)
	}
	return AirPriceVersion{SHA256: sha256hex, Prices: prices}, nil
}

// decodeAirVersionedCatalog verifies a model-catalog version's SHA-256 and
// decodes its payload. Unlike price rows, the catalog shape is not yet load
// bearing anywhere in the router, so this stays a plain decode rather than
// a strict one; tightening it is for whatever applies it to live state.
func decodeAirVersionedCatalog(raw json.RawMessage) (queries.AirModelCatalogPayload, error) {
	var versioned queries.AirVersionedPayload
	if err := json.Unmarshal(raw, &versioned); err != nil {
		return queries.AirModelCatalogPayload{}, fmt.Errorf("invalid version row: %w", err)
	}
	sum := sha256.Sum256([]byte(versioned.Payload))
	if got := hex.EncodeToString(sum[:]); versioned.SHA256 != got {
		return queries.AirModelCatalogPayload{}, fmt.Errorf("sha256 mismatch: stored %q, computed %q", versioned.SHA256, got)
	}
	var payload queries.AirModelCatalogPayload
	if err := json.Unmarshal([]byte(versioned.Payload), &payload); err != nil {
		return queries.AirModelCatalogPayload{}, fmt.Errorf("invalid catalog payload: %w", err)
	}
	return payload, nil
}
