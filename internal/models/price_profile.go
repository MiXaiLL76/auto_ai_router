package models

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
)

// Price profile storage in the router's LiteLLM database (LiteLLM_Config).
//
// account-service owns the catalog's tariff profiles and projects each
// immutable version into the router database as a LiteLLM_Config row:
//
//	air_price_profile:<profile_id>:<version>  -> {"sha256":"...","payload":"<price map JSON>"}
//	air_price_profile:<profile_id>            -> {"current_version":"<version>"}
//	air_price_rollout                         -> {"mode":"off|shadow|canary|full","db_percent_bp":N,...}
//
// `payload` is the exact JSON text of the model-id -> price map; `sha256` is
// the hex SHA-256 of those bytes. The router validates the payload with the
// same strict decoder an organization tariff file goes through, verifies the
// digest, and keeps the snapshot in memory. A version that fails validation
// is skipped (the router keeps serving the last valid snapshot), never
// activated.
const (
	// PriceProfileKeyPrefix is the LiteLLM_Config param_name prefix for tariff profiles.
	PriceProfileKeyPrefix = "air_price_profile:"
	// PriceRolloutConfigKey is the LiteLLM_Config param_name of the rollout control row.
	PriceRolloutConfigKey = "air_price_rollout"
)

// PriceRollout modes.
const (
	PriceRolloutOff    = "off"
	PriceRolloutShadow = "shadow"
	PriceRolloutCanary = "canary"
	PriceRolloutFull   = "full"
)

// PriceProfileConfigRow is one LiteLLM_Config row read from the router DB.
type PriceProfileConfigRow struct {
	Name  string
	Value []byte
}

// PriceProfileVersion is one immutable tariff profile version: the validated
// price map and the digest of the exact payload bytes it was parsed from.
type PriceProfileVersion struct {
	ProfileID string
	Version   string
	SHA256    string
	Prices    map[string]*ModelPrice
}

// PriceVersionCanary switches a share of traffic of one profile to another
// version (used while rolling out a new version without moving everyone).
type PriceVersionCanary struct {
	ProfileID string `json:"profile_id"`
	Version   string `json:"version"`
	PercentBP int    `json:"percent_bp"`
}

// PriceRollout is the global source-switch control stored in LiteLLM_Config.
// The zero value is mode "off" (legacy pricing only).
type PriceRollout struct {
	Mode          string              `json:"mode"`
	DBPercentBP   int                 `json:"db_percent_bp"`
	VersionCanary *PriceVersionCanary `json:"version_canary,omitempty"`
}

// PriceProfileSnapshot is the parsed state of all profile rows in LiteLLM_Config.
type PriceProfileSnapshot struct {
	// Versions is profile_id -> version -> validated version.
	Versions map[string]map[string]*PriceProfileVersion
	// Current is profile_id -> current_version pointer.
	Current map[string]string
	// Rollout is the validated rollout control (zero value: off).
	Rollout PriceRollout
}

// PriceProfileStore holds the in-memory snapshot the router last loaded from
// its LiteLLM database. It is safe for concurrent use; the pricing path only
// reads it.
type PriceProfileStore struct {
	mu       sync.RWMutex
	snapshot PriceProfileSnapshot
}

// NewPriceProfileStore returns an empty store (mode off, no versions).
func NewPriceProfileStore() *PriceProfileStore {
	return &PriceProfileStore{}
}

// Replace swaps the whole snapshot atomically. A nil snapshot clears the store.
func (s *PriceProfileStore) Replace(snapshot *PriceProfileSnapshot) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if snapshot == nil {
		s.snapshot = PriceProfileSnapshot{}
		return
	}
	s.snapshot = *snapshot
}

// Snapshot returns a shallow copy of the current snapshot (maps are read-only
// after parsing, so sharing them is safe).
func (s *PriceProfileStore) Snapshot() PriceProfileSnapshot {
	if s == nil {
		return PriceProfileSnapshot{}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.snapshot
}

// Rollout returns the current rollout control.
func (s *PriceProfileStore) Rollout() PriceRollout {
	if s == nil {
		return PriceRollout{}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.snapshot.Rollout
}

// Version returns a loaded version of a profile, or nil when absent.
func (s *PriceProfileStore) Version(profileID, version string) *PriceProfileVersion {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.snapshot.Versions[profileID][version]
}

// CurrentVersion returns the pointed-to version of a profile, or nil when the
// profile has no pointer or the pointed version is not loaded.
func (s *PriceProfileStore) CurrentVersion(profileID string) *PriceProfileVersion {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	version := s.snapshot.Current[profileID]
	if version == "" {
		return nil
	}
	return s.snapshot.Versions[profileID][version]
}

// ParsePriceProfileConfig turns LiteLLM_Config rows into a snapshot. Invalid
// rows are skipped and reported in the returned error list; they never fail
// the whole parse, so one bad version cannot hide the rest.
func ParsePriceProfileConfig(rows []PriceProfileConfigRow) (PriceProfileSnapshot, []error) {
	snapshot := PriceProfileSnapshot{
		Versions: make(map[string]map[string]*PriceProfileVersion),
		Current:  make(map[string]string),
	}
	var errs []error
	for _, row := range rows {
		name := strings.TrimSpace(row.Name)
		if name == PriceRolloutConfigKey {
			rollout, err := parsePriceRollout(row.Value)
			if err != nil {
				errs = append(errs, fmt.Errorf("%s: %w", name, err))
				continue
			}
			snapshot.Rollout = rollout
			continue
		}
		if !strings.HasPrefix(name, PriceProfileKeyPrefix) {
			continue
		}
		rest := strings.TrimPrefix(name, PriceProfileKeyPrefix)
		profileID, version, hasVersion := strings.Cut(rest, ":")
		profileID = strings.TrimSpace(profileID)
		if profileID == "" {
			errs = append(errs, fmt.Errorf("%s: empty profile id", name))
			continue
		}
		if !hasVersion {
			current, err := parseCurrentVersionPointer(row.Value)
			if err != nil {
				errs = append(errs, fmt.Errorf("%s: %w", name, err))
				continue
			}
			snapshot.Current[profileID] = current
			continue
		}
		version = strings.TrimSpace(version)
		if version == "" || strings.Contains(version, ":") {
			errs = append(errs, fmt.Errorf("%s: invalid version %q", name, version))
			continue
		}
		parsed, err := parsePriceProfileVersion(profileID, version, row.Value)
		if err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", name, err))
			continue
		}
		if snapshot.Versions[profileID] == nil {
			snapshot.Versions[profileID] = make(map[string]*PriceProfileVersion)
		}
		snapshot.Versions[profileID][version] = parsed
	}
	// Drop pointers whose version is absent so callers never see a dangling
	// current version; the error makes the missing project visible in the log.
	for profileID, version := range snapshot.Current {
		if snapshot.Versions[profileID][version] == nil {
			delete(snapshot.Current, profileID)
			errs = append(errs, fmt.Errorf("air_price_profile:%s: current_version %q is not loaded", profileID, version))
		}
	}
	return snapshot, errs
}

type priceProfileVersionDocument struct {
	SHA256  string `json:"sha256"`
	Payload string `json:"payload"`
}

func parsePriceProfileVersion(profileID, version string, raw []byte) (*PriceProfileVersion, error) {
	var doc priceProfileVersionDocument
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&doc); err != nil {
		return nil, fmt.Errorf("decode version: %w", err)
	}
	if doc.Payload == "" {
		return nil, errors.New("empty payload")
	}
	sum := sha256.Sum256([]byte(doc.Payload))
	digest := hex.EncodeToString(sum[:])
	if doc.SHA256 != "" && !strings.EqualFold(doc.SHA256, digest) {
		return nil, fmt.Errorf("payload digest mismatch: stored %s, computed %s", doc.SHA256, digest)
	}
	prices, err := DecodeStrictPriceMap([]byte(doc.Payload))
	if err != nil {
		return nil, err
	}
	return &PriceProfileVersion{
		ProfileID: profileID,
		Version:   version,
		SHA256:    digest,
		Prices:    prices,
	}, nil
}

func parseCurrentVersionPointer(raw []byte) (string, error) {
	var doc struct {
		CurrentVersion string `json:"current_version"`
	}
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&doc); err != nil {
		return "", fmt.Errorf("decode pointer: %w", err)
	}
	version := strings.TrimSpace(doc.CurrentVersion)
	if version == "" {
		return "", errors.New("empty current_version")
	}
	return version, nil
}

func parsePriceRollout(raw []byte) (PriceRollout, error) {
	var rollout PriceRollout
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&rollout); err != nil {
		return PriceRollout{}, fmt.Errorf("decode rollout: %w", err)
	}
	if err := rollout.Validate(); err != nil {
		return PriceRollout{}, err
	}
	return rollout, nil
}

// Validate checks the rollout mode and bounds. An empty mode means "off".
func (r PriceRollout) Validate() error {
	switch r.Mode {
	case "", PriceRolloutOff, PriceRolloutShadow, PriceRolloutCanary, PriceRolloutFull:
	default:
		return fmt.Errorf("unknown rollout mode %q", r.Mode)
	}
	if r.DBPercentBP < 0 || r.DBPercentBP > 10000 {
		return fmt.Errorf("db_percent_bp out of 0..10000: %d", r.DBPercentBP)
	}
	if r.VersionCanary != nil {
		if strings.TrimSpace(r.VersionCanary.ProfileID) == "" || strings.TrimSpace(r.VersionCanary.Version) == "" {
			return errors.New("version_canary requires profile_id and version")
		}
		if r.VersionCanary.PercentBP < 0 || r.VersionCanary.PercentBP > 10000 {
			return fmt.Errorf("version_canary.percent_bp out of 0..10000: %d", r.VersionCanary.PercentBP)
		}
	}
	return nil
}

// EffectiveMode returns the rollout mode with the empty string normalized to
// "off".
func (r PriceRollout) EffectiveMode() string {
	if r.Mode == "" {
		return PriceRolloutOff
	}
	return r.Mode
}

// LogPriceProfileIssues emits one warning per invalid profile/rollout row, so
// a bad version is visible without failing the router's sync.
func LogPriceProfileIssues(logger *slog.Logger, errs []error) {
	if logger == nil {
		return
	}
	for _, err := range errs {
		logger.Warn("LiteLLM_Config price profile ignored", "error", err)
	}
}
