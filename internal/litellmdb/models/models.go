// Package models defines the data types shared across the LiteLLM database integration.
package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/utils"
)

// ==================== Errors ====================

var (
	// ErrModuleDisabled is returned when the module is disabled
	ErrModuleDisabled = errors.New("litellmdb: module disabled")

	// ErrTokenNotFound is returned when token doesn't exist in database
	ErrTokenNotFound = errors.New("litellmdb: token not found")

	// ErrTokenBlocked is returned when token is blocked
	ErrTokenBlocked = errors.New("litellmdb: token blocked")

	// ErrTeamBlocked is returned when the token's parent team is blocked
	ErrTeamBlocked = errors.New("litellmdb: team blocked")

	// ErrTokenExpired is returned when token has expired
	ErrTokenExpired = errors.New("litellmdb: token expired")

	// ErrBudgetExceeded is returned when spend >= max_budget. Validate returns
	// it wrapped in a *BudgetExceededError naming the level that refused, so
	// errors.Is(err, ErrBudgetExceeded) keeps matching.
	ErrBudgetExceeded = errors.New("litellmdb: budget exceeded")

	// ErrBudgetWindowUnsupported is returned when a key carries a
	// budget_limits entry AIR cannot enforce (see ParseBudgetDuration). The key
	// is refused rather than left unlimited.
	ErrBudgetWindowUnsupported = errors.New("litellmdb: budget window not supported")

	// ErrModelNotAllowed is returned when model is not in allowed list
	ErrModelNotAllowed = errors.New("litellmdb: model not allowed")

	// ErrConnectionFailed is returned when database is unavailable
	ErrConnectionFailed = errors.New("litellmdb: connection failed")

	// ErrQueueFull is returned when spend log queue is full and timeout reached
	ErrQueueFull = errors.New("litellmdb: spend log queue full - timeout reached")
)

// BudgetLevel names one level of the LiteLLM budget hierarchy. The values are
// LiteLLM's own Litellm_EntityType names for these entities.
type BudgetLevel string

const (
	BudgetLevelKey                BudgetLevel = "key"
	BudgetLevelUser               BudgetLevel = "user"
	BudgetLevelTeam               BudgetLevel = "team"
	BudgetLevelTeamMember         BudgetLevel = "team_member"
	BudgetLevelOrganization       BudgetLevel = "organization"
	BudgetLevelOrganizationMember BudgetLevel = "organization_member"
)

// Payer is who pays for and limits a key under Config.PersonalOrganizationID;
// empty while that is unset, every key as LiteLLM.
type Payer string

const (
	// PayerOwner: a key of the personal organization or of none, paid for and
	// limited by its owner's LiteLLM_UserTable row, team or no team.
	PayerOwner Payer = "owner"
	// PayerOrganization: a key of any other organization, paid for and limited
	// by that organization alone, never by its owner's user row.
	PayerOrganization Payer = "organization"
)

// UserLimited reports whether the owner's user row limits the key (budget,
// reservation, TPM and RPM): a key its owner pays for; while
// PersonalOrganizationID is unset, as LiteLLM, a key without a team.
func (t *TokenInfo) UserLimited() bool {
	switch t.Payer {
	case PayerOwner:
		return true
	case PayerOrganization:
		return false
	}
	return t.TeamID == ""
}

// BudgetExceededError is ErrBudgetExceeded together with the level whose
// budget refused, so a caller can tell the key's own limit from a limit of
// the key's holder — LiteLLM likewise raises one BudgetExceededError with a
// per-level message. Window is the budget_duration of the key's budget window
// that refused, empty for every other limit.
type BudgetExceededError struct {
	Level  BudgetLevel
	Window string
}

func (e *BudgetExceededError) Error() string {
	if e == nil || e.Level == "" {
		return ErrBudgetExceeded.Error()
	}
	if e.Window != "" {
		return ErrBudgetExceeded.Error() + " (" + string(e.Level) + " " + e.Window + ")"
	}
	return ErrBudgetExceeded.Error() + " (" + string(e.Level) + ")"
}

// Unwrap exposes ErrBudgetExceeded, so errors.Is(err, ErrBudgetExceeded)
// holds for every level.
func (e *BudgetExceededError) Unwrap() error {
	return ErrBudgetExceeded
}

// AsBudgetExceeded returns the budget refusal carried by err, and false when
// err is not one or names no level.
func AsBudgetExceeded(err error) (*BudgetExceededError, bool) {
	var budgetErr *BudgetExceededError
	if errors.As(err, &budgetErr) && budgetErr.Level != "" {
		return budgetErr, true
	}
	return nil, false
}

// ==================== Config ====================

// Config holds configuration for the litellmdb module
type Config struct {
	// Connection
	DatabaseURL string // postgresql://user:pass@host:5432/db
	MaxConns    int32  // Max connections in pool (default: 10)
	MinConns    int32  // Min connections in pool (default: 2)

	// Health check
	HealthCheckInterval time.Duration // Health check interval (default: 10s)
	ConnectTimeout      time.Duration // Connection timeout (default: 5s)

	// Auth cache
	AuthCacheTTL  time.Duration // Token cache TTL (default: 5s)
	AuthCacheSize int           // LRU cache size (default: 10000)

	// Spend logging
	LogQueueSize        int           // Queue buffer size (default: 10000)
	LogBatchSize        int           // Batch size for INSERT (default: 100)
	LogFlushInterval    time.Duration // Flush interval (default: 5s)
	LogWorkers          int           // Number of parallel queue-draining workers (default: 4)
	DisableSpendLogging bool          // Control-plane managers set this to avoid creating a writer
	// SpendUpdatesSingleRoundTrip sends a batch's counter and daily updates as one pgx batch.
	SpendUpdatesSingleRoundTrip bool

	// LogQueueFullTimeout is how long Log waits for room in a full queue; nil is 5s, 0 drops at once.
	LogQueueFullTimeout *time.Duration

	// DisableSpendLogsWrite disables writing SpendLogEntry/Daily* aggregates to
	// Postgres while leaving auth (ValidateToken) untouched (default: false).
	DisableSpendLogsWrite bool

	// IncludeTeamSpendInUserSpend controls whether team-bound events update the
	// user spend projections: cumulative LiteLLM_UserTable and
	// LiteLLM_DailyUserSpend. Nil defaults to true.
	IncludeTeamSpendInUserSpend *bool

	// PersonalOrganizationID is the organization whose keys their owner's own
	// budget pays for. Set, every key has one payer (TokenInfo.Payer).
	PersonalOrganizationID string

	// DailySpendTimezone sets the calendar day the Daily* spend tables are
	// grouped by. Nil means UTC. Stored timestamps are unaffected.
	DailySpendTimezone *time.Location
	// EnforceKeyBudgetWindows enables key budget_limits enforcement and spend
	// projection. A zero-value Config leaves the feature disabled.
	EnforceKeyBudgetWindows bool

	// BudgetTimezone and BudgetResetTime set the calendar the key budget
	// windows (budget_limits) start and end on: the timezone (nil means UTC)
	// and the time of day day, week and month windows reset at.
	BudgetTimezone  *time.Location
	BudgetResetTime time.Duration

	// EnableCostMargin loads metadata.cost_margin_config and
	// metadata.model_cost_margin_config into TokenInfo.CostMarginLayers. Off by
	// default: no margin is applied.
	EnableCostMargin bool

	// Logger
	Logger *slog.Logger
}

// DefaultLogQueueFullTimeout is how long Log waits for room in a full queue by default.
const DefaultLogQueueFullTimeout = 5 * time.Second

// DefaultConfig returns configuration with default values
func DefaultConfig() *Config {
	includeTeamSpendInUserSpend := true
	return &Config{
		MaxConns:                    10,
		MinConns:                    2,
		HealthCheckInterval:         10 * time.Second,
		ConnectTimeout:              5 * time.Second,
		AuthCacheTTL:                5 * time.Second,
		AuthCacheSize:               10000,
		LogQueueSize:                10000,
		LogBatchSize:                100,
		LogFlushInterval:            5 * time.Second,
		LogWorkers:                  4,
		IncludeTeamSpendInUserSpend: &includeTeamSpendInUserSpend,
	}
}

// ApplyDefaults applies default values to zero fields
func (c *Config) ApplyDefaults() {
	defaults := DefaultConfig()

	if c.MaxConns == 0 {
		c.MaxConns = defaults.MaxConns
	}
	if c.MinConns == 0 {
		c.MinConns = defaults.MinConns
	}
	if c.MinConns > c.MaxConns {
		c.MinConns = c.MaxConns
	}
	if c.HealthCheckInterval == 0 {
		c.HealthCheckInterval = defaults.HealthCheckInterval
	}
	if c.ConnectTimeout == 0 {
		c.ConnectTimeout = defaults.ConnectTimeout
	}
	if c.AuthCacheTTL == 0 {
		c.AuthCacheTTL = defaults.AuthCacheTTL
	}
	if c.AuthCacheSize == 0 {
		c.AuthCacheSize = defaults.AuthCacheSize
	}
	if c.LogQueueSize == 0 {
		c.LogQueueSize = defaults.LogQueueSize
	}
	if c.LogBatchSize == 0 {
		c.LogBatchSize = defaults.LogBatchSize
	}
	if c.LogFlushInterval == 0 {
		c.LogFlushInterval = defaults.LogFlushInterval
	}
	if c.LogWorkers == 0 {
		c.LogWorkers = defaults.LogWorkers
	}
	if c.IncludeTeamSpendInUserSpend == nil {
		c.IncludeTeamSpendInUserSpend = defaults.IncludeTeamSpendInUserSpend
	}
	if c.Logger == nil {
		c.Logger = slog.Default()
	}
}

// BudgetCalendar is the calendar of the key budget windows.
func (c *Config) BudgetCalendar() BudgetCalendar {
	if c == nil {
		return BudgetCalendar{}
	}
	return BudgetCalendar{Location: c.BudgetTimezone, ResetTime: c.BudgetResetTime}
}

// QueueFullTimeout is how long Log waits for room in a full queue before it drops the entry.
func (c *Config) QueueFullTimeout() time.Duration {
	if c == nil || c.LogQueueFullTimeout == nil {
		return DefaultLogQueueFullTimeout
	}
	return *c.LogQueueFullTimeout
}

// TeamSpendUpdatesUserSpend reports the configured user projection policy.
func (c *Config) TeamSpendUpdatesUserSpend() bool {
	return c == nil || c.IncludeTeamSpendInUserSpend == nil || *c.IncludeTeamSpendInUserSpend
}

// Validate checks configuration validity
func (c *Config) Validate() error {
	if c.DatabaseURL == "" {
		return errors.New("litellmdb: database_url is required")
	}
	return nil
}

// ==================== TokenInfo ====================

// TokenInfo holds information about a validated token from LiteLLM_VerificationToken
// Includes full budget hierarchy: Token → User → Team → Org → Memberships
type TokenInfo struct {
	// ==================== Token Level (embedded budget) ====================
	// Identification
	Token    string // sha256 hash of token (PRIMARY KEY)
	KeyName  string // Key name (optional)
	KeyAlias string // Key alias (optional) - user-friendly name

	// Owner references
	UserID         string   // User ID (optional)
	TeamID         string   // Team ID (optional)
	OrganizationID string   // Organization ID (optional, resolved from token or team)
	Tags           []string // Request tags from token metadata

	DirectOrganizationID       string
	DirectOrganizationDangling bool
	TeamOrganizationID         string
	TeamOrganizationDangling   bool

	// Token budget (embedded)
	Spend     float64  // Current spend
	MaxBudget *float64 // Max budget (nil = unlimited)
	TPMLimit  *int64   // Tokens per minute limit
	RPMLimit  *int64   // Requests per minute limit

	// Token budget windows (budget_limits), with the spend of the window
	// current when the token was loaded
	BudgetWindows []BudgetWindow

	// Expiration
	Expires *time.Time // Expiration date (nil = no expiration)

	// Access control
	Models        []string // Key-level allowed models (empty = all)
	AllowedRoutes []string // LiteLLM virtual-key routes (empty = unrestricted)
	UserModels    []string // Personal-user allowed models (empty = all)
	TeamModels    []string // Team-level allowed models (empty = all)
	Blocked       bool     // Is token blocked
	IsMasterKey   bool     // Internal provenance marker; never populated from a verification-token row

	// A dangling team fails closed instead of becoming an unrestricted empty scope.
	TeamDangling bool

	// ==================== User Level (embedded budget) ====================
	UserAlias     string   // User alias (optional) - user-friendly name
	UserEmail     string   // User email (optional)
	UserMaxBudget *float64 // User's personal max budget (nil = unlimited)
	UserSpend     *float64 // User's current spend
	UserTPMLimit  *int64   // User's TPM limit
	UserRPMLimit  *int64   // User's RPM limit
	// Payer pays for and limits the key (Config.PersonalOrganizationID). For
	// PayerOrganization the user fields above stay nil.
	Payer Payer

	// ==================== Team Level (embedded budget) ====================
	TeamAlias     string   // Team alias (optional) - user-friendly name
	TeamMaxBudget *float64 // Team's max budget (nil = unlimited)
	TeamSpend     *float64 // Team's current spend
	TeamBlocked   *bool    // Team is blocked
	TeamTPMLimit  *int64   // Team's TPM limit
	TeamRPMLimit  *int64   // Team's RPM limit

	// ==================== Organization Level (external budget) ====================
	OrganizationAlias string   // Organization alias (optional) - user-friendly name
	OrgSpend          *float64 // Organization's current spend
	OrgMaxBudget      *float64 // Organization's max budget from BudgetTable (nil = unlimited)
	OrgTPMLimit       *int64   // Organization's TPM limit from BudgetTable
	OrgRPMLimit       *int64   // Organization's RPM limit from BudgetTable

	// ==================== TeamMembership Level (external budget) ====================
	TeamMemberSpend     *float64 // Team member's spend within team
	TeamMemberMaxBudget *float64 // Team member's max budget from BudgetTable (nil = unlimited)
	TeamMemberTPMLimit  *int64   // Team member's TPM limit from BudgetTable
	TeamMemberRPMLimit  *int64   // Team member's RPM limit from BudgetTable
	TeamMemberModels    []string // Team member's model scope from BudgetTable (empty = inherit team)

	// ==================== OrganizationMembership Level (external budget) ====================
	OrgMemberSpend     *float64 // Org member's spend within organization
	OrgMemberMaxBudget *float64 // Org member's max budget from BudgetTable (nil = unlimited)
	OrgMemberTPMLimit  *int64   // Org member's TPM limit from BudgetTable
	OrgMemberRPMLimit  *int64   // Org member's RPM limit from BudgetTable

	// Metadata
	Metadata map[string]interface{}

	// UserMetadata, TeamMetadata and OrganizationMetadata are the key's
	// owner's, team's and organization's own metadata columns, fetched in the
	// same query as Metadata (QueryValidateTokenWithHierarchy) but kept
	// separate from the key's own. Each feature reads them explicitly where
	// it wants inheritance: e.g. scoped raw-body capture reads
	// air_raw_bodies from all four in key, user, team, organization order,
	// while air_scopes still reads only key, team and organization.
	// UserMetadata is nil when the key has no owner row.
	UserMetadata         map[string]interface{}
	TeamMetadata         map[string]interface{}
	OrganizationMetadata map[string]interface{}

	// Cost margin layers in priority order: key, then team and organization
	// (or user for a personal key) (see CostMargin)
	CostMarginLayers []CostMarginLayer
}

// ==================== Cost Margin ====================

// CostMargin is one LiteLLM cost_margin_config entry
// (https://docs.litellm.ai/docs/proxy/provider_margins).
type CostMargin struct {
	Percentage  float64 // Fraction of the base cost (0.10 = 10%)
	FixedAmount float64 // USD added per request
}

// CostMarginConfig maps a LiteLLM provider name (or "global") to its margin, or
// a model name to it in model_cost_margin_config.
type CostMarginConfig map[string]CostMargin

// CostMarginLayer is one holder's margins: cost_margin_config by provider (or
// "global") and model_cost_margin_config by model name, in the same format.
type CostMarginLayer struct {
	Providers CostMarginConfig
	Models    CostMarginConfig
}

// ParseCostMarginConfig reads a cost_margin_config or model_cost_margin_config
// value. Empty or null input yields nil.
//
// Parsing is best-effort like queries.ParseRouterSettings: the returned config
// holds every entry that could be read, and the error lists each ignored one (a
// malformed document, a value of the wrong type or a negative margin, which
// LiteLLM's admin API rejects too).
func ParseCostMarginConfig(raw []byte) (CostMarginConfig, error) {
	return parseCostMarginConfig(raw, false)
}

// ParseModelCostMarginConfig accepts exact names and unambiguous bare names.
func ParseModelCostMarginConfig(raw []byte) (CostMarginConfig, error) {
	return parseCostMarginConfig(raw, true)
}

func parseCostMarginConfig(raw []byte, byModel bool) (CostMarginConfig, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}

	var doc map[string]json.RawMessage
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("parse margin config: %w", err)
	}

	cfg := make(CostMarginConfig, len(doc))
	var errs []error
	seen := make(map[string]bool)
	for _, name := range slices.Sorted(maps.Keys(doc)) {
		value := doc[name]
		key := name
		if byModel {
			key = strings.ToLower(strings.TrimSpace(name))
			if key == "" || key == "global" || string(value) == "null" {
				errs = append(errs, fmt.Errorf("ignoring [%q]: expected a model name and a non-null margin", name))
				continue
			}
			if seen[key] {
				delete(cfg, key)
				errs = append(errs, fmt.Errorf("ignoring duplicate model margin for %q", key))
				continue
			}
			seen[key] = true
		}
		margin, err := parseCostMargin(value)
		if err != nil {
			errs = append(errs, fmt.Errorf("ignoring [%q]: %w", name, err))
			continue
		}
		cfg[key] = margin
	}
	if byModel {
		errs = append(errs, addBareModelMargins(cfg, seen)...)
	}
	return cfg, errors.Join(errs...)
}

// Exact entries keep priority. Only a single qualified entry may supply a bare fallback.
func addBareModelMargins(cfg CostMarginConfig, explicit map[string]bool) []error {
	fallbacks := make(CostMarginConfig)
	ambiguous := make(map[string]bool)
	var errs []error
	for _, key := range slices.Sorted(maps.Keys(cfg)) {
		bare := utils.NormalizeModelName(key)
		if bare == "" || bare == "global" || explicit[bare] || ambiguous[bare] {
			continue
		}
		if _, exists := fallbacks[bare]; exists {
			delete(fallbacks, bare)
			ambiguous[bare] = true
			errs = append(errs, fmt.Errorf("ambiguous bare model name %q; use a qualified name", bare))
			continue
		}
		fallbacks[bare] = cfg[key]
	}
	maps.Copy(cfg, fallbacks)
	return errs
}

// parseCostMargin reads a cost_margin_config value: a percentage or
// {"percentage": ..., "fixed_amount": ...}.
func parseCostMargin(value json.RawMessage) (CostMargin, error) {
	var margin CostMargin
	if err := json.Unmarshal(value, &margin.Percentage); err != nil {
		var obj struct {
			Percentage  float64 `json:"percentage"`
			FixedAmount float64 `json:"fixed_amount"`
		}
		if err := json.Unmarshal(value, &obj); err != nil {
			return CostMargin{}, err
		}
		margin = CostMargin(obj)
	}
	if margin.Percentage < 0 || margin.FixedAmount < 0 {
		return CostMargin{}, errors.New("margin must be non-negative")
	}
	return margin, nil
}

// CostMargin resolves the margin for a request on a provider (AIR credential
// type) to a model known by models, most specific name first. The first layer
// that has one of the models, the provider or "global" wins, in that order
// within the layer, so {"global": 0} on a key switches off a team or
// organization margin.
func (t *TokenInfo) CostMargin(provider string, models ...string) (CostMargin, bool) {
	if t == nil {
		return CostMargin{}, false
	}
	for _, layer := range t.CostMarginLayers {
		if len(layer.Models) != 0 {
			for _, model := range models {
				if margin, ok := layer.Models[strings.ToLower(strings.TrimSpace(model))]; ok {
					return margin, true
				}
				if margin, ok := layer.Models[utils.NormalizeModelName(model)]; ok {
					return margin, true
				}
			}
		}
		if margin, ok := layer.Providers[provider]; ok && provider != "" {
			return margin, true
		}
		if margin, ok := layer.Providers["global"]; ok {
			return margin, true
		}
	}
	return CostMargin{}, false
}

// LiteLLM sentinel values stored in key or user model allowlists.
const (
	AllTeamModels   = "all-team-models"
	AllProxyModels  = "all-proxy-models"
	NoDefaultModels = "no-default-models"
)

// ModelAccessScope identifies one independently enforced model allowlist.
// Applicable non-empty scopes form an intersection, matching LiteLLM's
// key -> team/member or personal-user -> project request checks.
type ModelAccessScope struct {
	Name    string
	Models  []string
	DenyAll bool
}

// ModelScopeMatcher evaluates one allowlist. Empty scopes must be treated as
// unrestricted. A custom matcher lets the routing layer apply LiteLLM's
// directional request-alias expansion without coupling DB models to routing.
type ModelScopeMatcher func(model string, allowedModels []string) bool

type ModelAccessPolicy struct {
	StrictAllTeamModelsACL bool
}

func clonePointer[T any](value *T) *T {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func cloneMetadataValue(value interface{}) interface{} {
	switch typed := value.(type) {
	case map[string]interface{}:
		cloned := make(map[string]interface{}, len(typed))
		for key, child := range typed {
			cloned[key] = cloneMetadataValue(child)
		}
		return cloned
	case []interface{}:
		cloned := make([]interface{}, len(typed))
		for index, child := range typed {
			cloned[index] = cloneMetadataValue(child)
		}
		return cloned
	case []string:
		return append([]string(nil), typed...)
	case map[string]string:
		cloned := make(map[string]string, len(typed))
		for key, child := range typed {
			cloned[key] = child
		}
		return cloned
	default:
		return value
	}
}

// Clone returns a defensive copy suitable for crossing cache or request
// boundaries. Auth data is immutable once cached; callers may mutate their
// copy without changing permissions observed by another request.
func (t *TokenInfo) Clone() *TokenInfo {
	if t == nil {
		return nil
	}
	clone := *t
	clone.Models = append([]string(nil), t.Models...)
	clone.UserModels = append([]string(nil), t.UserModels...)
	clone.TeamModels = append([]string(nil), t.TeamModels...)
	clone.TeamMemberModels = append([]string(nil), t.TeamMemberModels...)
	clone.Tags = append([]string(nil), t.Tags...)
	clone.BudgetWindows = slices.Clone(t.BudgetWindows)
	if t.Metadata != nil {
		clone.Metadata = cloneMetadataValue(t.Metadata).(map[string]interface{})
	}
	if t.UserMetadata != nil {
		clone.UserMetadata = cloneMetadataValue(t.UserMetadata).(map[string]interface{})
	}
	if t.TeamMetadata != nil {
		clone.TeamMetadata = cloneMetadataValue(t.TeamMetadata).(map[string]interface{})
	}
	if t.OrganizationMetadata != nil {
		clone.OrganizationMetadata = cloneMetadataValue(t.OrganizationMetadata).(map[string]interface{})
	}
	if t.CostMarginLayers != nil {
		clone.CostMarginLayers = make([]CostMarginLayer, len(t.CostMarginLayers))
		for i, layer := range t.CostMarginLayers {
			clone.CostMarginLayers[i] = CostMarginLayer{Providers: maps.Clone(layer.Providers), Models: maps.Clone(layer.Models)}
		}
	}

	clone.MaxBudget = clonePointer(t.MaxBudget)
	clone.TPMLimit = clonePointer(t.TPMLimit)
	clone.RPMLimit = clonePointer(t.RPMLimit)
	clone.Expires = clonePointer(t.Expires)
	clone.UserMaxBudget = clonePointer(t.UserMaxBudget)
	clone.UserSpend = clonePointer(t.UserSpend)
	clone.UserTPMLimit = clonePointer(t.UserTPMLimit)
	clone.UserRPMLimit = clonePointer(t.UserRPMLimit)
	clone.TeamMaxBudget = clonePointer(t.TeamMaxBudget)
	clone.TeamSpend = clonePointer(t.TeamSpend)
	clone.TeamBlocked = clonePointer(t.TeamBlocked)
	clone.TeamTPMLimit = clonePointer(t.TeamTPMLimit)
	clone.TeamRPMLimit = clonePointer(t.TeamRPMLimit)
	clone.OrgSpend = clonePointer(t.OrgSpend)
	clone.OrgMaxBudget = clonePointer(t.OrgMaxBudget)
	clone.OrgTPMLimit = clonePointer(t.OrgTPMLimit)
	clone.OrgRPMLimit = clonePointer(t.OrgRPMLimit)
	clone.TeamMemberSpend = clonePointer(t.TeamMemberSpend)
	clone.TeamMemberMaxBudget = clonePointer(t.TeamMemberMaxBudget)
	clone.TeamMemberTPMLimit = clonePointer(t.TeamMemberTPMLimit)
	clone.TeamMemberRPMLimit = clonePointer(t.TeamMemberRPMLimit)
	clone.OrgMemberSpend = clonePointer(t.OrgMemberSpend)
	clone.OrgMemberMaxBudget = clonePointer(t.OrgMemberMaxBudget)
	clone.OrgMemberTPMLimit = clonePointer(t.OrgMemberTPMLimit)
	clone.OrgMemberRPMLimit = clonePointer(t.OrgMemberRPMLimit)
	return &clone
}

// IsExpired checks if token has expired
func (t *TokenInfo) IsExpired() bool {
	if t.Expires == nil {
		return false
	}
	return utils.NowUTC().After(*t.Expires)
}

// IsBudgetExceeded checks if token budget is exceeded (embedded, use >=).
// Unlimited is a nil MaxBudget, never 0: with a strict > a max_budget=0 key
// passed its first request (0 > 0 is false) and only started failing once that
// request's spend had been written back to the DB.
func (t *TokenInfo) IsBudgetExceeded() bool {
	if t.MaxBudget == nil {
		return false
	}
	return t.Spend >= *t.MaxBudget
}

// ModelAccessScopes returns the independently enforced model allowlists.
func (t *TokenInfo) ModelAccessScopes() []ModelAccessScope {
	return t.ModelAccessScopesWithPolicy(ModelAccessPolicy{})
}

func (t *TokenInfo) ModelAccessScopesWithPolicy(policy ModelAccessPolicy) []ModelAccessScope {
	keyModels := t.Models
	for _, model := range t.Models {
		if model == AllTeamModels {
			if t.TeamID != "" {
				keyModels = t.TeamModels
			} else if !policy.StrictAllTeamModelsACL {
				keyModels = nil
			}
			break
		}
	}

	scopes := []ModelAccessScope{{Name: "key", Models: keyModels}}
	if t.TeamID != "" {
		if t.TeamDangling {
			scopes = append(scopes, ModelAccessScope{Name: "team", DenyAll: true})
		} else {
			scopes = append(scopes, ModelAccessScope{Name: "team", Models: t.TeamModels})
			if t.UserID != "" && len(t.TeamMemberModels) > 0 {
				scopes = append(scopes, ModelAccessScope{Name: "team_member", Models: t.TeamMemberModels})
			}
		}
	} else if t.UserID != "" {
		userScope := ModelAccessScope{Name: "user", Models: t.UserModels}
		for _, model := range t.UserModels {
			if model == NoDefaultModels {
				userScope.DenyAll = true
				break
			}
		}
		scopes = append(scopes, userScope)
	}
	return scopes
}

// exactModelScopeMatch reports whether model passes one allowlist. Besides the
// exact name and the "*" / all-proxy-models wildcards, an entry may be a regex
// (matched anchored, i.e. it must cover the whole model name): one pattern
// such as "anthropic/.*" or ".*claude-haiku.*" then includes every non-public
// naming of the model without enumerating each alias in the allowlist.
func exactModelScopeMatch(model string, allowedModels []string) bool {
	if len(allowedModels) == 0 {
		return true
	}
	for _, allowed := range allowedModels {
		if allowed == model || allowed == "*" || allowed == AllProxyModels {
			return true
		}
		if modelScopePatternMatches(allowed, model) {
			return true
		}
	}
	return false
}

// modelScopePatternMatches treats an allowlist entry containing regex
// metacharacters as an anchored pattern. Literal entries keep exact-match
// semantics, so existing allowlists behave exactly as before.
func modelScopePatternMatches(pattern, model string) bool {
	if !strings.ContainsAny(pattern, `\.^$*+?()[]{}|`) {
		return false
	}
	matched, err := regexp.MatchString("^(?:"+pattern+")$", model)
	return err == nil && matched
}

// IsModelAllowedBy checks every applicable model scope with matcher.
func (t *TokenInfo) IsModelAllowedBy(model string, matcher ModelScopeMatcher) bool {
	return t.IsModelAllowedByPolicy(model, matcher, ModelAccessPolicy{})
}

func (t *TokenInfo) IsModelAllowedByPolicy(
	model string,
	matcher ModelScopeMatcher,
	policy ModelAccessPolicy,
) bool {
	if matcher == nil {
		matcher = exactModelScopeMatch
	}
	for _, scope := range t.ModelAccessScopesWithPolicy(policy) {
		if scope.DenyAll || !matcher(model, scope.Models) {
			return false
		}
	}
	return true
}

// IsModelAllowed checks all applicable allowlists using exact IDs.
func (t *TokenInfo) IsModelAllowed(model string) bool {
	return t.IsModelAllowedBy(model, exactModelScopeMatch)
}

// IsAnyModelAllowed reports whether at least one candidate name passes every
// applicable model scope. The same provider model is often exposed under
// several route aliases (e.g. "claude-haiku-4.5" and
// "anthropic/claude-haiku-4.5" for the same credential+model); callers resolve
// the alias-equivalence group (models.Manager.GetAliasesForModel) and pass it
// here so the check isn't defeated by which spelling the client used.
func (t *TokenInfo) IsAnyModelAllowed(candidates []string) bool {
	for _, candidate := range candidates {
		if t.IsModelAllowed(candidate) {
			return true
		}
	}
	return false
}

// checkUserBudget checks user budget (embedded, use >=)
func (t *TokenInfo) checkUserBudget() bool {
	if !t.UserLimited() {
		return false
	}
	if t.UserMaxBudget == nil || t.UserSpend == nil {
		return false
	}
	return *t.UserSpend >= *t.UserMaxBudget
}

// checkTeamBudget checks team budget (embedded, use >=)
func (t *TokenInfo) checkTeamBudget() bool {
	if t.TeamMaxBudget == nil || t.TeamSpend == nil {
		return false
	}
	return *t.TeamSpend >= *t.TeamMaxBudget
}

// checkTeamMemberBudget checks team member budget (external, use >=)
func (t *TokenInfo) checkTeamMemberBudget() bool {
	if t.TeamMemberMaxBudget == nil || t.TeamMemberSpend == nil {
		return false
	}
	return *t.TeamMemberSpend >= *t.TeamMemberMaxBudget
}

// checkOrganizationBudget checks organization budget (external, use >=).
// A 0 max_budget is a real "no spend allowed" limit, not unlimited: an
// organization without a budget has no LiteLLM_BudgetTable row at all, so the
// query leaves OrgMaxBudget nil.
func (t *TokenInfo) checkOrganizationBudget() bool {
	if t.OrgMaxBudget == nil || t.OrgSpend == nil {
		return false
	}
	return *t.OrgSpend >= *t.OrgMaxBudget
}

// checkOrganizationMemberBudget checks org member budget (external, use >=)
func (t *TokenInfo) checkOrganizationMemberBudget() bool {
	if t.OrgMemberMaxBudget == nil || t.OrgMemberSpend == nil {
		return false
	}
	return *t.OrgMemberSpend >= *t.OrgMemberMaxBudget
}

// Validate checks token validity for a request with full budget hierarchy
// Order of checks (stops on first failure):
// 1. Token blocked/expired
// 2. Team blocked
// 3. Token budget
// 4. Token budget windows
// 5. Team budget
// 6. Team member budget
// 7. Organization budget
// 8. User budget (personal key only)
// 9. Organization member budget
// 10. Model allowed
func (t *TokenInfo) Validate(model string) error {
	// Check basic validity
	if t.Blocked {
		return ErrTokenBlocked
	}
	if t.IsExpired() {
		return ErrTokenExpired
	}
	if t.TeamBlocked != nil && *t.TeamBlocked {
		return ErrTeamBlocked
	}

	// Check budget hierarchy (embedded first, then external)
	if t.IsBudgetExceeded() {
		return &BudgetExceededError{Level: BudgetLevelKey}
	}
	if err := t.checkBudgetWindows(); err != nil {
		return err
	}
	if t.checkTeamBudget() {
		return &BudgetExceededError{Level: BudgetLevelTeam}
	}
	if t.checkTeamMemberBudget() {
		return &BudgetExceededError{Level: BudgetLevelTeamMember}
	}
	if t.checkOrganizationBudget() {
		return &BudgetExceededError{Level: BudgetLevelOrganization}
	}
	if t.checkUserBudget() {
		return &BudgetExceededError{Level: BudgetLevelUser}
	}
	if t.checkOrganizationMemberBudget() {
		return &BudgetExceededError{Level: BudgetLevelOrganizationMember}
	}

	// Check model access
	if model != "" && !t.IsModelAllowed(model) {
		return ErrModelNotAllowed
	}

	return nil
}

// ==================== SpendLogEntry ====================

// SpendLogEntry represents a row for LiteLLM_SpendLogs table
type SpendLogEntry struct {
	// Request identification
	RequestID           string     // UUID (PRIMARY KEY)
	AirEventID          string     // Runtime collision fallback; never persisted as a standalone column
	StartTime           time.Time  // Request start time
	EndTime             time.Time  // Request end time
	RequestDurationMS   int        // Whole request duration in milliseconds
	CompletionStartTime *time.Time // First completion token timestamp when available

	// API info
	CallType string // Path: "/v1/chat/completions", "/v1/embeddings", etc.
	APIBase  string // Base URL (our gateway)

	// Model
	Model      string // Model name
	ModelID    string // Model ID in proxy (credential.name:model_name format)
	ModelGroup string // Model group (public model_name / model_group)

	// LLM Provider
	CustomLLMProvider string // Provider type: openai, vertex-ai, anthropic, proxy

	// Session tracking
	SessionID string // Session ID from request metadata (chat_id, litellm_session_id, session_id, or request_id)

	// Tokens
	PromptTokens     int // Input tokens
	CompletionTokens int // Output tokens
	TotalTokens      int // Total tokens

	Metadata string // Metadata dict
	CacheHit string // LiteLLM-compatible cache marker
	CacheKey string // LiteLLM-compatible cache key marker

	// Cost
	Spend float64 // Request cost in USD

	// User identification
	APIKey string // sha256 hash of token
	UserID string // User ID
	TeamID string // Team ID: real team, or provider credential name when
	// credential_name_as_team_id substitutes one for attribution in spend
	// logs/Kafka/DailyTeamSpend. NOT safe to use for billing decisions.
	OrganizationID string // Organization ID
	EndUser        string // End user ID (from metadata)

	// BillingTeamID is the token's real team assignment. It is independent of
	// credential_name_as_team_id substitution in TeamID. Team and membership
	// projections use this field so synthetic attribution cannot create a team.
	BillingTeamID string

	// Payer is TokenInfo.Payer: whether LiteLLM_UserTable is charged.
	Payer Payer
	// UserIDFromHeader: UserID is the person an identity header named for an
	// ownerless key, not the key's owner. Under a Payer that user is reported,
	// never charged.
	UserIDFromHeader bool

	// Status
	Status string // "success" | "failure"

	// IP address
	RequesterIP string

	// Runtime-only observability flag; persisted inside Metadata rather than as
	// a LiteLLM_SpendLogs column.
	ComparisonEligible bool
	SkipAccounting     bool
}

// ==================== Stats ====================

// AuthCacheStats holds auth cache statistics
type AuthCacheStats struct {
	Size    int     // Current cache size
	Hits    uint64  // Cache hits
	Misses  uint64  // Cache misses
	HitRate float64 // Hit rate percentage
}

// SpendLoggerStats holds spend logger statistics
type SpendLoggerStats struct {
	QueueLen                   int           // Current input channel length
	QueueCap                   int           // Input channel capacity
	PendingEntries             int           // Accepted entries not yet resolved by the writer
	PendingAggregation         int           // Inserted batches awaiting/in daily aggregation
	DLQSize                    int           // Current dead letter queue size in batches
	Queued                     uint64        // Total queued
	Written                    uint64        // Newly inserted raw rows
	Dropped                    uint64        // Dropped (queue full - timeout reached)
	Errors                     uint64        // Write errors
	BatchesOK                  uint64        // Successful batches
	QueueFullCount             uint64        // Queue full events (timeouts)
	DLQCount                   uint64        // Batches sent to DLQ
	DLQRecovered               uint64        // Batches recovered from DLQ
	DLQOverflow                uint64        // Batches lost because DLQ was full
	Duplicates                 uint64        // Rows ignored by ON CONFLICT
	AggregationCount           uint64        // Completed aggregations
	AggregationErrors          uint64        // Aggregation errors
	PendingAggregationOverflow uint64        // Inserted batches lost before daily aggregation
	ComparisonEligible         uint64        // Newly inserted rows eligible for full comparison
	ComparisonIneligible       uint64        // Newly inserted rows excluded from full comparison
	LastAggregationTime        time.Time     // Last successful aggregation
	AggregationLag             time.Duration // Age of the oldest outstanding daily aggregation
	ComparisonWindowValid      bool          // Conservative process-lifetime transport completeness
}
