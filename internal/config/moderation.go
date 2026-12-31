package config

import (
	"fmt"
	"math"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"time"
)

type ModerationMode string

const (
	ModerationGoogle                      = "google_decisions"
	ModerationChat                        = "openai_compatible"
	ModerationGuard                       = "qwen3_guard"
	ModerationObserve      ModerationMode = "observe"
	ModerationEnforce      ModerationMode = "enforce"
	DefaultModerationModel                = "gemini-decision-2"
)

type ModerationConfig struct {
	Provider            string         `yaml:"provider,omitempty"`
	APIKey              string         `yaml:"api_key,omitempty" json:"-"`
	BlockControversial  bool           `yaml:"block_controversial,omitempty"`
	Enabled             bool           `yaml:"enabled"`
	Mode                ModerationMode `yaml:"mode,omitempty"`
	CaptureResponseText bool           `yaml:"capture_response_text,omitempty"`
	ProjectID           string         `yaml:"project_id,omitempty"`
	Location            string         `yaml:"location,omitempty"`
	Model               string         `yaml:"model,omitempty"`
	CredentialsFile     string         `yaml:"credentials_file,omitempty"`
	QuestionsFile       string         `yaml:"questions_file,omitempty"`
	ConfidenceThreshold float64        `yaml:"confidence_threshold,omitempty"`
	Timeout             time.Duration  `yaml:"timeout,omitempty"`
	Paths               []string       `yaml:"paths,omitempty"`
	// Endpoint is the full Decisions URL or chat completions URL.
	Endpoint string `yaml:"endpoint,omitempty"`
	// ProxyURL routes the classifier's HTTP call (and, for Google Decisions,
	// the OAuth token fetch) through an HTTP/SOCKS proxy. When empty the
	// client keeps honoring HTTPS_PROXY/NO_PROXY through ProxyFromEnvironment.
	ProxyURL string `yaml:"proxy_url,omitempty"`
	// Fallback backends are tried in order, each only once every backend
	// before it (the fields above, then each prior entry) has returned a
	// classifier failure, not a real verdict: a healthy backend's allow,
	// block or no_input is final, whichever position answered it.
	Fallback []ModerationBackendConfig `yaml:"fallback,omitempty"`
	// Providers restricts moderation to requests whose target model routes
	// through at least one credential of a listed type -- an operator who
	// only needs coverage for, say, Anthropic and Google traffic should not
	// pay the classifier call (or the false-positive risk) for every other
	// model too. Each entry is a ProviderType ("anthropic", "vertex-ai",
	// "gemini", ...) or the alias "google", which matches both of Google's
	// provider types the same way IsGoogleGeminiProvider does elsewhere.
	// Empty means every model is in scope, same as today.
	Providers []string `yaml:"providers,omitempty"`
}

// googleProviderAlias is accepted in moderation.providers as shorthand for
// every ProviderType IsGoogleGeminiProvider recognizes (vertex-ai, gemini):
// an operator writing "google" should not have to know the router models
// Vertex AI and the direct Gemini API as two distinct provider types.
const googleProviderAlias = "google"

// MatchesProvider reports whether providerType is in scope for moderation:
// unconditionally when Providers is empty (no restriction configured), by
// exact match otherwise, with "google" matching either of Google's own
// provider types.
func (c ModerationConfig) MatchesProvider(providerType ProviderType) bool {
	if len(c.Providers) == 0 {
		return true
	}
	for _, allowed := range c.Providers {
		if allowed == googleProviderAlias {
			if IsGoogleGeminiProvider(string(providerType)) {
				return true
			}
			continue
		}
		if ProviderType(allowed) == providerType {
			return true
		}
	}
	return false
}

// ModerationBackendConfig is one classifier in the fallback chain: the same
// provider/model/credential fields as ModerationConfig's own, minus the
// concerns that apply to the whole chain rather than to one backend (Enabled,
// Mode, Paths, CaptureResponseText).
type ModerationBackendConfig struct {
	Provider            string        `yaml:"provider,omitempty"`
	APIKey              string        `yaml:"api_key,omitempty" json:"-"`
	BlockControversial  bool          `yaml:"block_controversial,omitempty"`
	ProjectID           string        `yaml:"project_id,omitempty"`
	Location            string        `yaml:"location,omitempty"`
	Model               string        `yaml:"model,omitempty"`
	CredentialsFile     string        `yaml:"credentials_file,omitempty"`
	QuestionsFile       string        `yaml:"questions_file,omitempty"`
	ConfidenceThreshold float64       `yaml:"confidence_threshold,omitempty"`
	Timeout             time.Duration `yaml:"timeout,omitempty"`
	Endpoint            string        `yaml:"endpoint,omitempty"`
	ProxyURL            string        `yaml:"proxy_url,omitempty"`
}

// The paths moderation can screen. /v1/images/generations carries its request in
// `prompt`, the same field /v1/completions uses, so the existing extraction reads
// it (internal/moderation/input.go). /v1/images/edits is absent on purpose: its
// body is multipart/form-data, which that extraction does not parse -- screening
// it needs the multipart prompt and image plumbed through first.
var moderationPaths = []string{"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/images/generations"}
var googleProjectID = regexp.MustCompile(`^[a-z][a-z0-9-]*[a-z0-9]$`)

func (c ModerationConfig) AppliesTo(path string) bool {
	if path == "/v1/responses/compact" {
		path = "/v1/responses"
	}
	return c.Enabled && slices.Contains(moderationPaths, path) && (len(c.Paths) == 0 || slices.Contains(c.Paths, path))
}

// Validate applies the same defaults for config loading and direct client construction.
func (c *ModerationConfig) Validate() error { return c.validate() }

func (c *ModerationConfig) validate() error {
	if c.Mode == "" {
		c.Mode = ModerationObserve
	}
	if c.Mode != ModerationObserve && c.Mode != ModerationEnforce {
		return fmt.Errorf("moderation.mode must be observe or enforce")
	}
	if !c.Enabled {
		return nil
	}
	// The primary backend validates with exactly the rules a fallback entry
	// does: same defaults (provider, model, endpoint, timeout, threshold),
	// same required fields per provider.
	backend := c.backend()
	if err := backend.validate(); err != nil {
		return err
	}
	c.setBackend(backend)
	for i := range c.Fallback {
		if err := c.Fallback[i].validate(); err != nil {
			return fmt.Errorf("moderation.fallback[%d]: %w", i, err)
		}
	}
	for _, path := range c.Paths {
		if !slices.Contains(moderationPaths, path) {
			return fmt.Errorf("moderation.paths contains unsupported path %q", path)
		}
	}
	for i, provider := range c.Providers {
		provider = strings.ToLower(strings.TrimSpace(provider))
		if provider == googleProviderAlias {
			c.Providers[i] = provider
			continue
		}
		normalized := normalizeProviderType(provider)
		if !normalized.IsValid() {
			return fmt.Errorf("moderation.providers contains unknown provider type %q", provider)
		}
		// Store the canonical spelling: MatchesProvider compares it directly
		// against a credential's own ProviderType, so an alias accepted here
		// ("comet-api") must become the same string that type uses
		// ("cometapi") or it would never match.
		c.Providers[i] = string(normalized)
	}
	return nil
}

func (c *ModerationConfig) backend() ModerationBackendConfig {
	return ModerationBackendConfig{
		Provider: c.Provider, APIKey: c.APIKey, BlockControversial: c.BlockControversial,
		ProjectID: c.ProjectID, Location: c.Location, Model: c.Model,
		CredentialsFile: c.CredentialsFile, QuestionsFile: c.QuestionsFile,
		ConfidenceThreshold: c.ConfidenceThreshold, Timeout: c.Timeout, Endpoint: c.Endpoint,
		ProxyURL: c.ProxyURL,
	}
}

func (c *ModerationConfig) setBackend(b ModerationBackendConfig) {
	c.Provider, c.APIKey, c.BlockControversial = b.Provider, b.APIKey, b.BlockControversial
	c.ProjectID, c.Location, c.Model = b.ProjectID, b.Location, b.Model
	c.CredentialsFile, c.QuestionsFile = b.CredentialsFile, b.QuestionsFile
	c.ConfidenceThreshold, c.Timeout, c.Endpoint = b.ConfidenceThreshold, b.Timeout, b.Endpoint
	c.ProxyURL = b.ProxyURL
}

// WithBackend returns a copy of c for one backend of the fallback chain: b's
// fields in place of c's own, c's chain-wide fields (Mode, Paths,
// CaptureResponseText, Enabled) unchanged, and no Fallback of its own --
// building the chain is New's job, not any one backend's.
func (c ModerationConfig) WithBackend(b ModerationBackendConfig) ModerationConfig {
	out := c
	out.setBackend(b)
	out.Fallback = nil
	return out
}

func (c *ModerationBackendConfig) validate() error {
	c.ProjectID = strings.TrimSpace(resolveEnvString(c.ProjectID))
	c.CredentialsFile = strings.TrimSpace(resolveEnvString(c.CredentialsFile))
	c.QuestionsFile = strings.TrimSpace(resolveEnvString(c.QuestionsFile))
	c.Model = strings.TrimSpace(resolveEnvString(c.Model))
	c.Provider = strings.TrimSpace(resolveEnvString(c.Provider))
	if c.Provider == "" {
		c.Provider = ModerationGoogle
	}
	c.Endpoint = strings.TrimSpace(resolveEnvString(c.Endpoint))
	c.ProxyURL = strings.TrimSpace(resolveEnvString(c.ProxyURL))
	switch c.Provider {
	case ModerationGoogle:
		if c.APIKey != "" {
			return fmt.Errorf("moderation.api_key requires a chat provider")
		}
		if !googleProjectID.MatchString(c.ProjectID) {
			return fmt.Errorf("moderation.project_id is required and must be a Google Cloud project ID")
		}
		if c.CredentialsFile == "" {
			return fmt.Errorf("moderation.credentials_file is required")
		}
		if c.Location == "" {
			c.Location = "global"
		}
		if !slices.Contains([]string{"global", "us", "eu"}, c.Location) {
			return fmt.Errorf("moderation.location must be global, us or eu")
		}
		if c.Model == "" {
			c.Model = DefaultModerationModel
		}

	case ModerationChat, ModerationGuard:
		if c.Endpoint == "" || c.Model == "" {
			return fmt.Errorf("chat moderation requires endpoint and model")
		}
		if c.APIKey != "" {
			c.APIKey = strings.TrimSpace(resolveEnvString(c.APIKey))
			if c.APIKey == "" {
				return fmt.Errorf("moderation.api_key is configured but empty")
			}
		}
		u, err := url.Parse(c.Endpoint)
		if err == nil && (u.Path == "" || u.Path == "/" || strings.HasSuffix(strings.TrimRight(u.Path, "/"), "/v1")) {
			u.Path = strings.TrimRight(u.Path, "/")
			if u.Path == "" {
				u.Path = "/v1"
			}
			u.Path += "/chat/completions"
			c.Endpoint = u.String()
		}
	default:
		return fmt.Errorf("unknown moderation.provider %q", c.Provider)
	}
	if c.Provider == ModerationGuard {
		if c.QuestionsFile != "" || c.ConfidenceThreshold != 0 {
			return fmt.Errorf("qwen3_guard uses labels, omit questions_file and confidence_threshold")
		}
	} else {
		if c.BlockControversial {
			return fmt.Errorf("block_controversial requires qwen3_guard")
		}
		if c.QuestionsFile == "" {
			return fmt.Errorf("moderation.questions_file is required")
		}
		if c.ConfidenceThreshold == 0 {
			c.ConfidenceThreshold = 90
		}
		if math.IsNaN(c.ConfidenceThreshold) || math.IsInf(c.ConfidenceThreshold, 0) || c.ConfidenceThreshold <= 0 || c.ConfidenceThreshold > 100 {
			return fmt.Errorf("moderation.confidence_threshold must be greater than 0 and at most 100")
		}
	}
	if c.Timeout < 0 {
		return fmt.Errorf("moderation.timeout must be positive")
	}
	if c.Timeout == 0 {
		c.Timeout = 3 * time.Second
	}
	if c.Endpoint == "" {
		host := "aiplatform.googleapis.com"
		if c.Location != "global" {
			host = "aiplatform." + c.Location + ".rep.googleapis.com"
		}
		c.Endpoint = "https://" + host + "/v1beta1/projects/" + c.ProjectID + "/locations/" + c.Location + "/decisions"
	}
	u, err := url.Parse(c.Endpoint)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil || u.Fragment != "" {
		return fmt.Errorf("moderation.endpoint must be an absolute HTTP or HTTPS URL without user info or fragment")
	}
	if _, err := ParseProxyURL(c.ProxyURL); err != nil {
		return fmt.Errorf("moderation.proxy_url: %w", err)
	}
	return nil
}
