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
	ModerationObserve      ModerationMode = "observe"
	ModerationEnforce      ModerationMode = "enforce"
	DefaultModerationModel                = "gemini-decision-2"
)

type ModerationConfig struct {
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
	// Endpoint overrides the Decisions URL, for testing or an authenticated gateway.
	Endpoint string `yaml:"endpoint,omitempty"`
}

var moderationPaths = []string{"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"}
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
	c.ProjectID = strings.TrimSpace(resolveEnvString(c.ProjectID))
	c.CredentialsFile = strings.TrimSpace(resolveEnvString(c.CredentialsFile))
	c.QuestionsFile = strings.TrimSpace(resolveEnvString(c.QuestionsFile))
	c.Model = strings.TrimSpace(resolveEnvString(c.Model))
	if !googleProjectID.MatchString(c.ProjectID) {
		return fmt.Errorf("moderation.project_id is required and must be a Google Cloud project ID")
	}
	if c.CredentialsFile == "" {
		return fmt.Errorf("moderation.credentials_file is required")
	}
	if c.QuestionsFile == "" {
		return fmt.Errorf("moderation.questions_file is required")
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
	if c.ConfidenceThreshold == 0 {
		c.ConfidenceThreshold = 90
	}
	if math.IsNaN(c.ConfidenceThreshold) || math.IsInf(c.ConfidenceThreshold, 0) || c.ConfidenceThreshold <= 0 || c.ConfidenceThreshold > 100 {
		return fmt.Errorf("moderation.confidence_threshold must be greater than 0 and at most 100")
	}
	if c.Timeout < 0 {
		return fmt.Errorf("moderation.timeout must be positive")
	}
	if c.Timeout == 0 {
		c.Timeout = 3 * time.Second
	}
	for _, path := range c.Paths {
		if !slices.Contains(moderationPaths, path) {
			return fmt.Errorf("moderation.paths contains unsupported path %q", path)
		}
	}
	c.Endpoint = strings.TrimSpace(resolveEnvString(c.Endpoint))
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
	return nil
}
