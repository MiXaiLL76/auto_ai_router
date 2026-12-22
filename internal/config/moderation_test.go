package config

import (
	"github.com/stretchr/testify/require"
	"testing"
	"time"
)

func TestModerationConfig(t *testing.T) {
	valid := ModerationConfig{Enabled: true, ProjectID: "moderation-test", CredentialsFile: "account.json", QuestionsFile: "questions.json"}
	for _, location := range []string{"global", "us", "eu"} {
		cfg := valid
		cfg.Location = location
		require.NoError(t, cfg.validate())
		require.Contains(t, cfg.Endpoint, "/projects/moderation-test/locations/"+location+"/decisions")
		if location != "global" {
			require.Contains(t, cfg.Endpoint, "aiplatform."+location+".rep.googleapis.com")
		}
		require.Equal(t, DefaultModerationModel, cfg.Model)
		require.Equal(t, ModerationObserve, cfg.Mode)
		require.Equal(t, 90.0, cfg.ConfidenceThreshold)
		require.Equal(t, 3*time.Second, cfg.Timeout)
	}
	for _, mutate := range []func(*ModerationConfig){
		func(c *ModerationConfig) { c.ProjectID = "" }, func(c *ModerationConfig) { c.CredentialsFile = "" }, func(c *ModerationConfig) { c.QuestionsFile = "" },
		func(c *ModerationConfig) { c.Location = "us-central1" }, func(c *ModerationConfig) { c.Timeout = -time.Second },
		func(c *ModerationConfig) { c.ConfidenceThreshold = 101 }, func(c *ModerationConfig) { c.Mode = "invalid" },
		func(c *ModerationConfig) { c.Endpoint = "file:///secret" }, func(c *ModerationConfig) { c.Paths = []string{"/unknown"} },
	} {
		cfg := valid
		mutate(&cfg)
		require.Error(t, cfg.validate())
	}
	disabled := ModerationConfig{}
	require.NoError(t, disabled.validate())
	require.False(t, disabled.AppliesTo("/v1/messages"))
}

func TestChatModerationConfig(t *testing.T) {
	t.Setenv("EMPTY_MOD_KEY", "")
	cfg := ModerationConfig{Enabled: true, Provider: ModerationGuard, Endpoint: "http://vllm:8000", Model: "my-model"}
	for _, change := range []func(*ModerationConfig){
		func(c *ModerationConfig) { c.Provider = "invalid" },
		func(c *ModerationConfig) { c.Provider = ModerationChat },
		func(c *ModerationConfig) { c.Endpoint = "" },
		func(c *ModerationConfig) { c.Model = "" },
		func(c *ModerationConfig) { c.APIKey = "os.environ/EMPTY_MOD_KEY" },
		func(c *ModerationConfig) { c.ConfidenceThreshold = 90 },
		func(c *ModerationConfig) { c.QuestionsFile = "questions.json" },
	} {
		bad := cfg
		change(&bad)
		require.Error(t, bad.Validate())
	}
	require.NoError(t, cfg.Validate())
	require.Equal(t, "http://vllm:8000/v1/chat/completions", cfg.Endpoint)
}
