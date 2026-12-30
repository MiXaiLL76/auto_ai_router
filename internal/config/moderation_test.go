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
		func(c *ModerationConfig) { c.Providers = []string{"unknown-provider"} },
	} {
		cfg := valid
		mutate(&cfg)
		require.Error(t, cfg.validate())
	}
	disabled := ModerationConfig{}
	require.NoError(t, disabled.validate())
	require.False(t, disabled.AppliesTo("/v1/messages"))
}

// An image generation is screened like any other request that carries its text
// in `prompt`; an image edit is not, because its multipart body is not parsed
// into moderation input. Both are stated here so neither changes by accident.
func TestModerationAppliesToImagePaths(t *testing.T) {
	cfg := ModerationConfig{Enabled: true, ProjectID: "moderation-test", CredentialsFile: "account.json", QuestionsFile: "questions.json"}
	require.NoError(t, cfg.validate())
	require.True(t, cfg.AppliesTo("/v1/images/generations"))
	require.False(t, cfg.AppliesTo("/v1/images/edits"))

	// `paths` still only narrows the supported set, and an unsupported path is
	// refused rather than silently ignored.
	narrowed := cfg
	narrowed.Paths = []string{"/v1/chat/completions"}
	require.NoError(t, narrowed.validate())
	require.False(t, narrowed.AppliesTo("/v1/images/generations"))

	images := cfg
	images.Paths = []string{"/v1/images/generations"}
	require.NoError(t, images.validate())
	require.True(t, images.AppliesTo("/v1/images/generations"))
	require.False(t, images.AppliesTo("/v1/chat/completions"))

	edits := cfg
	edits.Paths = []string{"/v1/images/edits"}
	require.Error(t, edits.validate())
}

func TestModerationConfigProviders(t *testing.T) {
	valid := ModerationConfig{Enabled: true, ProjectID: "moderation-test", CredentialsFile: "account.json", QuestionsFile: "questions.json"}

	cfg := valid
	cfg.Providers = []string{"Anthropic", " VERTEX-ai ", "comet-api"}
	require.NoError(t, cfg.validate())
	require.Equal(t, []string{"anthropic", "vertex-ai", "cometapi"}, cfg.Providers, "entries are normalized to their canonical ProviderType spelling")

	cfg = valid
	cfg.Providers = []string{"google"}
	require.NoError(t, cfg.validate())
	require.Equal(t, []string{"google"}, cfg.Providers, "the google alias is kept as-is, not expanded")

	cfg = valid
	cfg.Providers = []string{"not-a-real-provider"}
	require.ErrorContains(t, cfg.validate(), `unknown provider type "not-a-real-provider"`)
}

func TestModerationConfigMatchesProvider(t *testing.T) {
	empty := ModerationConfig{}
	require.True(t, empty.MatchesProvider(ProviderTypeOpenAI), "no Providers configured means every provider is in scope")

	cfg := ModerationConfig{Providers: []string{"anthropic", "google"}}
	require.True(t, cfg.MatchesProvider(ProviderTypeAnthropic))
	require.True(t, cfg.MatchesProvider(ProviderTypeVertexAI), "the google alias matches vertex-ai")
	require.True(t, cfg.MatchesProvider(ProviderTypeGemini), "the google alias matches gemini")
	require.False(t, cfg.MatchesProvider(ProviderTypeOpenAI))
	require.False(t, cfg.MatchesProvider(ProviderTypeBedrock), "bedrock is not implicitly anthropic even though it can serve Claude models")
}

func TestChatModerationConfig(t *testing.T) {
	t.Setenv("EMPTY_MOD_KEY", "")
	t.Setenv("MOD_PROXY", "http://proxy:3128")
	cfg := ModerationConfig{Enabled: true, Provider: ModerationGuard, Endpoint: "http://vllm:8000", Model: "my-model", ProxyURL: "os.environ/MOD_PROXY"}
	for _, change := range []func(*ModerationConfig){
		func(c *ModerationConfig) { c.Provider = "invalid" },
		func(c *ModerationConfig) { c.Provider = ModerationChat },
		func(c *ModerationConfig) { c.Endpoint = "" },
		func(c *ModerationConfig) { c.Model = "" },
		func(c *ModerationConfig) { c.APIKey = "os.environ/EMPTY_MOD_KEY" },
		func(c *ModerationConfig) { c.ConfidenceThreshold = 90 },
		func(c *ModerationConfig) { c.QuestionsFile = "questions.json" },
		func(c *ModerationConfig) { c.ProxyURL = "ftp://proxy:3128" },
	} {
		bad := cfg
		change(&bad)
		require.Error(t, bad.Validate())
	}
	require.NoError(t, cfg.Validate())
	require.Equal(t, "http://vllm:8000/v1/chat/completions", cfg.Endpoint)
	require.Equal(t, "http://proxy:3128", cfg.ProxyURL)
}

func TestModerationFallbackProxyURLValidation(t *testing.T) {
	valid := ModerationConfig{Enabled: true, ProjectID: "moderation-test", CredentialsFile: "account.json", QuestionsFile: "questions.json"}
	cfg := valid
	cfg.Fallback = []ModerationBackendConfig{{Provider: ModerationChat, Endpoint: "http://vllm:8000", Model: "m", QuestionsFile: "questions.json", ProxyURL: "http://egress:3128"}}
	require.NoError(t, cfg.Validate())
	require.Equal(t, "http://egress:3128", cfg.Fallback[0].ProxyURL)

	cfg = valid
	cfg.Fallback = []ModerationBackendConfig{{Provider: ModerationChat, Endpoint: "http://vllm:8000", Model: "m", QuestionsFile: "questions.json", ProxyURL: "egress:3128"}}
	require.ErrorContains(t, cfg.Validate(), "moderation.fallback[0]: moderation.proxy_url")
}
