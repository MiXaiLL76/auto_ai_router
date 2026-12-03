package config

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// TestModelRPMConfig_LatencyBudget pins the parsing rules of the latency SLA
// knobs: durations accept a Go duration or bare (possibly fractional) seconds.
func TestModelRPMConfig_LatencyBudget(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		want time.Duration
	}{
		{"commit duration", "name: ds\ncommit_deadline: 1.2s\n", 1200 * time.Millisecond},
		{"commit bare seconds", "name: ds\ncommit_deadline: 1.2\n", 1200 * time.Millisecond},
		{"commit milliseconds", "name: ds\ncommit_deadline: 900ms\n", 900 * time.Millisecond},
		{"commit opt-out", "name: ds\ncommit_deadline: -1s\n", -time.Second},
		{"reserve seconds", "name: ds\nattempt_reserve: 0.5\n", 500 * time.Millisecond},
		{"unset", "name: ds\n", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var model ModelRPMConfig
			require.NoError(t, yaml.Unmarshal([]byte(tc.yaml), &model))
			if tc.name == "reserve seconds" {
				assert.Equal(t, tc.want, model.AttemptReserve)
				return
			}
			assert.Equal(t, tc.want, model.CommitDeadline)
		})
	}
}

func TestModelRPMConfig_LatencyBudget_Invalid(t *testing.T) {
	var model ModelRPMConfig
	err := yaml.Unmarshal([]byte("name: ds\ncommit_deadline: soon\n"), &model)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "commit_deadline for model 'ds'")
}

// TestLoad_LatencyBudget_Levels covers all three layers in one document and
// checks that expansion carries the model value into Config.Models with the
// serving credential attached.
func TestLoad_LatencyBudget_Levels(t *testing.T) {
	var cfg Config
	require.NoError(t, yaml.Unmarshal([]byte(`
server:
  port: 8080
  master_key: test-key
  request_timeout: 30s
  commit_deadline: 2
  attempt_reserve: 0.5
credentials:
  - name: ali
    type: openai
    base_url: https://api.example.com
    api_key: test-key
    rpm: 100
    commit_deadline: 1.5s
    models:
      - name: deepseek-flash
        rpm: 100
        commit_deadline: 1.2
        attempt_reserve: 0.4
models:
  - name: sibling
    credential: ali
    rpm: 100
    commit_deadline: 1.8
`), &cfg))

	assert.Equal(t, 2*time.Second, cfg.Server.CommitDeadline)
	assert.Equal(t, 500*time.Millisecond, cfg.Server.AttemptReserve)

	require.Len(t, cfg.Credentials, 1)
	assert.Equal(t, 1500*time.Millisecond, cfg.Credentials[0].CommitDeadline)

	cfg.expandCredentialModels()
	byName := make(map[string]ModelRPMConfig, len(cfg.Models))
	for _, model := range cfg.Models {
		byName[model.Name] = model
	}
	deepseek := byName["deepseek-flash"]
	assert.Equal(t, 1200*time.Millisecond, deepseek.CommitDeadline)
	assert.Equal(t, 400*time.Millisecond, deepseek.AttemptReserve)

	sibling := byName["sibling"]
	assert.Equal(t, 1800*time.Millisecond, sibling.CommitDeadline)
}

// TestValidateLatencyBudget pins the cross-field rules: each budget is a
// positive opt-in (with -1s as the canonical opt-out), commit_deadline cannot
// exceed request_timeout, attempt_reserve may be set independently, and when
// both are set at the same level the reserve must stay below the commit budget
// so a first attempt always has room to run.
func TestValidateLatencyBudget(t *testing.T) {
	t.Run("valid", func(t *testing.T) {
		require.NoError(t, validateLatencyBudget("m", 2*time.Second, 500*time.Millisecond, 30*time.Second))
	})
	t.Run("zero is allowed", func(t *testing.T) {
		require.NoError(t, validateLatencyBudget("m", 0, 0, 30*time.Second))
	})
	t.Run("opt-out is allowed", func(t *testing.T) {
		require.NoError(t, validateLatencyBudget("m", -time.Second, 0, 30*time.Second))
	})
	t.Run("commit above request_timeout", func(t *testing.T) {
		err := validateLatencyBudget("m", 40*time.Second, 0, 30*time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "can never fire")
	})
	t.Run("negative commit", func(t *testing.T) {
		err := validateLatencyBudget("m", -2*time.Second, 0, 30*time.Second)
		require.Error(t, err)
	})
	t.Run("reserve opt-out -1s is allowed", func(t *testing.T) {
		require.NoError(t, validateLatencyBudget("m", 2*time.Second, -time.Second, 30*time.Second))
	})
	t.Run("negative reserve other than the -1s opt-out", func(t *testing.T) {
		err := validateLatencyBudget("m", 2*time.Second, -2*time.Second, 30*time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "attempt_reserve")
	})
	t.Run("reserve without commit is a no-op", func(t *testing.T) {
		require.NoError(t, validateLatencyBudget("m", 0, time.Second, 30*time.Second))
	})
	t.Run("reserve at or above commit is rejected", func(t *testing.T) {
		err := validateLatencyBudget("m", 2*time.Second, 2*time.Second, 30*time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "must be less than commit_deadline")

		err = validateLatencyBudget("m", 2*time.Second, 5*time.Second, 30*time.Second)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "must be less than commit_deadline")
	})
}

// TestValidateEffectiveLatencyBudget covers the cross-level reserve-vs-commit
// check: a reserve set at one level must still leave room under a commit_deadline
// inherited from another, or runtime would silently disable all retries.
func TestValidateEffectiveLatencyBudget(t *testing.T) {
	server := ServerConfig{
		CommitDeadline: 3 * time.Second,
		AttemptReserve: 500 * time.Millisecond,
	}
	t.Run("model reserve below inherited server commit is fine", func(t *testing.T) {
		cfg := Config{Server: server}
		model := ModelRPMConfig{Name: "m", AttemptReserve: 2 * time.Second}
		require.NoError(t, cfg.validateEffectiveLatencyBudget("m", model))
	})
	t.Run("model reserve above inherited server commit is rejected", func(t *testing.T) {
		cfg := Config{Server: server}
		model := ModelRPMConfig{Name: "m", AttemptReserve: 5 * time.Second}
		err := cfg.validateEffectiveLatencyBudget("m", model)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "attempt_reserve")
		assert.Contains(t, err.Error(), "must be less than commit_deadline")
	})
	t.Run("credential commit under model reserve is rejected", func(t *testing.T) {
		cfg := Config{
			Server: ServerConfig{CommitDeadline: 10 * time.Second},
			Credentials: []CredentialConfig{
				{Name: "cred", CommitDeadline: 3 * time.Second},
			},
		}
		// reserve comes from the model, commit from the credential: same-level
		// validation would miss this, the effective check must not.
		model := ModelRPMConfig{Name: "m", Credential: "cred", AttemptReserve: 5 * time.Second}
		err := cfg.validateEffectiveLatencyBudget("m", model)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "must be less than commit_deadline")
	})
	t.Run("model opt-out reserve reserves nothing", func(t *testing.T) {
		cfg := Config{Server: server}
		model := ModelRPMConfig{Name: "m", AttemptReserve: DurationOptOut}
		require.NoError(t, cfg.validateEffectiveLatencyBudget("m", model))
	})
	t.Run("no active commit budget skips the check", func(t *testing.T) {
		cfg := Config{Server: ServerConfig{CommitDeadline: 0}}
		model := ModelRPMConfig{Name: "m", AttemptReserve: 5 * time.Second}
		require.NoError(t, cfg.validateEffectiveLatencyBudget("m", model))
	})
}
