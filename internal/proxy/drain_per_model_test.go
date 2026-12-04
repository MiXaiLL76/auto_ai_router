package proxy

import (
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestEffectiveDrainUpstreamOnAbort_ResolutionOrder pins the chain
// model -> credential -> server, and the Set flags that make an explicit
// `false` distinguishable from "inherit".
func TestEffectiveDrainUpstreamOnAbort_ResolutionOrder(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	manager := models.New(logger, 50, []config.ModelRPMConfig{
		{Name: "moonshot-on", Credential: "ms", DrainUpstreamOnAbort: true, DrainUpstreamOnAbortSet: true},
		{Name: "moonshot-off", Credential: "ms", DrainUpstreamOnAbort: false, DrainUpstreamOnAbortSet: true},
		{Name: "moonshot-inherit", Credential: "ms"},
	})

	prx := NewTestProxyBuilder().WithModelManager(manager).Build()

	credOn := &config.CredentialConfig{Name: "ms", DrainUpstreamOnAbort: true, DrainUpstreamOnAbortSet: true}
	credInherit := &config.CredentialConfig{Name: "ms"}

	t.Run("model value wins over the credential", func(t *testing.T) {
		assert.True(t, prx.effectiveDrainUpstreamOnAbort(credInherit, "moonshot-on"))
	})

	t.Run("an explicit model false overrides a credential true", func(t *testing.T) {
		assert.False(t, prx.effectiveDrainUpstreamOnAbort(credOn, "moonshot-off"),
			"an explicit false on the model must not fall through to the credential")
	})

	t.Run("a model without its own entry inherits the credential", func(t *testing.T) {
		assert.True(t, prx.effectiveDrainUpstreamOnAbort(credOn, "moonshot-inherit"))
		assert.False(t, prx.effectiveDrainUpstreamOnAbort(credInherit, "moonshot-inherit"))
	})

	t.Run("credential value wins over the server default", func(t *testing.T) {
		srvOn := NewTestProxyBuilder().WithModelManager(manager).Build()
		srvOn.drainUpstreamOnAbort = true
		assert.True(t, srvOn.effectiveDrainUpstreamOnAbort(credInherit, "moonshot-inherit"),
			"neither the model nor the credential set it, so the server default applies")

		credOff := &config.CredentialConfig{Name: "ms", DrainUpstreamOnAbort: false, DrainUpstreamOnAbortSet: true}
		assert.False(t, srvOn.effectiveDrainUpstreamOnAbort(credOff, "moonshot-inherit"),
			"an explicit credential false must win over a server default of true")
	})

	t.Run("falls back to the server default", func(t *testing.T) {
		prxOff := NewTestProxyBuilder().WithModelManager(manager).Build()
		assert.False(t, prxOff.effectiveDrainUpstreamOnAbort(credInherit, "moonshot-inherit"))

		prxOn := NewTestProxyBuilder().WithModelManager(manager).Build()
		prxOn.drainUpstreamOnAbort = true
		assert.True(t, prxOn.effectiveDrainUpstreamOnAbort(credInherit, "moonshot-inherit"))
	})

	t.Run("nil credential and nil manager do not panic", func(t *testing.T) {
		bare := NewTestProxyBuilder().Build()
		assert.False(t, bare.effectiveDrainUpstreamOnAbort(nil, ""))
	})
}

// TestDrainUpstreamOnAbort_ConfigParsesPerModelAndCredential checks the YAML
// side: both levels accept the field, and the Set companion records whether it
// was spelled out -- the resolution order needs that to tell "inherit" from an
// explicit false.
func TestDrainUpstreamOnAbort_ConfigParsesPerModelAndCredential(t *testing.T) {
	var parsed []config.ModelRPMConfig
	require.NoError(t, yaml.Unmarshal([]byte(`
- name: with-true
  drain_upstream_on_abort: true
- name: with-false
  drain_upstream_on_abort: false
- name: unset
`), &parsed))
	require.Len(t, parsed, 3)

	assert.True(t, parsed[0].DrainUpstreamOnAbort)
	assert.True(t, parsed[0].DrainUpstreamOnAbortSet, "an explicit true must be recorded as set")

	assert.False(t, parsed[1].DrainUpstreamOnAbort)
	assert.True(t, parsed[1].DrainUpstreamOnAbortSet,
		"an explicit false must be recorded as set, or it would read as inherit")

	assert.False(t, parsed[2].DrainUpstreamOnAbort)
	assert.False(t, parsed[2].DrainUpstreamOnAbortSet, "an absent field must stay unset")
}
