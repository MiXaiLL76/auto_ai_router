package proxy

import (
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestRequestUsesReasoning(t *testing.T) {
	tests := []struct {
		name             string
		body             string
		want             bool
		wantSource       string
		wantThinkingMode string
	}{
		{name: "absent", body: `{"model":"claude","messages":[]}`, wantThinkingMode: thinkingModeUnspecified},
		{name: "effort", body: `{"reasoning_effort":"high"}`, want: true, wantSource: "reasoning_effort", wantThinkingMode: thinkingModeUnspecified},
		{name: "disabled effort", body: `{"reasoning_effort":"none"}`, wantThinkingMode: thinkingModeUnspecified},
		{name: "responses reasoning", body: `{"reasoning":{"effort":"medium"}}`, want: true, wantSource: "reasoning", wantThinkingMode: thinkingModeUnspecified},
		{name: "responses default effort", body: `{"reasoning":{"effort":null,"summary":"auto"}}`, want: true, wantSource: "reasoning", wantThinkingMode: thinkingModeUnspecified},
		{name: "anthropic thinking", body: `{"thinking":{"type":"enabled","budget_tokens":1024}}`, want: true, wantSource: "thinking", wantThinkingMode: thinkingModeEnabled},
		{name: "adaptive thinking", body: `{"thinking":{"type":"adaptive"}}`, want: true, wantSource: "thinking", wantThinkingMode: thinkingModeAdaptive},
		{name: "disabled thinking", body: `{"thinking":{"type":"disabled"}}`, wantThinkingMode: thinkingModeDisabled},
		{name: "between_tools thinking", body: `{"thinking":{"type":"between_tools"}}`, wantThinkingMode: thinkingModeDisabled},
		{name: "unknown thinking", body: `{"thinking":{"type":"automatic"}}`, want: true, wantSource: "thinking", wantThinkingMode: thinkingModeUnknown},
		{name: "missing thinking type", body: `{"thinking":{"display":"summarized"}}`, want: true, wantSource: "thinking", wantThinkingMode: thinkingModeUnknown},
		{name: "gemini budget", body: `{"thinking_budget":-1}`, want: true, wantSource: "thinking_budget", wantThinkingMode: thinkingModeUnspecified},
		{name: "gemini disabled budget", body: `{"thinking_budget":0}`, wantThinkingMode: thinkingModeUnspecified},
		{name: "nested extra body", body: `{"extra_body":{"reasoning_effort":"low"}}`, want: true, wantSource: "extra_body.reasoning_effort", wantThinkingMode: thinkingModeUnspecified},
		{name: "nested extra body thinking", body: `{"extra_body":{"thinking":{"type":"adaptive"}}}`, want: true, wantSource: "extra_body.thinking", wantThinkingMode: thinkingModeAdaptive},
		{name: "nested thinking config", body: `{"thinking_config":{"thinking_level":"high"}}`, want: true, wantSource: "thinking_config.thinking_level", wantThinkingMode: thinkingModeUnspecified},
		{name: "camelCase thinking level", body: `{"thinkingLevel":"high"}`, want: true, wantSource: "thinkingLevel", wantThinkingMode: thinkingModeUnspecified},
		{name: "camelCase thinking config", body: `{"thinkingConfig":{"thinkingLevel":"minimal"}}`, want: true, wantSource: "thinkingConfig.thinkingLevel", wantThinkingMode: thinkingModeUnspecified},
		{name: "camelCase thinking budget", body: `{"thinking_config":{"thinkingBudget":2048}}`, want: true, wantSource: "thinking_config.thinkingBudget", wantThinkingMode: thinkingModeUnspecified},
		{name: "extra body generation config thinking config", body: `{"extra_body":{"generation_config":{"thinking_config":{"thinking_level":"high"}}}}`, want: true, wantSource: "extra_body.generation_config.thinking_config.thinking_level", wantThinkingMode: thinkingModeUnspecified},
		{name: "include thoughts only", body: `{"thinking_config":{"include_thoughts":true}}`, wantThinkingMode: thinkingModeUnspecified},
		{name: "invalid json", body: `{`, wantThinkingMode: thinkingModeUnspecified},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			requested, source, thinkingMode := requestReasoningDetails(reqbody.Parse([]byte(tt.body)))
			assert.Equal(t, tt.want, requested)
			assert.Equal(t, tt.wantSource, source)
			assert.Equal(t, tt.wantThinkingMode, thinkingMode)
		})
	}
}

func TestReasoningOnlyExclusions(t *testing.T) {
	prx := NewTestProxyBuilder().WithCredentials(
		config.CredentialConfig{Name: "reasoning", Type: config.ProviderTypeAnthropic, ReasoningOnly: true, RPM: -1},
		config.CredentialConfig{Name: "general", Type: config.ProviderTypeAnthropic, RPM: -1},
	).Build()

	assert.Equal(t, map[string]bool{"reasoning": true}, prx.reasoningOnlyExclusions(false))
	assert.Empty(t, prx.reasoningOnlyExclusions(true))
}

func TestSelectCredentialForModelSkipsReasoningOnly(t *testing.T) {
	credentials := []config.CredentialConfig{
		{Name: "reasoning", Type: config.ProviderTypeAnthropic, ReasoningOnly: true, RPM: -1},
		{Name: "general", Type: config.ProviderTypeAnthropic, RPM: -1},
	}
	prx := NewTestProxyBuilder().WithCredentials(credentials...).Build()
	logCtx := testLogCtx(t)
	exclude := prx.reasoningOnlyExclusions(false)

	credential, ok := prx.selectCredentialForModel(httptest.NewRecorder(), "claude", "", "", exclude, logCtx)

	require.True(t, ok)
	assert.Equal(t, "general", credential.Name)
}
