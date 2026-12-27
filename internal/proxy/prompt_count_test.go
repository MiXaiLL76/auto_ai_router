package proxy

import (
	"bytes"
	"runtime"
	"testing"
	"weak"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func sampledCount(t *testing.T, body []byte, model string) int {
	t.Helper()
	raw, ok := decodeRequestBody(body)
	require.True(t, ok)
	return estimatePromptTokensBySample(raw, model)
}

func TestPromptEstimateWithoutBody(t *testing.T) {
	cred := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	mistral := &config.CredentialConfig{Name: "m", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.mistral.ai/openai"}
	const marker = 7 // a count no body here has
	sampled := sampledCount(t, releaseTestBody(), releaseTestModel)
	for _, tt := range []struct {
		name  string
		cred  *config.CredentialConfig
		setup func(prx *Proxy, logCtx *RequestLogContext, body []byte)
		want  int
	}{
		{"counted for this body", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, cred, releaseTestModel, body, marker)
		}, marker},
		{"counted for another body of the same size", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, cred, releaseTestModel, bytes.Clone(body), marker)
		}, sampled},
		{"counted for another credential", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, mistral, releaseTestModel, body, marker)
		}, sampled},
		{"counted for another model", cred, func(prx *Proxy, logCtx *RequestLogContext, body []byte) {
			prx.rememberPromptCount(logCtx, cred, "gpt-4o", body, marker)
		}, sampled},
		{"not counted", cred, func(*Proxy, *RequestLogContext, []byte) {}, sampled},
	} {
		t.Run(tt.name, func(t *testing.T) {
			prx := releaseTestProxy(true)
			logCtx := &RequestLogContext{Credential: tt.cred}
			body := releaseTestBody()
			tt.setup(prx, logCtx, body)
			prx.setPromptTokensEstimate(logCtx, body, releaseTestModel)
			kept := weak.Make(&body[0])
			body = nil
			runtime.GC()
			runtime.GC()

			assert.Nil(t, kept.Value(), "the estimate must not hold the body")
			assert.Equal(t, tt.want, logCtx.promptTokensEstimate())
			runtime.KeepAlive(logCtx)
		})
	}
}

func TestPromptEstimateOptionOffCountsBody(t *testing.T) {
	prx := releaseTestProxy(false)
	logCtx := &RequestLogContext{Credential: &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}}
	prx.estimateRequestTokens(logCtx, logCtx.Credential, releaseTestModel, releaseTestBody())
	assert.Zero(t, logCtx.promptCount.size)
	prx.setPromptTokensEstimate(logCtx, releaseTestBody(), releaseTestModel)
	assert.Equal(t, estimatePromptTokensForModel(releaseTestBody(), releaseTestModel), logCtx.promptTokensEstimate())
}

func TestReservationRemembersPromptCount(t *testing.T) {
	prx := releaseTestProxy(true)
	first := &config.CredentialConfig{Name: "a", Type: config.ProviderTypeOpenAI}
	second := &config.CredentialConfig{Name: "b", Type: config.ProviderTypeOpenAI}
	logCtx := &RequestLogContext{}
	body := releaseTestBody()

	tokens, _ := prx.estimateRequestTokens(logCtx, first, releaseTestModel, body)
	assert.True(t, logCtx.promptCount.isFor(first, releaseTestModel, body))
	assert.Equal(t, tokens, logCtx.promptCount.tokens)

	retryBody := bytes.Clone(body)
	prx.estimateRequestTokens(logCtx, second, releaseTestModel, retryBody)
	assert.True(t, logCtx.promptCount.isFor(second, releaseTestModel, retryBody), "a retry's reservation replaces the count")
	assert.False(t, logCtx.promptCount.isFor(first, releaseTestModel, body))
}
