package proxy

import (
	"net/http"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/converter"
	pricingmodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The spend row is what the customer is billed from, so the exemption is
// checked on the row itself: same request, same estimate, only the abort
// classification differs.
func TestAbortedUnstartedRequestBillsNoInput(t *testing.T) {
	price := &pricingmodels.ModelPrice{
		InputCostPerToken:  0.000000229, // uncached, DeepSeek-like
		OutputCostPerToken: 0.0000011,
	}
	const estimatedPrompt = 956080

	newProxy := func(t *testing.T) (*Proxy, *stubKafkaManager) {
		t.Helper()
		prx := NewTestProxyBuilder().
			WithSingleCredential("deepseek", "openai", "http://127.0.0.1:1", "k").
			Build()
		stub := &stubKafkaManager{enabled: true}
		prx.kafkaLog = stub
		setTestModelPrice(prx, "deepseek-flash", price)
		return prx, stub
	}

	logFor := func(t *testing.T, prx *Proxy, aborted bool) *RequestLogContext {
		t.Helper()
		logCtx := testLogCtx(t)
		logCtx.ModelID = "deepseek-flash"
		logCtx.PublicModelID = "deepseek-flash"
		logCtx.TokenUsage = &converter.TokenUsage{PromptTokens: estimatedPrompt}
		if aborted {
			logCtx.HTTPStatus = StatusClientClosedRequest
			logCtx.Status = "failure"
			logCtx.UsageSource = "estimated"
		} else {
			logCtx.HTTPStatus = http.StatusOK
			logCtx.Status = "success"
		}
		return logCtx
	}

	t.Run("aborted before any provider usage bills nothing", func(t *testing.T) {
		prx, stub := newProxy(t)
		logCtx := logFor(t, prx, true)
		require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
		require.Len(t, stub.events, 1)

		ev := stub.events[0]
		assert.Zero(t, ev.PromptTokens, "an estimate of an unanswered request is not consumption")
		assert.Zero(t, ev.TotalCost)
		assert.Zero(t, ev.InputCost)
	})

	t.Run("the same estimate on a served request is still billed", func(t *testing.T) {
		prx, stub := newProxy(t)
		logCtx := logFor(t, prx, false)
		require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
		require.Len(t, stub.events, 1)

		ev := stub.events[0]
		assert.Equal(t, estimatedPrompt, ev.PromptTokens)
		assert.Greater(t, ev.TotalCost, 0.0)
	})

	t.Run("provider-reported usage survives a client abort", func(t *testing.T) {
		prx, stub := newProxy(t)
		logCtx := logFor(t, prx, true)
		logCtx.UsageSource = "provider"
		logCtx.TokenUsage.CompletionTokens = 40
		require.NoError(t, prx.logSpendToLiteLLMDB(logCtx))
		require.Len(t, stub.events, 1)

		ev := stub.events[0]
		assert.Equal(t, estimatedPrompt, ev.PromptTokens, "the provider did the work; it stays billed")
		assert.Greater(t, ev.TotalCost, 0.0)
	})
}
