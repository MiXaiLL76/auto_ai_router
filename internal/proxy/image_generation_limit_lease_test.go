package proxy

import (
	"io"
	"net/http"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/require"
)

// Probe: when the image-slot limit refuses a retry candidate, the RPM lease the
// balancer already consumed for that candidate must be released. Otherwise the
// credential loses RPM capacity for a request that never left the router.
func TestProbeImageSlotRefusalLeaksRetryLease(t *testing.T) {
	const banana3 = "gemini-nano-banana-3"
	var calls atomic.Int32
	server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if calls.Add(1) == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"code":503,"message":"temporary outage"}}`)
			return
		}
		_, _ = io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"image/png","data":"aW1n"}}]},"finishReason":"STOP"}]}`)
	}))
	defer server.Close()
	creds := []config.CredentialConfig{
		{Name: "first", Type: config.ProviderTypeGemini, APIKey: "one", BaseURL: server.URL, Priority: 1, RPM: 100},
		{Name: "second", Type: config.ProviderTypeGemini, APIKey: "two", BaseURL: server.URL, Priority: 2, RPM: 100},
	}
	b := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(2)
	manager := models.New(b.config.Logger, 50, []config.ModelRPMConfig{
		{Name: "public-image", Credential: "first", Model: "gemini-nano-banana-2.1", RPM: 100, TPM: -1},
		{Name: "public-image", Credential: "second", Model: banana3, RPM: 100, TPM: -1},
	})
	manager.LoadModelsFromConfig(creds)
	p := b.WithModelManager(manager).Build()
	p.imageGenerationLimit.Max = 1
	// Occupy the only image slot so the retry into NB3 is refused.
	require.True(t, p.imageGenerationLimit.Acquire())
	defer p.imageGenerationLimit.Release()

	w := postAsMaster(t, p, "/v1/images/generations", `{"model":"public-image","prompt":"cat"}`)
	require.Equal(t, http.StatusTooManyRequests, w.Code, w.Body.String())

	t.Logf("calls to provider: %d", calls.Load())
	t.Logf("current RPM for 'second' after refusal: %d", p.rateLimiter.GetCurrentRPM("second"))
	t.Logf("current RPM for 'first' after refusal: %d", p.rateLimiter.GetCurrentRPM("first"))
	require.Zero(t, p.rateLimiter.GetCurrentRPM("second"),
		"the refused retry candidate's RPM lease must be released")
}
