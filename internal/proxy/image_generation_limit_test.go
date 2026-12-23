package proxy

import (
	"io"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestImageGenerationLimitAcquireRelease(t *testing.T) {
	l := &imageGenerationLimit{max: 2}
	assert.True(t, l.acquire())
	assert.True(t, l.acquire())
	assert.False(t, l.acquire(), "the cap is 2, a third slot is refused")
	l.release()
	assert.True(t, l.acquire(), "a released slot is available again")
	assert.Equal(t, int64(2), l.current.Load())
}

func TestImageGenerationLimitZeroIsNoCap(t *testing.T) {
	l := &imageGenerationLimit{max: 0}
	for range 1000 {
		assert.True(t, l.acquire())
	}
	// A disabled limit never bothers to count: nothing to release either.
	assert.Zero(t, l.current.Load())
}

func TestImageGenerationLimitConcurrent(t *testing.T) {
	const max, attempts = 3, 200
	l := &imageGenerationLimit{max: max}
	var wg sync.WaitGroup
	for range attempts {
		wg.Go(func() { l.acquire() })
	}
	wg.Wait()
	assert.Equal(t, int64(max), l.current.Load())
}

// The initial provider and the retry can resolve the same public name differently.
func TestImageGenerationLimitRetry(t *testing.T) {
	const banana3 = "gemini-nano-banana-3"
	for _, tc := range []struct {
		name, first string
		busy        bool
		want        int
	}{
		{"retry into busy model", "gemini-nano-banana-2.1", true, 429},
		{"retry into free model", "gemini-nano-banana-2.1", false, 200},
		{"reuse slot on retry", banana3, false, 200},
		{"reject before first attempt", banana3, true, 429},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				if calls.Add(1) == 1 {
					assert.Contains(t, r.URL.Path, tc.first+":generateContent")
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, `{"error":{"code":503,"message":"temporary outage"}}`)
					return
				}
				assert.Contains(t, r.URL.Path, banana3+":generateContent")
				_, _ = io.WriteString(w, `{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"image/png","data":"aW1n"}}]},"finishReason":"STOP"}]}`)
			}))
			defer server.Close()
			creds := []config.CredentialConfig{
				{Name: "first", Type: config.ProviderTypeGemini, APIKey: "one", BaseURL: server.URL, Priority: 1, RPM: 100},
				{Name: "second", Type: config.ProviderTypeGemini, APIKey: "two", BaseURL: server.URL, Priority: 2, RPM: 100},
			}
			b := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(2)
			manager := models.New(b.config.Logger, 50, []config.ModelRPMConfig{
				{Name: "public-image", Credential: "first", Model: tc.first, RPM: 100, TPM: -1},
				{Name: "public-image", Credential: "second", Model: banana3, RPM: 100, TPM: -1},
			})
			manager.LoadModelsFromConfig(creds)
			p := b.WithModelManager(manager).Build()
			p.imageGenerationLimit.max = 1
			if tc.busy {
				require.True(t, p.imageGenerationLimit.acquire())
				defer p.imageGenerationLimit.release()
			}
			w := postAsMaster(t, p, "/v1/images/generations", `{"model":"public-image","prompt":"cat"}`)
			require.Equal(t, tc.want, w.Code, w.Body.String())
			if tc.busy {
				assert.Equal(t, "1", w.Header().Get("Retry-After"))
				assert.Equal(t, int64(1), p.imageGenerationLimit.current.Load())
				if tc.first == banana3 {
					assert.Zero(t, calls.Load())
				} else {
					assert.Equal(t, int32(1), calls.Load())
				}
			} else {
				assert.Zero(t, p.imageGenerationLimit.current.Load())
				assert.Equal(t, int32(2), calls.Load())
			}
		})
	}
}
