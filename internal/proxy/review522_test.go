package proxy

import (
	"net/http"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/require"
)

func TestReview522BusyDoesNotConsumeRPM(t *testing.T) {
	var calls atomic.Int32
	server := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"image/png","data":"aW1n"}}]},"finishReason":"STOP"}]}`))
	}))
	defer server.Close()
	creds := []config.CredentialConfig{{Name: "google", Type: config.ProviderTypeGemini, APIKey: "test", BaseURL: server.URL, RPM: 2}}
	b := NewTestProxyBuilder().WithCredentials(creds...)
	mm := models.New(b.config.Logger, 50, []config.ModelRPMConfig{{Name: "public-image", Credential: "google", Model: "gemini-nano-banana-3", RPM: 2, TPM: -1}})
	mm.LoadModelsFromConfig(creds)
	p := b.WithModelManager(mm).Build()
	p.imageGenerationLimit.Max = 1
	require.True(t, p.imageGenerationLimit.Acquire())
	send := func() int {
		w := postAsMaster(t, p, "/v1/images/generations", `{"model":"public-image","prompt":"cat"}`)
		t.Log(w.Code, b.config.RateLimiter.GetCurrentRPM("google"), calls.Load(), w.Body.String())
		return w.Code
	}
	require.Equal(t, 429, send())
	require.Equal(t, 429, send())
	p.imageGenerationLimit.Release()
	require.Equal(t, 200, send())
}

func TestReview522SimulatedRetry(t *testing.T) {
	for _, name := range []string{"direct", "free", "busy"} {
		busy := name == "busy"
		t.Run(name, func(t *testing.T) {
			var calls atomic.Int32
			primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				t.Log("primary", r.URL.Path)
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte("data: [DONE]\n\n"))
			}))
			defer primary.Close()
			secondary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				t.Log("secondary", r.URL.Path)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"inlineData":{"mimeType":"image/png","data":"aW1n"}}]},"finishReason":"STOP"}]}`))
			}))
			defer secondary.Close()
			creds := []config.CredentialConfig{{Name: "primary", Type: config.ProviderTypeGemini, APIKey: "one", BaseURL: primary.URL, Priority: 1, RPM: 100}, {Name: "secondary", Type: config.ProviderTypeGemini, APIKey: "two", BaseURL: secondary.URL, Priority: 2, RPM: 100}}
			b := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(1).WithForceStreamForTTFT(true)
			if name == "direct" {
				creds = creds[1:]
			}
			mm := models.New(b.config.Logger, 50, []config.ModelRPMConfig{{Name: "public-image", Credential: "primary", Model: "gemini-nano-banana-2.1", RPM: 100, TPM: -1}, {Name: "public-image", Credential: "secondary", Model: "gemini-nano-banana-3", RPM: 100, TPM: -1}})
			mm.LoadModelsFromConfig(creds)
			p := b.WithModelManager(mm).Build()
			p.imageGenerationLimit.Max = 1
			if busy {
				require.True(t, p.imageGenerationLimit.Acquire())
				defer p.imageGenerationLimit.Release()
			}
			w := postAsMaster(t, p, "/v1/chat/completions", `{"model":"public-image","messages":[{"role":"user","content":"draw a cat"}],"stream":false}`)
			t.Log(w.Code, calls.Load(), w.Body.String())
			if busy {
				require.Zero(t, calls.Load())
				require.Equal(t, 429, w.Code)
			} else {
				require.Equal(t, 200, w.Code)
				require.Equal(t, int32(1), calls.Load())
			}
		})
	}
}
