package proxy

import (
	"context"
	"errors"
	"io"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
)

func TestResendToCredential_OwnsItsUpstreamContext(t *testing.T) {
	transportErr := errors.New("transport failed")
	for _, tt := range []struct {
		name      string
		transport http.RoundTripper
	}{
		{"success", clientErrorTransport{status: http.StatusOK, body: "ok"}},
		{"HTTP error", clientErrorTransport{status: http.StatusServiceUnavailable, body: "overloaded"}},
		{"transport error", erroringTransport{err: transportErr}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cred := config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI}
			p := NewTestProxyBuilder().WithDrainUpstreamOnAbort(true).Build()
			transport := &contextRecordingTransport{RoundTripper: tt.transport}
			p.client = &http.Client{Transport: transport}

			//nolint:staticcheck // request-scoped value used only to assert propagation below
			clientCtx := context.WithValue(t.Context(), testTraceKey{}, "trace-123")
			deadline := time.Now().Add(time.Minute)
			attemptCtx, cancel := context.WithDeadline(clientCtx, deadline)
			template, err := http.NewRequestWithContext(httputil.WithServiceTier(attemptCtx, "priority"), http.MethodPost, "https://example.com", nil)
			require.NoError(t, err)
			cancel() // The previous attempt's body has already closed.

			resp, err := p.resendToCredential(clientCtx, template, []byte(`{}`), &cred, "")
			require.NotNil(t, transport.upstreamCtx)
			actualDeadline, ok := transport.upstreamCtx.Deadline()
			require.True(t, ok)
			assert.Equal(t, deadline, actualDeadline)
			assert.Equal(t, "trace-123", transport.upstreamCtx.Value(testTraceKey{}))
			assert.Equal(t, "priority", httputil.ServiceTierFromContext(transport.upstreamCtx))
			switch tt.name {
			case "success":
				require.NoError(t, err)
				t.Cleanup(func() { _ = resp.Body.Close() })
				assert.NoError(t, transport.upstreamCtx.Err())
				require.NoError(t, resp.Body.Close())
			case "HTTP error":
				require.ErrorAs(t, err, new(*credentialStatusError))
			case "transport error":
				require.ErrorIs(t, err, transportErr)
			}
			assert.ErrorIs(t, transport.upstreamCtx.Err(), context.Canceled)
			assert.NoError(t, clientCtx.Err())
		})
	}
}

func TestResendToCredential(t *testing.T) {
	monitoring.CredentialErrorsTotal.Reset()
	var requests atomic.Int32
	status := atomic.Int32{}
	srv := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		body, _ := io.ReadAll(r.Body)
		w.WriteHeader(int(status.Load()))
		_, _ = w.Write(body)
	}))
	t.Cleanup(srv.Close)
	cred := config.CredentialConfig{Name: "rs-cred", Type: config.ProviderTypeVLLM, BaseURL: srv.URL, RPM: 100, TPM: -1}
	builder := NewTestProxyBuilder().WithCredentials(cred)
	builder.config.Metrics = monitoring.New(true)
	prx := builder.Build()
	template, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", nil)
	require.NoError(t, err)
	rpmBefore := prx.rateLimiter.GetCurrentRPM("rs-cred")

	status.Store(http.StatusOK)
	resp, err := prx.resendToCredential(context.Background(), template, []byte(`{"n":1}`), &cred, "")
	require.NoError(t, err)
	got, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	assert.Equal(t, `{"n":1}`, string(got), "the body is sent")

	status.Store(http.StatusServiceUnavailable)
	_, err = prx.resendToCredential(context.Background(), template, []byte(`overloaded`), &cred, "")
	var statusErr *credentialStatusError
	require.ErrorAs(t, err, &statusErr)
	assert.Equal(t, http.StatusServiceUnavailable, statusErr.status)
	assert.True(t, statusErr.retryable())
	assert.Equal(t, "overloaded", string(statusErr.body))

	assert.Equal(t, 2, prx.rateLimiter.GetCurrentRPM("rs-cred")-rpmBefore, "every resend counts toward the credential RPM")
	assert.Equal(t, 1.0, testutil.ToFloat64(monitoring.CredentialErrorsTotal.WithLabelValues("rs-cred")), "the 503 is a failed attempt")

	gone, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = prx.resendToCredential(gone, template, []byte(`{}`), &cred, "")
	assert.ErrorIs(t, err, context.Canceled)
	assert.Equal(t, int32(2), requests.Load(), "nothing is sent once the client is gone")
	assert.Equal(t, 1.0, testutil.ToFloat64(monitoring.CredentialErrorsTotal.WithLabelValues("rs-cred")), "the client leaving is not the credential's failure")
}
