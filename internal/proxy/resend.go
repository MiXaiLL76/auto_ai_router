package proxy

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

// credentialStatusError is a resent request the credential answered with a
// status other than 200.
type credentialStatusError struct {
	status int
	body   []byte
}

func (e *credentialStatusError) Error() string {
	return fmt.Sprintf("upstream answered %d: %s", e.status, e.body)
}

// retryable reports a status worth one more try: 429 or 5xx.
func (e *credentialStatusError) retryable() bool {
	return e.status == http.StatusTooManyRequests || e.status >= http.StatusInternalServerError
}

// resendToCredential sends body to the credential of an upstream attempt
// already made, reusing the template's method, URL, headers and absolute
// deadline. The resend owns its context until its response body closes. It is
// refused once clientCtx is done, so a generation nobody reads is never
// started. Used by the loop gate's restarts and the Gemini long-decode
// follow-ups, it counts as a request to the credential like any other:
//
//   - toward its RPM (and the model's), while under the limit: the generation
//     it belongs to is already running, so it is never refused or held;
//   - a Vertex AI access token is fetched again: a long generation can
//     outlive the first one;
//   - it is an attempt of its own: its answer, and a 429 it carries with the
//     kind the router reads out of its body, are recorded on the row of that
//     call;
//   - its outcome goes to fail2ban and the attempt error metric, a transport
//     error as 502 / 408 unless the client is gone.
//
// A status other than 200 is a *credentialStatusError, its body read (up to
// maxRetryBodyScan) and closed.
func (p *Proxy) resendToCredential(clientCtx context.Context, template *http.Request, body []byte, cred *config.CredentialConfig, modelID string) (*http.Response, error) {
	if err := clientCtx.Err(); err != nil {
		return nil, err
	}
	if p.rateLimiter != nil {
		p.rateLimiter.Allow(cred.Name)
		if modelID != "" {
			p.rateLimiter.AllowModel(cred.Name, modelID)
		}
	}
	req := template.Clone(clientCtx)
	req.Body = io.NopCloser(bytes.NewReader(body))
	req.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(body)), nil }
	req.ContentLength = int64(len(body))
	bodySent := p.releaseBodyAfterSend(req, body)
	if cred.EffectiveProviderType() == config.ProviderTypeVertexAI {
		token, err := p.tokenManager.GetToken(cred.Name, cred.CredentialsFile, cred.CredentialsJSON, cred.ProxyURL)
		if err != nil {
			return nil, fmt.Errorf("vertex token: %w", err)
		}
		req.Header.Set("Authorization", "Bearer "+token)
	}
	upstreamCtx, cancelUpstream := p.upstreamRequestContext(clientCtx, cred, modelID)
	upstreamCtx = httputil.WithProxyURL(upstreamCtx, cred.ProxyURL)
	if tier := httputil.ServiceTierFromContext(template.Context()); tier != "" {
		upstreamCtx = httputil.WithServiceTier(upstreamCtx, tier)
	}
	cancel := cancelUpstream
	if deadline, ok := template.Context().Deadline(); ok {
		ctx, cancelDeadline := context.WithDeadline(upstreamCtx, deadline)
		upstreamCtx = ctx
		cancel = func() {
			cancelDeadline()
			cancelUpstream()
		}
	}
	req = req.WithContext(upstreamCtx)
	// The resend is an upstream call of its own, so it gets an attempt of its
	// own: the answer it gets -- and a 429 it carries, with the kind the
	// router reads out of its body -- is recorded on the row of that call and
	// not on the row of the attempt it continues. The attempt is begun before
	// the call, so the transport writes the round trip to it.
	attempt := httputil.AttemptsFrom(req.Context()).Resend(cred.Name)
	resp, err := p.client.Do(req) //nolint:gosec // G704: the URL of the attempt being resent, from the credential's configuration
	bodySent()
	if err != nil {
		cancel()
		if clientCtx.Err() != nil {
			// The client left: not the credential's failure.
			return nil, err
		}
		status := http.StatusBadGateway
		if isTimeoutError(err) {
			status = http.StatusRequestTimeout
		}
		p.recordBanSignal(cred, modelID, status, nil)
		p.reportHealth(req.Context(), attempt, cred, modelID, status, 0, nil)
		p.metrics.RecordCredentialAttemptError(cred.Name)
		return nil, err
	}
	resp.Body = &cancelOnCloseBody{ReadCloser: resp.Body, cancel: cancel}
	// The body is read before the outcome is reported, so that a refusal the
	// provider words as a 403 can be told apart from a revoked key (see
	// statusForHealthWorker). Reading it here rather than below changes
	// nothing else: the body was read for every non-200 answer anyway.
	var errBody []byte
	notOK := resp.StatusCode != http.StatusOK
	if notOK {
		errBody, _ = io.ReadAll(io.LimitReader(resp.Body, maxRetryBodyScan))
		_ = resp.Body.Close()
	}
	p.recordBanSignal(cred, modelID, resp.StatusCode, errBody)
	p.reportHealth(req.Context(), attempt, cred, modelID, resp.StatusCode,
		httputil.RetryAfterSeconds(resp.Header.Get("Retry-After")), errBody)
	if notOK {
		p.metrics.RecordCredentialAttemptError(cred.Name)
		return nil, &credentialStatusError{status: resp.StatusCode, body: bytes.TrimSpace(errBody)}
	}
	return resp, nil
}
