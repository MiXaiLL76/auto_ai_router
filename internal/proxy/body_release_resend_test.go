package proxy

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const resendAnswer = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-4o\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\ndata: [DONE]\n\n"

func resendRequest() *http.Request {
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(
		`{"model":"gpt-4o","stream":true,"messages":[{"role":"user","content":"`+strings.Repeat("x ", 1<<19)+`"}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	return req
}

// staleConn fails every write without sending a byte once stale is set.
type staleConn struct {
	net.Conn
	stale  atomic.Bool
	failed *atomic.Int32
}

func (c *staleConn) Write(b []byte) (int, error) {
	if c.stale.Load() {
		c.failed.Add(1)
		return 0, errors.New("stale connection")
	}
	return c.Conn.Write(b)
}

func TestReleasedBodyResentOnStaleConnection(t *testing.T) {
	for _, credType := range []config.ProviderType{config.ProviderTypeOpenAI, config.ProviderTypeProxy} {
		t.Run(string(credType), func(t *testing.T) {
			var mu sync.Mutex
			var bodies []string
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				mu.Lock()
				bodies = append(bodies, string(body))
				mu.Unlock()
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, resendAnswer)
			}))
			defer upstream.Close()

			var conns []*staleConn
			var failed atomic.Int32
			transport := &http.Transport{DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
				conn, err := (&net.Dialer{}).DialContext(ctx, network, addr)
				if err != nil {
					return nil, err
				}
				wrapped := &staleConn{Conn: conn, failed: &failed}
				mu.Lock()
				conns = append(conns, wrapped)
				mu.Unlock()
				return wrapped, nil
			}}
			defer transport.CloseIdleConnections()
			prx := NewTestProxyBuilder().
				WithSingleCredential("c", credType, upstream.URL, "provider-key").
				WithMasterKey("master-key").
				WithMaxBodySizeMB(16).
				Build()
			prx.releaseRequestBody = true
			prx.client = &http.Client{Transport: transport}

			first := httptest.NewRecorder()
			prx.ProxyRequest(first, resendRequest())
			require.Equal(t, http.StatusOK, first.Code, first.Body.String())
			mu.Lock()
			require.Len(t, conns, 1)
			conns[0].stale.Store(true)
			mu.Unlock()

			second := httptest.NewRecorder()
			prx.ProxyRequest(second, resendRequest())
			require.Equal(t, http.StatusOK, second.Code, second.Body.String())
			mu.Lock()
			defer mu.Unlock()
			assert.Positive(t, failed.Load(), "the second request must first hit the stale connection")
			assert.Len(t, conns, 2)
			require.Len(t, bodies, 2)
			assert.True(t, bodies[0] == bodies[1], "the resent body must be complete")
		})
	}
}

func TestReleasedBodyCompleteOnNextCredentialAfterDrop(t *testing.T) {
	var mu sync.Mutex
	var bodies []string
	handler := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(body))
		drop := len(bodies) == 1
		mu.Unlock()
		if drop {
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				_ = conn.Close()
			}
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, resendAnswer)
	})
	one, two := newIPv4Server(t, handler), newIPv4Server(t, handler)
	defer one.Close()
	defer two.Close()

	prx := NewTestProxyBuilder().
		WithCredentials(
			config.CredentialConfig{Name: "one", Type: config.ProviderTypeOpenAI, BaseURL: one.URL, APIKey: "k1", RPM: 100, TPM: 100000000},
			config.CredentialConfig{Name: "two", Type: config.ProviderTypeOpenAI, BaseURL: two.URL, APIKey: "k2", RPM: 100, TPM: 100000000},
		).
		WithMasterKey("master-key").
		WithMaxBodySizeMB(16).
		WithMaxProviderRetries(2).
		Build()
	prx.releaseRequestBody = true
	recorder := httptest.NewRecorder()
	prx.ProxyRequest(recorder, resendRequest())

	require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
	mu.Lock()
	defer mu.Unlock()
	require.Len(t, bodies, 2)
	assert.True(t, bodies[0] == bodies[1], "the next credential must get the complete body")
}
