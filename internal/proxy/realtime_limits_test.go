package proxy

// Tests of the default realtime limits and their overrides: the per-process
// cap, the per-key cap (including the identity metadata override), the
// per-credential cap, the frame size limit and the session duration default.

import (
	"bytes"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// realtimeRegistryState returns a copy of the registry counters.
func realtimeRegistryState(r *realtimeSessionRegistry) (total int, keyCounts, credCounts map[string]int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	keyCounts = make(map[string]int, len(r.keyCounts))
	for key, count := range r.keyCounts {
		keyCounts[key] = count
	}
	credCounts = make(map[string]int, len(r.counts))
	for cred, count := range r.counts {
		credCounts[cred] = count
	}
	return r.total, keyCounts, credCounts
}

// waitRealtimeRegistryEmpty waits until no session, credential, key or
// process slot is left in the registry.
func waitRealtimeRegistryEmpty(t *testing.T, r *realtimeSessionRegistry) {
	t.Helper()
	waitFor(t, func() bool {
		total, keys, creds := realtimeRegistryState(r)
		if total != 0 || len(keys) != 0 || r.count() != 0 {
			return false
		}
		for _, count := range creds {
			if count != 0 {
				return false
			}
		}
		return true
	})
}

func TestProxyRealtimeLimitDefaults(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	assert.Equal(t, config.DefaultMaxConcurrentRealtimeSessions, prx.realtimeMaxConcurrentSessions)
	assert.Equal(t, config.DefaultRealtimeKeySessionLimit, prx.realtimeKeySessionLimit)
	assert.Equal(t, config.DefaultRealtimeMaxFrameMB, prx.realtimeMaxFrameMB)
	assert.Equal(t, config.DefaultRealtimeMaxMessagesPerSecond, prx.realtimeMaxMessagesPerSecond)
	assert.Equal(t, config.DefaultRealtimeMaxMBPerSecond, prx.realtimeMaxMBPerSecond)
	assert.Equal(t, config.DefaultRealtimeMaxSessionDuration, prx.realtimeMaxSessionDuration)
	assert.Nil(t, prx.realtimeCluster, "without Redis the session counters stay per process")

	// The frame limit does not follow max_body_size_mb: a large HTTP body
	// limit must not become a large per-session frame allocation.
	prx.maxBodySizeMB = 200
	assert.Equal(t, int64(config.DefaultRealtimeMaxFrameMB)*1024*1024, prx.realtimeReadLimit())
	prx.realtimeMaxFrameMB = 8
	assert.Equal(t, int64(8)*1024*1024, prx.realtimeReadLimit())

	// A value that would overflow the multiplication is clamped, never
	// negative: gorilla/websocket treats a non-positive limit as no limit.
	prx.realtimeMaxFrameMB = 1 << 62
	assert.Equal(t, int64(config.MaxRealtimeMaxFrameMB)*1024*1024, prx.realtimeReadLimit())
}

func TestRealtimeSessionRegistryLimits(t *testing.T) {
	t.Run("process cap", func(t *testing.T) {
		r := newRealtimeSessionRegistry(nil)
		require.Empty(t, r.acquireGlobalAndKey("key-a", 0, 2))
		require.Empty(t, r.acquireGlobalAndKey("key-b", 0, 2))
		assert.Equal(t, realtimeOutcomeGlobalLimit, r.acquireGlobalAndKey("key-c", 0, 2))
		r.releaseGlobalAndKey("key-a")
		assert.Empty(t, r.acquireGlobalAndKey("key-c", 0, 2))
		total, _, _ := realtimeRegistryState(r)
		assert.Equal(t, 2, total)
		r.releaseGlobalAndKey("key-b")
		r.releaseGlobalAndKey("key-c")
		total, _, _ = realtimeRegistryState(r)
		assert.Zero(t, total)
	})

	t.Run("per-key cap", func(t *testing.T) {
		r := newRealtimeSessionRegistry(nil)
		require.Empty(t, r.acquireGlobalAndKey("key-a", 1, 10))
		assert.Equal(t, realtimeOutcomeKeyLimit, r.acquireGlobalAndKey("key-a", 1, 10))
		require.Empty(t, r.acquireGlobalAndKey("key-b", 1, 10))
		r.releaseGlobalAndKey("key-a")
		assert.Empty(t, r.acquireGlobalAndKey("key-a", 1, 10))
		r.releaseGlobalAndKey("key-a")
		r.releaseGlobalAndKey("key-b")
		total, keys, _ := realtimeRegistryState(r)
		assert.Zero(t, total)
		assert.Empty(t, keys, "an empty key counter is removed")
	})

	t.Run("unlimited is minus one", func(t *testing.T) {
		r := newRealtimeSessionRegistry(nil)
		for i := 0; i < 100; i++ {
			require.Empty(t, r.acquireGlobalAndKey("key-a", -1, -1))
		}
		total, keys, _ := realtimeRegistryState(r)
		assert.Equal(t, 100, total)
		assert.Equal(t, 100, keys["key-a"])
	})

	t.Run("credential cap", func(t *testing.T) {
		r := newRealtimeSessionRegistry(nil)
		require.True(t, r.acquireCredential("alibaba", 2))
		require.True(t, r.acquireCredential("alibaba", 2))
		assert.False(t, r.acquireCredential("alibaba", 2))
		r.releaseCredential("alibaba")
		assert.True(t, r.acquireCredential("alibaba", 2))

		unlimited := newRealtimeSessionRegistry(nil)
		for i := 0; i < 100; i++ {
			require.True(t, unlimited.acquireCredential("alibaba", -1))
		}
	})

	t.Run("releasing an empty registry stays at zero", func(t *testing.T) {
		r := newRealtimeSessionRegistry(nil)
		r.releaseGlobalAndKey("missing")
		r.releaseCredential("missing")
		total, keys, creds := realtimeRegistryState(r)
		assert.Zero(t, total)
		assert.Empty(t, keys)
		for _, count := range creds {
			assert.Zero(t, count)
		}
	})
}

func TestRealtimeGlobalSessionLimitRefusesExcessAndReleasesSlot(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.realtimeMaxConcurrentSessions = 1
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusTooManyRequests, response.StatusCode)

	// The provider was not contacted for the refused session.
	select {
	case conn := <-harness.upConn:
		_ = conn.Close()
		t.Fatal("the provider was contacted for a session refused by the process cap")
	case <-time.After(200 * time.Millisecond):
	}

	// Closing the session gives the process slot back.
	require.NoError(t, upstream.Close())
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)

	next, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = next.Close() })
	_ = harness.upstreamConn(t)
}

func TestRealtimeKeySessionLimitIsPerKey(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.realtimeKeySessionLimit = 1
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})
	fixture.db.tokens["second-key"] = &dbmodels.TokenInfo{
		Token:  "second-hash",
		Models: []string{realtimeTestModel, realtimeTestPlainModel},
	}

	first, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = first.Close() })
	firstUpstream := harness.upstreamConn(t)

	// The same key is over its cap.
	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusTooManyRequests, response.StatusCode)
	select {
	case conn := <-harness.upConn:
		_ = conn.Close()
		t.Fatal("the provider was contacted for a session refused by the key cap")
	case <-time.After(200 * time.Millisecond):
	}

	// Another key has its own slot.
	second, _, err := fixture.dialWith(t, "?model="+realtimeTestModel,
		http.Header{"Authorization": {"Bearer second-key"}})
	require.NoError(t, err)
	t.Cleanup(func() { _ = second.Close() })
	secondUpstream := harness.upstreamConn(t)

	// Closing the first session frees the first key's slot.
	require.NoError(t, firstUpstream.Close())
	waitFor(t, func() bool {
		_, keys, _ := realtimeRegistryState(fixture.proxy.realtimeSessions)
		return keys["client-hash"] == 0
	})
	third, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = third.Close() })
	thirdUpstream := harness.upstreamConn(t)

	_ = thirdUpstream.Close()
	_ = secondUpstream.Close()
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
}

func TestRealtimeKeySessionLimitMetadataOverride(t *testing.T) {
	set := func(metadata map[string]interface{}, value interface{}) {
		metadata[dbmodels.RealtimeSessionLimitMetadataField] = value
	}
	tests := []struct {
		name       string
		configure  func(*dbmodels.TokenInfo)
		allowed    int
		refuseNext bool
	}{
		{
			name: "key metadata raises the cap",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.Metadata = map[string]interface{}{}
				set(ti.Metadata, float64(2))
			},
			allowed:    2,
			refuseNext: true,
		},
		{
			name: "team metadata raises the cap",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.TeamMetadata = map[string]interface{}{}
				set(ti.TeamMetadata, float64(2))
			},
			allowed:    2,
			refuseNext: true,
		},
		{
			name: "organization metadata raises the cap",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.OrganizationMetadata = map[string]interface{}{}
				set(ti.OrganizationMetadata, float64(2))
			},
			allowed:    2,
			refuseNext: true,
		},
		{
			name: "key metadata wins over team metadata",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.Metadata = map[string]interface{}{}
				set(ti.Metadata, float64(1))
				ti.TeamMetadata = map[string]interface{}{}
				set(ti.TeamMetadata, float64(2))
			},
			allowed:    1,
			refuseNext: true,
		},
		{
			name: "zero in key metadata inherits team metadata",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.Metadata = map[string]interface{}{}
				set(ti.Metadata, float64(0))
				ti.TeamMetadata = map[string]interface{}{}
				set(ti.TeamMetadata, float64(2))
			},
			allowed:    2,
			refuseNext: true,
		},
		{
			name: "minus one lifts the key cap",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.Metadata = map[string]interface{}{}
				set(ti.Metadata, float64(-1))
			},
			allowed:    3,
			refuseNext: false,
		},
		{
			name: "malformed key metadata falls back to the server cap",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.Metadata = map[string]interface{}{}
				set(ti.Metadata, "many")
			},
			allowed:    1,
			refuseNext: true,
		},
		{
			name: "malformed key metadata falls through to team metadata",
			configure: func(ti *dbmodels.TokenInfo) {
				ti.Metadata = map[string]interface{}{}
				set(ti.Metadata, "many")
				ti.TeamMetadata = map[string]interface{}{}
				set(ti.TeamMetadata, float64(2))
			},
			allowed:    2,
			refuseNext: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			harness := newRealtimeHarness()
			upstreamURL := harness.start(t)
			fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
				prx.realtimeKeySessionLimit = 1
				prx.realtimeCloseGrace = 200 * time.Millisecond
			})
			tt.configure(fixture.db.tokens[realtimeTestClient])

			var clients, upstreams []*websocket.Conn
			open := func() {
				client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
				require.NoError(t, err)
				clients = append(clients, client)
				upstreams = append(upstreams, harness.upstreamConn(t))
			}
			for i := 0; i < tt.allowed; i++ {
				open()
			}
			if tt.refuseNext {
				_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
				require.Error(t, err)
				require.NotNil(t, response)
				defer func() { _ = response.Body.Close() }()
				assert.Equal(t, http.StatusTooManyRequests, response.StatusCode)
			} else {
				open()
			}

			for _, client := range clients {
				_ = client.Close()
			}
			for _, upstream := range upstreams {
				_ = upstream.Close()
			}
			waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
		})
	}
}

func TestRealtimeMasterKeyIsExemptFromPerKeyLimit(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.realtimeKeySessionLimit = 1
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})
	headers := http.Header{"Authorization": {"Bearer master-key"}}

	var clients, upstreams []*websocket.Conn
	for i := 0; i < 2; i++ {
		client, _, err := fixture.dialWith(t, "?model="+realtimeTestModel, headers)
		require.NoError(t, err, "the master key is not capped per key")
		clients = append(clients, client)
		upstreams = append(upstreams, harness.upstreamConn(t))
	}
	total, keys, _ := realtimeRegistryState(fixture.proxy.realtimeSessions)
	assert.Equal(t, 2, total)
	assert.Empty(t, keys, "the master key does not take a per-key slot")

	for _, client := range clients {
		_ = client.Close()
	}
	for _, upstream := range upstreams {
		_ = upstream.Close()
	}
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
}

func TestRealtimeFrameLimitClosesSessionAndReleasesSlots(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		metrics := monitoring.New(true)
		prx.metrics = metrics
		prx.realtimeSessions.metrics = metrics
		prx.realtimeMaxFrameMB = 1
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})
	before := testutil.ToFloat64(
		monitoring.RealtimeSessionsTotal.WithLabelValues("alibaba", realtimeTestModel, "frame_too_large"))

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	_ = harness.upstreamConn(t)

	// A frame larger than the 1 MB limit closes the session. The write may
	// fail if the router closes the socket while it is still in flight.
	payload := bytes.Repeat([]byte("a"), 2*1024*1024)
	_ = client.WriteMessage(websocket.TextMessage, payload)
	_ = client.SetReadDeadline(time.Now().Add(5 * time.Second))
	_, _, readErr := client.ReadMessage()
	require.Error(t, readErr)
	var closeErr *websocket.CloseError
	if errors.As(readErr, &closeErr) {
		assert.Equal(t, websocket.CloseMessageTooBig, closeErr.Code)
	}

	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
	assert.Greater(t, testutil.ToFloat64(
		monitoring.RealtimeSessionsTotal.WithLabelValues("alibaba", realtimeTestModel, "frame_too_large")),
		before)
}

func TestRealtimeServerDefaultDurationAppliesWhenModelSetsNone(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixtureWithDuration(t, config.RealtimeProtocolQwen, upstreamURL, 0, 0, func(prx *Proxy) {
		prx.realtimeMaxSessionDuration = 200 * time.Millisecond
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	_ = harness.upstreamConn(t)

	require.NoError(t, client.SetReadDeadline(time.Now().Add(5*time.Second)))
	body := readUntil(t, client, "session_timeout")
	assert.Contains(t, string(body), "session_timeout")
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
}

func TestRealtimeModelSessionDurationOverridesServerDefault(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixtureWithDuration(t, config.RealtimeProtocolQwen, upstreamURL, 0, 5*time.Second, func(prx *Proxy) {
		prx.realtimeMaxSessionDuration = 100 * time.Millisecond
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	time.Sleep(350 * time.Millisecond)
	assert.Equal(t, 1, fixture.proxy.realtimeSessions.count(), "the model's max_session_duration wins over the server default")

	require.NoError(t, upstream.Close())
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
}

func TestRealtimeFailedUpgradeReleasesAllSlots(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	// A plain GET is not a WebSocket upgrade: the provider connection is
	// dialed before the upgrade, and the failed upgrade has to give back
	// every slot it took.
	req, err := http.NewRequest(http.MethodGet, fixture.server.URL+"/v1/realtime?model="+realtimeTestModel, nil)
	require.NoError(t, err)
	req.Header.Set("Authorization", "Bearer "+realtimeTestClient)
	response, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusBadRequest, response.StatusCode)

	upstream := harness.upstreamConn(t)
	_ = upstream.Close()
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
}

func TestRealtimeKeyRPMRefusalReleasesTheKeySlot(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	limiter := ratelimit.New()
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.keyRateLimiter = limiter
		prx.keyRateLimitsEnabled = true
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})
	rpm := int64(1)
	fixture.db.tokens[realtimeTestClient].RPMLimit = &rpm

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	// The key's one RPM slot is gone: the second session is refused before a
	// provider is contacted, and the process and key slots are not leaked.
	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusTooManyRequests, response.StatusCode)

	total, keys, creds := realtimeRegistryState(fixture.proxy.realtimeSessions)
	assert.Equal(t, 1, total)
	assert.Equal(t, 1, keys["client-hash"])
	assert.Equal(t, 1, creds["alibaba"])

	require.NoError(t, upstream.Close())
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
}
