package proxy

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/valkey-io/valkey-go"
)

// fakeRealtimeClusterStore is an in-memory cluster store shared by two Proxy
// instances in the tests, standing in for the Redis lease counters.
type fakeRealtimeClusterStore struct {
	mu        sync.Mutex
	fail      bool
	global    map[string]struct{}
	keys      map[string]map[string]struct{}
	creds     map[string]map[string]struct{}
	refreshed int
}

func newFakeRealtimeClusterStore() *fakeRealtimeClusterStore {
	return &fakeRealtimeClusterStore{
		global: make(map[string]struct{}),
		keys:   make(map[string]map[string]struct{}),
		creds:  make(map[string]map[string]struct{}),
	}
}

func (s *fakeRealtimeClusterStore) setFail(fail bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.fail = fail
}

func (s *fakeRealtimeClusterStore) acquireGlobalAndKey(_ context.Context, member, keyID string, keyLimit, globalLimit int) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.fail {
		return "", errors.New("redis unavailable")
	}
	if keyID != "" && keyLimit > 0 {
		if len(s.keys[keyID]) >= keyLimit {
			return realtimeOutcomeKeyLimit, nil
		}
	}
	if globalLimit > 0 && len(s.global) >= globalLimit {
		return realtimeOutcomeGlobalLimit, nil
	}
	if globalLimit > 0 {
		s.global[member] = struct{}{}
	}
	if keyID != "" && keyLimit > 0 {
		if s.keys[keyID] == nil {
			s.keys[keyID] = make(map[string]struct{})
		}
		s.keys[keyID][member] = struct{}{}
	}
	return "", nil
}

func (s *fakeRealtimeClusterStore) releaseGlobalAndKey(_ context.Context, member, keyID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.global, member)
	if keyID != "" {
		delete(s.keys[keyID], member)
	}
	return nil
}

func (s *fakeRealtimeClusterStore) acquireCredential(_ context.Context, member, credential string, limit int) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.fail {
		return false, errors.New("redis unavailable")
	}
	if limit <= 0 {
		return true, nil
	}
	if len(s.creds[credential]) >= limit {
		return false, nil
	}
	if s.creds[credential] == nil {
		s.creds[credential] = make(map[string]struct{})
	}
	s.creds[credential][member] = struct{}{}
	return true, nil
}

func (s *fakeRealtimeClusterStore) releaseCredential(_ context.Context, member, credential string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.creds[credential], member)
	return nil
}

func (s *fakeRealtimeClusterStore) refresh(_ context.Context, member, keyID, credential string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.fail {
		return errors.New("redis unavailable")
	}
	if _, ok := s.global[member]; ok {
		s.refreshed++
	}
	if keyID != "" {
		if _, ok := s.keys[keyID][member]; ok {
			s.refreshed++
		}
	}
	if credential != "" {
		if _, ok := s.creds[credential][member]; ok {
			s.refreshed++
		}
	}
	return nil
}

func (s *fakeRealtimeClusterStore) empty() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.global) != 0 {
		return false
	}
	for _, members := range s.keys {
		if len(members) != 0 {
			return false
		}
	}
	for _, members := range s.creds {
		if len(members) != 0 {
			return false
		}
	}
	return true
}

func TestRealtimeClusterLimitsSharedBetweenReplicas(t *testing.T) {
	t.Run("global cap", func(t *testing.T) {
		store := newFakeRealtimeClusterStore()
		ha, hb := newRealtimeHarness(), newRealtimeHarness()
		a := newRealtimeFixture(t, config.RealtimeProtocolQwen, ha.start(t), 0, func(prx *Proxy) {
			prx.realtimeMaxConcurrentSessions = 1
			prx.realtimeCluster = store
			prx.realtimeCloseGrace = 200 * time.Millisecond
		})
		b := newRealtimeFixture(t, config.RealtimeProtocolQwen, hb.start(t), 0, func(prx *Proxy) {
			prx.realtimeMaxConcurrentSessions = 1
			prx.realtimeCluster = store
			prx.realtimeCloseGrace = 200 * time.Millisecond
		})

		clientA, _, err := a.dial(t, "?model="+realtimeTestModel)
		require.NoError(t, err)
		t.Cleanup(func() { _ = clientA.Close() })
		upstreamA := ha.upstreamConn(t)

		// Replica B sees the slot replica A holds in the shared store.
		_, response, err := b.dial(t, "?model="+realtimeTestModel)
		require.Error(t, err)
		require.NotNil(t, response)
		defer func() { _ = response.Body.Close() }()
		assert.Equal(t, 429, response.StatusCode)

		require.NoError(t, upstreamA.Close())
		waitFor(t, func() bool { return store.empty() })

		clientB, _, err := b.dial(t, "?model="+realtimeTestModel)
		require.NoError(t, err)
		t.Cleanup(func() { _ = clientB.Close() })
		upstreamB := hb.upstreamConn(t)
		_ = upstreamB.Close()
		waitFor(t, func() bool { return store.empty() })
	})

	t.Run("per-key cap", func(t *testing.T) {
		store := newFakeRealtimeClusterStore()
		ha, hb := newRealtimeHarness(), newRealtimeHarness()
		a := newRealtimeFixture(t, config.RealtimeProtocolQwen, ha.start(t), 0, func(prx *Proxy) {
			prx.realtimeKeySessionLimit = 1
			prx.realtimeCluster = store
			prx.realtimeCloseGrace = 200 * time.Millisecond
		})
		b := newRealtimeFixture(t, config.RealtimeProtocolQwen, hb.start(t), 0, func(prx *Proxy) {
			prx.realtimeKeySessionLimit = 1
			prx.realtimeCluster = store
			prx.realtimeCloseGrace = 200 * time.Millisecond
		})
		b.db.tokens["second-key"] = &dbmodels.TokenInfo{
			Token:  "second-hash",
			Models: []string{realtimeTestModel, realtimeTestPlainModel},
		}

		clientA, _, err := a.dial(t, "?model="+realtimeTestModel)
		require.NoError(t, err)
		t.Cleanup(func() { _ = clientA.Close() })
		upstreamA := ha.upstreamConn(t)

		_, response, err := b.dial(t, "?model="+realtimeTestModel)
		require.Error(t, err)
		require.NotNil(t, response)
		defer func() { _ = response.Body.Close() }()
		assert.Equal(t, 429, response.StatusCode)

		// Another key has its own slot on the same replica.
		second, _, err := b.dialWith(t, "?model="+realtimeTestModel,
			http.Header{"Authorization": {"Bearer second-key"}})
		require.NoError(t, err)
		t.Cleanup(func() { _ = second.Close() })
		upstreamB := hb.upstreamConn(t)

		// The refused session took no slot: both live sessions still hold
		// theirs in the shared store.
		store.mu.Lock()
		assert.Len(t, store.global, 2)
		store.mu.Unlock()

		require.NoError(t, upstreamA.Close())
		require.NoError(t, upstreamB.Close())
		waitFor(t, func() bool { return store.empty() })
	})

	t.Run("per-credential cap", func(t *testing.T) {
		store := newFakeRealtimeClusterStore()
		ha, hb := newRealtimeHarness(), newRealtimeHarness()
		a := newRealtimeFixture(t, config.RealtimeProtocolQwen, ha.start(t), 1, func(prx *Proxy) {
			prx.realtimeCluster = store
			prx.realtimeCloseGrace = 200 * time.Millisecond
		})
		b := newRealtimeFixture(t, config.RealtimeProtocolQwen, hb.start(t), 1, func(prx *Proxy) {
			prx.realtimeCluster = store
			prx.realtimeCloseGrace = 200 * time.Millisecond
		})

		clientA, _, err := a.dial(t, "?model="+realtimeTestModel)
		require.NoError(t, err)
		t.Cleanup(func() { _ = clientA.Close() })
		upstreamA := ha.upstreamConn(t)

		_, response, err := b.dial(t, "?model="+realtimeTestModel)
		require.Error(t, err)
		require.NotNil(t, response)
		defer func() { _ = response.Body.Close() }()
		assert.Equal(t, 429, response.StatusCode)

		require.NoError(t, upstreamA.Close())
		waitFor(t, func() bool { return store.empty() })

		clientB, _, err := b.dial(t, "?model="+realtimeTestModel)
		require.NoError(t, err)
		t.Cleanup(func() { _ = clientB.Close() })
		upstreamB := hb.upstreamConn(t)
		_ = upstreamB.Close()
		waitFor(t, func() bool { return store.empty() })
	})
}

func TestRealtimeClusterLimitFallsBackToLocalWhenStoreFails(t *testing.T) {
	store := newFakeRealtimeClusterStore()
	store.setFail(true)
	harness := newRealtimeHarness()
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, harness.start(t), 0, func(prx *Proxy) {
		prx.realtimeMaxConcurrentSessions = 2
		prx.realtimeCluster = store
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	var clients []*websocket.Conn
	var upstreams []*websocket.Conn
	for i := 0; i < 2; i++ {
		client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
		require.NoError(t, err)
		clients = append(clients, client)
		upstreams = append(upstreams, harness.upstreamConn(t))
	}

	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, 429, response.StatusCode, "the local fallback cap still refuses the third session")

	for _, client := range clients {
		_ = client.Close()
	}
	for _, upstream := range upstreams {
		_ = upstream.Close()
	}
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
}

func TestRealtimeClusterKeysShareOneHashSlot(t *testing.T) {
	hashTag := func(key string) string {
		open := strings.IndexByte(key, '{')
		require.NotEqual(t, -1, open, "key %q has no hash tag", key)
		closeIdx := strings.IndexByte(key[open+1:], '}')
		require.NotEqual(t, -1, closeIdx, "key %q has an unclosed hash tag", key)
		return key[open+1 : open+1+closeIdx]
	}

	store := newValkeyRealtimeClusterStore(nil, "air:realtime:", time.Second)
	tag := hashTag(store.globalKey())
	require.NotEmpty(t, tag)
	assert.Equal(t, tag, hashTag(store.keyKey("k1")))
	assert.Equal(t, tag, hashTag(store.credentialKey("alibaba")))

	// An empty namespace gets the default tag instead of an empty "{}" that
	// Redis would ignore and hash the keys into different slots.
	empty := newValkeyRealtimeClusterStore(nil, "", time.Second)
	assert.Equal(t, "{air:realtime:}global", empty.globalKey())
	assert.Equal(t, hashTag(empty.globalKey()), hashTag(empty.credentialKey("alibaba")))

	// A namespace that is already a hash tag is kept as is.
	tagged := newValkeyRealtimeClusterStore(nil, "{rt:}", time.Second)
	assert.Equal(t, "{rt:}global", tagged.globalKey())
	assert.Equal(t, hashTag(tagged.globalKey()), hashTag(tagged.keyKey("k1")))
}

func TestRealtimeLocalFallbackLimit(t *testing.T) {
	cases := []struct {
		configured int
		want       int
	}{
		{-1, -1},
		{0, config.DefaultRealtimeLocalFallbackLimit},
		{2, 2},
		{5, 5},
		{config.DefaultRealtimeLocalFallbackLimit, config.DefaultRealtimeLocalFallbackLimit},
		{50, config.DefaultRealtimeLocalFallbackLimit},
	}
	for _, tc := range cases {
		assert.Equal(t, tc.want, realtimeLocalFallbackLimit(tc.configured), "configured=%d", tc.configured)
	}
}

func TestRealtimeClusterFallbackClampsKeyAndCredentialCapsButKeepsUnlimitedGlobal(t *testing.T) {
	store := newFakeRealtimeClusterStore()
	store.setFail(true)
	prx := &Proxy{
		logger:           testhelpers.NewTestLogger(),
		realtimeCluster:  store,
		realtimeSessions: newRealtimeSessionRegistry(nil),
	}
	ctx := context.Background()

	// Global -1 stays unlimited; the key cap 50 is clamped to the fallback 10.
	for i := 0; i < config.DefaultRealtimeLocalFallbackLimit; i++ {
		cluster, reason := prx.acquireRealtimeGlobalAndKey(ctx, fmt.Sprintf("m%d", i), "k1", 50, -1)
		require.False(t, cluster)
		require.Empty(t, reason)
	}
	_, reason := prx.acquireRealtimeGlobalAndKey(ctx, "m10", "k1", 50, -1)
	assert.Equal(t, realtimeOutcomeKeyLimit, reason, "the key cap is clamped to the per-process fallback")

	// With no per-key cap, an unlimited global cap admits past the fallback.
	for i := 0; i < config.DefaultRealtimeLocalFallbackLimit+5; i++ {
		_, reason := prx.acquireRealtimeGlobalAndKey(ctx, fmt.Sprintf("master%d", i), "", -1, -1)
		require.Empty(t, reason, "global -1 stays unlimited during a Redis outage")
	}

	// The per-credential cap is clamped to the same fallback.
	for i := 0; i < config.DefaultRealtimeLocalFallbackLimit; i++ {
		cluster, admitted := prx.acquireRealtimeCredential(ctx, fmt.Sprintf("c%d", i), "cred-high", 50)
		require.False(t, cluster)
		require.True(t, admitted)
	}
	_, admitted := prx.acquireRealtimeCredential(ctx, "c10", "cred-high", 50)
	assert.False(t, admitted, "the credential cap is clamped to the per-process fallback")
}

func TestRealtimeClusterLeaseIsRefreshed(t *testing.T) {
	store := newFakeRealtimeClusterStore()
	harness := newRealtimeHarness()
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, harness.start(t), 0, func(prx *Proxy) {
		prx.realtimeCluster = store
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})
	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)
	session := fixture.waitSession(t)

	fixture.proxy.refreshRealtimeLease(context.Background(), session.member, session.keyID, session.credential.Name, session.clusterGlobal, session.clusterCredential)
	store.mu.Lock()
	refreshed := store.refreshed
	store.mu.Unlock()
	assert.GreaterOrEqual(t, refreshed, 2, "the global and credential leases are refreshed")

	_ = upstream.Close()
	waitRealtimeRegistryEmpty(t, fixture.proxy.realtimeSessions)
	waitFor(t, func() bool { return store.empty() })
}

// ============================================================================
// Redis integration (skipped unless VALKEY_ADDR is set)
// ============================================================================

func realtimeValkeyClientForTest(t *testing.T) valkey.Client {
	t.Helper()
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set, skipping Redis integration test")
	}
	client, err := valkey.NewClient(valkey.ClientOption{InitAddress: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	t.Cleanup(client.Close)
	return client
}

func TestValkeyRealtimeClusterStoreEnforcesAndReleases(t *testing.T) {
	client := realtimeValkeyClientForTest(t)
	prefix := "test:realtime:" + t.Name() + ":" + time.Now().Format("150405.000000") + ":"
	store := newValkeyRealtimeClusterStore(client, prefix, 5*time.Second)
	ctx := context.Background()

	reason, err := store.acquireGlobalAndKey(ctx, "m1", "k1", 2, 2)
	require.NoError(t, err)
	require.Empty(t, reason)
	reason, err = store.acquireGlobalAndKey(ctx, "m2", "k1", 2, 2)
	require.NoError(t, err)
	require.Empty(t, reason)
	reason, err = store.acquireGlobalAndKey(ctx, "m3", "k1", 2, 2)
	require.NoError(t, err)
	assert.Equal(t, realtimeOutcomeKeyLimit, reason)

	reason, err = store.acquireGlobalAndKey(ctx, "m3", "k2", 2, 2)
	require.NoError(t, err)
	assert.Equal(t, realtimeOutcomeGlobalLimit, reason)

	require.NoError(t, store.releaseGlobalAndKey(ctx, "m1", "k1"))
	reason, err = store.acquireGlobalAndKey(ctx, "m3", "k1", 2, 2)
	require.NoError(t, err)
	assert.Empty(t, reason)

	ok, err := store.acquireCredential(ctx, "m3", "alibaba", 1)
	require.NoError(t, err)
	assert.True(t, ok)
	ok, err = store.acquireCredential(ctx, "m4", "alibaba", 1)
	require.NoError(t, err)
	assert.False(t, ok)
	require.NoError(t, store.releaseCredential(ctx, "m3", "alibaba"))
	ok, err = store.acquireCredential(ctx, "m4", "alibaba", 1)
	require.NoError(t, err)
	assert.True(t, ok)

	// A lease expires when it is not refreshed.
	short := newValkeyRealtimeClusterStore(client, prefix+"exp:", 50*time.Millisecond)
	ok, err = short.acquireCredential(ctx, "m1", "alibaba", 1)
	require.NoError(t, err)
	require.True(t, ok)
	time.Sleep(120 * time.Millisecond)
	ok, err = short.acquireCredential(ctx, "m2", "alibaba", 1)
	require.NoError(t, err)
	assert.True(t, ok, "an expired lease frees the slot")
}
