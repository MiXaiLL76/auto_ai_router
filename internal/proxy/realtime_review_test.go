package proxy

// Tests for the findings of the code review of the realtime mode.
//
// Every test here names the finding it covers: the router's realtime
// session must not be a way around the restrictions the HTTP path
// applies, the money of a session must be booked even when the router ends
// the session, and a session must never be able to make the provider serve
// a model the client did not ask for.

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// waitSession waits for the fixture's live session.
func (f *realtimeFixture) waitSession(t *testing.T) *realtimeSession {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		sessions := f.proxy.realtimeSessions.snapshot()
		if len(sessions) > 0 {
			return sessions[0]
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("no live realtime session")
	return nil
}

// waitFor waits until the condition holds.
func waitFor(t *testing.T, condition func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if condition() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the condition did not hold in time")
}

// readUntil reads the frames the client gets until one of them carries the
// given text, and returns that frame.
func readUntil(t *testing.T, client *websocket.Conn, needle string) []byte {
	t.Helper()
	for {
		_, body, err := client.ReadMessage()
		require.NoError(t, err)
		if strings.Contains(string(body), needle) {
			return body
		}
	}
}

// dialWith opens a session with custom headers (the master key, the
// internal routing headers).
func (f *realtimeFixture) dialWith(t *testing.T, query string, headers http.Header) (*websocket.Conn, *http.Response, error) {
	t.Helper()
	return websocket.DefaultDialer.Dial(
		"ws"+strings.TrimPrefix(f.server.URL, "http")+"/v1/realtime"+query, headers)
}

// fakeReservation is a budget reservation that records what the router
// reserves and gives back. It stands in for the Redis-backed reservation,
// which needs a Redis to be useful in a test.
type fakeReservation struct {
	mu       sync.Mutex
	reserved map[string]float64
	calls    int
	// refuseAt is the number of reservations after which the reservation is
	// refused (-1 = never).
	refuseAt int
}

func newFakeReservation(refuseAt int) *fakeReservation {
	return &fakeReservation{reserved: map[string]float64{}, refuseAt: refuseAt}
}

func (f *fakeReservation) TryReserve(
	_ context.Context, entity string, _, estimatedCost, _ float64,
) (bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	if f.refuseAt >= 0 && f.calls > f.refuseAt {
		return false, nil
	}
	f.reserved[entity] += estimatedCost
	return true, nil
}

func (f *fakeReservation) Reconcile(_ context.Context, entity string, delta float64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.reserved[entity] += delta
	return nil
}

// outstanding returns what the router still holds reserved.
func (f *fakeReservation) outstanding() map[string]float64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make(map[string]float64, len(f.reserved))
	for entity, amount := range f.reserved {
		out[entity] = amount
	}
	return out
}

// ============================================================================
// Finding 1: the writes to the provider are serialized
// ============================================================================

func TestRealtimeUpstreamWritesAreSerialized(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)
	session := fixture.waitSession(t)

	// The client relay and the session's finishing handshake both write to
	// the provider, and gorilla/websocket allows one writer at a time.
	var writers sync.WaitGroup
	for i := 0; i < 8; i++ {
		writers.Add(1)
		go func(i int) {
			defer writers.Done()
			_ = session.writeUpstream(websocket.TextMessage,
				[]byte(`{"type":"session.update","n":`+strconv.Itoa(i)+`}`))
		}(i)
	}
	writers.Wait()

	for i := 0; i < 8; i++ {
		require.NoError(t, upstream.SetReadDeadline(time.Now().Add(5*time.Second)))
		_, body, err := upstream.ReadMessage()
		require.NoError(t, err)
		assert.True(t, json.Valid(body), "the frame arrived whole: %s", body)
	}
}

// ============================================================================
// Finding 2: the identity's own credential restrictions apply
// ============================================================================

func TestRealtimeSessionHonorsTheIdentityDenylist(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	// The key's own metadata excludes the only credential of the model.
	fixture.db.tokens[realtimeTestClient].Metadata = map[string]interface{}{
		dbmodels.CredentialDenylistMetadataField: []string{"alibaba"},
	}

	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusTooManyRequests, response.StatusCode)

	// The provider was never contacted.
	select {
	case conn := <-harness.upConn:
		_ = conn.Close()
		t.Fatal("the provider was contacted for a session that must not use that credential")
	case <-time.After(200 * time.Millisecond):
	}
}

func TestRealtimeSessionHonorsTheIdentityAllowlist(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	// The key may only use a credential that does not exist.
	fixture.db.tokens[realtimeTestClient].Metadata = map[string]interface{}{
		dbmodels.CredentialAllowlistMetadataField: []string{"another-credential"},
	}

	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusServiceUnavailable, response.StatusCode)
}

// ============================================================================
// Finding 3: the internal routing headers are captured and trusted only
// after the master key, and a malformed policy is refused
// ============================================================================

func TestRealtimeSessionHonorsTheTrustedInboundDenylist(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	headers := http.Header{
		"Authorization":           {"Bearer master-key"},
		"Air-Proxy-Client":        {"1"},
		"Air-Credential-Denylist": {`["alibaba"]`},
	}
	_, response, err := fixture.dialWith(t, "?model="+realtimeTestModel, headers)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusTooManyRequests, response.StatusCode)

	select {
	case conn := <-harness.upConn:
		_ = conn.Close()
		t.Fatal("the provider was contacted for a session that must not use that credential")
	case <-time.After(200 * time.Millisecond):
	}
}

func TestRealtimeSessionRefusesAMalformedInboundDenylist(t *testing.T) {
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, "http://example.invalid", 0)

	headers := http.Header{
		"Authorization":           {"Bearer master-key"},
		"Air-Proxy-Client":        {"1"},
		"Air-Credential-Denylist": {"not a list"},
	}
	_, response, err := fixture.dialWith(t, "?model="+realtimeTestModel, headers)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusBadRequest, response.StatusCode)
}

func TestRealtimeSessionIgnoresAnUntrustedInboundDenylist(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	// The header is only trusted from a peer that proved itself with the
	// master key: an ordinary client cannot exclude a credential.
	headers := http.Header{
		"Authorization":           {"Bearer " + realtimeTestClient},
		"Air-Credential-Denylist": {`["alibaba"]`},
	}
	_, response, err := fixture.dialWith(t, "?model="+realtimeTestModel, headers)
	require.NoError(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusSwitchingProtocols, response.StatusCode)
}

// ============================================================================
// Finding 4: a Gemini session ends with the shutdown too
// ============================================================================

func TestRealtimeShutdownClosesGeminiSessions(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolGemini, upstreamURL, 0)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	_ = harness.upstreamConn(t)
	require.Equal(t, 1, fixture.proxy.realtimeSessions.count())

	fixture.proxy.CloseRealtimeSessions(10 * time.Second)

	// The session left the registry.
	assert.Equal(t, 0, fixture.proxy.realtimeSessions.count())

	// The client is told why the session ends, and its socket is closed
	// after that.
	require.NoError(t, client.SetReadDeadline(time.Now().Add(5*time.Second)))
	_, body, err := client.ReadMessage()
	require.NoError(t, err)
	assert.Contains(t, string(body), "server_shutdown")

	_, _, err = client.ReadMessage()
	assert.Error(t, err, "the client's socket is closed")
}

// ============================================================================
// Finding 5: the last usage is booked before the session is settled
// ============================================================================

func TestRealtimeSessionBooksTheLastUsageBeforeItLeavesTheRegistry(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	// The provider reports the usage of the last turn.
	usageFrame := `{"type":"response.done","response":{"usage":{"input_tokens":10,"output_tokens":2}}}`
	require.NoError(t, upstream.WriteMessage(websocket.TextMessage, []byte(usageFrame)))

	// The client goes away: the session ends, but the usage is booked.
	require.NoError(t, client.Close())

	entries := fixture.db.waitEntries(t, 1)
	require.Len(t, entries, 1)
	assert.Equal(t, 10, entries[0].PromptTokens)
	assert.Equal(t, 2, entries[0].CompletionTokens)
	waitFor(t, func() bool { return fixture.proxy.realtimeSessions.count() == 0 })
}

// ============================================================================
// Findings 6 and 7: the Live API's thinking tokens and every modality
// ============================================================================

func TestRealtimeGeminiUsageCountsThoughtsAndEveryModality(t *testing.T) {
	usage := realtimeGeminiUsage{
		PromptTokenCount:   999,
		ResponseTokenCount: 30,
		ThoughtsTokenCount: 12,
		PromptTokensDetails: []realtimeGeminiTokenDetails{
			{Modality: "TEXT", TokenCount: 100},
			{Modality: "AUDIO", TokenCount: 200},
			{Modality: "IMAGE", TokenCount: 30},
			{Modality: "VIDEO", TokenCount: 40},
		},
		ResponseTokensDetails: []realtimeGeminiTokenDetails{
			{Modality: "TEXT", TokenCount: 10},
			{Modality: "AUDIO", TokenCount: 20},
		},
	}

	snapshot := usage.snapshot()

	// Every modality of the turn counts towards the input.
	assert.Equal(t, 370, snapshot.promptTokens)
	assert.Equal(t, 200, snapshot.audioInputTokens)
	assert.Equal(t, 30, snapshot.imageTokens)
	assert.Equal(t, 40, snapshot.videoInputTokens)
	// The thinking tokens are generated tokens: they are part of the
	// completion and stay in the reasoning breakdown as well.
	assert.Equal(t, 42, snapshot.completionTokens)
	assert.Equal(t, 12, snapshot.reasoningTokens)

	tokens := snapshot.tokenUsage()
	assert.Equal(t, 412, tokens.Total())
	assert.Equal(t, 42, tokens.CompletionTokens)
	assert.Equal(t, 30, tokens.ImageTokens)
	assert.Equal(t, 40, tokens.VideoInputTokens)
}

func TestRealtimeGeminiSessionBooksThinkingTokens(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolGemini, upstreamURL, 0)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	usageFrame := `{"usageMetadata":{"promptTokenCount":999,"responseTokenCount":30,"thoughtsTokenCount":12,` +
		`"promptTokensDetails":[{"modality":"TEXT","tokenCount":100},{"modality":"AUDIO","tokenCount":200}],` +
		`"responseTokensDetails":[{"modality":"TEXT","tokenCount":10},{"modality":"AUDIO","tokenCount":20}]}}`
	require.NoError(t, upstream.WriteMessage(websocket.TextMessage, []byte(usageFrame)))

	entries := fixture.db.waitEntries(t, 1)
	require.Len(t, entries, 1)
	// The turn's input is the sum of its modalities, not promptTokenCount.
	assert.Equal(t, 300, entries[0].PromptTokens)
	// The thinking tokens are part of the completion.
	assert.Equal(t, 42, entries[0].CompletionTokens)
	assert.Equal(t, 342, entries[0].TotalTokens)
}

// ============================================================================
// Finding 8: a refused session gives its budget back
// ============================================================================

func TestRealtimeRefusedSessionReleasesItsBudget(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	reservation := newFakeReservation(1)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.budgetReserver = reservation
		prx.budgetReservationEnabled = true
	})

	// Two budget levels: the key's own and its team's. The second one
	// refuses, after the first one has already reserved.
	budget := 1.0
	token := fixture.db.tokens[realtimeTestClient]
	token.MaxBudget = &budget
	token.TeamID = "team-1"
	token.TeamMaxBudget = &budget

	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusPaymentRequired, response.StatusCode)

	// The level that did reserve gave its money back: a refused session
	// must not count against the key's budget.
	for entity, amount := range reservation.outstanding() {
		assert.InDelta(t, 0.0, amount, 1e-9, "the reservation of %s was given back", entity)
	}
}

func TestRealtimeSessionLimitIsCheckedBeforeTheProviderIsDialed(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 1)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	_ = harness.upstreamConn(t)

	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusTooManyRequests, response.StatusCode)

	// The provider was not contacted for the refused session: the limit is
	// checked before the handshake and before any budget is reserved.
	select {
	case conn := <-harness.upConn:
		_ = conn.Close()
		t.Fatal("the provider was contacted for a session that was refused")
	case <-time.After(200 * time.Millisecond):
	}
}

// ============================================================================
// Finding 9: the Gemini credential's own endpoint is used
// ============================================================================

func TestRealtimeGeminiProviderUsesTheConfiguredEndpoint(t *testing.T) {
	cred := &config.CredentialConfig{
		Name:            "gemini",
		Type:            config.ProviderTypeOpenAI,
		APIKey:          "gemini-key",
		RealtimeBaseURL: "https://live.example.test/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
	}

	provider, err := realtimeGeminiAPIProvider(cred, "gemini-4-live-translate")
	require.NoError(t, err)
	assert.Equal(t,
		"wss://live.example.test/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
		provider.url)
	assert.Equal(t, "models/gemini-4-live-translate", provider.setupModel)
	assert.Equal(t, "gemini-key", provider.headers.Get("x-goog-api-key"))
}

func TestRealtimeGeminiProviderKeepsThePublicEndpointByDefault(t *testing.T) {
	cred := &config.CredentialConfig{
		Name:   "gemini",
		Type:   config.ProviderTypeOpenAI,
		APIKey: "gemini-key",
	}

	provider, err := realtimeGeminiAPIProvider(cred, "gemini-4-live-translate")
	require.NoError(t, err)
	assert.Equal(t,
		"wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
		provider.url)
}

func TestRealtimeGeminiProviderRejectsAnUnusableEndpoint(t *testing.T) {
	for _, base := range []string{"://nope", "ftp://example.invalid/realtime", "https://user:pass@example.invalid/live"} {
		cred := &config.CredentialConfig{
			Name:            "gemini",
			Type:            config.ProviderTypeOpenAI,
			APIKey:          "gemini-key",
			RealtimeBaseURL: base,
		}
		_, err := realtimeGeminiAPIProvider(cred, "gemini-4-live-translate")
		assert.Error(t, err, "the endpoint %q must be refused", base)
	}
}

// ============================================================================
// Finding 10: the gauge of the open sessions is kept
// ============================================================================

func TestRealtimeGaugeCountsTheOpenSessions(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		// The gauge is only counted when the metrics are on.
		metrics := monitoring.New(true)
		prx.metrics = metrics
		prx.realtimeSessions.metrics = metrics
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	before := testutil.ToFloat64(monitoring.RealtimeSessionsActive.WithLabelValues("alibaba", realtimeTestModel))

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	_ = harness.upstreamConn(t)

	assert.Equal(t, before+1,
		testutil.ToFloat64(monitoring.RealtimeSessionsActive.WithLabelValues("alibaba", realtimeTestModel)))

	require.NoError(t, client.Close())
	waitFor(t, func() bool {
		return testutil.ToFloat64(monitoring.RealtimeSessionsActive.WithLabelValues("alibaba", realtimeTestModel)) == before
	})
}

// ============================================================================
// Finding 11: a model that is only priced under its provider name is priced
// ============================================================================

func TestRealtimeSessionIsAdmittedWhenOnlyTheRealModelIsPriced(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		// The price exists only under the provider's model name.
		prx.priceRegistry = models.NewModelPriceRegistry()
		prx.priceRegistry.Update(map[string]*models.ModelPrice{
			realtimeTestReal: {
				InputCostPerToken:       0.00000975,
				OutputCostPerToken:      0.000026,
				InputCostPerAudioToken:  0.00000975,
				OutputCostPerAudioToken: 0.000039,
			},
		})
	})

	client, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	require.NotNil(t, response)
	assert.Equal(t, http.StatusSwitchingProtocols, response.StatusCode)
	t.Cleanup(func() { _ = client.Close() })
	_ = harness.upstreamConn(t)
}

// ============================================================================
// Finding 12: a model whose credentials disagree about the protocol is
// refused
// ============================================================================

func TestRealtimeModelWithConflictingProtocolsIsRefused(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	alibaba := config.CredentialConfig{
		Name:            "alibaba",
		Type:            config.ProviderTypeOpenAI,
		APIKey:          "dashscope-key",
		BaseURL:         "http://example.invalid",
		RealtimeBaseURL: "http://example.invalid/api-ws/v1/realtime",
	}
	google := config.CredentialConfig{
		Name:    "google",
		Type:    config.ProviderTypeOpenAI,
		APIKey:  "gemini-key",
		BaseURL: "http://example.invalid",
	}

	manager := models.New(logger, 1000, []config.ModelRPMConfig{
		{
			Name:       realtimeTestModel,
			Model:      realtimeTestReal,
			Credential: "alibaba",
			Realtime:   config.RealtimeProtocolQwen,
		},
		{
			Name:       realtimeTestModel,
			Model:      realtimeTestReal,
			Credential: "google",
			Realtime:   config.RealtimeProtocolGemini,
		},
	})
	manager.LoadModelsFromConfig([]config.CredentialConfig{alibaba, google})

	// The router speaks one protocol per session: it cannot guess which one
	// the selected credential speaks.
	_, ok := manager.RealtimeProtocol(realtimeTestModel)
	assert.False(t, ok)
	assert.True(t, manager.RealtimeProtocolConflict(realtimeTestModel))
}

// ============================================================================
// Finding 13: a session the router ends is finished with the provider too
// ============================================================================

func TestRealtimeTimeoutFinishesTheProviderSession(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixtureWithDuration(
		t, config.RealtimeProtocolQwen, upstreamURL, 0, 300*time.Millisecond,
		func(prx *Proxy) { prx.realtimeCloseGrace = 200 * time.Millisecond })

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	// The provider is told to finish, so it sends its last usage.
	require.NoError(t, upstream.SetReadDeadline(time.Now().Add(10*time.Second)))
	_, body, err := upstream.ReadMessage()
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"session.finish"}`, string(body))

	// The client is told why the session ended.
	require.NoError(t, client.SetReadDeadline(time.Now().Add(10*time.Second)))
	body = readUntil(t, client, "session_timeout")
	assert.Contains(t, string(body), "session_timeout")
}

func TestRealtimeBudgetExhaustionFinishesTheProviderSession(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	// The session's first reservation is allowed, the next one is refused:
	// the budget of the key is exhausted and the session has to end.
	reservation := newFakeReservation(1)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.budgetReserver = reservation
		prx.budgetReservationEnabled = true
		prx.realtimeBudgetInterval = 100 * time.Millisecond
		prx.realtimeCloseGrace = 200 * time.Millisecond
	})

	budget := 1.0
	token := fixture.db.tokens[realtimeTestClient]
	token.MaxBudget = &budget

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	// The provider is told to finish, so it sends its last usage.
	require.NoError(t, upstream.SetReadDeadline(time.Now().Add(10*time.Second)))
	_, body, err := upstream.ReadMessage()
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"session.finish"}`, string(body))

	// The client is told why the session ended.
	require.NoError(t, client.SetReadDeadline(time.Now().Add(10*time.Second)))
	body = readUntil(t, client, "budget_exceeded")
	assert.Contains(t, string(body), "budget_exceeded")

	// The session left the registry.
	waitFor(t, func() bool { return fixture.proxy.realtimeSessions.count() == 0 })
}

// ============================================================================
// Finding 14: the setup message is rewritten whatever its frame type is
// ============================================================================

func TestRealtimeSetupIsRewrittenInABinaryFrame(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolGemini, upstreamURL, 0)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	// The client sends its setup as a binary frame and names another
	// model: the router's own model wins.
	setup := `{"setup":{"model":"models/some-other-model"}}`
	require.NoError(t, client.WriteMessage(websocket.BinaryMessage, []byte(setup)))

	require.NoError(t, upstream.SetReadDeadline(time.Now().Add(5*time.Second)))
	kind, body, err := upstream.ReadMessage()
	require.NoError(t, err)
	assert.Equal(t, websocket.BinaryMessage, kind, "the frame keeps its type")

	var envelope struct {
		Setup struct {
			Model string `json:"model"`
		} `json:"setup"`
	}
	require.NoError(t, json.Unmarshal(body, &envelope))
	assert.Equal(t, "models/"+realtimeTestReal, envelope.Setup.Model)
}

func TestRealtimeSecondSetupIsRefused(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolGemini, upstreamURL, 0)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	require.NoError(t, client.WriteMessage(websocket.TextMessage,
		[]byte(`{"setup":{"model":"models/some-other-model"}}`)))
	require.NoError(t, upstream.SetReadDeadline(time.Now().Add(5*time.Second)))
	_, _, err = upstream.ReadMessage()
	require.NoError(t, err)

	// A second setup would let the client change the model mid-session.
	require.NoError(t, client.WriteMessage(websocket.TextMessage,
		[]byte(`{"setup":{"model":"models/yet-another-model"}}`)))
	require.NoError(t, client.SetReadDeadline(time.Now().Add(5*time.Second)))
	_, body, err := client.ReadMessage()
	require.NoError(t, err)
	assert.Contains(t, string(body), "invalid_request")
}

// ============================================================================
// Finding 15: the spend rows carry the provider's model name
// ============================================================================

func TestRealtimeSessionCarriesTheProviderModelName(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	_ = harness.upstreamConn(t)

	session := fixture.waitSession(t)
	// The spend rows of the session carry the provider's model name, so a
	// rule keyed on it (a cost margin, for instance) matches them.
	assert.Equal(t, realtimeTestReal, session.log.RealModelID)
}

// ============================================================================
// Finding 16: a null setup message must not crash the router
// ============================================================================

func TestRealtimeNullSetupIsRefusedWithoutCrashingTheRouter(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolGemini, upstreamURL, 0)

	// A JSON null unmarshals into a nil map without an error: writing the
	// model into it would panic in the relay goroutine and take the whole
	// router down.
	for _, frame := range []string{"null", `{"setup":null}`} {
		t.Run(frame, func(t *testing.T) {
			client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
			require.NoError(t, err)
			t.Cleanup(func() { _ = client.Close() })
			_ = harness.upstreamConn(t)

			require.NoError(t, client.WriteMessage(websocket.TextMessage, []byte(frame)))

			// The client is told that its setup is invalid.
			require.NoError(t, client.SetReadDeadline(time.Now().Add(5*time.Second)))
			_, body, err := client.ReadMessage()
			require.NoError(t, err)
			assert.Contains(t, string(body), "invalid_request")

			// The session is over.
			waitFor(t, func() bool { return fixture.proxy.realtimeSessions.count() == 0 })
		})
	}

	// The router is still alive: a new session works.
	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	require.NoError(t, client.WriteMessage(websocket.TextMessage,
		[]byte(`{"setup":{"model":"models/some-other-model"}}`)))
	require.NoError(t, upstream.SetReadDeadline(time.Now().Add(5*time.Second)))
	_, body, err := upstream.ReadMessage()
	require.NoError(t, err)
	assert.Contains(t, string(body), realtimeTestReal)
}

// ============================================================================
// Finding 17: the key's tokens are charged once, not twice
// ============================================================================

func TestRealtimeUsageIsChargedToTheKeyTokensOnce(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	limiter := ratelimit.New()
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0, func(prx *Proxy) {
		prx.keyRateLimiter = limiter
		prx.keyRateLimitsEnabled = true
	})

	// The key has a TPM limit, so its tokens are counted.
	tpm := int64(100000)
	token := fixture.db.tokens[realtimeTestClient]
	token.TPMLimit = &tpm

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	usageFrame := `{"type":"response.done","response":{"usage":{"input_tokens":100,"output_tokens":20,` +
		`"input_tokens_details":{"text_tokens":40,"audio_tokens":60},` +
		`"output_tokens_details":{"text_tokens":5,"audio_tokens":15}}}}`
	require.NoError(t, upstream.WriteMessage(websocket.TextMessage, []byte(usageFrame)))

	// The spend row is written (the spend logging is on), and the key's TPM
	// counter grew by exactly the reported tokens -- not by twice that.
	entries := fixture.db.waitEntries(t, 1)
	require.Len(t, entries, 1)
	assert.Equal(t, 120, entries[0].PromptTokens+entries[0].CompletionTokens)

	const entity = "token:client-hash"
	waitFor(t, func() bool { return limiter.GetCurrentTPM(entity) > 0 })
	assert.Equal(t, 120, limiter.GetCurrentTPM(entity),
		"the tokens of a realtime report are charged once")
}
