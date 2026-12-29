package proxy

// Tests of the realtime session mode (GET /v1/realtime): the provider's
// handshake, the usage mappers, the refusals that happen before the 101 and
// the spend rows a running session writes.

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	realtimeTestModel      = "live-translate"
	realtimeTestPlainModel = "plain-chat"
	realtimeTestReal       = "qwen3.8-livetranslate-flash-realtime"
	realtimeTestClient     = "client-key"
)

// realtimeTestDB captures the spend rows a realtime session writes.
type realtimeTestDB struct {
	*clientAuthTestDB
	mu      sync.Mutex
	entries []*dbmodels.SpendLogEntry
}

func (d *realtimeTestDB) SpendLoggingEnabled() bool { return true }

func (d *realtimeTestDB) LogSpend(entry *dbmodels.SpendLogEntry) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.entries = append(d.entries, entry)
	return nil
}

// waitEntries waits for the given number of spend rows and returns all of
// them.
func (d *realtimeTestDB) waitEntries(t *testing.T, count int) []*dbmodels.SpendLogEntry {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		d.mu.Lock()
		got := len(d.entries)
		d.mu.Unlock()
		if got >= count {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]*dbmodels.SpendLogEntry(nil), d.entries...)
}

// realtimeHarness is the provider side of a realtime session.
type realtimeHarness struct {
	upConn  chan *websocket.Conn
	upPaths chan *http.Request
}

func newRealtimeHarness() *realtimeHarness {
	return &realtimeHarness{
		upConn:  make(chan *websocket.Conn, 4),
		upPaths: make(chan *http.Request, 4),
	}
}

// start runs the provider and returns its URL.
func (h *realtimeHarness) start(t *testing.T) string {
	t.Helper()
	done := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case h.upPaths <- r.Clone(r.Context()):
		default:
		}
		conn, err := wsUpgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = conn.Close() }()
		select {
		case h.upConn <- conn:
		default:
		}
		// The provider must not read the connection: the test reads the
		// frames itself, and a WebSocket has a single reader.
		<-done
	}))
	t.Cleanup(server.Close)
	// The cleanup functions run in reverse order, so the provider is
	// released before the server waits for it.
	t.Cleanup(func() { close(done) })
	return server.URL
}

// upstreamConn waits for the provider handshake and returns the connection.
func (h *realtimeHarness) upstreamConn(t *testing.T) *websocket.Conn {
	t.Helper()
	select {
	case conn := <-h.upConn:
		return conn
	case <-time.After(5 * time.Second):
		t.Fatal("no realtime upstream handshake")
		return nil
	}
}

// upstreamRequest returns the handshake request the router made.
func (h *realtimeHarness) upstreamRequest(t *testing.T) *http.Request {
	t.Helper()
	select {
	case req := <-h.upPaths:
		return req
	case <-time.After(5 * time.Second):
		t.Fatal("no realtime upstream handshake request")
		return nil
	}
}

// realtimeFixture is a router with one realtime model and one provider.
type realtimeFixture struct {
	proxy  *Proxy
	db     *realtimeTestDB
	server *httptest.Server
}

// newRealtimeFixture builds a router whose realtime credential points at the
// given provider URL.
//
// sessionLimit is the number of concurrent sessions the credential admits
// (0 = the default cap, DefaultRealtimeSessionLimit; -1 = unlimited).
func newRealtimeFixture(t *testing.T, protocol string, upstreamURL string, sessionLimit int, options ...func(*Proxy)) *realtimeFixture {
	t.Helper()
	return newRealtimeFixtureWithDuration(t, protocol, upstreamURL, sessionLimit, 0, options...)
}

// newRealtimeFixtureWithDuration builds a router whose realtime sessions
// are capped at the given duration (0 = the router's default).
func newRealtimeFixtureWithDuration(
	t *testing.T,
	protocol string,
	upstreamURL string,
	sessionLimit int,
	maxDuration time.Duration,
	options ...func(*Proxy),
) *realtimeFixture {
	t.Helper()
	logger := testhelpers.NewTestLogger()
	cred := config.CredentialConfig{
		Name:                 "alibaba",
		Type:                 config.ProviderTypeOpenAI,
		APIKey:               "dashscope-key",
		BaseURL:              upstreamURL,
		RealtimeBaseURL:      upstreamURL + "/api-ws/v1/realtime",
		RPM:                  1000,
		TPM:                  1000000,
		RealtimeSessionLimit: sessionLimit,
	}
	manager := models.New(logger, 1000, []config.ModelRPMConfig{
		{
			Name:               realtimeTestModel,
			Model:              realtimeTestReal,
			Credential:         "alibaba",
			RPM:                1000,
			TPM:                1000000,
			Realtime:           protocol,
			MaxSessionDuration: maxDuration,
		},
		{
			// A model of the same credential that is not served over a
			// realtime session.
			Name:       realtimeTestPlainModel,
			Model:      "gpt-4o-mini",
			Credential: "alibaba",
			RPM:        1000,
			TPM:        1000000,
		},
	})
	return newRealtimePoolFixture(t, manager, []config.CredentialConfig{cred}, options...)
}

func newRealtimePoolFixture(t *testing.T, manager *models.Manager, creds []config.CredentialConfig, options ...func(*Proxy)) *realtimeFixture {
	t.Helper()
	manager.LoadModelsFromConfig(creds)
	manager.SetCredentials(creds)

	builder := NewTestProxyBuilder().
		WithCredentials(creds...).
		WithMasterKey("master-key")
	builder.config.ModelManager = manager
	prx := builder.Build()
	prx.modelManager = manager

	db := &realtimeTestDB{clientAuthTestDB: &clientAuthTestDB{
		tokens: map[string]*dbmodels.TokenInfo{
			realtimeTestClient: {
				Token:  "client-hash",
				Models: []string{realtimeTestModel, realtimeTestPlainModel},
			},
		},
		errors: make(map[string]error),
	}}
	prx.LiteLLMDB = db
	prx.strictAllTeamModelsACL = true
	prx.priceRegistry = models.NewModelPriceRegistry()
	prx.priceRegistry.Update(map[string]*models.ModelPrice{
		realtimeTestModel: {
			InputCostPerToken:       0.00000975,
			OutputCostPerToken:      0.000026,
			InputCostPerAudioToken:  0.00000975,
			OutputCostPerAudioToken: 0.000039,
			InputCostPerImageToken:  0.000000715,
		},
	})
	for _, option := range options {
		option(prx)
	}

	server := httptest.NewServer(http.HandlerFunc(prx.HandleRealtimeWebSocket))
	t.Cleanup(server.Close)
	return &realtimeFixture{proxy: prx, db: db, server: server}
}

// dial opens the client's session.
func (f *realtimeFixture) dial(t *testing.T, query string) (*websocket.Conn, *http.Response, error) {
	t.Helper()
	headers := http.Header{"Authorization": {"Bearer " + realtimeTestClient}}
	return websocket.DefaultDialer.Dial("ws"+strings.TrimPrefix(f.server.URL, "http")+"/v1/realtime"+query, headers)
}

// ============================================================================
// Provider handshake
// ============================================================================

func TestRealtimeQwenProviderUsesWorkspaceEndpointAndBearerToken(t *testing.T) {
	cred := &config.CredentialConfig{
		Name:            "alibaba",
		Type:            config.ProviderTypeOpenAI,
		APIKey:          "dashscope-key",
		RealtimeBaseURL: "https://dashscope-ws.cn-beijing.aliyuncs.com/api-ws/v1/realtime",
	}
	provider, err := realtimeQwenProvider(cred, realtimeTestReal)
	require.NoError(t, err)
	assert.Equal(t,
		"wss://dashscope-ws.cn-beijing.aliyuncs.com/api-ws/v1/realtime?model="+realtimeTestReal,
		provider.url)
	assert.Equal(t, "Bearer dashscope-key", provider.headers.Get("Authorization"))
	// Qwen takes the model in the URL, so the client's frames need no patch.
	assert.Empty(t, provider.setupModel)
}

func TestRealtimeQwenProviderRejectsUnusableBaseURL(t *testing.T) {
	tests := []struct {
		name string
		base string
	}{
		{name: "empty", base: ""},
		{name: "not a URL", base: "://nope"},
		{name: "unsupported scheme", base: "ftp://example.invalid/realtime"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := realtimeQwenProvider(&config.CredentialConfig{
				Name:            "alibaba",
				APIKey:          "key",
				RealtimeBaseURL: tt.base,
			}, realtimeTestReal)
			require.Error(t, err)
		})
	}
}

func TestRealtimeGeminiAPIProviderUsesLiveEndpointAndAPIKeyHeader(t *testing.T) {
	provider, err := realtimeGeminiAPIProvider(&config.CredentialConfig{
		Name:   "gemini",
		Type:   config.ProviderTypeGemini,
		APIKey: "gemini-key",
	}, "gemini-4-live-translate")
	require.NoError(t, err)
	assert.Equal(t,
		"wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
		provider.url)
	assert.Equal(t, "gemini-key", provider.headers.Get("x-goog-api-key"))
	// The key must not end up in the URL: URLs are logged by the provider
	// and by every proxy in between.
	assert.NotContains(t, provider.url, "gemini-key")
	assert.Equal(t, "models/gemini-4-live-translate", provider.setupModel)
}

func TestRealtimeVertexEndpointUsesGlobalLocationAndQualifiedModel(t *testing.T) {
	endpoint, setupModel, err := realtimeVertexEndpoint(&config.CredentialConfig{
		Name:      "vertex",
		Type:      config.ProviderTypeVertexAI,
		ProjectID: "my-project",
	}, "gemini-4-live-translate")
	require.NoError(t, err)
	assert.Equal(t,
		"wss://aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
		endpoint)
	assert.Equal(t,
		"projects/my-project/locations/global/publishers/google/models/gemini-4-live-translate",
		setupModel)
}

func TestRealtimeVertexEndpointRejectsRegionalLocation(t *testing.T) {
	_, _, err := realtimeVertexEndpoint(&config.CredentialConfig{
		Name:      "vertex",
		Type:      config.ProviderTypeVertexAI,
		ProjectID: "my-project",
		Location:  "europe-west4",
	}, "gemini-4-live-translate")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "global")
}

func TestRealtimeVertexEndpointRequiresProject(t *testing.T) {
	_, _, err := realtimeVertexEndpoint(&config.CredentialConfig{
		Name: "vertex",
		Type: config.ProviderTypeVertexAI,
	}, "gemini-4-live-translate")
	require.Error(t, err)
}

func TestRealtimeProviderRejectsUnknownProtocol(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	_, err := prx.realtimeProviderFor("nonsense", &config.CredentialConfig{Name: "x"}, realtimeTestReal)
	require.Error(t, err)
}

// ============================================================================
// Usage mappers
// ============================================================================

func TestRealtimeQwenUsageIsCumulativeAndBookedAsDelta(t *testing.T) {
	first := `{"type":"response.done","response":{"usage":{"input_tokens":100,"output_tokens":20,` +
		`"input_tokens_details":{"text_tokens":40,"audio_tokens":60},` +
		`"output_tokens_details":{"text_tokens":5,"audio_tokens":15}}}}`
	// The second report is cumulative: the session total, not the delta.
	second := `{"type":"response.done","response":{"usage":{"input_tokens":300,"output_tokens":60,` +
		`"input_tokens_details":{"text_tokens":100,"audio_tokens":200},` +
		`"output_tokens_details":{"text_tokens":10,"audio_tokens":50}}}}`

	usage := parseQwenUsage(t, first)
	assert.Equal(t, 100, usage.promptTokens)
	assert.Equal(t, 60, usage.audioInputTokens)
	assert.Equal(t, 20, usage.completionTokens)
	assert.Equal(t, 15, usage.audioOutputTokens)

	delta := parseQwenUsage(t, second).subtract(usage)
	assert.Equal(t, 200, delta.promptTokens, "the delta is the difference to the previous report")
	assert.Equal(t, 140, delta.audioInputTokens)
	assert.Equal(t, 40, delta.completionTokens)
	assert.Equal(t, 35, delta.audioOutputTokens)

	// A provider that reports less than before must not produce a negative
	// delta (a reset session).
	reset := parseQwenUsage(t, first).subtract(parseQwenUsage(t, second))
	assert.Equal(t, 0, reset.promptTokens)
	assert.Equal(t, 0, reset.completionTokens)
}

func TestRealtimeQwenUsageCountsVideoFramesAsImageTokens(t *testing.T) {
	frame := `{"type":"response.done","response":{"usage":{"input_tokens":100,"output_tokens":10,` +
		`"input_tokens_details":{"text_tokens":40,"audio_tokens":40,"video_tokens":20}}}}`
	usage := parseQwenUsage(t, frame)
	assert.Equal(t, 100, usage.promptTokens)
	assert.Equal(t, 20, usage.imageTokens)
}

func TestRealtimeGeminiUsageCountsTextAndAudioInput(t *testing.T) {
	frame := `{"usageMetadata":{"promptTokenCount":900,"responseTokenCount":40,"totalTokenCount":940,` +
		`"promptTokensDetails":[{"modality":"TEXT","tokenCount":100},{"modality":"AUDIO","tokenCount":800}],` +
		`"responseTokensDetails":[{"modality":"TEXT","tokenCount":10},{"modality":"AUDIO","tokenCount":30}]}}`
	var parsed realtimeGeminiFrame
	require.NoError(t, json.Unmarshal([]byte(frame), &parsed))
	require.NotNil(t, parsed.UsageMetadata)

	usage := parsed.UsageMetadata.snapshot()
	// The Live API bills the whole context of the turn, so the input is the
	// sum of the modalities -- not promptTokenCount.
	assert.Equal(t, 900, usage.promptTokens)
	assert.Equal(t, 800, usage.audioInputTokens)
	assert.Equal(t, 40, usage.completionTokens)
	assert.Equal(t, 30, usage.audioOutputTokens)
	assert.Equal(t, 10, usage.outputTextTokens)
}

// parseQwenUsage reads a Qwen frame the way the session does.
func parseQwenUsage(t *testing.T, body string) realtimeUsageSnapshot {
	t.Helper()
	var frame realtimeQwenFrame
	require.NoError(t, json.Unmarshal([]byte(body), &frame))
	require.NotNil(t, frame.Response.Usage)
	return frame.Response.Usage.snapshot()
}

// ============================================================================
// Refusals before the upgrade
// ============================================================================

func TestRealtimeRefusesUnknownModelBeforeUpgrade(t *testing.T) {
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, "http://example.invalid", 0)
	_, response, err := fixture.dial(t, "?model=not-a-model")
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusNotFound, response.StatusCode)
}

func TestRealtimeRefusesModelWithoutRealtimeFlag(t *testing.T) {
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, "http://example.invalid", 0)

	_, response, err := fixture.dial(t, "?model="+realtimeTestPlainModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusBadRequest, response.StatusCode)
}

func TestRealtimeRefusesModelWithoutPrice(t *testing.T) {
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, "http://example.invalid", 0)
	fixture.proxy.priceRegistry = models.NewModelPriceRegistry()

	_, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusServiceUnavailable, response.StatusCode)
}

func TestRealtimeRefusesUnknownClientKey(t *testing.T) {
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, "http://example.invalid", 0)
	headers := http.Header{"Authorization": {"Bearer wrong-key"}}
	_, response, err := websocket.DefaultDialer.Dial(
		"ws"+strings.TrimPrefix(fixture.server.URL, "http")+"/v1/realtime?model="+realtimeTestModel, headers)
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusUnauthorized, response.StatusCode)
}

func TestRealtimeRequiresModelParameter(t *testing.T) {
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, "http://example.invalid", 0)
	_, response, err := fixture.dial(t, "")
	require.Error(t, err)
	require.NotNil(t, response)
	defer func() { _ = response.Body.Close() }()
	assert.Equal(t, http.StatusBadRequest, response.StatusCode)
}

// ============================================================================
// A running session
// ============================================================================

func TestRealtimeSessionRelaysFramesAndBooksUsageDelta(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	client, response, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	require.NotNil(t, response)
	assert.Equal(t, http.StatusSwitchingProtocols, response.StatusCode)
	t.Cleanup(func() { _ = client.Close() })

	// The handshake with the provider carries the provider's key and the
	// real model name -- never the client's key.
	upstreamRequest := harness.upstreamRequest(t)
	assert.Equal(t, "/api-ws/v1/realtime", upstreamRequest.URL.Path)
	assert.Equal(t, realtimeTestReal, upstreamRequest.URL.Query().Get("model"))
	assert.Equal(t, "Bearer dashscope-key", upstreamRequest.Header.Get("Authorization"))
	assert.Empty(t, upstreamRequest.Header.Get("Cookie"))
	upstream := harness.upstreamConn(t)

	// The client's frames reach the provider unchanged.
	frame := `{"type":"session.update","session":{"modalities":["text","audio"]}}`
	require.NoError(t, client.WriteMessage(websocket.TextMessage, []byte(frame)))
	require.NoError(t, upstream.SetReadDeadline(time.Now().Add(5*time.Second)))
	_, relayed, err := upstream.ReadMessage()
	require.NoError(t, err)
	assert.JSONEq(t, frame, string(relayed))

	// The provider's usage frame reaches the client and is booked.
	usageFrame := `{"type":"response.done","response":{"usage":{"input_tokens":100,"output_tokens":20,` +
		`"input_tokens_details":{"text_tokens":40,"audio_tokens":60},` +
		`"output_tokens_details":{"text_tokens":5,"audio_tokens":15}}}}`
	require.NoError(t, upstream.WriteMessage(websocket.TextMessage, []byte(usageFrame)))
	require.NoError(t, client.SetReadDeadline(time.Now().Add(5*time.Second)))
	_, delivered, err := client.ReadMessage()
	require.NoError(t, err)
	assert.JSONEq(t, usageFrame, string(delivered))

	entries := fixture.db.waitEntries(t, 1)
	require.Len(t, entries, 1)
	entry := entries[0]
	assert.Equal(t, "arealtime", entry.CallType)
	assert.Equal(t, 100, entry.PromptTokens)
	assert.Equal(t, 20, entry.CompletionTokens)
	assert.Greater(t, entry.Spend, 0.0)
	// The audio share is priced at the audio rate: 60 in + 15 out.
	wantSpend := 40*0.00000975 + 60*0.00000975 + 5*0.000026 + 15*0.000039
	assert.InDelta(t, wantSpend, entry.Spend, 1e-9)
}

func TestRealtimeSessionBooksOnlyTheDeltaOfCumulativeUsage(t *testing.T) {
	harness := newRealtimeHarness()
	upstreamURL := harness.start(t)
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, upstreamURL, 0)

	client, _, err := fixture.dial(t, "?model="+realtimeTestModel)
	require.NoError(t, err)
	t.Cleanup(func() { _ = client.Close() })
	upstream := harness.upstreamConn(t)

	first := `{"type":"response.done","response":{"usage":{"input_tokens":100,"output_tokens":20,` +
		`"input_tokens_details":{"text_tokens":40,"audio_tokens":60},` +
		`"output_tokens_details":{"text_tokens":5,"audio_tokens":15}}}}`
	second := `{"type":"response.done","response":{"usage":{"input_tokens":300,"output_tokens":60,` +
		`"input_tokens_details":{"text_tokens":100,"audio_tokens":200},` +
		`"output_tokens_details":{"text_tokens":10,"audio_tokens":50}}}}`
	require.NoError(t, upstream.WriteMessage(websocket.TextMessage, []byte(first)))
	require.NoError(t, upstream.WriteMessage(websocket.TextMessage, []byte(second)))

	entries := fixture.db.waitEntries(t, 2)
	require.Len(t, entries, 2)
	// The second row is the difference to the first report, not the whole
	// session total again.
	assert.Equal(t, 100, entries[0].PromptTokens)
	assert.Equal(t, 200, entries[1].PromptTokens)
	assert.Equal(t, 20, entries[0].CompletionTokens)
	assert.Equal(t, 40, entries[1].CompletionTokens)
}

func TestRealtimeSessionLimitRefusesTheExcessSession(t *testing.T) {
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
}

func TestRealtimeModelIsRefusedOnHTTPEndpoints(t *testing.T) {
	fixture := newRealtimeFixture(t, config.RealtimeProtocolQwen, "http://example.invalid", 0)
	body := `{"model":"` + realtimeTestModel + `","messages":[{"role":"user","content":"hi"}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+realtimeTestClient)
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	fixture.proxy.ProxyRequest(w, req)

	assert.Equal(t, http.StatusBadRequest, w.Code)
	assert.Contains(t, w.Body.String(), "/v1/realtime")
}

func TestRealtimeCallTypeIsArealtime(t *testing.T) {
	// The spend route of a realtime session: LiteLLM names its realtime
	// rows after the endpoint.
	assert.Equal(t, "arealtime", litellmCallType("/v1/realtime"))
}
