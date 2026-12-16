package proxy

import (
	"bytes"
	"context"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/accountevents"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// reportedEvent is one call reportHealth made, captured without a broker.
type reportedEvent struct {
	credential, provider, model    string
	statusCode, providerStatusCode int
	retryAfterSeconds              int
	reason, throttleKind           string
	group                          *accountevents.GroupInfo
}

type fakeAccountEvents struct{ reported []reportedEvent }

func (f *fakeAccountEvents) Report(credential, provider, model string, statusCode int, retryAfterSeconds int, reason string, providerStatusCode int, throttleKind string, group ...accountevents.GroupInfo) {
	ev := reportedEvent{
		credential:         credential,
		provider:           provider,
		model:              model,
		statusCode:         statusCode,
		providerStatusCode: providerStatusCode,
		retryAfterSeconds:  retryAfterSeconds,
		reason:             reason,
		throttleKind:       throttleKind,
	}
	if len(group) > 0 {
		ev.group = &group[0]
	}
	f.reported = append(f.reported, ev)
}

// reportHealth is where every provider outcome that reaches the worker is
// tagged. A 429 carries the subtype read from the body; anything else carries
// none, so the worker's status-only policy cannot pick up a stale kind.
func TestReportHealthTagsThrottleKind(t *testing.T) {
	tests := []struct {
		name string
		body string
		want string
	}{
		{
			name: "bedrock daily quota",
			body: `{"message":"Too many tokens per day, please wait before trying again."}`,
			want: "daily_quota",
		},
		{
			name: "alibaba burst",
			body: `{"code":"Throttling.BurstRate","message":"Request rate increased too quickly."}`,
			want: "burst",
		},
		{
			name: "alibaba allocated quota",
			body: `{"error":{"message":"Allocated quota exceeded, please increase your quota limit. https://www.alibabacloud.com/help/en/model-studio/error-code#token-limit","code":"insufficient_quota"}}`,
			want: "quota_allocation",
		},
		{
			name: "gemini monthly cap",
			body: `{"error":{"code":429,"message":"Your billing account has exceeded its monthly spending cap.","status":"RESOURCE_EXHAUSTED"}}`,
			want: "billing_cap",
		},
		{
			name: "moonshot overloaded",
			body: `{"error":{"message":"The engine is currently overloaded, please try again later","type":"engine_overloaded_error"}}`,
			want: "capacity",
		},
		{
			name: "generic rate limit",
			body: `{"error":{"message":"Rate limit exceeded","code":"rate_limit_exceeded"}}`,
			want: "per_minute",
		},
		{
			// The body says nothing; the 30-second Retry-After the call passes
			// is the provider's own statement of the window, so the kind is no
			// longer "unknown" -- the worker would otherwise ban a stated
			// window for its ordinary cooldown instead of the stated one.
			name: "unreadable body with a window header",
			body: ``,
			want: "per_minute",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			events := &fakeAccountEvents{}
			prx := &Proxy{events: events}

			prx.reportHealth(context.Background(), 0, &config.CredentialConfig{Name: "cred-1"}, "claude", http.StatusTooManyRequests, 30, []byte(tc.body))

			require.Len(t, events.reported, 1)
			assert.Equal(t, tc.want, events.reported[0].throttleKind)
			assert.Equal(t, http.StatusTooManyRequests, events.reported[0].statusCode)
		})
	}
}

// A provider whose error body may echo the caller's own credential back
// (CometAPI, ProMan -- what shouldMaskUpstreamErrors exists for) must not have
// that text published through the attempt's message: it reaches the spend event
// and a durable ClickHouse column, sinks broader than the admin page.
func TestReportHealthMasksTheProviderMessageForEchoingProviders(t *testing.T) {
	const leaky = `{"error":{"message":"Rate limit exceeded for key sk-LEAKED-UPSTREAM-KEY, please retry in 30s"}}`

	for _, tc := range []struct {
		name     string
		cred     *config.CredentialConfig
		wantsRaw bool
	}{
		{"cometapi is masked", &config.CredentialConfig{Name: "comet-cred", Type: config.ProviderTypeCometAPI}, false},
		{"pro man is masked", &config.CredentialConfig{Name: "proman-cred", Type: config.ProviderTypeProMan}, false},
		{"a plain provider keeps its own words", &config.CredentialConfig{Name: "openai-cred", Type: config.ProviderTypeOpenAI}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := httputil.WithAttempts(context.Background())
			attempt := httputil.AttemptsFrom(ctx).Begin(tc.cred.Name)
			prx := &Proxy{}
			prx.reportHealth(ctx, attempt, tc.cred, "gpt-4o",
				http.StatusTooManyRequests, 0, []byte(leaky))

			list := httputil.AttemptsFrom(ctx).List(tc.cred.Name, time.Now())
			require.Len(t, list, 1)
			if tc.wantsRaw {
				assert.Contains(t, list[0].ThrottleMessage, "sk-LEAKED-UPSTREAM-KEY",
					"a plain provider's own message is the point of the field")
				return
			}
			assert.NotContains(t, list[0].ThrottleMessage, "sk-LEAKED-UPSTREAM-KEY",
				"the credential must not reach the attempt's message")
			assert.NotEmpty(t, list[0].ThrottleMessage, "the kind is still recorded")
			assert.NotEmpty(t, list[0].ThrottleKind)
		})
	}
}

func TestReportHealthHasNoThrottleKindOutside429(t *testing.T) {
	events := &fakeAccountEvents{}
	prx := &Proxy{events: events}

	prx.reportHealth(context.Background(), 0, &config.CredentialConfig{Name: "cred-1"}, "gpt-4o", http.StatusInternalServerError, 0,
		[]byte(`{"error":{"message":"Rate limit exceeded"}}`))

	require.Len(t, events.reported, 1)
	assert.Empty(t, events.reported[0].throttleKind)
	assert.Equal(t, http.StatusInternalServerError, events.reported[0].statusCode)
}

// A provider 429 that takes the ordinary reporting path is tagged from the
// same body the ban signal reads.
func TestRecordProviderResponseReportsThrottleKind(t *testing.T) {
	credential := config.CredentialConfig{
		Name: "alibaba", Type: config.ProviderTypeOpenAI, BaseURL: "https://alibaba.example", APIKey: "k", RPM: 100,
	}
	prx := NewTestProxyBuilder().WithCredentials(credential).Build()
	events := &fakeAccountEvents{}
	prx.events = events

	body := []byte(`{"code":"Throttling.BurstRate","message":"Request rate increased too quickly. To ensure system stability, please adjust your client logic to scale requests more smoothly over time."}`)
	matched := prx.recordProviderResponse(context.Background(), 0, &credential, "qwen", "qwen-max",
		http.StatusTooManyRequests, nil, body)

	require.False(t, matched, "a plain burst is not the Bedrock daily quota tracker's business")
	require.Len(t, events.reported, 1)
	assert.Equal(t, "burst", events.reported[0].throttleKind)
	assert.Equal(t, http.StatusTooManyRequests, events.reported[0].statusCode)
}

// The Bedrock daily-quota branch returns early (it banned the pair itself).
// It used to return BEFORE reportHealth, so the worker never saw the one 429
// whose ban duration it most needs; the event must reach it, tagged
// daily_quota, even on that path.
func TestRecordProviderResponseReportsBedrockDailyQuota(t *testing.T) {
	credential := config.CredentialConfig{
		Name: "bedrock-a", Type: config.ProviderTypeBedrock, BaseURL: "https://bedrock-a.example", APIKey: "a", RPM: 100,
	}
	prx := NewTestProxyBuilder().WithCredentials(credential).Build()
	events := &fakeAccountEvents{}
	prx.events = events

	body := []byte(`{"__type":"ThrottlingException","message":"Too many tokens per day"}`)
	matched := prx.recordProviderResponse(context.Background(), 0, &credential, "claude-opus", "anthropic.claude-opus-v1:0",
		http.StatusTooManyRequests, http.Header{"Retry-After": []string{"3600"}}, body)

	require.True(t, matched)
	require.Len(t, events.reported, 1)
	event := events.reported[0]
	assert.Equal(t, "daily_quota", event.throttleKind)
	assert.Equal(t, "bedrock", event.provider)
	assert.Equal(t, "bedrock-a", event.credential)
	assert.Equal(t, http.StatusTooManyRequests, event.statusCode)
	assert.Equal(t, 3600, event.retryAfterSeconds)
}

// The body production actually carries is the bare {"message":"Too many
// tokens per day..."} with no __type. The local Bedrock tracker's detector
// requires "ThrottlingException", so it does not claim this body (matched is
// false, and its long local ban does not fire -- a pre-existing gap). The
// worker must still be told the kind: the general reportHealth at the bottom
// of recordProviderResponse classifies the same body as daily_quota, and this
// test pins that, so the PR's contract does not silently regress when the
// synthetic ThrottlingException body stops resembling production.
func TestRecordProviderResponseReportsBedrockBareDailyQuota(t *testing.T) {
	credential := config.CredentialConfig{
		Name: "bedrock-a", Type: config.ProviderTypeBedrock, BaseURL: "https://bedrock-a.example", APIKey: "a", RPM: 100,
	}
	prx := NewTestProxyBuilder().WithCredentials(credential).Build()
	events := &fakeAccountEvents{}
	prx.events = events

	body := []byte(`{"message":"Too many tokens per day, please wait before trying again."}`)
	matched := prx.recordProviderResponse(context.Background(), 0, &credential, "", "anthropic.:0",
		http.StatusTooManyRequests, nil, body)

	require.False(t, matched, "the local tracker's detector requires ThrottlingException")
	require.Len(t, events.reported, 1)
	assert.Equal(t, "daily_quota", events.reported[0].throttleKind)
	assert.Equal(t, http.StatusTooManyRequests, events.reported[0].statusCode)
}

// The kind has to reach the attempt that carried the 429, not only the event
// and the metric: the spend row keeps one row an attempt, and the attempt is
// what tells a per-minute window from a daily quota in the history -- both
// are a 429 there.
//
// The attempt is named by its number: the caller knows which attempt it is
// reporting, so the kind lands on that attempt and not on another one.
func TestThrottleKindLandsOnTheAttemptThatCarriedThe429(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"message":"Too many tokens per day, please wait before trying again."}`))
	}))
	defer upstream.Close()

	ctx := httputil.WithAttempts(context.Background())
	attempts := httputil.AttemptsFrom(ctx)
	number := attempts.Begin("bedrock-a")

	// A real round trip, so the attempt carries the provider's own status.
	client := httputil.NewHTTPClient(httputil.DefaultHTTPClientConfig())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, upstream.URL, nil)
	require.NoError(t, err)
	resp, err := client.Do(req)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	prx := &Proxy{}
	prx.reportHealth(ctx, number, &config.CredentialConfig{Name: "bedrock-a"}, "claude", http.StatusTooManyRequests, 0,
		[]byte(`{"message":"Too many tokens per day, please wait before trying again."}`))

	list := attempts.List("bedrock-a", time.Now())
	require.Len(t, list, 1)
	assert.Equal(t, http.StatusTooManyRequests, list[0].Status)
	assert.Equal(t, "daily_quota", list[0].ThrottleKind)
}

// A provider that hides a rate limit in the body of a 200 -- a stream that
// says "too many tokens per minute" after a 200 -- is a 429 the router reads
// out of the body. The attempt keeps the 200 the provider answered (that is
// what happened on the wire) and takes the kind of the 429 the router found:
// the attempt's status cannot be the gate here, or the kind of every 429
// hidden in a 200 would be lost.
func TestThrottleKindLandsOnTheAttemptThatAnswered200(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`data: {"error":{"message":"Too many tokens per minute","code":"rate_limit_exceeded"}}` + "\n\n"))
	}))
	defer upstream.Close()

	ctx := httputil.WithAttempts(context.Background())
	attempts := httputil.AttemptsFrom(ctx)
	number := attempts.Begin("bedrock-a")

	client := httputil.NewHTTPClient(httputil.DefaultHTTPClientConfig())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, upstream.URL, nil)
	require.NoError(t, err)
	resp, err := client.Do(req)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	prx := &Proxy{}
	prx.reportHealth(ctx, number, &config.CredentialConfig{Name: "bedrock-a"}, "claude", http.StatusTooManyRequests, 0,
		[]byte(`{"error":{"message":"Too many tokens per minute","code":"rate_limit_exceeded"}}`))

	list := attempts.List("bedrock-a", time.Now())
	require.Len(t, list, 1)
	assert.Equal(t, http.StatusOK, list[0].Status, "the provider answered 200")
	assert.Equal(t, "per_minute", list[0].ThrottleKind, "the kind the router read out of the body")
}

// A disabled publisher must leave the field nil, not an interface holding a
// nil *Publisher: the latter makes the p.events == nil fast path dead and
// runs the body classification on every error with the feature off.
func TestAccountEventReporterFromKeepsDisabledNil(t *testing.T) {
	assert.Nil(t, accountEventReporterFrom(nil))
	assert.NotNil(t, accountEventReporterFrom(&accountevents.Publisher{}))
}

// The throttle kind has to be observable in production even when the account
// event publisher is off (kafka disabled) and even though the log store only
// keeps ERROR. The counter is that sink: it is incremented from reportHealth
// before the p.events == nil fast path, regardless of whether the event is
// delivered anywhere.
func TestReportHealthRecordsThrottleKindMetricWithPublisherOff(t *testing.T) {
	monitoring.ThrottleKindTotal.Reset()

	prx := &Proxy{} // no events, no logger: the metric must still be recorded

	prx.reportHealth(context.Background(), 0, &config.CredentialConfig{Name: "cred-metric"}, "claude", http.StatusTooManyRequests, 30,
		[]byte(`{"message":"Too many tokens per day, please wait before trying again."}`))

	got := testutil.ToFloat64(monitoring.ThrottleKindTotal.WithLabelValues("daily_quota", "cred-metric", "claude"))
	assert.Equal(t, 1.0, got, "the kind must be counted even when the publisher is nil")

	// A non-429 must not count: on a fresh series the value stays 0 even
	// though the body would classify as daily_quota if it were a 429.
	prx.reportHealth(context.Background(), 0, &config.CredentialConfig{Name: "cred-other"}, "gpt-4o", http.StatusInternalServerError, 0,
		[]byte(`{"message":"Too many tokens per day"}`))
	assert.Equal(t, 0.0, testutil.ToFloat64(monitoring.ThrottleKindTotal.WithLabelValues("daily_quota", "cred-other", "gpt-4o")),
		"a non-429 is not a throttle and must not be counted")
}

// The kind has to reach the log store the operator actually reads. Production
// runs at logging_level: error, so a Warn/Info line never arrives; the kind
// therefore rides on the ERROR record logUpstreamError already emits for a
// failed upstream response.
func TestLogUpstreamErrorCarriesThrottleKind(t *testing.T) {
	var buf bytes.Buffer
	prx := &Proxy{logger: slog.New(slog.NewJSONHandler(&buf, &slog.HandlerOptions{Level: slog.LevelError}))}

	prx.logUpstreamError(context.Background(), "Upstream request completed with error status",
		http.StatusTooManyRequests, &config.CredentialConfig{Name: "qwen-cred", Type: config.ProviderTypeOpenAI},
		"qwen-max",
		[]byte(`{"code":"Throttling.BurstRate","message":"Request rate increased too quickly."}`))

	out := buf.String()
	assert.Contains(t, out, `"throttle_kind":"burst"`, "the ERROR line must carry the classified kind")
	assert.Contains(t, out, `"credential":"qwen-cred"`)
	assert.Contains(t, out, `"error_code":429`)

	// A non-429 line must stay free of the field, so a reader can grep it.
	buf.Reset()
	prx.logUpstreamError(context.Background(), "Upstream request completed with error status",
		http.StatusBadGateway, &config.CredentialConfig{Name: "qwen-cred", Type: config.ProviderTypeOpenAI},
		"qwen-max", []byte(`{"error":{"message":"Bad gateway"}}`))
	assert.NotContains(t, buf.String(), "throttle_kind")
}

// The ERROR line must name the same kind the worker receives. A body only an
// HTML gateway page explains carries no marker, but the provider's Retry-After
// states when it comes back; the line said "unknown" while the event said
// "daily_quota", and two records of one request disagreeing is what makes a 429
// storm hard to read.
func TestLogUpstreamErrorUsesRetryAfterForTheKind(t *testing.T) {
	var buf bytes.Buffer
	prx := &Proxy{logger: slog.New(slog.NewJSONHandler(&buf, &slog.HandlerOptions{Level: slog.LevelError}))}

	prx.logUpstreamErrorWithRetryAfter(context.Background(), "Upstream request completed with error status",
		http.StatusTooManyRequests, &config.CredentialConfig{Name: "gw-cred", Type: config.ProviderTypeOpenAI},
		"gpt-4o", []byte(`<html><body>429 Too Many Requests</body></html>`), 12*3600)

	out := buf.String()
	assert.Contains(t, out, `"throttle_kind":"daily_quota"`,
		"a stated 12h reset must reach the ERROR line, not stay unknown")

	// A body that names its own kind keeps it, header or not.
	buf.Reset()
	prx.logUpstreamErrorWithRetryAfter(context.Background(), "Upstream request completed with error status",
		http.StatusTooManyRequests, &config.CredentialConfig{Name: "qwen-cred", Type: config.ProviderTypeOpenAI},
		"qwen-max", []byte(`{"code":"Throttling.BurstRate","message":"Request rate increased too quickly."}`), 12*3600)
	assert.Contains(t, buf.String(), `"throttle_kind":"burst"`)
}

// The attempt's history and the worker's event are two records of one 429. A
// promotion applied to only one of them leaves exactly the 429s it exists for
// reading "unknown" on the other side -- the admin panel would show an
// unclassified 429 while the worker banned for a day. reportHealth is the one
// place both are written, so this pins that they agree there.
func TestReportHealthRecordsTheSameKindOnTheAttempt(t *testing.T) {
	tests := []struct {
		name       string
		body       string
		retryAfter int
		want       string
	}{
		{
			// The case the promotion exists for: an HTML gateway page says
			// nothing, the header says twelve hours.
			name:       "unreadable body promoted by the header",
			body:       `<html><body>429 Too Many Requests</body></html>`,
			retryAfter: 12 * 3600,
			want:       "daily_quota",
		},
		{
			name:       "short header is the short bucket",
			body:       `<html><body>429 Too Many Requests</body></html>`,
			retryAfter: 3600,
			want:       "quota_allocation",
		},
		{
			// A body that names its own kind keeps it: the header must not
			// reach either record.
			name:       "stated kind is not overridden",
			body:       `{"code":"Throttling.BurstRate","message":"Request rate increased too quickly."}`,
			retryAfter: 12 * 3600,
			want:       "burst",
		},
		{
			name:       "no header, unreadable body",
			body:       `{}`,
			retryAfter: 0,
			want:       "unknown",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			events := &fakeAccountEvents{}
			prx := &Proxy{events: events}
			ctx := httputil.WithAttempts(context.Background())
			attempt := httputil.AttemptsFrom(ctx).Begin("cred-1")

			prx.reportHealth(ctx, attempt, &config.CredentialConfig{Name: "cred-1"}, "gpt-4o",
				http.StatusTooManyRequests, tc.retryAfter, []byte(tc.body))

			require.Len(t, events.reported, 1)
			eventKind := events.reported[0].throttleKind
			require.Equal(t, tc.want, eventKind, "the worker's event")

			list := httputil.AttemptsFrom(ctx).List("cred-1", time.Now())
			require.Len(t, list, 1)
			assert.Equal(t, eventKind, list[0].ThrottleKind,
				"the attempt's history must carry the same kind the worker was told")
		})
	}
}

// A restored earlier 429 (the client is answered with the response an earlier
// attempt got, because every later attempt died on the transport) is logged
// with the same Retry-After that response carried. Without it the ERROR line
// read the body alone and said unknown while the worker's event and the
// attempt's history -- both written when the response first arrived -- said
// daily_quota: the same two-records-disagree defect this promotion exists to
// remove, at the one call site that restores a response.
func TestRestoredRetryResponseLogsTheSameKindAsTheEvent(t *testing.T) {
	const body = `<html><body>429 Too Many Requests</body></html>`
	const retryAfter = 12 * 3600
	headers := http.Header{}
	headers.Set("Retry-After", strconv.Itoa(retryAfter))

	var buf bytes.Buffer
	prx := &Proxy{logger: slog.New(slog.NewJSONHandler(&buf, &slog.HandlerOptions{Level: slog.LevelError}))}

	// The event path, as reportHealth writes it when the response arrives.
	events := &fakeAccountEvents{}
	prx.events = events
	ctx := httputil.WithAttempts(context.Background())
	attempt := httputil.AttemptsFrom(ctx).Begin("cred-1")
	prx.reportHealth(ctx, attempt, &config.CredentialConfig{Name: "cred-1"}, "gpt-4o",
		http.StatusTooManyRequests, retryAfter, []byte(body))
	require.Len(t, events.reported, 1)

	// The log path for the same response, restored later.
	prx.logUpstreamErrorWithRetryAfter(context.Background(),
		"Earlier retry response returned after a later transport error",
		http.StatusTooManyRequests, &config.CredentialConfig{Name: "cred-1", Type: config.ProviderTypeOpenAI},
		"gpt-4o", []byte(body), httputil.RetryAfterSeconds(headers.Get("Retry-After")))

	out := buf.String()
	assert.Contains(t, out, `"throttle_kind":"`+events.reported[0].throttleKind+`"`,
		"the restored response's ERROR line must carry the kind its event carried")
	assert.Contains(t, out, `"throttle_kind":"daily_quota"`)
}

// Proxy/AIR credentials are dynamic relays: their 429 is downstream capacity,
// not a credential failure, and the router deliberately does not report it to
// the health worker. executeProxyRequest is only reached for a proxy-like
// credential -- the dispatcher enters the proxy branch on cred.IsProxyLike(),
// and the fallback balancer selects with allowOnlyProxy=true -- so the old
// `if !cred.IsProxyLike()` guard around reportHealth never ran. This pins the
// intent, so a later "pass the body to reportHealth" change cannot silently
// start reporting relay throttles (and cannot buffer the stream to do it).
func TestExecuteProxyRequestDoesNotReportProxyThrottle(t *testing.T) {
	upstreamServer := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"Rate limit exceeded","code":"rate_limit_exceeded"}}`))
	}))
	defer upstreamServer.Close()

	cred := &config.CredentialConfig{
		Name:    "relay",
		Type:    config.ProviderTypeProxy,
		BaseURL: upstreamServer.URL,
		APIKey:  "key",
	}

	prx := NewTestProxyBuilder().
		WithSingleCredential("relay", config.ProviderTypeProxy, upstreamServer.URL, "upstream-key").
		WithRequestTimeout(5 * time.Second).
		Build()
	events := &fakeAccountEvents{}
	prx.events = events

	upstreamReq := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader("{}"))
	w := httptest.NewRecorder()
	proxyResp, err := prx.forwardToProxy(w, upstreamReq, "test-model", cred, []byte(`{}`), time.Now().UTC(), nil)

	require.NoError(t, err)
	require.NotNil(t, proxyResp)
	assert.Equal(t, http.StatusTooManyRequests, proxyResp.StatusCode)
	assert.Empty(t, events.reported, "a proxy relay's 429 must not reach the health worker")
}
