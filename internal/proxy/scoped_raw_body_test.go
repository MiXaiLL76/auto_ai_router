package proxy

import (
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/kafkalog"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	pricingmodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func captureWindow(start, end time.Time) map[string]any {
	return map[string]any{"air_raw_bodies": map[string]any{"enabled": true, "starts_at": start.Format(time.RFC3339), "expires_at": end.Format(time.RFC3339)}}
}

func TestScopedRawBodyWindow(t *testing.T) {
	now := time.Now().UTC().Truncate(time.Second)
	window := func(info *litellmdb.TokenInfo, at time.Time) time.Time {
		end, _, _ := rawBodyWindow(info, at)
		return end
	}
	filter := func(info *litellmdb.TokenInfo, at time.Time) scopedRawFilter {
		_, mode, _ := rawBodyWindow(info, at)
		return mode
	}
	org := captureWindow(now, now.Add(time.Hour))
	team := captureWindow(now, now.Add(time.Minute))
	user := captureWindow(now, now.Add(30*time.Second))
	key := captureWindow(now, now.Add(time.Second))
	info := &litellmdb.TokenInfo{OrganizationMetadata: org, TeamMetadata: team, UserMetadata: user, Metadata: key}
	require.Equal(t, now.Add(time.Second), window(info, now))
	require.Equal(t, now.Add(30*time.Second), window(info, now.Add(time.Second)))
	require.Equal(t, now.Add(time.Minute), window(info, now.Add(30*time.Second)))
	require.Equal(t, now.Add(time.Hour), window(info, now.Add(time.Minute)))
	require.Zero(t, window(info, now.Add(time.Hour)))
	require.Zero(t, window(info, now.Add(-time.Second)))
	require.Zero(t, window(nil, now))
	info.Metadata = captureWindow(now, now.Add(7*24*time.Hour))
	require.Equal(t, now.Add(7*24*time.Hour), window(info, now))
	for _, invalid := range []map[string]any{
		captureWindow(now, now.Add(7*24*time.Hour+time.Second)), captureWindow(now, now),
		{"air_raw_bodies": true}, {"air_raw_bodies": map[string]any{"enabled": false}},
		{"air_raw_bodies": map[string]any{"enabled": true, "expires_at": "never", "starts_at": "bad"}},
	} {
		info.Metadata = invalid
		require.Zero(t, window(info, now))
	}
	// A window can narrow itself to failures or to content-policy refusals; the
	// two switches are exclusive.
	errorsWindow := captureWindow(now, now.Add(time.Hour))
	errorsSettings := errorsWindow["air_raw_bodies"].(map[string]any)
	errorsSettings["store_only_errors"] = true
	require.Equal(t, scopedRawErrors, filter(&litellmdb.TokenInfo{OrganizationMetadata: errorsWindow}, now))
	policyWindow := captureWindow(now, now.Add(time.Hour))
	policySettings := policyWindow["air_raw_bodies"].(map[string]any)
	policySettings["store_only_content_policy"] = true
	require.Equal(t, scopedRawContentPolicy, filter(&litellmdb.TokenInfo{OrganizationMetadata: policyWindow}, now))
	policySettings["store_only_errors"] = true
	require.Zero(t, window(&litellmdb.TokenInfo{OrganizationMetadata: policyWindow}, now))
	policySettings["store_only_errors"] = false
	policySettings["store_only_content_policy"] = "true"
	require.Zero(t, window(&litellmdb.TokenInfo{OrganizationMetadata: policyWindow}, now))
	// A user-level setting is the owner's own: it outranks team and org, and
	// its explicit opt-out blocks their inheritance.
	info.Metadata = nil
	info.UserMetadata = map[string]any{"air_raw_bodies": map[string]any{"enabled": false}}
	require.Zero(t, window(info, now))
	info.UserMetadata = map[string]any{"air_raw_bodies": map[string]any{"enabled": true, "starts_at": "bad", "expires_at": "bad"}}
	require.Zero(t, window(info, now))
}

func TestScopedRawBodyPublication(t *testing.T) {
	p := NewTestProxyBuilder().WithSingleCredential("openai_primary", "openai", "http://test.local", "upstream-key").Build()
	sink := &stubKafkaRawBodyManager{enabled: true}
	p.rawBodyLog = sink
	p.kafkaLog = &stubKafkaManager{enabled: true}
	p.rawBodyStoreRawBody = true
	p.rawBodyStoreOnlyErrors = true
	p.rawBodyRedactSensitiveFields = true
	p.modelManager.SetExternalModelIDs([]string{"deepseek-v4-flash-0731"})
	setTestModelPrice(p, "deepseek-v4-flash-0731", &pricingmodels.ModelPrice{})
	now := time.Now()
	window := captureWindow(now.Add(-time.Minute), now.Add(time.Hour))
	prompt := strings.Repeat("x", maxErrorBodyRawBytes+1) + "sensitive-tail"
	body := `{"model":"deepseek-v4-flash-0731","messages":[{"role":"user","content":"` + prompt + `"}],"metadata":{"air_raw_bodies":{"enabled":true}}}`
	request := func(info *litellmdb.TokenInfo, proxy bool) *RequestLogContext {
		ctx := testLogCtx(t)
		ctx.ModelID = "deepseek-v4-flash-0731"
		ctx.StartTime = time.Now()
		ctx.TokenInfo = info
		ctx.IsProxyRequest = proxy
		ctx.HTTPStatus = 200
		ctx.Status = "success"
		ctx.Request = httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
		ctx.Request.Header.Set("Content-Type", "application/json")
		_, _, _, _, ok := p.readRequestBodyAndSelectModel(httptest.NewRecorder(), ctx.Request, ctx)
		require.True(t, ok, ctx.ErrorMsg)
		return ctx
	}
	info := &litellmdb.TokenInfo{Metadata: window}
	require.Empty(t, request(info, false).scopedRawRequest)
	p.rawBodyAllowScopedCapture = true
	require.Empty(t, request(info, true).scopedRawRequest)
	require.Empty(t, request(nil, false).scopedRawRequest)
	for _, identity := range []*litellmdb.TokenInfo{info, {TeamMetadata: window}, {OrganizationMetadata: window}} {
		ctx := request(identity, false)
		require.NotContains(t, ctx.RequestBodyRaw, prompt)
		require.NoError(t, p.logSpendToLiteLLMDB(ctx))
		require.Len(t, sink.events, 1)
		require.Contains(t, sink.events[0].RequestBody, prompt)
		sink.events = nil
	}
	oversized := request(info, false)
	oversized.scopedRawRequest = strings.Repeat("\n", maxScopedEventBytes/2+1)
	require.NoError(t, p.logSpendToLiteLLMDB(oversized))
	require.Empty(t, sink.events)
	errorsWindow := captureWindow(now.Add(-time.Minute), now.Add(time.Hour))
	settings := errorsWindow["air_raw_bodies"].(map[string]any)
	settings["store_only_errors"] = true
	scoped := &litellmdb.TokenInfo{TeamMetadata: errorsWindow, OrganizationMetadata: window}
	success := request(scoped, false)
	require.NoError(t, p.logSpendToLiteLLMDB(success))
	require.Empty(t, sink.events)
	p.rawBodyStoreOnlyErrors = false
	require.NoError(t, p.logSpendToLiteLLMDB(request(scoped, false)))
	require.Len(t, sink.events, 1)
	require.NotContains(t, sink.events[0].RequestBody, "sensitive-tail")
	sink.events = nil
	p.rawBodyStoreOnlyErrors = true
	failure := request(scoped, false)
	failure.Status = "failure"
	failure.HTTPStatus = 400
	failure.ErrorMsg = "bad request"
	require.NoError(t, p.logSpendToLiteLLMDB(failure))
	require.Len(t, sink.events, 1)
	require.Contains(t, sink.events[0].RequestBody, prompt)
	sink.events = nil
	settings["store_only_errors"] = "true"
	require.Empty(t, request(scoped, false).scopedRawRequest)
	ordinary := request(&litellmdb.TokenInfo{}, false)
	require.NoError(t, p.logSpendToLiteLLMDB(ordinary))
	require.Empty(t, sink.events)
	expired := request(info, false)
	expired.scopedRawUntil = now
	require.NoError(t, p.logSpendToLiteLLMDB(expired))
	require.Empty(t, sink.events)
	for _, ctx := range []*RequestLogContext{ordinary, expired, request(info, false)} {
		event := p.buildRawBodyEvent(ctx, testOutcome(ctx, "failure"), time.Now())
		require.Equal(t, ctx.scopedBodyActive(time.Now(), testOutcome(ctx, "failure")), strings.Contains(event.RequestBody, prompt))
	}
}

func TestScopedContentPolicyCapture(t *testing.T) {
	p := NewTestProxyBuilder().WithSingleCredential("openai_primary", "openai", "http://test.local", "upstream-key").Build()
	sink := &stubKafkaRawBodyManager{enabled: true}
	p.rawBodyLog = sink
	p.kafkaLog = &stubKafkaManager{enabled: true}
	p.rawBodyStoreRawBody = true
	p.rawBodyStoreOnlyErrors = true
	p.rawBodyRedactSensitiveFields = true
	p.rawBodyAllowScopedCapture = true
	p.modelManager.SetExternalModelIDs([]string{"deepseek-v4-flash-0731"})
	setTestModelPrice(p, "deepseek-v4-flash-0731", &pricingmodels.ModelPrice{})
	now := time.Now()
	window := captureWindow(now.Add(-time.Minute), now.Add(time.Hour))
	window["air_raw_bodies"].(map[string]any)["store_only_content_policy"] = true
	policy := &litellmdb.TokenInfo{OrganizationMetadata: window}
	prompt := strings.Repeat("x", maxErrorBodyRawBytes+1) + "sensitive-tail"
	body := `{"model":"deepseek-v4-flash-0731","messages":[{"role":"user","content":"` + prompt + `"}],"metadata":{"air_raw_bodies":{"enabled":true}}}`
	request := func() *RequestLogContext {
		ctx := testLogCtx(t)
		ctx.ModelID = "deepseek-v4-flash-0731"
		ctx.StartTime = time.Now()
		ctx.TokenInfo = policy
		ctx.HTTPStatus = 200
		ctx.Status = "success"
		ctx.Request = httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
		ctx.Request.Header.Set("Content-Type", "application/json")
		_, _, _, _, ok := p.readRequestBodyAndSelectModel(httptest.NewRecorder(), ctx.Request, ctx)
		require.True(t, ok, ctx.ErrorMsg)
		return ctx
	}
	success := request()
	require.NoError(t, p.logSpendToLiteLLMDB(success))
	require.Empty(t, sink.events)
	ordinary := request()
	ordinary.Status = "failure"
	ordinary.HTTPStatus = 400
	ordinary.ErrorMsg = "bad request"
	require.NoError(t, p.logSpendToLiteLLMDB(ordinary))
	require.Len(t, sink.events, 1)
	require.NotContains(t, sink.events[0].RequestBody, prompt)
	sink.events = nil
	refusal := request()
	refusal.Status = "failure"
	refusal.HTTPStatus = 400
	refusal.ErrorMsg = "The prompt was blocked by the provider's content policy"
	refusal.ErrorBodyRaw = `{"error":{"message":"The prompt was blocked by the provider's content policy","type":"invalid_request_error","code":"content_policy_violation"}}`
	require.NoError(t, p.logSpendToLiteLLMDB(refusal))
	require.Len(t, sink.events, 1)
	require.Contains(t, sink.events[0].RequestBody, prompt)
}

func TestScopedCompactUsesSubmittedBody(t *testing.T) {
	p, _ := selectionTestProxy(t, nil, false, false)
	setTestModelPrice(p, "test-model", &pricingmodels.ModelPrice{})
	sink := &stubKafkaRawBodyManager{enabled: true}
	p.rawBodyLog = sink
	p.kafkaLog = &stubKafkaManager{enabled: true}
	p.rawBodyStoreRawBody = true
	p.rawBodyRedactSensitiveFields = true
	p.rawBodyAllowScopedCapture = true
	p.rawBodyStoreOnlyErrors = true
	now := time.Now()
	p.LiteLLMDB.(scopeTestDB).info.OrganizationMetadata = captureWindow(now.Add(-time.Minute), now.Add(time.Hour))
	body := `{"model":"test-model","input":[{"role":"user","content":"current"}]}`
	reply := selectionTestRequest(p, "/v1/responses/compact", body)
	require.Equal(t, 200, reply.Code, reply.Body.String())
	require.Len(t, sink.events, 1)
	require.JSONEq(t, body, sink.events[0].RequestBody)
}

func TestScopedTurnNeverUsesRestoredHistory(t *testing.T) {
	p := NewTestProxyBuilder().Build()
	p.rawBodyLog = &stubKafkaRawBodyManager{enabled: true}
	p.rawBodyStoreRawBody = true
	p.rawBodyAllowScopedCapture = true
	now := time.Now()
	ctx := testLogCtx(t)
	ctx.TokenInfo = &litellmdb.TokenInfo{TeamMetadata: captureWindow(now.Add(-time.Minute), now.Add(time.Hour))}
	turn := `{"type":"response.create","input":"current","previous_response_id":"r1"}`
	ctx.Request = ctx.Request.WithContext(p.withScopedInput(ctx.Context(), []byte(turn)))
	p.captureScopedBody(ctx, reqbody.Parse([]byte(`{"input":["earlier","current"]}`)))
	require.JSONEq(t, turn, ctx.scopedRawRequest)
	ctx.scopedRawRequest = ""
	ctx.Request = ctx.Request.WithContext(p.withScopedInput(ctx.Context(), []byte("{")))
	p.captureScopedBody(ctx, reqbody.Parse([]byte(`{"input":["earlier","current"]}`)))
	require.Empty(t, ctx.scopedRawRequest)
}

func TestScopedDiagnostics(t *testing.T) {
	info := &litellmdb.TokenInfo{TeamMetadata: map[string]any{"air_raw_bodies": "secret"}}
	_, _, reason := rawBodyWindow(info, time.Now())
	require.Equal(t, "team: expected object", reason)
	info.UserMetadata = map[string]any{"air_raw_bodies": "secret"}
	_, _, reason = rawBodyWindow(info, time.Now())
	require.Equal(t, "user: expected object", reason)
	info.Metadata = map[string]any{"air_raw_bodies": map[string]any{"enabled": false}}
	_, _, reason = rawBodyWindow(info, time.Now())
	require.Empty(t, reason)
}

type exhaustedCaptureSink struct{ stubKafkaRawBodyManager }

func (s *exhaustedCaptureSink) LogRawBody(event *kafkalog.RawBodyEvent) error {
	if event.ScopedBytes > 0 {
		return kafkalog.ErrScopedBudget
	}
	return s.stubKafkaRawBodyManager.LogRawBody(event)
}
func TestScopedBudgetFallsBackToOrdinaryPolicy(t *testing.T) {
	p := NewTestProxyBuilder().Build()
	sink := &exhaustedCaptureSink{}
	p.rawBodyLog = sink
	p.rawBodyStoreOnlyErrors = true
	p.rawBodyStoreRawBody = true
	ctx := testLogCtx(t)
	now := time.Now()
	ctx.scopedRawUntil = now.Add(time.Hour)
	ctx.RequestBodyRaw = "redacted"
	ctx.scopedRawRequest = "sensitive"
	p.logRawBodyToKafka(ctx, testOutcome(ctx, "success"), now)
	require.Empty(t, sink.events)
	p.logRawBodyToKafka(ctx, testOutcome(ctx, "failure"), now)
	require.Len(t, sink.events, 1)
	require.Equal(t, "redacted", sink.events[0].RequestBody)
}
