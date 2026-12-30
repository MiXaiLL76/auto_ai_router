package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/mixaill76/auto_ai_router/internal/scope"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOrchestrateRequest_ResponsesAPIStreaming(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeAnthropic, "http://test.local", "upstream-key").
		WithMasterKey("master-key").
		Build()
	prx.logger = logger

	body := `{"model":"Xpt-5","input":"Hello","stream":true}`
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()
	logCtx := &RequestLogContext{}

	prepared, ok := prx.orchestrateRequest(w, req, logCtx)
	require.True(t, ok)
	require.NotNil(t, prepared)

	require.True(t, prepared.isResponsesAPI)
	require.True(t, prepared.streaming)
	require.True(t, prepared.convertedResp)
	require.Equal(t, "/v1/chat/completions", prepared.request.URL.Path)

	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))

	_, hasInput := raw["input"]
	require.False(t, hasInput, "input should be removed after conversion")

	_, hasMessages := raw["messages"]
	require.True(t, hasMessages, "messages should be present after conversion")

	streamOptions, ok := raw["stream_options"].(map[string]interface{})
	require.True(t, ok, "stream_options should be present")
	require.Equal(t, true, streamOptions["include_usage"])
}

func TestOrchestrateRequest_RecordsReasoningRequestMetadata(t *testing.T) {
	tests := []struct {
		name         string
		path         string
		body         string
		requested    bool
		source       string
		thinkingMode string
		endpoint     string
	}{
		{
			name:         "chat completions",
			path:         "/v1/chat/completions",
			body:         `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"test"}],"reasoning_effort":"high"}`,
			requested:    true,
			source:       "reasoning_effort",
			thinkingMode: thinkingModeUnspecified,
			endpoint:     "/v1/chat/completions",
		},
		{
			name:         "responses",
			path:         "/v1/responses",
			body:         `{"model":"claude-opus-4-8","input":"test","reasoning":{"effort":"high"}}`,
			requested:    true,
			source:       "reasoning",
			thinkingMode: thinkingModeUnspecified,
			endpoint:     "/v1/responses",
		},
		{
			name:         "messages",
			path:         "/v1/messages",
			body:         `{"model":"claude-opus-4-8","max_tokens":4096,"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"test"}]}`,
			requested:    true,
			source:       "thinking",
			thinkingMode: thinkingModeAdaptive,
			endpoint:     "/v1/messages",
		},
		{
			name:         "messages disabled",
			path:         "/v1/messages",
			body:         `{"model":"claude-opus-5","max_tokens":4096,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"test"}]}`,
			thinkingMode: thinkingModeDisabled,
			endpoint:     "/v1/messages",
		},
		{
			name:         "messages unspecified",
			path:         "/v1/messages",
			body:         `{"model":"claude-opus-5","max_tokens":4096,"messages":[{"role":"user","content":"test"}]}`,
			thinkingMode: thinkingModeUnspecified,
			endpoint:     "/v1/messages",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prx := NewTestProxyBuilder().
				WithSingleCredential("test", config.ProviderTypeAnthropic, "http://test.local", "upstream-key").
				WithMasterKey("master-key").
				Build()
			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(tt.body))
			req.Header.Set("Authorization", "Bearer master-key")
			logCtx := &RequestLogContext{}

			prepared, ok := prx.orchestrateRequest(httptest.NewRecorder(), req, logCtx)

			require.True(t, ok)
			require.NotNil(t, prepared)
			assert.Equal(t, tt.requested, logCtx.ReasoningRequested)
			assert.Equal(t, tt.source, logCtx.ReasoningSource)
			assert.Equal(t, tt.thinkingMode, logCtx.ThinkingMode)
			assert.Equal(t, tt.endpoint, logCtx.RequestEndpoint)
		})
	}
}

// TestOrchestrateRequest_RequestBodyRedaction covers the
// kafka.raw_bodies.redact_sensitive_fields toggle end to end through the
// real capture site in readRequestBodyAndSelectModel (not a direct
// redactRequestBodyForLogging call): with the default (redact=true) the
// captured RequestBodyRaw must never contain the actual message content;
// with the explicit escape hatch (redact=false) it must contain it
// verbatim, since that's the whole point of turning the toggle off.
func TestOrchestrateRequest_RequestBodyRedaction(t *testing.T) {
	body := `{"model":"claude-opus-4-8","messages":[{"role":"user","content":"my SSN is 123-45-6789"}]}`

	for _, tt := range []struct {
		name              string
		redactSensitive   bool
		wantContentLeaked bool
	}{
		{name: "default: redacted", redactSensitive: true, wantContentLeaked: false},
		{name: "escape hatch: verbatim", redactSensitive: false, wantContentLeaked: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			prx := NewTestProxyBuilder().
				WithSingleCredential("test", config.ProviderTypeAnthropic, "http://test.local", "upstream-key").
				WithMasterKey("master-key").
				Build()
			prx.rawBodyStoreRawBody = true
			prx.rawBodyRedactSensitiveFields = tt.redactSensitive

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
			req.Header.Set("Authorization", "Bearer master-key")
			logCtx := &RequestLogContext{}

			_, ok := prx.orchestrateRequest(httptest.NewRecorder(), req, logCtx)
			require.True(t, ok)

			leaked := strings.Contains(logCtx.RequestBodyRaw, "123-45-6789")
			assert.Equal(t, tt.wantContentLeaked, leaked)
			assert.Contains(t, logCtx.RequestBodyRaw, `"model":"claude-opus-4-8"`, "non-sensitive fields must survive either way")
		})
	}
}

func TestOrchestrateRequest_ResponsesAPI_PassthroughForOpenAI(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	prx := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeOpenAI, "http://test.local", "upstream-key").
		WithMasterKey("master-key").
		Build()
	prx.logger = logger

	body := `{"model":"qwen-5","input":[{"role":"user","content":[{"type":"input_file","file_id":"file-abc"},{"type":"input_text","text":"Hello"}]}],"stream":false}`
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()
	logCtx := &RequestLogContext{}

	prepared, ok := prx.orchestrateRequest(w, req, logCtx)
	require.True(t, ok)
	require.NotNil(t, prepared)

	require.True(t, prepared.isResponsesAPI)
	require.False(t, prepared.convertedResp)
	require.True(t, prepared.passthroughResponses)
	require.Equal(t, "/v1/responses", prepared.request.URL.Path)

	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))

	_, hasInput := raw["input"]
	require.True(t, hasInput, "input should remain for native passthrough")
	require.Contains(t, string(prepared.body.Bytes()), `"file_id":"file-abc"`)
	_, hasMessages := raw["messages"]
	require.False(t, hasMessages, "messages should not be injected for native passthrough")
}

func TestOrchestrateRequest_ResponsesAPI_ConvertedForOpenAIWhenPassthroughDisabled(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	passthroughResponses := false
	builder := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeOpenAI, "http://test.local", "upstream-key").
		WithMasterKey("master-key")
	modelManager := models.New(logger, 50, []config.ModelRPMConfig{
		{
			Name:                 "qwen-5",
			Credential:           "test",
			PassthroughResponses: &passthroughResponses,
		},
	})
	modelManager.LoadModelsFromConfig(builder.config.Credentials)
	builder.config.ModelManager = modelManager
	prx := builder.Build()
	prx.logger = logger

	body := `{"model":"qwen-5","input":"Hello","stream":false}`
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()
	logCtx := &RequestLogContext{}

	prepared, ok := prx.orchestrateRequest(w, req, logCtx)
	require.True(t, ok)
	require.NotNil(t, prepared)

	require.True(t, prepared.isResponsesAPI)
	require.True(t, prepared.convertedResp)
	require.False(t, prepared.passthroughResponses)
	require.Equal(t, "/v1/chat/completions", prepared.request.URL.Path)

	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))

	_, hasInput := raw["input"]
	require.False(t, hasInput, "input should be removed after conversion")
	_, hasMessages := raw["messages"]
	require.True(t, hasMessages, "messages should be present after conversion")
}

// TestOrchestrateRequest_ResponsesAPI_ResponsesOnlyForcesPassthrough covers
// the same passthrough_responses:false + OpenAI setup as
// TestOrchestrateRequest_ResponsesAPI_ConvertedForOpenAIWhenPassthroughDisabled
// above, but with responses_only also set: a client calling /v1/responses
// directly for a model whose upstream only accepts /v1/responses must not
// fall into the default RequestToChat branch, which would send it to
// /v1/chat/completions and get rejected by that very upstream.
func TestOrchestrateRequest_ResponsesAPI_ResponsesOnlyForcesPassthrough(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	passthroughResponses := false
	builder := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeOpenAI, "http://test.local", "upstream-key").
		WithMasterKey("master-key")
	modelManager := models.New(logger, 50, []config.ModelRPMConfig{
		{
			Name:                 "qwen-5",
			Credential:           "test",
			PassthroughResponses: &passthroughResponses,
			ResponsesOnly:        true,
		},
	})
	modelManager.LoadModelsFromConfig(builder.config.Credentials)
	builder.config.ModelManager = modelManager
	prx := builder.Build()
	prx.logger = logger

	body := `{"model":"qwen-5","input":"Hello","stream":false}`
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()
	logCtx := &RequestLogContext{}

	prepared, ok := prx.orchestrateRequest(w, req, logCtx)
	require.True(t, ok)
	require.NotNil(t, prepared)

	require.True(t, prepared.isResponsesAPI)
	require.False(t, prepared.convertedResp, "must not fall into the default RequestToChat branch")
	require.True(t, prepared.passthroughResponses)
	require.Equal(t, "/v1/responses", prepared.request.URL.Path)

	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))
	_, hasInput := raw["input"]
	require.True(t, hasInput, "body must stay Responses-API-shaped")
	_, hasMessages := raw["messages"]
	require.False(t, hasMessages, "must not be converted to Chat Completions shape")
}

// TestOrchestrateRequest_ResponsesAPI_ResponsesOnlyPassthroughAppliesCodexPrep
// covers a critical review finding: the responses_only passthrough branch
// above (IsResponsesOnlyForCredential) forwarded the client's body with only
// ReplaceResponsesBodyParam, unlike the IsPassthroughResponsesForProvider
// branch right before it in the same switch, which also runs
// PrepareCodexPassthrough -- stripping proxy-internal store/metadata/ttl and
// normalizing input shape. Without it, a client's metadata/ttl fields (not
// part of OpenAI's actual Responses API request schema) leaked straight to
// the provider unstripped.
func TestOrchestrateRequest_ResponsesAPI_ResponsesOnlyPassthroughAppliesCodexPrep(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	passthroughResponses := false
	builder := NewTestProxyBuilder().
		WithSingleCredential("test", config.ProviderTypeOpenAI, "http://test.local", "upstream-key").
		WithMasterKey("master-key")
	modelManager := models.New(logger, 50, []config.ModelRPMConfig{
		{
			Name:                 "qwen-5",
			Credential:           "test",
			PassthroughResponses: &passthroughResponses,
			ResponsesOnly:        true,
		},
	})
	modelManager.LoadModelsFromConfig(builder.config.Credentials)
	builder.config.ModelManager = modelManager
	prx := builder.Build()
	prx.logger = logger

	body := `{"model":"qwen-5","input":"Hello","stream":false,"metadata":{"foo":"bar"},"ttl":60}`
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()
	logCtx := &RequestLogContext{}

	prepared, ok := prx.orchestrateRequest(w, req, logCtx)
	require.True(t, ok)
	require.NotNil(t, prepared)
	require.True(t, prepared.passthroughResponses)

	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))
	_, hasMetadata := raw["metadata"]
	assert.False(t, hasMetadata, "PrepareCodexPassthrough must strip proxy-internal metadata before it reaches the provider")
	_, hasTTL := raw["ttl"]
	assert.False(t, hasTTL, "PrepareCodexPassthrough must strip proxy-internal ttl before it reaches the provider")
}

// TestOrchestrateRequest_ResponsesAPI_ResponsesOnlyIgnoredForNonOpenAICredential covers
// review finding #2 (round 3): the /v1/responses passthrough branch for a
// responses_only model was gated only on !cred.IsProxyLike(), unlike the parallel
// /v1/chat/completions branch which also checks EffectiveProviderType() ==
// ProviderTypeOpenAI. A responses_only model bound to a non-OpenAI/vLLM credential
// (typically a DB model_info.mode:"responses" entry synced onto the wrong credential)
// must fall through to the normal RequestToChat conversion -- exactly the behavior this
// request had before the responses_only feature existed -- not take the passthrough
// branch, which would forward the client's raw Responses-shaped body (input, no
// messages) straight to a provider whose converter/URL builder expects Chat shape.
func TestOrchestrateRequest_ResponsesAPI_ResponsesOnlyIgnoredForNonOpenAICredential(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	builder := NewTestProxyBuilder().
		WithSingleCredential("anthropic-cred", config.ProviderTypeAnthropic, "https://api.anthropic.com", "upstream-key").
		WithMasterKey("master-key")
	modelManager := models.New(logger, 50, []config.ModelRPMConfig{
		{
			Name:          "claude-opus-4.5",
			Credential:    "anthropic-cred",
			ResponsesOnly: true, // misconfigured on purpose
		},
	})
	modelManager.LoadModelsFromConfig(builder.config.Credentials)
	builder.config.ModelManager = modelManager
	prx := builder.Build()
	prx.logger = logger

	body := `{"model":"claude-opus-4.5","input":"Hello","stream":false}`
	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer master-key")
	w := httptest.NewRecorder()
	logCtx := &RequestLogContext{}

	prepared, ok := prx.orchestrateRequest(w, req, logCtx)
	require.True(t, ok)
	require.NotNil(t, prepared)

	require.True(t, prepared.isResponsesAPI)
	require.False(t, prepared.passthroughResponses,
		"a non-OpenAI/vLLM credential must never take the Responses-shaped passthrough branch, regardless of responses_only")
	require.True(t, prepared.convertedResp, "must fall through to RequestToChat, same as before responses_only existed")

	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))
	_, hasMessages := raw["messages"]
	require.True(t, hasMessages, "body must be converted to Chat Completions shape for the Anthropic converter downstream")
	_, hasInput := raw["input"]
	require.False(t, hasInput, "must not still be Responses-API-shaped")
}

// TestPrepareRequestForCredential_ResponsesOnlyScopedToItsOwnCredential
// reproduces a real misconfiguration: the same public alias ("gpt-5-pro") is
// served by two credentials -- a real Responses-API-exclusive OpenAI
// deployment (responses_only: true) and a fallback OpenRouter credential
// that never opted in. The flag must not leak onto the fallback credential
// just because it shares the alias.
func TestPrepareRequestForCredential_ResponsesOnlyScopedToItsOwnCredential(t *testing.T) {
	openaiCred := config.CredentialConfig{Name: "openai_main", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "https://api.openai.com", RPM: 100}
	openrouterCred := config.CredentialConfig{Name: "openrouter_fallback", Type: config.ProviderTypeOpenAI, APIKey: "key2", BaseURL: "https://openrouter.ai/api/v1", RPM: 100}
	prx := NewTestProxyBuilder().WithCredentials(openaiCred, openrouterCred).Build()
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-5-pro", Credential: openaiCred.Name, ResponsesOnly: true, RPM: -1, TPM: -1},
		{Name: "gpt-5-pro", Credential: openrouterCred.Name, RPM: -1, TPM: -1},
	})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{openaiCred, openrouterCred})

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"model":"gpt-5-pro","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req, reqbody.New(body), reqbody.New(body), "gpt-5-pro", "gpt-5-pro", "/v1/chat/completions",
		false, &openaiCred, false, false, false, false, false,
	)
	require.NoError(t, err)
	assert.True(t, prepared.convertedToResponses, "the credential the flag was set on must convert to Responses API shape")
	assert.Equal(t, "/v1/responses", prepared.path)

	prepared, err = prx.prepareRequestForCredential(
		req, reqbody.New(body), reqbody.New(body), "gpt-5-pro", "gpt-5-pro", "/v1/chat/completions",
		false, &openrouterCred, false, false, false, false, false,
	)
	require.NoError(t, err)
	assert.False(t, prepared.convertedToResponses,
		"a fallback credential for the same alias that never opted into responses_only must not be converted to Responses API shape")
	assert.Equal(t, "/v1/chat/completions", prepared.path)
	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))
	assert.Contains(t, raw, "messages", "the fallback credential must still receive a normal Chat Completions request")
}

// TestPrepareRequestForCredential_SamplingParamsFollowFinalEffort pins that the
// reasoning model sampling rule (temperature/top_p/... only while reasoning is off)
// is decided on the body the upstream actually receives: after reasoning_effort_map
// rewrites the effort, and after a responses_only conversion, whose Responses body
// may carry the effort as reasoning.effort.
func TestPrepareRequestForCredential_SamplingParamsFollowFinalEffort(t *testing.T) {
	cred := config.CredentialConfig{Name: "openai_main", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "https://api.openai.com", RPM: 100}
	prx := NewTestProxyBuilder().WithCredentials(cred).Build()
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-5.6-luna", Credential: cred.Name, RPM: -1, TPM: -1,
			ReasoningEffortMap: &config.ReasoningEffortMap{Mapping: map[string]string{"none": "medium"}}},
		{Name: "gpt-5.6-terra", Credential: cred.Name, RPM: -1, TPM: -1,
			ReasoningEffortMap: &config.ReasoningEffortMap{Mapping: map[string]string{"low": "none"}}},
		{Name: "gpt-5.6-sol", Credential: cred.Name, ResponsesOnly: true, RPM: -1, TPM: -1},
		{Name: "gpt-5.5", Credential: cred.Name, RPM: -1, TPM: -1},
	})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})

	prepare := func(t *testing.T, model, path, body string) map[string]any {
		t.Helper()
		req := httptest.NewRequest("POST", path, nil)
		prepared, err := prx.prepareRequestForCredential(
			req, reqbody.New([]byte(body)), reqbody.New([]byte(body)), model, model, path,
			false, &cred, strings.HasSuffix(path, "/responses"), false, false, false, false,
		)
		require.NoError(t, err)
		var raw map[string]any
		require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &raw))
		return raw
	}
	const msgs = `"messages":[{"role":"user","content":"hi"}]`

	t.Run("effort map turns none into medium", func(t *testing.T) {
		raw := prepare(t, "gpt-5.6-luna", "/v1/chat/completions",
			`{"model":"gpt-5.6-luna",`+msgs+`,"reasoning_effort":"none","temperature":0.2,"top_p":0.5}`)
		assert.Equal(t, "medium", raw["reasoning_effort"])
		assert.NotContains(t, raw, "temperature")
		assert.NotContains(t, raw, "top_p")
	})
	t.Run("effort map turns low into none", func(t *testing.T) {
		raw := prepare(t, "gpt-5.6-terra", "/v1/chat/completions",
			`{"model":"gpt-5.6-terra",`+msgs+`,"reasoning_effort":"low","temperature":0.2}`)
		assert.Equal(t, "none", raw["reasoning_effort"])
		assert.EqualValues(t, 0.2, raw["temperature"])
	})
	t.Run("responses_only keeps sampling for nested effort none", func(t *testing.T) {
		raw := prepare(t, "gpt-5.6-sol", "/v1/chat/completions",
			`{"model":"gpt-5.6-sol",`+msgs+`,"reasoning":{"effort":"none"},"temperature":0.2,"top_p":0.5}`)
		assert.Contains(t, raw, "input", "body must be converted to Responses shape")
		assert.Equal(t, "none", raw["reasoning"].(map[string]any)["effort"])
		assert.EqualValues(t, 0.2, raw["temperature"])
		assert.EqualValues(t, 0.5, raw["top_p"])
	})
	t.Run("responses_only drops sampling without effort", func(t *testing.T) {
		raw := prepare(t, "gpt-5.6-sol", "/v1/chat/completions",
			`{"model":"gpt-5.6-sol",`+msgs+`,"temperature":0.2,"top_p":0.5,"top_logprobs":2}`)
		assert.Contains(t, raw, "input", "body must be converted to Responses shape")
		for _, key := range []string{"temperature", "top_p", "top_logprobs"} {
			assert.NotContains(t, raw, key)
		}
	})
	t.Run("responses passthrough follows reasoning.effort", func(t *testing.T) {
		raw := prepare(t, "gpt-5.5", "/v1/responses",
			`{"model":"gpt-5.5","input":"hi","reasoning":{"effort":"none"},"temperature":0.2}`)
		assert.EqualValues(t, 0.2, raw["temperature"])
		raw = prepare(t, "gpt-5.5", "/v1/responses",
			`{"model":"gpt-5.5","input":"hi","temperature":0.2}`)
		assert.NotContains(t, raw, "temperature")
	})
}

func TestPrepareRequestForCredential_UsesCredentialSpecificRealModel(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	cheap := config.CredentialConfig{Name: "cheapgpt", Type: config.ProviderTypeAnthropic, APIKey: "key", BaseURL: "http://cheapgpt.local", RPM: 100}
	grant := config.CredentialConfig{Name: "grant", Type: config.ProviderTypeBedrock, APIKey: "key2", BaseURL: "http://grant.local", RPM: 100}
	mm := models.New(logger, 50, []config.ModelRPMConfig{
		{Name: "claude", Model: "anthropic/claude-sonnet", Credential: cheap.Name},
		{Name: "claude", Model: "global.anthropic.claude-sonnet-v1:0", Credential: grant.Name},
	})
	mm.LoadModelsFromConfig([]config.CredentialConfig{cheap, grant})

	builder := NewTestProxyBuilder().WithCredentials(cheap, grant)
	builder.config.ModelManager = mm
	prx := builder.Build()

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"model":"claude","messages":[]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(body),
		"claude",
		"claude",
		"/v1/chat/completions",
		false,
		&grant,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)
	require.Equal(t, "global.anthropic.claude-sonnet-v1:0", prepared.realModelID)
	require.Contains(t, string(prepared.body.Bytes()), `"model":"global.anthropic.claude-sonnet-v1:0"`)
}

func TestSelectCredentialForModelMarksDirectSpendLogComplete(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	kafka := &stubKafkaManager{enabled: true}
	prx.kafkaLog = kafka
	setTestModelPrice(prx, "gpt-4o-mini", &models.ModelPrice{})
	logCtx := testLogCtx(t)
	logCtx.Credential = nil

	credential, ok := prx.selectCredentialForModel(
		httptest.NewRecorder(),
		"missing-model",
		"",
		"",
		nil,
		logCtx,
	)

	require.False(t, ok)
	require.Nil(t, credential)
	require.True(t, logCtx.Logged)
	require.Len(t, kafka.events, 1)
	// A model with no candidate at all is a pool/configuration problem, not a
	// rate limit: the origin is what tells the two apart on the dashboard (the
	// message alone is a free-text 429 either way).
	require.Equal(t, ErrorOriginNoCredentialsForModel, logCtx.ErrorOrigin)
	require.Equal(t, http.StatusTooManyRequests, logCtx.HTTPStatus)
	rawEvent := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
	require.Equal(t, string(ErrorOriginNoCredentialsForModel), rawEvent.ErrorOrigin)
}

// TestSelectCredentialForModelErrorOriginAllRateLimited covers the other half
// of the router-side 429 split: candidates exist but every one of them is
// momentarily over its RPM/TPM. The client sees the same 429 as the
// no-candidate case above, so only ErrorOrigin can distinguish "come back in
// a minute" from "this model has no usable credential at all".
func TestSelectCredentialForModelErrorOriginAllRateLimited(t *testing.T) {
	prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "limited", Type: config.ProviderTypeOpenAI, BaseURL: "http://127.0.0.1:1",
		APIKey: "k", RPM: 1, TPM: 100000,
	}).Build()
	kafka := &stubKafkaManager{enabled: true}
	prx.kafkaLog = kafka
	setTestModelPrice(prx, "m", &models.ModelPrice{})

	// The first selection consumes the credential's only RPM slot.
	first := testLogCtx(t)
	credential, ok := prx.selectCredentialForModel(httptest.NewRecorder(), "m", "", "", nil, first)
	require.True(t, ok)
	require.NotNil(t, credential)

	second := testLogCtx(t)
	credential, ok = prx.selectCredentialForModel(httptest.NewRecorder(), "m", "", "", nil, second)
	require.False(t, ok)
	require.Nil(t, credential)
	require.True(t, second.Logged)
	require.Equal(t, http.StatusTooManyRequests, second.HTTPStatus)
	require.Equal(t, ErrorOriginAllCredentialsRateLimited, second.ErrorOrigin)
	rawEvent := prx.buildRawBodyEvent(second, testOutcome(second, "failure"), second.StartTime)
	require.Equal(t, string(ErrorOriginAllCredentialsRateLimited), rawEvent.ErrorOrigin)
}

// TestSelectCredentialForModelErrorOriginScopeRestricted503 covers the other
// status the no-candidate origin covers: a caller whose scope restricts
// credentials, and no credential this pool carries is permitted. That is a
// 503 ("the operator has to change the policy"), not a 429, but the CAUSE is
// the same as the 429 "No credentials available for model X" -- no candidate
// exists -- so both must carry no_credentials_for_model. The existing 503
// test in this package covers a different cause (unavailable pricing) and
// never reaches this branch.
func TestSelectCredentialForModelErrorOriginScopeRestricted503(t *testing.T) {
	prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "visible", Type: config.ProviderTypeOpenAI, BaseURL: "http://127.0.0.1:1",
		APIKey: "k", RPM: 100, TPM: 100000,
	}).Build()
	kafka := &stubKafkaManager{enabled: true}
	prx.kafkaLog = kafka
	setTestModelPrice(prx, "m", &models.ModelPrice{})

	logCtx := testLogCtx(t)
	// A restriction that names a routing id this pool does not carry: the
	// credential exists but the caller may not see it, so the cascade finds
	// no candidate at all.
	logCtx.Scope = scope.PublicContext().RestrictCredentialIDs([]string{"route-01"})

	credential, ok := prx.selectCredentialForModel(httptest.NewRecorder(), "m", "", "", nil, logCtx)

	require.False(t, ok)
	require.Nil(t, credential)
	require.Equal(t, http.StatusServiceUnavailable, logCtx.HTTPStatus)
	require.Equal(t, errNoPermittedCredential.Error(), logCtx.ErrorMsg)
	require.Equal(t, ErrorOriginNoCredentialsForModel, logCtx.ErrorOrigin)
	require.True(t, logCtx.Logged)

	rawEvent := prx.buildRawBodyEvent(logCtx, testOutcome(logCtx, "failure"), logCtx.StartTime)
	require.Equal(t, string(ErrorOriginNoCredentialsForModel), rawEvent.ErrorOrigin)
}

// TestSelectCredentialForModelRateLimitedBeatsScopeRestriction locks the
// precedence between the two branches: a caller with a credential
// restriction whose one permitted credential is momentarily over its RPM/TPM
// is rate-limited, not misrouted. The 429 is the truthful answer (come back
// later) and it carries all_credentials_rate_limited, not the pool origin --
// the two branches are not both applicable and the rate limit is checked
// first, as it was before this change.
func TestSelectCredentialForModelRateLimitedBeatsScopeRestriction(t *testing.T) {
	prx := NewTestProxyBuilder().WithCredentials(config.CredentialConfig{
		Name: "limited", Type: config.ProviderTypeOpenAI, BaseURL: "http://127.0.0.1:1",
		APIKey: "k", RPM: 1, TPM: 100000, RoutingID: "route-01",
	}).Build()
	kafka := &stubKafkaManager{enabled: true}
	prx.kafkaLog = kafka
	setTestModelPrice(prx, "m", &models.ModelPrice{})

	restricted := scope.PublicContext().RestrictCredentialIDs([]string{"route-01"})

	// The first selection consumes the credential's only RPM slot.
	first := testLogCtx(t)
	first.Scope = restricted
	credential, ok := prx.selectCredentialForModel(httptest.NewRecorder(), "m", "", "", nil, first)
	require.True(t, ok)
	require.NotNil(t, credential)

	second := testLogCtx(t)
	second.Scope = restricted
	credential, ok = prx.selectCredentialForModel(httptest.NewRecorder(), "m", "", "", nil, second)
	require.False(t, ok)
	require.Nil(t, credential)
	require.Equal(t, http.StatusTooManyRequests, second.HTTPStatus)
	require.Equal(t, ErrorOriginAllCredentialsRateLimited, second.ErrorOrigin)
}

// TestSelectCredentialForModelLogsZeroCostRowWhenPriceUnavailable guards
// against a regression of PR #96/#115 follow-up review TODO 2: the
// "no credentials available" (429) branch logs an audit row before any
// provider is contacted, so logCtx.ModelPrice is never pre-resolved. With
// logSpendToLiteLLMDB now failing closed on an unresolved price, that audit
// row used to be silently dropped whenever the rejected model had no price
// entry. Since no usage was ever incurred here, the row must still be
// written (with zero cost) instead of disappearing.
func TestSelectCredentialForModelLogsZeroCostRowWhenPriceUnavailable(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	kafka := &stubKafkaManager{enabled: true}
	prx.kafkaLog = kafka
	prx.priceRegistry = models.NewModelPriceRegistry() // no price for "missing-model"
	logCtx := testLogCtx(t)
	logCtx.ModelID = "missing-model"
	logCtx.TokenUsage = nil // no provider was ever contacted
	logCtx.Credential = nil

	credential, ok := prx.selectCredentialForModel(
		httptest.NewRecorder(),
		"missing-model",
		"",
		"",
		nil,
		logCtx,
	)

	require.False(t, ok)
	require.Nil(t, credential)
	require.True(t, logCtx.Logged)
	require.Len(t, kafka.events, 1)
	assert.Equal(t, 0.0, kafka.events[0].TotalCost)
}

// TestSelectCredentialForModelSetsRetryAfterFromBan verifies the synthesized
// 429 ("no credentials available") carries a Retry-After header computed
// from the shortest remaining fail2ban ban for the requested model, instead
// of omitting the header entirely.
func TestSelectCredentialForModelSetsRetryAfterFromBan(t *testing.T) {
	cred := config.CredentialConfig{
		Name:    "banned-cred",
		Type:    config.ProviderTypeOpenAI,
		BaseURL: "http://openai.local",
		APIKey:  "key",
		RPM:     -1,
	}
	prx := NewTestProxyBuilder().WithCredentials(cred).Build()
	setTestModelPrice(prx, "banned-model", &models.ModelPrice{})

	// Ban the only credential serving this model for 3s, bypassing the
	// attempt-threshold rules (same mechanism used for provider-supplied
	// quota-retry hints) so the ban has a known, finite remaining duration.
	prx.balancer.BanUntil("banned-cred", "banned-model", http.StatusTooManyRequests, time.Now().Add(3*time.Second), "test-ban")

	logCtx := testLogCtx(t)
	logCtx.Credential = nil

	w := httptest.NewRecorder()
	credential, ok := prx.selectCredentialForModel(
		w,
		"banned-model",
		"",
		"",
		nil,
		logCtx,
	)

	require.False(t, ok)
	require.Nil(t, credential)
	require.Equal(t, http.StatusTooManyRequests, w.Code)

	retryAfter := w.Header().Get("Retry-After")
	require.NotEmpty(t, retryAfter, "expected Retry-After header derived from the active ban")
	seconds, err := strconv.Atoi(retryAfter)
	require.NoError(t, err)
	assert.GreaterOrEqual(t, seconds, 1)
	assert.LessOrEqual(t, seconds, 3)
}

// TestSelectCredentialForModelSetsRetryAfter_EvenWithoutActiveBan verifies
// the core guarantee: the synthesized "no credentials available" 429 must
// always carry a Retry-After header, even when there is no credential at
// all for the model (so no active ban exists to derive a precise ETA from).
func TestSelectCredentialForModelSetsRetryAfter_EvenWithoutActiveBan(t *testing.T) {
	prx := NewTestProxyBuilder().Build() // no credentials configured at all
	setTestModelPrice(prx, "nonexistent-model", &models.ModelPrice{})

	logCtx := testLogCtx(t)
	logCtx.Credential = nil

	w := httptest.NewRecorder()
	credential, ok := prx.selectCredentialForModel(
		w,
		"nonexistent-model",
		"",
		"",
		nil,
		logCtx,
	)

	require.False(t, ok)
	require.Nil(t, credential)
	require.Equal(t, http.StatusTooManyRequests, w.Code)

	retryAfter := w.Header().Get("Retry-After")
	require.NotEmpty(t, retryAfter, "a 429 reaching the client must always carry a Retry-After header, even with no active ban")
	seconds, err := strconv.Atoi(retryAfter)
	require.NoError(t, err)
	assert.GreaterOrEqual(t, seconds, 1)
}

func TestPrepareRequestForCredential_ProxyBodyKeepsOriginalParams(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "http://openai.local", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"model":"o3-mini","messages":[],"max_tokens":100,"temperature":0.7}`)
	proxyBody := []byte(`{"model":"gpt-alias","messages":[],"max_tokens":100,"temperature":0.7}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(proxyBody),
		"gpt-alias",
		"o3-mini",
		"/v1/chat/completions",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)

	var direct map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &direct))
	require.Equal(t, "o3-mini", direct["model"])
	require.Contains(t, direct, "max_completion_tokens")
	require.NotContains(t, direct, "max_tokens")

	var forwarded map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.proxyBody.Bytes(), &forwarded))
	require.Equal(t, "gpt-alias", forwarded["model"])
	require.Contains(t, forwarded, "max_tokens")
	require.NotContains(t, forwarded, "max_completion_tokens")
	require.Contains(t, forwarded, "temperature")
}

// TestPrepareRequestForCredential_ChatCompletionsNormalizesDeveloperRole
// reproduces a real production failure: a client sends an already
// Chat-Completions-shaped body straight to /v1/chat/completions with a
// "developer"-role message (this path never goes through the Responses→Chat
// converter, which already handles this rename). Most OpenAI-compatible
// backends reached this way (DeepSeek, etc.) reject "developer" outright, so
// both body and proxyBody must be normalized — proxyBody must stay in sync
// with body since TryFallbackProxy forwards proxyBody, not body, to fallback
// credentials.
func TestPrepareRequestForCredential_ChatCompletionsNormalizesDeveloperRole(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "deepseek-via-openrouter", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "http://openrouter.local", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"model":"deepseek-v4-flash-0731","messages":[{"role":"developer","content":"You are a pirate."},{"role":"user","content":"Hello"}]}`)
	proxyBody := []byte(`{"model":"deepseek-v4-flash-0731-alias","messages":[{"role":"developer","content":"You are a pirate."},{"role":"user","content":"Hello"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(proxyBody),
		"deepseek-v4-flash-0731-alias",
		"deepseek-v4-flash-0731",
		"/v1/chat/completions",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)

	var direct map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &direct))
	directMessages := direct["messages"].([]interface{})
	require.Equal(t, "system", directMessages[0].(map[string]interface{})["role"])

	var forwarded map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.proxyBody.Bytes(), &forwarded))
	forwardedMessages := forwarded["messages"].([]interface{})
	require.Equal(t, "system", forwardedMessages[0].(map[string]interface{})["role"],
		"proxyBody must also be normalized, or a fallback credential would hit the same rejection")
}

// TestPrepareRequestForCredential_ChatCompletionsPreservesDeveloperRoleForRealOpenAI
// verifies the normalization is skipped for a genuine OpenAI model
// (gpt-5.6-sol, not DeepSeek): "developer" exists specifically for OpenAI's
// own reasoning models, so a client that deliberately sent it must not have
// it silently rewritten to "system".
func TestPrepareRequestForCredential_ChatCompletionsPreservesDeveloperRoleForRealOpenAI(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "openai-real", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "https://api.openai.com/v1", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"model":"gpt-5.6-sol","messages":[{"role":"developer","content":"You are a pirate."},{"role":"user","content":"Hello"}]}`)
	proxyBody := []byte(`{"model":"gpt-5.6-sol-alias","messages":[{"role":"developer","content":"You are a pirate."},{"role":"user","content":"Hello"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(proxyBody),
		"gpt-5.6-sol-alias",
		"gpt-5.6-sol",
		"/v1/chat/completions",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)

	var direct map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &direct))
	directMessages := direct["messages"].([]interface{})
	require.Equal(t, "developer", directMessages[0].(map[string]interface{})["role"],
		"a real OpenAI destination must keep the client's own developer role untouched")

	var forwarded map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.proxyBody.Bytes(), &forwarded))
	forwardedMessages := forwarded["messages"].([]interface{})
	require.Equal(t, "developer", forwardedMessages[0].(map[string]interface{})["role"])
}

// TestPrepareRequestForCredential_ChatCompletionsPreservesDeveloperRoleForNonDeepSeekModel
// verifies the fix is scoped to DeepSeek specifically, not to "anything
// that isn't real OpenAI": another model (glm-5.3) reached through the very
// same OpenAI-compatible OpenRouter credential must keep "developer"
// untouched too, since this rejection has only been confirmed for DeepSeek.
func TestPrepareRequestForCredential_ChatCompletionsPreservesDeveloperRoleForNonDeepSeekModel(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "openrouter", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "https://openrouter.ai/api/v1", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"model":"glm-5.3","messages":[{"role":"developer","content":"You are a pirate."},{"role":"user","content":"Hello"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(body),
		"z-ai/glm-5.3",
		"z-ai/glm-5.3",
		"/v1/chat/completions",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)

	var direct map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &direct))
	directMessages := direct["messages"].([]interface{})
	require.Equal(t, "developer", directMessages[0].(map[string]interface{})["role"])
}

// TestPrepareRequestForCredential_ResponsesOnlyModel_ProxyBodyStaysChatShaped
// reproduces a real production failure: for a responses_only model, the
// direct-send path (req.body/req.path) is correctly converted to Responses
// API shape and /v1/responses -- but req.proxyBody/req.proxyPath, the
// fields TryFallbackProxy forwards to a fallback *proxy-like* (AIR-to-AIR)
// credential, must NOT get that conversion. A chained AIR instance does its
// own model-specific responses_only handling on the request it actually
// receives, exactly like the "Proxy-like credentials are excluded" comment
// says for the direct-send branch just above it -- so the fallback needs
// the original Chat Completions body (with the alias model name, not the
// real one) on the original /v1/chat/completions path. Previously this
// path overwrote proxyBody with the Responses-shaped conversion (input/
// max_output_tokens, real model name) while leaving proxyPath at
// /v1/chat/completions, so a fallback proxy received a Responses-shaped
// body on a Chat Completions path and rejected it with "messages is
// required".
func TestPrepareRequestForCredential_ResponsesOnlyModel_ProxyBodyStaysChatShaped(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "openai-main", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "https://api.openai.com", RPM: 100}
	prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
		{Name: "gpt-5-pro", ResponsesOnly: true, Credential: cred.Name, RPM: -1, TPM: -1},
	})
	prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})

	req := httptest.NewRequest("POST", "/v1/chat/completions", nil)
	body := []byte(`{"model":"gpt-5-pro-real","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)
	proxyBody := []byte(`{"model":"gpt-5-pro","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(proxyBody),
		"gpt-5-pro",
		"gpt-5-pro-real",
		"/v1/chat/completions",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)
	require.NoError(t, err)
	require.True(t, prepared.convertedToResponses)

	// Direct-send side: correctly converted to Responses API shape.
	require.Equal(t, "/v1/responses", prepared.path)
	var direct map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.body.Bytes(), &direct))
	require.Contains(t, direct, "input")
	require.NotContains(t, direct, "messages")
	require.Equal(t, "gpt-5-pro-real", direct["model"])

	// Fallback-proxy side: must stay exactly the original Chat Completions
	// shape, with the alias model name, on the original path -- untouched
	// by the Responses conversion above.
	require.Equal(t, "/v1/chat/completions", prepared.proxyPath,
		"a fallback proxy-like credential must receive the original chat path, not the Responses one")
	var forwarded map[string]interface{}
	require.NoError(t, json.Unmarshal(prepared.proxyBody.Bytes(), &forwarded))
	require.Contains(t, forwarded, "messages",
		"a fallback proxy-like credential must receive a Chat-Completions-shaped body, not Responses-shaped")
	require.NotContains(t, forwarded, "input")
	require.Equal(t, "gpt-5-pro", forwarded["model"],
		"a fallback proxy-like credential must receive the alias model name, not the real one")
}

func TestPrepareRequestForCredential_MessagesKeepsOriginalProxyRequest(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "http://openai.local", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/messages", nil)
	body := []byte(`{"model":"claude-sonnet","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`)
	proxyBody := []byte(`{"model":"claude-alias","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(proxyBody),
		"claude-alias",
		"claude-sonnet",
		"/v1/messages",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)
	require.Equal(t, "/v1/chat/completions", prepared.path)
	require.Equal(t, "/v1/messages", prepared.proxyPath)
	require.JSONEq(t, string(proxyBody), string(prepared.proxyBody.Bytes()))
	require.Contains(t, string(prepared.body.Bytes()), `"model":"claude-sonnet"`)
	require.True(t, prepared.convertedMessages)
}

func TestPrepareRequestForCredential_MessagesProxyLikeCredentialKeepsNativeFormat(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "air-peer", Type: config.ProviderTypeAIR, APIKey: "key", BaseURL: "http://air-peer.local", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/messages", nil)
	body := []byte(`{"model":"claude-sonnet","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`)
	proxyBody := []byte(`{"model":"claude-alias","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(proxyBody),
		"claude-alias",
		"claude-sonnet",
		"/v1/messages",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)
	// Proxy-like credentials (AIR-to-AIR chaining) must receive the original
	// Anthropic-shaped request/path unchanged: the downstream peer does its own
	// routing/conversion, same as the Responses API passthrough contract.
	require.Equal(t, "/v1/messages", prepared.path)
	require.Equal(t, "/v1/messages", prepared.proxyPath)
	require.JSONEq(t, string(body), string(prepared.body.Bytes()))
	require.JSONEq(t, string(proxyBody), string(prepared.proxyBody.Bytes()))
	require.False(t, prepared.convertedMessages)
}

func TestPrepareRequestForCredential_MessagesPassthroughForAnthropic(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, APIKey: "key", BaseURL: "http://anthropic.local", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/messages", nil)
	// A document block referencing a provider-hosted file_id: MessagesToChat rejects this
	// shape outright (no Chat Completions equivalent), but a real Anthropic Files API caller
	// can use it — passthrough must forward it untouched instead of erroring.
	body := []byte(`{"model":"claude-sonnet","max_tokens":100,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"file","file_id":"file_abc"}}]}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(body),
		"claude-alias",
		"claude-sonnet",
		"/v1/messages",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)
	require.True(t, prepared.passthroughMessages)
	require.True(t, prepared.convertedMessages)
	require.Equal(t, "/v1/messages", prepared.path)
	require.Contains(t, string(prepared.body.Bytes()), `"file_id":"file_abc"`)
}

func TestPrepareRequestForCredential_MessagesConvertedForCometAPIOpenAIProtocol(t *testing.T) {
	prx := NewTestProxyBuilder().Build()
	cred := config.CredentialConfig{Name: "comet", Type: config.ProviderTypeCometAPI, OpenAIProtocol: true, APIKey: "key", BaseURL: "http://comet.local", RPM: 100}
	req := httptest.NewRequest("POST", "/v1/messages", nil)
	body := []byte(`{"model":"claude-sonnet","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(body),
		"claude-alias",
		"claude-sonnet",
		"/v1/messages",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)
	require.False(t, prepared.passthroughMessages)
	require.True(t, prepared.convertedMessages)
	require.Equal(t, "/v1/chat/completions", prepared.path)
}

func TestPrepareRequestForCredential_MessagesPassthroughDisabledByModelOverride(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	cred := config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, APIKey: "key", BaseURL: "http://anthropic.local", RPM: 100}
	disabled := false
	mm := models.New(logger, 50, []config.ModelRPMConfig{
		{Name: "claude-alias", PassthroughMessages: &disabled},
	})
	mm.LoadModelsFromConfig([]config.CredentialConfig{cred})

	builder := NewTestProxyBuilder().WithCredentials(cred)
	builder.config.ModelManager = mm
	prx := builder.Build()

	req := httptest.NewRequest("POST", "/v1/messages", nil)
	body := []byte(`{"model":"claude-sonnet","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`)

	prepared, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(body),
		"claude-alias",
		"claude-sonnet",
		"/v1/messages",
		false,
		&cred,
		false,
		false,
		false, false,
		false,
	)

	require.NoError(t, err)
	require.False(t, prepared.passthroughMessages)
	require.True(t, prepared.convertedMessages)
	require.Equal(t, "/v1/chat/completions", prepared.path)
}

func TestPrepareRequestForCredential_ResponsesRecomputesProviderMode(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	openaiCred := config.CredentialConfig{Name: "openai", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "http://openai.local", RPM: 100}
	anthropicCred := config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, APIKey: "key2", BaseURL: "http://anthropic.local", RPM: 100}

	builder := NewTestProxyBuilder().WithCredentials(openaiCred, anthropicCred)
	builder.config.ModelManager = models.New(logger, 50, []config.ModelRPMConfig{})
	prx := builder.Build()

	req := httptest.NewRequest("POST", "/v1/responses", nil)
	body := []byte(`{"model":"qwen-5","input":"Hello","stream":false}`)

	openaiReq, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(body),
		"qwen-5",
		"qwen-5",
		"/v1/responses",
		false,
		&openaiCred,
		true,
		false,
		false, false,
		false,
	)
	require.NoError(t, err)
	require.True(t, openaiReq.passthroughResponses)
	require.False(t, openaiReq.convertedResp)
	require.Equal(t, "/v1/responses", openaiReq.path)
	require.Contains(t, string(openaiReq.body.Bytes()), `"input"`)

	anthropicReq, err := prx.prepareRequestForCredential(
		req,
		reqbody.New(body),
		reqbody.New(body),
		"qwen-5",
		"qwen-5",
		"/v1/responses",
		false,
		&anthropicCred,
		true,
		false,
		false, false,
		false,
	)
	require.NoError(t, err)
	require.True(t, anthropicReq.convertedResp)
	require.False(t, anthropicReq.passthroughResponses)
	require.Equal(t, "/v1/chat/completions", anthropicReq.path)
	require.Equal(t, "/v1/responses", anthropicReq.proxyPath)
	require.Contains(t, string(anthropicReq.body.Bytes()), `"messages"`)
	require.NotContains(t, string(anthropicReq.body.Bytes()), `"input"`)
	// proxyBody must be converted too, not just body: TryFallbackProxy forwards
	// proxyBody to fallback credentials, and a Chat-Completions-only fallback
	// receiving the original Responses-shaped "input" body rejects it outright
	// ("specify prompt or messages") instead of the converted request the
	// primary attempt used.
	require.Contains(t, string(anthropicReq.proxyBody.Bytes()), `"messages"`)
	require.NotContains(t, string(anthropicReq.proxyBody.Bytes()), `"input"`)
}

// A forced tool_choice for a model that rejects it is answered by the router as a 400
// on every dispatch path, in the request's own API shape: the upstream 400 would come
// back masked and be retried on other credentials.
func TestPrepareRequestForCredential_RejectsForcedToolChoice(t *testing.T) {
	cred := config.CredentialConfig{Name: "anthropic", Type: config.ProviderTypeAnthropic, APIKey: "key", BaseURL: "http://anthropic.local", RPM: 100}
	prx := NewTestProxyBuilder().WithCredentials(cred).Build()

	tests := []struct {
		name, path, model, body          string
		isResponsesAPI, wantErr, bedrock bool
	}{
		{name: "chat required", path: "/v1/chat/completions", model: "claude-sonnet-5-5", wantErr: true,
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"}`},
		{name: "messages any", path: "/v1/messages", model: "claude-opus-5-5", wantErr: true,
			body: `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"}}`},
		// The Responses function form has no "function" object: read as Chat it would pass.
		{name: "responses function", path: "/v1/responses", model: "claude-fable-5-1", isResponsesAPI: true, wantErr: true,
			body: `{"model":"m","input":"hi","tools":[{"type":"function","name":"f","parameters":{"type":"object"}}],"tool_choice":{"type":"function","name":"f"}}`},
		{name: "older model passes", path: "/v1/chat/completions", model: "claude-sonnet-4-5",
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"}`},
		// The check reads the provider's model id, so a Bedrock grant is covered too.
		{name: "bedrock global id", path: "/v1/chat/completions", model: "global.anthropic.claude-fable-5-2", bedrock: true, wantErr: true,
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"}`},
		{name: "bedrock messages tool", path: "/v1/messages", model: "global.anthropic.claude-fable-5-2", bedrock: true, wantErr: true,
			body: `{"model":"m","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"f"}}`},
	}
	bedrock := config.CredentialConfig{Name: "bedrock", Type: config.ProviderTypeBedrock, APIKey: "key", BaseURL: "http://bedrock.local", RPM: 100}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := httptest.NewRequest("POST", tt.path, nil)
			body := []byte(tt.body)
			credential := &cred
			if tt.bedrock {
				credential = &bedrock
			}
			_, err := prx.prepareRequestForCredential(req, reqbody.New(body), reqbody.New(body), tt.model, tt.model, tt.path,
				false, credential, tt.isResponsesAPI, false, false, false, false)
			if !tt.wantErr {
				require.NoError(t, err)
				return
			}
			var validationErr *converterutil.RequestValidationError
			require.ErrorAs(t, err, &validationErr)
			assert.Contains(t, err.Error(), "tool_choice")
		})
	}
}

// A plain request to Claude Opus 5.6 or Sonnet 5.6 through an Anthropic-compatible gateway
// reaches the provider without a thinking field: these models reject thinking "disabled",
// which the router adds by default on gateways for models that can turn thinking off.
func TestGatewaySendsNoThinkingOffToClaude56(t *testing.T) {
	requests := []struct{ name, path, body string }{
		{"chat", "/v1/chat/completions", `"messages":[{"role":"user","content":"hi"}],"max_tokens":16`},
		{"messages", "/v1/messages", `"messages":[{"role":"user","content":"hi"}],"max_tokens":16`},
	}
	for _, model := range []string{"claude-opus-5-6", "claude-sonnet-5-6"} {
		for _, tt := range requests {
			t.Run(model+"/"+tt.name, func(t *testing.T) {
				var calls atomic.Int32
				captured := make(chan []byte, 1)
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					body, _ := io.ReadAll(r.Body)
					if calls.Add(1) == 1 {
						captured <- body
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`{"id":"msg_test","type":"message","role":"assistant","model":"` + model + `",
						"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`))
				}))
				defer upstream.Close()
				prx := NewTestProxyBuilder().WithSingleCredential("comet", config.ProviderTypeCometAPI, upstream.URL, "key").Build()

				req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(`{"model":"`+model+`",`+tt.body+`}`))
				req.Header.Set("Authorization", "Bearer master-key")
				req.Header.Set("Content-Type", "application/json")
				w := httptest.NewRecorder()
				prx.ProxyRequest(w, req)

				require.Equal(t, http.StatusOK, w.Code, w.Body.String())
				assert.Equal(t, int32(1), calls.Load(), "requests to the provider")
				var outbound map[string]any
				select {
				case body := <-captured:
					require.NoError(t, json.Unmarshal(body, &outbound))
				default:
					t.Fatal("the request did not reach the provider")
				}
				assert.NotContains(t, outbound, "thinking")
			})
		}
	}
}

// A forced tool_choice that Claude Opus 5.6 and Sonnet 5.6 reject is answered by the router
// on every API, before any request reaches the provider: a provider 400 would come back
// masked and be replayed on other credentials.
func TestForcedToolChoiceRejectedBeforeForwarding(t *testing.T) {
	requests := []struct{ name, path, body string }{
		{"chat required", "/v1/chat/completions",
			`"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"required"`},
		{"messages tool", "/v1/messages",
			`"max_tokens":100,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"f"}`},
		{"responses required", "/v1/responses",
			`"input":"hi","tools":[{"type":"function","name":"f","parameters":{"type":"object"}}],"tool_choice":"required"`},
	}
	for _, model := range []string{"claude-opus-5-6", "claude-sonnet-5-6"} {
		for _, tt := range requests {
			t.Run(model+"/"+tt.name, func(t *testing.T) {
				var upstreamCalls atomic.Int32
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					upstreamCalls.Add(1)
					w.WriteHeader(http.StatusBadRequest)
				}))
				defer upstream.Close()
				prx := NewTestProxyBuilder().WithSingleCredential("anthropic", config.ProviderTypeAnthropic, upstream.URL, "key").Build()

				req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader(`{"model":"`+model+`",`+tt.body+`}`))
				req.Header.Set("Authorization", "Bearer master-key")
				req.Header.Set("Content-Type", "application/json")
				w := httptest.NewRecorder()
				prx.ProxyRequest(w, req)

				assert.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
				assert.Contains(t, w.Body.String(), "tool_choice")
				assert.Zero(t, upstreamCalls.Load(), "the request reached the provider")
			})
		}
	}
}

// Thinking off that Sonnet 5.5 rejects is a router 400 on the Messages round trip too,
// not only on passthrough: the upstream 400 would come back masked and be retried.
func TestPrepareRequestForCredential_RejectsInvalidThinkingOffOnEveryMessagesPath(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	disabled := false
	creds := []config.CredentialConfig{
		{Name: "anthropic", Type: config.ProviderTypeAnthropic, APIKey: "key", BaseURL: "http://anthropic.local", RPM: 100},
		{Name: "comet-openai", Type: config.ProviderTypeCometAPI, OpenAIProtocol: true, APIKey: "key", BaseURL: "http://comet.local", RPM: 100},
		{Name: "openai", Type: config.ProviderTypeOpenAI, APIKey: "key", BaseURL: "http://openai.local", RPM: 100},
	}
	paths := []struct {
		name, modelID string
		cred          config.CredentialConfig
		passthrough   bool
	}{
		{"anthropic passthrough", "claude-sonnet-5-5", creds[0], true},
		{"anthropic round trip", "sonnet-no-passthrough", creds[0], false},
		{"comet openai_proto round trip", "claude-sonnet-5-5", creds[1], false},
		{"openai round trip", "claude-sonnet-5-5", creds[2], false},
	}
	bodies := []struct{ name, fields, param string }{
		{"effort above high", `,"thinking":{"type":"disabled"},"output_config":{"effort":"max"}`, "output_config.effort"},
		{"extra thinking field", `,"thinking":{"type":"between_tools","display":"summarized"}`, "thinking"},
	}

	mm := models.New(logger, 50, []config.ModelRPMConfig{{Name: "sonnet-no-passthrough", PassthroughMessages: &disabled}})
	mm.LoadModelsFromConfig(creds)
	builder := NewTestProxyBuilder().WithCredentials(creds...)
	builder.config.ModelManager = mm
	prx := builder.Build()

	for _, path := range paths {
		t.Run(path.name, func(t *testing.T) {
			cred := path.cred
			valid := []byte(`{"model":"claude-sonnet-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"},"output_config":{"effort":"high"}}`)
			prepared, err := prx.prepareRequestForCredential(httptest.NewRequest("POST", "/v1/messages", nil),
				reqbody.New(valid), reqbody.New(valid), path.modelID, "claude-sonnet-5-5", "/v1/messages", false, &cred, false, false, false, false, false)
			require.NoError(t, err)
			require.Equal(t, path.passthrough, prepared.passthroughMessages)

			for _, tt := range bodies {
				body := []byte(`{"model":"claude-sonnet-5-5","max_tokens":100,"messages":[{"role":"user","content":"hi"}]` + tt.fields + `}`)
				_, err := prx.prepareRequestForCredential(httptest.NewRequest("POST", "/v1/messages", nil),
					reqbody.New(body), reqbody.New(body), path.modelID, "claude-sonnet-5-5", "/v1/messages", false, &cred, false, false, false, false, false)
				testhelpers.RequireValidationError(t, err, tt.param, "")
			}
		})
	}
}

func TestProxyRequest_ResponsesRetryRecomputesProviderMode(t *testing.T) {
	var openaiCalls int32
	openaiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&openaiCalls, 1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"rate limited"}}`))
	}))
	defer openaiSrv.Close()

	var anthropicCalls int32
	var anthropicPath string
	var anthropicBody []byte
	anthropicSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&anthropicCalls, 1)
		anthropicPath = r.URL.Path
		anthropicBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"id":"msg_1",
			"type":"message",
			"role":"assistant",
			"model":"qwen-5",
			"stop_reason":"end_turn",
			"content":[{"type":"text","text":"ok"}],
			"usage":{"input_tokens":1,"output_tokens":1}
		}`))
	}))
	defer anthropicSrv.Close()

	openaiCred := config.CredentialConfig{
		Name:             "openai",
		Type:             config.ProviderTypeOpenAI,
		APIKey:           "key",
		BaseURL:          openaiSrv.URL,
		RPM:              100,
		FallbackPriority: 10,
	}
	anthropicCred := config.CredentialConfig{
		Name:             "anthropic",
		Type:             config.ProviderTypeAnthropic,
		APIKey:           "key2",
		BaseURL:          anthropicSrv.URL,
		RPM:              100,
		FallbackPriority: 20,
	}
	prx := NewTestProxyBuilder().
		WithCredentials(openaiCred, anthropicCred).
		WithMasterKey("master-key").
		WithMaxProviderRetries(1).
		Build()

	req := httptest.NewRequest("POST", "/v1/responses", strings.NewReader(`{"model":"qwen-5","input":"Hello","stream":false}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	require.Equal(t, int32(1), atomic.LoadInt32(&openaiCalls))
	require.Equal(t, int32(1), atomic.LoadInt32(&anthropicCalls))
	require.Equal(t, "/v1/messages", anthropicPath)

	var raw map[string]interface{}
	require.NoError(t, json.Unmarshal(anthropicBody, &raw))
	require.Contains(t, raw, "messages")
	require.NotContains(t, raw, "input")
}

func TestProxyRequest_UnsupportedProManRequestRoutesToNextPrimary(t *testing.T) {
	var promanCalls int32
	promanUpstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&promanCalls, 1)
		w.WriteHeader(http.StatusOK)
	}))
	defer promanUpstream.Close()

	var nextPrimaryCalls int32
	nextPrimary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&nextPrimaryCalls, 1)
		assert.Equal(t, "/v1/chat/completions", r.URL.Path)
		assert.Equal(t, "Bearer next-key", r.Header.Get("Authorization"))
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		assert.Contains(t, string(body), `"server_tool_use"`)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "chatcmpl-next",
			"object": "chat.completion",
			"choices": []map[string]any{{
				"message": map[string]string{"role": "assistant", "content": "next primary"},
			}},
		})
	}))
	defer nextPrimary.Close()

	prx := NewTestProxyBuilder().
		WithCredentials(
			config.CredentialConfig{Name: "proman", Type: config.ProviderTypeProMan, BaseURL: promanUpstream.URL, APIKey: "proman-key", RPM: 100, TPM: 10000},
			config.CredentialConfig{Name: "next-primary", Type: config.ProviderTypeProxy, BaseURL: nextPrimary.URL, APIKey: "next-key", RPM: 100, TPM: 10000},
		).
		Build()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"claude-sonnet-4-6","messages":[{"role":"assistant","content":[{"type":"server_tool_use","name":"web_search"}]}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Contains(t, w.Body.String(), "next primary")
	assert.Equal(t, int32(0), atomic.LoadInt32(&promanCalls))
	assert.Equal(t, int32(1), atomic.LoadInt32(&nextPrimaryCalls))
}

func TestProxyRequest_UnsupportedProManRequestRoutesToFallbackProxy(t *testing.T) {
	var promanCalls int32
	promanUpstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&promanCalls, 1)
		w.WriteHeader(http.StatusOK)
	}))
	defer promanUpstream.Close()

	var fallbackCalls int32
	fallback := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&fallbackCalls, 1)
		assert.Equal(t, "/v1/chat/completions", r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "chatcmpl-fallback",
			"object": "chat.completion",
			"choices": []map[string]any{{
				"message": map[string]string{"role": "assistant", "content": "fallback ok"},
			}},
		})
	}))
	defer fallback.Close()

	prx := NewTestProxyBuilder().
		WithCredentials(
			config.CredentialConfig{Name: "proman", Type: config.ProviderTypeProMan, BaseURL: promanUpstream.URL, APIKey: "proman-key", RPM: 100, TPM: 10000},
			config.CredentialConfig{Name: "fallback", Type: config.ProviderTypeProxy, BaseURL: fallback.URL, APIKey: "fallback-key", RPM: 100, TPM: 10000, IsFallback: true},
		).
		Build()
	prx.metrics = monitoring.New(true)
	monitoring.TimeToUpstreamSendSeconds.Reset()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"claude-sonnet-4-6","messages":[{"role":"assistant","content":[{"type":"server_tool_use","name":"web_search"}]}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusOK, w.Code)
	assert.Contains(t, w.Body.String(), "fallback ok")
	assert.Equal(t, int32(0), atomic.LoadInt32(&promanCalls))
	assert.Equal(t, int32(1), atomic.LoadInt32(&fallbackCalls))

	// This request's very first (and only) upstream send happens inside
	// TryFallbackProxy -- applyCredentialCompatibilityRouting skips the
	// original "proman" credential entirely and never calls forwardToProxy
	// on it. Before the fix, logCtx.Credential was only updated to the
	// fallback credential in writeFallbackResponse, which runs *after*
	// forwardToProxy/executeProxyRequest already read it inside
	// stampFirstUpstreamSend -- mislabeling the metric under "proman", a
	// credential that was never actually attempted.
	fallbackObserver, ok := monitoring.TimeToUpstreamSendSeconds.
		WithLabelValues("fallback", "/v1/chat/completions").(prometheus.Histogram)
	require.True(t, ok)
	var fallbackMetric dto.Metric
	require.NoError(t, fallbackObserver.Write(&fallbackMetric))
	assert.Equal(t, uint64(1), fallbackMetric.GetHistogram().GetSampleCount(),
		"the upstream-send-delay sample must be attributed to the fallback credential that actually sent the request")

	promanObserver, ok := monitoring.TimeToUpstreamSendSeconds.
		WithLabelValues("proman", "/v1/chat/completions").(prometheus.Histogram)
	require.True(t, ok)
	var promanMetric dto.Metric
	require.NoError(t, promanObserver.Write(&promanMetric))
	assert.Equal(t, uint64(0), promanMetric.GetHistogram().GetSampleCount(),
		"the never-attempted original credential must not receive an upstream-send-delay sample")
}

// TestProxyRequest_UnsupportedProManRequestFallbackBlockedWhenPriceUnavailable
// guards against a regression of PR #96/#115 follow-up review TODO 1:
// applyCredentialCompatibilityRouting's TryFallbackProxy branch used to
// forward the request to the fallback credential and return before
// enforceBudgetAndRateLimits' price gate ever ran, so an unpriced model could
// reach a real provider with zero billing trace. The price gate must now be
// checked before the fallback proxy is actually contacted.
func TestProxyRequest_UnsupportedProManRequestFallbackBlockedWhenPriceUnavailable(t *testing.T) {
	var promanCalls int32
	promanUpstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&promanCalls, 1)
		w.WriteHeader(http.StatusOK)
	}))
	defer promanUpstream.Close()

	var fallbackCalls int32
	fallback := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&fallbackCalls, 1)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "chatcmpl-fallback",
			"object": "chat.completion",
			"choices": []map[string]any{{
				"message": map[string]string{"role": "assistant", "content": "fallback ok"},
			}},
		})
	}))
	defer fallback.Close()

	prx := NewTestProxyBuilder().
		WithCredentials(
			config.CredentialConfig{Name: "proman", Type: config.ProviderTypeProMan, BaseURL: promanUpstream.URL, APIKey: "proman-key", RPM: 100, TPM: 10000},
			config.CredentialConfig{Name: "fallback", Type: config.ProviderTypeProxy, BaseURL: fallback.URL, APIKey: "fallback-key", RPM: 100, TPM: 10000, IsFallback: true},
		).
		Build()
	kafka := &stubKafkaManager{enabled: true}
	prx.kafkaLog = kafka
	prx.priceRegistry = models.NewModelPriceRegistry() // no price for claude-sonnet-4-6

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"claude-sonnet-4-6","messages":[{"role":"assistant","content":[{"type":"server_tool_use","name":"web_search"}]}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusServiceUnavailable, w.Code)
	assert.Equal(t, int32(0), atomic.LoadInt32(&promanCalls))
	assert.Equal(t, int32(0), atomic.LoadInt32(&fallbackCalls))

	// The rejection must still leave an audit trail — not just an app log —
	// so a forgotten price-registry entry is visible in spend logs/Kafka,
	// not just silently swallowed.
	require.Len(t, kafka.events, 1)
	assert.Equal(t, "failure", kafka.events[0].Status)
	assert.Equal(t, http.StatusServiceUnavailable, kafka.events[0].HTTPStatus)
	assert.Zero(t, kafka.events[0].TotalCost)
	assert.Contains(t, kafka.events[0].ErrorMessage, "model pricing unavailable")
}

func TestProxyRequest_UnsupportedProManRequestWithoutFallbackReturnsLocalError(t *testing.T) {
	var promanCalls int32
	promanUpstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&promanCalls, 1)
		w.WriteHeader(http.StatusOK)
	}))
	defer promanUpstream.Close()

	prx := NewTestProxyBuilder().
		WithSingleCredential("proman", config.ProviderTypeProMan, promanUpstream.URL, "proman-key").
		Build()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"claude-sonnet-4-6","messages":[{"role":"assistant","content":[{"type":"server_tool_use","name":"web_search"}]}]}`))
	req.Header.Set("Authorization", "Bearer master-key")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()

	prx.ProxyRequest(w, req)

	require.Equal(t, http.StatusBadRequest, w.Code)
	assert.Contains(t, w.Body.String(), unsupportedCredentialRequestMessage)
	assert.NotContains(t, strings.ToLower(w.Body.String()), "proman")
	assert.Equal(t, int32(0), atomic.LoadInt32(&promanCalls))
}
