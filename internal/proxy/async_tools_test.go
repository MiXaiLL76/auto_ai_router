package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const asyncBedrockID = "global.anthropic.claude-sonnet-5-5"
const asyncTools = `[{"name":"run_tests","input_schema":{"type":"object"}},{"type":"wait_20261101","name":"wait","max_wait_seconds":600}]`
const runningTurn = `
    {"role":"user","content":"Run the tests"},
    {"role":"assistant","content":[{"type":"tool_use","id":"toolu_job","name":"run_tests","input":{}}]},
    {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_job","status":"running","content":"started"}]}`

const runningHistory = "[" + runningTurn + "]"
const asyncHistory = "[" + runningTurn + `,
    {"role":"assistant","content":[{"type":"tool_use","id":"toolu_first_wait","name":"wait","input":{"timeout_seconds":5}}]},
    {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_first_wait","content":"No news."}]},
    {"role":"assistant","content":[{"type":"tool_use","id":"toolu_wait","name":"wait","input":{"timeout_seconds":5}}]},
    {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_wait","content":"A result arrived."},
        {"type":"tool_result","tool_use_id":"toolu_job","status":"failed","content":[{"type":"text","text":"RAVEN-734"}],"cache_control":{"type":"ephemeral"}}]}
]`

const asyncRequest = `{"model":"claude","max_tokens":128,"tools":` + asyncTools + `,"messages":` + runningHistory + `}`
const waitReply = `{"id":"msg_wait","type":"message","role":"assistant","model":"claude-sonnet-5-5","content":[{"type":"tool_use","id":"toolu_wait","name":"wait","input":{"timeout_seconds":5}}],"stop_reason":"tool_use","usage":{"input_tokens":10,"output_tokens":5}}`

func asyncProxy(t *testing.T, force bool, creds ...config.CredentialConfig) *Proxy {
	t.Helper()
	var routes []config.ModelRPMConfig
	for i, c := range creds {
		real := "claude-sonnet-5-5"
		if c.Type == config.ProviderTypeBedrock {
			real = asyncBedrockID
		}
		creds[i].RPM = 100
		creds[i].APIKey = "test"
		routes = append(routes, config.ModelRPMConfig{Name: "claude", Model: real, Credential: c.Name})
	}
	b := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(3).WithForceStreamForTTFT(force).WithSessionSticky(time.Minute)
	b.config.ModelManager = models.New(b.config.Logger, 50, routes)
	b.config.ModelManager.LoadModelsFromConfig(creds)
	return b.Build()
}

func TestAsyncToolsBedrockPreservesHistory(t *testing.T) {
	for _, tc := range []struct {
		name, history, tools string
	}{
		{"failed", asyncHistory, asyncTools},
		{"completed", strings.Replace(asyncHistory, `"failed"`, `"completed"`, 1), asyncTools},
		{"implicit completion", strings.Replace(asyncHistory, `"status":"failed",`, "", 1), asyncTools},
		{"sync error", `[{"role":"user","content":"Run the tests"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_job","name":"run_tests","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_job","is_error":true,"content":"RAVEN-734"}]}]`,
			`[{"name":"run_tests","input_schema":{"type":"object"}}]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				assert.Equal(t, "/model/"+asyncBedrockID+"/invoke", r.URL.Path)
				var got map[string]json.RawMessage
				assert.NoError(t, json.NewDecoder(r.Body).Decode(&got))
				assert.JSONEq(t, tc.history, string(got["messages"]))
				assert.JSONEq(t, tc.tools, string(got["tools"]))
				assert.JSONEq(t, `"bedrock-2023-05-31"`, string(got["anthropic_version"]))
				for _, field := range []string{"model", "stream", "stream_options", "cache_salt"} {
					assert.NotContains(t, got, field)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"id":"msg_done","type":"message","role":"assistant","content":[{"type":"thinking","thinking":"Done","signature":"sig_1"},{"type":"text","text":"done"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"output_tokens":5}}`)
			}))
			defer upstream.Close()
			p := asyncProxy(t, false, config.CredentialConfig{Name: "aws", Type: config.ProviderTypeBedrock, BaseURL: upstream.URL})
			body := `{"model":"claude","max_tokens":128,"stream":false,"stream_options":{},"cache_salt":"test","tools":` + tc.tools + `,"messages":` + tc.history + `}`
			w := postAsMaster(t, p, "/v1/messages", body)
			require.Equal(t, 200, w.Code, w.Body.String())
			assert.Contains(t, w.Body.String(), "end_turn")
			assert.Contains(t, w.Body.String(), "sig_1")
		})
	}
}

func assertWaitReply(t *testing.T, body []byte) {
	t.Helper()
	var reply struct {
		Content []json.RawMessage `json:"content"`
		Stop    string            `json:"stop_reason"`
	}
	require.NoError(t, json.Unmarshal(body, &reply), string(body))
	require.Equal(t, "tool_use", reply.Stop)
	require.Len(t, reply.Content, 1)
	assert.JSONEq(t, `{"type":"tool_use","id":"toolu_wait","name":"wait","input":{"timeout_seconds":5}}`, string(reply.Content[0]))
}

func TestAsyncToolsWaitStream(t *testing.T) {
	events := []string{
		`{"type":"message_start","message":{"id":"msg_wait","type":"message","role":"assistant","model":"claude-sonnet-5-5","content":[],"usage":{"input_tokens":10,"output_tokens":0}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_wait","name":"wait","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"timeout_"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"seconds\":5}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":5}}`,
		`{"type":"message_stop"}`,
	}
	for _, provider := range []config.ProviderType{config.ProviderTypeBedrock, config.ProviderTypeAnthropic} {
		for _, force := range []bool{false, true} {
			name := string(provider) + "/stream"
			if force {
				name = string(provider) + "/forced"
			}
			t.Run(name, func(t *testing.T) {
				upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					var got map[string]json.RawMessage
					assert.NoError(t, json.NewDecoder(r.Body).Decode(&got))
					assert.JSONEq(t, asyncTools, string(got["tools"]))
					assert.JSONEq(t, runningHistory, string(got["messages"]))
					if provider == config.ProviderTypeBedrock {
						assert.Equal(t, "/model/"+asyncBedrockID+"/invoke-with-response-stream", r.URL.Path)
						assert.NotContains(t, got, "stream")
						w.Header().Set("Content-Type", "application/vnd.amazon.eventstream")
						for _, event := range events {
							_, _ = w.Write(buildBedrockEventFrame(event))
						}
					} else {
						assert.Equal(t, "/v1/messages", r.URL.Path)
						assert.Equal(t, "true", string(got["stream"]))
						w.Header().Set("Content-Type", "text/event-stream")
						for _, event := range events {
							_, _ = io.WriteString(w, "data: "+event+"\n\n")
						}
					}
				}))
				defer upstream.Close()
				p := asyncProxy(t, force, config.CredentialConfig{Name: "primary", Type: provider, BaseURL: upstream.URL})
				body := asyncRequest
				if !force {
					body = strings.Replace(body, "{", `{"stream":true,`, 1)
				}
				w := postAsMaster(t, p, "/v1/messages", body)
				require.Equal(t, 200, w.Code, w.Body.String())
				if force {
					assertWaitReply(t, w.Body.Bytes())
					return
				}
				chunks, _ := loopGateSSEChunks(t, w.Body.String())
				var input strings.Builder
				for _, chunk := range chunks {
					if chunk["type"] == "content_block_delta" {
						delta := chunk["delta"].(map[string]any)
						require.Equal(t, "input_json_delta", delta["type"])
						input.WriteString(delta["partial_json"].(string))
					}
				}
				assert.JSONEq(t, `{"timeout_seconds":5}`, input.String())
				assert.Contains(t, w.Body.String(), `"name":"wait"`)
				assert.Contains(t, w.Body.String(), "toolu_wait")
				assert.Contains(t, w.Body.String(), `"stop_reason":"tool_use"`)
				assert.Contains(t, w.Body.String(), "message_stop")
			})
		}
	}
}

func TestAsyncToolsRejectIncompatibleRoutes(t *testing.T) {
	var calls atomic.Int32
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer upstream.Close()
	p := asyncProxy(t, false,
		config.CredentialConfig{Name: "chat", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL},
		config.CredentialConfig{Name: "comet", Type: config.ProviderTypeCometAPI, BaseURL: upstream.URL},
		config.CredentialConfig{Name: "peer", Type: config.ProviderTypeProxy, BaseURL: upstream.URL, IsFallback: true},
	)
	for _, body := range []string{
		`{"model":"claude","max_tokens":128,"tools":` + asyncTools + `,"messages":[{"role":"user","content":"go"}]}`,
		`{"model":"claude","max_tokens":128,"messages":` + asyncHistory + `}`,
	} {
		w := postAsMaster(t, p, "/v1/messages", body)
		require.Equal(t, 400, w.Code, w.Body.String())
		assert.Contains(t, w.Body.String(), "async")
	}
	w := postAsMaster(t, p, "/v1/messages", strings.Replace(asyncRequest, `"status":"running"`, `"status":"running","is_error":true`, 1))
	require.Equal(t, 400, w.Code)
	assert.Contains(t, w.Body.String(), "is_error")
	assert.Zero(t, calls.Load())
}

func TestAsyncToolsRetrySkipsIncompatibleRoutes(t *testing.T) {
	var incompatible, primary, direct atomic.Int32
	other := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		incompatible.Add(1)
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer other.Close()
	aws := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		primary.Add(1)
		assert.Equal(t, "/model/"+asyncBedrockID+"/invoke", r.URL.Path)
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = io.WriteString(w, `{"message":"busy"}`)
	}))
	defer aws.Close()
	native := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		direct.Add(1)
		assert.Equal(t, "/v1/messages", r.URL.Path)
		var got map[string]json.RawMessage
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&got))
		assert.JSONEq(t, asyncTools, string(got["tools"]))
		assert.JSONEq(t, runningHistory, string(got["messages"]))
		assert.NotContains(t, got, "anthropic_version")
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, waitReply)
	}))
	defer native.Close()
	p := asyncProxy(t, false,
		config.CredentialConfig{Name: "chat", Type: config.ProviderTypeOpenAI, BaseURL: other.URL, Priority: 1},
		config.CredentialConfig{Name: "aws", Type: config.ProviderTypeBedrock, BaseURL: aws.URL, Priority: 2},
		config.CredentialConfig{Name: "gateway", Type: config.ProviderTypeCometAPI, BaseURL: other.URL, Priority: 3},
		config.CredentialConfig{Name: "direct", Type: config.ProviderTypeAnthropic, BaseURL: native.URL, Priority: 4},
	)
	p.sessionStore.Set("session-1", "claude", "chat")
	body := strings.Replace(asyncRequest, "{", `{"session_id":"session-1",`, 1)
	w := postAsMaster(t, p, "/v1/messages", body)
	require.Equal(t, 200, w.Code, w.Body.String())
	assertWaitReply(t, w.Body.Bytes())
	assert.EqualValues(t, 1, primary.Load())
	assert.EqualValues(t, 1, direct.Load())
	assert.Zero(t, incompatible.Load())

	p = asyncProxy(t, false,
		config.CredentialConfig{Name: "aws", Type: config.ProviderTypeBedrock, BaseURL: aws.URL},
		config.CredentialConfig{Name: "peer", Type: config.ProviderTypeProxy, BaseURL: other.URL, IsFallback: true},
	)
	w = postAsMaster(t, p, "/v1/messages", asyncRequest)
	assert.Equal(t, http.StatusTooManyRequests, w.Code, w.Body.String())
	assert.EqualValues(t, 2, primary.Load())
	assert.Zero(t, incompatible.Load())
}

func TestAsyncToolsRespectModelAndCredentialSettings(t *testing.T) {
	disabled := false
	aws := config.CredentialConfig{Name: "aws", Type: config.ProviderTypeBedrock}
	direct := config.CredentialConfig{Name: "direct", Type: config.ProviderTypeAnthropic, BaseURL: "https://api.anthropic.com"}
	b := NewTestProxyBuilder().WithCredentials(aws, direct)
	b.config.ModelManager = models.New(b.config.Logger, 50, []config.ModelRPMConfig{
		{Name: "claude", Credential: direct.Name, PassthroughMessages: &disabled},
		{Name: "claude", Credential: aws.Name, Model: "global.meta.llama"},
		{Name: "other", Credential: aws.Name, Model: asyncBedrockID},
	})
	b.config.ModelManager.LoadModelsFromConfig(b.config.Credentials)
	p := b.Build()
	ctx := &RequestLogContext{}
	assert.False(t, p.admitAsyncTools(httptest.NewRecorder(), ctx, "claude", asyncBedrockID, nil))
	assert.False(t, p.admitAsyncTools(httptest.NewRecorder(), ctx, "other", "other", map[string]bool{"aws": true}))
	ctx.Scope = ctx.Scope.RestrictCredentialNames([]string{"direct"})
	assert.False(t, p.admitAsyncTools(httptest.NewRecorder(), ctx, "other", "other", nil))
}

func TestAsyncToolsBedrockRejectsInvalidRequest(t *testing.T) {
	var calls atomic.Int32
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_, _ = io.WriteString(w, waitReply)
	}))
	defer upstream.Close()
	p := asyncProxy(t, false, config.CredentialConfig{Name: "aws", Type: config.ProviderTypeBedrock, BaseURL: upstream.URL})
	for _, body := range []string{
		strings.Replace(asyncRequest, `"max_tokens":128,`, "", 1),
		strings.Replace(asyncRequest, `128`, `null`, 1),
		strings.Replace(asyncRequest, `128`, `0`, 1),
		strings.Replace(asyncRequest, runningHistory, "[]", 1),
		strings.Replace(asyncRequest, runningHistory, "null", 1),
	} {
		w := postAsMaster(t, p, "/v1/messages", body)
		assert.Equal(t, 400, w.Code, w.Body.String())
	}
	assert.Zero(t, calls.Load())
}
