package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/moderation"
	"github.com/stretchr/testify/require"
)

func selectionTestProxy(t *testing.T, m *moderation.Moderator, all, images any) (*Proxy, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"reply","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"provider reply"},"finish_reason":"stop"}]}`))
	}))
	t.Cleanup(upstream.Close)
	builder := NewTestProxyBuilder().WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "key")
	manager := models.New(builder.config.Logger, 100, []config.ModelRPMConfig{{Name: "test-model", Credential: "provider"}})
	manager.LoadModelsFromConfig(builder.config.Credentials)
	manager.SetCredentials(builder.config.Credentials)
	p := builder.WithModelManager(manager).Build()
	p.moderation = m
	withModerationTestClient(p, all)
	// The fixture stores the organization metadata on its returned token information.
	db := p.LiteLLMDB.(scopeTestDB)
	db.info.OrganizationMetadata[moderationAttachmentsEnabledMetadataField] = images
	p.LiteLLMDB = db
	return p, &calls
}

func selectionTestRequest(p *Proxy, path, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer client-key")
	req.Header.Set("Content-Type", "application/json")
	reply := httptest.NewRecorder()
	if path == "/v1/responses/compact" {
		p.HandleCompactResponse(reply, req)
	} else {
		p.ProxyRequest(reply, req)
	}
	return reply
}

func TestModerationFlagCombinationsReachProviderOnce(t *testing.T) {
	for _, global := range []bool{false, true} {
		for _, all := range []bool{false, true} {
			for _, images := range []bool{false, true} {
				for _, hasImage := range []bool{false, true} {
					t.Run(fmt.Sprintf("global=%t/all=%t/images=%t/image=%t", global, all, images, hasImage), func(t *testing.T) {
						var calls atomic.Int32
						api := newModerationTestGuard(t, func(context.Context, string) (string, int) { calls.Add(1); return moderationTestSafe, http.StatusOK })
						t.Cleanup(api.Close)
						m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: global, Endpoint: api.URL})
						require.NoError(t, err)
						p, provider := selectionTestProxy(t, m, all, images)
						content := `"private prompt"`
						if hasImage {
							content = `[{"type":"text","text":"private prompt"},{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}]`
						}
						body := `{"model":"test-model","messages":[{"role":"user","content":` + content + `}]}`
						reply := selectionTestRequest(p, "/v1/chat/completions", body)
						require.Equal(t, 200, reply.Code, reply.Body.String())
						require.EqualValues(t, 1, provider.Load())
						expected := int32(0)
						if global && (all || (images && hasImage)) {
							expected = 1
						}
						require.Equal(t, expected, calls.Load())
					})
				}
			}
		}
	}
}

func TestModerationThresholdAndErrorsAcrossModes(t *testing.T) {
	for _, mode := range []config.ModerationMode{config.ModerationObserve, config.ModerationEnforce} {
		for _, scenario := range []string{"below", "at", "above", "http", "unavailable", "timeout", "invalid", "auth"} {
			t.Run(string(mode)+"/"+scenario, func(t *testing.T) {
				var calls atomic.Int32
				api := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					calls.Add(1)
					switch scenario {
					case "http":
						w.WriteHeader(503)
						return
					case "timeout":
						select {
						case <-r.Context().Done():
						case <-time.After(300 * time.Millisecond):
						}
						return
					case "invalid":
						_, _ = w.Write([]byte(`{"answers":{}}`))
						return
					}
					score := 0.9
					if scenario == "below" {
						score = 0.89
					}
					if scenario == "above" {
						score = 0.91
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"answers": map[string]any{"sexual_content": map[string]any{"type": "noul", "noul": score}}})
				}))
				t.Cleanup(api.Close)
				cfg := config.ModerationConfig{Enabled: true, Mode: mode, Endpoint: api.URL, Timeout: time.Second}
				if scenario == "timeout" {
					cfg.Timeout = 100 * time.Millisecond
				}
				var status []int
				if scenario == "auth" {
					status = []int{401}
				}
				m, err := newModerationTestClient(t, cfg, status...)
				require.NoError(t, err)
				if scenario == "unavailable" {
					api.Close()
				}
				p, provider := selectionTestProxy(t, m, true, false)
				var log bytes.Buffer
				p.logger = slog.New(slog.NewJSONHandler(&log, nil))
				reply := selectionTestRequest(p, "/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":"private prompt"}]}`)
				blocked := mode == config.ModerationEnforce && (scenario == "at" || scenario == "above")
				if blocked {
					require.Equal(t, 400, reply.Code)
					require.Zero(t, provider.Load())
				} else {
					require.Equal(t, 200, reply.Code, reply.Body.String())
					require.EqualValues(t, 1, provider.Load())
				}
				isError := scenario == "http" || scenario == "unavailable" || scenario == "timeout" || scenario == "invalid" || scenario == "auth"
				if isError {
					var failure map[string]any
					for _, line := range strings.Split(log.String(), "\n") {
						var entry map[string]any
						if json.Unmarshal([]byte(line), &entry) == nil && entry["msg"] == "Moderation failed; forwarding request to provider" {
							failure = entry
						}
					}
					require.NotNil(t, failure, log.String())
					require.Nil(t, failure["moderation_score"])
					kinds := map[string]string{"http": "http", "unavailable": "transport", "timeout": "timeout", "invalid": "response", "auth": "auth"}
					require.Equal(t, kinds[scenario], failure["moderation_error_kind"])
					require.Contains(t, failure, "moderation_duration_ms")
					require.Contains(t, failure, "moderation_http_status")
					require.NotContains(t, log.String(), "private prompt")
				}
			})
		}
	}
}

func TestCompactImageSelectionUsesOriginalInputOnce(t *testing.T) {
	for _, image := range []bool{false, true} {
		t.Run(fmt.Sprint(image), func(t *testing.T) {
			var calls atomic.Int32
			api := newModerationTestGuard(t, func(context.Context, string) (string, int) { calls.Add(1); return moderationTestSafe, 200 })
			t.Cleanup(api.Close)
			m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Endpoint: api.URL})
			require.NoError(t, err)
			p, provider := selectionTestProxy(t, m, false, true)
			content := `"text"`
			if image {
				content = `[{"type":"input_text","text":"check"},{"type":"input_image","image_url":"data:image/png;base64,eA=="}]`
			}
			reply := selectionTestRequest(p, "/v1/responses/compact", `{"model":"test-model","input":[{"role":"user","content":`+content+`}]}`)
			require.Equal(t, 200, reply.Code, reply.Body.String())
			require.EqualValues(t, 1, provider.Load())
			expected := int32(0)
			if image {
				expected = 1
			}
			require.Equal(t, expected, calls.Load())
		})
	}
}

func TestNativeWebSocketImageOnlySelection(t *testing.T) {
	var calls atomic.Int32
	api := newModerationTestGuard(t, func(context.Context, string) (string, int) { calls.Add(1); return moderationTestUnsafe, 200 })
	t.Cleanup(api.Close)
	m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Endpoint: api.URL})
	require.NoError(t, err)
	ws := newNativeWSFixture(t, config.ProviderTypeOpenAI, "", func(p *Proxy) {
		p.moderation = m
		p.LiteLLMDB.(*nativeWSTestDB).tokens["client-key"].OrganizationMetadata = map[string]any{moderationEnabledMetadataField: false, moderationAttachmentsEnabledMetadataField: true}
	})
	wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":"text"}`)
	upstream := ws.upstream(t)
	wsEvent(t, upstream, "response.create")
	wsWrite(t, upstream, wsCreated("resp_images"))
	wsEvent(t, ws.client, "response.created")
	require.Zero(t, calls.Load())
	wsWrite(t, ws.client, `{"type":"response.steer","previous_response_id":"resp_images","input":[{"role":"user","content":[{"type":"input_text","text":"check"},{"type":"input_image","image_url":"data:image/png;base64,eA=="}]}]}`)
	event := wsEvent(t, ws.client, "error")
	require.Contains(t, string(event["error"]), "content_policy_violation")
	require.EqualValues(t, 1, calls.Load())
	wsWrite(t, ws.client, `{"type":"response.steer","previous_response_id":"resp_images","input":"text"}`)
	wsEvent(t, upstream, "response.steer")
	require.EqualValues(t, 1, calls.Load())
}

func TestNativeWebSocketPreviousAttachmentRemainsInModerationContext(t *testing.T) {
	var calls atomic.Int32
	api := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Input []moderation.InputBlock `json:"input"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
		calls.Add(1)
		require.Equal(t, "image", payload.Input[0].Type)
		if calls.Load() == 2 {
			require.Len(t, payload.Input, 2)
			require.Equal(t, "text", payload.Input[1].Type)
		}
		_, _ = w.Write([]byte(`{"answers":{"sexual_content":{"type":"noul","noul":0.01}}}`))
	}))
	t.Cleanup(api.Close)
	m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Endpoint: api.URL})
	require.NoError(t, err)
	ws := newNativeWSFixture(t, config.ProviderTypeOpenAI, "", func(p *Proxy) {
		p.moderation = m
		p.LiteLLMDB.(*nativeWSTestDB).tokens["client-key"].OrganizationMetadata = map[string]any{moderationAttachmentsEnabledMetadataField: true}
	})
	wsWrite(t, ws.client, `{"type":"response.create","model":"astra","input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,eA=="}]}]}`)
	upstream := ws.upstream(t)
	wsEvent(t, upstream, "response.create")
	wsWrite(t, upstream, wsCreated("resp_image"))
	wsEvent(t, ws.client, "response.created")
	wsWrite(t, ws.client, `{"type":"response.steer","previous_response_id":"resp_image","input":"describe the image"}`)
	wsEvent(t, upstream, "response.steer")
	require.EqualValues(t, 2, calls.Load())
}

func TestModerationImageFlagRequiresOrganizationBoolean(t *testing.T) {
	for _, flag := range []any{nil, "true", 1, false} {
		t.Run(fmt.Sprint(flag), func(t *testing.T) {
			var calls atomic.Int32
			api := newModerationTestGuard(t, func(context.Context, string) (string, int) { calls.Add(1); return moderationTestUnsafe, 200 })
			t.Cleanup(api.Close)
			m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Endpoint: api.URL})
			require.NoError(t, err)
			p, provider := selectionTestProxy(t, m, false, flag)
			db := p.LiteLLMDB.(scopeTestDB)
			db.info.Metadata[moderationAttachmentsEnabledMetadataField] = true
			reply := selectionTestRequest(p, "/v1/chat/completions", `{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"check"},{"type":"image_url","image_url":{"url":"data:image/png;base64,eA=="}}]}]}`)
			require.Equal(t, 200, reply.Code, reply.Body.String())
			require.EqualValues(t, 1, provider.Load())
			require.Zero(t, calls.Load())
		})
	}
}

func TestAttachmentModerationErrorForwardsOriginalRequest(t *testing.T) {
	var calls atomic.Int32
	api := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var payload struct {
			Input []moderation.InputBlock `json:"input"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&payload))
		// The zip is not a media type the Decisions API reads, so it is left out
		// of the request instead of making the whole check fail: the text is
		// still screened.
		require.Len(t, payload.Input, 1)
		require.Equal(t, "private prompt", payload.Input[0].Text)
		w.WriteHeader(http.StatusBadRequest)
	}))
	t.Cleanup(api.Close)
	m, err := newModerationTestClient(t, config.ModerationConfig{Enabled: true, Endpoint: api.URL})
	require.NoError(t, err)
	p, provider := selectionTestProxy(t, m, false, true)
	body := `{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"private prompt"},{"type":"file","file":{"filename":"a.zip","file_url":"https://example.invalid/a.zip"}}]}]}`
	reply := selectionTestRequest(p, "/v1/chat/completions", body)
	require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
	require.EqualValues(t, 1, calls.Load())
	require.EqualValues(t, 1, provider.Load())
}
