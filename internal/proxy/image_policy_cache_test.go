package proxy

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/imagepolicycache"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/requestid"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
	"github.com/stretchr/testify/require"
	"github.com/valkey-io/valkey-go"
)

func TestRequestImageParts(t *testing.T) {
	cases := []struct {
		name, path, body string
		want             bool
	}{
		{"chat image", "/v1/chat/completions", `{"messages":[{"content":[{"type":"image_url","image_url":{"url":"https://example.com/image.png"}}]}]}`, true},
		{"chat text", "/v1/chat/completions", `{"messages":[{"content":"image_url"}],"metadata":{"type":"image_url"}}`, false},
		// Escaped non-ASCII content (Cyrillic, as many JSON encoders -- e.g.
		// Python's json.dumps with its default ensure_ascii=True -- write it)
		// must not be mistaken for an escaped field name: HasEscapedASCII only
		// reports an escape of a PRINTABLE ASCII CHARACTER, which Cyrillic never is.
		{"chat escaped cyrillic text, no image", "/v1/chat/completions", `{"messages":[{"content":"\u043f\u0440\u0438\u0432\u0435\u0442"}]}`, false},
		{"responses image file", "/v1/responses", `{"input":[{"content":[{"type":"input_image","file_id":"file-test"}]}]}`, true},
		{"responses escaped image type", "/v1/responses", `{"input":[{"type":"input_im\u0061ge","file_id":"file-test"}]}`, true},
		{"responses image tool output", "/v1/responses", `{"input":[{"type":"function_call_output","output":[{"type":"input_image","file_id":"file-test"}]}]}`, true},
		{"messages tool result image", "/v1/messages", `{"messages":[{"content":[{"type":"tool_result","content":["text",{"type":"image","source":{"type":"base64","data":"AA=="}}]}]}]}`, true},
		{"image edit", "/v1/images/edits", `{"images":[{"image_url":"https://example.com/image.png"}]}`, true},
		{"image edit without source image", "/v1/images/edits", `{"prompt":"Draw an image","image":null}`, false},
		{"image generation", "/v1/images/generations", `{"image":"https://example.com/image.png"}`, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, len(requestImageParts(tc.path, []byte(tc.body))) > 0)
		})
	}
}

func imagePolicyRedisTestClient(t *testing.T) valkey.Client {
	t.Helper()
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("VALKEY_ADDR not set")
	}
	client, err := valkey.NewClient(valkey.ClientOption{InitAddress: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	t.Cleanup(client.Close)
	return client
}

type memoryImagePolicyCache struct {
	mu   sync.Mutex
	keys map[imagepolicycache.RequestKey]bool
}

func (c *memoryImagePolicyCache) Contains(_ context.Context, key imagepolicycache.RequestKey) (bool, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.keys[key], nil
}

func (c *memoryImagePolicyCache) Remember(_ context.Context, key imagepolicycache.RequestKey) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.keys == nil {
		c.keys = make(map[imagepolicycache.RequestKey]bool)
	}
	c.keys[key] = true
	return nil
}

func TestProxyRequest_CachedImagePolicyRefusalContentPolicyCapture(t *testing.T) {
	var upstreamCalls atomic.Int32
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"message":"bad input","type":"invalid_request_error","code":"invalid_request"}}`)
	}))
	t.Cleanup(upstream.Close)

	prx := NewTestProxyBuilder().
		WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "upstream-key").
		Build()
	prx.modelManager.SetExternalModelIDs([]string{"gpt-4o-mini"})
	setTestModelPrice(prx, "gpt-4o-mini", &models.ModelPrice{})
	prx.imagePolicyCache = &memoryImagePolicyCache{}
	rawBodies := &stubKafkaRawBodyManager{enabled: true}
	prx.rawBodyLog = rawBodies
	prx.kafkaLog = &stubKafkaManager{enabled: true}
	prx.rawBodyStoreRawBody = true
	prx.rawBodyStoreOnlyErrors = true
	prx.rawBodyRedactSensitiveFields = true
	prx.rawBodyAllowScopedCapture = true

	now := time.Now()
	window := captureWindow(now.Add(-time.Minute), now.Add(time.Hour))
	window["air_raw_bodies"].(map[string]any)["store_only_content_policy"] = true
	const token = "sk-scoped-content-policy"
	const prompt = "hidden-prompt-marker"
	body := `{"model":"gpt-4o-mini","messages":[{"role":"user","content":[{"type":"text","text":"` + prompt + `"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}`
	hash := sha256.Sum256([]byte(token))
	require.NoError(t, prx.imagePolicyCache.Remember(t.Context(), imagepolicycache.NewImageKey(hex.EncodeToString(hash[:]), "gpt-4o-mini", []byte{0})))

	info := &litellmdb.TokenInfo{Token: token, OrganizationMetadata: window}
	send := func(payload string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		req = withTrustedClientAuth(req, token, info)
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, req)
		return w
	}

	hit := send(body)
	require.Equal(t, http.StatusBadRequest, hit.Code, hit.Body.String())
	require.Zero(t, upstreamCalls.Load())
	require.Len(t, rawBodies.events, 1)
	require.Equal(t, http.StatusBadRequest, rawBodies.events[0].HTTPStatus)
	require.Equal(t, string(ErrorOriginImagePolicyCache), rawBodies.events[0].ErrorOrigin)
	require.Contains(t, rawBodies.events[0].RequestBody, prompt)

	miss := send(strings.Replace(body, "AA==", "AQ==", 1))
	require.Equal(t, http.StatusBadRequest, miss.Code, miss.Body.String())
	require.Equal(t, int32(1), upstreamCalls.Load())
	require.Len(t, rawBodies.events, 2)
	require.NotContains(t, rawBodies.events[1].RequestBody, prompt)
}

func TestProxyRequest_ImagePolicyCacheLookup(t *testing.T) {
	client := imagePolicyRedisTestClient(t)
	cache := imagepolicycache.NewRedis(client, "test:"+uuid.NewString()+":")

	var upstreamCalls atomic.Int32
	upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		upstreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"ok"}}]}`)
	}))
	t.Cleanup(upstream.Close)

	const masterKey = "master-key"
	newProxy := func(masterKey string) *Proxy {
		builder := NewTestProxyBuilder().
			WithMasterKey(masterKey).
			WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "upstream-key").
			WithSessionSticky(time.Minute)
		builder.config.ModelManager.SetModelAliases(map[string]string{"image-alias": "gpt-4o-mini"})
		prx := builder.Build()
		prx.imagePolicyCache = cache
		return prx
	}
	prx := newProxy(masterKey)
	const chatPath = "/v1/chat/completions"
	const chatBody = `{"model":"gpt-4o-mini","session_id":"image-retry","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}`
	prx.setSessionBinding("image-retry", "gpt-4o-mini", "provider")

	hash := sha256.Sum256([]byte(masterKey))
	key := imagepolicycache.NewImageKey(hex.EncodeToString(hash[:]), "gpt-4o-mini", []byte{0})
	require.NoError(t, cache.Remember(t.Context(), key))
	request := func(prx *Proxy, path, contentType, body, token string, internal bool) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		req.Header.Set("Content-Type", contentType)
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if internal {
			req.Header.Set(HeaderAIRProxyClient, "1")
		}
		w := httptest.NewRecorder()
		prx.ProxyRequest(w, req)
		return w
	}
	assertCached := func(path, contentType, body string) {
		t.Helper()
		first := request(prx, path, contentType, body, masterKey, false)
		second := request(prx, path, contentType, body, masterKey, false)
		for _, w := range []*httptest.ResponseRecorder{first, second} {
			require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
			var response APIErrorResponse
			require.NoError(t, json.Unmarshal(w.Body.Bytes(), &response))
			require.NotNil(t, response.Error.Code)
			require.Equal(t, "content_policy_violation", *response.Error.Code)
			require.Equal(t, "The prompt was blocked by the provider's content policy", response.Error.Message)
			require.NotEmpty(t, response.RequestID)
			require.Equal(t, w.Header().Get(requestid.Header), response.RequestID)
		}
		require.NotEqual(t, first.Header().Get(requestid.Header), second.Header().Get(requestid.Header))
	}

	assertCached(chatPath, "application/json", chatBody)
	assertCached(chatPath, "application/json", chatBody+"\n")
	assertCached(chatPath, "application/json", `{"model":"image-alias","messages":[{"role":"user","content":[{"type":"text","text":"Different prompt"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}]}`)
	assertCached("/v1/responses", "application/json", `{"model":"gpt-4o-mini","input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]}`)
	assertCached("/v1/messages", "application/json", `{"model":"gpt-4o-mini","max_tokens":32,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}}]}]}`)
	assertCached("/v1/images/edits", "application/json", `{"model":"gpt-4o-mini","prompt":"Edit","image":"data:image/png;base64,AA==","mask":"data:image/png;base64,AQ=="}`)
	const editPath = "/v1/images/edits"
	multipartEdit := func(fields ...string) (contentType, body string) {
		t.Helper()
		var buffer bytes.Buffer
		form := multipart.NewWriter(&buffer)
		require.NoError(t, form.WriteField("model", "gpt-4o-mini"))
		for i, field := range fields {
			file, err := form.CreateFormFile(field, "example.png")
			require.NoError(t, err)
			_, err = file.Write([]byte{byte(i)})
			require.NoError(t, err)
		}
		require.NoError(t, form.Close())
		return form.FormDataContentType(), buffer.String()
	}
	contentType, body := multipartEdit("image[]", "mask")
	assertCached(editPath, contentType, body)
	contentType, body = multipartEdit("image[0]")
	assertCached(editPath, contentType, body)

	bound, ok := prx.sessionStore.Get("image-retry", "gpt-4o-mini")
	require.True(t, ok)
	require.Equal(t, "provider", bound)
	require.Equal(t, int32(0), upstreamCalls.Load())
	unauthorized := request(prx, chatPath, "application/json", chatBody, "", false)
	require.Equal(t, http.StatusUnauthorized, unauthorized.Code)
	require.Equal(t, int32(0), upstreamCalls.Load())

	const textBody = `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"image_url"}]}`
	externalImage := strings.Replace(chatBody, "data:image/png;base64,AA==", "https://example.com/image.png", 1)
	otherImage := strings.Replace(chatBody, "base64,AA==", "base64,AQ==", 1)
	otherModel := strings.Replace(chatBody, "gpt-4o-mini", "gpt-4o", 1)
	const multipleImages = `{"model":"gpt-4o-mini","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"image_url","image_url":{"url":"data:image/png;base64,AQ=="}}]}]}`
	misses := []*httptest.ResponseRecorder{
		request(prx, chatPath, "application/json", textBody, masterKey, false),
		request(prx, chatPath, "application/json", externalImage, masterKey, false),
		request(prx, chatPath, "application/json", otherImage, masterKey, false),
		request(prx, chatPath, "application/json", otherModel, masterKey, false),
		request(prx, chatPath, "application/json", multipleImages, masterKey, false),
		request(newProxy("another-key"), chatPath, "application/json", chatBody, "another-key", false),
		request(prx, chatPath, "application/json", chatBody, masterKey, true),
	}
	for _, fields := range [][]string{{"image", "image[1]"}, {"image[0]", "image[1]"}} {
		contentType, body := multipartEdit(fields...)
		misses = append(misses, request(prx, editPath, contentType, body, masterKey, false))
	}
	for _, w := range misses {
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	}
	require.EqualValues(t, len(misses), upstreamCalls.Load())

	client.Close()
	redisUnavailable := request(prx, chatPath, "application/json", chatBody, masterKey, false)
	require.Equal(t, http.StatusOK, redisUnavailable.Code, redisUnavailable.Body.String())
	require.EqualValues(t, len(misses)+1, upstreamCalls.Load())
}

func TestProxyRequest_CachesImageReferences(t *testing.T) {
	client := imagePolicyRedisTestClient(t)
	const path = "/v1/responses"
	for _, tc := range []struct {
		name, field, reference, otherReference string
	}{
		{"external URL", "image_url", "https://example.com/image.png?version=1", "https://example.com/image.png?version=2"},
		{"file ID", "file_id", "file-first", "file-second"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var hits atomic.Int32
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hits.Add(1)
				if r.URL.Path != path {
					t.Errorf("upstream path = %q, want %q", r.URL.Path, path)
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = io.WriteString(w, `{"error":{"code":"content_filter","message":"Blocked by content policy"}}`)
			}))
			t.Cleanup(upstream.Close)
			credential := config.CredentialConfig{Name: "provider", Type: config.ProviderTypeOpenAI, BaseURL: upstream.URL, APIKey: "upstream-key", RPM: -1, TPM: -1}
			prx := NewTestProxyBuilder().WithCredentials(credential).WithMaxProviderRetries(0).Build()
			prx.modelManager = models.New(prx.logger, 50, []config.ModelRPMConfig{
				{Name: "gpt-5-pro", ResponsesOnly: true, Credential: credential.Name, RPM: -1, TPM: -1},
			})
			prx.modelManager.LoadModelsFromConfig([]config.CredentialConfig{credential})
			prx.imagePolicyCache = imagepolicycache.NewRedis(client, "test:"+uuid.NewString()+":")

			send := func(reference string) {
				t.Helper()
				body := `{"model":"gpt-5-pro","input":[{"role":"user","content":[{"type":"input_image","` + tc.field + `":"` + reference + `"}]}]}`
				w := httptest.NewRecorder()
				prx.ProxyRequest(w, newRequestHeadersClientRequest(path, body))
				require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
				var response APIErrorResponse
				require.NoError(t, json.Unmarshal(w.Body.Bytes(), &response))
				require.NotNil(t, response.Error.Code)
				require.Equal(t, "content_policy_violation", *response.Error.Code)
			}
			send(tc.reference)
			send(tc.reference)
			require.EqualValues(t, 1, hits.Load())
			send(tc.otherReference)
			require.EqualValues(t, 2, hits.Load())
		})
	}
}

func TestProxyRequest_RemembersFinalImagePolicyRefusal(t *testing.T) {
	client := imagePolicyRedisTestClient(t)
	const ruleMessage = "The provider could not process the request"
	t.Cleanup(func() { upstreamerror.SetProviderMessageRules(nil) })
	upstreamerror.SetProviderMessageRules([]upstreamerror.ProviderMessageRule{{
		ProviderCode: "InvalidParameter",
		Code:         "content_policy_violation",
		Message:      ruleMessage,
		Status:       http.StatusBadRequest,
	}})
	const refusal = `{"error":{"code":"content_filter","message":"Blocked by content policy"}}`
	const refusalEvent = "data: " + refusal + "\n\n"
	const ruledError = `{"error":{"code":"InvalidParameter","message":"Unsupported parameter"}}`
	const ruledErrorEvent = "data: " + ruledError + "\n\n"
	const imageRequest = `{"model":"gpt-4o-mini","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}`
	const textRequest = `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"text only"}]}`
	const jsonType, eventStream = "application/json", "text/event-stream"
	streamRequest := `{"stream":true,` + imageRequest[1:]
	firstStreamEvent, _, _ := strings.Cut(streamOKChunks, "\n\n")

	cases := []struct {
		name, request, contentType, upstreamBody, upstreamPrefix string
		upstreamStatus, clientStatus                             int
		proxy, fallback, forceStream, wantCached, wantRule       bool
		cacheDisabled                                            bool
	}{
		{name: "direct", request: imageRequest, contentType: jsonType, upstreamBody: refusal, upstreamStatus: 400, clientStatus: 400, wantCached: true},
		{name: "proxy", request: imageRequest, contentType: jsonType, upstreamBody: refusal, upstreamStatus: 400, clientStatus: 400, proxy: true, wantCached: true},
		{name: "fallback", request: imageRequest, contentType: jsonType, upstreamBody: refusal, upstreamStatus: 400, clientStatus: 400, fallback: true, wantCached: true},
		{name: "fallback JSON refusal labeled SSE", request: streamRequest, contentType: eventStream, upstreamBody: "\n " + refusal, upstreamStatus: 400, clientStatus: 400, fallback: true, wantCached: true},
		{name: "fallback HTTP 400 with SSE events", request: streamRequest, contentType: eventStream, upstreamBody: refusalEvent, upstreamPrefix: firstStreamEvent + "\n\n", upstreamStatus: 400, clientStatus: 400, fallback: true},
		{name: "fallback slow JSON refusal labeled SSE", request: streamRequest, contentType: eventStream, upstreamBody: refusal[1:], upstreamPrefix: refusal[:1], upstreamStatus: 400, clientStatus: 400, fallback: true},
		{name: "fallback oversized JSON refusal labeled SSE", request: streamRequest, contentType: eventStream, upstreamBody: refusal + strings.Repeat(" ", maxRetryBodyScan), upstreamStatus: 400, clientStatus: 400, fallback: true},
		{name: "fallback JSON refusal labeled SSE with cache disabled", request: streamRequest, contentType: eventStream, upstreamBody: refusal, upstreamStatus: 400, clientStatus: 400, fallback: true, cacheDisabled: true},
		{name: "fallback ordinary JSON error labeled SSE", request: streamRequest, contentType: eventStream, upstreamBody: `{"error":{"message":"Invalid request"}}`, upstreamStatus: 400, clientStatus: 400, fallback: true},
		{name: "stream refused before HTTP commit", request: streamRequest, contentType: eventStream, upstreamBody: refusalEvent, upstreamStatus: 200, clientStatus: 400, wantCached: true},
		{name: "forced stream refused", request: imageRequest, contentType: eventStream, upstreamBody: refusalEvent, upstreamStatus: 200, clientStatus: 400, forceStream: true, wantCached: true},
		{name: "stream refused after HTTP commit", request: streamRequest, contentType: eventStream, upstreamBody: refusalEvent, upstreamPrefix: firstStreamEvent + "\n\n", upstreamStatus: 200, clientStatus: 200},
		{name: "ordinary 400", request: imageRequest, contentType: jsonType, upstreamBody: `{"error":{"message":"Invalid request"}}`, upstreamStatus: 400, clientStatus: 400},
		{name: "direct 400 with a provider message rule", request: imageRequest, contentType: jsonType, upstreamBody: ruledError, upstreamStatus: 400, clientStatus: 400, wantRule: true},
		{name: "proxy 400 with a provider message rule", request: imageRequest, contentType: jsonType, upstreamBody: ruledError, upstreamStatus: 400, clientStatus: 400, proxy: true, wantRule: true},
		{name: "fallback 400 with a provider message rule", request: imageRequest, contentType: jsonType, upstreamBody: ruledError, upstreamStatus: 400, clientStatus: 400, fallback: true, wantRule: true},
		{name: "fallback 400 with a provider message rule labeled SSE", request: streamRequest, contentType: eventStream, upstreamBody: ruledError, upstreamStatus: 400, clientStatus: 400, fallback: true},
		{name: "stream error with a provider message rule before HTTP commit", request: streamRequest, contentType: eventStream, upstreamBody: ruledErrorEvent, upstreamStatus: 200, clientStatus: 400, wantRule: true},
		{name: "forced stream error with a provider message rule", request: imageRequest, contentType: eventStream, upstreamBody: ruledErrorEvent, upstreamStatus: 200, clientStatus: 400, forceStream: true, wantRule: true},
		{name: "credential session block", request: imageRequest, contentType: jsonType, upstreamBody: `{"error":{"code":"session_blocked_by_cyber_policy","message":"This session is blocked by content policy"}}`, upstreamStatus: 400, clientStatus: 400},
		{name: "Alibaba image model refuses the text", request: imageRequest, contentType: jsonType, upstreamBody: `{"error":{"message":"Green net check rejected text (input)","code":"DataInspectionFailed"}}`, upstreamStatus: 400, clientStatus: 400},
		{name: "Alibaba image model refuses the image", request: imageRequest, contentType: jsonType, upstreamBody: `{"error":{"message":"Green net check rejected image (input)","code":"DataInspectionFailed"}}`, upstreamStatus: 400, clientStatus: 400, wantCached: true},
		{name: "Alibaba text model refuses the text", request: imageRequest, contentType: jsonType, upstreamBody: `{"error":{"message":"Input text data may contain inappropriate content.","code":"data_inspection_failed"}}`, upstreamStatus: 400, clientStatus: 400},
		{name: "text-only refusal", request: textRequest, contentType: jsonType, upstreamBody: refusal, upstreamStatus: 400, clientStatus: 400},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var hits, primaryHits atomic.Int32
			committed := [2]chan struct{}{make(chan struct{}), make(chan struct{})}
			upstream := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hit := hits.Add(1)
				w.Header().Set("Content-Type", tc.contentType)
				w.WriteHeader(tc.upstreamStatus)
				if tc.upstreamPrefix != "" {
					_, _ = io.WriteString(w, tc.upstreamPrefix)
					w.(http.Flusher).Flush()
					select {
					case <-committed[hit-1]:
					case <-r.Context().Done():
						return
					case <-time.After(2 * time.Second):
						t.Error("router did not forward the prefix while upstream was still open")
						return
					}
				}
				_, _ = io.WriteString(w, tc.upstreamBody)
			}))
			t.Cleanup(upstream.Close)
			builder := NewTestProxyBuilder().WithMaxProviderRetries(0).WithForceStreamForTTFT(tc.forceStream)
			switch {
			case tc.fallback:
				primary := newIPv4Server(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					primaryHits.Add(1)
					w.WriteHeader(http.StatusServiceUnavailable)
				}))
				t.Cleanup(primary.Close)
				builder.WithPrimaryAndFallback(primary.URL, upstream.URL)
			case tc.proxy:
				builder.WithSingleCredential("proxy", config.ProviderTypeProxy, upstream.URL, "upstream-key")
			default:
				builder.WithSingleCredential("provider", config.ProviderTypeOpenAI, upstream.URL, "upstream-key")
			}
			prx := builder.Build()
			if !tc.cacheDisabled {
				prx.imagePolicyCache = imagepolicycache.NewRedis(client, "test:"+uuid.NewString()+":")
			}

			for attempt := range 2 {
				w := &firstByteRecorder{onFirst: func() { close(committed[attempt]) }}
				prx.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", tc.request))
				require.Equal(t, tc.clientStatus, w.status, w.body.String())
				if tc.fallback && tc.contentType == eventStream && !tc.wantCached {
					require.Equal(t, tc.upstreamPrefix+tc.upstreamBody, w.body.String())
					require.Equal(t, eventStream, w.Header().Get("Content-Type"))
				}
				if tc.wantCached || tc.wantRule {
					require.Equal(t, jsonType, w.Header().Get("Content-Type"))
					var response APIErrorResponse
					require.NoError(t, json.Unmarshal(w.body.Bytes(), &response))
					require.NotNil(t, response.Error.Code)
					require.Equal(t, "content_policy_violation", *response.Error.Code)
					if tc.wantRule {
						require.Equal(t, ruleMessage, response.Error.Message)
					}
				}
			}
			wantCalls := 2
			if tc.wantCached {
				wantCalls = 1
			}
			require.EqualValues(t, wantCalls, hits.Load())
			if tc.fallback {
				require.EqualValues(t, wantCalls, primaryHits.Load())
			}
		})
	}
}
