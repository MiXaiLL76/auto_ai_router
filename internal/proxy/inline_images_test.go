package proxy

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func TestInlineImageURLs(t *testing.T) {
	for _, tc := range []struct{ path, body, response string }{
		{"/v1/chat/completions", `{"model":"gpt-6-sol","messages":[
 {"role":"user","content":[{"type":"image_url","image_url":{"url":"https://img.example/old","detail":"low"}}]},
 {"role":"assistant","content":"ok"},
 {"role":"user","content":[{"type":"image_url","image_url":{"url":"http://img.example/new"}},{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}}]}]}`, requestHeadersCases[0].response},
		{"/v1/responses", `{"model":"gpt-6-sol","input":[
 {"role":"user","content":[{"type":"input_image","image_url":"https://img.example/old","detail":"low"}]},
 {"role":"assistant","content":"ok"},
 {"role":"user","content":[{"type":"input_image","image_url":"http://img.example/new"},{"type":"input_image","image_url":"s3://bucket/key"}]}]}`,
			`{"id":"resp_1","object":"response","status":"completed","model":"gpt-6-sol","output":[],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`},
	} {
		for _, mode := range []string{"enabled", "disabled", "download failure", "provider failure"} {
			t.Run(tc.path+"/"+mode, func(t *testing.T) {
				var downloads []string
				var sent []string
				var mu sync.Mutex
				upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					b, err := io.ReadAll(r.Body)
					assert.NoError(t, err)
					assert.Equal(t, tc.path, r.URL.Path)
					mu.Lock()
					sent = append(sent, r.Header.Get("Authorization"))
					mu.Unlock()
					w.Header().Set("Content-Type", "application/json")
					assert.Contains(t, string(b), `"detail":"low"`)
					if tc.path == "/v1/responses" {
						assert.Contains(t, string(b), "s3://bucket/key")
					} else {
						assert.Contains(t, string(b), "data:image/png;base64,QQ==")
					}
					if r.Header.Get("Authorization") == "Bearer inline" {
						assert.NotContains(t, string(b), "img.example")
						assert.Equal(t, 2, strings.Count(string(b), "data:image/jpeg;base64,Qg=="))
						if mode == "provider failure" {
							w.WriteHeader(503)
							_, _ = io.WriteString(w, `{"error":{"message":"unavailable"}}`)
							return
						}
					} else {
						assert.Contains(t, string(b), "https://img.example/old")
						assert.Contains(t, string(b), "http://img.example/new")
					}
					_, _ = io.WriteString(w, tc.response)
				}))
				defer upstream.Close()
				var first config.CredentialConfig
				require.NoError(t, yaml.Unmarshal([]byte("name: bedrock\ntype: openai\napi_key: inline\ninline_image_urls: true\nrpm: 100\ntpm: 100000"), &first))
				first.BaseURL = upstream.URL
				direct := config.CredentialConfig{Name: "direct", Type: config.ProviderTypeOpenAI, APIKey: "direct", BaseURL: upstream.URL, Priority: 1, RPM: 100, TPM: 100000}
				creds := []config.CredentialConfig{first, direct}
				if mode == "disabled" {
					creds = creds[1:]
				}
				p := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(1).Build()
				var shared *converterutil.ImageFetchBudget
				p.downloadImage = func(url, param string, budget *converterutil.ImageFetchBudget) (*anthropic.ContentBlock, error) {
					require.NotNil(t, budget)
					if shared == nil {
						shared = budget
					}
					require.Same(t, shared, budget)
					downloads = append(downloads, url)
					if mode == "download failure" && len(downloads) == 2 {
						return nil, converterutil.NewImageError(converterutil.ImageErrorFetchFailed, param)
					}
					return &anthropic.ContentBlock{Source: &anthropic.MediaSource{MediaType: "image/jpeg", Data: "Qg=="}}, nil
				}
				w := httptest.NewRecorder()
				p.ProxyRequest(w, newRequestHeadersClientRequest(tc.path, tc.body))
				require.Equal(t, 200, w.Code, w.Body.String())
				if mode == "disabled" {
					assert.Empty(t, downloads)
				} else {
					assert.Equal(t, []string{"https://img.example/old", "http://img.example/new"}, downloads)
				}
				mu.Lock()
				defer mu.Unlock()
				switch mode {
				case "enabled":
					assert.Equal(t, []string{"Bearer inline"}, sent)
				case "provider failure":
					assert.Equal(t, []string{"Bearer inline", "Bearer direct"}, sent)
				default:
					assert.Equal(t, []string{"Bearer direct"}, sent)
				}
			})
		}
	}
}

// A second inline credential cannot restart the download budget after a 503.
func TestInlineImageURLsSharedBudget(t *testing.T) {
	var parts []string
	for i := range 60 {
		parts = append(parts, fmt.Sprintf(`{"type":"image_url","image_url":{"url":"https://img.example/photo/%d"}}`, i))
	}
	body := `{"model":"gpt-6-sol","messages":[{"role":"user","content":[` + strings.Join(parts, ",") + `]}]}`
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		w.Header().Set("Content-Type", "application/json")
		switch r.Header.Get("Authorization") {
		case "Bearer first":
			assert.Equal(t, 60, strings.Count(string(b), "data:image/jpeg;base64,Qg=="))
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"message":"unavailable"}}`)
		case "Bearer second":
			assert.Equal(t, 60, strings.Count(string(b), "data:image/jpeg;base64,Qg=="))
			_, _ = io.WriteString(w, requestHeadersCases[0].response)
		default:
			t.Error("unexpected credential reached upstream")
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer upstream.Close()
	var creds []config.CredentialConfig
	for i, name := range []string{"first", "second"} {
		creds = append(creds, config.CredentialConfig{Name: name, APIKey: name, Type: config.ProviderTypeOpenAI, InlineImageURLs: true, BaseURL: upstream.URL, Priority: i, RPM: 100, TPM: 100000})
	}
	p := NewTestProxyBuilder().WithCredentials(creds...).WithMaxProviderRetries(2).Build()
	p.imageDownload.MaxCount = 100
	attempts := 0
	p.downloadImage = func(_ string, param string, budget *converterutil.ImageFetchBudget) (*anthropic.ContentBlock, error) {
		attempts++
		if !budget.Reserve() {
			return nil, converterutil.NewImageError(converterutil.ImageErrorTooManyImages, param)
		}
		return &anthropic.ContentBlock{Source: &anthropic.MediaSource{MediaType: "image/jpeg", Data: "Qg=="}}, nil
	}
	w := httptest.NewRecorder()
	p.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", body))
	require.Equal(t, 200, w.Code, w.Body.String())
	assert.Equal(t, 60, attempts)
}

func TestInlineImageURLsOutgoingShape(t *testing.T) {
	for _, tc := range []struct{ path, out, body string }{
		{"/v1/chat/completions", "/v1/responses", `{"model":"gpt-5-pro","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://img.example/photo"}}]}]}`},
		{"/v1/messages", "/v1/chat/completions", `{"model":"gpt-5-pro","max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://img.example/photo"}}]}]}`},
		{"/v1/responses", "/v1/responses", `{"model":"gpt-5-pro","input":{"role":"user","content":[{"type":"input_image","image_url":"https://img.example/photo"}]}}`},
	} {
		t.Run(tc.path, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, err := io.ReadAll(r.Body)
				assert.NoError(t, err)
				assert.Equal(t, tc.out, r.URL.Path)
				assert.Contains(t, string(b), "data:image/jpeg;base64,Qg==")
				assert.NotContains(t, string(b), "img.example")
				w.Header().Set("Content-Type", "application/json")
				if tc.out == "/v1/responses" {
					_, _ = io.WriteString(w, `{"id":"resp_1","object":"response","status":"completed","model":"gpt-5-pro","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`)
				} else {
					_, _ = io.WriteString(w, requestHeadersCases[0].response)
				}
			}))
			defer upstream.Close()
			cred := config.CredentialConfig{Name: "inline", Type: config.ProviderTypeOpenAI, InlineImageURLs: true, BaseURL: upstream.URL, APIKey: "inline", RPM: -1, TPM: -1}
			p := NewTestProxyBuilder().WithCredentials(cred).Build()
			p.modelManager = models.New(p.logger, 50, []config.ModelRPMConfig{{Name: "gpt-5-pro", Credential: cred.Name, ResponsesOnly: tc.path == "/v1/chat/completions", RPM: -1, TPM: -1}})
			p.modelManager.LoadModelsFromConfig([]config.CredentialConfig{cred})
			p.downloadImage = func(_ string, _ string, _ *converterutil.ImageFetchBudget) (*anthropic.ContentBlock, error) {
				return &anthropic.ContentBlock{Source: &anthropic.MediaSource{MediaType: "image/jpeg", Data: "Qg=="}}, nil
			}
			if tc.path == "/v1/responses" {
				// Passthrough normally wraps a single object in an array before inlining.
				// When the inliner receives an object directly it must preserve that shape.
				got, err := p.inlineImageURLs(reqbody.New([]byte(tc.body)), tc.path, p.newImageFetchBudget())
				require.NoError(t, err)
				assert.JSONEq(t, strings.Replace(tc.body, "https://img.example/photo", "data:image/jpeg;base64,Qg==", 1), string(got.Bytes()))
			}
			w := httptest.NewRecorder()
			p.ProxyRequest(w, newRequestHeadersClientRequest(tc.path, tc.body))
			require.Equal(t, 200, w.Code, w.Body.String())
		})
	}
}

// A Qodo-flagged finding (#529): with inline downloading enabled, a text-only
// request body was still decoded whole (decodeVisionBody, a map[string]any
// of the entire body) before discovering it had no image to inline at all.
// inlineImageURLs now checks analyzeInputMedia's cheap jsonscan-based result
// first (input_media.go's own doc comment explains why that pass is cheap
// where a full decode is not) and returns the body unchanged without ever
// calling decodeVisionBody when there is no image_url/input_image part.
//
// p.downloadImage is left nil on purpose: a text-only body must never reach
// the code that would call it, for either format - if the fast path were
// ever removed and the slow path somehow still produced zero images to
// fetch, this would still pass; the real guard against losing the fast path
// is the behavior-preservation itself, locked in below and by every other
// case in TestInlineImageURLs continuing to pass unchanged.
func TestInlineImageURLsSkipsDecodeForTextOnlyBody(t *testing.T) {
	p := NewTestProxyBuilder().Build()
	budget := &converterutil.ImageFetchBudget{}
	for _, tc := range []struct {
		path, body string
	}{
		{"/v1/chat/completions", `{"model":"gpt-6-sol","messages":[{"role":"user","content":"just text, no images"},{"role":"assistant","content":"ok"}]}`},
		{"/v1/responses", `{"model":"gpt-6-sol","input":[{"role":"user","content":[{"type":"input_text","text":"just text, no images"}]}]}`},
	} {
		t.Run(tc.path, func(t *testing.T) {
			out, err := p.inlineImageURLs(reqbody.New([]byte(tc.body)), tc.path, budget)
			require.NoError(t, err)
			assert.Equal(t, tc.body, string(out.Bytes()), "a text-only body must come back byte-for-byte unchanged")
		})
	}
}

func TestInlineImageURLsExhaustedCascade(t *testing.T) {
	for _, tc := range []struct {
		reason converterutil.ImageErrorReason
		status int
	}{
		{converterutil.ImageErrorURLNotAllowed, 400}, {converterutil.ImageErrorTooLarge, 413},
	} {
		cred := config.CredentialConfig{Name: "inline", Type: config.ProviderTypeOpenAI, InlineImageURLs: true, BaseURL: "https://upstream.invalid", APIKey: "inline", RPM: -1, TPM: -1}
		p := NewTestProxyBuilder().WithCredentials(cred).WithMaxProviderRetries(1).Build()
		if tc.status == 413 {
			p.downloadImage = func(_ string, param string, _ *converterutil.ImageFetchBudget) (*anthropic.ContentBlock, error) {
				return nil, converterutil.NewImageError(tc.reason, param)
			}
		}
		w := httptest.NewRecorder()
		p.ProxyRequest(w, newRequestHeadersClientRequest("/v1/chat/completions", `{"model":"gpt-6-sol","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://127.0.0.1/private?secret=1"}}]}]}`))
		require.Equal(t, tc.status, w.Code, w.Body.String())
		assert.Contains(t, w.Body.String(), converterutil.ImageErrorCode(tc.reason))
		assert.Contains(t, w.Body.String(), "messages.content.image_url.url")
		assert.NotContains(t, w.Body.String(), "secret")
	}
}
