package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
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
						return anthropic.DownloadAndEncodeImage("http://127.0.0.1/private", param, budget)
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
	const part = `{"type":"image_url","image_url":{"url":"https://img.example/photo"}}`
	body := `{"model":"gpt-6-sol","messages":[{"role":"user","content":[` + strings.Repeat(part+",", 59) + part + `]}]}`
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		assert.NoError(t, err)
		w.Header().Set("Content-Type", "application/json")
		switch r.Header.Get("Authorization") {
		case "Bearer first":
			assert.Equal(t, 60, strings.Count(string(b), "data:image/jpeg;base64,Qg=="))
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = io.WriteString(w, `{"error":{"message":"unavailable"}}`)
		case "Bearer direct":
			assert.Equal(t, 60, strings.Count(string(b), "https://img.example/photo"))
			_, _ = io.WriteString(w, requestHeadersCases[0].response)
		default:
			t.Error("credential with exhausted budget reached upstream")
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer upstream.Close()
	var creds []config.CredentialConfig
	for i, name := range []string{"first", "second", "direct"} {
		creds = append(creds, config.CredentialConfig{Name: name, APIKey: name, Type: config.ProviderTypeOpenAI, InlineImageURLs: i < 2, BaseURL: upstream.URL, Priority: i, RPM: 100, TPM: 100000})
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
	assert.Equal(t, 101, attempts)
}
