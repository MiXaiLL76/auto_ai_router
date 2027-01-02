package webui

import (
	"io/fs"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

type fakeBackend struct {
	config *config.Config
	health *httputil.ProxyHealthResponse
	trace  *httputil.ProxyTraceResponse
	// calls counts Health and Trace calls: the frame of a page must not
	// make any.
	calls int
	// lastAuth is the Authorization header of the last data request.
	lastAuth string
}

func (b *fakeBackend) Version() string        { return "v1.2.3" }
func (b *fakeBackend) Commit() string         { return "0123456789abcdef" }
func (b *fakeBackend) Config() *config.Config { return b.config }

func (b *fakeBackend) Health(r *http.Request) *httputil.ProxyHealthResponse {
	b.calls++
	b.lastAuth = r.Header.Get("Authorization")
	return b.health
}

func (b *fakeBackend) Trace(r *http.Request) *httputil.ProxyTraceResponse {
	b.calls++
	b.lastAuth = r.Header.Get("Authorization")
	return b.trace
}

func sampleHealth() *httputil.ProxyHealthResponse {
	return &httputil.ProxyHealthResponse{
		Status:               "degraded",
		TotalCredentials:     2,
		CredentialsAvailable: 1,
		CredentialsBanned:    1,
		Credentials: map[string]httputil.CredentialHealthStats{
			"openai-main": {Type: "openai", Weight: 2, CurrentRPM: 30, LimitRPM: 100},
			"anthropic-1": {Type: "anthropic", IsBanned: true, BanOrigin: "admin", BanReason: "maintenance"},
		},
		Models: map[string]httputil.ModelHealthStats{
			"openai-main:gpt-4o":        {Credential: "openai-main", Model: "gpt-4o", CurrentRPM: 30, LimitRPM: 100},
			"anthropic-1:claude-sonnet": {Credential: "anthropic-1", Model: "claude-sonnet", IsBanned: true, BanOrigin: "admin"},
		},
	}
}

func sampleTrace() *httputil.ProxyTraceResponse {
	return &httputil.ProxyTraceResponse{
		RouterID: "edge",
		Status:   "healthy",
		Credentials: map[string]httputil.CredentialHealthStats{
			"openai-main": {Type: "openai", CurrentRPM: 30, LimitRPM: 100, BaseURL: "https://api.openai.com/v1"},
			"core":        {Type: "proxy", IsProxyLike: true, BaseURL: "http://core:8080"},
			"backup":      {Type: "anthropic", IsFallback: true},
		},
		Models: map[string]httputil.ModelHealthStats{
			"openai-main:gpt-4o":   {Credential: "openai-main", Model: "gpt-4o"},
			"core:claude-sonnet":   {Credential: "core", Model: "claude-sonnet"},
			"backup:claude-sonnet": {Credential: "backup", Model: "claude-sonnet"},
		},
		Upstreams: map[string]*httputil.ProxyTraceResponse{
			"core": {
				RouterID: "core",
				Status:   "degraded",
				Credentials: map[string]httputil.CredentialHealthStats{
					"anthropic-1": {Type: "anthropic", CurrentRPM: 12},
					"anthropic-2": {Type: "anthropic", IsBanned: true, BannedErrorCounts: map[int]int{429: 3}},
				},
				Models: map[string]httputil.ModelHealthStats{
					"anthropic-1:claude-sonnet": {Credential: "anthropic-1", Model: "claude-sonnet"},
				},
			},
		},
	}
}

func newTestHandler() (*Handler, *fakeBackend) {
	backend := &fakeBackend{config: &config.Config{}, health: sampleHealth(), trace: sampleTrace()}
	h := New(backend, nil)
	h.now = func() time.Time { return time.Date(2026, 12, 31, 12, 0, 0, 0, time.UTC) }
	return h, backend
}

func get(h http.Handler, target string, headers ...string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodGet, target, nil)
	for i := 0; i+1 < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return w
}

func TestPagesServeFrameWithoutFetchingData(t *testing.T) {
	h, backend := newTestHandler()

	for _, path := range []string{"/ui/health", "/ui/trace", "/ui/config"} {
		t.Run(path, func(t *testing.T) {
			w := get(h, path)

			require.Equal(t, http.StatusOK, w.Code)
			assert.Equal(t, "text/html; charset=utf-8", w.Header().Get("Content-Type"))
			assert.Equal(t, "no-store", w.Header().Get("Cache-Control"))
			body := w.Body.String()
			assert.True(t, strings.HasPrefix(body, "<!DOCTYPE html>"))
			assert.Contains(t, body, `<a href="`+path+`" class="active" aria-current="page"`)
			assert.Contains(t, body, "v1.2.3 · 0123456")
		})
	}
	assert.Zero(t, backend.calls, "a page frame must appear without waiting for health or trace data")
}

func TestLivePageServesViewToHtmx(t *testing.T) {
	h, backend := newTestHandler()

	w := get(h, "/ui/health?q=gpt", "HX-Request", "true", "Authorization", "Bearer sk-test")

	require.Equal(t, http.StatusOK, w.Code)
	body := w.Body.String()
	assert.NotContains(t, body, "<html", "htmx gets the view only, not the page")
	assert.Contains(t, body, "gpt-4o")
	assert.NotContains(t, body, "claude-sonnet", "the model filter applies")
	assert.Contains(t, body, "openai-main")
	assert.Equal(t, "/ui/health?q=gpt", w.Header().Get("HX-Replace-Url"))
	assert.Equal(t, "HX-Request", w.Header().Get("Vary"))
	assert.Equal(t, 1, backend.calls)
	assert.Equal(t, "Bearer sk-test", backend.lastAuth, "the backend sees the caller's key and scopes the data by it")
}

func TestHistoryRestoreGetsWholePage(t *testing.T) {
	h, _ := newTestHandler()

	w := get(h, "/ui/health", "HX-Request", "true", "HX-History-Restore-Request", "true")

	assert.True(t, strings.HasPrefix(w.Body.String(), "<!DOCTYPE html>"))
}

func TestFrameKeepsFilterStateFromAddress(t *testing.T) {
	h, _ := newTestHandler()

	health := get(h, "/ui/health?q=claude&sort=traffic").Body.String()
	assert.Contains(t, health, `name="q" value="claude"`)
	assert.Regexp(t, `name="sort" value="traffic"\s+checked`, health)

	trace := get(h, "/ui/trace?focus=root/core&providers=openai,anthropic&mode=problems").Body.String()
	assert.Contains(t, trace, `name="focus" value="root/core"`)
	assert.Contains(t, trace, `name="providers" value="anthropic,openai"`)
	assert.Regexp(t, `value="problems"\s+selected`, trace)
}

func TestTraceViewRenders(t *testing.T) {
	h, _ := newTestHandler()

	w := get(h, "/ui/trace?focus=root/core", "HX-Request", "true")

	require.Equal(t, http.StatusOK, w.Code)
	body := w.Body.String()
	assert.Equal(t, "/ui/trace?focus=root%2Fcore", w.Header().Get("HX-Replace-Url"))
	assert.Contains(t, body, `name="focus" value="root/core"`)
	assert.Contains(t, body, "2 routers · 5 credentials · 4 model routes")
	assert.Contains(t, body, "anthropic-2", "the topology lists the upstream router's credentials")
	assert.Contains(t, body, "3×429")
}

func TestConfigPageMasksSecrets(t *testing.T) {
	h, backend := newTestHandler()
	backend.config = &config.Config{
		Server: config.ServerConfig{MasterKey: "sk-master-secret-value-1234567890"},
		Credentials: []config.CredentialConfig{{
			Name: "openai-main", Type: "openai",
			APIKey: "sk-credential-secret-0987654321", BaseURL: "https://internal.example/v1",
		}},
	}

	body := get(h, "/ui/config").Body.String()

	assert.Contains(t, body, "openai-main")
	assert.NotContains(t, body, "sk-master-secret-value-1234567890")
	assert.NotContains(t, body, "sk-credential-secret-0987654321")
	assert.NotContains(t, body, "internal.example")
}

func TestConfigPageWithoutConfig(t *testing.T) {
	h, backend := newTestHandler()
	backend.config = nil

	w := get(h, "/ui/config")

	require.Equal(t, http.StatusOK, w.Code)
	assert.Contains(t, w.Body.String(), "no configuration loaded")
}

func TestViewsRenderWithoutData(t *testing.T) {
	h, backend := newTestHandler()
	backend.health, backend.trace = nil, nil

	for _, path := range []string{"/ui/health", "/ui/trace"} {
		w := get(h, path, "HX-Request", "true")
		assert.Equal(t, http.StatusOK, w.Code, path)
		assert.NotEmpty(t, w.Body.String(), path)
	}
}

func TestHandles(t *testing.T) {
	h, _ := newTestHandler()

	for _, path := range []string{"/ui/health", "/ui/trace", "/ui/config", "/ui/assets/app.css"} {
		assert.True(t, h.Handles(path), path)
	}
	for _, path := range []string{"/", "/ui", "/ui/", "/health", "/trace", "/vtrace/extra", "/ui/trace/extra", "/vhealthz", "/ui/healthz", "/v1/models"} {
		assert.False(t, h.Handles(path), path)
	}
}

func TestOnlyGetIsAllowed(t *testing.T) {
	h, _ := newTestHandler()

	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/ui/health", nil))

	assert.Equal(t, http.StatusMethodNotAllowed, w.Code)
}

func TestAssets(t *testing.T) {
	h, _ := newTestHandler()

	for _, name := range []string{"app.css", "app.js", "htmx.min.js"} {
		t.Run(name, func(t *testing.T) {
			versioned := get(h, assetURL(name))
			require.Equal(t, http.StatusOK, versioned.Code)
			assert.NotEmpty(t, versioned.Body.Bytes())
			assert.Contains(t, versioned.Header().Get("Cache-Control"), "immutable")

			plain := get(h, assetsPrefix+name)
			assert.Equal(t, "no-cache", plain.Header().Get("Cache-Control"),
				"without the version in the address the browser must revalidate")

			cached := get(h, assetsPrefix+name, "If-None-Match", plain.Header().Get("ETag"))
			assert.Equal(t, http.StatusNotModified, cached.Code)
		})
	}

	assert.Equal(t, http.StatusNotFound, get(h, assetsPrefix+"missing.js").Code)
	assert.Contains(t, get(h, assetURL("app.css")).Header().Get("Content-Type"), "text/css")
}

func TestStylesheetJoinsEveryCSSFile(t *testing.T) {
	sheets, err := fs.Glob(embedded, "css/*.css")
	require.NoError(t, err)
	require.NotEmpty(t, sheets)

	css := string(assets["app.css"].body)
	for _, name := range sheets {
		body, err := embedded.ReadFile(name)
		require.NoError(t, err)
		assert.Contains(t, css, string(body), name)
	}
}

// The console must work with no outside network. The policy below is what
// makes a browser refuse anything that is not served by the router itself.
func TestContentSecurityPolicy(t *testing.T) {
	h, _ := newTestHandler()

	for _, path := range []string{"/ui/health", "/ui/trace", "/ui/config", assetURL("app.js")} {
		csp := get(h, path).Header().Get("Content-Security-Policy")
		assert.Contains(t, csp, "default-src 'self'", path)
		assert.NotContains(t, csp, "unsafe", path)
		assert.NotContains(t, csp, "http", path)
	}
}

var (
	// An address with a scheme or a protocol-relative one, in a place that
	// makes a browser load it.
	externalLoad = regexp.MustCompile(`(?i)(src|href|action|hx-get|hx-post)\s*=\s*["']?\s*(https?:)?//|url\(\s*["']?\s*(https?:)?//|@import`)
	// What the policy forbids: inline scripts, inline handlers, inline styles.
	inlineCode = regexp.MustCompile(`(?i)<script(\s[^>]*)?>\s*[^<\s]|<style[\s>]|\sstyle\s*=|\son[a-z]+\s*=|hx-on[:=]|javascript:`)
)

func TestSourcesAreSelfContained(t *testing.T) {
	err := fs.WalkDir(embedded, ".", func(path string, d fs.DirEntry, err error) error {
		require.NoError(t, err)
		if d.IsDir() || path == "static/htmx.min.js" {
			return nil
		}
		body, err := embedded.ReadFile(path)
		require.NoError(t, err)
		assert.Empty(t, externalLoad.FindString(string(body)), "%s loads something from another host", path)
		if strings.HasSuffix(path, ".html") {
			assert.Empty(t, inlineCode.FindString(string(body)),
				"%s has inline script or style, which the Content-Security-Policy blocks", path)
		}
		return nil
	})
	require.NoError(t, err)
}

func TestRenderedPagesAreSelfContained(t *testing.T) {
	h, _ := newTestHandler()

	targets := []struct {
		path    string
		headers []string
	}{
		{path: "/ui/health"}, {path: "/ui/trace"}, {path: "/ui/config"},
		{path: "/ui/health", headers: []string{"HX-Request", "true"}},
		{path: "/ui/trace", headers: []string{"HX-Request", "true"}},
	}
	for _, target := range targets {
		body := get(h, target.path, target.headers...).Body.String()
		assert.Empty(t, externalLoad.FindString(body), target.path)
		assert.Empty(t, inlineCode.FindString(body), target.path)
	}
}

func TestEveryPageHasATemplate(t *testing.T) {
	h, _ := newTestHandler()

	for _, p := range h.pages {
		set, ok := pageTemplates[p.name]
		require.True(t, ok, "templates/pages/%s.html is missing", p.name)
		if p.view != nil {
			assert.NotNil(t, set.Lookup(templateView), `%s is live but its template does not define "view"`, p.name)
		}
	}
}
