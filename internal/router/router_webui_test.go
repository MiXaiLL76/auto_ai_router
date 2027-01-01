package router

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
)

func newWebUITestRouter() *Router {
	return New(createTestProxy(), nil, testhelpers.NewTestMonitoringConfig("/health", false, ""), testhelpers.NewTestLogger(), nil)
}

// The console's pages are served as a frame straight away; their data comes
// in a second request from htmx.
func TestServeHTTP_WebConsolePages(t *testing.T) {
	r := newWebUITestRouter()

	for _, path := range []string{"/vhealth", "/vtrace", "/vconfig"} {
		t.Run(path, func(t *testing.T) {
			w := httptest.NewRecorder()
			r.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))

			require.Equal(t, http.StatusOK, w.Code)
			assert.Equal(t, "text/html; charset=utf-8", w.Header().Get("Content-Type"))
			assert.True(t, strings.HasPrefix(w.Body.String(), "<!DOCTYPE html>"))
			assert.Contains(t, w.Header().Get("Content-Security-Policy"), "default-src 'self'")
			assert.Contains(t, w.Header().Get("Content-Security-Policy"), "frame-ancestors 'none'")
		})
	}
}

// The view of a live page is built from the same scoped data as the JSON
// endpoints: here the router's own health and trace.
func TestServeHTTP_WebConsoleViews(t *testing.T) {
	r := newWebUITestRouter()

	for path, want := range map[string]string{"/vhealth": "credentials", "/vtrace": "chain topology"} {
		t.Run(path, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, path, nil)
			req.Header.Set("HX-Request", "true")
			w := httptest.NewRecorder()
			r.ServeHTTP(w, req)

			require.Equal(t, http.StatusOK, w.Code)
			body := w.Body.String()
			assert.NotContains(t, body, "<html")
			assert.Contains(t, body, want)
			assert.Equal(t, path, w.Header().Get("HX-Replace-Url"))
		})
	}
}

func TestServeHTTP_WebConsoleAssets(t *testing.T) {
	r := newWebUITestRouter()

	for path, contentType := range map[string]string{
		"/webui/assets/app.css":     "text/css",
		"/webui/assets/app.js":      "text/javascript",
		"/webui/assets/htmx.min.js": "text/javascript",
	} {
		w := httptest.NewRecorder()
		r.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))

		assert.Equal(t, http.StatusOK, w.Code, path)
		assert.Contains(t, w.Header().Get("Content-Type"), contentType, path)
		assert.NotEmpty(t, w.Body.Bytes(), path)
	}

	w := httptest.NewRecorder()
	r.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/webui/assets/missing.css", nil))
	assert.Equal(t, http.StatusNotFound, w.Code)
}

// With the console turned off its paths are unknown ones, and the JSON
// endpoints behind it keep working.
func TestServeHTTP_WebConsoleDisabled(t *testing.T) {
	monitoringConfig := testhelpers.NewTestMonitoringConfig("/health", false, "")
	monitoringConfig.WebUIEnabled = false
	r := New(createTestProxy(), nil, monitoringConfig, testhelpers.NewTestLogger(), nil)

	for path, want := range map[string]int{
		"/vhealth":              http.StatusNotFound,
		"/vtrace":               http.StatusNotFound,
		"/vconfig":              http.StatusNotFound,
		"/webui/assets/app.css": http.StatusNotFound,
		"/health":               http.StatusOK,
		"/trace":                http.StatusOK,
	} {
		w := httptest.NewRecorder()
		r.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
		assert.Equal(t, want, w.Code, path)
	}
}
