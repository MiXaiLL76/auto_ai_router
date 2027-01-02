// Package webui serves the router's built-in web console.
//
// Pages are rendered on the server with html/template and made live with
// htmx: a page arrives at once as a frame, then loads its data as an HTML
// fragment and keeps refreshing it. All markup, styles and scripts are
// embedded in the binary, so the console works with no outside network.
//
// See README.md in this directory for how to add a page.
package webui

import (
	"log/slog"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

// Backend is what the console needs from the router. Health and Trace
// receive the request so the backend can limit the data to what the caller's
// API key may see, exactly as the /health and /trace JSON endpoints do.
type Backend interface {
	Version() string
	Commit() string
	Config() *config.Config
	Health(r *http.Request) *httputil.ProxyHealthResponse
	Trace(r *http.Request) *httputil.ProxyTraceResponse
}

// refreshSeconds is how often a live page reloads its view.
const refreshSeconds = 30

// contentSecurityPolicy lets a page load scripts, styles and data from this
// router only. It is what guarantees the console never reaches the internet,
// and it rules out inline scripts and styles, so templates must not use them.
const contentSecurityPolicy = "default-src 'self'; img-src 'self' data:; object-src 'none'; " +
	"base-uri 'none'; form-action 'self'; frame-ancestors 'none'"

// liveView is the data of a live page's view. URLQuery is the query string
// that reproduces the view; the browser's address is kept in step with it so
// a reload or a shared link shows the same thing.
type liveView interface {
	URLQuery() url.Values
}

// page is one entry of the console.
type page struct {
	// Path is the address of the page and its label in the navigation.
	Path  string
	Title string
	Nav   string
	// name is the page's template file: templates/pages/<name>.html.
	name string
	// frame returns the data for the page frame. It must be cheap: the
	// frame is what makes the page appear at once.
	frame func(r *http.Request) any
	// view returns the data for the live part of the page. Nil for a page
	// that has no live part.
	view func(r *http.Request) liveView
}

// Handler serves the console.
type Handler struct {
	backend Backend
	logger  *slog.Logger
	pages   []page
	mux     *http.ServeMux
	now     func() time.Time
}

const legacyAssetsPrefix = "/webui/assets/"

var pageRedirects = map[string]string{
	"/vhealth": "/ui/health",
	"/vtrace":  "/ui/trace",
	"/vconfig": "/ui/config",
	"/ui":      "/ui/health",
	"/ui/":     "/ui/health",
}

// New builds the console handler.
func New(backend Backend, logger *slog.Logger) *Handler {
	h := &Handler{backend: backend, logger: logger, mux: http.NewServeMux(), now: time.Now}

	// To add a page: write templates/pages/<name>.html and add an entry here.
	h.pages = []page{
		{
			Path: "/ui/health", Title: "System health", Nav: "system health", name: "health",
			frame: func(r *http.Request) any { return parseHealthQuery(r.URL.Query()) },
			view: func(r *http.Request) liveView {
				return BuildHealthView(backend.Health(r), parseHealthQuery(r.URL.Query()), h.now())
			},
		},
		{
			Path: "/ui/trace", Title: "Router chain trace", Nav: "router trace", name: "trace",
			frame: func(r *http.Request) any { return parseTraceQuery(r.URL.Query()) },
			view: func(r *http.Request) liveView {
				return BuildTraceView(backend.Trace(r), parseTraceQuery(r.URL.Query()), h.now())
			},
		},
		{
			Path: "/ui/config", Title: "Server config", Nav: "server config", name: "config",
			frame: func(*http.Request) any { return backend.Config() },
		},
	}

	for _, p := range h.pages {
		h.mux.HandleFunc("GET "+p.Path, h.servePage(p))
	}
	for path, target := range pageRedirects {
		pattern := path
		if path == "/ui/" {
			pattern += "{$}"
		}
		h.mux.HandleFunc("GET "+pattern, func(w http.ResponseWriter, r *http.Request) {
			redirect(w, r, target)
		})
	}
	h.mux.HandleFunc("GET "+assetsPrefix+"{name}", serveAsset)
	h.mux.HandleFunc("GET "+legacyAssetsPrefix+"{name}", func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		if _, ok := assets[name]; !ok {
			http.NotFound(w, r)
			return
		}
		redirect(w, r, assetsPrefix+name)
	})
	return h
}

func redirect(w http.ResponseWriter, r *http.Request, path string) {
	// Only registered console paths and known asset names reach this helper.
	// Copy the request query independently of the redirect destination.
	target := url.URL{Path: path, RawQuery: r.URL.RawQuery, ForceQuery: r.URL.ForceQuery}
	w.Header().Set("Location", target.String())
	w.WriteHeader(http.StatusPermanentRedirect)
}

// Handles reports whether the console owns a path.
func (h *Handler) Handles(path string) bool {
	if strings.HasPrefix(path, assetsPrefix) || strings.HasPrefix(path, legacyAssetsPrefix) {
		return true
	}
	if _, ok := pageRedirects[path]; ok {
		return true
	}
	for _, p := range h.pages {
		if p.Path == path {
			return true
		}
	}
	return false
}

func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Security-Policy", contentSecurityPolicy)
	w.Header().Set("Referrer-Policy", "no-referrer")
	h.mux.ServeHTTP(w, r)
}

// frameData is what templates/layout.html receives.
type frameData struct {
	Title          string
	Path           string
	Nav            []navItem
	Version        string
	Commit         string
	RefreshSeconds int
	// Data is the page's own data, from page.frame.
	Data any
}

type navItem struct {
	Path   string
	Label  string
	Active bool
}

func (h *Handler) servePage(p page) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// The same address serves the frame to a browser and the view to
		// htmx, so the two must never share a cache entry.
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Vary", "HX-Request")

		if p.view != nil && wantsView(r) {
			view := p.view(r)
			address := p.Path
			if query := view.URLQuery().Encode(); query != "" {
				address += "?" + query
			}
			w.Header().Set("HX-Replace-Url", address)
			h.logRenderError(r, render(w, p.name, templateView, view))
			return
		}

		data := frameData{
			Title:          p.Title,
			Path:           p.Path,
			Version:        h.backend.Version(),
			Commit:         shortCommit(h.backend.Commit()),
			RefreshSeconds: refreshSeconds,
			Data:           p.frame(r),
		}
		for _, other := range h.pages {
			data.Nav = append(data.Nav, navItem{Path: other.Path, Label: other.Nav, Active: other.Path == p.Path})
		}
		h.logRenderError(r, render(w, p.name, templateLayout, data))
	}
}

// wantsView reports whether the request is htmx asking for a page's view
// rather than a browser asking for the whole page. A history restore is htmx
// too, but it replaces the whole document and so needs the whole page.
func wantsView(r *http.Request) bool {
	return r.Header.Get("HX-Request") == "true" && r.Header.Get("HX-History-Restore-Request") != "true"
}

func (h *Handler) logRenderError(r *http.Request, err error) {
	if err != nil && h.logger != nil {
		h.logger.ErrorContext(r.Context(), "Failed to render web console page", "path", r.URL.Path, "error", err)
	}
}

// shortCommit abbreviates a commit hash. A build without one reports
// "unknown", which is not worth showing.
func shortCommit(commit string) string {
	if commit == "unknown" {
		return ""
	}
	if len(commit) > 7 {
		return commit[:7]
	}
	return commit
}
