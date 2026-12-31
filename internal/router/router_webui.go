package router

import (
	"net/http"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/httputil"
)

// webuiBackend gives the web console its data. Health and Trace go through
// the same visibility scope as the /health and /trace JSON endpoints, so a
// page never shows more than the caller's API key could fetch as JSON.
type webuiBackend struct {
	r *Router
}

func (b webuiBackend) Version() string { return b.r.proxy.GetVersion() }

func (b webuiBackend) Commit() string { return b.r.proxy.GetCommit() }

func (b webuiBackend) Config() *config.Config { return b.r.appConfig }

func (b webuiBackend) Health(req *http.Request) *httputil.ProxyHealthResponse {
	_, health := b.r.proxy.HealthCheckScoped(b.r.visibilityScopeOrPublic(req))
	return health
}

func (b webuiBackend) Trace(req *http.Request) *httputil.ProxyTraceResponse {
	return b.r.proxy.TraceForRequest(req, b.r.visibilityScopeOrPublic(req))
}
