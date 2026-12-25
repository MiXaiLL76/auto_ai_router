package router

import (
	"net/http"
	"strings"

	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/proxy"
)

// isAPIPath reports whether the cap counts the request: metrics and internal endpoints are outside /v1/.
func isAPIPath(path string) bool {
	return strings.HasPrefix(path, "/v1/")
}

// writeShed answers a request over the cap without reading its body.
func writeShed(w http.ResponseWriter) {
	monitoring.RequestsShedTotal.Inc()
	w.Header().Set("Retry-After", "1")
	proxy.WriteErrorOverloaded(w, "Too many requests in flight, retry later")
}
