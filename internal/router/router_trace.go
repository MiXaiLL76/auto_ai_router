package router

import (
	"net/http"
)

func (r *Router) handleTrace(w http.ResponseWriter, req *http.Request) {
	visibility := r.visibilityScopeOrPublic(req)
	w.Header().Set("X-Router-Version", r.proxy.GetVersion())
	w.Header().Set("X-Router-Commit", r.proxy.GetCommit())
	r.proxy.HandleTraceScoped(w, req, visibility)
}
