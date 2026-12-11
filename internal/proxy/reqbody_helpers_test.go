package proxy

import "github.com/mixaill76/auto_ai_router/internal/reqbody"

// testBody wraps b as a request body view without a limiter.
func testBody(b []byte) *reqbody.Body {
	return reqbody.FromBytes(b, nil)
}
