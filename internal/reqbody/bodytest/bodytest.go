// Package bodytest helps tests that compare request bodies as bytes.
package bodytest

import "github.com/mixaill76/auto_ai_router/internal/reqbody"

// Bytes2 passes the results of a call on with the body as bytes.
func Bytes2[T any](body *reqbody.Body, second T) ([]byte, T) {
	return body.Bytes(), second
}

// Bytes3 is Bytes2 for a call with three results.
func Bytes3[T, U any](body *reqbody.Body, second T, third U) ([]byte, T, U) {
	return body.Bytes(), second, third
}

// OnBytes makes a rule on a body one on bytes.
func OnBytes(rule func(*reqbody.Body) *reqbody.Body) func([]byte) []byte {
	return func(body []byte) []byte { return rule(reqbody.Parse(body)).Bytes() }
}
