package proxy

import (
	"net/http"
	"testing"
)

// The model's routes may differ in their Messages reasoning profile: one route
// may reject disabled thinking while another serves the same alias. A provider
// refusal therefore stays retryable for that rule to be applied at selection
// time, not treated as a request-wide bad request marker.
func TestThinkingCannotBeDisabledStaysRetryable(t *testing.T) {
	body := []byte(`{"error":{"code":1210,"message":"This model always engages in thinking and cannot be disabled; please use low, high, or max"}}`)
	retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, body)
	if !retry {
		t.Fatal("a route's thinking refusal must stay retryable on another credential")
	}
}
