package proxy

import (
	"net/http"
	"testing"
)

func TestThinkingCannotBeDisabledDoesNotRetry(t *testing.T) {
	body := []byte(`{"error":{"code":1210,"message":"This model always engages in thinking and cannot be disabled; please use low, high, or max"}}`)
	retry, _ := ShouldRetryWithFallback(http.StatusBadRequest, body)
	if retry {
		t.Fatal("request-level thinking error must not be retried")
	}
}
