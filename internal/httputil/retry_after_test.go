package httputil

import (
	"net/http"
	"testing"
	"time"
)

func TestRetryAfterSeconds(t *testing.T) {
	t.Run("delta-seconds", func(t *testing.T) {
		for _, tc := range []struct {
			header string
			want   int
		}{
			{"120", 120},
			{" 120 ", 120},
			{"0", 0},
			{"-5", 0},
			{"", 0},
			{"not-a-number", 0},
		} {
			if got := RetryAfterSeconds(tc.header); got != tc.want {
				t.Errorf("RetryAfterSeconds(%q) = %d, want %d", tc.header, got, tc.want)
			}
		}
	})

	// RFC 9110 allows the HTTP-date form, and providers and CDNs use it. Before
	// this was parsed, a date read as 0 and the 429's kind fell back to the
	// body -- which for a gateway's HTML page says nothing.
	t.Run("HTTP-date", func(t *testing.T) {
		in := 90 * time.Minute
		header := time.Now().Add(in).UTC().Format(http.TimeFormat)
		got := RetryAfterSeconds(header)
		// The format truncates to whole seconds, so allow a second each way.
		if got < int(in/time.Second)-1 || got > int(in/time.Second) {
			t.Errorf("RetryAfterSeconds(%q) = %d, want about %d", header, got, int(in/time.Second))
		}
	})

	t.Run("HTTP-date in the past", func(t *testing.T) {
		header := time.Now().Add(-time.Hour).UTC().Format(http.TimeFormat)
		if got := RetryAfterSeconds(header); got != 0 {
			t.Errorf("a past date is no wait, got %d", got)
		}
	})

	t.Run("other date formats", func(t *testing.T) {
		// http.ParseTime accepts the three formats RFC 9110 requires a recipient
		// to handle; the RFC 850 one is the shape some older proxies send.
		future := time.Now().Add(time.Hour).UTC()
		for _, header := range []string{
			future.Format(http.TimeFormat),
			future.Format(time.RFC850),
			future.Format(time.ANSIC),
		} {
			if got := RetryAfterSeconds(header); got <= 0 {
				t.Errorf("RetryAfterSeconds(%q) = %d, want a positive wait", header, got)
			}
		}
	})
}
