package httputil

import (
	"net/http"
	"strconv"
	"strings"
	"time"
)

// RetryAfterSeconds parses an upstream Retry-After header into a number of
// seconds, in either of the two forms RFC 9110 allows: delta-seconds ("120") and
// an HTTP-date ("Wed, 21 Oct 2015 07:28:00 GMT").
//
// The date form matters now that the header decides a 429's kind: several
// providers and CDNs state "until this moment" rather than a countdown, and a
// parser that knew only digits read those as 0 -- the 429 then fell back to
// whatever the body said, which for an HTML gateway page is nothing.
//
// A date in the past is 0 (the wait is already over), and so is anything
// unparseable: the caller's fallback is its own cooldown rules, so an
// unreadable header must read as "no hint", never as a negative wait.
func RetryAfterSeconds(v string) int {
	value := strings.TrimSpace(v)
	if value == "" {
		return 0
	}
	if secs, err := strconv.Atoi(value); err == nil {
		if secs < 0 {
			return 0
		}
		return secs
	}
	deadline, err := http.ParseTime(value)
	if err != nil {
		return 0
	}
	wait := time.Until(deadline)
	if wait <= 0 {
		return 0
	}
	return int(wait / time.Second)
}
