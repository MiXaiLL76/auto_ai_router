package upstreamerror

import "strings"

// providerErrorPayloads yields the original body for ordinary errors and the
// data from each SSE event for framed errors. The last event may be partial
// because the retry policy only scans the first part of an error response.
func providerErrorPayloads(body string) func(func(string) bool) {
	return func(yield func(string) bool) {
		rest := strings.TrimLeft(body, " \t\r\n")
		if !strings.HasPrefix(rest, "data:") && !strings.HasPrefix(rest, "event:") &&
			!strings.HasPrefix(rest, ":") && !strings.HasPrefix(rest, "id:") && !strings.HasPrefix(rest, "retry:") {
			yield(body)
			return
		}

		var first string
		var joined strings.Builder
		var hasData, framed bool
		for len(rest) > 0 || hasData {
			line := rest
			if end := strings.IndexAny(rest, "\r\n"); end >= 0 {
				line = rest[:end]
				crlf := rest[end] == '\r' && strings.HasPrefix(rest[end+1:], "\n")
				rest = rest[end+1:]
				if crlf {
					rest = rest[1:]
				}
			} else {
				rest = ""
			}

			if line == "" && hasData {
				payload := first
				if joined.Len() > 0 {
					payload = joined.String()
				}
				if !yield(payload) {
					return
				}
				joined.Reset()
				hasData = false
			}
			if data, ok := strings.CutPrefix(line, "data:"); ok {
				data = strings.TrimPrefix(data, " ")
				if hasData {
					if joined.Len() == 0 {
						joined.WriteString(first)
					}
					joined.WriteByte('\n')
					joined.WriteString(data)
				} else {
					first = data
				}
				hasData, framed = true, true
			}
		}
		if !framed {
			yield(body)
		}
	}
}
