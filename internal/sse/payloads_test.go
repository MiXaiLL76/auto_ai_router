package sse

import "testing"

func TestLineData(t *testing.T) {
	cases := map[string]struct {
		line    string
		payload string
		done    bool
	}{
		"data":             {"data: {\"a\":1}\n", `{"a":1}`, false},
		"data, no space":   {"data:{\"a\":1}\r\n", `{"a":1}`, false},
		"done":             {"data: [DONE]\n", "", true},
		"done, no space":   {"data:[DONE]", "", true},
		"empty data":       {"data:   \n", "", false},
		"comment":          {": keepalive\n", "", false},
		"event line":       {"event: message\n", "", false},
		"blank":            {"\n", "", false},
		"done inside data": {"data: {\"text\":\"[DONE]\"}\n", `{"text":"[DONE]"}`, false},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			payload, done := LineData([]byte(tc.line))
			if string(payload) != tc.payload || done != tc.done {
				t.Fatalf("LineData = %q, %v; want %q, %v", payload, done, tc.payload, tc.done)
			}
			// LinePayload and IsDone are the two halves of the same answer.
			p, ok := LinePayload([]byte(tc.line))
			if string(p) != tc.payload || ok != (tc.payload != "") {
				t.Fatalf("LinePayload = %q, %v", p, ok)
			}
			if IsDone([]byte(tc.line)) != tc.done {
				t.Fatalf("IsDone = %v", !tc.done)
			}
		})
	}
}
