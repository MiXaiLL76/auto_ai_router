package proxy

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestExtractSessionIDFromHeaders(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		want    string
	}{
		{
			name:    "no session header",
			headers: map[string]string{"Content-Type": "application/json"},
			want:    "",
		},
		{
			name:    "bare Session-Id",
			headers: map[string]string{"Session-Id": "sess-abc"},
			want:    "sess-abc",
		},
		{
			name:    "bare Session_Id with underscore",
			headers: map[string]string{"Session_Id": "sess-underscore"},
			want:    "sess-underscore",
		},
		{
			name:    "prefixed X-Codex-Session-Id",
			headers: map[string]string{"X-Codex-Session-Id": "sess-codex"},
			want:    "sess-codex",
		},
		{
			name:    "plain X-Session-Id",
			headers: map[string]string{"X-Session-Id": "sess-plain"},
			want:    "sess-plain",
		},
		{
			name:    "X-Session-Affinity",
			headers: map[string]string{"X-Session-Affinity": "sess-affinity"},
			want:    "sess-affinity",
		},
		{
			name:    "Goose agent-session-id is not matched",
			headers: map[string]string{"Agent-Session-Id": "sess-goose"},
			want:    "",
		},
		{
			name:    "unrelated header does not match",
			headers: map[string]string{"X-Session-Token": "not-a-match", "X-Session": "not-a-match"},
			want:    "",
		},
		{
			name: "bare Session-Id preferred over prefixed variant",
			headers: map[string]string{
				"X-Codex-Session-Id": "sess-codex",
				"X-Session-Id":       "sess-plain",
				"Session-Id":         "sess-bare",
			},
			want: "sess-bare",
		},
		{
			name: "OpenCode headers: X-Opencode-Session-Id wins",
			headers: map[string]string{
				"x-session-id":          "sess-affinity",
				"x-session-affinity":    "sess-affinity",
				"x-opencode-session-id": "sess-opencode",
			},
			want: "sess-opencode",
		},
		{
			name:    "bare Session-Affinity is not matched",
			headers: map[string]string{"Session-Affinity": "sess-affinity"},
			want:    "",
		},
		{
			name: "bare Session-Id beats bare Session-Affinity",
			headers: map[string]string{
				"Session-Affinity": "sess-affinity",
				"Session-Id":       "sess-bare",
			},
			want: "sess-bare",
		},
		{
			name: "vendor X-*-Session-Id beats generic X-Session-Id and affinity",
			headers: map[string]string{
				"X-Session-Id":       "sess-generic",
				"X-Session-Affinity": "sess-affinity",
				"X-Zed-Session-Id":   "sess-zed",
			},
			want: "sess-zed",
		},
		{
			name: "X-Session-Affinity beats generic X-Session-Id",
			headers: map[string]string{
				"X-Session-Id":       "sess-generic",
				"X-Session-Affinity": "sess-affinity",
			},
			want: "sess-affinity",
		},
		{
			name:    "empty header value is skipped",
			headers: map[string]string{"Session-Id": ""},
			want:    "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := http.Header{}
			for k, v := range tt.headers {
				h.Set(k, v)
			}
			assert.Equal(t, tt.want, extractSessionIDFromHeaders(h))
		})
	}
}
