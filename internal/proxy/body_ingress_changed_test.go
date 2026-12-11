package proxy

import (
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestSanitizeBodyChangedMatchesSanitizeAndExtract(t *testing.T) {
	cases := map[string]struct {
		body       string
		isMessages bool
	}{
		"stream chat with include_usage": {body: `{"model":"m","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`},
		"stream chat without options":    {body: `{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`},
		"non-stream chat":                {body: `{"model":"m","messages":[{"role":"user","content":"hi"}]}`},
		"stream messages":                {body: `{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`, isMessages: true},
		"stream responses":               {body: `{"model":"m","stream":true,"input":"hi"}`},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			want, err := sanitizeAndExtractRequestBody([]byte(tc.body), "application/json", tc.isMessages)
			if err != nil {
				t.Fatal(err)
			}
			got, err := sanitizeBody(reqbody.FromBytes([]byte(tc.body), nil), "application/json", tc.isMessages)
			if err != nil {
				t.Fatal(err)
			}
			if got.Changed != want.Changed {
				t.Fatalf("Changed = %v, want %v", got.Changed, want.Changed)
			}
		})
	}
}
