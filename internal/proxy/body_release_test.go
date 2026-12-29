package proxy

import (
	"bytes"
	"io"
	"net/http"
	"runtime"
	"strings"
	"testing"
	"weak"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const releaseTestModel = "gpt-5.2-chat"

func releaseTestProxy(release bool) *Proxy {
	prx := NewTestProxyBuilder().WithTiktokenEnabled(true).Build()
	prx.releaseRequestBody = release
	return prx
}

func releaseTestBody() []byte {
	text := strings.Repeat("a request prompt that is large enough to be sampled ", 20000)
	return []byte(`{"model":"` + releaseTestModel + `","messages":[{"role":"user","content":"` + text + `"}]}`)
}

func releaseTestRequest(t *testing.T, body []byte) *http.Request {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, "http://upstream/v1/chat/completions", bytes.NewReader(body))
	require.NoError(t, err)
	return req
}

func readAll(t *testing.T, r io.Reader) []byte {
	t.Helper()
	data, err := io.ReadAll(r)
	require.NoError(t, err)
	return data
}

func TestReleaseBodyAfterSend(t *testing.T) {
	body := releaseTestBody()
	want := bytes.Clone(body)
	kept := weak.Make(&body[0])
	req := releaseTestRequest(t, body)
	sent := releaseTestProxy(true).releaseBodyAfterSend(req, body)
	body = nil

	assert.EqualValues(t, len(want), req.ContentLength)
	assert.True(t, bytes.Equal(want, readAll(t, req.Body)))
	again, err := req.GetBody()
	require.NoError(t, err)
	assert.True(t, bytes.Equal(want, readAll(t, again)), "a resend before the answer gets the whole body")

	sent()
	_, err = req.GetBody()
	require.ErrorIs(t, err, errRequestBodyReleased)
	runtime.GC()
	runtime.GC()
	assert.Nil(t, kept.Value())
	runtime.KeepAlive(req)
}

func TestReleaseBodyAfterSendLeavesRequestAlone(t *testing.T) {
	for _, tt := range []struct {
		name    string
		release bool
		body    []byte
	}{
		{"option off", false, releaseTestBody()},
		{"small body", true, []byte(`{"a":1}`)},
		{"no body", true, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			req := releaseTestRequest(t, tt.body)
			before := req.Body
			releaseTestProxy(tt.release).releaseBodyAfterSend(req, tt.body)()

			assert.Equal(t, before, req.Body)
			again, err := req.GetBody()
			require.NoError(t, err)
			assert.True(t, bytes.Equal(tt.body, readAll(t, again)))
		})
	}
}

func TestTakeFallbackBody(t *testing.T) {
	for status, released := range map[int]bool{http.StatusOK: false, http.StatusServiceUnavailable: true} {
		body := releaseTestBody()
		own, proxyBody := body, body
		prepared := &orchestratedRequest{body: body, proxyBody: body}
		taken := releaseTestProxy(true).takeFallbackBody(prepared, &own, &proxyBody, status)
		assert.Len(t, taken, len(body))
		assert.Equal(t, released, own == nil && proxyBody == nil && prepared.body == nil && prepared.proxyBody == nil, status)
	}
}
