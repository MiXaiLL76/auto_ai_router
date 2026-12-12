package proxy

import (
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/monitoring"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

func TestReadRequestBodyAndSelectModel_ShedsAtInFlightLimit(t *testing.T) {
	body := `{"model":"gpt-4o","messages":[{"role":"user","content":"hello"}]}`
	limiter := reqbody.NewLimiter(int64(len(body))-1, nil)
	prx := &Proxy{
		logger:        slog.New(slog.NewTextHandler(io.Discard, nil)),
		maxBodySizeMB: 1,
		bodyLimiter:   limiter,
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	logCtx := &RequestLogContext{Request: req}
	shedBefore := testutil.ToFloat64(monitoring.RequestsBodyShedTotal)

	got, _, _, _, ok := prx.readRequestBodyAndSelectModel(w, req, logCtx)

	require.False(t, ok)
	assert.Nil(t, got)
	assert.Equal(t, http.StatusServiceUnavailable, w.Code)
	assert.Equal(t, "1", w.Header().Get("Retry-After"))
	var payload struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &payload))
	assert.Equal(t, ErrorCodeOverloaded, payload.Error.Code)
	assert.Equal(t, shedBefore+1, testutil.ToFloat64(monitoring.RequestsBodyShedTotal))
	assert.Equal(t, "failure", logCtx.Status)
	assert.Equal(t, http.StatusServiceUnavailable, logCtx.HTTPStatus)
	assert.NotEmpty(t, logCtx.ErrorMsg)
	assert.Nil(t, logCtx.reqBody)
	assert.Zero(t, limiter.InFlight())
}
