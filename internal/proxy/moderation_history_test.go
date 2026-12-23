package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	"github.com/mixaill76/auto_ai_router/internal/responsestore"
	"github.com/stretchr/testify/require"
)

// A /v1/responses continuation with previous_response_id carries only its new
// fragment: the conversation it continues is loaded from the response store and
// prepended before the request is screened. Screening the fragment alone let a
// client continue a session whose stored history held a flagged phrase and have
// the request forwarded.
func TestModerationScreensPreviousResponseHistory(t *testing.T) {
	guard := newModerationTestGuard(t, func(_ context.Context, text string) (string, int) {
		if strings.Contains(text, moderationTestPhrase) {
			return moderationTestUnsafe, http.StatusOK
		}
		return moderationTestSafe, http.StatusOK
	})
	defer guard.Close()
	moderator, err := newModerationTestClient(t, config.ModerationConfig{
		Enabled: true, Mode: config.ModerationEnforce, Endpoint: guard.URL, ConfidenceThreshold: 90,
	})
	require.NoError(t, err)

	prx, calls := selectionTestProxy(t, moderator, true, nil)
	prx.responseStore = &fakeResponseStore{entry: &responsestore.StoredEntry{
		ResponseID:       "resp-prev",
		CredentialName:   "provider",
		AccumulatedInput: json.RawMessage(`[{"role":"user","content":"` + moderationTestPhrase + `"}]`),
		ResponseJSON:     &responses.Response{ID: "resp-prev", Model: "test-model"},
	}}

	reply := selectionTestRequest(prx, "/v1/responses",
		`{"model":"test-model","store":true,"input":"продолжи","previous_response_id":"resp-prev"}`)

	require.Equal(t, http.StatusBadRequest, reply.Code, reply.Body.String())
	require.Zero(t, calls.Load(), "the request must be refused before it reaches a provider")
	require.Contains(t, reply.Body.String(), "content moderation")
}

// The same continuation with a clean stored history goes through: the guard only
// refuses what the history actually contains.
func TestModerationAllowsCleanPreviousResponseHistory(t *testing.T) {
	guard := newModerationTestGuard(t, func(_ context.Context, text string) (string, int) {
		if strings.Contains(text, moderationTestMatch) {
			return moderationTestUnsafe, http.StatusOK
		}
		return moderationTestSafe, http.StatusOK
	})
	defer guard.Close()
	moderator, err := newModerationTestClient(t, config.ModerationConfig{
		Enabled: true, Mode: config.ModerationEnforce, Endpoint: guard.URL, ConfidenceThreshold: 90,
	})
	require.NoError(t, err)

	prx, calls := selectionTestProxy(t, moderator, true, nil)
	prx.responseStore = &fakeResponseStore{entry: &responsestore.StoredEntry{
		ResponseID:       "resp-prev",
		CredentialName:   "provider",
		AccumulatedInput: json.RawMessage(`[{"role":"user","content":"обычный запрос"}]`),
		ResponseJSON:     &responses.Response{ID: "resp-prev", Model: "test-model"},
	}}

	reply := selectionTestRequest(prx, "/v1/responses",
		`{"model":"test-model","store":true,"input":"продолжи","previous_response_id":"resp-prev"}`)

	require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
	require.EqualValues(t, 1, calls.Load())
}
