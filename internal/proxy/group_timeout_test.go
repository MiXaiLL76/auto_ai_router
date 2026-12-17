package proxy

import (
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGroupTimeoutResolutionPrecedence(t *testing.T) {
	logger := testhelpers.NewTestLogger()
	manager := models.New(logger, 50, []config.ModelRPMConfig{
		{
			Name:                  "deepseek-flash",
			Credential:            "ali",
			ResponseHeaderTimeout: 900 * time.Millisecond,
			FirstTokenTimeout:     700 * time.Millisecond,
			AttemptTimeoutBan:     45 * time.Second,
		},
	})
	prx := NewTestProxyBuilder().
		WithModelManager(manager).
		WithResponseHeaderTimeout(10 * time.Second).
		WithFirstTokenTimeout(9 * time.Second).
		Build()

	cred := &config.CredentialConfig{
		Name:                  "ali",
		Group:                 "lithos",
		GroupPolicy:           &config.GroupPolicy{FirstTokenTimeout: 2 * time.Second, ResponseHeaderTimeout: 3 * time.Second, AttemptTimeoutBan: 5 * time.Minute, BanScope: "model"},
		ResponseHeaderTimeout: 4 * time.Second,
		FirstTokenTimeout:     6 * time.Second,
		AttemptTimeoutBan:     2 * time.Minute,
	}

	// model -> group -> credential -> server
	assert.Equal(t, 900*time.Millisecond, prx.effectiveResponseHeaderTimeout(cred, "deepseek-flash"))
	assert.Equal(t, 3*time.Second, prx.effectiveResponseHeaderTimeout(cred, "other-model"))
	assert.Equal(t, 700*time.Millisecond, prx.effectiveFirstTokenTimeout(cred, "deepseek-flash"))
	assert.Equal(t, 2*time.Second, prx.effectiveFirstTokenTimeout(cred, "other-model"))
	assert.Equal(t, 45*time.Second, prx.effectiveAttemptTimeoutBan(cred, "deepseek-flash"))
	assert.Equal(t, 5*time.Minute, prx.effectiveAttemptTimeoutBan(cred, "other-model"))

	// Without a group the credential's own values still apply.
	ungrouped := *cred
	ungrouped.Group = ""
	ungrouped.GroupPolicy = nil
	assert.Equal(t, 4*time.Second, prx.effectiveResponseHeaderTimeout(&ungrouped, "other-model"))
	assert.Equal(t, 6*time.Second, prx.effectiveFirstTokenTimeout(&ungrouped, "other-model"))
	assert.Equal(t, 2*time.Minute, prx.effectiveAttemptTimeoutBan(&ungrouped, "other-model"))
}

func TestGroupTimeoutBanExpandsToAllMembersLocally(t *testing.T) {
	silent := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(500 * time.Millisecond)
	}))
	defer silent.Close()
	var healthyHits atomic.Int32
	healthy := sseServer(t, &healthyHits, streamOKChunks)
	defer healthy.Close()

	policy := &config.GroupPolicy{ResponseHeaderTimeout: 150 * time.Millisecond, AttemptTimeoutBan: 30 * time.Second, BanScope: "model"}
	creds := []config.CredentialConfig{
		{Name: "lithos-1", Type: config.ProviderTypeOpenAI, BaseURL: silent.URL, APIKey: "k1", RPM: 100, TPM: 10000, Group: "lithos", GroupPolicy: policy},
		{Name: "lithos-2", Type: config.ProviderTypeOpenAI, BaseURL: healthy.URL, APIKey: "k2", RPM: 100, TPM: 10000, Group: "lithos", GroupPolicy: policy},
		{Name: "other", Type: config.ProviderTypeOpenAI, BaseURL: healthy.URL, APIKey: "k3", RPM: 100, TPM: 10000},
	}
	prx := NewTestProxyBuilder().WithCredentials(creds...).WithRequestTimeout(5 * time.Second).WithMaxProviderRetries(3).Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, streamingChatRequest("gpt-4"))

	require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
	assert.True(t, prx.balancer.IsBanned("lithos-1", "gpt-4"), "the triggering member is banned")
	assert.True(t, prx.balancer.IsBanned("lithos-2", "gpt-4"), "the whole group is banned for the same model")
	assert.False(t, prx.balancer.IsBanned("other", "gpt-4"), "a credential outside the group is untouched")
	assert.Equal(t, int32(1), healthyHits.Load(), "the healthy group member was skipped after the shared ban")
}

func TestGroupTimeoutEventCarriesGroupMembers(t *testing.T) {
	silent := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(500 * time.Millisecond)
	}))
	defer silent.Close()
	healthy := sseServer(t, new(atomic.Int32), streamOKChunks)
	defer healthy.Close()

	policy := &config.GroupPolicy{ResponseHeaderTimeout: 150 * time.Millisecond, AttemptTimeoutBan: 30 * time.Second, BanScope: "all"}
	creds := []config.CredentialConfig{
		{Name: "lithos-1", Type: config.ProviderTypeOpenAI, BaseURL: silent.URL, APIKey: "k1", RPM: 100, TPM: 10000, Group: "lithos", GroupPolicy: policy},
		{Name: "lithos-2", Type: config.ProviderTypeOpenAI, BaseURL: healthy.URL, APIKey: "k2", RPM: 100, TPM: 10000, Group: "lithos", GroupPolicy: policy},
	}
	prx := NewTestProxyBuilder().WithCredentials(creds...).WithRequestTimeout(5 * time.Second).WithMaxProviderRetries(3).Build()
	events := &fakeAccountEvents{}
	prx.events = events

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, streamingChatRequest("gpt-4"))

	require.NotEmpty(t, events.reported)
	var timeoutEvent *reportedEvent
	for i := range events.reported {
		if events.reported[i].reason == attemptTimeoutReason {
			timeoutEvent = &events.reported[i]
			break
		}
	}
	require.NotNil(t, timeoutEvent, "the timeout outcome was reported")
	require.NotNil(t, timeoutEvent.group)
	assert.Equal(t, "lithos", timeoutEvent.group.Name)
	assert.True(t, timeoutEvent.group.BanAll)
	require.Len(t, timeoutEvent.group.Members, 2)
	assert.ElementsMatch(t, []string{"lithos-1", "lithos-2"}, []string{timeoutEvent.group.Members[0].Credential, timeoutEvent.group.Members[1].Credential})
	assert.Equal(t, "openai", timeoutEvent.group.Members[0].Provider)
}

func TestGroupTimeoutDoesNotBanGroupForNonTimeout(t *testing.T) {
	creds := []config.CredentialConfig{
		{Name: "lithos-1", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.example.com", APIKey: "k1", RPM: 100, TPM: 10000, Group: "lithos", GroupPolicy: &config.GroupPolicy{ResponseHeaderTimeout: time.Second}},
		{Name: "lithos-2", Type: config.ProviderTypeOpenAI, BaseURL: "https://api.example.com", APIKey: "k2", RPM: 100, TPM: 10000, Group: "lithos", GroupPolicy: &config.GroupPolicy{ResponseHeaderTimeout: time.Second}},
	}
	prx := NewTestProxyBuilder().WithCredentials(creds...).Build()
	prx.reportHealth(t.Context(), 0, &creds[0], "gpt-4", http.StatusTooManyRequests, 30, nil)

	// A non-timeout outcome has no group metadata; the group expansion is only for the timeout rule.
	events := &fakeAccountEvents{}
	prx.events = events
	prx.reportHealth(t.Context(), 0, &creds[0], "gpt-4", http.StatusTooManyRequests, 30, nil)
	require.Len(t, events.reported, 1)
	assert.Nil(t, events.reported[0].group)
}

func TestMultiGroupTimeoutBansEveryGroupMember(t *testing.T) {
	silent := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(500 * time.Millisecond)
	}))
	defer silent.Close()
	healthy := sseServer(t, new(atomic.Int32), streamOKChunks)
	defer healthy.Close()

	lithos := &config.GroupPolicy{ResponseHeaderTimeout: 150 * time.Millisecond, AttemptTimeoutBan: 30 * time.Second, BanScope: "model"}
	cheap := &config.GroupPolicy{ResponseHeaderTimeout: 150 * time.Millisecond, AttemptTimeoutBan: 45 * time.Second, BanScope: "model"}
	creds := []config.CredentialConfig{
		{Name: "member-a", Type: config.ProviderTypeOpenAI, BaseURL: silent.URL, APIKey: "k1", RPM: 100, TPM: 10000, Groups: []string{"lithos", "cheap"}, Group: "lithos", GroupPolicies: map[string]*config.GroupPolicy{"lithos": lithos, "cheap": cheap}},
		{Name: "member-lithos", Type: config.ProviderTypeOpenAI, BaseURL: healthy.URL, APIKey: "k2", RPM: 100, TPM: 10000, Group: "lithos", GroupPolicy: lithos},
		{Name: "member-cheap", Type: config.ProviderTypeOpenAI, BaseURL: healthy.URL, APIKey: "k3", RPM: 100, TPM: 10000, Group: "cheap", GroupPolicy: cheap},
		{Name: "other", Type: config.ProviderTypeOpenAI, BaseURL: healthy.URL, APIKey: "k4", RPM: 100, TPM: 10000},
	}
	prx := NewTestProxyBuilder().WithCredentials(creds...).WithRequestTimeout(5 * time.Second).WithMaxProviderRetries(3).Build()

	w := httptest.NewRecorder()
	prx.ProxyRequest(w, streamingChatRequest("gpt-4"))

	require.Equal(t, http.StatusOK, w.Code, "body: %s", w.Body.String())
	for _, name := range []string{"member-a", "member-lithos", "member-cheap"} {
		assert.True(t, prx.balancer.IsBanned(name, "gpt-4"), "%s must be banned through its group", name)
	}
	assert.False(t, prx.balancer.IsBanned("other", "gpt-4"), "a credential outside both groups is untouched")
}
