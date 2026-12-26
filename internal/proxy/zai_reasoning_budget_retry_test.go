package proxy

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb/budget"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	routermodels "github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/ratelimit"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A retry can land on a route whose estimate is higher than the one reserved
// for the first attempt: Z.AI counts the history reasoning the initial reserve
// was made without. The extra amount is reserved before the request goes to the
// more expensive route, and a budget that cannot cover it refuses with 402
// instead of sending the request.
//
// Skipped without a disposable Redis (VALKEY_ADDR), like the other reservation
// integration tests in this package.
func TestZAIHistoryBudgetOnRetry(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()
	for _, path := range []string{"/v1/chat/completions", "/v1/messages"} {
		t.Run(path, func(t *testing.T) {
			for _, tc := range []struct {
				name  string
				retry bool
				limit float64
				want  int
			}{
				{"direct", false, 100, 402}, {"fallback", true, 100, 402}, {"sufficient", true, 10000, 200},
			} {
				t.Run(tc.name, func(t *testing.T) {
					var primaryHits, zaiHits atomic.Int32
					reasoning := strings.Repeat("previous history ", 500)
					server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						w.Header().Set("Content-Type", "application/json")
						var req struct{ Messages []map[string]any }
						if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
							w.WriteHeader(400)
							return
						}
						if strings.HasPrefix(r.URL.Path, "/first/") {
							primaryHits.Add(1)
							assert.NotContains(t, req.Messages[1], "reasoning_content")
							w.WriteHeader(503)
							_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
							return
						}
						zaiHits.Add(1)
						assert.Equal(t, reasoning, req.Messages[1]["reasoning_content"])
						assert.Contains(t, req.Messages[1], "thinking_blocks")
						_, _ = w.Write([]byte(`{"id":"chat_1","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
					}))
					defer server.Close()
					target, err := url.Parse(server.URL)
					require.NoError(t, err)
					a := directDenylistCredential("first", "https://example.test/first/v1")
					b := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
					a.Priority, b.Priority = 1, 2
					creds := []config.CredentialConfig{b}
					if tc.retry {
						creds = []config.CredentialConfig{a, b}
					}
					info := &dbmodels.TokenInfo{Token: "hash-" + tc.name, UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &tc.limit}
					db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
					var rows []config.ModelRPMConfig
					for _, c := range creds {
						rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
					}
					mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
					mm.LoadModelsFromConfig(creds)
					mm.SetCredentials(creds)
					p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).Build()
					p.LiteLLMDB = db
					p.maxProviderRetries = 1
					p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
					p.tiktokenEnabled = true
					p.budgetReservationEnabled = true
					p.budgetReserver = budget.New(client, "review515:"+t.TempDir(), time.Minute)
					setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
					payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
					if path == "/v1/messages" {
						payload = `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"thinking","thinking":"` + reasoning + `","signature":""},{"type":"text","text":"ok"}]},{"role":"user","content":"next"}],"max_tokens":10}`
					}
					req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(payload))
					req.Header.Set("Authorization", "Bearer token")
					req.Header.Set("Content-Type", "application/json")
					w := httptest.NewRecorder()
					p.ProxyRequest(w, req)
					t.Logf("first=%d zai=%d status=%d body=%s", primaryHits.Load(), zaiHits.Load(), w.Code, w.Body.String())
					assert.Equal(t, tc.want, w.Code)
					if tc.want == 200 {
						assert.EqualValues(t, 1, primaryHits.Load())
						assert.EqualValues(t, 1, zaiHits.Load())
					}
					if tc.want == 402 {
						assert.Zero(t, zaiHits.Load())
					}
				})
			}
		})
	}
}

// A Qodo-flagged Confirmed finding (#515, this audit's top priority): a
// retry-time budget decline on one candidate used to end the whole request
// with 402, even when a third, cheaper candidate remained in the retry pool
// and had never been tried. budgetCoversRetry (internal/proxy/
// budget_enforcement.go) now lets the pool fall through to that candidate
// instead, controlled by StrictBudgetRetryDecline (default false: fall
// through; true: restore the exact pre-fix immediate-decline behavior for an
// instant rollback). This locks in the audit's own acceptance test: three
// credentials, the first gives cause for a retry, the second cannot cover
// the retry's higher estimate, the third can - the request must succeed, not
// 402.
//
// Skipped without a disposable Redis (VALKEY_ADDR), like its sibling above.
func TestRetryBudgetDeclineFallsThroughToCheaperCandidate(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()

	for _, tc := range []struct {
		name             string
		strictDecline    bool
		want             int
		wantThirdServed  bool
		wantZAIAttempted bool
	}{
		{"default falls through to the third candidate", false, 200, true, false},
		{"StrictBudgetRetryDecline restores the legacy immediate 402", true, 402, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var firstHits, zaiHits, thirdHits atomic.Int32
			reasoning := strings.Repeat("previous history ", 500)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				var req struct{ Messages []map[string]any }
				if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
					w.WriteHeader(400)
					return
				}
				switch {
				case strings.HasPrefix(r.URL.Path, "/first/"):
					firstHits.Add(1)
					w.WriteHeader(503)
					_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
				case strings.HasPrefix(r.URL.Path, "/third/"):
					thirdHits.Add(1)
					_, _ = w.Write([]byte(`{"id":"chat_3","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
				default:
					// Z.AI's own endpoint: the retry-time estimate counts the
					// preserved history reasoning, which is exactly why this
					// candidate's top-up must be refused on a tight budget -
					// its own request must never actually be sent.
					zaiHits.Add(1)
					_, _ = w.Write([]byte(`{"id":"chat_2","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
				}
			}))
			defer server.Close()
			target, err := url.Parse(server.URL)
			require.NoError(t, err)

			first := directDenylistCredential("first", "https://example.test/first/v1")
			zai := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
			third := directDenylistCredential("third", "https://example.test/third/v1")
			first.Priority, zai.Priority, third.Priority = 1, 2, 3
			creds := []config.CredentialConfig{first, zai, third}

			// Tight enough to cover the first attempt and a normal (non-Z.AI)
			// retry's small top-up, but not Z.AI's history-reasoning-inflated one.
			limit := 50.0
			info := &dbmodels.TokenInfo{Token: "hash-" + tc.name, UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &limit}
			db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
			var rows []config.ModelRPMConfig
			for _, c := range creds {
				rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
			}
			mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
			mm.LoadModelsFromConfig(creds)
			mm.SetCredentials(creds)
			p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).
				WithStrictBudgetRetryDecline(tc.strictDecline).Build()
			p.LiteLLMDB = db
			p.maxProviderRetries = 2
			p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
			p.tiktokenEnabled = true
			p.budgetReservationEnabled = true
			p.budgetReserver = budget.New(client, "review515-fallthrough:"+t.TempDir(), time.Minute)
			setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
			payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
			req.Header.Set("Authorization", "Bearer token")
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			p.ProxyRequest(w, req)
			t.Logf("first=%d zai=%d third=%d status=%d body=%s",
				firstHits.Load(), zaiHits.Load(), thirdHits.Load(), w.Code, w.Body.String())
			assert.Equal(t, tc.want, w.Code)
			assert.EqualValues(t, 1, firstHits.Load(), "the first candidate is always tried")
			if tc.wantZAIAttempted {
				assert.EqualValues(t, 1, zaiHits.Load())
			} else {
				assert.Zero(t, zaiHits.Load(), "Z.AI's own request must never be sent once its top-up is refused")
			}
			if tc.wantThirdServed {
				assert.EqualValues(t, 1, thirdHits.Load(), "the third, cheaper candidate must have served the request")
			} else {
				assert.Zero(t, thirdHits.Load())
			}
		})
	}
}

// The audit's second acceptance scenario: when every remaining candidate in
// the pool is budget-insufficient (not just the first one tried), the request
// still declines with 402 - falling through to try the rest of the pool must
// not turn a genuinely unaffordable request into an unbounded retry loop or
// a different status code.
//
// Skipped without a disposable Redis (VALKEY_ADDR), like its siblings above.
func TestRetryBudgetDeclineOnExhaustedPoolStill402s(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()

	var firstHits, zaiHits, zai2Hits atomic.Int32
	reasoning := strings.Repeat("previous history ", 500)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		var req struct{ Messages []map[string]any }
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
			w.WriteHeader(400)
			return
		}
		switch {
		case strings.HasPrefix(r.URL.Path, "/first/"):
			firstHits.Add(1)
			w.WriteHeader(503)
			_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
		case strings.HasPrefix(r.URL.Path, "/api/paas/v4b/"):
			// A second Z.AI-hosted credential (IsZAIOpenAIEndpoint matches by
			// host alone): also budget-insufficient on retry, so the pool is
			// genuinely exhausted, not just this one candidate.
			zai2Hits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_3","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		default:
			zaiHits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_2","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		}
	}))
	defer server.Close()
	target, err := url.Parse(server.URL)
	require.NoError(t, err)

	first := directDenylistCredential("first", "https://example.test/first/v1")
	zai := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
	zai2 := directDenylistCredential("zai2", "https://api.z.ai/api/paas/v4b/")
	first.Priority, zai.Priority, zai2.Priority = 1, 2, 3
	creds := []config.CredentialConfig{first, zai, zai2}

	limit := 50.0
	info := &dbmodels.TokenInfo{Token: "hash-exhausted", UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &limit}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
	var rows []config.ModelRPMConfig
	for _, c := range creds {
		rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
	}
	mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
	mm.LoadModelsFromConfig(creds)
	mm.SetCredentials(creds)
	p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).Build()
	p.LiteLLMDB = db
	p.maxProviderRetries = 2
	p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
	p.tiktokenEnabled = true
	p.budgetReservationEnabled = true
	p.budgetReserver = budget.New(client, "review515-exhausted:"+t.TempDir(), time.Minute)
	setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
	payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
	req.Header.Set("Authorization", "Bearer token")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	p.ProxyRequest(w, req)
	t.Logf("first=%d zai=%d zai2=%d status=%d body=%s",
		firstHits.Load(), zaiHits.Load(), zai2Hits.Load(), w.Code, w.Body.String())
	assert.Equal(t, 402, w.Code)
	assert.Zero(t, zaiHits.Load(), "neither Z.AI candidate's own request must ever be sent")
	assert.Zero(t, zai2Hits.Load())
}

// A Qodo-flagged Confirmed finding (PR #553 review): skipping a
// budget-rejected candidate used to `continue` the OUTER attempt loop,
// consuming one of the limited maxProviderRetries slots per skip. A run of
// SEVERAL budget-rejected candidates could then exhaust every attempt before
// the cascade ever reached an affordable one still deeper in the pool, even
// though the pool itself was not exhausted - turning an affordable request
// into a spurious 402. This is the audit's own acceptance test for that
// specific regression: two budget-insufficient candidates (not just one, as
// in TestRetryBudgetDeclineFallsThroughToCheaperCandidate above) followed by
// an affordable third, with maxProviderRetries tight enough (2) that the old
// per-skip attempt consumption would have exhausted the cascade on the second
// decline - before it ever got to try the affordable candidate.
func TestRetryBudgetDeclineFallsThroughPastTwoRejectedCandidates(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()

	var firstHits, zaiHits, zai2Hits, fourthHits atomic.Int32
	reasoning := strings.Repeat("previous history ", 500)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		var req struct{ Messages []map[string]any }
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
			w.WriteHeader(400)
			return
		}
		switch {
		case strings.HasPrefix(r.URL.Path, "/first/"):
			firstHits.Add(1)
			w.WriteHeader(503)
			_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
		case strings.HasPrefix(r.URL.Path, "/api/paas/v4b/"):
			// A second Z.AI-hosted credential: also budget-insufficient on
			// retry (history-reasoning inflation), so the fix must skip past
			// BOTH Z.AI candidates, not just one.
			zai2Hits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_3","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		case strings.HasPrefix(r.URL.Path, "/api/paas/v4/"):
			zaiHits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_2","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		default:
			// The fourth, affordable candidate: no history-reasoning
			// inflation penalty, so its retry-time top-up fits the budget.
			fourthHits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_4","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		}
	}))
	defer server.Close()
	target, err := url.Parse(server.URL)
	require.NoError(t, err)

	first := directDenylistCredential("first", "https://example.test/first/v1")
	zai := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
	zai2 := directDenylistCredential("zai2", "https://api.z.ai/api/paas/v4b/")
	fourth := directDenylistCredential("fourth", "https://example.test/fourth/v1")
	first.Priority, zai.Priority, zai2.Priority, fourth.Priority = 1, 2, 3, 4
	creds := []config.CredentialConfig{first, zai, zai2, fourth}

	// Tight enough to cover the first attempt and the fourth candidate's
	// small top-up, but not either Z.AI candidate's history-reasoning-inflated one.
	limit := 50.0
	info := &dbmodels.TokenInfo{Token: "hash-two-rejected", UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &limit}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
	var rows []config.ModelRPMConfig
	for _, c := range creds {
		rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
	}
	mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
	mm.LoadModelsFromConfig(creds)
	mm.SetCredentials(creds)
	p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).Build()
	p.LiteLLMDB = db
	// Exactly two attempt slots (plus the initial try): under the pre-fix
	// behavior, skipping zai then zai2 would each consume one, exhausting the
	// cascade before the fourth candidate was ever reached.
	p.maxProviderRetries = 2
	p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
	p.tiktokenEnabled = true
	p.budgetReservationEnabled = true
	p.budgetReserver = budget.New(client, "review553-two-rejected:"+t.TempDir(), time.Minute)
	setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
	payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
	req.Header.Set("Authorization", "Bearer token")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	p.ProxyRequest(w, req)
	t.Logf("first=%d zai=%d zai2=%d fourth=%d status=%d body=%s",
		firstHits.Load(), zaiHits.Load(), zai2Hits.Load(), fourthHits.Load(), w.Code, w.Body.String())
	assert.Equal(t, 200, w.Code, "the fourth, affordable candidate must still be reached despite two prior budget-rejected candidates")
	assert.EqualValues(t, 1, firstHits.Load())
	assert.Zero(t, zaiHits.Load(), "Z.AI's own request must never be sent once its top-up is refused")
	assert.Zero(t, zai2Hits.Load(), "the second Z.AI candidate's own request must never be sent either")
	assert.EqualValues(t, 1, fourthHits.Load(), "the fourth, affordable candidate must have served the request")
}

// A Qodo-flagged Medium finding (PR #553 review): a prior budget decline
// must not mask a genuine rate-limit exhaustion of the remaining pool with
// the wrong status. A candidate that is budget-insufficient on retry,
// followed by every other remaining candidate being RPM-saturated (not
// unaffordable), must answer 429 with Retry-After - not 402, which would
// blame the budget for an outage that is really a rate limit the model
// recovers from on its own once the window rolls over.
func TestRetryBudgetDeclineDoesNotMaskRateLimitExhaustion(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()

	var firstHits, zaiHits, limitedHits atomic.Int32
	reasoning := strings.Repeat("previous history ", 500)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/first/") {
			firstHits.Add(1)
			// A transport-level failure (no HTTP response at all), like
			// retry_rate_limited_test.go's hijackAndClose: with a real
			// response to fall back on, the cascade deliberately prefers
			// relaying it over synthesizing a 429 (see nextCrossTypeRetryCredential's
			// own doc comment on that). Only with nothing to relay does
			// whether the exhaustion was budget or rate-limit actually decide
			// the status code - which is what this test is about.
			hijackAndClose(w)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		var req struct{ Messages []map[string]any }
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
			w.WriteHeader(400)
			return
		}
		switch {
		case strings.HasPrefix(r.URL.Path, "/limited/"):
			limitedHits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_3","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		default:
			zaiHits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_2","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		}
	}))
	defer server.Close()
	target, err := url.Parse(server.URL)
	require.NoError(t, err)

	first := directDenylistCredential("first", "https://example.test/first/v1")
	zai := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
	limited := directDenylistCredential("limited", "https://example.test/limited/v1")
	limited.RPM = 1
	first.Priority, zai.Priority, limited.Priority = 1, 2, 3
	creds := []config.CredentialConfig{first, zai, limited}

	limit := 50.0
	info := &dbmodels.TokenInfo{Token: "hash-rate-limit-mask", UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &limit}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
	var rows []config.ModelRPMConfig
	for _, c := range creds {
		rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
	}
	mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
	mm.LoadModelsFromConfig(creds)
	mm.SetCredentials(creds)
	p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).Build()
	p.LiteLLMDB = db
	p.maxProviderRetries = 2
	p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
	p.tiktokenEnabled = true
	p.budgetReservationEnabled = true
	p.budgetReserver = budget.New(client, "review553-ratelimit-mask:"+t.TempDir(), time.Minute)
	setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})

	// Exhaust "limited"'s only RPM slot before the request, so by the time the
	// cascade reaches it on retry, the balancer reports it (and so the whole
	// remaining pool) as rate limited, not merely untried.
	require.True(t, p.rateLimiter.TryAllowAll("limited", "glm-5.4"))

	payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
	req.Header.Set("Authorization", "Bearer token")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	p.ProxyRequest(w, req)
	t.Logf("first=%d zai=%d limited=%d status=%d body=%s",
		firstHits.Load(), zaiHits.Load(), limitedHits.Load(), w.Code, w.Body.String())
	assert.Equal(t, http.StatusTooManyRequests, w.Code,
		"a rate-limited remaining pool must answer 429, not 402, even after a prior budget decline: body: %s", w.Body.String())
	assert.NotEmpty(t, w.Header().Get("Retry-After"))
	assert.Zero(t, zaiHits.Load(), "Z.AI's own request must never be sent once its top-up is refused")
	assert.Zero(t, limitedHits.Load(), "the rate-limited candidate's own request must never be sent")
}

// A colleague's review of PR #553 found a bug the earlier fixes introduced:
// the inner budget-skip loop marked a never-dispatched, budget-rejected
// candidate as attemptedCreds, not just triedCreds. attemptedCreds is the
// balancer's own history of credentials a request was actually SENT to --
// hasTriedPriorityCredential (internal/balancer/roundrobin.go) reads it to
// decide whether this retry chain has already cascaded through a real
// priority tier, and narrows straight to the unprioritized pool once it has.
//
// The failing shape: the currently failed credential is itself unprioritized
// (priority 0, e.g. a general pool credential), while the retry pool has a
// budget-insufficient priority-tier candidate (Z.AI, inflated by preserved
// history reasoning) followed by an affordable one in the SAME priority tier.
// Marking the rejected Z.AI candidate as "attempted" made the balancer think
// this chain had already cascaded through the priority tier, so the next
// lookup skipped straight to the unprioritized pool -- never finding the
// affordable candidate still sitting, untried, in the priority tier -- and
// the request 402'd instead of succeeding. Without the attemptedCreds marking
// (triedCreds alone already excludes the candidate from re-selection), the
// cascade correctly keeps searching the priority tier and reaches it.
func TestRetryBudgetDeclineReachesPriorityTierCandidateFromUnprioritizedCurrent(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()

	var firstHits, zaiHits, goodHits atomic.Int32
	reasoning := strings.Repeat("previous history ", 500)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		var req struct{ Messages []map[string]any }
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
			w.WriteHeader(400)
			return
		}
		switch {
		case strings.HasPrefix(r.URL.Path, "/first/"):
			firstHits.Add(1)
			w.WriteHeader(503)
			_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
		case strings.HasPrefix(r.URL.Path, "/good/"):
			goodHits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_3","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		default:
			zaiHits.Add(1)
			_, _ = w.Write([]byte(`{"id":"chat_2","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
		}
	}))
	defer server.Close()
	target, err := url.Parse(server.URL)
	require.NoError(t, err)

	first := directDenylistCredential("first", "https://example.test/first/v1")
	zai := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
	good := directDenylistCredential("good", "https://example.test/good/v1")
	// first stays unprioritized (Priority 0, its zero value) - the shape the
	// existing fallthrough tests never exercised (they all set every
	// credential's Priority >= 1). zai and good share a real priority tier.
	zai.Priority, good.Priority = 1, 1
	creds := []config.CredentialConfig{first, zai, good}

	limit := 50.0
	info := &dbmodels.TokenInfo{Token: "hash-priority-tier", UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &limit}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
	var rows []config.ModelRPMConfig
	for _, c := range creds {
		rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
	}
	mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
	mm.LoadModelsFromConfig(creds)
	mm.SetCredentials(creds)
	p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).Build()
	p.LiteLLMDB = db
	p.maxProviderRetries = 2
	p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
	p.tiktokenEnabled = true
	p.budgetReservationEnabled = true
	p.budgetReserver = budget.New(client, "review553-priority-tier:"+t.TempDir(), time.Minute)
	setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
	payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
	req.Header.Set("Authorization", "Bearer token")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	p.ProxyRequest(w, req)
	t.Logf("first=%d zai=%d good=%d status=%d body=%s",
		firstHits.Load(), zaiHits.Load(), goodHits.Load(), w.Code, w.Body.String())
	assert.Equal(t, http.StatusOK, w.Code,
		"the affordable priority-tier candidate must still be reached from an unprioritized current credential: body: %s", w.Body.String())
	assert.EqualValues(t, 1, firstHits.Load())
	assert.Zero(t, zaiHits.Load(), "Z.AI's own request must never be sent once its top-up is refused")
	assert.EqualValues(t, 1, goodHits.Load(), "the affordable priority-tier candidate must have served the request")
}

// A third-party review of PR #553 found that the balancer's own selection
// (inside nextCrossTypeRetryCredential/nextRetryCredential) atomically
// consumes a candidate's RPM/TPM slot via TryAllowAll as part of returning
// it, before budgetCoversRetry - the caller's own, later check - ever runs.
// A candidate rejected by budget was therefore never actually dispatched to,
// yet kept the RPM slot it consumed at selection for the rest of the sliding
// window: real capacity wasted on zero provider calls. Reproduced here
// against live Valkey with a credential whose RPM=1, confirming its slot is
// released (p.rateLimiter.ReleaseLease of the lease the balancer returned) when
// budgetCoversRetry rejects it.
func TestRetryBudgetSkipDoesNotWasteTheCandidatesRPMSlot(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()

	var firstHits, zaiHits atomic.Int32
	reasoning := strings.Repeat("previous history ", 500)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		var req struct{ Messages []map[string]any }
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
			w.WriteHeader(400)
			return
		}
		if strings.HasPrefix(r.URL.Path, "/first/") {
			firstHits.Add(1)
			w.WriteHeader(503)
			_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
			return
		}
		zaiHits.Add(1)
		_, _ = w.Write([]byte(`{"id":"chat_2","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
	}))
	defer server.Close()
	target, err := url.Parse(server.URL)
	require.NoError(t, err)

	first := directDenylistCredential("first", "https://example.test/first/v1")
	zai := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
	zai.RPM = 1
	creds := []config.CredentialConfig{first, zai}

	limit := 50.0
	info := &dbmodels.TokenInfo{Token: "hash-rpm-waste", UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &limit}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
	var rows []config.ModelRPMConfig
	for _, c := range creds {
		rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
	}
	mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
	mm.LoadModelsFromConfig(creds)
	mm.SetCredentials(creds)
	p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).Build()
	p.LiteLLMDB = db
	p.maxProviderRetries = 2
	p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
	p.tiktokenEnabled = true
	p.budgetReservationEnabled = true
	p.budgetReserver = budget.New(client, "review-rpm-waste:"+t.TempDir(), time.Minute)
	setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
	payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
	req.Header.Set("Authorization", "Bearer token")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	p.ProxyRequest(w, req)
	t.Logf("first=%d zai=%d status=%d body=%s", firstHits.Load(), zaiHits.Load(), w.Code, w.Body.String())
	assert.Zero(t, zaiHits.Load(), "zai's own request must never be sent")
	t.Logf("zai RPM after budget-skip: %d", p.rateLimiter.GetCurrentRPM("zai"))
	assert.Zero(t, p.rateLimiter.GetCurrentRPM("zai"), "a budget-rejected candidate must not consume an RPM slot it never used")
}

// A third-party review of PR #553 found a second bug alongside the RPM-waste
// one above: nextPriorityRetry's fallback (attemptedCredentialRateLimitedLocked)
// scanned the ENTIRE attempted history for any credential now over its rate
// limit, not just the candidates genuinely still reachable in this retry
// opportunity. Once a real candidate (zai) can be excluded for a reason the
// balancer knows nothing about (a retry-time budget rejection) without being
// marked attempted, the only entry left in that history can be the ORIGINAL
// credential this chain already used - and its current rate-limit status
// (irrelevant to why zai was actually excluded) got misattributed as "the
// pool is rate limited", masking a budget decline that should have produced
// 402 behind a stale, unrelated 429/502-shaped outcome. Reproduced here
// against live Valkey: the original credential's own RPM=1 is exhausted by
// its own initial dispatch, unrelated to zai's budget rejection.
func TestRetryBudgetDeclineNotMaskedByOriginalCredentialsOwnRateLimit(t *testing.T) {
	addr := os.Getenv("VALKEY_ADDR")
	if addr == "" {
		t.Skip("requires disposable Redis")
	}
	client, err := ratelimit.NewValkeyClient(config.RedisConfig{InitAddresses: []string{addr}, ForceSingleClient: true})
	require.NoError(t, err)
	defer client.Close()

	var firstHits, zaiHits atomic.Int32
	reasoning := strings.Repeat("previous history ", 500)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		var req struct{ Messages []map[string]any }
		if !assert.NoError(t, json.NewDecoder(r.Body).Decode(&req)) || !assert.Len(t, req.Messages, 3) {
			w.WriteHeader(400)
			return
		}
		if strings.HasPrefix(r.URL.Path, "/first/") {
			firstHits.Add(1)
			w.WriteHeader(503)
			_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
			return
		}
		zaiHits.Add(1)
		_, _ = w.Write([]byte(`{"id":"chat_2","model":"glm-5.4","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1020,"completion_tokens":1,"total_tokens":1021}}`))
	}))
	defer server.Close()
	target, err := url.Parse(server.URL)
	require.NoError(t, err)

	first := directDenylistCredential("first", "https://example.test/first/v1")
	first.RPM = 1
	zai := directDenylistCredential("zai", "https://api.z.ai/api/paas/v4/")
	creds := []config.CredentialConfig{first, zai}

	limit := 50.0
	info := &dbmodels.TokenInfo{Token: "hash-already-dispatched-rpm", UserID: "test-user", OrganizationID: "org-1", DirectOrganizationID: "org-1", MaxBudget: &limit}
	db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": info}}
	var rows []config.ModelRPMConfig
	for _, c := range creds {
		rows = append(rows, config.ModelRPMConfig{Name: "glm-5.4", Credential: c.Name})
	}
	mm := routermodels.New(testhelpers.NewTestLogger(), 100, rows)
	mm.LoadModelsFromConfig(creds)
	mm.SetCredentials(creds)
	p := NewTestProxyBuilder().WithCredentials(creds...).WithMasterKey("master-key").WithModelManager(mm).Build()
	p.LiteLLMDB = db
	p.maxProviderRetries = 2
	p.client = &http.Client{Transport: rewriteHostTransport{target: target}}
	p.tiktokenEnabled = true
	p.budgetReservationEnabled = true
	p.budgetReserver = budget.New(client, "review-already-dispatched-rpm:"+t.TempDir(), time.Minute)
	setTestModelPrice(p, "glm-5.4", &routermodels.ModelPrice{InputCostPerToken: 1, OutputCostPerToken: 1})
	payload := `{"model":"glm-5.4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok","thinking_blocks":[{"type":"thinking","thinking":"` + reasoning + `"}]},{"role":"user","content":"next"}],"max_tokens":10}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
	req.Header.Set("Authorization", "Bearer token")
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	p.ProxyRequest(w, req)
	t.Logf("first=%d zai=%d status=%d body=%s", firstHits.Load(), zaiHits.Load(), w.Code, w.Body.String())
	assert.Equal(t, 402, w.Code, "the pool ran out purely for budget reasons (first's own RPM exhaustion is irrelevant), so the client must get 402")
}
