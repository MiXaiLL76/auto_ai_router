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
