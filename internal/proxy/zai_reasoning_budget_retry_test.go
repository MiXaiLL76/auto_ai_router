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
