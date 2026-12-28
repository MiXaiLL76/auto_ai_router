package proxy

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	"github.com/mixaill76/auto_ai_router/internal/models"
	"github.com/mixaill76/auto_ai_router/internal/testhelpers"
	"github.com/stretchr/testify/require"
)

func TestPR560Billing(t *testing.T) {
	for _, tc := range []struct {
		name, public, row, real string
		want                    float64
	}{
		{"full_db_mapping", "public/shared", "route-b", "", 0.05},
		{"normalized_override", "z-ai/glm-5.3-flash", "glm-5.3-flash", "", 0.05},
		{"credential_real_name", "public-deployment", "provider-model", "provider-model", 0.02},
		{"mixed_case_profile", "z-ai/glm-5.3-flash", "GLM-5.3-Flash", "", 0.02},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"route-b","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
			}))
			defer server.Close()
			db := &organizationPolicyTestDB{tokens: map[string]*dbmodels.TokenInfo{"token": {Token: "token-hash", UserID: "user-1", DirectOrganizationID: "org-1", OrganizationID: "org-1"}}}
			cred := config.CredentialConfig{Name: "provider", Type: config.ProviderTypeOpenAI, BaseURL: server.URL, APIKey: "test", RPM: 100, TPM: 10000}
			cfg := config.OrganizationPolicyConfig{OrganizationID: "org-1", PriceProfileID: "profile-1", ModelPricesLink: writeProxyPolicyPrices(t, `{"`+tc.row+`":{"input_cost_per_token":0.001,"output_cost_per_token":0.002}}`)}
			route := tc.public
			if tc.name == "full_db_mapping" {
				route = tc.row
				cfg.ModelMappings = map[string]string{tc.public: route}
			}
			m := models.New(testhelpers.NewTestLogger(), 100, []config.ModelRPMConfig{{Name: route, Credential: cred.Name, Model: tc.real}})
			m.LoadModelsFromConfig([]config.CredentialConfig{cred})
			m.SetCredentials([]config.CredentialConfig{cred})
			policies, err := models.LoadOrganizationPolicies([]config.OrganizationPolicyConfig{cfg}, m, models.OrganizationPolicyLoadOptions{LiteLLMDBEnabled: true, LiteLLMDBRequired: true})
			require.NoError(t, err)
			b := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key")
			b.config.ModelManager = m
			b.config.OrganizationPolicies = policies
			p := b.Build()
			p.LiteLLMDB = db
			switch tc.name {
			case "full_db_mapping":
				p.priceProfileStore = models.NewPriceProfileStore()
				p.priceProfileStore.Replace(map[string]models.PriceProfileVersion{"profile-1": {Version: "v2", SHA256: "db-sha", Prices: map[string]*models.ModelPrice{tc.row: {InputCostPerToken: 0.004, OutputCostPerToken: 0.002}}}})
				p.rolloutStore = models.NewRolloutStore()
				p.rolloutStore.Replace(models.Rollout{Mode: models.RolloutFull}, models.Rollout{})
			case "normalized_override":
				p.priceRegistry = models.NewModelPriceRegistry()
				_, err = p.priceRegistry.LoadPriceDocument(writeProxyPolicyPrices(t, `{"glm-5.3-flash":{"input_cost_per_token":0.001},"$overrides":{"organizations":{"org-1":{"glm-5.3-flash":{"input_cost_per_token":0.004}}}}}`))
				require.NoError(t, err)
				_, control := p.priceRegistry.BillingPrices("org-1", "", "").Lookup(tc.public)
				require.Equal(t, 0.004, control.InputCostPerToken)
			case "credential_real_name":
				real, ok := m.GetRealModelNameForCredential(route, cred.Name)
				require.True(t, ok)
				require.Equal(t, tc.row, real)
			}
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", stringsReader(`{"model":"`+tc.public+`","messages":[{"role":"user","content":"hi"}]}`))
			req.Header.Set("Authorization", "Bearer token")
			w := httptest.NewRecorder()
			p.ProxyRequest(w, req)
			require.Equal(t, 200, w.Code, w.Body.String())
			require.Len(t, db.logs, 1)
			require.InDelta(t, tc.want, db.logs[0].Spend, 1e-9)
		})
	}
}
