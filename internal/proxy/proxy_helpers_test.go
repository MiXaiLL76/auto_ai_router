package proxy

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strings"
	"syscall"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter"
	"github.com/mixaill76/auto_ai_router/internal/litellmdb"
	dbmodels "github.com/mixaill76/auto_ai_router/internal/litellmdb/models"
	aimodels "github.com/mixaill76/auto_ai_router/internal/models"
)

// timeoutError is a mock net.Error that reports timeout.
type timeoutError struct{}

func (e *timeoutError) Error() string   { return "i/o timeout" }
func (e *timeoutError) Timeout() bool   { return true }
func (e *timeoutError) Temporary() bool { return false }

// nonTimeoutNetError is a mock net.Error that does not report timeout.
type nonTimeoutNetError struct{}

func (e *nonTimeoutNetError) Error() string   { return "connection refused" }
func (e *nonTimeoutNetError) Timeout() bool   { return false }
func (e *nonTimeoutNetError) Temporary() bool { return false }

func TestIsTimeoutError(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"context_deadline_exceeded", context.DeadlineExceeded, true},
		{"net_timeout", &timeoutError{}, true},
		{"context_canceled", context.Canceled, false},
		{"generic_error", errors.New("something"), false},
		{"non_timeout_net_error", &nonTimeoutNetError{}, false},
		{
			"http2_connection_lost_from_ping_check",
			errors.New("http2: client connection lost"),
			true,
		},
		{
			"http2_connection_lost_wrapped",
			fmt.Errorf("Post %q: %w", "https://example.com", errors.New("http2: client connection lost")),
			true,
		},
		{
			"http2_unrelated_error_not_misclassified",
			errors.New("http2: client conn is closed"),
			false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isTimeoutError(tt.err))
		})
	}
}

func TestIsClientDisconnectError(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"context_canceled", context.Canceled, true},
		{"epipe", syscall.EPIPE, true},
		{"econnreset", syscall.ECONNRESET, true},
		{"broken_pipe_msg", errors.New("write: broken pipe"), true},
		{"conn_reset_msg", errors.New("connection reset by peer"), true},
		{"generic_error", errors.New("something"), false},
		{"timeout", context.DeadlineExceeded, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, isClientDisconnectError(tt.err))
		})
	}
}

func TestRequestLogContextApplyCostMargin(t *testing.T) {
	tokenInfo := &litellmdb.TokenInfo{CostMarginLayers: []dbmodels.CostMarginLayer{
		{Providers: dbmodels.CostMarginConfig{"openai": {Percentage: 0.2, FixedAmount: 0.5}}},
	}}
	openai := &config.CredentialConfig{Type: config.ProviderTypeOpenAI}
	anthropic := &config.CredentialConfig{Type: config.ProviderTypeAnthropic}

	tests := []struct {
		name       string
		tokenInfo  *litellmdb.TokenInfo
		credential *config.CredentialConfig
		wantTotal  float64
		wantMargin float64
	}{
		{"percentage and fixed amount", tokenInfo, openai, 1.7, 0.7},
		{"no matching margin", tokenInfo, anthropic, 1, 0},
		{"no credential selected yet", tokenInfo, nil, 1, 0},
		{"nil token info", nil, openai, 1, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			costs := &converter.TokenCosts{TotalCost: 1}
			logCtx := &RequestLogContext{TokenInfo: tt.tokenInfo, Credential: tt.credential}
			logCtx.applyCostMargin(costs)
			assert.InDelta(t, tt.wantTotal, costs.TotalCost, 1e-9)
			assert.InDelta(t, tt.wantMargin, costs.MarginTotalAmount, 1e-9)
		})
	}
}

func TestRequestLogContextApplyCostMargin_ByModel(t *testing.T) {
	tokenInfo := &litellmdb.TokenInfo{CostMarginLayers: []dbmodels.CostMarginLayer{{
		Providers: dbmodels.CostMarginConfig{"global": {Percentage: 0.2}},
		Models:    dbmodels.CostMarginConfig{"m1": {Percentage: 0.05}, "alias-of-m1": {Percentage: 0.1}, "upstream": {Percentage: 0.15}},
	}}}

	tests := []struct {
		name                            string
		requested, modelID, realModelID string
		wantMargin                      float64
	}{
		{"requested model", "m1", "m1", "upstream", 0.05},
		{"alias with its own entry", "alias-of-m1", "m1", "", 0.1},
		{"alias without one follows its model", "plain-alias", "m1", "", 0.05},
		{"other model", "m2", "m2", "", 0.2},
		{"upstream fallback", "fast", "fast", "upstream", 0.15},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			costs := &converter.TokenCosts{TotalCost: 1}
			logCtx := &RequestLogContext{TokenInfo: tokenInfo, PublicModelID: tt.requested, ModelID: tt.modelID, RealModelID: tt.realModelID}
			logCtx.applyCostMargin(costs)
			assert.InDelta(t, 1+tt.wantMargin, costs.TotalCost, 1e-9)
			assert.InDelta(t, tt.wantMargin, costs.MarginPercent, 1e-9)
		})
	}
}

func TestMapHTTPStatusToErrorClass(t *testing.T) {
	tests := []struct {
		name   string
		status int
		want   string
	}{
		{"400", http.StatusBadRequest, "BadRequestError"},
		{"401", http.StatusUnauthorized, "AuthenticationError"},
		{"403", http.StatusForbidden, "PermissionDeniedError"},
		{"404", http.StatusNotFound, "NotFoundError"},
		{"408", http.StatusRequestTimeout, "Timeout"},
		{"422", http.StatusUnprocessableEntity, "UnprocessableEntityError"},
		{"429", http.StatusTooManyRequests, "RateLimitError"},
		{"500", http.StatusInternalServerError, "InternalServerError"},
		{"503", http.StatusServiceUnavailable, "ServiceUnavailableError"},
		{"405_4xx_default", http.StatusMethodNotAllowed, "BadRequestError"},
		{"502_5xx_default", http.StatusBadGateway, "APIConnectionError"},
		{"200_other", http.StatusOK, "APIError"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, mapHTTPStatusToErrorClass(tt.status))
		})
	}
}

func TestExtractVersionSuffix(t *testing.T) {
	tests := []struct {
		name    string
		baseURL string
		want    string
	}{
		{"v1_suffix", "https://api.example.com/v1", "/v1"},
		{"v4_suffix", "https://api.example.com/v4", "/v4"},
		{"no_version", "https://api.example.com", ""},
		{"not_version", "https://api.example.com/abc", ""},
		{"v_no_digits", "https://api.example.com/v", ""},
		{"v_with_chars", "https://api.example.com/vx1", ""},
		{"no_slash", "example", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, extractVersionSuffix(tt.baseURL))
		})
	}
}

func TestExtractVersionPrefix(t *testing.T) {
	tests := []struct {
		name    string
		urlPath string
		want    string
	}{
		{"v1_chat", "/v1/chat/completions", "/v1"},
		{"v4_models", "/v4/models", "/v4"},
		{"no_version", "/chat/completions", ""},
		{"too_short", "/v", ""},
		{"v_no_digits", "/va/chat", ""},
		{"empty", "", ""},
		{"just_v1", "/v1", "/v1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, extractVersionPrefix(tt.urlPath))
		})
	}
}

func TestGetClientIP(t *testing.T) {
	tests := []struct {
		name       string
		headers    map[string]string
		remoteAddr string
		want       string
	}{
		{
			name:       "x_forwarded_for_single",
			headers:    map[string]string{"X-Forwarded-For": "1.2.3.4"},
			remoteAddr: "5.6.7.8:1234",
			want:       "1.2.3.4",
		},
		{
			name:       "x_forwarded_for_multiple",
			headers:    map[string]string{"X-Forwarded-For": "1.2.3.4, 10.0.0.1"},
			remoteAddr: "5.6.7.8:1234",
			want:       "1.2.3.4",
		},
		{
			name:       "x_real_ip",
			headers:    map[string]string{"X-Real-IP": "9.8.7.6"},
			remoteAddr: "5.6.7.8:1234",
			want:       "9.8.7.6",
		},
		{
			name:       "remote_addr_with_port",
			headers:    map[string]string{},
			remoteAddr: "5.6.7.8:1234",
			want:       "5.6.7.8",
		},
		{
			name:       "remote_addr_no_port",
			headers:    map[string]string{},
			remoteAddr: "5.6.7.8",
			want:       "5.6.7.8",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, _ := http.NewRequest("GET", "/", nil)
			for k, v := range tt.headers {
				req.Header.Set(k, v)
			}
			req.RemoteAddr = tt.remoteAddr
			assert.Equal(t, tt.want, getClientIP(req))
		})
	}
}

func TestGetClientUserAgent(t *testing.T) {
	latin := strings.Repeat("a", 256)
	cyrillic := strings.Repeat("я", 256)
	tests := []struct {
		name      string
		userAgent string
		want      string
	}{
		{name: "as_sent", userAgent: "curl/8.4.0 (x86_64-pc-linux-gnu)", want: "curl/8.4.0 (x86_64-pc-linux-gnu)"},
		{name: "at_limit", userAgent: latin, want: latin},
		{name: "over_limit_cut", userAgent: latin + "b", want: latin},
		{name: "multibyte_at_limit", userAgent: cyrillic, want: cyrillic},
		{name: "multibyte_over_limit_cut", userAgent: cyrillic + "ж", want: cyrillic},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, _ := http.NewRequest("GET", "/", nil)
			req.Header.Set("User-Agent", tt.userAgent)
			assert.Equal(t, tt.want, getClientUserAgent(req))
		})
	}
	t.Run("absent", func(t *testing.T) {
		req, _ := http.NewRequest("GET", "/", nil)
		assert.Equal(t, "", getClientUserAgent(req))
	})
	t.Run("nil_request", func(t *testing.T) {
		assert.Equal(t, "", getClientUserAgent(nil))
	})
}

func TestBuildMetadata(t *testing.T) {
	t.Run("nil_tokenInfo", func(t *testing.T) {
		result := buildMetadata("hashed123", nil, "", 0, nil, "", nil, "", 0, 0, "", "")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)
		assert.Equal(t, "hashed123", m["user_api_key"])
		assert.Equal(t, "", m["user_api_key_user_id"])
		assert.Equal(t, "success", m["status"])
	})

	t.Run("with_tokenInfo_and_aliases", func(t *testing.T) {
		tokenInfo := &litellmdb.TokenInfo{
			UserID:         "user-1",
			TeamID:         "team-1",
			OrganizationID: "org-1",
			KeyAlias:       "my-key",
			UserAlias:      "my-user",
			TeamAlias:      "my-team",
		}
		result := buildMetadata("hashed456", tokenInfo, "", 0, nil, "", nil, "gpt-4o", 0, 0, "", "")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)
		assert.Equal(t, "user-1", m["user_api_key_user_id"])
		assert.Equal(t, "team-1", m["user_api_key_team_id"])
		assert.Equal(t, "org-1", m["user_api_key_org_id"])
		assert.Equal(t, "my-key", m["user_api_key_alias"])
		assert.Equal(t, "my-user", m["user_api_key_user_alias"])
		assert.Equal(t, "my-team", m["user_api_key_team_alias"])
		assert.Equal(t, "success", m["status"])
	})

	t.Run("with_error_info", func(t *testing.T) {
		result := buildMetadata("hashed789", nil, "rate limit exceeded", http.StatusTooManyRequests, nil, "", nil, "", 0, 0, "",
			mapHTTPStatusToErrorClass(http.StatusTooManyRequests))
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)
		assert.Equal(t, "failure", m["status"])

		errInfo, ok := m["error_information"].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "rate limit exceeded", errInfo["error_message"])
		assert.Equal(t, float64(429), errInfo["error_code"])
		assert.Equal(t, "RateLimitError", errInfo["error_class"])
	})

	t.Run("normalizes_usage", func(t *testing.T) {
		usage := &converter.TokenUsage{
			PromptTokens:           -1,
			CompletionTokens:       2,
			OutputTextTokens:       1,
			AudioInputTokens:       -3,
			CachedInputTokens:      -80,
			CachedAudioInputTokens: 40,
			CacheCreationTokens:    10,
			CacheCreation5mTokens:  8,
			CacheCreation1hTokens:  8,
		}

		result := buildMetadata("hashed", nil, "", 0, usage, "", nil, "gpt-4o", 0, 0, "", "")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)

		usageObject := m["usage_object"].(map[string]interface{})
		assert.Equal(t, float64(0), usageObject["prompt_tokens"])
		assert.Equal(t, float64(2), usageObject["completion_tokens"])
		assert.Equal(t, float64(2), usageObject["total_tokens"])
		promptDetails := usageObject["prompt_tokens_details"].(map[string]interface{})
		assert.Equal(t, float64(0), promptDetails["audio_tokens"])
		assert.Equal(t, float64(0), promptDetails["cached_tokens"])
		assert.Equal(t, float64(0), promptDetails["cached_audio_tokens"])
		completionDetails := usageObject["completion_tokens_details"].(map[string]interface{})
		assert.Equal(t, float64(1), completionDetails["text_tokens"])
		ttlDetails := promptDetails["cache_creation_token_details"].(map[string]interface{})
		assert.Equal(t, float64(8), ttlDetails["ephemeral_5m_input_tokens"])
		assert.Equal(t, float64(2), ttlDetails["ephemeral_1h_input_tokens"])
	})
}

func TestAddAIRSpendMetadata(t *testing.T) {
	t.Run("no_alias", func(t *testing.T) {
		result := addAIRSpendMetadata("{}", "event-1", "", false, "gpt-4o", "gpt-4o", "gpt-4o")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)

		spendMetadata, ok := m["spend_logs_metadata"].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "event-1", spendMetadata["air_event_id"])
		assert.NotContains(t, spendMetadata, "public_model_name")
	})

	t.Run("with_public_alias", func(t *testing.T) {
		result := addAIRSpendMetadata("{}", "event-2", "", false, "gemini-3-flash-preview", "google/gemini-3-flash-preview-highlimits", "gemini-3-flash-preview")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)

		spendMetadata, ok := m["spend_logs_metadata"].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "google/gemini-3-flash-preview-highlimits", spendMetadata["public_model_name"])
	})

	t.Run("empty_public_model_id", func(t *testing.T) {
		result := addAIRSpendMetadata("{}", "event-3", "", false, "gpt-4o", "", "gpt-4o")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)

		spendMetadata, ok := m["spend_logs_metadata"].(map[string]interface{})
		require.True(t, ok)
		assert.NotContains(t, spendMetadata, "public_model_name")
	})

	t.Run("alias_differs_from_model_id_but_not_from_resolved_price", func(t *testing.T) {
		// publicModelID != modelID, but billing actually resolved against
		// publicModelID itself (priceModelID == publicModelID) — the alias
		// didn't change which price row was used, so this must NOT be flagged.
		result := addAIRSpendMetadata("{}", "event-4", "", false, "internal-routing-id", "gpt-4o", "gpt-4o")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)

		spendMetadata, ok := m["spend_logs_metadata"].(map[string]interface{})
		require.True(t, ok)
		assert.NotContains(t, spendMetadata, "public_model_name")
	})

	t.Run("price_unresolved_falls_back_to_model_id", func(t *testing.T) {
		// priceModelID empty (billing was never resolved for this request) —
		// falls back to comparing against modelID, matching prior behavior.
		result := addAIRSpendMetadata("{}", "event-5", "", false, "gpt-4o", "gpt-4o-alias", "")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)

		spendMetadata, ok := m["spend_logs_metadata"].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, "gpt-4o-alias", spendMetadata["public_model_name"])
	})

	t.Run("no_alias_but_price_resolved_against_real_model_id", func(t *testing.T) {
		// publicModelID == modelID (client never used an alias), but price lookup
		// matched realModelID's price entry instead of modelID's — priceModelID
		// diverges from publicModelID for a reason unrelated to aliasing, so this
		// must NOT be flagged.
		result := addAIRSpendMetadata("{}", "event-6", "", false, "gpt-4o", "gpt-4o", "azure/gpt-4o-2024-08-06")
		var m map[string]interface{}
		err := json.Unmarshal([]byte(result), &m)
		require.NoError(t, err)

		spendMetadata, ok := m["spend_logs_metadata"].(map[string]interface{})
		require.True(t, ok)
		assert.NotContains(t, spendMetadata, "public_model_name")
	})
}

// TestAddOrganizationPolicySpendMetadata_RecordsPriceSource: when the DB
// price source won (effectiveOrganizationPrice / applyPriceSourceToLogCtx),
// billing_profile_sha256 in spend metadata must reflect the DB payload that
// was actually charged, not the organization's file-loaded profile --
// otherwise the recorded tariff is unidentifiable from the charge.
func TestAddOrganizationPolicySpendMetadata_RecordsPriceSource(t *testing.T) {
	t.Run("file source: unchanged, no version", func(t *testing.T) {
		logCtx := &RequestLogContext{
			OrganizationPolicy:   &aimodels.OrganizationPolicy{PriceProfileID: "profile-1", ProfileSHA256: "file-sha"},
			BillingProfileID:     "profile-1",
			BillingProfileSHA256: "file-sha",
			BillingPriceSource:   "file",
		}
		result := addOrganizationPolicySpendMetadata("{}", logCtx)
		var doc map[string]interface{}
		require.NoError(t, json.Unmarshal([]byte(result), &doc))
		spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
		assert.Equal(t, "file-sha", spendMetadata["billing_profile_sha256"])
		assert.Equal(t, "file", spendMetadata["billing_price_source"])
		assert.NotContains(t, spendMetadata, "billing_profile_version")
	})

	t.Run("db source: sha256 and version reflect the DB payload actually billed", func(t *testing.T) {
		logCtx := &RequestLogContext{
			OrganizationPolicy: &aimodels.OrganizationPolicy{PriceProfileID: "profile-1", ProfileSHA256: "file-sha"},
			BillingProfileID:   "profile-1",
			// Overwritten by applyPriceSourceToLogCtx once the DB source wins
			// -- simulated directly here, same as that function does.
			BillingProfileSHA256:  "db-sha",
			BillingProfileVersion: "v3",
			BillingPriceSource:    "db",
		}
		result := addOrganizationPolicySpendMetadata("{}", logCtx)
		var doc map[string]interface{}
		require.NoError(t, json.Unmarshal([]byte(result), &doc))
		spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
		assert.Equal(t, "db-sha", spendMetadata["billing_profile_sha256"], "must be the DB payload's digest, not the file profile's")
		assert.Equal(t, "db", spendMetadata["billing_price_source"])
		assert.Equal(t, "v3", spendMetadata["billing_profile_version"])
	})
}

// TestAddOrganizationPolicySpendMetadata_RecordsVATIncluded: vat_included is
// the organization's own tax treatment, so unlike billing_profile_* it must
// be recorded even for a policy with no custom pricing at all -- and even
// for a request with no organization policy whatsoever (a key/org this
// router has no policy entry for at all), the same way the Kafka spend
// event's VATIncluded is never omitted either (Qodo review finding on
// #543: Postgres previously skipped the whole spend_logs_metadata write
// for a nil OrganizationPolicy, so it silently disagreed with Kafka's
// always-present false for the identical request).
func TestAddOrganizationPolicySpendMetadata_RecordsVATIncluded(t *testing.T) {
	for _, tc := range []struct {
		name   string
		policy *aimodels.OrganizationPolicy
		want   bool
	}{
		{"no organization policy at all", nil, false},
		{"no custom pricing, VAT on", &aimodels.OrganizationPolicy{ReturnResponseCostInBody: true, VATIncluded: true}, true},
		{"custom pricing, VAT on", &aimodels.OrganizationPolicy{PriceProfileID: "profile-1", VATIncluded: true}, true},
		{"custom pricing, VAT off", &aimodels.OrganizationPolicy{PriceProfileID: "profile-1"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logCtx := &RequestLogContext{OrganizationPolicy: tc.policy}
			result := addOrganizationPolicySpendMetadata("{}", logCtx)
			var doc map[string]interface{}
			require.NoError(t, json.Unmarshal([]byte(result), &doc))
			spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
			assert.Equal(t, tc.want, spendMetadata["vat_included"])
		})
	}
}

// TestAddOrganizationPolicySpendMetadata_RecordsPriceWindow: a Qodo-flagged
// Medium finding, the same shape as the VAT regression above -- the write
// had been placed inside the `if logCtx.OrganizationPolicy != nil` block,
// so a request billed from the default/static registry (a DeepSeek-style
// scheduled row with no organization policy at all) would never record
// which window applied even though resolveBillingPrice set PriceWindow for
// it the same way it does for a policy-priced request.
func TestAddOrganizationPolicySpendMetadata_RecordsPriceWindow(t *testing.T) {
	for _, tc := range []struct {
		name   string
		policy *aimodels.OrganizationPolicy
		window string
		want   interface{}
	}{
		{"no organization policy, no schedule", nil, "", nil},
		{"no organization policy, scheduled model", nil, "night", "night"},
		{"custom pricing, scheduled model", &aimodels.OrganizationPolicy{PriceProfileID: "profile-1"}, "day", "day"},
		{"custom pricing, no schedule", &aimodels.OrganizationPolicy{PriceProfileID: "profile-1"}, "", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logCtx := &RequestLogContext{OrganizationPolicy: tc.policy, PriceWindow: tc.window}
			result := addOrganizationPolicySpendMetadata("{}", logCtx)
			var doc map[string]interface{}
			require.NoError(t, json.Unmarshal([]byte(result), &doc))
			spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
			if tc.want == nil {
				assert.NotContains(t, spendMetadata, "billing_price_window")
				return
			}
			assert.Equal(t, tc.want, spendMetadata["billing_price_window"])
		})
	}
}

// TestAddOrganizationPolicySpendMetadata_RecordsToolPriceWindow: a
// Qodo-flagged Confirmed finding - billingPriceResolver resolves a
// referenced image_generation_tool_model's own pricing_schedule window, but
// nothing ever recorded it for audit, and PriceResolver's signature (used
// throughout internal/models' cost calculation) has no channel to return it
// through. logCtx.ToolPriceWindow is a separate field from PriceWindow (the
// primary model's window) specifically so the tool model's window survives
// into spend metadata without clobbering or being clobbered by the primary
// model's own window value.
func TestAddOrganizationPolicySpendMetadata_RecordsToolPriceWindow(t *testing.T) {
	for _, tc := range []struct {
		name       string
		window     string
		toolWindow string
	}{
		{"both windows set and distinct", "day", "night"},
		{"only the tool model is scheduled", "", "night"},
		{"only the primary model is scheduled", "day", ""},
		{"neither scheduled", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logCtx := &RequestLogContext{PriceWindow: tc.window, ToolPriceWindow: tc.toolWindow}
			result := addOrganizationPolicySpendMetadata("{}", logCtx)
			var doc map[string]interface{}
			require.NoError(t, json.Unmarshal([]byte(result), &doc))
			spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
			if tc.window == "" {
				assert.NotContains(t, spendMetadata, "billing_price_window")
			} else {
				assert.Equal(t, tc.window, spendMetadata["billing_price_window"])
			}
			if tc.toolWindow == "" {
				assert.NotContains(t, spendMetadata, "billing_tool_price_window")
			} else {
				assert.Equal(t, tc.toolWindow, spendMetadata["billing_tool_price_window"])
			}
		})
	}
}

func TestAddRequestSpendMetadata(t *testing.T) {
	t.Run("reasoning requested", func(t *testing.T) {
		metadata := addRequestSpendMetadata(`{"spend_logs_metadata":{"air_event_id":"event-1"}}`, &RequestLogContext{
			ReasoningRequested: true,
			ReasoningSource:    "extra_body.thinking",
			ThinkingMode:       thinkingModeAdaptive,
			RequestEndpoint:    "/v1/messages",
		})

		var doc map[string]interface{}
		require.NoError(t, json.Unmarshal([]byte(metadata), &doc))
		spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
		assert.Equal(t, "event-1", spendMetadata["air_event_id"])
		assert.Equal(t, true, spendMetadata["reasoning_requested"])
		assert.Equal(t, "extra_body.thinking", spendMetadata["reasoning_source"])
		assert.Equal(t, thinkingModeAdaptive, spendMetadata["thinking_mode"])
		assert.Equal(t, "/v1/messages", spendMetadata["request_endpoint"])
	})

	t.Run("thinking explicitly disabled", func(t *testing.T) {
		metadata := addRequestSpendMetadata("{}", &RequestLogContext{
			ThinkingMode:    thinkingModeDisabled,
			RequestEndpoint: "/v1/messages",
		})

		var doc map[string]interface{}
		require.NoError(t, json.Unmarshal([]byte(metadata), &doc))
		spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
		assert.Equal(t, false, spendMetadata["reasoning_requested"])
		assert.Equal(t, thinkingModeDisabled, spendMetadata["thinking_mode"])
	})

	t.Run("reasoning absent", func(t *testing.T) {
		metadata := addRequestSpendMetadata("{}", &RequestLogContext{
			ThinkingMode:    thinkingModeUnspecified,
			RequestEndpoint: "/v1/messages",
		})

		var doc map[string]interface{}
		require.NoError(t, json.Unmarshal([]byte(metadata), &doc))
		spendMetadata := doc["spend_logs_metadata"].(map[string]interface{})
		assert.Equal(t, false, spendMetadata["reasoning_requested"])
		assert.NotContains(t, spendMetadata, "reasoning_source")
		assert.Equal(t, thinkingModeUnspecified, spendMetadata["thinking_mode"])
		assert.Equal(t, "/v1/messages", spendMetadata["request_endpoint"])
	})

	t.Run("client user agent", func(t *testing.T) {
		req, _ := http.NewRequest("POST", "/v1/chat/completions", nil)
		req.Header.Set("User-Agent", "OpenAI/Python 1.99.0")
		metadata := addRequestSpendMetadata("{}", &RequestLogContext{Request: req})

		var doc map[string]interface{}
		require.NoError(t, json.Unmarshal([]byte(metadata), &doc))
		assert.Equal(t, "OpenAI/Python 1.99.0", doc["user_agent"])
	})

	t.Run("no user agent is recorded as empty", func(t *testing.T) {
		req, _ := http.NewRequest("POST", "/v1/chat/completions", nil)
		metadata := addRequestSpendMetadata("{}", &RequestLogContext{Request: req})

		var doc map[string]interface{}
		require.NoError(t, json.Unmarshal([]byte(metadata), &doc))
		assert.Contains(t, doc, "user_agent")
		assert.Equal(t, "", doc["user_agent"])
	})
}

func TestExtractEndUser(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		want    string
	}{
		{
			name:    "legacy_header_present",
			headers: map[string]string{"X-End-User": "user@example.com"},
			want:    "user@example.com",
		},
		{
			name:    "header_absent",
			headers: map[string]string{},
			want:    "",
		},
		{
			name:    "openwebui_email",
			headers: map[string]string{"X-OpenWebUI-User-Email": "ivan@example.com"},
			want:    "ivan@example.com",
		},
		{
			name:    "airclaw_email",
			headers: map[string]string{"X-AirClaw-User-Email": "claw@example.com"},
			want:    "claw@example.com",
		},
		{
			name:    "air_email",
			headers: map[string]string{"X-AIR-User-Email": "own@example.com"},
			want:    "own@example.com",
		},
		{
			name: "priority_air_then_legacy_then_openwebui_then_airclaw",
			headers: map[string]string{
				"X-AIR-User-Email":       "own@example.com",
				"X-End-User":             "legacy@example.com",
				"X-OpenWebUI-User-Email": "owui@example.com",
				"X-AirClaw-User-Email":   "claw@example.com",
			},
			want: "own@example.com",
		},
		{
			name: "falls_through_to_next_header",
			headers: map[string]string{
				"X-OpenWebUI-User-Email": "owui@example.com",
				"X-AirClaw-User-Email":   "claw@example.com",
			},
			want: "owui@example.com",
		},
		{
			name:    "value_is_trimmed_and_case_is_preserved",
			headers: map[string]string{"X-OpenWebUI-User-Email": "  Ivan.Petrov@example.com  "},
			want:    "Ivan.Petrov@example.com",
		},
		{
			name:    "blank_value_is_ignored",
			headers: map[string]string{"X-AIR-User-Email": "   ", "X-OpenWebUI-User-Email": "ivan@example.com"},
			want:    "ivan@example.com",
		},
		{
			name:    "too_long_value_is_ignored",
			headers: map[string]string{"X-AIR-User-Email": strings.Repeat("a", maxIdentityHeaderLen+1), "X-End-User": "ok@example.com"},
			want:    "ok@example.com",
		},
		{
			name:    "control_characters_are_ignored",
			headers: map[string]string{"X-AIR-User-Email": "a@b.com\x01", "X-End-User": "ok@example.com"},
			want:    "ok@example.com",
		},
		{
			name:    "invalid_utf8_is_ignored",
			headers: map[string]string{"X-AIR-User-Email": "a\xff@b.com", "X-End-User": "ok@example.com"},
			want:    "ok@example.com",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, _ := http.NewRequest("GET", "/", nil)
			for k, v := range tt.headers {
				req.Header.Set(k, v)
			}
			assert.Equal(t, tt.want, extractEndUser(req))
		})
	}

	t.Run("nil_request", func(t *testing.T) {
		assert.Equal(t, "", extractEndUser(nil))
		assert.Equal(t, "", extractUserID(nil))
	})
}

func TestExtractUserID(t *testing.T) {
	tests := []struct {
		name    string
		headers map[string]string
		want    string
	}{
		{name: "absent", headers: map[string]string{}, want: ""},
		{
			name:    "openwebui_sid",
			headers: map[string]string{"X-OpenWebUI-User-Id": "S-1-5-21-3396494274-2626632863-120886085-599475"},
			want:    "S-1-5-21-3396494274-2626632863-120886085-599475",
		},
		{name: "airclaw", headers: map[string]string{"X-AirClaw-User-Id": "claw-42"}, want: "claw-42"},
		{name: "air", headers: map[string]string{"X-AIR-User-Id": "own-1"}, want: "own-1"},
		{
			name: "priority_air_then_openwebui_then_airclaw",
			headers: map[string]string{
				"X-AIR-User-Id":       "own-1",
				"X-OpenWebUI-User-Id": "owui-2",
				"X-AirClaw-User-Id":   "claw-3",
			},
			want: "own-1",
		},
		{
			name:    "an_email_header_is_not_a_user_id",
			headers: map[string]string{"X-OpenWebUI-User-Email": "ivan@example.com"},
			want:    "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, _ := http.NewRequest("GET", "/", nil)
			for k, v := range tt.headers {
				req.Header.Set(k, v)
			}
			assert.Equal(t, tt.want, extractUserID(req))
		})
	}
}

// Compile-time check that timeoutError implements net.Error
var _ net.Error = (*timeoutError)(nil)
var _ net.Error = (*nonTimeoutNetError)(nil)

func TestExtractErrorBodyRaw(t *testing.T) {
	t.Run("empty body returns empty string", func(t *testing.T) {
		assert.Equal(t, "", extractErrorBodyRaw(nil))
		assert.Equal(t, "", extractErrorBodyRaw([]byte{}))
	})

	t.Run("short body returned verbatim", func(t *testing.T) {
		body := []byte(`{"error":{"message":"invalid api key","type":"authentication_error"}}`)
		assert.Equal(t, string(body), extractErrorBodyRaw(body))
	})

	t.Run("body under extractErrorMessage's 512-byte cap is not truncated here", func(t *testing.T) {
		// The whole point of ErrorBodyRaw is to keep what ErrorMessage cuts off.
		body := []byte(`{"error":"` + strings.Repeat("x", 1000) + `"}`)
		got := extractErrorBodyRaw(body)
		assert.Equal(t, string(body), got)
		assert.Greater(t, len(got), 512)
	})

	t.Run("body over maxErrorBodyRawBytes is truncated with a marker", func(t *testing.T) {
		body := []byte(strings.Repeat("y", maxErrorBodyRawBytes+100))
		got := extractErrorBodyRaw(body)
		assert.True(t, strings.HasSuffix(got, "..."))
		assert.Equal(t, maxErrorBodyRawBytes+len("..."), len(got))
	})
}

func TestRedactRequestBodyForLogging(t *testing.T) {
	t.Run("redacts message content but keeps role, model, tools and params", func(t *testing.T) {
		body := []byte(`{
			"model": "gpt-4o-mini",
			"temperature": 0.7,
			"max_tokens": 512,
			"stream": true,
			"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
			"messages": [
				{"role": "system", "content": "You are a helpful assistant"},
				{"role": "user", "content": "my SSN is 123-45-6789"},
				{"role": "assistant", "content": "I cannot help with that"}
			]
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))

		assert.Equal(t, "gpt-4o-mini", parsed["model"], "non-sensitive params must survive untouched")
		assert.Equal(t, 0.7, parsed["temperature"])
		assert.Equal(t, float64(512), parsed["max_tokens"])
		assert.Equal(t, true, parsed["stream"])
		assert.NotEmpty(t, parsed["tools"], "tool definitions must survive untouched")

		assert.NotContains(t, out, "123-45-6789", "the actual prompt content must never appear in the redacted output")
		assert.NotContains(t, out, "helpful assistant")

		messages, ok := parsed["messages"].([]any)
		require.True(t, ok)
		require.Len(t, messages, 3, "turn count (shape) must be preserved")
		roles := make([]string, len(messages))
		for i, m := range messages {
			msg := m.(map[string]any)
			roles[i] = msg["role"].(string)
			assert.Equal(t, "[REDACTED]", msg["content"])
		}
		assert.Equal(t, []string{"system", "user", "assistant"}, roles, "roles must be preserved per turn")
	})

	t.Run("redacts developer-role messages same as any other role", func(t *testing.T) {
		// OpenAI's newer reasoning models (o1/o3/gpt-5) use "developer" in
		// place of "system" -- redaction must not be keyed off specific role
		// strings, or a new/renamed role slips through unredacted.
		body := []byte(`{
			"model": "o3-mini",
			"messages": [
				{"role": "developer", "content": "internal system prompt with secret instructions"},
				{"role": "user", "content": "hello"}
			]
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "secret instructions")

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))
		messages := parsed["messages"].([]any)
		require.Len(t, messages, 2)
		devMsg := messages[0].(map[string]any)
		assert.Equal(t, "developer", devMsg["role"])
		assert.Equal(t, "[REDACTED]", devMsg["content"])
	})

	t.Run("redacts prompt and input string fields entirely", func(t *testing.T) {
		body := []byte(`{"model": "gpt-3.5-turbo-instruct", "prompt": "write me a poem about my divorce"}`)
		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "divorce")
		assert.Contains(t, out, `"prompt":"[REDACTED]"`)
	})

	t.Run("does not redact a tool schema property named like a sensitive field, but does redact its description", func(t *testing.T) {
		// A JSON-Schema "parameters" object is free to name a property
		// "input", "messages", "system", etc. -- those are request shape,
		// not conversation content, and redaction keying off the name
		// alone (rather than its position in the body) must not mangle
		// them. The property's own free-text "description", however, is
		// client-authored content (can carry the same kind of confidential
		// business detail as a prompt) and must be redacted regardless of
		// where in the tool schema it appears.
		body := []byte(`{
			"model": "gpt-4o-mini",
			"messages": [{"role": "user", "content": "what's the weather"}],
			"tools": [{
				"type": "function",
				"function": {
					"name": "run_query",
					"description": "Runs a query against the internal billing database",
					"parameters": {
						"type": "object",
						"properties": {
							"input": {"type": "string", "description": "the query text"},
							"messages": {"type": "array", "items": {"type": "string"}}
						},
						"required": ["input"]
					}
				}
			}]
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))

		tools, ok := parsed["tools"].([]any)
		require.True(t, ok)
		require.Len(t, tools, 1)
		fn := tools[0].(map[string]any)["function"].(map[string]any)
		params := fn["parameters"].(map[string]any)
		props := params["properties"].(map[string]any)
		assert.Equal(t, "run_query", fn["name"])
		assert.NotEqual(t, "[REDACTED]", props["input"], "tool parameter named 'input' must survive untouched")
		assert.NotEqual(t, "[REDACTED]", props["messages"], "tool parameter named 'messages' must survive untouched")

		assert.Equal(t, "[REDACTED]", fn["description"], "the tool's own description must be redacted")
		inputProp := props["input"].(map[string]any)
		assert.Equal(t, "[REDACTED]", inputProp["description"], "a nested JSON-Schema property description must be redacted too")
		assert.NotContains(t, out, "the query text", "tool parameter description content must not survive")
		assert.NotContains(t, out, "billing database", "tool description content must not survive")

		messages, ok := parsed["messages"].([]any)
		require.True(t, ok)
		require.Len(t, messages, 1)
		assert.Equal(t, "[REDACTED]", messages[0].(map[string]any)["content"], "actual conversation content must still be redacted")
	})

	t.Run("redacts anthropic-native tools shape too (description + input_schema)", func(t *testing.T) {
		// Anthropic's native tool shape has no "function" wrapper and uses
		// "input_schema" instead of "parameters" -- the redaction must be
		// generic enough to catch "description" regardless of this
		// shape difference, since it's not the OpenAI-specific
		// tools[].function.description path exercised above.
		body := []byte(`{
			"model": "claude-opus-4-5",
			"max_tokens": 512,
			"messages": [{"role": "user", "content": "hi"}],
			"tools": [{
				"name": "internal_lookup",
				"description": "Looks up a customer's account by internal ID",
				"input_schema": {
					"type": "object",
					"properties": {
						"account_id": {"type": "string", "description": "internal account identifier, confidential"}
					}
				}
			}]
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "customer's account")
		assert.NotContains(t, out, "confidential")

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))
		tool := parsed["tools"].([]any)[0].(map[string]any)
		assert.Equal(t, "internal_lookup", tool["name"], "tool name must survive untouched")
		assert.Equal(t, "[REDACTED]", tool["description"])
	})

	t.Run("masks a top-level description field outside tools too", func(t *testing.T) {
		body := []byte(`{
			"model": "gpt-4o-mini",
			"messages": [{"role": "user", "content": "hi"}],
			"description": "not a tool, still client text"
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "still client text")
		assert.Contains(t, out, `"description":"[REDACTED]"`)
	})

	t.Run("masks client-written chat completions params but keeps their shape", func(t *testing.T) {
		body := []byte(`{
			"model": "gpt-5.4",
			"messages": [{"role": "user", "content": "hi"}],
			"temperature": 0.2,
			"reasoning_effort": "low",
			"tool_choice": {"type": "function", "function": {"name": "lookup_customer"}},
			"tools": [{"type": "function", "function": {
				"name": "lookup_customer",
				"description": "SECRET tool description",
				"parameters": {
					"type": "object",
					"properties": {
						"tier": {"type": ["string", "null"], "enum": ["SECRET vip@acme.ru"], "default": {"name": "SECRET default"}, "title": "SECRET title", "maxLength": 32}
					},
					"required": ["tier"]
				}
			}}],
			"functions": [{"name": "legacy_fn", "description": "SECRET legacy description", "parameters": {"type": "object"}}],
			"response_format": {"type": "json_schema", "json_schema": {"name": "answer", "description": "SECRET schema description", "schema": {"type": "object", "properties": {"a": {"type": "string", "description": "SECRET property description"}}}}},
			"user": "SECRET ivan@acme.ru",
			"safety_identifier": "SECRET safety id",
			"prompt_cache_key": "SECRET cache key",
			"metadata": {"customer_email": "SECRET email", "name": "SECRET name", "phone": 79161234567},
			"prediction": {"type": "content", "content": "SECRET predicted file"},
			"web_search_options": {"search_context_size": "low", "user_location": {"type": "approximate", "approximate": {"city": "SECRET city"}}},
			"stop": ["SECRET stop"]
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "SECRET")
		assert.NotContains(t, out, "79161234567", "numbers inside free-form metadata are masked too")

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))
		assert.Equal(t, "gpt-5.4", parsed["model"])
		assert.Equal(t, 0.2, parsed["temperature"])
		assert.Equal(t, "low", parsed["reasoning_effort"])
		assert.Equal(t, "lookup_customer", parsed["tool_choice"].(map[string]any)["function"].(map[string]any)["name"])

		fn := parsed["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)
		assert.Equal(t, "lookup_customer", fn["name"])
		params := fn["parameters"].(map[string]any)
		assert.Equal(t, []any{"tier"}, params["required"], "required property names are schema shape")
		tier := params["properties"].(map[string]any)["tier"].(map[string]any)
		assert.Equal(t, []any{"string", "null"}, tier["type"])
		assert.Equal(t, float64(32), tier["maxLength"])
		assert.Equal(t, []any{"[REDACTED]"}, tier["enum"], "enum keeps its length, not its values")

		rf := parsed["response_format"].(map[string]any)
		assert.Equal(t, "json_schema", rf["type"])
		assert.Equal(t, "answer", rf["json_schema"].(map[string]any)["name"])

		wso := parsed["web_search_options"].(map[string]any)
		assert.Equal(t, "low", wso["search_context_size"])
		assert.Equal(t, "[REDACTED: 3 keys]", parsed["metadata"], "free-form metadata keeps only its size")
	})

	t.Run("masks Responses API and Anthropic tool configuration secrets", func(t *testing.T) {
		for name, body := range map[string]string{
			"responses": `{
				"model": "gpt-5.4",
				"input": "hi",
				"previous_response_id": "resp_123",
				"text": {"verbosity": "low", "format": {"type": "json_schema", "name": "o", "description": "SECRET text description", "schema": {"type": "object"}}},
				"tools": [
					{"type": "web_search", "user_location": {"type": "approximate", "city": "SECRET city", "region": "SECRET region"}},
					{"type": "mcp", "server_label": "crm", "server_url": "https://SECRET.example/mcp", "headers": {"Authorization": "Bearer SECRET token"}, "authorization": "SECRET oauth"}
				]
			}`,
			"anthropic": `{
				"model": "claude-opus-4-8",
				"max_tokens": 10,
				"system": "hi",
				"messages": [{"role": "user", "content": "hi"}],
				"metadata": {"user_id": "SECRET user id"},
				"mcp_servers": [{"type": "url", "url": "https://SECRET.example/mcp", "name": "crm", "authorization_token": "SECRET token"}],
				"tools": [{"type": "web_search_20250305", "name": "web_search", "user_location": {"type": "approximate", "city": "SECRET city", "timezone": "SECRET tz"}}],
				"output_config": {"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object", "properties": {"q": {"type": "string", "description": "SECRET output description"}}}}}
			}`,
		} {
			t.Run(name, func(t *testing.T) {
				out, ok := redactRequestBodyForLogging([]byte(body))
				require.True(t, ok)
				assert.NotContains(t, out, "SECRET")
				assert.Contains(t, out, `"type":"web_search`, "tool types must survive")
			})
		}
	})

	t.Run("masks location coordinates and a Gemini-native system instruction", func(t *testing.T) {
		body := []byte(`{
			"model": "gemini-3.1-flash",
			"contents": [{"role": "user", "parts": [{"text": "hi"}]}],
			"systemInstruction": {"parts": [{"text": "SECRET system instruction"}]},
			"toolConfig": {"retrievalConfig": {"latLng": {"latitude": 55.7512, "longitude": 37.6184}}}
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "SECRET")
		assert.NotContains(t, out, "55.7512")
		assert.NotContains(t, out, "37.6184")
		assert.Contains(t, out, `"latLng":"[REDACTED: 2 keys]"`)
	})

	t.Run("keeps a tool parameter named like a free-form or loggable field as a schema", func(t *testing.T) {
		body := []byte(`{
			"model": "claude-opus-4-8",
			"messages": [{"role": "user", "content": "hi"}],
			"tools": [{"name": "create_ticket", "input_schema": {"type": "object", "properties": {
				"metadata": {"type": "object", "description": "SECRET metadata description"},
				"description": {"type": "string", "format": "markdown", "description": "SECRET body description"}
			}}}]
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "SECRET")

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))
		props := parsed["tools"].([]any)[0].(map[string]any)["input_schema"].(map[string]any)["properties"].(map[string]any)
		assert.Equal(t, "object", props["metadata"].(map[string]any)["type"])
		descriptionParam := props["description"].(map[string]any)
		assert.Equal(t, "string", descriptionParam["type"])
		assert.Equal(t, "markdown", descriptionParam["format"])
		assert.Equal(t, "[REDACTED]", descriptionParam["description"])
	})

	t.Run("masks numbers, names and free-form keys outside where they belong", func(t *testing.T) {
		body := []byte(`{
			"model": "gpt-5.4",
			"messages": [{"role": "user", "content": "hi"}],
			"temperature": 0.3,
			"max_completion_tokens": 256,
			"stream": true,
			"seed": 5550101,
			"user": 5550102,
			"is_vip": true,
			"extra_body": {"customer": {"name": "Ivan Petrov", "phone": 79161234567, "summary": "SECRET", "verified": true}},
			"properties": {"metadata": {"k": 1}},
			"metadata": {"ivan@acme.ru": true},
			"logit_bias": {"50256": -100},
			"tools": [{"type": "mcp", "server_label": "crm", "name": "lookup"}],
			"generationConfig": {"responseMimeType": "application/json", "thinkingLevel": "high", "topK": 40,
				"responseSchema": {"type": "OBJECT", "properties": {"metadata": {"type": "STRING"}}}},
			"reasoning": {"effort": "high", "summary": "auto"}
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		for _, secret := range []string{"5550101", "5550102", "Ivan", "79161234567", "SECRET", "ivan@acme.ru", "50256"} {
			assert.NotContains(t, out, secret)
		}

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))
		assert.Equal(t, 0.3, parsed["temperature"])
		assert.Equal(t, float64(256), parsed["max_completion_tokens"])
		assert.Equal(t, true, parsed["stream"])
		assert.Equal(t, "[REDACTED]", parsed["seed"])
		assert.Equal(t, "[REDACTED]", parsed["user"])
		assert.Equal(t, "[REDACTED]", parsed["is_vip"])
		assert.Equal(t, map[string]any{"name": "[REDACTED]", "phone": "[REDACTED]", "summary": "[REDACTED]", "verified": "[REDACTED]"},
			parsed["extra_body"].(map[string]any)["customer"], "allowlisted keys count only where the API defines them")
		assert.Equal(t, map[string]any{"effort": "high", "summary": "auto"}, parsed["reasoning"])
		assert.Equal(t, "[REDACTED: 1 keys]", parsed["properties"].(map[string]any)["metadata"],
			"properties is a schema keyword only inside a definition")
		assert.Equal(t, "[REDACTED: 1 keys]", parsed["metadata"])
		assert.Equal(t, "[REDACTED: 1 keys]", parsed["logit_bias"])
		assert.Equal(t, map[string]any{"type": "mcp", "server_label": "crm", "name": "lookup"}, parsed["tools"].([]any)[0])
		assert.Equal(t, map[string]any{"responseMimeType": "application/json", "thinkingLevel": "high", "topK": float64(40),
			"responseSchema": map[string]any{"type": "OBJECT", "properties": map[string]any{"metadata": map[string]any{"type": "STRING"}}}},
			parsed["generationConfig"], "a Gemini response schema parameter named metadata is still a schema")
	})

	t.Run("keeps Gemini image and search parameters", func(t *testing.T) {
		body := []byte(`{
			"model": "gemini-nano-banana-2.1",
			"prompt": "SECRET",
			"aspect_ratio": "16:9",
			"image_size": "4K",
			"thinking_level": "high",
			"image_config": {"aspect_ratio": "4:5", "note": "SECRET"},
			"generationConfig": {"imageConfig": {"aspectRatio": "21:9", "imageSize": "2K"}},
			"tools": [{"type": "google_search", "search_types": ["web_search", "image_search"]}]
		}`)

		out, ok := redactRequestBodyForLogging(body)
		require.True(t, ok)
		assert.NotContains(t, out, "SECRET")

		var parsed map[string]any
		require.NoError(t, json.Unmarshal([]byte(out), &parsed))
		assert.Equal(t, "16:9", parsed["aspect_ratio"])
		assert.Equal(t, "4K", parsed["image_size"])
		assert.Equal(t, "high", parsed["thinking_level"])
		assert.Equal(t, "4:5", parsed["image_config"].(map[string]any)["aspect_ratio"])
		imageConfig := parsed["generationConfig"].(map[string]any)["imageConfig"].(map[string]any)
		assert.Equal(t, map[string]any{"aspectRatio": "21:9", "imageSize": "2K"}, imageConfig)
		assert.Equal(t, []any{"web_search", "image_search"}, parsed["tools"].([]any)[0].(map[string]any)["search_types"])
	})

	t.Run("fails closed on non-JSON body", func(t *testing.T) {
		_, ok := redactRequestBodyForLogging([]byte("--boundary\r\nnot json at all"))
		assert.False(t, ok, "must not attempt to redact/ship a body it can't parse")
	})

	t.Run("fails closed on empty body", func(t *testing.T) {
		_, ok := redactRequestBodyForLogging(nil)
		assert.False(t, ok)
	})
}

// TestBuildMetadata_UpstreamSendDelay verifies the router-side processing
// time (StartTime → first upstream send) is exposed in the Postgres spend
// metadata JSON alongside the existing litellm_overhead_time_ms, and stays 0
// when the request never reached a provider.
func TestBuildMetadata_UpstreamSendDelay(t *testing.T) {
	result := buildMetadata("hashed", nil, "", 0, nil, "", nil, "gpt-4o", 42.5, 12.25, "", "")
	var m map[string]interface{}
	err := json.Unmarshal([]byte(result), &m)
	require.NoError(t, err)
	assert.Equal(t, float64(42.5), m["litellm_overhead_time_ms"])
	assert.Equal(t, float64(12.25), m["upstream_send_delay_ms"])

	zero := buildMetadata("hashed", nil, "", 0, nil, "", nil, "gpt-4o", 42.5, 0, "", "")
	var mz map[string]interface{}
	err = json.Unmarshal([]byte(zero), &mz)
	require.NoError(t, err)
	assert.Equal(t, float64(0), mz["upstream_send_delay_ms"], "no send → no delay")
}
