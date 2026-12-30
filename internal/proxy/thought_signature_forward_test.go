package proxy

import (
	"bytes"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStripThoughtSignaturesForCredential(t *testing.T) {
	body := []byte(`{"messages":[{"role":"assistant","tool_calls":[{"id":"call_1__thought__c2ln","type":"function"}]},{"role":"tool","tool_call_id":"call_1__thought__c2ln"}]}`)
	for _, providerType := range []config.ProviderType{
		config.ProviderTypeVertexAI, config.ProviderTypeGemini, config.ProviderTypeAIR,
	} {
		assert.Equal(t, body, stripThoughtSignaturesForCredential(reqbody.New(body), providerType).Bytes(), providerType)
	}
	for _, providerType := range []config.ProviderType{
		config.ProviderTypeOpenAI, config.ProviderTypeVLLM, config.ProviderTypeAnthropic,
		config.ProviderTypeBedrock, config.ProviderTypeProxy,
	} {
		cleaned := stripThoughtSignaturesForCredential(reqbody.New(body), providerType)
		assert.NotContains(t, string(cleaned.Bytes()), "__thought__", providerType)
		assert.Contains(t, string(cleaned.Bytes()), `"tool_call_id":"call_1"`, providerType)
	}
}

// A client that keeps only the tool call ID returns the thought signature in it, and
// the signature reaches every upstream that speaks the Gemini protocol.
func TestSignedToolCallIDReachesGeminiProtocol(t *testing.T) {
	const model = "gemini-4-neon"
	for _, cred := range []config.CredentialConfig{
		{Name: "gemini", Type: config.ProviderTypeGemini},
		{Name: "comet-google", Type: config.ProviderTypeCometAPI, GoogleProtocol: true},
	} {
		t.Run(cred.Name, func(t *testing.T) {
			u := newLongDecodeUpstream(t, func(_ int, _ map[string]any, w http.ResponseWriter) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"modelVersion":"gemini-4-neon","candidates":[{"finishReason":"STOP","content":{"role":"model","parts":[` +
					`{"functionCall":{"id":"fc-1","name":"lookup","args":{}},"thoughtSignature":"c2ln"}]}}]}`))
			})
			cred.BaseURL, cred.APIKey, cred.RPM, cred.TPM = u.server.URL, "upstream-key", -1, -1
			prx := NewTestProxyBuilder().WithCredentials(cred).WithMasterKey("master-key").Build()
			send := func(messages ...any) (response openai.OpenAIResponse) {
				body, err := json.Marshal(map[string]any{"model": model, "messages": messages})
				require.NoError(t, err)
				res := postJSON(prx, "/v1/chat/completions", string(body))
				require.Equal(t, http.StatusOK, res.Code, res.Body.String())
				require.NoError(t, json.Unmarshal(res.Body.Bytes(), &response))
				return response
			}

			user := map[string]any{"role": "user", "content": "look it up"}
			first := send(user)
			require.Len(t, first.Choices, 1)
			require.Len(t, first.Choices[0].Message.ToolCalls, 1)
			call := first.Choices[0].Message.ToolCalls[0]
			call.ProviderSpecificFields = nil
			send(user, map[string]any{"role": "assistant", "tool_calls": []any{call}},
				map[string]any{"role": "tool", "tool_call_id": call.ID, "content": "ok"})

			require.Len(t, u.requests, 2)
			replayed, err := json.Marshal(u.requests[1]["contents"].([]any)[1:])
			require.NoError(t, err)
			assert.JSONEq(t, `[
				{"role":"model","parts":[{"functionCall":{"id":"fc-1","name":"lookup"},"thoughtSignature":"c2ln"}]},
				{"role":"user","parts":[{"functionResponse":{"id":"fc-1","name":"lookup","response":{"output":"ok"}}}]}
			]`, string(replayed))
		})
	}
}

// The prompt estimate behind the budget reservation does not grow with a signature.
func TestSignedToolCallIDIsNotEstimated(t *testing.T) {
	estimate := func(id string) int {
		body, err := json.Marshal(map[string]any{"messages": []any{
			map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": id, "type": "function"}}},
			map[string]any{"role": "tool", "tool_call_id": id, "content": "ok"},
		}})
		require.NoError(t, err)
		return estimatePromptTokensForModel(reqbody.Parse(body), "gemini-4-neon")
	}
	signed := converterutil.EncodeToolCallIDWithSignature("fc-1", bytes.Repeat([]byte("signature"), 50))
	assert.Equal(t, estimate("fc-1"), estimate(signed))
}
