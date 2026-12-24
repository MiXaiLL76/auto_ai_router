package proxy

import (
	"fmt"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/deepseektools"
)

// deepSeekToolsEnabledFor reports whether the router should run the search
// tools itself for this request.
//
// It is an explicit opt-in on the credential (deepseek_tools), not a guess
// from the base URL: the router must not start calling a provider's
// endpoints because its address happens to look like DeepSeek's.
func deepSeekToolsEnabledFor(modelID string, cred *config.CredentialConfig) bool {
	if cred == nil || !cred.DeepSeekTools {
		return false
	}
	return isDeepSeekModel(modelID)
}

// deepSeekNativeToolsAllowedFor reports whether the request carries DeepSeek's
// native server tools (deepseek_web_search, deepseek_read_url) toward a
// credential that can run them: the same opt-in as the adapter (deepseek_tools
// and a DeepSeek model), the DeepSeek flash model (the only family whose
// native web tools are documented), and the request must actually declare one
// of the native tools. On every other credential the native tools stay dropped.
func deepSeekNativeToolsAllowedFor(modelID string, cred *config.CredentialConfig, body []byte) bool {
	if !deepSeekNativeCapableFor(modelID, cred) {
		return false
	}
	return openai.HasDeepSeekNativeTool(body)
}

// deepSeekNativeMode reports whether the request goes to the DeepSeek
// credential that runs the native server tools. When it does, the router's own
// adapter must stay out of the request: its search function is named
// deepseek_web_search, the same as the provider's native tool.
func deepSeekNativeMode(modelID string, cred *config.CredentialConfig, body []byte) bool {
	return deepSeekNativeToolsAllowedFor(modelID, cred, body)
}

// deepSeekNativeCapableFor reports whether a credential can run DeepSeek's
// native server tools at all (deepseek_tools + the DeepSeek flash model),
// regardless of what the current request declares: a continuation that only
// carries tool history still needs its web_search_call items passed back as
// server_tool_calls. Other DeepSeek models (deepseek-chat, deepseek-reasoner)
// do not document these tools and would answer 400 for the request shape.
func deepSeekNativeCapableFor(modelID string, cred *config.CredentialConfig) bool {
	return deepSeekToolsEnabledFor(modelID, cred) && openai.IsDeepSeekFlashModelID(modelID)
}

// deepSeekAccountKey names the DeepSeek account the calls belong to, for the
// per-account QPS pools.
//
// The account is the credential's name: DeepSeek counts its limits per
// account, and one credential here is one account. The key is namespaced by
// the credential type so that two providers' credentials of the same name
// cannot share a pool.
func deepSeekAccountKey(cred *config.CredentialConfig) string {
	if cred == nil {
		return ""
	}
	return string(cred.Type) + ":" + cred.Name
}

// describeToolPlan renders the plan for a log line.
func describeToolPlan(plan *deepseektools.ToolPlan) string {
	if plan == nil {
		return "none"
	}
	return fmt.Sprintf("search=%v fetch=%v", plan.NeedsSearch, plan.NeedsFetch)
}
