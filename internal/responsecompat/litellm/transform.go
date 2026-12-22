package litellm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	"github.com/mixaill76/auto_ai_router/internal/upstreamerror"
)

var rateLimitHeaders = map[string]struct{}{
	"x-ratelimit-limit-requests":     {},
	"x-ratelimit-remaining-requests": {},
	"x-ratelimit-limit-tokens":       {},
	"x-ratelimit-remaining-tokens":   {},
}

func (t *Transformer) Transform(ctx Context, response Response) Response {
	response.Headers = t.TransformHeaders(ctx, response.Headers)
	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		response.Body = normalizeError(response.StatusCode, response.Body)
		response.Headers.Set("Content-Type", "application/json")
		return response
	}

	rest, toolUsage := cutHostedToolUsage(response.Body)
	var body map[string]any
	if err := json.Unmarshal(rest, &body); err != nil {
		return internalError(response.Headers, "Unable to get json response")
	}
	toolUsage.restore(body)

	if meaningfulError, ok := body["error"]; ok && hasMeaningfulError(meaningfulError) {
		status := errorStatus(meaningfulError)
		return Response{
			StatusCode: status,
			Headers:    response.Headers,
			Body:       normalizeError(status, response.Body),
		}
	}

	var err error
	switch ctx.Endpoint {
	case "/v1/models":
		normalizeModels(body)
	case "/v1/embeddings":
		normalizeEmbedding(ctx, body)
	case "/v1/chat/completions":
		err = normalizeCompletion(ctx, body)
	case "/v1/completions":
		err = normalizeTextCompletion(ctx, body)
	case "/v1/images/generations", "/v1/images/edits":
		normalizeImage(ctx, body)
	case "/v1/responses":
		overrideModel(ctx.RequestedModel, body)
		dropResponsesProviderCost(body)
	default:
		overrideModel(ctx.RequestedModel, body)
	}
	if err != nil {
		return internalError(response.Headers, err.Error())
	}
	stripRoutingMetadata(body)

	response.Body, err = json.Marshal(stripNulls(body, false))
	if err != nil {
		return internalError(response.Headers, "Unable to serialize response")
	}
	response.Headers.Set("Content-Type", "application/json")
	return response
}

func normalizeEmbedding(ctx Context, body map[string]any) {
	overrideModel(ctx.RequestedModel, body)
	delete(body, "id")
	delete(body, "provider")
	if usage, ok := body["usage"].(map[string]any); ok {
		normalizeUsage(usage)
	}
}

// normalizeImage leaves the image payload untouched but drops provider-side
// cost figures from usage (see dropProviderImageCost).
func normalizeImage(ctx Context, body map[string]any) {
	overrideModel(ctx.RequestedModel, body)
	dropProviderImageCost(body)
}

func isImageEndpoint(endpoint string) bool {
	return endpoint == "/v1/images/generations" || endpoint == "/v1/images/edits"
}

// dropProviderCost removes provider-side cost figures (OpenRouter-style
// aggregators add them to usage, xAI reports cost_in_usd_ticks and, on the
// Responses API, cost_in_nano_usd) on every surface: they expose the upstream
// price, while the client is billed by the router. Token counts are kept.
func dropProviderCost(usage map[string]any) {
	for _, field := range []string{"cost", "cost_details", "cost_in_usd_ticks", "cost_in_nano_usd", "is_byok"} {
		delete(usage, field)
	}
}

// dropProviderImageCost drops provider cost from an image response or stream
// event's usage, and the usage itself when nothing else is left in it.
func dropProviderImageCost(body map[string]any) {
	usage, ok := body["usage"].(map[string]any)
	if !ok {
		return
	}
	dropProviderCost(usage)
	if len(usage) == 0 {
		delete(body, "usage")
	}
}

// dropResponsesProviderCost drops provider cost from a Responses body's usage
// and from the usage nested in a stream event's response object.
func dropResponsesProviderCost(body map[string]any) {
	if usage, ok := body["usage"].(map[string]any); ok {
		dropProviderCost(usage)
	}
	if response, ok := body["response"].(map[string]any); ok {
		if usage, ok := response["usage"].(map[string]any); ok {
			dropProviderCost(usage)
		}
	}
}

func normalizeTextCompletion(ctx Context, body map[string]any) error {
	rawChoices, ok := body["choices"].([]any)
	if !ok || len(rawChoices) == 0 {
		return fmt.Errorf("LiteLLM: provider returned a response with no 'choices'")
	}

	body["object"] = "text_completion"
	overrideModel(ctx.RequestedModel, body)
	if id, _ := body["id"].(string); id == "" {
		body["id"] = "cmpl-" + uuid.NewString()
	}
	if body["created"] == nil {
		body["created"] = time.Now().Unix()
	}

	for index, rawChoice := range rawChoices {
		choice, ok := rawChoice.(map[string]any)
		if !ok {
			return fmt.Errorf("LiteLLM: provider returned an invalid choice")
		}
		choice["index"] = index
		finishReason, _ := choice["finish_reason"].(string)
		if finishReason == "" {
			finishReason = "stop"
		}
		choice["finish_reason"] = mapFinishReason(finishReason)
	}
	if usage, ok := body["usage"].(map[string]any); ok {
		normalizeUsage(usage)
	}
	return nil
}

func (t *Transformer) TransformHeaders(_ Context, source http.Header) http.Header {
	headers := make(http.Header)
	for key, values := range source {
		lowerKey := strings.ToLower(key)
		switch lowerKey {
		case "content-type":
			for _, value := range values {
				headers.Add(key, value)
			}
		case "retry-after":
			for _, value := range values {
				headers.Add(key, value)
			}
		}
		if _, ok := rateLimitHeaders[lowerKey]; ok {
			for _, value := range values {
				headers.Add(lowerKey, value)
			}
		}
	}
	return headers
}

func normalizeCompletion(ctx Context, body map[string]any) error {
	rawChoices, ok := body["choices"].([]any)
	if !ok || len(rawChoices) == 0 {
		return fmt.Errorf("LiteLLM: provider returned a response with no 'choices'")
	}

	body["object"] = "chat.completion"
	overrideModel(ctx.RequestedModel, body)
	if id, _ := body["id"].(string); id == "" {
		body["id"] = "chatcmpl-" + uuid.NewString()
	}
	if body["created"] == nil {
		body["created"] = time.Now().Unix()
	}

	for index, rawChoice := range rawChoices {
		choice, ok := rawChoice.(map[string]any)
		if !ok {
			return fmt.Errorf("LiteLLM: provider returned an invalid choice")
		}
		choice["index"] = index

		message, ok := choice["message"].(map[string]any)
		if !ok {
			message = map[string]any{"content": nil}
			choice["message"] = message
		}
		if role, _ := message["role"].(string); role == "" {
			message["role"] = "assistant"
		}
		if _, ok := message["content"]; !ok {
			message["content"] = nil
		}
		moveProviderSpecificField(message, "refusal")
		moveProviderSpecificField(choice, "content_filter_results")
		if reasoning, ok := message["reasoning"]; ok {
			message["reasoning_content"] = converterutil.PickReasoningField(message["reasoning_content"], reasoning)
			delete(message, "reasoning")
		}

		finishReason, _ := choice["finish_reason"].(string)
		if finishReason == "" {
			finishReason, _ = choice["finish_details"].(string)
		}
		if finishReason == "" {
			finishReason = "stop"
		}
		if finishReason == "stop" && hasToolCalls(message) {
			finishReason = "tool_calls"
		}
		choice["finish_reason"] = mapFinishReason(finishReason)
	}

	if usage, ok := body["usage"].(map[string]any); ok {
		normalizeUsage(usage)
	}
	return nil
}

func normalizeModels(body map[string]any) {
	models, _ := body["data"].([]any)
	for _, rawModel := range models {
		if model, ok := rawModel.(map[string]any); ok {
			model["owned_by"] = "openai"
		}
	}
}

func moveProviderSpecificField(target map[string]any, field string) {
	value, exists := target[field]
	if !exists {
		return
	}
	providerFields, _ := target["provider_specific_fields"].(map[string]any)
	if providerFields == nil {
		providerFields = make(map[string]any)
		target["provider_specific_fields"] = providerFields
	}
	providerFields[field] = value
	delete(target, field)
}

func overrideModel(requestedModel string, body map[string]any) {
	if requestedModel != "" {
		if _, exists := body["model"]; exists {
			body["model"] = requestedModel
		}
	}
}

func normalizeUsage(usage map[string]any) {
	dropProviderCost(usage)
	for _, field := range []string{"prompt_tokens", "completion_tokens", "total_tokens"} {
		if usage[field] == nil {
			usage[field] = float64(0)
		}
	}
}

func hasToolCalls(message map[string]any) bool {
	toolCalls, ok := message["tool_calls"].([]any)
	return ok && len(toolCalls) > 0
}

func mapFinishReason(reason string) string {
	switch reason {
	case "length", "max_tokens", "max_output_tokens":
		return "length"
	case "tool_use", "function_call":
		return "tool_calls"
	case "content_filter", "content_filtered":
		return "content_filter"
	default:
		return reason
	}
}

func stripNulls(value any, preserveContent bool) any {
	switch typed := value.(type) {
	case map[string]any:
		cleaned := make(map[string]any, len(typed))
		for key, child := range typed {
			keepNull := (preserveContent && key == "content") || key == "refusal"
			if child == nil && !keepNull {
				continue
			}
			childPreservesContent := key == "message" || key == "delta"
			cleaned[key] = stripNulls(child, childPreservesContent)
		}
		return cleaned
	case []any:
		cleaned := make([]any, 0, len(typed))
		for _, child := range typed {
			cleaned = append(cleaned, stripNulls(child, preserveContent))
		}
		return cleaned
	default:
		return value
	}
}

func hasMeaningfulError(value any) bool {
	switch typed := value.(type) {
	case string:
		return typed != ""
	case map[string]any:
		message, _ := typed["message"].(string)
		return message != "" || typed["code"] != nil
	default:
		return value != nil
	}
}

// errorStatus maps a provider's error value to the HTTP status the client
// should see.
//
// It delegates to upstreamerror.ExtractProviderErrorInfo and
// ClassifyProviderErrorInfo -- the same two functions the native (non-compat)
// path's own classification uses (statusCodeFromProviderBodyError /
// statusCodeFromProviderStreamError). The compatibility layer used to
// re-implement this independently: a narrower content-policy-only check (see
// git history) with no rate_limit/timeout/overloaded/server_error keyword
// handling and a 422 default instead of a 502, so the same provider body
// could classify differently depending on which path it took. One
// implementation, shared, cannot drift from itself.
//
// value is not necessarily a map: a provider may answer {"error":"boom"} or
// {"error":400} too, which ExtractProviderErrorInfo also reads. Re-marshaling it
// to JSON is the one conversion needed to hand it to ExtractProviderErrorInfo,
// which the proxy's own callers reach more directly (they already hold
// json.RawMessage).
func errorStatus(value any) int {
	raw, err := json.Marshal(value)
	if err != nil {
		return http.StatusUnprocessableEntity
	}
	info, ok := upstreamerror.ExtractProviderErrorInfo(raw)
	if !ok {
		return http.StatusUnprocessableEntity
	}
	return upstreamerror.ClassifyProviderErrorInfo(info)
}

// normalizeError builds the LiteLLM-compatible error body for a non-2xx
// response. Upstream diagnostics use the same classifier as native mode.
func normalizeError(status int, body []byte) []byte {
	message := "Request failed"
	code := fmt.Sprintf("%d", status)
	var param *string
	switch {
	case status == http.StatusTooManyRequests:
		message = "Rate limit exceeded"
	case status == http.StatusRequestTimeout || status == http.StatusGatewayTimeout:
		message = "Request timed out"
	case status == http.StatusRequestEntityTooLarge:
		// The router's own classification is preserved when it is present:
		// an oversized image attachment is reported as "Image is too large"
		// with a code that says so, which is more actionable than the
		// generic size message.
		//
		// Only a body the router itself wrote is trusted here. Running the
		// generic classifier over an arbitrary provider 413 would relabel a
		// genuine upstream error: its keyword branches match on any body
		// whose text happens to contain a phrase like "does not support",
		// and the provider's real diagnosis would be replaced by an
		// unrelated validation verdict. ExtractRouterClassification only
		// recognizes a body of the router's own shape, so a provider body
		// keeps the generic wording.
		message = "Request entity too large"
		if classified, ok := upstreamerror.ExtractRouterClassification(body); ok {
			message = classified.Message
			code = classified.Code
			param = classified.Param
		}
	case status >= http.StatusBadRequest && status < http.StatusInternalServerError:
		// Any other 4xx is classified, not just the three the router used to
		// name: a provider_messages rule may ask for any 4xx (the config
		// says so), and the rule's own message is what the client is told.
		// ClassifyStatus answers with it whenever a rule matched.
		if classified, ok := upstreamerror.ClassifyStatus(status, body); ok {
			message = classified.Message
			code = classified.Code
			param = classified.Param
		}
	}

	result, _ := json.Marshal(map[string]any{
		"error": map[string]any{
			"message": message,
			"type":    errorTypeForStatus(status),
			"param":   param,
			"code":    code,
		},
	})
	return result
}

func stripRoutingMetadata(value any) {
	switch typed := value.(type) {
	case map[string]any:
		for key, child := range typed {
			if isRoutingMetadataField(key) {
				delete(typed, key)
				continue
			}
			stripRoutingMetadata(child)
		}
	case []any:
		for _, child := range typed {
			stripRoutingMetadata(child)
		}
	}
}

func isRoutingMetadataField(key string) bool {
	lower := strings.ToLower(key)
	if lower == "provider_specific_fields" {
		return false
	}
	switch lower {
	case "provider", "provider_id", "provider_name",
		"credential", "credential_id", "credential_name",
		"api_base", "base_url",
		"router", "router_id", "route", "route_id",
		"deployment", "deployment_id", "deployment_name",
		"fallback", "fallbacks", "fallback_route",
		"selected_provider", "selected_credential",
		"upstream", "upstream_url",
		"litellm_metadata", "litellm_params", "litellm_call_id",
		"llm_provider", "llm_provider_id":
		return true
	}
	return strings.HasPrefix(lower, "litellm_") ||
		strings.HasPrefix(lower, "provider_") ||
		strings.HasPrefix(lower, "credential_") ||
		strings.HasPrefix(lower, "router_") ||
		strings.HasPrefix(lower, "route_") ||
		strings.HasPrefix(lower, "deployment_") ||
		strings.HasPrefix(lower, "fallback_") ||
		strings.HasPrefix(lower, "llm_provider")
}

func errorTypeForStatus(status int) string {
	switch status {
	case http.StatusBadRequest, http.StatusUnprocessableEntity, http.StatusRequestEntityTooLarge:
		return "invalid_request_error"
	case http.StatusUnauthorized:
		return "authentication_error"
	case http.StatusForbidden:
		return "permission_denied"
	case http.StatusNotFound:
		return "not_found_error"
	case http.StatusRequestTimeout, http.StatusGatewayTimeout:
		return "timeout_error"
	case http.StatusTooManyRequests:
		return "rate_limit_error"
	default:
		return "api_error"
	}
}

func internalError(headers http.Header, message string) Response {
	headers.Set("Content-Type", "application/json")
	return Response{
		StatusCode: http.StatusInternalServerError,
		Headers:    headers,
		Body:       normalizeError(http.StatusInternalServerError, []byte(message)),
	}
}
