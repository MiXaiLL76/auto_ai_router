package converter

import (
	"bytes"

	"github.com/mixaill76/auto_ai_router/internal/config"
	"github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/converterutil"
	openaiconv "github.com/mixaill76/auto_ai_router/internal/converter/openai"
	"github.com/mixaill76/auto_ai_router/internal/reqbody"
)

// bodyRule is a request rule of RequestFrom applied to the top-level fields it reads and writes.
type bodyRule struct {
	names []string
	when  func(*reqbody.Body) bool
	apply func([]byte) ([]byte, error)
}

// Guard needles of the chain rules.
const (
	webSearchNeedle = `"web_search"`
	documentNeedle  = `"document"`
)

var (
	convertWebSearchToolsRule = bodyRule{
		names: []string{"model", "tools", "tool_choice", "web_search_options"},
		when:  hasAny("tools", "tool_choice"),
		apply: noError(openaiconv.ConvertWebSearchTools),
	}
	forceWebSearchResultsRule = bodyRule{
		names: []string{"tools"},
		when:  fieldContains("tools", webSearchNeedle),
		apply: noError(openaiconv.ForceWebSearchResults),
	}
	convertDocumentPartsRule = bodyRule{
		names: []string{"messages"},
		when:  fieldContains("messages", documentNeedle),
		apply: openaiconv.ConvertDocumentParts,
	}
	stripCacheSaltRule = bodyRule{
		names: []string{"cache_salt", "litellm_provider"},
		when:  hasAny("cache_salt", "litellm_provider"),
		apply: noError(openaiconv.StripCacheSalt),
	}
	rebuildStreamOptionsRule = bodyRule{
		names: []string{"stream_options"},
		when:  hasAny("stream_options"),
		apply: noError(openaiconv.RebuildStreamOptionsIncludeUsageOnly),
	}
	stripOpenRouterOnlyFieldsRule = bodyRule{
		names: []string{"plugins", "provider"},
		when:  hasAny("plugins", "provider"),
		apply: noError(openaiconv.StripOpenRouterOnlyFields),
	}
	stripVLLMOnlySamplingParamsRule = bodyRule{
		names: []string{"chat_template_kwargs", "repetition_penalty", "length_penalty"},
		when:  hasAny("chat_template_kwargs", "repetition_penalty", "length_penalty"),
		apply: noError(openaiconv.StripVLLMOnlySamplingParams),
	}
	setThinkingDisabledRule = bodyRule{
		names: []string{"thinking", "reasoning_effort", "reasoning"},
		when:  hasAny("reasoning_effort", "reasoning"),
		apply: noError(openaiconv.SetThinkingDisabled),
	}
	stripStreamOptionsRule = bodyRule{
		names: []string{"stream_options"},
		when:  hasAny("stream_options"),
		apply: noError(openaiconv.StripStreamOptions),
	}
)

// RequestFromBody is RequestFrom of b: b itself when the body goes as is, a view derived from b otherwise.
func (c *ProviderConverter) RequestFromBody(b *reqbody.Body) (*reqbody.Body, error) {
	if c.mode.IsSystemOne {
		if c.providerType != config.ProviderTypeOpenAI && !c.providerType.IsProxyLike() {
			return nil, converterutil.NewRequestValidationError("model", "model does not support the System One API")
		}
		return b, nil
	}
	rules, ok := c.bodyRules()
	if !ok {
		in := b.Bytes()
		out, err := c.RequestFrom(in)
		if err != nil {
			return nil, err
		}
		if sameSlice(out, in) {
			return b, nil
		}
		return b.Derive(out), nil
	}
	out := b.Clone()
	edited := false
	for _, rule := range rules {
		if !rule.when(out) {
			continue
		}
		err := out.Apply(rule.names, func(subset []byte) ([]byte, error) {
			res, err := rule.apply(subset)
			edited = edited || !sameSlice(res, subset) && !bytes.Equal(res, subset)
			return res, err
		})
		if err != nil {
			return nil, err
		}
	}
	if !edited {
		return b, nil
	}
	return out, nil
}

// bodyRules returns the rules RequestFrom runs on a body it forwards in its own shape; false when it converts the body.
func (c *ProviderConverter) bodyRules() ([]bodyRule, bool) {
	if c.mode.IsEmbeddings {
		return nil, false
	}
	switch c.providerType {
	case config.ProviderTypeVertexAI, config.ProviderTypeGemini, config.ProviderTypeBedrock:
		return nil, false
	case config.ProviderTypeAnthropic, config.ProviderTypeCometAPI, config.ProviderTypeProMan:
		if c.mode.IsImageGeneration || !c.mode.MessagesPassthrough {
			return nil, false
		}
		rules := make([]bodyRule, 0, 3)
		if c.shouldStripCacheSalt() {
			rules = append(rules, stripCacheSaltRule)
		}
		if c.shouldStripOpenRouterOnlyFields() {
			rules = append(rules, stripOpenRouterOnlyFieldsRule)
		}
		return append(rules, stripStreamOptionsRule), true
	}
	if c.mode.IsImageGeneration || c.mode.IsImageEdit {
		return nil, false
	}
	rules := make([]bodyRule, 0, 8)
	if !c.mode.IsResponsesAPI {
		rules = append(rules, convertWebSearchToolsRule, forceWebSearchResultsRule)
		if !c.providerType.IsProxyLike() {
			rules = append(rules, convertDocumentPartsRule)
		}
	}
	if c.shouldStripCacheSalt() {
		rules = append(rules, stripCacheSaltRule)
	}
	if c.mode.IsStreaming && c.shouldStripStreamOptionsExtras() {
		rules = append(rules, rebuildStreamOptionsRule)
	}
	if c.shouldStripOpenRouterOnlyFields() {
		rules = append(rules, stripOpenRouterOnlyFieldsRule)
	}
	if c.shouldStripVLLMOnlySamplingParams() {
		rules = append(rules, stripVLLMOnlySamplingParamsRule)
	}
	if anthropic.ThinksByDefault(c.mode.ModelID) {
		rules = append(rules, setThinkingDisabledRule)
	}
	return rules, true
}

// hasAny reports whether b has any of names.
func hasAny(names ...string) func(*reqbody.Body) bool {
	return func(b *reqbody.Body) bool {
		for _, name := range names {
			if b.Has(name) {
				return true
			}
		}
		return false
	}
}

// fieldContains reports whether the value of name holds needle.
func fieldContains(name, needle string) func(*reqbody.Body) bool {
	return func(b *reqbody.Body) bool { return b.FieldContains(name, needle) }
}

// noError adapts a rule that cannot fail to Apply.
func noError(rule func([]byte) []byte) func([]byte) ([]byte, error) {
	return func(body []byte) ([]byte, error) { return rule(body), nil }
}

// sameSlice reports whether a and b are the same bytes in memory.
func sameSlice(a, b []byte) bool {
	return len(a) == len(b) && (len(a) == 0 || &a[0] == &b[0])
}
