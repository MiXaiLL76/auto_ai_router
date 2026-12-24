package config

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"gopkg.in/yaml.v3"
)

const (
	maxOrganizationCredentialDenylistEntries = 1024
	maxOrganizationCredentialNameBytes       = 256
	maxOrganizationCredentialDenylistBytes   = 64 * 1024
)

// ResponseCostMode is how much of the request's cost an organization receives in
// the response headers.
type ResponseCostMode string

const (
	// ResponseCostModeOff emits no cost header (the default).
	ResponseCostModeOff ResponseCostMode = "off"
	// ResponseCostModeTotal emits X-Total-Cost only.
	ResponseCostModeTotal ResponseCostMode = "total"
	// ResponseCostModeBreakdown emits X-Total-Cost and X-Cost-Breakdown (the
	// per-component breakdown as JSON).
	ResponseCostModeBreakdown ResponseCostMode = "breakdown"
)

// ParseResponseCostMode normalizes a configured value, accepting the empty string
// as off. An unknown value is an error.
func ParseResponseCostMode(raw string) (ResponseCostMode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", string(ResponseCostModeOff):
		return ResponseCostModeOff, nil
	case string(ResponseCostModeTotal):
		return ResponseCostModeTotal, nil
	case string(ResponseCostModeBreakdown):
		return ResponseCostModeBreakdown, nil
	default:
		return "", fmt.Errorf("response_cost_mode must be one of off, total, breakdown, got %q", raw)
	}
}

type OrganizationPolicyConfig struct {
	OrganizationID     string            `yaml:"organization_id"`
	PriceProfileID     string            `yaml:"price_profile_id"`
	ModelPricesLink    string            `yaml:"model_prices_link"`
	ModelAllowlist     []string          `yaml:"model_allowlist,omitempty"`
	AllowlistSet       bool              `yaml:"-"`
	ModelMappings      map[string]string `yaml:"model_mappings,omitempty"`
	CredentialDenylist []string          `yaml:"credential_denylist,omitempty"`
	// ResponseCostMode selects how much of the request's cost this organization
	// receives in the response headers: off (default, none), total (X-Total-Cost),
	// or breakdown (X-Total-Cost and X-Cost-Breakdown). Set via the
	// response_cost_mode field.
	ResponseCostMode ResponseCostMode `yaml:"-"`
	// ReturnResponseCost is the legacy boolean form: true maps to
	// ResponseCostModeTotal, false to off. Kept so existing configs keep working.
	ReturnResponseCost bool `yaml:"-"`
	// ReturnResponseCostInBody adds the same final, margin-adjusted request
	// cost response_cost_mode exposes in headers to the response body's
	// "usage" object instead (usage.cost, or response.usage.cost for the
	// native Responses API) -- OpenRouter's usage.cost convention. Independent
	// of response_cost_mode: unlike the header, body injection also works for
	// streaming responses, since the cost becomes known exactly when the
	// final usage chunk is read rather than only after headers are already
	// committed. Set via the response_cost_in_body field.
	ReturnResponseCostInBody bool `yaml:"-"`
	// DisableAutoCacheControl opts this organization out of the router's
	// automatic Anthropic prompt-cache cache_control injection (see
	// session_sticky_auto_cache_control / orchestrator.go's InjectCacheControl
	// call), while leaving that global setting on for every other
	// organization. Set via the disable_auto_cache_control field.
	DisableAutoCacheControl bool `yaml:"-"`
	// DisableForceStreamForTTFT opts this organization out of the server's
	// force_stream_for_ttft toggle (see Proxy.applyForceStream), while leaving
	// that global setting on for every other organization. Set via the
	// disable_force_stream_for_ttft field.
	DisableForceStreamForTTFT bool `yaml:"-"`
	// VATIncluded marks every request this organization is billed for as
	// including VAT, independently of whether it has custom pricing at all
	// (PriceProfileID/ModelPricesLink): which upstream provider served a
	// request says nothing about the organization's own tax treatment, so
	// this is a property of the organization, not of a credential or model.
	// Recorded on the request's audit trail (spend metadata, the Kafka spend
	// event) exactly as configured here -- the router never computes or
	// applies a VAT rate itself. Set via the vat_included field.
	VATIncluded bool `yaml:"-"`
}

func (p *OrganizationPolicyConfig) UnmarshalYAML(value *yaml.Node) error {
	if value == nil || value.Kind != yaml.MappingNode {
		return fmt.Errorf("organization policy must be a mapping")
	}

	allowedFields := map[string]struct{}{
		"organization_id":               {},
		"price_profile_id":              {},
		"model_prices_link":             {},
		"model_allowlist":               {},
		"model_mappings":                {},
		"credential_denylist":           {},
		"return_response_cost":          {},
		"response_cost_mode":            {},
		"response_cost_in_body":         {},
		"disable_auto_cache_control":    {},
		"disable_force_stream_for_ttft": {},
		"vat_included":                  {},
	}

	var raw struct {
		OrganizationID            string   `yaml:"organization_id"`
		PriceProfileID            string   `yaml:"price_profile_id"`
		ModelPricesLink           string   `yaml:"model_prices_link"`
		ModelAllowlist            []string `yaml:"model_allowlist,omitempty"`
		CredentialDenylist        []string `yaml:"credential_denylist,omitempty"`
		ReturnResponseCost        *bool    `yaml:"return_response_cost,omitempty"`
		ResponseCostMode          string   `yaml:"response_cost_mode,omitempty"`
		ReturnResponseCostInBody  bool     `yaml:"response_cost_in_body,omitempty"`
		DisableAutoCacheControl   bool     `yaml:"disable_auto_cache_control,omitempty"`
		DisableForceStreamForTTFT bool     `yaml:"disable_force_stream_for_ttft,omitempty"`
		VATIncluded               bool     `yaml:"vat_included,omitempty"`
	}
	mappings := make(map[string]string)

	for i := 0; i+1 < len(value.Content); i += 2 {
		key := value.Content[i]
		field := key.Value
		if _, ok := allowedFields[field]; !ok {
			return fmt.Errorf("organization policy: unknown field %q", field)
		}
		if field == "model_allowlist" {
			p.AllowlistSet = true
		}
		if field != "model_mappings" {
			continue
		}
		mapNode := value.Content[i+1]
		if mapNode.Kind != yaml.MappingNode {
			return fmt.Errorf("organization policy: model_mappings must be a mapping")
		}
		for j := 0; j+1 < len(mapNode.Content); j += 2 {
			rawKey := strings.TrimSpace(resolveEnvString(mapNode.Content[j].Value))
			if _, exists := mappings[rawKey]; exists {
				return fmt.Errorf("organization policy: duplicate model mapping key %q", rawKey)
			}
			var target string
			if err := mapNode.Content[j+1].Decode(&target); err != nil {
				return err
			}
			mappings[rawKey] = strings.TrimSpace(resolveEnvString(target))
		}
	}

	if err := value.Decode(&raw); err != nil {
		return err
	}
	p.OrganizationID = strings.TrimSpace(resolveEnvString(raw.OrganizationID))
	p.PriceProfileID = strings.TrimSpace(resolveEnvString(raw.PriceProfileID))
	p.ModelPricesLink = strings.TrimSpace(resolveEnvString(raw.ModelPricesLink))
	p.ModelAllowlist = make([]string, 0, len(raw.ModelAllowlist))
	for _, modelID := range raw.ModelAllowlist {
		p.ModelAllowlist = append(p.ModelAllowlist, strings.TrimSpace(resolveEnvString(modelID)))
	}
	seenCredentials := make(map[string]struct{}, len(raw.CredentialDenylist))
	p.CredentialDenylist = make([]string, 0, len(raw.CredentialDenylist))
	for _, credentialName := range raw.CredentialDenylist {
		credentialName = strings.TrimSpace(resolveEnvString(credentialName))
		if _, exists := seenCredentials[credentialName]; exists {
			return fmt.Errorf("organization policy: duplicate credential_denylist entry %q", credentialName)
		}
		seenCredentials[credentialName] = struct{}{}
		p.CredentialDenylist = append(p.CredentialDenylist, credentialName)
	}
	p.ModelMappings = mappings
	// response_cost_mode wins when set; the legacy boolean is the fallback.
	if raw.ResponseCostMode != "" {
		mode, err := ParseResponseCostMode(raw.ResponseCostMode)
		if err != nil {
			return err
		}
		p.ResponseCostMode = mode
		p.ReturnResponseCost = mode != ResponseCostModeOff
	} else if raw.ReturnResponseCost != nil {
		p.ReturnResponseCost = *raw.ReturnResponseCost
		if *raw.ReturnResponseCost {
			p.ResponseCostMode = ResponseCostModeTotal
		} else {
			p.ResponseCostMode = ResponseCostModeOff
		}
	} else {
		p.ResponseCostMode = ResponseCostModeOff
	}
	p.ReturnResponseCostInBody = raw.ReturnResponseCostInBody
	p.DisableAutoCacheControl = raw.DisableAutoCacheControl
	p.DisableForceStreamForTTFT = raw.DisableForceStreamForTTFT
	p.VATIncluded = raw.VATIncluded
	return nil
}

func ValidateOrganizationPolicies(policies []OrganizationPolicyConfig) error {
	seen := make(map[string]struct{}, len(policies))
	for _, policy := range policies {
		if policy.OrganizationID == "" {
			return fmt.Errorf("organization policy: organization_id is required")
		}
		if _, exists := seen[policy.OrganizationID]; exists {
			return fmt.Errorf("organization policy: duplicate organization_id %q", policy.OrganizationID)
		}
		seen[policy.OrganizationID] = struct{}{}
		if policy.PriceProfileID == "" && policy.ModelPricesLink != "" {
			return fmt.Errorf("organization policy %q: price_profile_id is required", policy.OrganizationID)
		}
		if policy.ModelPricesLink == "" && policy.PriceProfileID != "" {
			return fmt.Errorf("organization policy %q: model_prices_link is required", policy.OrganizationID)
		}
		if policy.PriceProfileID == "" && (policy.AllowlistSet || len(policy.ModelAllowlist) > 0 || len(policy.ModelMappings) > 0) {
			return fmt.Errorf("organization policy %q requires a price profile for model overrides", policy.OrganizationID)
		}
		for _, modelID := range policy.ModelAllowlist {
			if modelID == "" {
				return fmt.Errorf("organization policy %q: model_allowlist contains an empty model ID", policy.OrganizationID)
			}
		}
		for _, credentialName := range policy.CredentialDenylist {
			if credentialName == "" {
				return fmt.Errorf("organization policy %q: credential_denylist contains an empty credential name", policy.OrganizationID)
			}
			if !utf8.ValidString(credentialName) || len(credentialName) > maxOrganizationCredentialNameBytes {
				return fmt.Errorf("organization policy %q: credential_denylist contains an invalid credential name", policy.OrganizationID)
			}
			for _, character := range credentialName {
				if unicode.IsControl(character) {
					return fmt.Errorf("organization policy %q: credential_denylist contains an invalid credential name", policy.OrganizationID)
				}
			}
		}
		if len(policy.CredentialDenylist) > maxOrganizationCredentialDenylistEntries {
			return fmt.Errorf("organization policy %q: credential_denylist exceeds %d entries", policy.OrganizationID, maxOrganizationCredentialDenylistEntries)
		}
		encodedDenylist, err := json.Marshal(policy.CredentialDenylist)
		if err != nil || len(encodedDenylist) > maxOrganizationCredentialDenylistBytes {
			return fmt.Errorf("organization policy %q: credential_denylist exceeds %d bytes", policy.OrganizationID, maxOrganizationCredentialDenylistBytes)
		}
		allowlisted := make(map[string]struct{}, len(policy.ModelAllowlist))
		for _, modelID := range policy.ModelAllowlist {
			allowlisted[modelID] = struct{}{}
		}
		for source, target := range policy.ModelMappings {
			if source == "" || target == "" {
				return fmt.Errorf("organization policy %q: model_mappings contains an empty key or target", policy.OrganizationID)
			}
			if policy.AllowlistSet {
				if _, ok := allowlisted[source]; !ok {
					return fmt.Errorf("organization policy %q: mapped model %q is outside model_allowlist", policy.OrganizationID, source)
				}
			}
		}
	}
	return nil
}
