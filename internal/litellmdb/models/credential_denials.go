package models

import (
	"bytes"
	"encoding/json"
	"errors"
	"maps"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

type credentialDenial struct {
	Models      []string `json:"models"`
	Credentials []string `json:"credentials"`
}

// DeniedCredentialNames unions matching operator rules across the key,
// team and organization. A nil models field applies to every model. Validate
// every rule, including unmatched ones, so malformed policy never fails open.
func (t *TokenInfo) DeniedCredentialNames(matches func([]string) bool) ([]string, error) {
	if t == nil || t.IsMasterKey {
		return nil, nil
	}
	invalid := errors.New("invalid credential denial policy")
	denied := make(map[string]struct{})
	for _, metadata := range []map[string]interface{}{t.OrganizationMetadata, t.TeamMetadata, t.Metadata} {
		value := metadata["air_route_denials"]
		if value == nil {
			continue
		}
		data, err := json.Marshal(value)
		if err != nil || len(data) > 64*1024 {
			return nil, invalid
		}
		var rules []credentialDenial
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&rules); err != nil || len(rules) > 1024 {
			return nil, invalid
		}
		for _, rule := range rules {
			if len(rule.Credentials) == 0 || len(rule.Credentials) > 1024 || (rule.Models != nil && len(rule.Models) == 0) {
				return nil, invalid
			}
			for _, model := range rule.Models {
				if model == "" || strings.TrimSpace(model) != model || strings.ContainsAny(model, "*?\r\n\t") {
					return nil, invalid
				}
			}
			for _, name := range rule.Credentials {
				if name == "" || len(name) > 256 || strings.TrimSpace(name) != name ||
					!utf8.ValidString(name) || strings.ContainsFunc(name, unicode.IsControl) {
					return nil, invalid
				}
			}
			if rule.Models == nil || matches(rule.Models) {
				for _, name := range rule.Credentials {
					denied[name] = struct{}{}
				}
			}
		}
	}
	return slices.Sorted(maps.Keys(denied)), nil
}
