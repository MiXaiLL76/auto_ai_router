package models

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestRealtimeSessionLimitOverrideResolvesPrecedence(t *testing.T) {
	tests := []struct {
		name       string
		info       *TokenInfo
		wantValue  int
		configured bool
		malformed  []string
	}{
		{
			name: "no metadata",
			info: &TokenInfo{},
		},
		{
			name:       "key metadata wins",
			info:       &TokenInfo{Metadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(3)}},
			wantValue:  3,
			configured: true,
		},
		{
			name: "key wins over team and organization",
			info: &TokenInfo{
				Metadata:             map[string]interface{}{RealtimeSessionLimitMetadataField: float64(3)},
				TeamMetadata:         map[string]interface{}{RealtimeSessionLimitMetadataField: float64(7)},
				OrganizationMetadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(9)},
			},
			wantValue:  3,
			configured: true,
		},
		{
			name: "team wins over organization",
			info: &TokenInfo{
				TeamMetadata:         map[string]interface{}{RealtimeSessionLimitMetadataField: float64(7)},
				OrganizationMetadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(9)},
			},
			wantValue:  7,
			configured: true,
		},
		{
			name:       "organization applies when key and team are silent",
			info:       &TokenInfo{OrganizationMetadata: map[string]interface{}{RealtimeSessionLimitMetadataField: int(4)}},
			wantValue:  4,
			configured: true,
		},
		{
			name: "zero inherits the next level",
			info: &TokenInfo{
				Metadata:     map[string]interface{}{RealtimeSessionLimitMetadataField: float64(0)},
				TeamMetadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(2)},
			},
			wantValue:  2,
			configured: true,
		},
		{
			name:       "unlimited is minus one",
			info:       &TokenInfo{Metadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(-1)}},
			wantValue:  -1,
			configured: true,
		},
		{
			name: "malformed key falls back to team",
			info: &TokenInfo{
				Metadata:     map[string]interface{}{RealtimeSessionLimitMetadataField: "many"},
				TeamMetadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(2)},
			},
			wantValue:  2,
			configured: true,
			malformed:  []string{"key"},
		},
		{
			name:       "value below unlimited is malformed",
			info:       &TokenInfo{Metadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(-2)}},
			configured: true,
			malformed:  []string{"key"},
		},
		{
			name:       "fraction is malformed",
			info:       &TokenInfo{Metadata: map[string]interface{}{RealtimeSessionLimitMetadataField: 1.5}},
			configured: true,
			malformed:  []string{"key"},
		},
		{
			name:       "absurdly large value is malformed",
			info:       &TokenInfo{Metadata: map[string]interface{}{RealtimeSessionLimitMetadataField: float64(maxCredentialOverrideValue + 1)}},
			configured: true,
			malformed:  []string{"key"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.info.RealtimeSessionLimitOverride()
			assert.Equal(t, tt.configured, got.Configured)
			assert.Equal(t, tt.wantValue, got.Value)
			assert.Equal(t, tt.malformed, got.Malformed)
		})
	}

	var nilInfo *TokenInfo
	assert.False(t, nilInfo.RealtimeSessionLimitOverride().Configured)
}
