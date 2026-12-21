package models

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func overridesMetadata(value interface{}) map[string]interface{} {
	return map[string]interface{}{CredentialPriorityMetadataField: value}
}

func weightMetadata(value interface{}) map[string]interface{} {
	return map[string]interface{}{CredentialWeightMetadataField: value}
}

func TestCredentialPriorityOverrides(t *testing.T) {
	t.Run("nil token", func(t *testing.T) {
		got := (*TokenInfo)(nil).CredentialPriorityOverrides()
		assert.False(t, got.Configured)
		assert.Empty(t, got.Values)
	})

	t.Run("missing field leaves no override", func(t *testing.T) {
		got := (&TokenInfo{Metadata: map[string]interface{}{"air_scopes": []string{"x"}}}).CredentialPriorityOverrides()
		assert.False(t, got.Configured)
		assert.Empty(t, got.Values)
	})

	t.Run("key level overrides are read and lowercased", func(t *testing.T) {
		got := (&TokenInfo{Metadata: overridesMetadata([]interface{}{})}).CredentialPriorityOverrides()
		assert.True(t, got.Configured)
		assert.Empty(t, got.Values)

		got = (&TokenInfo{Metadata: overridesMetadata(map[string]interface{}{
			"OpenAI-1": float64(10),
			"gemini-2": float64(20),
		})}).CredentialPriorityOverrides()
		require.True(t, got.Configured)
		assert.Equal(t, map[string]int{"openai-1": 10, "gemini-2": 20}, got.Values)
	})

	t.Run("precedence is key over team over organization", func(t *testing.T) {
		info := &TokenInfo{
			Metadata: map[string]interface{}{
				CredentialPriorityMetadataField: map[string]interface{}{"shared": float64(1)},
			},
			TeamMetadata: map[string]interface{}{
				CredentialPriorityMetadataField: map[string]interface{}{
					"shared": float64(2),
					"team-1": float64(5),
				},
			},
			OrganizationMetadata: map[string]interface{}{
				CredentialPriorityMetadataField: map[string]interface{}{
					"shared": float64(3),
					"team-1": float64(6),
					"org-1":  float64(7),
				},
			},
		}
		got := info.CredentialPriorityOverrides()
		require.True(t, got.Configured)
		assert.Equal(t, map[string]int{"shared": 1, "team-1": 5, "org-1": 7}, got.Values)
		assert.Empty(t, got.Malformed)
	})

	t.Run("an explicit zero priority is a real override", func(t *testing.T) {
		info := &TokenInfo{Metadata: overridesMetadata(map[string]interface{}{"cred": float64(0)})}
		got := info.CredentialPriorityOverrides()
		value, ok := got.Lookup("CRED")
		require.True(t, ok)
		assert.Equal(t, 0, value)
	})

	t.Run("bad entries are dropped, rest kept, level reported", func(t *testing.T) {
		info := &TokenInfo{Metadata: overridesMetadata(map[string]interface{}{
			"good":    float64(5),
			"":        float64(1),
			" spaced": float64(2),
			"frac":    1.5,
			"text":    "10",
			"null":    nil,
			"bool":    true,
			"neg":     float64(-1),
		})}
		got := info.CredentialPriorityOverrides()
		require.True(t, got.Configured)
		assert.Equal(t, map[string]int{"good": 5}, got.Values)
		assert.Equal(t, []string{"key"}, got.Malformed)
	})

	t.Run("malformed top-level value is reported and contributes nothing", func(t *testing.T) {
		for _, value := range []interface{}{42, "x", true, []interface{}{"a"}, map[string]interface{}{"a": 1.5}} {
			info := &TokenInfo{Metadata: overridesMetadata(value)}
			got := info.CredentialPriorityOverrides()
			assert.True(t, got.Configured, "value %#v", value)
			assert.Empty(t, got.Values, "value %#v", value)
			assert.NotEmpty(t, got.Malformed, "value %#v", value)
		}
		info := &TokenInfo{Metadata: overridesMetadata(42), TeamMetadata: weightMetadata(7)}
		got := info.CredentialPriorityOverrides()
		assert.Equal(t, []string{"key"}, got.Malformed)
		assert.True(t, info.CredentialWeightOverrides().Configured)
		assert.Empty(t, info.CredentialWeightOverrides().Values)
		assert.Equal(t, []string{"team"}, info.CredentialWeightOverrides().Malformed)
	})

	t.Run("go int maps are accepted", func(t *testing.T) {
		info := &TokenInfo{Metadata: overridesMetadata(map[string]int{"a": 3})}
		got := info.CredentialPriorityOverrides()
		assert.Equal(t, map[string]int{"a": 3}, got.Values)
		assert.Empty(t, got.Malformed)
	})
}

func TestCredentialWeightOverrides(t *testing.T) {
	t.Run("weights must be positive", func(t *testing.T) {
		info := &TokenInfo{Metadata: weightMetadata(map[string]interface{}{
			"good": float64(3),
			"zero": float64(0),
			"neg":  float64(-2),
		})}
		got := info.CredentialWeightOverrides()
		require.True(t, got.Configured)
		assert.Equal(t, map[string]int{"good": 3}, got.Values)
		assert.Equal(t, []string{"key"}, got.Malformed)
	})

	t.Run("levels combine independently per field", func(t *testing.T) {
		info := &TokenInfo{
			Metadata:             map[string]interface{}{CredentialWeightMetadataField: map[string]interface{}{"a": float64(1)}},
			TeamMetadata:         map[string]interface{}{CredentialWeightMetadataField: map[string]interface{}{"b": float64(2)}},
			OrganizationMetadata: map[string]interface{}{CredentialWeightMetadataField: map[string]interface{}{"a": float64(9), "c": float64(3)}},
		}
		got := info.CredentialWeightOverrides()
		assert.Equal(t, map[string]int{"a": 1, "b": 2, "c": 3}, got.Values)
	})

	t.Run("no metadata at all", func(t *testing.T) {
		got := (&TokenInfo{}).CredentialWeightOverrides()
		assert.False(t, got.Configured)
		assert.Empty(t, got.Values)
	})
}

// A JSON number beyond 2^53 has already lost precision when decoded as float64;
// accepting it would silently move a credential to a neighbouring priority group.
func TestCredentialOverridesRejectImpreciseAndOversizedValues(t *testing.T) {
	t.Run("float64 beyond exact integer range is not an integer", func(t *testing.T) {
		_, ok := metadataInt(float64(1 << 53))
		assert.True(t, ok, "2^53 is still exact")
		_, ok = metadataInt(float64(1<<53) + 2)
		assert.False(t, ok, "beyond 2^53 a float64 no longer names an integer exactly")
		_, ok = metadataInt(float64(1e300))
		assert.False(t, ok)
		_, ok = metadataInt(math.NaN())
		assert.False(t, ok)

		info := &TokenInfo{Metadata: overridesMetadata(map[string]interface{}{"huge": float64(1e300)})}
		got := info.CredentialPriorityOverrides()
		assert.Empty(t, got.Values)
		assert.Equal(t, []string{"key"}, got.Malformed)
	})

	t.Run("int64 beyond the int range is dropped", func(t *testing.T) {
		info := &TokenInfo{Metadata: overridesMetadata(map[string]interface{}{"big": int64(math.MaxInt64)})}
		got := info.CredentialPriorityOverrides()
		assert.Empty(t, got.Values)
		assert.Equal(t, []string{"key"}, got.Malformed)
	})

	t.Run("a weight above the cap is dropped and the level reported", func(t *testing.T) {
		info := &TokenInfo{Metadata: weightMetadata(map[string]interface{}{
			"ok":  float64(1000),
			"big": float64(maxCredentialOverrideValue + 1),
		})}
		got := info.CredentialWeightOverrides()
		assert.Equal(t, map[string]int{"ok": 1000}, got.Values)
		assert.Equal(t, []string{"key"}, got.Malformed)
	})

	t.Run("names differing only by case resolve deterministically to nothing", func(t *testing.T) {
		for i := 0; i < 20; i++ {
			info := &TokenInfo{Metadata: overridesMetadata(map[string]interface{}{
				"OpenAI": float64(1),
				"openai": float64(10),
			})}
			got := info.CredentialPriorityOverrides()
			assert.Empty(t, got.Values, "a conflicting pair must never be picked by map order")
			assert.Equal(t, []string{"key"}, got.Malformed)
		}
	})
}
