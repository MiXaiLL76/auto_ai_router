package scope

import "testing"

func TestWithCredentialOverridesKeepsLevelsApart(t *testing.T) {
	c := PublicContext().WithCredentialOverrides(
		map[string]int{"a": 1}, map[string]int{"b": 2},
		[]string{"key"}, []string{"team"},
	)
	if got, ok := c.CredentialPriorityFor("a"); !ok || got != 1 {
		t.Fatalf("priority override missing: %d %v", got, ok)
	}
	if got, ok := c.CredentialWeightFor("b"); !ok || got != 2 {
		t.Fatalf("weight override missing: %d %v", got, ok)
	}
	if p := c.CredentialPriorityMalformed(); len(p) != 1 || p[0] != "key" {
		t.Fatalf("priority malformed = %v", p)
	}
	if w := c.CredentialWeightMalformed(); len(w) != 1 || w[0] != "team" {
		t.Fatalf("weight malformed = %v", w)
	}
	// Overrides are preferences, not restrictions: nothing is narrowed.
	if c.HasCredentialRestriction() {
		t.Fatalf("overrides must not count as a credential restriction")
	}
	if !c.HasCredentialOverrides() {
		t.Fatalf("overrides must be reported as present")
	}
}
