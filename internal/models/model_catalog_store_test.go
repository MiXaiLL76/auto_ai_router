package models

import (
	"reflect"
	"testing"
)

func TestModelCatalogStore_EmptyBeforeReplace(t *testing.T) {
	s := NewModelCatalogStore()
	got := s.Current()
	if got.Version != "" || len(got.ModelAlias) != 0 || len(got.ClientModelIDs) != 0 {
		t.Fatalf("expected a zero-value catalog, got %+v", got)
	}
}

func TestModelCatalogStore_Replace(t *testing.T) {
	s := NewModelCatalogStore()
	catalog := ModelCatalog{
		Version:            "v1",
		ModelAlias:         map[string]string{"gpt-4": "openai/gpt-4"},
		AcceptedModelAlias: map[string]string{"gpt4": "gpt-4"},
		ClientModelIDs:     []string{"gpt-4"},
	}
	s.Replace(catalog)

	got := s.Current()
	if !reflect.DeepEqual(got, catalog) {
		t.Fatalf("expected %+v, got %+v", catalog, got)
	}
}

// A sync that finds nothing usable must not call Replace at all (the
// caller's job): the store has no "skip this cycle" input of its own, so
// the previous version must simply still be there if Replace isn't called.
func TestModelCatalogStore_NotCallingReplaceKeepsPreviousVersion(t *testing.T) {
	s := NewModelCatalogStore()
	s.Replace(ModelCatalog{Version: "v1"})
	// Simulates a sync cycle that found no usable catalog version: the
	// caller simply does not call Replace.
	got := s.Current()
	if got.Version != "v1" {
		t.Fatalf("expected the catalog to still be v1, got %+v", got)
	}
}
