package hub

import "testing"

func TestRevisionIDValidate(t *testing.T) {
	if err := RevisionID("v1.2.3").Validate(); err != nil {
		t.Fatal(err)
	}
	if err := RevisionID("").Validate(); err == nil {
		t.Fatal("expected error")
	}
	if err := RevisionID("latest").Validate(); err == nil {
		t.Fatal("mutable ref must be rejected")
	}
}

func TestArtifactRefValidate(t *testing.T) {
	if err := (ArtifactRef{Provider: "local", Model: "demo", Revision: "r1"}).Validate(); err != nil {
		t.Fatal(err)
	}
	if err := (ArtifactRef{}).Validate(); err == nil {
		t.Fatal("expected error")
	}
}
