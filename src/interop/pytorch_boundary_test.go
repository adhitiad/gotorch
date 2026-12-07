package interop

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestT116CompatibilityBoundaryMatrix(t *testing.T) {
	if err := ValidatePyTorchCompatibilityBoundaries(); err != nil {
		t.Fatalf("ValidatePyTorchCompatibilityBoundaries: %v", err)
	}
	boundaries := PyTorchCompatibilityBoundaries()
	if len(boundaries) == 0 {
		t.Fatal("compatibility boundary matrix is empty")
	}

	kinds := make(map[PyTorchCompatibilityKind]bool)
	seen := make(map[string]struct{}, len(boundaries))
	for _, entry := range boundaries {
		if err := entry.Validate(); err != nil {
			t.Fatalf("boundary %q: %v", entry.Concept, err)
		}
		if entry.SourceCompatible {
			t.Fatalf("boundary %q must not claim source-level PyTorch compatibility", entry.Concept)
		}
		if entry.CoreBinding {
			t.Fatalf("boundary %q must not claim a core Python/PyTorch runtime binding", entry.Concept)
		}
		if entry.Status == StatusSupported {
			t.Fatalf("boundary %q claims supported status beyond tested migration scope", entry.Concept)
		}
		if _, duplicate := seen[entry.Concept]; duplicate {
			t.Fatalf("duplicate boundary concept %q", entry.Concept)
		}
		seen[entry.Concept] = struct{}{}
		kinds[entry.Kind] = true
	}
	for _, kind := range []PyTorchCompatibilityKind{
		PyTorchKindArtifactMigration,
		PyTorchKindAPITranslation,
		PyTorchKindRuntimeBinding,
	} {
		if !kinds[kind] {
			t.Fatalf("compatibility kind %q is missing from boundary matrix", kind)
		}
	}
}

func TestT116NamedPyTorchAPIsAreNotSourceCompatible(t *testing.T) {
	for _, concept := range []string{
		"torch.Tensor",
		"torch.nn.Module",
		"torch.autograd",
		"torch.compile",
		"torch.distributed",
	} {
		entry, ok := LookupPyTorchCompatibilityBoundary(concept)
		if !ok {
			t.Fatalf("missing boundary for %q", concept)
		}
		if entry.Kind != PyTorchKindAPITranslation || entry.SourceCompatible || entry.CoreBinding {
			t.Fatalf("boundary for %q = %+v, want non-source-compatible API translation without core binding", concept, entry)
		}
		if entry.GoTorchEquivalent == "" || entry.Notes == "" {
			t.Fatalf("boundary for %q is incomplete: %+v", concept, entry)
		}
	}
}

func TestT116BoundaryMatrixReturnsIndependentCopies(t *testing.T) {
	first := PyTorchCompatibilityBoundaries()
	if len(first) == 0 {
		t.Fatal("boundary matrix is empty")
	}
	first[0].Concept = "mutated"
	first[0].SourceCompatible = true

	second := PyTorchCompatibilityBoundaries()
	if second[0].Concept == "mutated" || second[0].SourceCompatible {
		t.Fatal("PyTorchCompatibilityBoundaries returned mutable matrix state")
	}
	lookup, ok := LookupPyTorchCompatibilityBoundary("torch.Tensor")
	if !ok {
		t.Fatal("torch.Tensor boundary not found")
	}
	lookup.SourceCompatible = true
	again, ok := LookupPyTorchCompatibilityBoundary("torch.Tensor")
	if !ok || again.SourceCompatible {
		t.Fatal("LookupPyTorchCompatibilityBoundary returned mutable matrix state")
	}
}

func TestT116BoundaryValidationRejectsBadRows(t *testing.T) {
	valid := PyTorchCompatibilityBoundary{
		Concept:           "torch.Tensor",
		Kind:              PyTorchKindAPITranslation,
		GoTorchEquivalent: "tensor.Tensor",
		Status:            StatusExperimental,
		Notes:             "manual translation only",
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid boundary rejected: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*PyTorchCompatibilityBoundary)
	}{
		{"concept", func(b *PyTorchCompatibilityBoundary) { b.Concept = "" }},
		{"kind", func(b *PyTorchCompatibilityBoundary) { b.Kind = "runtime_magic" }},
		{"equivalent", func(b *PyTorchCompatibilityBoundary) { b.GoTorchEquivalent = "" }},
		{"status", func(b *PyTorchCompatibilityBoundary) { b.Status = 0 }},
		{"notes", func(b *PyTorchCompatibilityBoundary) { b.Notes = "" }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			entry := valid
			tc.mutate(&entry)
			if err := entry.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("invalid boundary error = %v, want ErrInvalidArgument", err)
			}
		})
	}
}

func TestT116ExternalConverterIsNotCoreBinding(t *testing.T) {
	entry, ok := LookupPyTorchCompatibilityBoundary("external_converter_process")
	if !ok {
		t.Fatal("external converter boundary not found")
	}
	if entry.Kind != PyTorchKindRuntimeBinding || entry.CoreBinding || entry.SourceCompatible {
		t.Fatalf("external converter boundary = %+v, want isolated non-core process boundary", entry)
	}

	runtimeEntry, ok := LookupPyTorchCompatibilityBoundary("python_runtime_binding")
	if !ok {
		t.Fatal("python runtime binding boundary not found")
	}
	if runtimeEntry.Status != StatusUnsupported || runtimeEntry.CoreBinding {
		t.Fatalf("python runtime binding boundary = %+v, want unsupported without core binding", runtimeEntry)
	}
}
