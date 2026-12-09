package polyglot_test

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/polyglot"
)

func TestResponsibilityMatrixIsValid(t *testing.T) {
	entries := polyglot.Responsibilities()
	if err := polyglot.ValidateResponsibilities(entries); err != nil {
		t.Fatalf("shipped matrix must validate: %v", err)
	}
	if len(entries) < 8 {
		t.Fatalf("matrix must cover the core areas, got %d entries", len(entries))
	}
	for _, entry := range entries {
		if entry.GoCore.Level != polyglot.IntegrationRequired {
			t.Errorf("area %s: Go role must be required in the shipped matrix, got %q", entry.Area, entry.GoCore.Level)
		}
		if entry.PythonTooling.Level == polyglot.IntegrationRequired || entry.RustAdapter.Level == polyglot.IntegrationRequired {
			t.Errorf("area %s: external language must never be required", entry.Area)
		}
	}
}

func TestResponsibilityLookup(t *testing.T) {
	kernels, ok := polyglot.LookupResponsibility("compute_kernels")
	if !ok {
		t.Fatal("compute_kernels area must exist")
	}
	if kernels.GoCore.Level != polyglot.IntegrationRequired {
		t.Errorf("compute_kernels Go level = %q, want required (Pure Go reference)", kernels.GoCore.Level)
	}
	if kernels.RustAdapter.Level != polyglot.IntegrationExperimental {
		t.Errorf("compute_kernels Rust level = %q, want experimental", kernels.RustAdapter.Level)
	}
	if kernels.PythonTooling.Level != polyglot.IntegrationUnsupported {
		t.Errorf("compute_kernels Python level = %q, want unsupported", kernels.PythonTooling.Level)
	}

	datasets, ok := polyglot.LookupResponsibility("dataset_preparation")
	if !ok {
		t.Fatal("dataset_preparation area must exist")
	}
	if datasets.PythonTooling.Level != polyglot.IntegrationOptional {
		t.Errorf("dataset_preparation Python level = %q, want optional", datasets.PythonTooling.Level)
	}

	inference, ok := polyglot.LookupResponsibility("model_loading_and_inference")
	if !ok {
		t.Fatal("model_loading_and_inference area must exist")
	}
	if inference.PythonTooling.Level != polyglot.IntegrationUnsupported {
		t.Errorf("inference Python level = %q, want unsupported (no Python at inference time)", inference.PythonTooling.Level)
	}

	if _, ok := polyglot.LookupResponsibility("does_not_exist"); ok {
		t.Error("unknown area must not be found")
	}
}

func TestResponsibilitiesReturnsCopy(t *testing.T) {
	entries := polyglot.Responsibilities()
	entries[0].Area = "mutated"
	entries[0].GoCore.Level = polyglot.IntegrationUnsupported
	fresh, ok := polyglot.LookupResponsibility("tensor_semantics")
	if !ok {
		t.Fatal("tensor_semantics must survive caller mutation of a returned copy")
	}
	if fresh.GoCore.Level != polyglot.IntegrationRequired {
		t.Errorf("matrix leaked caller mutation: Go level = %q", fresh.GoCore.Level)
	}
}

func TestResponsibilityEntryRejectsGuaranteeViolations(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*polyglot.ResponsibilityEntry)
	}{
		{"python required", func(e *polyglot.ResponsibilityEntry) { e.PythonTooling.Level = polyglot.IntegrationRequired }},
		{"rust required", func(e *polyglot.ResponsibilityEntry) { e.RustAdapter.Level = polyglot.IntegrationRequired }},
		{"go unsupported", func(e *polyglot.ResponsibilityEntry) { e.GoCore.Level = polyglot.IntegrationUnsupported }},
		{"empty responsibility", func(e *polyglot.ResponsibilityEntry) { e.GoCore.Responsibility = "" }},
		{"untrimmed responsibility", func(e *polyglot.ResponsibilityEntry) { e.RustAdapter.Responsibility = " adapter " }},
		{"unknown level", func(e *polyglot.ResponsibilityEntry) { e.PythonTooling.Level = "mandatory" }},
		{"invalid area token", func(e *polyglot.ResponsibilityEntry) { e.Area = "Not A Token" }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			entry := validEntry()
			tc.mutate(&entry)
			if err := entry.Validate(); err == nil {
				t.Fatalf("entry with %s must be rejected", tc.name)
			}
		})
	}
}

func TestValidateResponsibilitiesRejectsEmptyAndDuplicate(t *testing.T) {
	if err := polyglot.ValidateResponsibilities(nil); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("empty matrix error = %v, want ErrInvalidState", err)
	}
	entry := validEntry()
	err := polyglot.ValidateResponsibilities([]polyglot.ResponsibilityEntry{entry, entry})
	if err == nil {
		t.Fatal("duplicate areas must be rejected")
	}
}

func TestEnumValidation(t *testing.T) {
	for _, language := range []polyglot.Language{polyglot.LanguageGo, polyglot.LanguagePython, polyglot.LanguageRust} {
		if err := language.Validate(); err != nil {
			t.Errorf("language %q must validate: %v", language, err)
		}
	}
	if err := polyglot.Language("c").Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Errorf("unknown language error = %v, want ErrInvalidArgument", err)
	}
	for _, level := range []polyglot.IntegrationLevel{
		polyglot.IntegrationRequired, polyglot.IntegrationOptional,
		polyglot.IntegrationExperimental, polyglot.IntegrationUnsupported,
	} {
		if err := level.Validate(); err != nil {
			t.Errorf("level %q must validate: %v", level, err)
		}
	}
	if err := polyglot.IntegrationLevel("supported").Validate(); err == nil {
		t.Error("integration level must be a closed set distinct from support status")
	}
	if err := polyglot.FallbackFailClosed.Validate(); err != nil {
		t.Errorf("fail-closed fallback must validate: %v", err)
	}
	if err := polyglot.FallbackMode("retry").Validate(); err == nil {
		t.Error("unknown fallback mode must be rejected")
	}
}
