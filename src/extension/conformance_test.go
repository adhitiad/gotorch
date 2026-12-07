package extension

import (
	"errors"
	"testing"
)

type confExt struct{ d Descriptor }

func (e confExt) Descriptor() Descriptor { return e.d }

func validDescriptor(name string, caps ...Capability) Descriptor {
	if len(caps) == 0 {
		caps = []Capability{CapabilityDiagnostics}
	}
	return Descriptor{Name: name, Version: "0.1.0", APIVersion: APIVersion, Capabilities: caps, Description: "conformance extension"}
}

func TestConformanceRejectsIncompatibleAPIVersion(t *testing.T) {
	r := NewRegistry()
	d := validDescriptor("demo")
	d.APIVersion = APIVersion + 1
	err := r.Register(confExt{d: d})
	if !errors.Is(err, ErrIncompatibleAPI) {
		t.Fatalf("err=%v want ErrIncompatibleAPI", err)
	}
}

func TestConformanceRejectsUndeclaredCapabilityAndDuplicate(t *testing.T) {
	r := NewRegistry()
	if err := r.Register(confExt{d: validDescriptor("demo", CapabilityDiagnostics)}); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Resolve("demo", CapabilityBackend); !errors.Is(err, ErrCapabilityNotDeclared) {
		t.Fatalf("expected undeclared capability error")
	}
	if err := r.Register(confExt{d: validDescriptor("demo", CapabilityBackend)}); err == nil {
		t.Fatal("expected duplicate registration error")
	}
}

func TestConformanceRejectsInvalidDescriptor(t *testing.T) {
	bad := []Descriptor{
		{Name: "Bad", Version: "0.1.0", APIVersion: APIVersion, Capabilities: []Capability{CapabilityDiagnostics}, Description: "x"},
		{Name: "demo", Version: "01.0.0", APIVersion: APIVersion, Capabilities: []Capability{CapabilityDiagnostics}, Description: "x"},
		{Name: "demo", Version: "0.1.0", APIVersion: APIVersion, Capabilities: []Capability{"bogus"}, Description: "x"},
		{Name: "demo", Version: "0.1.0", APIVersion: APIVersion, Capabilities: []Capability{CapabilityDiagnostics, CapabilityDiagnostics}, Description: "x"},
		{Name: "demo", Version: "0.1.0", APIVersion: APIVersion, Capabilities: []Capability{CapabilityDiagnostics}, Description: "x", Metadata: map[string]string{"api_key": "secret"}},
	}
	for i, d := range bad {
		if err := d.Validate(); err == nil {
			t.Fatalf("case %d expected validation error: %+v", i, d)
		}
	}
}

func TestConformanceDescriptorCopyIsIsolated(t *testing.T) {
	r := NewRegistry()
	d := validDescriptor("demo", CapabilityOperator)
	d.Metadata = map[string]string{"owner": "core"}
	if err := r.Register(confExt{d: d}); err != nil {
		t.Fatal(err)
	}
	descs := r.Descriptors()
	if len(descs) != 1 {
		t.Fatalf("descriptors=%d", len(descs))
	}
	descs[0].Metadata["owner"] = "mutated"
	descs[0].Capabilities[0] = CapabilityBackend
	got, ok := r.Lookup("demo")
	if !ok {
		t.Fatal("missing")
	}
	gotDesc := got.Descriptor()
	if gotDesc.Metadata["owner"] != "core" || gotDesc.Capabilities[0] != CapabilityOperator {
		t.Fatalf("registry descriptor mutated: %+v", gotDesc)
	}
	descs2 := r.Descriptors()
	if descs2[0].Metadata["owner"] != "core" {
		t.Fatalf("descriptors copy mutated: %+v", descs2[0])
	}
}
