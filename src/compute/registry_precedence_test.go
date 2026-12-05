package compute

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

type precedenceFakeBackend struct {
	name      string
	kind      BackendKind
	supported bool
	executed  *[]string
}

func (f precedenceFakeBackend) Name() string      { return f.name }
func (f precedenceFakeBackend) Kind() BackendKind { return f.kind }
func (f precedenceFakeBackend) Supports(KernelSpec, Invocation) bool {
	return f.supported
}
func (f precedenceFakeBackend) Execute(_ context.Context, _ KernelSpec, _ Invocation) error {
	if f.executed != nil {
		*f.executed = append(*f.executed, f.name)
	}
	return nil
}

func precedenceTestCall(t *testing.T) (KernelSpec, Invocation) {
	t.Helper()
	arg := typedFloatArg(t, dtype.Float32, []float64{1, 2})
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	return spec, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{arg}}
}

func TestRegistryKernelPrecedenceOrder(t *testing.T) {
	var executed []string
	reg := NewRegistry()
	ref := precedenceFakeBackend{name: "fake-reference", kind: BackendReference, supported: true, executed: &executed}
	simd := precedenceFakeBackend{name: "fake-simd", kind: BackendSIMD, supported: true, executed: &executed}
	blas := precedenceFakeBackend{name: "fake-blas", kind: BackendBLAS, supported: true, executed: &executed}
	// Registration order is deliberately not precedence order.
	if err := reg.RegisterKernel(KernelIdentity{Name: ref.name, Version: 1, Backend: BackendReference, Precedence: KernelPrecedenceReference}, ref); err != nil {
		t.Fatalf("RegisterKernel reference: %v", err)
	}
	if err := reg.RegisterKernel(KernelIdentity{Name: simd.name, Version: 2, Backend: BackendSIMD, Precedence: KernelPrecedenceSIMD}, simd); err != nil {
		t.Fatalf("RegisterKernel simd: %v", err)
	}
	if err := reg.RegisterKernel(KernelIdentity{Name: blas.name, Version: 1, Backend: BackendBLAS, Precedence: KernelPrecedenceOpenBLAS}, blas); err != nil {
		t.Fatalf("RegisterKernel blas: %v", err)
	}

	kernels := reg.Kernels()
	wantOrder := []string{"fake-blas", "fake-simd", "fake-reference"}
	if len(kernels) != len(wantOrder) {
		t.Fatalf("Kernels = %+v, want %d entries", kernels, len(wantOrder))
	}
	for i, want := range wantOrder {
		if kernels[i].Name != want {
			t.Fatalf("Kernels()[%d] = %s, want %s (full %+v)", i, kernels[i].Name, want, kernels)
		}
	}
	if identity, ok := reg.IdentityOf("fake-simd"); !ok || identity.Version != 2 || identity.Precedence != KernelPrecedenceSIMD {
		t.Fatalf("IdentityOf simd = %+v ok=%v, want version 2 precedence %d", identity, ok, KernelPrecedenceSIMD)
	}

	spec, call := precedenceTestCall(t)
	backend, err := reg.Select(spec, call)
	if err != nil {
		t.Fatalf("Select: %v", err)
	}
	if backend.Name() != "fake-blas" {
		t.Fatalf("selected = %s, want fake-blas (lowest precedence value)", backend.Name())
	}
	names := reg.Backends()
	if len(names) != 3 || names[0] != "fake-blas" || names[2] != "fake-reference" {
		t.Fatalf("Backends = %v, want precedence order", names)
	}
}

func TestRegistryRegisterKernelValidation(t *testing.T) {
	var executed []string
	reg := NewRegistry()
	fake := precedenceFakeBackend{name: "fake", kind: BackendReference, supported: true, executed: &executed}
	valid := KernelIdentity{Name: "fake", Version: 1, Backend: BackendReference, Precedence: 10}
	if err := reg.RegisterKernel(valid, fake); err != nil {
		t.Fatalf("RegisterKernel valid: %v", err)
	}
	if err := reg.RegisterKernel(valid, fake); err == nil {
		t.Fatal("duplicate kernel name should fail")
	}
	badVersion := valid
	badVersion.Name = "fake2"
	badVersion.Version = 0
	if err := reg.RegisterKernel(badVersion, precedenceFakeBackend{name: "fake2", kind: BackendReference, supported: true, executed: &executed}); err == nil {
		t.Fatal("version 0 should fail")
	}
	mismatch := KernelIdentity{Name: "fake3", Version: 1, Backend: BackendSIMD, Precedence: 10}
	if err := reg.RegisterKernel(mismatch, precedenceFakeBackend{name: "fake3", kind: BackendReference, supported: true, executed: &executed}); err == nil {
		t.Fatal("kind mismatch should fail")
	}
	negative := valid
	negative.Name = "fake4"
	negative.Precedence = -1
	if err := reg.RegisterKernel(negative, precedenceFakeBackend{name: "fake4", kind: BackendReference, supported: true, executed: &executed}); err == nil {
		t.Fatal("negative precedence should fail")
	}
}

func TestRegistryLegacyRegisterAutoPrecedence(t *testing.T) {
	var executed []string
	reg := NewRegistry()
	first := precedenceFakeBackend{name: "first", kind: BackendSIMD, supported: true, executed: &executed}
	second := precedenceFakeBackend{name: "second", kind: BackendReference, supported: true, executed: &executed}
	if err := reg.Register(first); err != nil {
		t.Fatalf("Register first: %v", err)
	}
	if err := reg.Register(second); err != nil {
		t.Fatalf("Register second: %v", err)
	}
	kernels := reg.Kernels()
	if len(kernels) != 2 || kernels[0].Name != "first" || kernels[1].Name != "second" {
		t.Fatalf("auto-precedence order = %+v, want registration order", kernels)
	}
	if kernels[0].Precedence != 10 || kernels[1].Precedence != 20 || kernels[0].Version != 1 {
		t.Fatalf("auto identities = %+v, want precedence 10/20 version 1", kernels)
	}
}

func TestExecuteWithBackendPreference(t *testing.T) {
	var executed []string
	reg := NewRegistry()
	blas := precedenceFakeBackend{name: "pref-blas", kind: BackendBLAS, supported: true, executed: &executed}
	ref := precedenceFakeBackend{name: "pref-ref", kind: BackendReference, supported: true, executed: &executed}
	if err := reg.RegisterKernel(KernelIdentity{Name: blas.name, Version: 1, Backend: BackendBLAS, Precedence: KernelPrecedenceOpenBLAS}, blas); err != nil {
		t.Fatalf("RegisterKernel blas: %v", err)
	}
	if err := reg.RegisterKernel(KernelIdentity{Name: ref.name, Version: 1, Backend: BackendReference, Precedence: KernelPrecedenceReference}, ref); err != nil {
		t.Fatalf("RegisterKernel ref: %v", err)
	}
	spec, call := precedenceTestCall(t)
	if err := reg.ExecuteWithBackendPreference(context.Background(), BackendReference, spec, call); err != nil {
		t.Fatalf("ExecuteWithBackendPreference: %v", err)
	}
	if len(executed) != 1 || executed[0] != "pref-ref" {
		t.Fatalf("executed = %v, want [pref-ref]", executed)
	}
	executed = nil
	if err := reg.Execute(context.Background(), spec, call); err != nil {
		t.Fatalf("Execute default: %v", err)
	}
	if len(executed) != 1 || executed[0] != "pref-blas" {
		t.Fatalf("default executed = %v, want [pref-blas]", executed)
	}

	decision, err := reg.ExplainWithBackendPreference(BackendReference, spec, call)
	if err != nil {
		t.Fatalf("ExplainWithBackendPreference: %v", err)
	}
	if decision.Selected != "pref-ref" {
		t.Fatalf("preferred explanation selected = %s, want pref-ref", decision.Selected)
	}
	decision, err = reg.Explain(spec, call)
	if err != nil {
		t.Fatalf("Explain: %v", err)
	}
	if decision.Selected != "pref-blas" {
		t.Fatalf("default explanation selected = %s, want pref-blas", decision.Selected)
	}
}
