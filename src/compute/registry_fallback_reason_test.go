package compute

import (
	"context"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// reasonFakeBackend is a fake backend that implements SupportsReason so the
// registry exercises the descriptive-reason path (not just Supports).
type reasonFakeBackend struct {
	name      string
	kind      BackendKind
	supported bool
	reason    string
	executed  *[]string
}

func (f reasonFakeBackend) Name() string      { return f.name }
func (f reasonFakeBackend) Kind() BackendKind { return f.kind }
func (f reasonFakeBackend) Supports(_ KernelSpec, _ Invocation) bool {
	return f.supported
}
func (f reasonFakeBackend) SupportsReason(_ KernelSpec, _ Invocation) (bool, string) {
	return f.supported, f.reason
}
func (f reasonFakeBackend) Execute(_ context.Context, _ KernelSpec, _ Invocation) error {
	if f.executed != nil {
		*f.executed = append(*f.executed, f.name)
	}
	return nil
}

func reasonTestCall(t *testing.T) (KernelSpec, Invocation) {
	t.Helper()
	arg := typedFloatArg(t, dtype.Float32, []float64{1, 2})
	out := diagArg(t, dtype.Float32, 2)
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	return spec, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{out}}
}

// TestDispatchCandidateReasonDescriptive verifies candidate Reason is
// descriptive (not merely "supported"/"unsupported") when a backend
// implements SupportsReason, and that FallbackReason is populated when
// falling back to a lower-precedence backend.
func TestDispatchCandidateReasonDescriptive(t *testing.T) {
	spec, call := reasonTestCall(t)

	// Higher-precedence backend fails with a descriptive reason.
	failing := reasonFakeBackend{name: "failing-simd", kind: BackendSIMD, supported: false, reason: "below simdMinElements threshold (32)"}
	// Lower-precedence backend succeeds.
	ok := reasonFakeBackend{name: "ok-ref", kind: BackendReference, supported: true, reason: "supported"}
	reg := NewRegistry()
	if err := reg.RegisterKernel(KernelIdentity{Name: failing.name, Version: 1, Backend: BackendSIMD, Precedence: KernelPrecedenceSIMD}, failing); err != nil {
		t.Fatalf("RegisterKernel failing: %v", err)
	}
	if err := reg.RegisterKernel(KernelIdentity{Name: ok.name, Version: 1, Backend: BackendReference, Precedence: KernelPrecedenceReference}, ok); err != nil {
		t.Fatalf("RegisterKernel ok: %v", err)
	}

	decision, err := reg.Explain(spec, call)
	if err != nil {
		t.Fatalf("Explain: %v", err)
	}
	if decision.Kind != BackendReference || decision.Selected != ok.name {
		t.Fatalf("expected ok-ref fallback, got %v/%v", decision.Kind, decision.Selected)
	}
	if !decision.Fallback {
		t.Fatal("expected Fallback=true")
	}
	if decision.FallbackReason == "" {
		t.Fatal("expected non-empty FallbackReason")
	}
	if !strings.Contains(decision.FallbackReason, "below simdMinElements threshold (32)") {
		t.Fatalf("FallbackReason should cite the SIMD failure reason: %q", decision.FallbackReason)
	}
	if !strings.Contains(decision.FallbackReason, "fell back to Reference") {
		t.Fatalf("FallbackReason should mention Reference fallback: %q", decision.FallbackReason)
	}

	// The failing candidate's Reason should be descriptive.
	var found bool
	for _, c := range decision.Candidates {
		if c.Name == failing.name {
			found = true
			if c.Reason != "below simdMinElements threshold (32)" {
				t.Fatalf("candidate Reason = %q, want descriptive reason", c.Reason)
			}
		}
	}
	if !found {
		t.Fatal("failing candidate missing from decision.Candidates")
	}
}

// TestDispatchNoFallbackWhenFirstSupports verifies Fallback is false and
// FallbackReason is empty when the first (preferred) backend supports.
func TestDispatchNoFallbackWhenFirstSupports(t *testing.T) {
	spec, call := reasonTestCall(t)
	first := reasonFakeBackend{name: "first-simd", kind: BackendSIMD, supported: true, reason: "supported"}
	reg := NewRegistry()
	if err := reg.RegisterKernel(KernelIdentity{Name: first.name, Version: 1, Backend: BackendSIMD, Precedence: KernelPrecedenceSIMD}, first); err != nil {
		t.Fatalf("RegisterKernel: %v", err)
	}
	ref := NewReferenceCPUBackend()
	if err := reg.RegisterKernel(KernelIdentity{Name: ref.Name(), Version: 1, Backend: ref.Kind(), Precedence: KernelPrecedenceReference}, ref); err != nil {
		t.Fatalf("RegisterKernel reference: %v", err)
	}

	decision, err := reg.Explain(spec, call)
	if err != nil {
		t.Fatalf("Explain: %v", err)
	}
	if decision.Kind != BackendSIMD || decision.Selected != first.name {
		t.Fatalf("expected SIMD selected, got %v/%v", decision.Kind, decision.Selected)
	}
	if decision.Fallback {
		t.Fatal("expected Fallback=false when first backend supports")
	}
	if decision.FallbackReason != "" {
		t.Fatalf("expected empty FallbackReason, got %q", decision.FallbackReason)
	}
}

// TestSIMDAvailableConsistency verifies SIMDAvailable() agrees with
// NewSIMDCPUBackend() (nil when unavailable).
func TestSIMDAvailableConsistency(t *testing.T) {
	want := NewSIMDCPUBackend() != nil
	if got := SIMDAvailable(); got != want {
		t.Fatalf("SIMDAvailable() = %v, want %v (NewSIMDCPUBackend() != nil)", got, want)
	}
}

// Compile-time guard: reasonFakeBackend must implement Backend and
// supportsReasoner.
var _ Backend = reasonFakeBackend{}
var _ supportsReasoner = reasonFakeBackend{}
