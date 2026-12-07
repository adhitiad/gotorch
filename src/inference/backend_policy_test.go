package inference

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

type fakeBackendKind struct {
	kind compute.BackendKind
	name string
}

func (f fakeBackendKind) Name() string                                         { return f.name }
func (f fakeBackendKind) Kind() compute.BackendKind                            { return f.kind }
func (f fakeBackendKind) Supports(compute.KernelSpec, compute.Invocation) bool { return true }
func (f fakeBackendKind) Execute(context.Context, compute.KernelSpec, compute.Invocation) error {
	return nil
}

func TestResolveBackend(t *testing.T) {
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	simd := fakeBackendKind{kind: compute.BackendSIMD, name: "simd"}
	b, d, err := ResolveBackend(BackendPolicy{Preferred: compute.BackendSIMD, AllowFallback: true}, []compute.Backend{ref, simd})
	if err != nil || b.Kind() != compute.BackendSIMD || d.Fallback {
		t.Fatalf("got kind=%v decision=%+v err=%v", b.Kind(), d, err)
	}
	b, d, err = ResolveBackend(BackendPolicy{Preferred: compute.BackendBLAS, AllowFallback: true}, []compute.Backend{ref})
	if err != nil || b.Kind() != compute.BackendReference || !d.Fallback {
		t.Fatalf("fallback got kind=%v decision=%+v err=%v", b.Kind(), d, err)
	}
	_, _, err = ResolveBackend(BackendPolicy{Preferred: compute.BackendBLAS, AllowFallback: false}, []compute.Backend{ref})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestClassifyBackendSeparatesExecutionClasses(t *testing.T) {
	cases := []struct {
		name        string
		backend     compute.Backend
		wantClass   ExecutionClass
		accelerated bool
	}{
		{"reference", fakeBackendKind{kind: compute.BackendReference, name: "ref"}, ExecutionClassCPUReference, false},
		{"simd", fakeBackendKind{kind: compute.BackendSIMD, name: "simd"}, ExecutionClassCPUSIMD, false},
		{"blas", fakeBackendKind{kind: compute.BackendBLAS, name: "openblas-cpu"}, ExecutionClassCPUBLAS, false},
		{"gpu reference", fakeBackendKind{kind: compute.BackendBLAS + 1, name: "gpu-reference"}, ExecutionClassGPUReference, false},
		{"real device", fakeBackendKind{kind: compute.BackendBLAS + 1, name: "cuda-exec"}, ExecutionClassRealDevice, true},
		{"unknown", fakeBackendKind{kind: compute.BackendBLAS + 1, name: "mystery"}, ExecutionClassUnknown, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ClassifyBackend(tc.backend)
			if got.Class != tc.wantClass || got.HardwareAccelerated != tc.accelerated {
				t.Fatalf("got %+v, want class=%s accelerated=%t", got, tc.wantClass, tc.accelerated)
			}
		})
	}
	if got := ClassifyBackend(nil); got.Class != ExecutionClassUnknown {
		t.Fatalf("nil backend class = %s", got.Class)
	}
}

func TestResolveBackendNoCandidatesAndNilEntries(t *testing.T) {
	if _, _, err := ResolveBackend(BackendPolicy{}, nil); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("err = %v, want ErrUnsupportedBackend", err)
	}
	ref := fakeBackendKind{kind: compute.BackendReference, name: "ref"}
	b, d, err := ResolveBackend(BackendPolicy{Preferred: compute.BackendReference}, []compute.Backend{nil, ref})
	if err != nil || b == nil || d.Selected != compute.BackendReference {
		t.Fatalf("got backend=%v decision=%+v err=%v", b, d, err)
	}
}

func TestBackendPolicyCheckOperation(t *testing.T) {
	policy := BackendPolicy{UnsupportedOps: []string{" MatMul "}}
	if err := policy.CheckOperation("matmul"); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("err = %v, want ErrUnsupportedOperation", err)
	}
	if err := policy.CheckOperation("add"); err != nil {
		t.Fatalf("add should be allowed: %v", err)
	}
}
