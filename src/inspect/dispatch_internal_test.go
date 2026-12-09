package inspect

import (
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestOrderedDispatchKernelsPreference(t *testing.T) {
	kernels := []compute.KernelIdentity{
		{Name: "blas", Backend: compute.BackendBLAS, Precedence: 10},
		{Name: "simd", Backend: compute.BackendSIMD, Precedence: 20},
		{Name: "reference", Backend: compute.BackendReference, Precedence: 30},
	}
	got := orderedDispatchKernels(kernels, compute.BackendInvalid)
	want := []string{"blas", "simd", "reference"}
	assertKernelOrder(t, got, want)

	got = orderedDispatchKernels(kernels, compute.BackendReference)
	want = []string{"reference", "blas", "simd"}
	assertKernelOrder(t, got, want)

	got = orderedDispatchKernels(kernels, compute.BackendSIMD)
	want = []string{"simd", "blas", "reference"}
	assertKernelOrder(t, got, want)

	assertKernelOrder(t, kernels, []string{"blas", "simd", "reference"})
}

func assertKernelOrder(t *testing.T, kernels []compute.KernelIdentity, want []string) {
	t.Helper()
	if len(kernels) != len(want) {
		t.Fatalf("kernels = %+v, want %d entries", kernels, len(want))
	}
	for index, name := range want {
		if kernels[index].Name != name {
			t.Fatalf("kernel %d = %q, want %q", index, kernels[index].Name, name)
		}
	}
}

func TestProbeDispatchReportsFallbackWhenReferenceSkippedOptimized(t *testing.T) {
	coverage := compute.NewCoverageMatrixCPU()
	if err := coverage.Declare(compute.CoverageEntryCPU{
		Operation: compute.OpAdd,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
		Backend:   compute.BackendReference,
		Status:    compute.CoverageCPUReference,
		Reason:    "reference",
	}); err != nil {
		t.Fatalf("Declare: %v", err)
	}
	kernels := []compute.KernelIdentity{
		{Name: "simd", Backend: compute.BackendSIMD, Precedence: 20},
		{Name: "reference", Backend: compute.BackendReference, Precedence: 30},
	}
	probe := probeDispatch(coverage, kernels, DispatchRequest{
		Operation: compute.OpAdd,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	})
	if probe.Selected != "reference" || probe.SelectedKind != "reference" {
		t.Fatalf("selection = %q/%q", probe.Selected, probe.SelectedKind)
	}
	if !probe.Fallback {
		t.Fatalf("fallback = false, want true when optimized backend was considered first")
	}
	if len(probe.Backends) != 2 || probe.Backends[0].Eligible || probe.Backends[0].Declared {
		t.Fatalf("backends = %+v", probe.Backends)
	}
}

func TestProbeDispatchDoesNotReportFallbackWithoutSkippedOptimizedCandidate(t *testing.T) {
	coverage := compute.NewCoverageMatrixCPU()
	if err := coverage.Declare(compute.CoverageEntryCPU{
		Operation: compute.OpAdd,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
		Backend:   compute.BackendReference,
		Status:    compute.CoverageCPUReference,
		Reason:    "reference-only registry",
	}); err != nil {
		t.Fatalf("Declare: %v", err)
	}

	probe := probeDispatch(coverage, []compute.KernelIdentity{
		{Name: "reference", Backend: compute.BackendReference, Precedence: 30},
	}, DispatchRequest{
		Operation: compute.OpAdd,
		DType:     dtype.Float32,
		Layout:    tensor.LayoutContiguous,
	})
	if probe.Selected != "reference" || probe.SelectedKind != "reference" {
		t.Fatalf("selection = %q/%q, want reference", probe.Selected, probe.SelectedKind)
	}
	if probe.Fallback {
		t.Fatal("fallback = true, want false when no optimized candidate was registered")
	}
}
