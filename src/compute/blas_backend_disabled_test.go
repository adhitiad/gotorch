//go:build !gotorch_blas || (!linux && !windows)

package compute

import (
	"context"
	"errors"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestOpenBLASRequiresOptInBuildTag verifies the OpenBLAS backend is disabled
// unless built with -tags=gotorch_blas on Linux/Windows. This is the native
// boundary guard: CGo-dependent code must never leak into ordinary builds.
func TestOpenBLASRequiresOptInBuildTag(t *testing.T) {
	backend, err := NewOpenBLASCPUBackend(OpenBLASConfig{})
	if err != nil || backend != nil {
		t.Fatalf("empty config: backend=%v err=%v, want disabled", backend, err)
	}
	_, err = NewOpenBLASCPUBackend(OpenBLASConfig{LibraryPath: "openblas"})
	if !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("explicit path without build tag: %v", err)
	}
}

// TestNativeBoundaryFallbackToReference verifies that when OpenBLAS is
// unavailable (build tag missing or library path invalid), dispatch falls back
// to the Pure Go reference backend instead of silently failing or panicking.
func TestNativeBoundaryFallbackToReference(t *testing.T) {
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}

	// No OpenBLAS library path: registry must still contain the reference backend.
	names := registry.Backends()
	if len(names) == 0 || names[len(names)-1] != "purego-reference" {
		t.Fatalf("backend order=%v, scalar fallback must be last", names)
	}

	a := floatArg(t, []float64{1, 2, 3, 4}, 2, 2)
	b := floatArg(t, []float64{5, 6, 7, 8}, 2, 2)
	out := outputArg(t, 2, 2)
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}

	selected, err := registry.Select(spec, call)
	if err != nil {
		t.Fatalf("Select: %v", err)
	}
	if selected.Kind() != BackendReference {
		t.Fatalf("selected backend %q (%v), want reference fallback", selected.Name(), selected.Kind())
	}
	if err := registry.Execute(context.Background(), spec, call); err != nil {
		t.Fatalf("Execute reference fallback: %v", err)
	}

	got := readFixture(t, out, 4)
	want := []float64{19, 22, 43, 50} // [[1,2],[3,4]] @ [[5,6],[7,8]]
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("matmul[%d]=%v want %v", i, got[i], want[i])
		}
	}
}

// TestNativeBoundaryNoCGoRequirement verifies the core path works with
// CGO_ENABLED=0 semantics: no dynamic library loading, no native symbols,
// pure Go only.
func TestNativeBoundaryNoCGoRequirement(t *testing.T) {
	// DefaultOpenBLASConfig must not require any environment variable or
	// library presence when OpenBLAS is not opted in.
	config := DefaultOpenBLASConfig()
	if config.LibraryPath != "" {
		t.Fatalf("default library path=%q, want empty without opt-in", config.LibraryPath)
	}

	// The registry constructor must not fail even without OpenBLAS.
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry without OpenBLAS: %v", err)
	}
	if registry == nil {
		t.Fatal("registry must not be nil")
	}
	_ = runtime.NumCPU() // ensure runtime package is usable
}

// TestNativeBoundarySymbolIsolation verifies that OpenBLAS symbols
// (cblas_sgemm, cblas_dgemm, openblas_get/set_num_threads) are only
// referenced behind the gotorch_blas build tag. In this build configuration,
// NewOpenBLASCPUBackend must never attempt symbol resolution.
func TestNativeBoundarySymbolIsolation(t *testing.T) {
	// Even with an explicit library path, without the build tag the backend
	// must return ErrUnsupportedBackend, not attempt to load/resolve symbols.
	_, err := NewOpenBLASCPUBackend(OpenBLASConfig{LibraryPath: "/nonexistent/libopenblas.so"})
	if !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("expected ErrUnsupportedBackend without build tag, got %v", err)
	}
}
