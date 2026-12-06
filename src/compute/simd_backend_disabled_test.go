//go:build !goexperiment.simd || (!amd64 && !arm64)

package compute

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestSIMDBackendDisabledBuildUsesScalarFallback(t *testing.T) {
	if got := NewSIMDCPUBackend(); got != nil {
		t.Fatalf("SIMD backend=%v, want nil without supported build configuration", got)
	}
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	// Backend SIMD harus absen pada build non-SIMD. Backend OpenBLAS boleh
	// hadir bila library terkonfigurasi lewat GOTORCH_OPENBLAS_LIBRARY
	// (build tag gotorch_blas); itu tidak terkait fallback SIMD.
	names := registry.Backends()
	hasReference := false
	for _, name := range names {
		switch name {
		case "purego-reference":
			hasReference = true
		case "archsimd-cpu":
			t.Fatalf("backends=%v, SIMD backend must be absent in disabled build", names)
		case "openblas-cpu":
			// Sah bila OpenBLAS terkonfigurasi; diabaikan untuk tujuan test ini.
		default:
			t.Fatalf("backends=%v contains unexpected backend %q", names, name)
		}
	}
	if !hasReference {
		t.Fatalf("backends=%v, want purego-reference registered", names)
	}
}

// TestSIMDSupportedOpsRouteToReferenceWhenSIMDUnavailable verifies that even
// SIMD-supported operations (add/sub/mul, float32/float64, contiguous) are
// dispatched to the scalar reference backend when the SIMD backend is not
// available. This proves the dispatch chain degrades gracefully without
// executing any SIMD instructions.
func TestSIMDSupportedOpsRouteToReferenceWhenSIMDUnavailable(t *testing.T) {
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}

	for _, op := range []string{OpAdd, OpSub, OpMul} {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			t.Run(op+"/"+dt.String(), func(t *testing.T) {
				sh, err := shape.New(3)
				if err != nil {
					t.Fatal(err)
				}
				meta, err := tensor.NewMetadata(dt, sh)
				if err != nil {
					t.Fatal(err)
				}
				size, err := meta.RequiredBytes()
				if err != nil {
					t.Fatal(err)
				}
				backingA, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
				if err != nil {
					t.Fatal(err)
				}
				backingB, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
				if err != nil {
					t.Fatal(err)
				}
				backingOut, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() {
					_ = backingA.Release()
					_ = backingB.Release()
					_ = backingOut.Release()
				})
				a := Argument{Metadata: meta, Storage: backingA}
				b := Argument{Metadata: meta, Storage: backingB}
				output := Argument{Metadata: meta, Storage: backingOut}
				for i := int64(0); i < 3; i++ {
					if err := writeFloat(a, i, dt, float64(i+1)); err != nil {
						t.Fatal(err)
					}
					if err := writeFloat(b, i, dt, float64(i+4)); err != nil {
						t.Fatal(err)
					}
				}
				call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{output}}
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}

				selected, err := registry.Select(spec, call)
				if err != nil {
					t.Fatalf("Select: %v", err)
				}
				if selected.Kind() != BackendReference {
					t.Fatalf("selected backend %q (%v), want scalar reference when SIMD unavailable", selected.Name(), selected.Kind())
				}

				if err := registry.Execute(context.Background(), spec, call); err != nil {
					t.Fatalf("Execute: %v", err)
				}
			})
		}
	}
}
