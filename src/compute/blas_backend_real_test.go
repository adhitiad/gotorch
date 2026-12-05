//go:build gotorch_blas && (linux || windows)

package compute

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestOpenBLASRealLibraryDifferential membandingkan adapter OpenBLAS asli
// dengan reference Pure Go. Tes ini opt-in karena membutuhkan library native:
// set GOTORCH_OPENBLAS_LIBRARY ke path shared library. Tanpa env, tes dilewati
// sehingga CI tanpa library tetap hijau.
func TestOpenBLASRealLibraryDifferential(t *testing.T) {
	path := strings.TrimSpace(os.Getenv("GOTORCH_OPENBLAS_LIBRARY"))
	if path == "" {
		t.Skip("GOTORCH_OPENBLAS_LIBRARY is not set; real OpenBLAS differential test skipped")
	}
	backend, err := NewOpenBLASCPUBackend(OpenBLASConfig{
		LibraryPath: path,
		Policy:      ExecutionPolicy{GoWorkers: 1, BLASThreads: 2},
	})
	if err != nil {
		t.Fatalf("load OpenBLAS %q: %v", path, err)
	}
	if closer, ok := backend.(interface{ Close() error }); ok {
		defer func() {
			if err := closer.Close(); err != nil {
				t.Errorf("close OpenBLAS: %v", err)
			}
		}()
	}

	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		t.Run(dt.String(), func(t *testing.T) {
			a := matrixArg(t, dt, []float64{1, 2, 3, 4, 5, 6, -1, 0.5, 2, 3, -2, 1}, 3, 4, false)
			b := matrixArg(t, dt, []float64{7, 8, 9, 10, 11, 12, 0.25, -1}, 4, 2, false)
			got := matrixArg(t, dt, make([]float64, 6), 3, 2, true)
			want := matrixArg(t, dt, make([]float64, 6), 3, 2, true)
			spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
			if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}}); err != nil {
				t.Fatalf("OpenBLAS matmul: %v", err)
			}
			if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{want}}); err != nil {
				t.Fatalf("reference matmul: %v", err)
			}
			tolerance, ok := DefaultTolerance(OpMatMul, dt)
			if !ok {
				t.Fatal("missing matmul tolerance")
			}
			for i := int64(0); i < 6; i++ {
				x, err := readFloat(got, i, dt)
				if err != nil {
					t.Fatal(err)
				}
				y, err := readFloat(want, i, dt)
				if err != nil {
					t.Fatal(err)
				}
				if !tolerance.Close(x, y) {
					t.Fatalf("index %d: OpenBLAS=%g reference=%g tolerance=%+v", i, x, y, tolerance)
				}
			}
		})
	}
}
