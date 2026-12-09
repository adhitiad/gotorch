//go:build gotorch_blas && (linux || windows)

// Batched MatMul pada backend OpenBLAS (T25.6): konfigurasi rank>=3 harus
// ditolak secara terkontrol melalui Supports/Run, bukan dieksekusi diam-diam
// dengan semantik yang salah. Rank-2 tetap menjadi satu-satunya jalur BLAS.
package compute

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestOpenBLASRejectsBatchedMatMulControlled(t *testing.T) {
	backend, err := newOpenBLASCPUBackend(mockOpenBLAS(), ExecutionPolicy{GoWorkers: 1, BLASThreads: 1})
	if err != nil {
		t.Fatal(err)
	}
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}

	batchedA := floatArgDT(t, dtype.Float64, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 2, 3)
	batchedB := floatArgDT(t, dtype.Float64, []float64{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1}, 2, 3, 2)
	batchedOut := outputArgDT(t, dtype.Float64, 2, 2, 2)
	batchedCall := Invocation{Inputs: []Argument{batchedA, batchedB}, Outputs: []Argument{batchedOut}}
	if backend.Supports(spec, batchedCall) {
		t.Fatal("OpenBLAS backend unexpectedly supports batched (rank-3) MatMul")
	}
	if err := Run(context.Background(), backend, spec, batchedCall); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("batched Run: got %v, want ErrUnsupportedBackend", err)
	}

	rank2A := matrixArg(t, dtype.Float64, []float64{1, 2, 3, 4, 5, 6}, 2, 3, false)
	rank2B := matrixArg(t, dtype.Float64, []float64{7, 8, 9, 10, 11, 12}, 3, 2, false)
	rank2Out := matrixArg(t, dtype.Float64, make([]float64, 4), 2, 2, true)
	rank2Call := Invocation{Inputs: []Argument{rank2A, rank2B}, Outputs: []Argument{rank2Out}}
	if !backend.Supports(spec, rank2Call) {
		t.Fatal("OpenBLAS backend should support rank-2 MatMul")
	}
}
