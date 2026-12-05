package linalg

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestCholeskyKnownFactor(t *testing.T) {
	a, err := tensor.From([]float64{4, 2, 2, 3}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	l, err := Cholesky(a)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	lv, dims := readAsFloat64(t, l)
	if dims[0] != 2 || dims[1] != 2 {
		t.Fatalf("L dims = %v", dims)
	}
	want := []float64{2, 0, 1, math.Sqrt2}
	requireMaxDiff(t, "L", lv, want, 1e-12)
	reconstructed := denseMatMul(lv, 2, 2, transposeDense(lv, 2, 2), 2)
	requireRelative(t, "A = L*L^T", reconstructed, []float64{4, 2, 2, 3}, 1e-12)
}

func TestCholeskyHilbertResidual(t *testing.T) {
	const n = 4
	a, err := tensor.From(hilbertDense(n), n, n)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	l, err := Cholesky(a)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	lv, _ := readAsFloat64(t, l)
	reconstructed := denseMatMul(lv, n, n, transposeDense(lv, n, n), n)
	requireRelative(t, "hilbert LL^T", reconstructed, hilbertDense(n), 1e-10)
}

func TestCholeskyErrors(t *testing.T) {
	nonPositive, err := tensor.From([]float64{1, 2, 2, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonPositive.Close()
	if _, err := Cholesky(nonPositive); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("non-PD error = %v, want ErrInvalidState", err)
	}
	asymmetric, err := tensor.From([]float64{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer asymmetric.Close()
	if _, err := Cholesky(asymmetric); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("asymmetric error = %v, want ErrInvalidArgument", err)
	}
	nonFinite, err := tensor.From([]float64{1, math.Inf(1), math.Inf(1), 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonFinite.Close()
	if _, err := Cholesky(nonFinite); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("non-finite error = %v, want ErrInvalidArgument", err)
	}
	nonSquare, err := tensor.From([]float64{1, 0, 0, 1, 1, 1}, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer nonSquare.Close()
	if _, err := Cholesky(nonSquare); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("non-square error = %v, want ErrInvalidShape", err)
	}
}
